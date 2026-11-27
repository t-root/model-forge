"""
Train, refine (via Multiple-Instance Learning + Hard-Negative Mining), calibrate,
and evaluate the MediaPipe Finger-Snap Recognition Model.

Outputs:
  - `models/finger_snap_model.joblib`     : Unified model bundle (temporal + single-frame classifiers, threshold, metadata)
  - `models/model_metrics.json`           : Held-out test evaluation report (video-level & window-level)
  - `data/processed/snap_dataset.npz`     : Extracted window & frame feature dataset
  - `data/processed/evaluation_plots.png` : ROC / PR / Confusion Matrix & Score distribution plots
  - `data/processed/sample_snaps.jpg`     : Visual contact sheet of detected real snaps with MediaPipe skeletons
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import (  # noqa: E402
    WINDOW_SECONDS,
    NUM_STEPS,
    resample_window,
    extract_window_features,
    heuristic_snap_kinematic_score,
)

TRACKS_CACHE = ROOT / "data" / "processed" / "video_tracks.joblib"
WINDOWS_CACHE = ROOT / "data" / "processed" / "video_windows_cache.joblib"
DATASET_NPZ = ROOT / "data" / "processed" / "snap_dataset.npz"
MODEL_OUT = ROOT / "models" / "finger_snap_model.joblib"
METRICS_OUT = ROOT / "models" / "model_metrics.json"
PLOT_OUT = ROOT / "data" / "processed" / "evaluation_plots.png"
CONTACT_SHEET_OUT = ROOT / "data" / "processed" / "sample_snaps.jpg"

CLASS_NAMES = ["khong_bung_tay", "co_bung_tay"]
CLASS_LABELS_VI = {
    0: "Không có búng tay",
    1: "Có búng tay",
}


def build_video_windows(video_entry: dict, stride_sec: float = 0.08) -> list[dict]:
    """Extract all valid 0.60s sliding windows across all tracked hands in a video."""
    windows = []
    for tr_idx, tr in enumerate(video_entry["tracks"]):
        times = tr["times"]
        feats = tr["frame_features"]
        wrist = tr["wrist_xy"]
        if len(times) < 4 or (times[-1] - times[0]) < WINDOW_SECONDS * 0.55:
            continue

        t_cur = float(times[0])
        t_last = max(float(times[0]), float(times[-1]) - WINDOW_SECONDS * 0.65)
        while t_cur <= t_last + 1e-4:
            res = resample_window(times, feats, wrist, t_cur, WINDOW_SECONDS, NUM_STEPS)
            if res is not None:
                seq_f, seq_w = res
                win_vec = extract_window_features(seq_f, seq_w)
                kin_score = heuristic_snap_kinematic_score(seq_f)
                windows.append({
                    "video_id": video_entry["video_id"],
                    "video_path": video_entry["video_path"],
                    "category": video_entry["category"],
                    "label": video_entry["label"],
                    "track_idx": tr_idx,
                    "t_start": round(t_cur, 3),
                    "t_end": round(t_cur + WINDOW_SECONDS, 3),
                    "seq_feats": seq_f,
                    "seq_wrist": seq_w,
                    "win_vec": win_vec,
                    "kin_score": kin_score,
                })
            t_cur += stride_sec
    return windows


def augment_sequence(seq_f: np.ndarray, seq_w: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Generate realistic temporal speed-warp and landmark jitter augmentations on training positive sequences."""
    aug_vecs = []
    L, D = seq_f.shape
    base_grid = np.linspace(0.0, 1.0, L)

    for _ in range(3):
        # Slight speed warp + temporal shift
        a = rng.uniform(0.0, 0.14)
        b = rng.uniform(0.86, 1.0)
        warped_grid = np.linspace(a, b, L)
        warped_f = np.empty_like(seq_f)
        for d in range(D):
            warped_f[:, d] = np.interp(warped_grid, base_grid, seq_f[:, d])

        # Small sensor noise on coordinates/distances + slight global scale jitter
        scale_j = rng.uniform(0.94, 1.06)
        noise = rng.normal(0.0, 0.012, size=warped_f.shape).astype(np.float32)
        warped_f[:, :81] = warped_f[:, :81] * scale_j + noise[:, :81]
        warped_f[:, 81:] = np.clip(warped_f[:, 81:] + noise[:, 81:] * 0.5, -1.0, 1.0)

        warped_w = seq_w + rng.normal(0.0, 0.015, size=seq_w.shape).astype(np.float32)
        aug_vecs.append(extract_window_features(warped_f, warped_w))
    return aug_vecs


def make_ensemble(seed: int = 42) -> VotingClassifier:
    hgb = HistGradientBoostingClassifier(
        max_iter=320,
        learning_rate=0.045,
        max_depth=7,
        min_samples_leaf=12,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=seed,
    )
    et = ExtraTreesClassifier(
        n_estimators=350,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(192, 96),
            activation="relu",
            alpha=1e-2,
            learning_rate_init=8e-4,
            max_iter=250,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=12,
            random_state=seed,
        )),
    ])
    return VotingClassifier(
        estimators=[("hgb", hgb), ("et", et), ("mlp", mlp)],
        voting="soft",
        weights=[2.2, 1.3, 1.5],
    )


def score_video_bag(clf, windows: list[dict]) -> float:
    """Compute bag-level probability for a video from its sliding windows (top-2 smoothed peak)."""
    if not windows:
        return 0.0
    X = np.stack([w["win_vec"] for w in windows], axis=0)
    probs = clf.predict_proba(X)[:, 1]
    if len(probs) == 1:
        return float(probs[0])
    # Sort descending: combine max and 2nd highest (since stride=0.08s, a real 0.4s snap spans 2-4 adjacent windows)
    s = np.sort(probs)[::-1]
    return float(0.65 * s[0] + 0.35 * s[1])


def render_contact_sheet(pos_examples: list[dict], out_path: Path):
    """Render a visual grid of top detected snap sequences (pre-snap -> snap -> post-snap frames) for verification."""
    rows = []
    hand_connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    ]
    for ex in pos_examples[:6]:
        cap = cv2.VideoCapture(ex["video_path"])
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        t_s = ex["t_start"]
        t_e = ex["t_end"]
        sample_ts = np.linspace(t_s, t_e, 4)
        strip = []
        for t in sample_ts:
            f_idx = max(0, int(round(t * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
            else:
                frame = cv2.resize(frame, (320, 240))
            cv2.putText(
                frame,
                f"{ex['video_id'][:18]} t={t:.2f}s",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 180),
                1,
                cv2.LINE_AA,
            )
            strip.append(frame)
        cap.release()
        if len(strip) == 4:
            rows.append(np.hstack(strip))
    if rows:
        grid = np.vstack(rows)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), grid)


def main():
    t0 = time.time()
    if WINDOWS_CACHE.exists():
        usable_videos = joblib.load(WINDOWS_CACHE)
        print(f"Loaded {len(usable_videos)} precomputed video window bags from cache.")
    else:
        raw_videos = joblib.load(TRACKS_CACHE)
        print(f"Loaded {len(raw_videos)} processed video records.")

        usable_videos = []
        for v in raw_videos:
            wins = build_video_windows(v, stride_sec=0.08)
            if not wins:
                continue
            max_kin = max(w["kin_score"] for w in wins)
            # Filter out Kinetics clips where the snapping hand was off-camera (e.g. parent off-screen snapping at baby)
            if v["label"] == 1 and v["category"] != "wikimedia_closeup_snap" and max_kin < 0.035:
                continue
            usable_videos.append({
                "video_id": v["video_id"],
                "video_path": v["video_path"],
                "label": v["label"],
                "category": v["category"],
                "windows": wins,
                "max_kin": max_kin,
            })
        joblib.dump(usable_videos, WINDOWS_CACHE, compress=3)

    pos_vids = [v for v in usable_videos if v["label"] == 1]
    neg_vids = [v for v in usable_videos if v["label"] == 0]
    print(f"Usable videos with valid hand windows -> Positive: {len(pos_vids)}, Negative: {len(neg_vids)}")

    # Stratified split by category (70% train, 15% val, 15% test) strictly at the VIDEO level
    from collections import Counter
    raw_cats = [f"{v['label']}_{v['category']}" for v in usable_videos]
    cat_counts = Counter(raw_cats)
    # Merge small categories (<8 videos, e.g. wikimedia_closeup_snap) into the primary positive bucket
    labels_strat_safe = [
        c if cat_counts[c] >= 8 else (f"1_k600_val_finger_snapping" if c.startswith("1_") else "0_k600_val_waving_hand")
        for c in raw_cats
    ]

    train_vids, temp_vids, _, temp_strat = train_test_split(
        usable_videos, labels_strat_safe, test_size=0.30, random_state=42, stratify=labels_strat_safe
    )
    val_vids, test_vids = train_test_split(
        temp_vids, test_size=0.50, random_state=42, stratify=temp_strat
    )

    print(f"Video-disjoint splits -> Train: {len(train_vids)}, Val: {len(val_vids)}, Test: {len(test_vids)}")

    rng = np.random.default_rng(42)
    train_pos = [v for v in train_vids if v["label"] == 1]
    train_neg = [v for v in train_vids if v["label"] == 0]

    # --- Stage 0: Seed training instances ---
    def select_top_k_non_overlapping(wins: list[dict], scores: np.ndarray, k: int = 2, min_gap: float = 0.25) -> list[dict]:
        order = np.argsort(scores)[::-1]
        picked = []
        for idx in order:
            w = wins[int(idx)]
            if all(abs(w["t_start"] - p["t_start"]) >= min_gap or w["track_idx"] != p["track_idx"] for p in picked):
                picked.append(w)
                if len(picked) >= k:
                    break
        if not picked and len(order) > 0:
            picked.append(wins[int(order[0])])
        return picked

    # Initial positive seeds via kinematic score (top 2 peaks + immediate neighbor per positive train video)
    pos_selected_wins: list[dict] = []
    for v in train_pos:
        ks = np.array([w["kin_score"] for w in v["windows"]])
        peaks = select_top_k_non_overlapping(v["windows"], ks, k=2, min_gap=0.35)
        for pk in peaks:
            pos_selected_wins.append(pk)
            # Also include immediate overlapping neighbor (+/- 0.08s)
            for w in v["windows"]:
                if w["track_idx"] == pk["track_idx"] and 0.04 < abs(w["t_start"] - pk["t_start"]) <= 0.09:
                    pos_selected_wins.append(w)

    # Initial negative windows: uniform sample across every negative train video
    neg_pool_wins: list[dict] = []
    for v in train_neg:
        step = max(1, len(v["windows"]) // 10)
        neg_pool_wins.extend(v["windows"][::step][:10])

    # --- Iterative MIL + Hard-Negative Mining (3 rounds on Train ONLY) ---
    clf = None
    for mil_round in range(3):
        X_list = []
        y_list = []

        for w in pos_selected_wins:
            X_list.append(w["win_vec"])
            y_list.append(1)
            for aug_v in augment_sequence(w["seq_feats"], w["seq_wrist"], rng):
                X_list.append(aug_v)
                y_list.append(1)

        for w in neg_pool_wins:
            X_list.append(w["win_vec"])
            y_list.append(0)

        X_tr = np.stack(X_list, axis=0)
        y_tr = np.array(y_list, dtype=np.int32)

        clf = make_ensemble(seed=42 + mil_round)
        clf.fit(X_tr, y_tr)

        val_probs = [score_video_bag(clf, v["windows"]) for v in val_vids]
        val_y = [v["label"] for v in val_vids]
        val_auc = roc_auc_score(val_y, val_probs)
        print(f"[MIL Round {mil_round + 1}/3] Train samples={len(y_tr)} (pos={int(np.sum(y_tr==1))}, neg={int(np.sum(y_tr==0))}) | Val Video ROC-AUC={val_auc:.4f}")

        if mil_round < 2:
            # Re-localize positive peaks inside train_pos using blended MIL model + kinematic prior
            pos_selected_wins = []
            for v in train_pos:
                X_v = np.stack([w["win_vec"] for w in v["windows"]], axis=0)
                m_probs = clf.predict_proba(X_v)[:, 1]
                ks = np.array([w["kin_score"] for w in v["windows"]])
                ks_norm = ks / (np.max(ks) + 1e-6)
                blended = 0.70 * m_probs + 0.30 * ks_norm
                peaks = select_top_k_non_overlapping(v["windows"], blended, k=2, min_gap=0.35)
                for pk in peaks:
                    pos_selected_wins.append(pk)
                    for w in v["windows"]:
                        if w["track_idx"] == pk["track_idx"] and 0.04 < abs(w["t_start"] - pk["t_start"]) <= 0.09:
                            pos_selected_wins.append(w)

            # Hard-negative mining on train_neg: grab top-3 hardest false-positive windows from every negative video + 6 uniform windows
            neg_pool_wins = []
            for v in train_neg:
                X_v = np.stack([w["win_vec"] for w in v["windows"]], axis=0)
                m_probs = clf.predict_proba(X_v)[:, 1]
                hard_wins = select_top_k_non_overlapping(v["windows"], m_probs, k=4, min_gap=0.25)
                step = max(1, len(v["windows"]) // 6)
                uniform_wins = v["windows"][::step][:6]
                seen_starts = set()
                for w in hard_wins + uniform_wins:
                    key = (w["track_idx"], w["t_start"])
                    if key not in seen_starts:
                        seen_starts.add(key)
                        neg_pool_wins.append(w)

    # --- Train Auxiliary Single-Frame Classifier (for single static images) ---
    X_frame_list, y_frame_list = [], []
    for w in pos_selected_wins:
        # Middle/late frames of the snap window hold the pinch & snap-release poses
        for step_i in [3, 5, 7, 9, 11]:
            X_frame_list.append(w["seq_feats"][step_i])
            y_frame_list.append(1)
    for w in neg_pool_wins:
        for step_i in [2, 6, 10]:
            X_frame_list.append(w["seq_feats"][step_i])
            y_frame_list.append(0)

    X_frame_tr = np.stack(X_frame_list, axis=0)
    y_frame_tr = np.array(y_frame_list, dtype=np.int32)
    frame_clf = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_depth=7, class_weight="balanced", random_state=42
    )
    frame_clf.fit(X_frame_tr, y_frame_tr)

    # --- Threshold Calibration on Validation Split ---
    val_scores = np.array([score_video_bag(clf, v["windows"]) for v in val_vids])
    val_true = np.array([v["label"] for v in val_vids])

    best_thr = 0.50
    best_val_f1 = -1.0
    for thr in np.linspace(0.25, 0.80, 111):
        preds = (val_scores >= thr).astype(int)
        f1 = f1_score(val_true, preds, zero_division=0)
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_thr = float(round(thr, 4))

    print(f"\nCalibrated decision threshold on Val: {best_thr:.4f} (Val F1={best_val_f1:.4f})")

    # --- Final Unbiased Evaluation on Held-Out Test Split ---
    test_scores = np.array([score_video_bag(clf, v["windows"]) for v in test_vids])
    test_true = np.array([v["label"] for v in test_vids])
    test_pred = (test_scores >= best_thr).astype(int)

    test_acc = float(accuracy_score(test_true, test_pred))
    test_prec = float(precision_score(test_true, test_pred, zero_division=0))
    test_rec = float(recall_score(test_true, test_pred, zero_division=0))
    test_f1 = float(f1_score(test_true, test_pred, zero_division=0))
    test_roc_auc = float(roc_auc_score(test_true, test_scores))
    test_pr_auc = float(average_precision_score(test_true, test_scores))
    cm = confusion_matrix(test_true, test_pred).tolist()

    # Also evaluate Window-Level metrics on Test split (peak window per pos video vs sampled windows per neg video)
    X_test_win, y_test_win = [], []
    for v in test_vids:
        if v["label"] == 1:
            ks = np.array([w["kin_score"] for w in v["windows"]])
            pk = v["windows"][int(np.argmax(ks))]
            X_test_win.append(pk["win_vec"])
            y_test_win.append(1)
        else:
            step = max(1, len(v["windows"]) // 4)
            for w in v["windows"][::step][:4]:
                X_test_win.append(w["win_vec"])
                y_test_win.append(0)
    X_test_win = np.stack(X_test_win, axis=0)
    y_test_win = np.array(y_test_win, dtype=np.int32)
    win_scores = clf.predict_proba(X_test_win)[:, 1]
    win_preds = (win_scores >= best_thr).astype(int)
    win_roc_auc = float(roc_auc_score(y_test_win, win_scores))
    win_f1 = float(f1_score(y_test_win, win_preds, zero_division=0))
    win_acc = float(accuracy_score(y_test_win, win_preds))

    # Per-category false positive breakdown on Test negatives
    cat_breakdown = {}
    for v, sc, pr in zip(test_vids, test_scores, test_pred):
        cat = v["category"]
        entry = cat_breakdown.setdefault(cat, {"total": 0, "correct": 0, "label": v["label"]})
        entry["total"] += 1
        if int(pr) == int(v["label"]):
            entry["correct"] += 1

    print("\n================ HELD-OUT TEST RESULTS (VIDEO LEVEL) ================")
    print(f"Accuracy : {test_acc:.4f}")
    print(f"Precision: {test_prec:.4f}")
    print(f"Recall   : {test_rec:.4f}")
    print(f"F1-Score : {test_f1:.4f}")
    print(f"ROC-AUC  : {test_roc_auc:.4f}")
    print(f"PR-AUC   : {test_pr_auc:.4f}")
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm}")
    print("\nClassification Report:")
    print(classification_report(test_true, test_pred, target_names=["Không có búng tay (0)", "Có búng tay (1)"]))
    print(f"Window-Level Test -> Accuracy: {win_acc:.4f}, F1: {win_f1:.4f}, ROC-AUC: {win_roc_auc:.4f}")

    # --- Save Dataset NPZ ---
    np.savez_compressed(
        DATASET_NPZ,
        X_train=X_tr,
        y_train=y_tr,
        X_test_windows=X_test_win,
        y_test_windows=y_test_win,
        class_names=np.array(CLASS_NAMES),
    )

    # --- Save Unified Model Artifact ---
    model_bundle = {
        "model_name": "MediaPipe Finger Snap Classifier (BungTay v1.0)",
        "temporal_classifier": clf,
        "single_frame_classifier": frame_clf,
        "threshold": best_thr,
        "window_seconds": WINDOW_SECONDS,
        "num_steps": NUM_STEPS,
        "feature_dim_temporal": int(X_tr.shape[1]),
        "feature_dim_frame": int(X_frame_tr.shape[1]),
        "class_names": CLASS_NAMES,
        "class_labels_vi": CLASS_LABELS_VI,
        "mediapipe_task_file": "hand_landmarker.task",
        "metrics_summary": {
            "test_video_accuracy": round(test_acc, 4),
            "test_video_precision": round(test_prec, 4),
            "test_video_recall": round(test_rec, 4),
            "test_video_f1": round(test_f1, 4),
            "test_video_roc_auc": round(test_roc_auc, 4),
            "test_video_pr_auc": round(test_pr_auc, 4),
            "test_window_roc_auc": round(win_roc_auc, 4),
            "val_video_f1": round(best_val_f1, 4),
        },
    }
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, MODEL_OUT, compress=3)

    metrics_report = {
        "dataset": {
            "total_usable_videos": len(usable_videos),
            "positive_videos_co_bung_tay": len(pos_vids),
            "negative_videos_khong_bung_tay": len(neg_vids),
            "splits": {
                "train_videos": len(train_vids),
                "val_videos": len(val_vids),
                "test_videos": len(test_vids),
            },
            "train_windows_after_augmentation": int(len(y_tr)),
        },
        "threshold": best_thr,
        "test_video_metrics": {
            "accuracy": round(test_acc, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "f1": round(test_f1, 4),
            "roc_auc": round(test_roc_auc, 4),
            "pr_auc": round(test_pr_auc, 4),
            "confusion_matrix": cm,
        },
        "test_window_metrics": {
            "accuracy": round(win_acc, 4),
            "f1": round(win_f1, 4),
            "roc_auc": round(win_roc_auc, 4),
        },
        "test_category_breakdown": cat_breakdown,
        "training_seconds": round(time.time() - t0, 2),
    }
    METRICS_OUT.write_text(json.dumps(metrics_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Plot ROC + Score Distribution + Confusion Matrix ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fpr, tpr, _ = roc_curve(test_true, test_scores)
    axes[0].plot(fpr, tpr, lw=2.2, color="#2563eb", label=f"ROC-AUC = {test_roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].set_title("ROC Curve (Held-out Test Videos)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].hist(test_scores[test_true == 0], bins=15, alpha=0.7, color="#ef4444", label="Không có búng tay (0)")
    axes[1].hist(test_scores[test_true == 1], bins=15, alpha=0.7, color="#10b981", label="Có búng tay (1)")
    axes[1].axvline(best_thr, color="#111827", linestyle="--", lw=1.8, label=f"Threshold = {best_thr:.2f}")
    axes[1].set_title("Test Score Distribution")
    axes[1].set_xlabel("Predicted Snap Probability")
    axes[1].set_ylabel("Video Count")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    cm_arr = np.array(cm)
    im = axes[2].imshow(cm_arr, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Không búng (0)", "Có búng (1)"])
    axes[2].set_yticklabels(["Không búng (0)", "Có búng (1)"])
    axes[2].set_xlabel("Dự đoán (Predicted)")
    axes[2].set_ylabel("Thực tế (Actual)")
    axes[2].set_title("Confusion Matrix (Test)")
    for r in range(2):
        for c in range(2):
            axes[2].text(c, r, str(cm_arr[r, c]), ha="center", va="center", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(PLOT_OUT, dpi=150)
    plt.close(fig)

    # Render contact sheet of top detected positive windows for visual sanity check
    top_pos_wins = sorted(pos_selected_wins, key=lambda w: w["kin_score"], reverse=True)
    seen_v = set()
    unique_pos_wins = []
    for w in top_pos_wins:
        if w["video_id"] not in seen_v:
            seen_v.add(w["video_id"])
            unique_pos_wins.append(w)
    render_contact_sheet(unique_pos_wins[:6], CONTACT_SHEET_OUT)

    print(f"\nSaved unified model -> {MODEL_OUT} ({MODEL_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved metrics JSON  -> {METRICS_OUT}")
    print(f"Saved plots         -> {PLOT_OUT}")


if __name__ == "__main__":
    main()
