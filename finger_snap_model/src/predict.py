"""
Inference SDK & CLI (Video, Single Image, and Live Webcam) for MediaPipe Finger Snap Model.

Classes output:
  - 0: "khong_bung_tay" ("Không có búng tay")
  - 1: "co_bung_tay"    ("Có búng tay")

Usage:
  python src/predict.py --video path/to/video.mp4
  python src/predict.py --image path/to/hand.jpg
  python src/predict.py --webcam
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import (  # noqa: E402
    WINDOW_SECONDS,
    NUM_STEPS,
    MediaPipeHandExtractor,
    extract_frame_features,
    extract_window_features,
    resample_window,
)

DEFAULT_MODEL_PATH = ROOT / "models" / "finger_snap_model.joblib"
DEFAULT_MP_TASK = ROOT / "models" / "hand_landmarker.task"


class FingerSnapRecognizer:
    """End-to-end MediaPipe + ML classifier for detecting finger snapping ('Có búng tay' vs 'Không có búng tay')."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        hand_task_path: str | Path = DEFAULT_MP_TASK,
        threshold: Optional[float] = None,
    ):
        self.bundle = joblib.load(model_path)
        self.temporal_clf = self.bundle["temporal_classifier"]
        self.frame_clf = self.bundle["single_frame_classifier"]
        self.threshold = float(threshold if threshold is not None else self.bundle["threshold"])
        self.class_names = self.bundle["class_names"]
        self.class_labels_vi = self.bundle["class_labels_vi"]
        self.hand_task_path = str(hand_task_path)

        # Rolling buffers for real-time stream mode
        self._buffers: dict[str, deque] = {"Left": deque(), "Right": deque()}
        self._stream_landmarker: Optional[mp_vision.HandLandmarker] = None

    def predict_video(self, video_path: str | Path, stride_sec: float = 0.08) -> dict:
        """Analyze a video file and return binary prediction + timestamped snap events."""
        extractor = MediaPipeHandExtractor(self.hand_task_path, max_hands=2, min_conf=0.42)
        tracks = extractor.extract_video_tracks(video_path, max_fps=30.0)

        win_records = []
        for tr in tracks:
            times = tr["times"]
            feats = tr["frame_features"]
            wrist = tr["wrist_xy"]
            if len(times) < 4:
                continue
            t_cur = float(times[0])
            t_last = max(float(times[0]), float(times[-1]) - WINDOW_SECONDS * 0.65)
            while t_cur <= t_last + 1e-4:
                res = resample_window(times, feats, wrist, t_cur, WINDOW_SECONDS, NUM_STEPS)
                if res is not None:
                    seq_f, seq_w = res
                    vec = extract_window_features(seq_f, seq_w)
                    win_records.append((t_cur, t_cur + WINDOW_SECONDS, tr["hand_label"], vec))
                t_cur += stride_sec

        if not win_records:
            return {
                "class_id": 0,
                "class_name": self.class_names[0],
                "label_vi": self.class_labels_vi[0],
                "probability": 0.0,
                "threshold": self.threshold,
                "hands_detected": len(tracks) > 0,
                "snap_events": [],
            }

        X = np.stack([r[3] for r in win_records], axis=0)
        probs = self.temporal_clf.predict_proba(X)[:, 1]

        if len(probs) == 1:
            video_prob = float(probs[0])
        else:
            s = np.sort(probs)[::-1]
            video_prob = float(0.65 * s[0] + 0.35 * s[1])

        class_id = int(video_prob >= self.threshold)

        # Merge overlapping positive windows into discrete snap events
        events = []
        pos_wins = sorted(
            [(r[0], r[1], r[2], float(p)) for r, p in zip(win_records, probs) if p >= self.threshold],
            key=lambda x: x[0],
        )
        for st, en, hand, pr in pos_wins:
            if events and st <= events[-1]["end_sec"] and hand == events[-1]["hand"]:
                events[-1]["end_sec"] = round(max(events[-1]["end_sec"], en), 2)
                events[-1]["probability"] = round(max(events[-1]["probability"], pr), 4)
            else:
                events.append({
                    "start_sec": round(st, 2),
                    "end_sec": round(en, 2),
                    "hand": hand,
                    "probability": round(pr, 4),
                })

        return {
            "class_id": class_id,
            "class_name": self.class_names[class_id],
            "label_vi": self.class_labels_vi[class_id],
            "probability": round(video_prob, 4),
            "threshold": self.threshold,
            "hands_detected": True,
            "snap_events": events,
        }

    def predict_image(self, image_or_path: str | Path | np.ndarray) -> dict:
        """Predict from a single static image using the auxiliary single-frame classifier."""
        if isinstance(image_or_path, (str, Path)):
            img_bgr = cv2.imread(str(image_or_path))
            if img_bgr is None:
                raise FileNotFoundError(f"Cannot read image: {image_or_path}")
        else:
            img_bgr = image_or_path

        h, w = img_bgr.shape[:2]
        aspect = float(w) / float(max(1, h))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.hand_task_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.40,
        )
        with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
            res = landmarker.detect(mp_img)

        if not res.hand_landmarks:
            return {
                "class_id": 0,
                "class_name": self.class_names[0],
                "label_vi": self.class_labels_vi[0],
                "probability": 0.0,
                "threshold": self.threshold,
                "hands_detected": False,
            }

        best_prob = 0.0
        for h_i, lm_list in enumerate(res.hand_landmarks):
            side = "Right"
            if h_i < len(res.handedness) and res.handedness[h_i]:
                side = res.handedness[h_i][0].category_name or "Right"
            pts = np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in lm_list], dtype=np.float32)
            feat = extract_frame_features(pts, is_left_hand=(side == "Left"))[None, :]
            p = float(self.frame_clf.predict_proba(feat)[0, 1])
            best_prob = max(best_prob, p)

        class_id = int(best_prob >= self.threshold)
        return {
            "class_id": class_id,
            "class_name": self.class_names[class_id],
            "label_vi": self.class_labels_vi[class_id],
            "probability": round(best_prob, 4),
            "threshold": self.threshold,
            "hands_detected": True,
        }

    def update_stream(self, frame_bgr: np.ndarray, timestamp_ms: int) -> dict:
        """Process one live video/webcam frame and return real-time snap prediction + raw landmarks."""
        if self._stream_landmarker is None:
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self.hand_task_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._stream_landmarker = mp_vision.HandLandmarker.create_from_options(options)

        t_sec = timestamp_ms / 1000.0
        h, w = frame_bgr.shape[:2]
        aspect = float(w) / float(max(1, h))
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        res = self._stream_landmarker.detect_for_video(mp_img, timestamp_ms)

        for side in ("Left", "Right"):
            while self._buffers[side] and (t_sec - self._buffers[side][0][0]) > WINDOW_SECONDS + 0.20:
                self._buffers[side].popleft()

        if res.hand_landmarks:
            for h_i, lm_list in enumerate(res.hand_landmarks):
                side = "Right"
                if h_i < len(res.handedness) and res.handedness[h_i]:
                    side = res.handedness[h_i][0].category_name or "Right"
                side_key = "Left" if side == "Left" else "Right"
                pts = np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in lm_list], dtype=np.float32)
                feat = extract_frame_features(pts, is_left_hand=(side_key == "Left"))
                ps = float(np.mean([
                    np.linalg.norm(pts[5] - pts[0]),
                    np.linalg.norm(pts[9] - pts[0]),
                    np.linalg.norm(pts[17] - pts[0]),
                ])) + 1e-5
                w_xy = pts[0, :2] / ps
                self._buffers[side_key].append((t_sec, feat, w_xy))

        best_prob = 0.0
        for side_key, buf in self._buffers.items():
            if len(buf) < 4:
                continue
            times = np.array([x[0] for x in buf], dtype=np.float32)
            if (times[-1] - times[0]) < WINDOW_SECONDS * 0.55:
                continue
            feats = np.stack([x[1] for x in buf], axis=0)
            wrists = np.stack([x[2] for x in buf], axis=0)
            t_start = max(float(times[0]), float(times[-1]) - WINDOW_SECONDS)
            r = resample_window(times, feats, wrists, t_start, WINDOW_SECONDS, NUM_STEPS)
            if r is not None:
                vec = extract_window_features(r[0], r[1])[None, :]
                p = float(self.temporal_clf.predict_proba(vec)[0, 1])
                best_prob = max(best_prob, p)

        class_id = int(best_prob >= self.threshold)
        return {
            "class_id": class_id,
            "class_name": self.class_names[class_id],
            "label_vi": self.class_labels_vi[class_id],
            "probability": round(best_prob, 4),
            "hand_landmarks": res.hand_landmarks,
        }

    def close(self):
        if self._stream_landmarker is not None:
            self._stream_landmarker.close()
            self._stream_landmarker = None


def run_webcam(recognizer: FingerSnapRecognizer, camera_id: int = 0):
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {camera_id}")

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
    ]
    t0 = time.monotonic()
    last_ts = -1
    snap_hold_until = 0.0

    print("Webcam running... Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            ts_ms = int((time.monotonic() - t0) * 1000.0)
            if ts_ms <= last_ts:
                ts_ms = last_ts + 1
            last_ts = ts_ms

            out = recognizer.update_stream(frame, ts_ms)
            h, w = frame.shape[:2]

            for lm_list in out["hand_landmarks"] or []:
                pts_px = [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]
                for a, b in connections:
                    cv2.line(frame, pts_px[a], pts_px[b], (0, 220, 120), 2)
                for px in pts_px:
                    cv2.circle(frame, px, 4, (255, 255, 255), -1)

            now = time.monotonic()
            if out["class_id"] == 1:
                snap_hold_until = now + 0.65

            is_snap_display = now < snap_hold_until
            banner_color = (0, 190, 60) if is_snap_display else (50, 50, 50)
            banner_text = f"CO BUNG TAY! ({out['probability']:.2f})" if is_snap_display else f"Khong co bung tay ({out['probability']:.2f})"

            cv2.rectangle(frame, (15, 15), (430, 68), banner_color, -1)
            cv2.putText(frame, banner_text, (28, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("MediaPipe Finger Snap Recognizer", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.close()


def main():
    parser = argparse.ArgumentParser(description="MediaPipe Finger Snap Classifier")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to finger_snap_model.joblib")
    parser.add_argument("--task", type=str, default=str(DEFAULT_MP_TASK), help="Path to hand_landmarker.task")
    parser.add_argument("--video", type=str, help="Path to video file (.mp4, .ogv, .avi, etc.)")
    parser.add_argument("--image", type=str, help="Path to static image file (.jpg, .png)")
    parser.add_argument("--webcam", action="store_true", help="Run real-time webcam detection")
    parser.add_argument("--threshold", type=float, default=None, help="Optional custom probability threshold")
    args = parser.parse_args()

    rec = FingerSnapRecognizer(model_path=args.model, hand_task_path=args.task, threshold=args.threshold)

    if args.video:
        res = rec.predict_video(args.video)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.image:
        res = rec.predict_image(args.image)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.webcam:
        run_webcam(rec)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
