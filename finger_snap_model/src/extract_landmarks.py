"""
Run MediaPipe HandLandmarker in parallel across all raw videos (positive & negative)
and cache extracted 21-point 3D hand landmark tracks + per-frame biomechanical features
to `data/processed/video_tracks.joblib`.
"""

from __future__ import annotations
import os
import sys
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import MediaPipeHandExtractor  # noqa: E402

MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
POS_DIR = ROOT / "data" / "raw" / "co_bung_tay"
NEG_DIR = ROOT / "data" / "raw" / "khong_bung_tay"
OUT_CACHE = ROOT / "data" / "processed" / "video_tracks.joblib"


def _process_one_video(args: tuple[str, int, str, str]) -> dict:
    video_path_str, label, category, model_path_str = args
    extractor = MediaPipeHandExtractor(model_path=model_path_str, max_hands=2, min_conf=0.42)
    try:
        tracks = extractor.extract_video_tracks(video_path_str, max_fps=30.0)
    except Exception as exc:
        return {
            "video_path": video_path_str,
            "video_id": Path(video_path_str).stem,
            "label": label,
            "category": category,
            "tracks": [],
            "error": str(exc),
        }
    return {
        "video_path": video_path_str,
        "video_id": Path(video_path_str).stem,
        "label": label,
        "category": category,
        "tracks": tracks,
        "error": None,
    }


def main():
    OUT_CACHE.parent.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, int, str, str]] = []
    valid_exts = {".mp4", ".ogv", ".gif", ".webm", ".avi", ".mov", ".mkv"}

    for p in sorted(POS_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in valid_exts and p.stat().st_size > 2048:
            cat = p.stem.split("__")[0] if "__" in p.stem else "wikimedia_closeup_snap"
            tasks.append((str(p), 1, cat, str(MODEL_PATH)))

    for p in sorted(NEG_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in valid_exts and p.stat().st_size > 2048:
            cat = p.stem.split("__")[0] if "__" in p.stem else "negative_other"
            tasks.append((str(p), 0, cat, str(MODEL_PATH)))

    print(f"Total videos queued for MediaPipe HandLandmarker: {len(tasks)}")
    t0 = time.time()

    max_workers = max(2, min(8, (os.cpu_count() or 4) - 1))
    results = []
    done = 0

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_process_one_video, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 40 == 0 or done == len(tasks):
                with_hands = sum(1 for r in results if len(r["tracks"]) > 0)
                print(f"[{done}/{len(tasks)}] processed ({time.time() - t0:.1f}s) | videos with tracked hands: {with_hands}")

    # Deterministic ordering by video_id
    results.sort(key=lambda r: (r["label"], r["video_id"]))
    joblib.dump(results, OUT_CACHE, compress=3)

    pos_total = sum(1 for r in results if r["label"] == 1)
    pos_hands = sum(1 for r in results if r["label"] == 1 and len(r["tracks"]) > 0)
    neg_total = sum(1 for r in results if r["label"] == 0)
    neg_hands = sum(1 for r in results if r["label"] == 0 and len(r["tracks"]) > 0)

    print("\n=== MEDIAPIPE EXTRACTION SUMMARY ===")
    print(f"Positive (co_bung_tay):   {pos_hands}/{pos_total} videos with tracked hands")
    print(f"Negative (khong_bung_tay): {neg_hands}/{neg_total} videos with tracked hands")
    print(f"Saved landmark cache -> {OUT_CACHE} ({OUT_CACHE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
