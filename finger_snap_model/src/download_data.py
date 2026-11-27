"""
Download real-world finger snapping ("co_bung_tay") and hard-negative hand gesture
("khong_bung_tay") videos + MediaPipe HandLandmarker model.

Data sources (100% public, real human videos):
1. Google MediaPipe official `hand_landmarker.task` (float16)
2. Wikimedia Commons close-up finger snapping videos (.ogv, .gif)
3. DeepMind Kinetics-600 (AWS Open Data s3://kinetics/600/):
   - Positive: `600/val/finger snapping.tar.gz` (full val split) + streamed clips from `600/train/finger snapping.tar.gz`
   - Negative (hard-negative hand actions): streamed clips from `600/val/` across 8 hand-action categories:
     `counting money`, `drumming fingers`, `twiddling fingers`, `rock scissors paper`,
     `sign language interpreting`, `waving hand`, `clapping`, `cracking knuckles`
"""

import os
import sys
import json
import tarfile
import urllib.request
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
POS_DIR = ROOT / "data" / "raw" / "co_bung_tay"
NEG_DIR = ROOT / "data" / "raw" / "khong_bung_tay"
META_PATH = ROOT / "data" / "raw" / "sources_manifest.json"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BungTayDatasetBuilder/1.0"


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size} bytes)")
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"[OK] Downloaded {dest.name} ({len(data)/1e6:.2f} MB)")
        return True
    except Exception as exc:
        print(f"[WARN] Failed {url}: {exc}")
        return False


def stream_tar_videos(url: str, out_dir: Path, prefix: str, max_videos: int = 50) -> list[dict]:
    """Stream a remote .tar.gz archive and extract up to `max_videos` video files without downloading the entire archive."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob(f"{prefix}__*.mp4"))
    if len(existing) >= max_videos:
        print(f"[SKIP] {prefix}: already have {len(existing)} videos")
        return [{"file": str(p.relative_to(ROOT)), "source": url, "category": prefix} for p in existing]

    saved = []
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"[STREAM] Opening {url} (target={max_videos} videos)...")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            with tarfile.open(fileobj=resp, mode="r|gz") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    ext = Path(member.name).suffix.lower()
                    if ext not in (".mp4", ".mkv", ".webm", ".avi", ".mov"):
                        continue
                    base = Path(member.name).name
                    safe_name = f"{prefix}__{base}"
                    out_path = out_dir / safe_name
                    if not out_path.exists() or out_path.stat().st_size == 0:
                        fobj = tar.extractfile(member)
                        if fobj is None:
                            continue
                        data = fobj.read()
                        if len(data) < 4096:
                            continue
                        out_path.write_bytes(data)
                    saved.append({
                        "file": str(out_path.relative_to(ROOT)),
                        "source": url,
                        "category": prefix,
                        "size_bytes": out_path.stat().st_size,
                    })
                    if len(saved) >= max_videos:
                        break
    except Exception as exc:
        print(f"[WARN] Stream interrupted for {prefix} after {len(saved)} videos: {exc}")

    print(f"[OK] Extracted {len(saved)} videos for {prefix}")
    return saved


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    POS_DIR.mkdir(parents=True, exist_ok=True)
    NEG_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {"positive": [], "negative": []}

    # 1. MediaPipe HandLandmarker task bundle
    mp_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    download_file(mp_url, MODELS_DIR / "hand_landmarker.task", timeout=60)

    # 2. Wikimedia Commons close-up finger snapping videos
    wikimedia_clips = [
        ("wikimedia_snapping_fingers.ogv", "https://upload.wikimedia.org/wikipedia/commons/5/5e/Snapping_fingers.ogv"),
        ("wikimedia_alt_finger_snap.ogv", "https://upload.wikimedia.org/wikipedia/commons/d/d1/Alt_Finger_Snap.ogv"),
        ("wikimedia_finger_snap.ogv", "https://upload.wikimedia.org/wikipedia/commons/a/ad/Finger_snap.ogv"),
        ("wikimedia_impact_frame.gif", "https://upload.wikimedia.org/wikipedia/commons/2/21/Finger_snapping_impact_frame.gif"),
    ]
    for fname, url in wikimedia_clips:
        dest = POS_DIR / fname
        if download_file(url, dest, timeout=30):
            manifest["positive"].append({
                "file": str(dest.relative_to(ROOT)),
                "source": url,
                "category": "wikimedia_closeup_snap",
                "size_bytes": dest.stat().st_size,
            })

    # Stream all Kinetics-600 tarballs concurrently (10x faster over multi-connection HTTP!)
    stream_jobs = [
        ("https://s3.amazonaws.com/kinetics/600/val/finger%20snapping.tar.gz", POS_DIR, "k600_val_finger_snapping", 100, "positive"),
        ("https://s3.amazonaws.com/kinetics/600/train/finger%20snapping.tar.gz", POS_DIR, "k600_train_finger_snapping", 130, "positive"),
    ]
    neg_categories = [
        ("counting money", 28),
        ("drumming fingers", 28),
        ("twiddling fingers", 28),
        ("rock scissors paper", 28),
        ("sign language interpreting", 28),
        ("waving hand", 28),
        ("clapping", 28),
        ("cracking knuckles", 28),
    ]
    for cat, count in neg_categories:
        encoded = urllib.parse.quote(cat)
        url = f"https://s3.amazonaws.com/kinetics/600/val/{encoded}.tar.gz"
        prefix = "k600_val_" + cat.replace(" ", "_")
        stream_jobs.append((url, NEG_DIR, prefix, count, "negative"))

    with ThreadPoolExecutor(max_workers=10) as pool:
        fut_map = {
            pool.submit(stream_tar_videos, url, out_dir, prefix, cnt): split_key
            for (url, out_dir, prefix, cnt, split_key) in stream_jobs
        }
        for fut in as_completed(fut_map):
            split_key = fut_map[fut]
            items = fut.result()
            manifest[split_key].extend(items)
            print(f"[DONE] {split_key} batch (+{len(items)} clips)", flush=True)

    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SUMMARY ===")
    print(f"Positive videos: {len(manifest['positive'])}")
    print(f"Negative videos: {len(manifest['negative'])}")
    print(f"Manifest saved to: {META_PATH}")


if __name__ == "__main__":
    main()
