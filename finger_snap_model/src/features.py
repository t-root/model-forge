"""
Feature extraction & MediaPipe HandLandmarker wrapper for Finger Snap Recognition.

Provides:
1. Canonical 3D palm-aligned coordinate normalization (invariant to translation,
   camera distance/scale, 3D palm rotation, and Left/Right handedness).
2. Per-frame biomechanical features (86 dims): canonical coordinates + key thumb/middle/palm
   distances + extension asymmetries + joint curl cosines.
3. FPS-invariant temporal window feature extraction over a 0.60s window resampled to
   L=12 uniform steps (50ms/step), capturing causal pre-snap pinch -> rapid flick -> palm strike.
"""

from __future__ import annotations
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

WINDOW_SECONDS = 0.60
NUM_STEPS = 12  # 50ms per step


def _angle_cos(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Cosine of angle ABC at vertex b."""
    u = a - b
    v = c - b
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-6 or nv < 1e-6:
        return 0.0
    return float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))


def canonicalize_landmarks(pts: np.ndarray, is_left_hand: bool = False) -> tuple[np.ndarray, float]:
    """
    Transform raw (21, 3) MediaPipe normalized/world landmarks into a canonical
    3D palm coordinate frame:
      - Origin at wrist (landmark 0)
      - Scale = mean distance from wrist to MCPs (5, 9, 17)
      - Y-axis: wrist (0) -> middle MCP (9)
      - X-axis: orthogonalized index MCP (5) -> pinky MCP (17), mirrored for left hand
      - Z-axis: palm normal (X cross Y)
    Returns (canonical_pts [21, 3], palm_scale).
    """
    pts = np.asarray(pts, dtype=np.float32)
    wrist = pts[0]
    centered = pts - wrist

    d05 = float(np.linalg.norm(centered[5]))
    d09 = float(np.linalg.norm(centered[9]))
    d017 = float(np.linalg.norm(centered[17]))
    palm_scale = (d05 + d09 + d017) / 3.0
    if palm_scale < 1e-5:
        palm_scale = 1e-5

    scaled = centered / palm_scale

    # Build orthonormal palm basis
    ey = scaled[9].copy()
    ny = float(np.linalg.norm(ey))
    if ny < 1e-5:
        ey = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    else:
        ey /= ny

    across = scaled[17] - scaled[5]
    # Project out ey component
    ex = across - np.dot(across, ey) * ey
    nx = float(np.linalg.norm(ex))
    if nx < 1e-5:
        ex = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        ex /= nx

    if is_left_hand:
        ex = -ex

    ez = np.cross(ex, ey)
    nz = float(np.linalg.norm(ez))
    if nz > 1e-5:
        ez /= nz

    basis = np.stack([ex, ey, ez], axis=1)  # (3, 3)
    canon = scaled @ basis  # (21, 3)
    return canon.astype(np.float32), float(palm_scale)


def extract_frame_features(pts: np.ndarray, is_left_hand: bool = False) -> np.ndarray:
    """
    Compute 86-dim invariant per-frame biomechanical feature vector from (21, 3) landmarks.
    Layout:
      [0:60]  canonical 3D coords of landmarks 1..20 (60)
      [60:81] 21 key biomechanical distances & ratios:
              0: d(4, 12)  thumb_tip <-> middle_tip (primary snap pinch)
              1: d(4, 8)   thumb_tip <-> index_tip
              2: d(4, 16)  thumb_tip <-> ring_tip
              3: d(4, 20)  thumb_tip <-> pinky_tip
              4: d(4, 11)  thumb_tip <-> middle_dip
              5: d(4, 10)  thumb_tip <-> middle_pip
              6: d(4, 7)   thumb_tip <-> index_dip
              7: d(12, 2)  middle_tip <-> thumb_mcp (thenar strike target!)
              8: d(12, 1)  middle_tip <-> thumb_cmc (thenar base!)
              9: d(12, 0)  middle_tip <-> wrist
             10: d(12, 5)  middle_tip <-> index_mcp
             11: d(12, 9)  middle_tip <-> middle_mcp
             12: d(16, 2)  ring_tip <-> thumb_mcp
             13: d(4, 0)   thumb extension
             14: d(8, 0)   index extension
             15: d(16, 0)  ring extension
             16: d(20, 0)  pinky extension
             17: d(8, 0) - d(12, 0)   index vs middle extension asymmetry
             18: d(4, 0) - d(12, 0)   thumb vs middle extension asymmetry
             19: d(12, 0) - d(16, 0)  middle vs ring extension diff
             20: d(4, 9)   thumb_tip <-> middle_mcp
      [81:86] 5 finger curl cosines (thumb, index, middle, ring, pinky)
    """
    canon, _ = canonicalize_landmarks(pts, is_left_hand=is_left_hand)
    coords_flat = canon[1:].reshape(-1)  # 60

    def dist(i: int, j: int) -> float:
        return float(np.linalg.norm(canon[i] - canon[j]))

    d_4_12 = dist(4, 12)
    d_4_8 = dist(4, 8)
    d_4_16 = dist(4, 16)
    d_4_20 = dist(4, 20)
    d_4_11 = dist(4, 11)
    d_4_10 = dist(4, 10)
    d_4_7 = dist(4, 7)
    d_12_2 = dist(12, 2)
    d_12_1 = dist(12, 1)
    d_12_0 = dist(12, 0)
    d_12_5 = dist(12, 5)
    d_12_9 = dist(12, 9)
    d_16_2 = dist(16, 2)
    d_4_0 = dist(4, 0)
    d_8_0 = dist(8, 0)
    d_16_0 = dist(16, 0)
    d_20_0 = dist(20, 0)
    asym_idx_mid = d_8_0 - d_12_0
    asym_thb_mid = d_4_0 - d_12_0
    asym_mid_rng = d_12_0 - d_16_0
    d_4_9 = dist(4, 9)

    dists = np.array([
        d_4_12, d_4_8, d_4_16, d_4_20,
        d_4_11, d_4_10, d_4_7,
        d_12_2, d_12_1, d_12_0, d_12_5, d_12_9, d_16_2,
        d_4_0, d_8_0, d_16_0, d_20_0,
        asym_idx_mid, asym_thb_mid, asym_mid_rng, d_4_9,
    ], dtype=np.float32)

    curls = np.array([
        _angle_cos(canon[1], canon[2], canon[4]),
        _angle_cos(canon[5], canon[6], canon[8]),
        _angle_cos(canon[9], canon[10], canon[12]),
        _angle_cos(canon[13], canon[14], canon[16]),
        _angle_cos(canon[17], canon[18], canon[20]),
    ], dtype=np.float32)

    return np.concatenate([coords_flat, dists, curls], axis=0)


# Key indices inside the 86-dim frame vector
IDX_D_4_12 = 60
IDX_D_4_8 = 61
IDX_D_4_16 = 62
IDX_D_4_11 = 64
IDX_D_12_2 = 67
IDX_D_12_1 = 68
IDX_D_12_0 = 69
IDX_D_4_0 = 73
IDX_D_8_0 = 74
IDX_ASYM_IDX_MID = 77
IDX_ASYM_THB_MID = 78
IDX_CURL_THUMB = 81
IDX_CURL_INDEX = 82
IDX_CURL_MIDDLE = 83


def resample_window(times: np.ndarray, frame_feats: np.ndarray, wrist_xy: np.ndarray,
                    t_start: float, window_sec: float = WINDOW_SECONDS,
                    num_steps: int = NUM_STEPS) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """
    Linearly interpolate frame features and wrist positions onto `num_steps` uniform
    timestamps in [t_start, t_start + window_sec].
    Returns None if fewer than 4 observed hand detections exist inside the window or
    there is a tracking gap > 0.25s.
    """
    t_end = t_start + window_sec
    mask = (times >= t_start - 1e-4) & (times <= t_end + 1e-4)
    if int(np.sum(mask)) < 4:
        return None
    sub_t = times[mask]
    if (sub_t[-1] - sub_t[0]) < window_sec * 0.55:
        return None
    if np.max(np.diff(sub_t)) > 0.26:
        return None

    sub_f = frame_feats[mask]
    sub_w = wrist_xy[mask]
    target_t = np.linspace(sub_t[0], sub_t[-1], num_steps, dtype=np.float32)

    interp_f = np.empty((num_steps, sub_f.shape[1]), dtype=np.float32)
    for d in range(sub_f.shape[1]):
        interp_f[:, d] = np.interp(target_t, sub_t, sub_f[:, d])

    interp_w = np.empty((num_steps, sub_w.shape[1]), dtype=np.float32)
    for d in range(sub_w.shape[1]):
        interp_w[:, d] = np.interp(target_t, sub_t, sub_w[:, d])

    return interp_f, interp_w


def extract_window_features(seq_feats: np.ndarray, wrist_seq: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Convert a resampled (NUM_STEPS=12, 86) sequence into a rich fixed-length feature vector
    for temporal finger-snap classification.

    Includes:
      1. Full 12-step trajectories of 10 core snap signals (120 dims)
      2. First-order step velocities (diff) of those 10 core signals: max, min, std, argmax-pos (40 dims)
      3. Causal snap transition features (pre-snap pinch -> rapid flick -> palm strike) (18 dims)
      4. Global window summary stats (mean, std, min, max, delta_half) across all 86 frame features (86*5 = 430 dims)
      5. Wrist motion stability features (3 dims)
    Total = 611 dims.
    """
    L, D = seq_feats.shape
    core_indices = [
        IDX_D_4_12, IDX_D_4_11, IDX_D_4_8, IDX_D_4_16,
        IDX_D_12_2, IDX_D_12_1, IDX_D_12_0,
        IDX_ASYM_IDX_MID, IDX_ASYM_THB_MID, IDX_CURL_MIDDLE, IDX_CURL_THUMB,
    ]
    core_traj = seq_feats[:, core_indices]  # (12, 11)
    core_flat = core_traj.reshape(-1)       # 132

    vel = np.diff(core_traj, axis=0)        # (11, 11)
    vel_max = np.max(vel, axis=0)
    vel_min = np.min(vel, axis=0)
    vel_std = np.std(vel, axis=0)
    vel_argmax = np.argmax(np.abs(vel), axis=0).astype(np.float32) / max(1, L - 2)
    vel_stats = np.concatenate([vel_max, vel_min, vel_std, vel_argmax], axis=0)  # 44

    # Causal biomechanical transitions (pre-snap pinch -> opposing thumb-out / middle-in snap impulse!)
    d412 = seq_feats[:, IDX_D_4_12]
    d411 = seq_feats[:, IDX_D_4_11]
    d416 = seq_feats[:, IDX_D_4_16]
    d48 = seq_feats[:, IDX_D_4_8]
    d12_2 = seq_feats[:, IDX_D_12_2]
    d12_1 = seq_feats[:, IDX_D_12_1]
    d12_0 = seq_feats[:, IDX_D_12_0]
    d4_0 = seq_feats[:, IDX_D_4_0]
    asym_idx = seq_feats[:, IDX_ASYM_IDX_MID]
    asym_thb = seq_feats[:, IDX_ASYM_THB_MID]  # d(4,0) - d(12,0): ~0 at pinch, jumps +0.4..+1.0 at snap!
    curl_m = seq_feats[:, IDX_CURL_MIDDLE]

    # Effective pinch distance (thumb tip 4 to middle tip 12, DIP 11, or ring tip 16)
    pinch_curve = np.minimum(np.minimum(d412, d411), d416 * 1.05)
    pinch_min_idx = int(np.argmin(pinch_curve[:-2]))
    pinch_min_val = float(pinch_curve[pinch_min_idx])

    post_slice = slice(pinch_min_idx + 1, L)
    post_d412_max = float(np.max(d412[post_slice]))
    post_d12_2_min = float(np.min(d12_2[post_slice]))
    post_d12_0_min = float(np.min(d12_0[post_slice]))
    pre_d12_2_at_pinch = float(d12_2[pinch_min_idx])
    pre_d12_0_at_pinch = float(d12_0[pinch_min_idx])
    post_asym_idx_max = float(np.max(asym_idx[post_slice]))
    post_asym_thb_max = float(np.max(asym_thb[post_slice]))
    jump_asym_thb = post_asym_thb_max - float(asym_thb[pinch_min_idx])

    # Step-wise opposing-direction snap impulse:
    # Simultaneous (+delta d412 >= 0) AND (-delta d12_0 > 0) AND (+delta asym_thb > 0)!
    dd412 = np.diff(d412)
    dd12_0 = np.diff(d12_0)
    dd12_2 = np.diff(d12_2)
    dasym_thb = np.diff(asym_thb)
    # Also 2-step (100ms) and 3-step (150ms) differences for slightly slower snaps
    dd412_2 = d412[2:] - d412[:-2]
    dd12_0_2 = d12_0[2:] - d12_0[:-2]
    dd12_2_2 = d12_2[2:] - d12_2[:-2]
    dasym_thb_2 = asym_thb[2:] - asym_thb[:-2]

    opposing_1step = np.maximum(0.0, dd412) * np.maximum(0.0, -dd12_0)
    opposing_2step = np.maximum(0.0, dd412_2) * np.maximum(0.0, -dd12_0_2)
    strike_2step = np.maximum(0.0, dasym_thb_2) * np.maximum(0.0, -dd12_2_2)

    # 3D canonical fingertip speeds
    p_thumb = seq_feats[:, 9:12]
    p_index = seq_feats[:, 21:24]
    p_middle = seq_feats[:, 33:36]
    spd_thumb = np.linalg.norm(np.diff(p_thumb, axis=0), axis=1)
    spd_index = np.linalg.norm(np.diff(p_index, axis=0), axis=1)
    spd_middle = np.linalg.norm(np.diff(p_middle, axis=0), axis=1)
    rel_spd_mid_vs_idx = float(np.max(spd_middle) / (np.mean(spd_index) + 0.05))

    half = L // 2
    causal_feats = np.array([
        pinch_min_val,
        float(pinch_min_idx) / L,
        post_d412_max - pinch_min_val,
        pre_d12_2_at_pinch - post_d12_2_min,
        pre_d12_0_at_pinch - post_d12_0_min,
        post_d12_2_min,
        float(np.min(d12_1[post_slice])),
        post_d12_0_min,
        post_asym_idx_max,
        post_asym_idx_max - float(asym_idx[pinch_min_idx]),
        post_asym_thb_max,
        jump_asym_thb,
        float(np.max(opposing_1step)),
        float(np.max(opposing_2step)),
        float(np.max(strike_2step)),
        float(np.max(dasym_thb_2)),
        float(np.min(dd12_0_2)),
        float(np.min(dd12_2_2)),
        float(np.max(np.diff(d412[pinch_min_idx:]))),
        float(np.min(np.diff(d12_2[pinch_min_idx:]))),
        float(np.max(spd_middle)),
        float(np.max(spd_thumb)),
        rel_spd_mid_vs_idx,
        float(np.min(d416)),
        float(np.min(d48)),
        float(np.max(d4_0[post_slice])),
        float(np.mean(d412[half:]) - np.mean(d412[:half])),
        float(np.mean(d12_2[half:]) - np.mean(d12_2[:half])),
        float(np.mean(asym_thb[half:]) - np.mean(asym_thb[:half])),
        float(np.mean(curl_m[half:]) - np.mean(curl_m[:half])),
    ], dtype=np.float32)

    # Global summary stats across all 86 frame features
    f_mean = np.mean(seq_feats, axis=0)
    f_std = np.std(seq_feats, axis=0)
    f_min = np.min(seq_feats, axis=0)
    f_max = np.max(seq_feats, axis=0)
    f_delta = np.mean(seq_feats[half:], axis=0) - np.mean(seq_feats[:half], axis=0)
    global_stats = np.concatenate([f_mean, f_std, f_min, f_max, f_delta], axis=0)  # 430

    if wrist_seq is not None and len(wrist_seq) == L:
        w_vel = np.linalg.norm(np.diff(wrist_seq, axis=0), axis=1)
        wrist_feats = np.array([
            float(np.mean(w_vel)),
            float(np.max(w_vel)),
            float(np.linalg.norm(wrist_seq[-1] - wrist_seq[0])),
        ], dtype=np.float32)
    else:
        wrist_feats = np.zeros(3, dtype=np.float32)

    return np.concatenate([core_flat, vel_stats, causal_feats, global_stats, wrist_feats], axis=0)


def heuristic_snap_kinematic_score(seq_feats: np.ndarray) -> float:
    """
    Biomechanically specific snap impulse score (used ONLY to localize snap anchors
    inside 10s positive Kinetics bags during MIL initialization).
    Specifically rewards the opposing-direction snap signature:
      1. Pre-snap pinch: thumb tip (4) close to middle tip/DIP (12/11) or ring tip (16)
         while middle finger is initially extended (`d(12,0) > 1.05`).
      2. Snap release & palm strike AFTER pinch:
         - Middle finger plunges inward toward thumb base (`d(12,2)` drops to <0.45, `d(12,0)` drops)
         - Thumb stays extended while middle curls (`asym_thb = d(4,0) - d(12,0)` jumps sharply positive!)
         - Thumb & middle separate (`d(4,12)` increases)
    Unlike opening/closing a fist, where thumb and middle move in the SAME radial direction!
    """
    L = seq_feats.shape[0]
    d412 = seq_feats[:, IDX_D_4_12]
    d411 = seq_feats[:, IDX_D_4_11]
    d416 = seq_feats[:, IDX_D_4_16]
    d12_2 = seq_feats[:, IDX_D_12_2]
    d12_0 = seq_feats[:, IDX_D_12_0]
    asym_thb = seq_feats[:, IDX_ASYM_THB_MID]
    asym_idx = seq_feats[:, IDX_ASYM_IDX_MID]

    pinch = np.minimum(np.minimum(d412, d411), d416 * 1.05)
    best_score = 0.0
    for p_idx in range(L - 2):
        p_val = float(pinch[p_idx])
        if p_val > 0.75:
            continue
        s_pinch = max(0.0, 0.80 - p_val)  # higher when tightly pinched (0.08..0.35 -> 0.45..0.72)

        # Look 1..5 steps (50ms..250ms) ahead for the snap strike
        end_k = min(L, p_idx + 6)
        post_d412 = float(np.max(d412[p_idx + 1:end_k]))
        post_d12_2 = float(np.min(d12_2[p_idx + 1:end_k]))
        post_d12_0 = float(np.min(d12_0[p_idx + 1:end_k]))
        post_asym_thb = float(np.max(asym_thb[p_idx + 1:end_k]))
        post_asym_idx = float(np.max(asym_idx[p_idx + 1:end_k]))

        sep_gain = max(0.0, post_d412 - float(d412[p_idx]))
        inward_drop_0 = max(0.0, float(d12_0[p_idx]) - post_d12_0)
        inward_drop_2 = max(0.0, float(d12_2[p_idx]) - post_d12_2)
        thenar_proximity = max(0.0, 0.65 - post_d12_2)
        thb_mid_jump = max(0.0, post_asym_thb - float(asym_thb[p_idx]))

        # Opposing motion requirement: middle plunges inward AND thumb-vs-middle asymmetry jumps!
        impulse = (inward_drop_0 + inward_drop_2 + thenar_proximity) * (0.4 + thb_mid_jump + 0.5 * sep_gain)
        cand = s_pinch * (impulse + 0.25 * max(0.0, post_asym_idx))
        if cand > best_score:
            best_score = cand

    return float(best_score)


class MediaPipeHandExtractor:
    """Thin wrapper around MediaPipe 1.2+ HandLandmarker for video/image sequences."""

    def __init__(self, model_path: str | Path, max_hands: int = 2, min_conf: float = 0.45):
        self.model_path = str(model_path)
        self.max_hands = max_hands
        self.min_conf = min_conf

    def extract_video_tracks(self, video_path: str | Path, max_fps: float = 30.0) -> list[dict]:
        """
        Process a video (or animated GIF) and return tracked hand trajectories per hand slot.
        Each returned track dict has:
          - 'hand_label': 'Right' or 'Left'
          - 'times': (N,) float32 seconds
          - 'frame_indices': (N,) int32
          - 'landmarks': (N, 21, 3) float32 normalized image coords (x,y in [0,1], z scaled)
          - 'world_landmarks': (N, 21, 3) float32 metric 3D coords
          - 'frame_features': (N, 86) float32
          - 'wrist_xy': (N, 2) float32 palm-normalized wrist motion
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 1.0 or fps > 240.0:
            fps = 25.0

        step = max(1, int(round(fps / max_fps))) if fps > max_fps * 1.15 else 1

        base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=self.max_hands,
            min_hand_detection_confidence=self.min_conf,
            min_hand_presence_confidence=self.min_conf,
            min_tracking_confidence=self.min_conf,
        )

        # Group detections into Left / Right tracks (splitting if time gap > 0.4s)
        raw_by_side: dict[str, list[tuple[float, int, np.ndarray, np.ndarray]]] = {"Left": [], "Right": []}

        with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
            frame_idx = 0
            last_ts_ms = -1
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                if frame_idx % step != 0:
                    frame_idx += 1
                    continue

                t_sec = frame_idx / fps
                ts_ms = int(round(t_sec * 1000.0))
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                # Upscale very small videos (like 288p) slightly so MediaPipe detects fingers accurately
                h, w = frame_bgr.shape[:2]
                if max(h, w) < 420:
                    scale = 480.0 / max(h, w)
                    frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
                    h, w = frame_bgr.shape[:2]

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                res = landmarker.detect_for_video(mp_img, ts_ms)

                if res.hand_landmarks:
                    # Aspect-corrected 3D coordinates so X and Y have identical pixel scale!
                    aspect = float(w) / float(max(1, h))
                    seen_sides = set()
                    for h_i, lm_list in enumerate(res.hand_landmarks):
                        side = "Right"
                        if h_i < len(res.handedness) and res.handedness[h_i]:
                            side = res.handedness[h_i][0].category_name or "Right"
                        # If two hands have same label in one frame, disambiguate
                        key = side if side not in seen_sides else f"{side}_2"
                        seen_sides.add(key)
                        raw_by_side.setdefault(key, [])

                        pts_img = np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in lm_list], dtype=np.float32)
                        if h_i < len(res.hand_world_landmarks) and res.hand_world_landmarks[h_i]:
                            w_list = res.hand_world_landmarks[h_i]
                            pts_world = np.array([[lm.x, lm.y, lm.z] for lm in w_list], dtype=np.float32)
                        else:
                            pts_world = pts_img.copy()

                        raw_by_side[key].append((t_sec, frame_idx, pts_img, pts_world))

                frame_idx += 1

        cap.release()

        tracks = []
        for key, items in raw_by_side.items():
            if len(items) < 4:
                continue
            is_left = key.startswith("Left")
            # Split into contiguous sub-tracks whenever gap > 0.35s
            segments: list[list] = [[items[0]]]
            for item in items[1:]:
                if item[0] - segments[-1][-1][0] > 0.35:
                    segments.append([item])
                else:
                    segments[-1].append(item)

            for seg in segments:
                if len(seg) < 4:
                    continue
                times = np.array([x[0] for x in seg], dtype=np.float32)
                f_idxs = np.array([x[1] for x in seg], dtype=np.int32)
                lms = np.stack([x[2] for x in seg], axis=0)
                wlms = np.stack([x[3] for x in seg], axis=0)

                feats = np.stack([extract_frame_features(lms[i], is_left_hand=is_left) for i in range(len(seg))], axis=0)
                # Palm-scaled wrist XY
                palm_scales = np.mean([
                    np.linalg.norm(lms[:, 5] - lms[:, 0], axis=1),
                    np.linalg.norm(lms[:, 9] - lms[:, 0], axis=1),
                    np.linalg.norm(lms[:, 17] - lms[:, 0], axis=1),
                ], axis=0) + 1e-5
                wrist_xy = lms[:, 0, :2] / palm_scales[:, None]

                tracks.append({
                    "hand_label": "Left" if is_left else "Right",
                    "times": times,
                    "frame_indices": f_idxs,
                    "landmarks": lms,
                    "world_landmarks": wlms,
                    "frame_features": feats,
                    "wrist_xy": wrist_xy,
                    "fps": float(fps),
                })

        return tracks
