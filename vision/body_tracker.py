"""
vision/body_tracker.py
Real-time 33-keypoint human body pose tracking using MediaPipe PoseLandmarker Lite
with One Euro temporal smoothing and objective posture/orientation estimation.
"""

import time
from typing import List, Optional, Tuple

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from temporal_filter import OneEuroFilter, SlidingWindowVelocity
from vision.models import BodyPose
from vision.runtime import MODELS_DIR

# Anatomically grouped skeleton edges for crisp visualization
BODY_SKELETON_CONNECTIONS: List[Tuple[int, int]] = [
    # Head & neck proxy (nose to shoulder center handled in renderer, plus face anchors)
    (7, 2), (2, 0), (0, 5), (5, 8),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15), (15, 17), (15, 19),
    # Right arm
    (12, 14), (14, 16), (16, 18), (16, 20),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32),
]

CORE_KEYPOINT_INDICES = {0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}


class BodyTracker:
    """Tracks 33 body keypoints smoothly and reports objective posture metadata."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = str(model_path or (MODELS_DIR / "pose_landmarker_lite.task"))
        self._detector: Optional[vision.PoseLandmarker] = None
        self._last_ts_ms = 0
        self._filters = [OneEuroFilter(freq=30.0, mincutoff=1.1, beta=0.015) for _ in range(33)]
        self._motion_vel = SlidingWindowVelocity(window_size=6)
        self.last_error: str = ""
        self._init_detector()

    def _init_detector(self) -> None:
        try:
            base = mp_python.BaseOptions(model_asset_path=self.model_path)
            opts = vision.PoseLandmarkerOptions(
                base_options=base,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._detector = vision.PoseLandmarker.create_from_options(opts)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            print(f"[BODY WARN] Failed to initialize PoseLandmarker: {self.last_error}")
            self._detector = None

    @property
    def is_available(self) -> bool:
        return self._detector is not None

    def close(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None

    def process(self, frame_rgb: np.ndarray, min_confidence: float = 0.45) -> BodyPose:
        if self._detector is None or frame_rgb is None:
            return BodyPose(present=False)

        now = time.perf_counter()
        ts_ms = int(now * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        try:
            res = self._detector.detect_for_video(mp_img, ts_ms)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return BodyPose(present=False)

        if not res or not res.pose_landmarks:
            return BodyPose(present=False)

        raw = res.pose_landmarks[0]
        kps: List[Tuple[float, float, float]] = []
        vis: List[float] = []
        core_vis = []

        for idx, lm in enumerate(raw):
            v = float(getattr(lm, "visibility", 1.0))
            vis.append(v)
            if idx in CORE_KEYPOINT_INDICES:
                core_vis.append(v)
            if v < 0.30 and self._filters[idx].x_prev is not None:
                prev = self._filters[idx].x_prev
                kps.append((float(prev[0]), float(prev[1]), float(prev[2])))
            else:
                arr = np.array([lm.x, lm.y, lm.z], dtype=np.float32)
                flt = self._filters[idx].filter(arr, timestamp=now)
                kps.append((float(flt[0]), float(flt[1]), float(flt[2])))

        mean_conf = float(np.mean(core_vis)) if core_vis else 0.0
        if mean_conf < min_confidence:
            return BodyPose(present=False, confidence=round(mean_conf, 2))

        # Orientation from shoulders (11=left, 12=right)
        l_sh, r_sh = kps[11], kps[12]
        z_diff = l_sh[2] - r_sh[2]
        if z_diff > 0.12:
            orientation = "Turned Left"
        elif z_diff < -0.12:
            orientation = "Turned Right"
        else:
            orientation = "Facing Front"

        # Objective posture label
        l_wr_vis, r_wr_vis = vis[15], vis[16]
        l_up = (l_wr_vis >= 0.45) and (kps[15][1] < l_sh[1])
        r_up = (r_wr_vis >= 0.45) and (kps[16][1] < r_sh[1])
        legs_vis = (vis[25] >= 0.45 or vis[26] >= 0.45) and (vis[27] >= 0.40 or vis[28] >= 0.40)

        if l_up and r_up:
            posture_label = "Arms Raised"
        elif l_up or r_up:
            posture_label = "One Arm Raised"
        elif legs_vis:
            posture_label = "Full Body Tracked"
        else:
            posture_label = "Upper Body Tracked"

        # Motion state from shoulder midpoint + wrist movement
        sh_mid = (0.5 * (l_sh[0] + r_sh[0]), 0.5 * (l_sh[1] + r_sh[1]))
        vel = self._motion_vel.update(sh_mid, timestamp=now)
        motion_state = "Active Motion" if vel > 0.12 else "Still"

        return BodyPose(
            present=True,
            confidence=round(mean_conf, 2),
            keypoints_norm=kps,
            visibility=vis,
            orientation=orientation,
            posture_label=posture_label,
            motion_state=motion_state,
        )
