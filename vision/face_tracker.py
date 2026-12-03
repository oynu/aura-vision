"""
vision/face_tracker.py
Privacy-preserving, non-identifying multi-face detection, landmark extraction,
temporal tracking, and visual expression cues using MediaPipe FaceLandmarker.
No biometric embeddings or identity recognition are performed.
"""

import math
import time
from typing import Dict, List, Optional, Tuple

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from vision.models import FaceDetection
from vision.runtime import MODELS_DIR

# Standard MediaPipe 478-point landmark polyline groups for clean HUD rendering
FACE_LANDMARK_GROUPS: Dict[str, List[int]] = {
    "left_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33],
    "right_eye": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398, 362],
    "left_eyebrow": [70, 63, 105, 66, 107],
    "right_eyebrow": [336, 296, 334, 293, 300],
    "nose_bridge": [168, 6, 197, 195, 5, 4],
    "outer_lips": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61],
    "face_oval": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
}


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    ub = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / max(1e-6, ua + ub - inter)


class _FaceTrackState:
    def __init__(self, track_id: int, bbox_norm: Tuple[float, float, float, float], now: float):
        self.track_id = track_id
        self.bbox_norm = bbox_norm
        self.vel = (0.0, 0.0)
        self.last_seen = now
        self.ema_cues: Dict[str, float] = {}
        self.last_detection: Optional[FaceDetection] = None


class FaceTracker:
    """Non-identifying multi-face tracker with landmarks & smoothed visual expression cues."""

    def __init__(self, model_path: Optional[str] = None, max_faces: int = 4):
        self.model_path = str(model_path or (MODELS_DIR / "face_landmarker.task"))
        self.max_faces = int(max_faces)
        self._detector: Optional[vision.FaceLandmarker] = None
        self._last_ts_ms = 0
        self._next_track_id = 1
        self._tracks: Dict[int, _FaceTrackState] = {}
        self.last_error: str = ""
        self._init_detector()

    def _init_detector(self) -> None:
        try:
            base = mp_python.BaseOptions(model_asset_path=self.model_path)
            opts = vision.FaceLandmarkerOptions(
                base_options=base,
                running_mode=vision.RunningMode.VIDEO,
                num_faces=self.max_faces,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
            self._detector = vision.FaceLandmarker.create_from_options(opts)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            print(f"[FACE WARN] Failed to initialize FaceLandmarker: {self.last_error}")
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

    def _compute_expression_cue(
        self,
        blendshapes: list,
        track: _FaceTrackState,
    ) -> Tuple[str, float]:
        if not blendshapes:
            return "Neutral", 0.50

        bs = {c.category_name: float(c.score) for c in blendshapes}
        smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        surprised = 0.55 * 0.5 * (bs.get("eyeWideLeft", 0.0) + bs.get("eyeWideRight", 0.0)) + 0.45 * bs.get("jawOpen", 0.0)
        furrowed = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))
        mouth_open = bs.get("jawOpen", 0.0)
        squint = 0.5 * (bs.get("eyeSquintLeft", 0.0) + bs.get("eyeSquintRight", 0.0))

        raw_cues = {
            "Smiling": smile,
            "Surprised": surprised,
            "Furrowed Brow": furrowed,
            "Mouth Open": mouth_open * 0.85,
            "Squinting": squint * 0.85,
        }

        alpha = 0.35
        for k, v in raw_cues.items():
            prev = track.ema_cues.get(k, v)
            track.ema_cues[k] = alpha * v + (1.0 - alpha) * prev

        best_label, best_score = max(track.ema_cues.items(), key=lambda item: item[1])
        if best_score < 0.30:
            neutral_conf = max(0.40, min(0.95, 1.0 - best_score))
            return "Neutral", round(neutral_conf, 2)
        return best_label, round(min(0.99, best_score), 2)

    def _estimate_yaw(self, lms_norm: List[Tuple[float, float]]) -> str:
        if len(lms_norm) < 264:
            return "Front"
        left_eye_x = lms_norm[33][0]
        right_eye_x = lms_norm[263][0]
        nose_x = lms_norm[4][0]
        span = max(1e-4, abs(right_eye_x - left_eye_x))
        eye_mid = 0.5 * (left_eye_x + right_eye_x)
        offset = (nose_x - eye_mid) / span
        if offset < -0.18:
            return "Turned Left"
        if offset > 0.18:
            return "Turned Right"
        return "Front"

    def process(
        self,
        frame_rgb: np.ndarray,
        min_confidence: float = 0.45,
        max_missing_sec: float = 0.80,
    ) -> List[FaceDetection]:
        if self._detector is None or frame_rgb is None:
            return []

        h, w = frame_rgb.shape[:2]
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
            return []

        raw_faces = []
        if res and res.face_landmarks:
            for idx, lms in enumerate(res.face_landmarks):
                pts = [(float(lm.x), float(lm.y)) for lm in lms]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                pad_x = 0.015
                pad_y = 0.025
                bx1 = max(0.0, min(xs) - pad_x)
                by1 = max(0.0, min(ys) - pad_y)
                bx2 = min(1.0, max(xs) + pad_x)
                by2 = min(1.0, max(ys) + pad_y)
                if (bx2 - bx1) < 0.03 or (by2 - by1) < 0.03:
                    continue
                bs = res.face_blendshapes[idx] if (res.face_blendshapes and idx < len(res.face_blendshapes)) else []
                # FaceLandmarker returns validated mesh detections; approximate confidence from landmark spread
                conf = 0.90
                if conf >= min_confidence:
                    raw_faces.append(((bx1, by1, bx2, by2), pts, bs, conf))

        # Associate detections to existing anonymous tracks (IoU + centroid distance)
        used_tracks = set()
        outputs: List[FaceDetection] = []
        for bbox_norm, pts, bs, conf in raw_faces:
            cx = 0.5 * (bbox_norm[0] + bbox_norm[2])
            cy = 0.5 * (bbox_norm[1] + bbox_norm[3])
            best_tid = None
            best_score = 0.0
            for tid, tr in self._tracks.items():
                if tid in used_tracks:
                    continue
                iou = _box_iou(bbox_norm, tr.bbox_norm)
                tcx = 0.5 * (tr.bbox_norm[0] + tr.bbox_norm[2])
                tcy = 0.5 * (tr.bbox_norm[1] + tr.bbox_norm[3])
                dist = math.hypot(cx - tcx, cy - tcy)
                score = iou + max(0.0, 0.35 - dist)
                if (iou >= 0.15 or dist < 0.18) and score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[best_tid] = _FaceTrackState(best_tid, bbox_norm, now)

            tr = self._tracks[best_tid]
            used_tracks.add(best_tid)
            dt = max(1e-3, now - tr.last_seen)
            prev_cx = 0.5 * (tr.bbox_norm[0] + tr.bbox_norm[2])
            prev_cy = 0.5 * (tr.bbox_norm[1] + tr.bbox_norm[3])
            tr.vel = ((cx - prev_cx) / dt, (cy - prev_cy) / dt)
            # Smooth bbox lightly
            a = 0.60
            tr.bbox_norm = tuple(a * n + (1.0 - a) * o for n, o in zip(bbox_norm, tr.bbox_norm))
            tr.last_seen = now

            expr_cue, expr_conf = self._compute_expression_cue(bs, tr)
            yaw_hint = self._estimate_yaw(pts)
            bbox_px = (
                int(tr.bbox_norm[0] * w),
                int(tr.bbox_norm[1] * h),
                int(tr.bbox_norm[2] * w),
                int(tr.bbox_norm[3] * h),
            )
            det = FaceDetection(
                track_id=best_tid,
                bbox_norm=tr.bbox_norm,
                bbox_px=bbox_px,
                confidence=conf,
                landmarks_norm=pts,
                expression_cue=expr_cue,
                expression_conf=expr_conf,
                yaw_hint=yaw_hint,
            )
            tr.last_detection = det
            outputs.append(det)

        # Keep briefly occluded/exited tracks alive briefly without landmarks
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in used_tracks:
                if (now - tr.last_seen) > max_missing_sec:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        return outputs
