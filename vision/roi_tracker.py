"""
vision/roi_tracker.py
Robust Manual ROI Tracker combining KCF/CSRT, 4-state constant-velocity Kalman filter,
occlusion detection (e.g. passing across face/skin distractors), and expanded template
re-acquisition for small/fast targets (such as a fast-moving finger).
"""

from collections import deque
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from tracking_mode import create_opencv_tracker
from vision.models import ROIBoxState


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(1, aw * ah)
    ub = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(ua + ub - inter)


class RobustROITracker:
    """Occlusion-resilient manual focus ROI tracker with Kalman prediction + template re-lock."""

    def __init__(self, base_algo: str = "KCF"):
        self.base_algo = base_algo.upper()
        self.state = "IDLE"  # IDLE | TRACKING | OCCLUDED | LOST
        self.active = False
        self.bbox_xywh: Optional[Tuple[int, int, int, int]] = None
        self.trail: deque = deque(maxlen=40)

        self._tracker = None
        self._template_gray: Optional[np.ndarray] = None
        self._occluded_since: float = 0.0
        self._lost_since: float = 0.0

        # 4-state Kalman filter [cx, cy, vx, vy]
        self._kf = cv2.KalmanFilter(4, 2)
        self._kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)
        self._kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)
        self._kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.08
        self._kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.20

    def reset(self) -> None:
        self.state = "IDLE"
        self.active = False
        self.bbox_xywh = None
        self._tracker = None
        self._template_gray = None
        self.trail.clear()

    def init(self, frame_bgr: np.ndarray, roi_xywh: Tuple[int, int, int, int]) -> bool:
        if frame_bgr is None:
            return False
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = [int(v) for v in roi_xywh]
        x = max(0, min(fw - 12, x))
        y = max(0, min(fh - 12, y))
        w = max(12, min(fw - x, w))
        h = max(12, min(fh - y, h))

        algo = "CSRT" if (w > 48 and h > 48 and self.base_algo == "CSRT") else "KCF"
        try:
            self._tracker = create_opencv_tracker(algo)
            self._tracker.init(frame_bgr, (x, y, w, h))
        except Exception:
            self._tracker = None

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        self._template_gray = gray[y:y + h, x:x + w].copy()
        self.bbox_xywh = (x, y, w, h)
        self.state = "TRACKING"
        self.active = True
        self.trail.clear()

        cx, cy = float(x + w / 2.0), float(y + h / 2.0)
        self._kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        self._kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.trail.append((int(cx), int(cy)))
        return True

    def _template_score_at(self, gray: np.ndarray, box: Tuple[int, int, int, int]) -> float:
        if self._template_gray is None:
            return 0.0
        fh, fw = gray.shape[:2]
        x, y, w, h = box
        if w < 10 or h < 10 or x < 0 or y < 0 or x + w > fw or y + h > fh:
            return 0.0
        patch = gray[y:y + h, x:x + w]
        if patch.shape != self._template_gray.shape:
            patch = cv2.resize(patch, (self._template_gray.shape[1], self._template_gray.shape[0]))
        res = cv2.matchTemplate(patch, self._template_gray, cv2.TM_CCOEFF_NORMED)
        return float(res[0, 0])

    def _search_template(
        self,
        gray: np.ndarray,
        pred_cx: float,
        pred_cy: float,
        w: int,
        h: int,
        radius_mult: float = 3.5,
    ) -> Tuple[Optional[Tuple[int, int, int, int]], float]:
        if self._template_gray is None:
            return None, 0.0
        fh, fw = gray.shape[:2]
        th, tw = self._template_gray.shape[:2]
        half_w = max(70, int(w * radius_mult))
        half_h = max(70, int(h * radius_mult))
        sx1 = max(0, int(pred_cx - half_w))
        sy1 = max(0, int(pred_cy - half_h))
        sx2 = min(fw, int(pred_cx + half_w))
        sy2 = min(fh, int(pred_cy + half_h))
        if (sx2 - sx1) < tw + 2 or (sy2 - sy1) < th + 2:
            return None, 0.0

        search_roi = gray[sy1:sy2, sx1:sx2]
        res = cv2.matchTemplate(search_roi, self._template_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        bx = sx1 + max_loc[0]
        by = sy1 + max_loc[1]
        return (bx, by, tw, th), float(max_val)

    def update(
        self,
        frame_bgr: np.ndarray,
        face_boxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> ROIBoxState:
        if not self.active or self.bbox_xywh is None or frame_bgr is None:
            return self.get_state()

        now = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        x, y, w, h = self.bbox_xywh
        is_small = min(w, h) <= 36

        pred = self._kf.predict()
        pred_cx, pred_cy = float(pred[0, 0]), float(pred[1, 0])

        # Try OpenCV tracker first if currently TRACKING
        cand_box = None
        cand_corr = 0.0
        if self.state == "TRACKING" and self._tracker is not None:
            try:
                ok, tr_box = self._tracker.update(frame_bgr)
                if ok:
                    tx, ty, tw, th = [int(v) for v in tr_box]
                    tx = max(0, min(fw - tw, tx))
                    ty = max(0, min(fh - th, ty))
                    cand_box = (tx, ty, tw, th)
                    cand_corr = self._template_score_at(gray, cand_box)
            except Exception:
                cand_box = None

        overlaps_face = False
        check_box = cand_box or (int(pred_cx - w / 2), int(pred_cy - h / 2), w, h)
        for fb in (face_boxes_px or []):
            if _iou(check_box, fb) > 0.15:
                overlaps_face = True
                break

        # Re-search via template matching when small/fast or tracker drifted or occluded
        need_search = (
            cand_box is None
            or self.state == "OCCLUDED"
            or cand_corr < (0.48 if is_small else 0.42)
        )

        if need_search:
            rad = 4.5 if is_small else 3.2
            found_box, found_corr = self._search_template(gray, pred_cx, pred_cy, w, h, radius_mult=rad)
            reacquire_thresh = 0.56 if self.state == "OCCLUDED" else 0.50

            if found_box is not None and found_corr >= reacquire_thresh and not (overlaps_face and found_corr < 0.72):
                # Re-lock cleanly
                self.bbox_xywh = found_box
                self.state = "TRACKING"
                try:
                    self._tracker = create_opencv_tracker("KCF")
                    self._tracker.init(frame_bgr, found_box)
                except Exception:
                    pass
                ncx = found_box[0] + found_box[2] / 2.0
                ncy = found_box[1] + found_box[3] / 2.0
                self._kf.correct(np.array([[np.float32(ncx)], [np.float32(ncy)]]))
                self.trail.append((int(ncx), int(ncy)))
                return self.get_state()

            # Check occlusion state (coasting on Kalman velocity without corrupting template)
            if self.state != "OCCLUDED":
                self._occluded_since = now
            if overlaps_face or (now - self._occluded_since) <= 1.0:
                self.state = "OCCLUDED"
                px = max(0, min(fw - w, int(pred_cx - w / 2)))
                py = max(0, min(fh - h, int(pred_cy - h / 2)))
                self.bbox_xywh = (px, py, w, h)
                return self.get_state()

            self.state = "LOST"
            return self.get_state()

        # Normal healthy tracking update
        assert cand_box is not None
        self.bbox_xywh = cand_box
        self.state = "TRACKING"
        ncx = cand_box[0] + cand_box[2] / 2.0
        ncy = cand_box[1] + cand_box[3] / 2.0
        self._kf.correct(np.array([[np.float32(ncx)], [np.float32(ncy)]]))
        self.trail.append((int(ncx), int(ncy)))

        # Gentle template refresh only on clean high-confidence non-occluded frames
        if cand_corr >= 0.74 and not overlaps_face:
            px, py, pw, ph = cand_box
            fresh = gray[py:py + ph, px:px + pw]
            if fresh.shape == self._template_gray.shape:
                self._template_gray = cv2.addWeighted(self._template_gray, 0.90, fresh, 0.10, 0)

        return self.get_state()

    def get_state(self) -> ROIBoxState:
        b_px = None
        if self.bbox_xywh is not None:
            x, y, w, h = self.bbox_xywh
            b_px = (x, y, x + w, y + h)
        return ROIBoxState(
            active=self.active,
            state=self.state,
            bbox_px=b_px,
            trail=list(self.trail),
            algorithm=f"{self.base_algo}+Kalman",
        )
