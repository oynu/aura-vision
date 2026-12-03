"""
vision/hand_tracker.py
Real-time 21-keypoint hand tracking using MediaPipe HandLandmarker (VIDEO mode),
with nearest-wrist slot association, One Euro landmark smoothing, 3D finger states,
palm orientation, rotation, horizontal swipe detection, and temporal sign voting.
"""

from collections import deque
import math
import time
from typing import Dict, List, Optional, Tuple

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from temporal_filter import MajorityVotingFilter, OneEuroFilter
from vision.models import HandDetection
from vision.runtime import MODELS_DIR

HAND_CONNECTIONS: Dict[str, List[Tuple[int, int]]] = {
    "thumb": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "index": [(0, 5), (5, 6), (6, 7), (7, 8)],
    "middle": [(0, 9), (9, 10), (10, 11), (11, 12)],
    "ring": [(0, 13), (13, 14), (14, 15), (15, 16)],
    "pinky": [(0, 17), (17, 18), (18, 19), (19, 20)],
    "palm": [(5, 9), (9, 13), (13, 17), (0, 5), (0, 17)],
}


def _angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Returns bend angle in degrees at joint b (0 deg = straight, 90+ = bent)."""
    v1 = b - a
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_a)))


class _HandSlotState:
    def __init__(self, slot_id: int):
        self.slot_id = slot_id
        self.filters = [OneEuroFilter(freq=30.0, mincutoff=1.3, beta=0.02) for _ in range(21)]
        self.sign_voter = MajorityVotingFilter(window_size=5, min_votes=3, default="unknown")
        self.wrist_x_hist: deque = deque(maxlen=15)
        self.last_wrist_norm: Optional[Tuple[float, float]] = None
        self.last_seen: float = 0.0
        self.last_swipe_time: float = 0.0


class HandTracker:
    """Tracks up to 2 hands with 3D finger states, orientation, signs, and swipe gestures."""

    def __init__(self, model_path: Optional[str] = None, max_hands: int = 2):
        self.model_path = str(model_path or (MODELS_DIR / "hand_landmarker.task"))
        self.max_hands = int(max_hands)
        self._detector: Optional[vision.HandLandmarker] = None
        self._last_ts_ms = 0
        self._slots: Dict[int, _HandSlotState] = {i: _HandSlotState(i) for i in range(self.max_hands)}
        self.last_error: str = ""
        self._init_detector()

    def _init_detector(self) -> None:
        try:
            base = mp_python.BaseOptions(model_asset_path=self.model_path)
            opts = vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.max_hands,
                min_hand_detection_confidence=0.48,
                min_hand_presence_confidence=0.48,
                min_tracking_confidence=0.48,
            )
            self._detector = vision.HandLandmarker.create_from_options(opts)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            print(f"[HAND WARN] Failed to initialize HandLandmarker: {self.last_error}")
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

    def _assign_slots(self, raw_hands: list, now: float) -> List[int]:
        """Associates detected hands to persistent slots by nearest wrist distance."""
        used = set()
        assignments = [-1] * len(raw_hands)

        # First pass: match close wrists seen within last 0.6s
        pairs = []
        for h_idx, lms in enumerate(raw_hands):
            wx, wy = float(lms[0].x), float(lms[0].y)
            for s_id, slot in self._slots.items():
                if slot.last_wrist_norm is not None and (now - slot.last_seen) < 0.6:
                    d = math.hypot(wx - slot.last_wrist_norm[0], wy - slot.last_wrist_norm[1])
                    pairs.append((d, h_idx, s_id))
        pairs.sort(key=lambda t: t[0])
        for d, h_idx, s_id in pairs:
            if d < 0.28 and assignments[h_idx] == -1 and s_id not in used:
                assignments[h_idx] = s_id
                used.add(s_id)

        # Second pass: assign remaining hands to free slots (reset filters if switching)
        for h_idx in range(len(raw_hands)):
            if assignments[h_idx] == -1:
                for s_id in range(self.max_hands):
                    if s_id not in used:
                        assignments[h_idx] = s_id
                        used.add(s_id)
                        slot = self._slots[s_id]
                        if (now - slot.last_seen) > 0.6:
                            for flt in slot.filters:
                                flt.reset()
                            slot.sign_voter.reset()
                            slot.wrist_x_hist.clear()
                        break
        return assignments

    def _analyze_fingers(
        self,
        pts_3d: List[np.ndarray],
        pts_px: List[Tuple[int, int]],
        ref_dist_px: float,
    ) -> Tuple[Dict[str, str], Dict[str, float]]:
        curls: Dict[str, float] = {}
        states: Dict[str, str] = {}

        # Non-thumb fingers: combine MCP->PIP->DIP and PIP->DIP->TIP bends
        specs = {
            "index": (5, 6, 7, 8),
            "middle": (9, 10, 11, 12),
            "ring": (13, 14, 15, 16),
            "pinky": (17, 18, 19, 20),
        }
        for name, (mcp, pip, dip, tip) in specs.items():
            a1 = _angle_3d(pts_3d[mcp], pts_3d[pip], pts_3d[dip])
            a2 = _angle_3d(pts_3d[pip], pts_3d[dip], pts_3d[tip])
            bend = max(a1, 0.7 * a1 + 0.3 * a2)
            curls[name] = round(bend, 1)
            if bend < 42.0:
                states[name] = "extended"
            elif bend < 78.0:
                states[name] = "half"
            else:
                states[name] = "curled"

        # Thumb: CMC(1)->MCP(2)->IP(3)->TIP(4) + separation from Index MCP(5)
        t_bend = _angle_3d(pts_3d[1], pts_3d[2], pts_3d[4])
        d_thumb_idx_mcp = math.hypot(
            pts_px[4][0] - pts_px[5][0],
            pts_px[4][1] - pts_px[5][1],
        ) / ref_dist_px
        curls["thumb"] = round(t_bend, 1)
        if t_bend < 40.0 and d_thumb_idx_mcp > 0.56:
            states["thumb"] = "extended"
        elif t_bend < 62.0 and d_thumb_idx_mcp > 0.40:
            states["thumb"] = "half"
        else:
            states["thumb"] = "curled"

        return states, curls

    def _classify_sign(
        self,
        states: Dict[str, str],
        curls: Dict[str, float],
        pts_px: List[Tuple[int, int]],
        pinch_dists: Dict[str, float],
    ) -> Tuple[str, float]:
        ext = {k for k, v in states.items() if v == "extended"}
        curled = {k for k, v in states.items() if v == "curled"}

        # Pinch / OK sign check
        d_idx = pinch_dists.get("yellow", 1.0)
        if d_idx < 0.34 and "middle" in ext and "ring" in ext and "pinky" in ext:
            return "ok_sign", 0.92
        if d_idx < 0.32 and curls.get("middle", 90) > 55 and curls.get("ring", 90) > 55:
            return "pinch_index", 0.88

        # Fist vs Open Palm
        if len(curled) >= 4 and "thumb" in curled and all(curls[f] > 72 for f in ("index", "middle", "ring", "pinky")):
            return "closed_fist", 0.92
        if len(ext) >= 4 and all(states[f] == "extended" for f in ("index", "middle", "ring", "pinky")):
            if "thumb" in ext:
                return "open_palm", 0.93
            return "four_fingers", 0.85

        # Thumbs up / down
        if "thumb" in ext and all(states[f] == "curled" for f in ("index", "middle", "ring", "pinky")):
            if pts_px[4][1] < pts_px[2][1] - 8:
                return "thumbs_up", 0.90
            if pts_px[4][1] > pts_px[2][1] + 8:
                return "thumbs_down", 0.90

        # Pointing (one finger)
        if "index" in ext and all(states[f] == "curled" for f in ("middle", "ring", "pinky")):
            return "pointing", 0.90

        # Victory / peace
        if "index" in ext and "middle" in ext and states["ring"] == "curled" and states["pinky"] == "curled":
            return "victory", 0.90

        # Three fingers
        if "index" in ext and "middle" in ext and "ring" in ext and states["pinky"] == "curled":
            return "three_fingers", 0.84

        # Rock (horns) & Call me
        if "index" in ext and "pinky" in ext and states["middle"] == "curled" and states["ring"] == "curled":
            return "rock", 0.86
        if "thumb" in ext and "pinky" in ext and all(states[f] == "curled" for f in ("index", "middle", "ring")):
            return "call_me", 0.86

        return "unknown", 0.40

    def _detect_swipe(self, slot: _HandSlotState, sign: str, wrist_x: float, wrist_y: float, now: float) -> Optional[str]:
        if sign == "closed_fist" or (now - slot.last_swipe_time) < 0.70:
            slot.wrist_x_hist.append((now, wrist_x, wrist_y))
            return None

        slot.wrist_x_hist.append((now, wrist_x, wrist_y))
        recent = [(t, x, y) for (t, x, y) in slot.wrist_x_hist if (now - t) <= 0.35]
        if len(recent) < 4:
            return None

        dt = recent[-1][0] - recent[0][0]
        if dt < 0.10:
            return None
        dx = recent[-1][1] - recent[0][1]
        dy = abs(recent[-1][2] - recent[0][2])
        speed = abs(dx) / dt
        if abs(dx) >= 0.16 and dy < 0.60 * abs(dx) and speed >= 0.45:
            slot.last_swipe_time = now
            slot.wrist_x_hist.clear()
            return "swipe_right" if dx > 0 else "swipe_left"
        return None

    def process(
        self,
        frame_rgb: np.ndarray,
        mirror: bool = True,
        min_confidence: float = 0.50,
    ) -> List[HandDetection]:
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

        if not res or not res.hand_landmarks:
            return []

        slot_ids = self._assign_slots(res.hand_landmarks, now)
        outputs: List[HandDetection] = []

        for idx, (lms, hd_list) in enumerate(zip(res.hand_landmarks, res.handedness)):
            hd_cat = hd_list[0] if hd_list else None
            hd_conf = float(hd_cat.score) if hd_cat else 0.90
            if hd_conf < min_confidence:
                continue

            raw_hd = hd_cat.category_name if hd_cat else "Right"
            if mirror:
                handedness = "Left" if raw_hd == "Right" else "Right"
            else:
                handedness = "Left" if raw_hd == "Left" else "Right"

            s_id = slot_ids[idx]
            slot = self._slots[s_id]
            slot.last_wrist_norm = (float(lms[0].x), float(lms[0].y))
            slot.last_seen = now

            lms_norm: List[Tuple[float, float, float]] = []
            lms_px: List[Tuple[int, int]] = []
            pts_3d: List[np.ndarray] = []

            for j, lm in enumerate(lms):
                arr = np.array([
                    0.0 if math.isnan(lm.x) else float(lm.x),
                    0.0 if math.isnan(lm.y) else float(lm.y),
                    0.0 if math.isnan(lm.z) else float(lm.z),
                ], dtype=np.float32)
                flt = slot.filters[j].filter(arr, timestamp=now)
                nx, ny, nz = float(flt[0]), float(flt[1]), float(flt[2])
                lms_norm.append((nx, ny, nz))
                pts_3d.append(np.array([nx, ny, nz], dtype=np.float32))
                lms_px.append((
                    int(np.clip(nx * w, -40, w + 40)),
                    int(np.clip(ny * h, -40, h + 40)),
                ))

            xs = [p[0] for p in lms_px]
            ys = [p[1] for p in lms_px]
            bbox_px = (max(0, min(xs) - 12), max(0, min(ys) - 12), min(w, max(xs) + 12), min(h, max(ys) + 12))

            ref_dist = max(8.0, math.hypot(lms_px[9][0] - lms_px[0][0], lms_px[9][1] - lms_px[0][1]))
            pinch_dists = {
                "yellow": round(math.hypot(lms_px[4][0] - lms_px[8][0], lms_px[4][1] - lms_px[8][1]) / ref_dist, 3),
                "green": round(math.hypot(lms_px[4][0] - lms_px[12][0], lms_px[4][1] - lms_px[12][1]) / ref_dist, 3),
                "blue": round(math.hypot(lms_px[4][0] - lms_px[16][0], lms_px[4][1] - lms_px[16][1]) / ref_dist, 3),
                "purple": round(math.hypot(lms_px[4][0] - lms_px[20][0], lms_px[4][1] - lms_px[20][1]) / ref_dist, 3),
            }

            states, curls = self._analyze_fingers(pts_3d, lms_px, ref_dist)
            raw_sign, raw_conf = self._classify_sign(states, curls, lms_px, pinch_dists)
            voted_sign = slot.sign_voter.update(raw_sign)
            sign_conf = raw_conf if voted_sign == raw_sign else max(0.55, raw_conf - 0.15)

            # Palm orientation via cross product
            v1 = pts_3d[5] - pts_3d[0]
            v2 = pts_3d[17] - pts_3d[0]
            normal = np.cross(v1, v2)
            nrm = float(np.linalg.norm(normal))
            if nrm > 1e-5:
                normal /= nrm
            nz = float(normal[2])
            if nz < -0.18:
                palm_orient = "Front"
            elif nz > 0.18:
                palm_orient = "Back"
            else:
                palm_orient = "Side"

            # Palm center & rotation angle
            palm_pts = [lms_px[i] for i in (0, 5, 9, 13, 17)]
            palm_center = (int(sum(p[0] for p in palm_pts) / 5), int(sum(p[1] for p in palm_pts) / 5))
            rot_deg = round(math.degrees(math.atan2(lms_px[9][1] - lms_px[0][1], lms_px[9][0] - lms_px[0][0])), 1)

            swipe_dir = self._detect_swipe(slot, voted_sign, lms_norm[0][0], lms_norm[0][1], now)

            outputs.append(HandDetection(
                track_id=s_id + 1,
                handedness=handedness,
                handedness_conf=round(hd_conf, 2),
                bbox_px=bbox_px,
                landmarks_norm=lms_norm,
                landmarks_px=lms_px,
                finger_states=states,
                finger_curls=curls,
                palm_orientation=palm_orient,
                palm_center_px=palm_center,
                rotation_deg=rot_deg,
                gesture=voted_sign,
                gesture_conf=round(sign_conf, 2),
                pinch_distances=pinch_dists,
                swipe_dir=swipe_dir,
            ))

        return outputs
