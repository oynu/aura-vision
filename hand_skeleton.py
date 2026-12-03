"""
hand_skeleton.py
Accurate hand skeleton and gesture analysis using MediaPipe GestureRecognizer
augmented with 3D joint angle finger curl, palm normal orientation,
and One Euro temporal smoothing.
Exposes analyzed hand posture (open_palm, closed_fist, pointing, thumbs_up, etc.)
for action recognition and gesture controllers.
All comments and symbols in English.
"""

from collections import deque
import math
import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config
from temporal_filter import OneEuroFilter, MajorityVotingFilter, TemporalStateMachine
from utils import draw_badge


class HandSkeletonDetector:
    """
    Combined MediaPipe GestureRecognizer + 3D Geometric Hand Shape Analyzer.
    Applies One Euro filtering and temporal voting to eliminate landmark jitter.
    """

    CONNECTIONS = {
        "thumb": [(1, 2), (2, 3), (3, 4)],
        "index": [(5, 6), (6, 7), (7, 8)],
        "middle": [(9, 10), (10, 11), (11, 12)],
        "ring": [(13, 14), (14, 15), (15, 16)],
        "pinky": [(17, 18), (18, 19), (19, 20)],
        "palm": [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
    }

    FINGER_LANDMARKS = {
        "thumb": [1, 2, 3, 4],
        "index": [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring": [13, 14, 15, 16],
        "pinky": [17, 18, 19, 20]
    }

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = str(model_path or (config.MODELS_DIR / "gesture_recognizer.task"))
        self.recognizer = None
        self.last_error = None
        self.last_timestamp_ms = 0
        self._init_recognizer()

        # One Euro filters per hand slot (up to 2 hands, 21 landmarks x 3 coordinates)
        self.landmark_filters: Dict[int, List[OneEuroFilter]] = {
            0: [OneEuroFilter(freq=30.0, mincutoff=1.2, beta=0.015) for _ in range(21)],
            1: [OneEuroFilter(freq=30.0, mincutoff=1.2, beta=0.015) for _ in range(21)]
        }

        # Majority voting filters for discrete gesture per hand
        self.gesture_voters: Dict[int, MajorityVotingFilter] = {
            0: MajorityVotingFilter(window_size=7, min_votes=4, default="unknown"),
            1: MajorityVotingFilter(window_size=7, min_votes=4, default="unknown")
        }

    def _init_recognizer(self):
        if not os.path.exists(self.model_path):
            print(f"[WARN] Gesture recognizer model not found at {self.model_path}")
            return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
            options = vision.GestureRecognizerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=config.MIN_HAND_CONFIDENCE,
                min_hand_presence_confidence=config.MIN_HAND_CONFIDENCE,
                min_tracking_confidence=config.MIN_HAND_CONFIDENCE
            )
            self.recognizer = vision.GestureRecognizer.create_from_options(options)
            print(f"[OK] MediaPipe GestureRecognizer loaded from {self.model_path} (RunningMode.VIDEO)")
        except Exception as e:
            print(f"[WARN] Failed to create GestureRecognizer: {e}")
            self.recognizer = None

    @property
    def is_available(self) -> bool:
        return self.recognizer is not None

    def detect(self, frame_bgr: np.ndarray, frame_rgb: Optional[np.ndarray] = None):
        """Runs GestureRecognizer inference on frame in video mode."""
        if not self.is_available or frame_bgr is None:
            return None

        now_ms = int(time.time() * 1000)
        if now_ms <= self.last_timestamp_ms:
            now_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = now_ms

        if frame_rgb is not None:
            rgb = frame_rgb
        else:
            from utils import get_cached_rgb
            rgb = get_cached_rgb(frame_bgr)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        try:
            return self.recognizer.recognize_for_video(mp_image, now_ms)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            print(f"[HAND DETECTOR ERROR]: {e}")
            return None

    def compute_3d_finger_curl(self, landmarks_3d: list) -> Dict[str, float]:
        """
        Computes 3D joint curl angle (in degrees) for each finger.
        0° = fully straight/extended, 90° - 150° = curled into palm.
        Scale- and distance-invariant.
        """
        curls = {}

        finger_joints = {
            "thumb": (1, 2, 4),      # CMC -> MCP -> TIP
            "index": (5, 6, 8),      # MCP -> PIP -> TIP
            "middle": (9, 10, 12),   # MCP -> PIP -> TIP
            "ring": (13, 14, 16),    # MCP -> PIP -> TIP
            "pinky": (17, 18, 20)    # MCP -> PIP -> TIP
        }

        for fname, (j1, j2, j3) in finger_joints.items():
            p1 = np.array([landmarks_3d[j1].x, landmarks_3d[j1].y, landmarks_3d[j1].z], dtype=np.float32)
            p2 = np.array([landmarks_3d[j2].x, landmarks_3d[j2].y, landmarks_3d[j2].z], dtype=np.float32)
            p3 = np.array([landmarks_3d[j3].x, landmarks_3d[j3].y, landmarks_3d[j3].z], dtype=np.float32)

            v1 = p2 - p1
            v2 = p3 - p2
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)

            if norm1 > 1e-5 and norm2 > 1e-5:
                cos_ang = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
                angle_deg = float(np.degrees(np.arccos(cos_ang)))
            else:
                angle_deg = 0.0

            curls[fname] = angle_deg

        return curls

    def compute_palm_orientation(self, landmarks_3d: list) -> Tuple[str, np.ndarray]:
        """
        Computes normal vector of palm plane:
        normal = (wrist -> index_mcp) x (wrist -> pinky_mcp)
        Returns: (orientation_label: 'towards_camera' | 'away_from_camera' | 'side', normal_vector)
        """
        wrist = np.array([landmarks_3d[0].x, landmarks_3d[0].y, landmarks_3d[0].z], dtype=np.float32)
        idx_mcp = np.array([landmarks_3d[5].x, landmarks_3d[5].y, landmarks_3d[5].z], dtype=np.float32)
        pnk_mcp = np.array([landmarks_3d[17].x, landmarks_3d[17].y, landmarks_3d[17].z], dtype=np.float32)

        v_idx = idx_mcp - wrist
        v_pnk = pnk_mcp - wrist
        normal = np.cross(v_idx, v_pnk)
        norm_val = np.linalg.norm(normal)

        if norm_val > 1e-5:
            normal /= norm_val

        # z points into camera/scene in MediaPipe normalized coordinates
        nz = normal[2]
        if nz < -0.15:
            orient = "towards_camera"
        elif nz > 0.15:
            orient = "away_from_camera"
        else:
            orient = "side"

        return orient, normal

    def draw(self, frame: np.ndarray, result) -> List[dict]:
        """
        Filters landmarks with One Euro filter, draws styled skeleton,
        evaluates 3D geometric curl and MediaPipe gestures, and returns hand descriptors.
        """
        if not result or not result.hand_landmarks:
            return []

        h, w = frame.shape[:2]
        hands_summary = []

        for idx, (landmarks, handedness_cat) in enumerate(zip(result.hand_landmarks, result.handedness)):
            hand_slot = min(idx, 1)

            # Mirror logic
            raw_label = handedness_cat[0].category_name
            if config.MIRROR_VIEW:
                hand_label = "Left Hand" if raw_label == "Right" else "Right Hand"
            else:
                hand_label = "Left Hand" if raw_label == "Left" else "Right Hand"

            # 1. Apply One Euro Filter to 21 landmarks
            smoothed_pts_px = []
            xs = []
            ys = []
            for j, lm in enumerate(landmarks):
                rx = 0.0 if (math.isnan(lm.x) or math.isinf(lm.x)) else float(lm.x * w)
                ry = 0.0 if (math.isnan(lm.y) or math.isinf(lm.y)) else float(lm.y * h)
                rz = 0.0 if (math.isnan(lm.z) or math.isinf(lm.z)) else float(lm.z * w)
                raw_coord = np.array([rx, ry, rz], dtype=np.float32)
                filt_coord = self.landmark_filters[hand_slot][j].filter(raw_coord)
                if np.isnan(filt_coord).any() or np.isinf(filt_coord).any():
                    filt_coord = raw_coord
                px = int(np.clip(filt_coord[0], -100, w + 100))
                py = int(np.clip(filt_coord[1], -100, h + 100))
                smoothed_pts_px.append((px, py))
                xs.append(px)
                ys.append(py)

            # Bounding box
            min_x = max(0, min(xs) - 15)
            max_x = min(w, max(xs) + 15)
            min_y = max(0, min(ys) - 15)
            max_y = min(h, max(ys) + 15)
            bbox = (min_x, min_y, max_x, max_y)

            # 2. Draw skeletal bones
            for part_name, pairs in self.CONNECTIONS.items():
                color = config.FINGER_COLORS.get(part_name, (200, 200, 200))
                line_thick = 2 if part_name == "palm" else 3
                for start_idx, end_idx in pairs:
                    pt1 = smoothed_pts_px[start_idx]
                    pt2 = smoothed_pts_px[end_idx]
                    cv2.line(frame, pt1, pt2, color, line_thick, cv2.LINE_AA)

            # 3. Draw landmarks
            cv2.circle(frame, smoothed_pts_px[0], 5, (240, 240, 240), -1, cv2.LINE_AA)
            cv2.circle(frame, smoothed_pts_px[0], 7, (80, 80, 80), 1, cv2.LINE_AA)

            for part_name, lm_indices in self.FINGER_LANDMARKS.items():
                color = config.FINGER_COLORS.get(part_name, (255, 255, 255))
                for l_idx in lm_indices:
                    pt = smoothed_pts_px[l_idx]
                    is_tip = (l_idx in [4, 8, 12, 16, 20])
                    radius = 5 if is_tip else 3
                    cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, radius + 1, (255, 255, 255), 1, cv2.LINE_AA)

            # 4. 3D Finger Curl and Orientation
            curls_3d = self.compute_3d_finger_curl(landmarks)
            palm_orient, palm_normal = self.compute_palm_orientation(landmarks)

            # Check extended fingers using 3D curl (< 55° = extended, > 75° = curled)
            extended_fingers = [f for f, ang in curls_3d.items() if ang < 55.0]
            num_fingers = len(extended_fingers)

            # Metric scale for 2D distances (wrist to middle MCP)
            ref_dist = max(5.0, math.hypot(
                smoothed_pts_px[9][0] - smoothed_pts_px[0][0],
                smoothed_pts_px[9][1] - smoothed_pts_px[0][1]
            ))
            d_thumb_index = math.hypot(
                smoothed_pts_px[4][0] - smoothed_pts_px[8][0],
                smoothed_pts_px[4][1] - smoothed_pts_px[8][1]
            ) / ref_dist

            # 5. MediaPipe Gesture Result + Majority Voting
            mp_gesture_name = "unknown"
            mp_gesture_score = 0.0
            if hasattr(result, "gestures") and len(result.gestures) > idx and result.gestures[idx]:
                top_g = result.gestures[idx][0]
                mp_gesture_name = top_g.category_name.lower()
                mp_gesture_score = float(top_g.score)

            voted_gesture = self.gesture_voters[hand_slot].update(mp_gesture_name)

            # Determine unified robust hand shapes & signs
            is_fist = (voted_gesture == "closed_fist") or (num_fingers == 0 and all(curls_3d[f] > 70.0 for f in ["index", "middle", "ring", "pinky"]))
            is_open_palm = (voted_gesture == "open_palm") or (num_fingers >= 4)
            is_pointing = (voted_gesture == "pointing_up") or ("index" in extended_fingers and num_fingers == 1)
            is_thumb_up = (voted_gesture == "thumb_up") or ("thumb" in extended_fingers and num_fingers == 1 and smoothed_pts_px[4][1] < smoothed_pts_px[3][1])
            is_thumb_down = (voted_gesture == "thumb_down") or ("thumb" in extended_fingers and num_fingers == 1 and smoothed_pts_px[4][1] > smoothed_pts_px[3][1])
            is_victory = (voted_gesture == "victory") or (num_fingers == 2 and "index" in extended_fingers and "middle" in extended_fingers)

            # Expanded hand signs (OK sign, raised middle finger, rock on / horns, call me, love you)
            is_ok_sign = (d_thumb_index < 0.35) and (curls_3d["middle"] < 60.0) and (curls_3d["ring"] < 60.0) and (curls_3d["pinky"] < 60.0)
            is_middle_finger = (curls_3d["middle"] < 48.0) and (curls_3d["index"] > 65.0) and (curls_3d["ring"] > 65.0) and (curls_3d["pinky"] > 65.0)
            is_rock_on = ("index" in extended_fingers) and ("pinky" in extended_fingers) and (curls_3d["middle"] > 65.0) and (curls_3d["ring"] > 65.0)
            is_call_me = ("thumb" in extended_fingers) and ("pinky" in extended_fingers) and (curls_3d["index"] > 65.0) and (curls_3d["middle"] > 65.0) and (curls_3d["ring"] > 65.0)
            is_love_you = ("thumb" in extended_fingers) and ("index" in extended_fingers) and ("pinky" in extended_fingers) and (curls_3d["middle"] > 65.0) and (curls_3d["ring"] > 65.0)

            if is_middle_finger:
                hand_shape = "middle_finger"
            elif is_ok_sign:
                hand_shape = "ok_sign"
            elif is_rock_on:
                hand_shape = "rock_on"
            elif is_call_me:
                hand_shape = "call_me"
            elif is_love_you:
                hand_shape = "love_you"
            elif is_fist:
                hand_shape = "closed_fist"
            elif is_open_palm:
                hand_shape = "open_palm"
            elif is_pointing:
                hand_shape = "pointing"
            elif is_thumb_up:
                hand_shape = "thumb_up"
            elif is_thumb_down:
                hand_shape = "thumb_down"
            elif is_victory:
                hand_shape = "victory"
            else:
                hand_shape = f"{num_fingers}_fingers"

            # 6. Wrist Badge
            wrist_x, wrist_y = smoothed_pts_px[0]
            badge_text = f"{hand_label}: {hand_shape.replace('_', ' ').capitalize()}"
            badge_pos = (max(10, wrist_x - 70), min(h - 40, max(45, wrist_y + 30)))
            draw_badge(frame, badge_text, badge_pos, bg_color=config.COLOR_BG_DARK,
                       text_color=config.COLOR_TEXT_WHITE, font_scale=0.44, padding=5)

            hands_summary.append({
                "label": hand_label,
                "handedness": raw_label,
                "fingers_up": num_fingers,
                "extended_fingers": extended_fingers,
                "curls_3d": curls_3d,
                "palm_orient": palm_orient,
                "palm_normal": palm_normal,
                "wrist_pos": smoothed_pts_px[0],
                "landmarks_px": smoothed_pts_px,
                "landmarks_raw": landmarks,
                "bbox": bbox,
                "mp_gesture": voted_gesture,
                "hand_shape": hand_shape,
                "is_fist": is_fist,
                "is_open_palm": is_open_palm,
                "is_pointing": is_pointing,
                "is_thumb_up": is_thumb_up,
                "is_thumb_down": is_thumb_down,
                "is_victory": is_victory,
                "is_ok_sign": is_ok_sign,
                "is_middle_finger": is_middle_finger,
                "is_rock_on": is_rock_on,
                "is_call_me": is_call_me,
                "is_love_you": is_love_you
            })

        return hands_summary
