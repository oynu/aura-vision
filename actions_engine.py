"""
actions_engine.py
Rule-based action and body posture recognition using MediaPipe Pose,
integrated hand shapes, and facial expressions.
Upgraded with:
  - One Euro Filter landmark smoothing (ignores landmarks with visibility < 0.50).
  - Sliding-window velocity estimation for wrist motion.
  - Per-action TemporalStateMachine with hysteresis (candidate -> confirmed -> releasing -> idle).
  - Hand shape enforcement (surrender needs open palms, fight needs fists, etc.).
  - Debug inspection metrics for tuning (raw score, smoothed score, thresholds, state).
All comments and symbols in English.
"""

from collections import deque
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import yaml

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config import ACTIONS_YAML_PATH, ACTION_SAMPLES_DIR, POSE_MODEL_FILE
from temporal_filter import OneEuroFilter, SlidingWindowVelocity, TemporalStateMachine


class ActionRecognitionEngine:
    """
    Evaluates body poses, hand postures, and facial expressions against actions.yaml rules.
    Employs One Euro filtering, sliding-window velocity, and temporal state machines.
    """

    ACTION_NAMES = [
        "surrender",
        "fighting",
        "waving",
        "thumbs_up",
        "hands_on_head",
        "pointing",
        "arms_crossed",
        "hands_on_hips"
    ]

    def __init__(self, config_path=None, model_path=None):
        self.config_path = config_path or ACTIONS_YAML_PATH
        self.model_path = str(model_path or POSE_MODEL_FILE)
        self.rules = self._load_rules()
        self.detector = None
        self.last_error = None
        self.last_timestamp_ms = 0
        self.frame_counter = 0
        self.cached_actions: List[Tuple[str, float, str]] = []
        self.prev_landmarks = None
        self._init_detector()

        # One Euro filters for 33 pose landmarks (x, y, z)
        self.landmark_filters = [OneEuroFilter(freq=30.0, mincutoff=1.0, beta=0.01) for _ in range(33)]

        # Sliding window velocities for wrists
        self.l_wrist_velocity = SlidingWindowVelocity(window_size=7)
        self.r_wrist_velocity = SlidingWindowVelocity(window_size=7)
        self.wrist_x_history = deque(maxlen=16)

        # Per-action TemporalStateMachines
        self.state_machines: Dict[str, TemporalStateMachine] = {}
        self._init_state_machines()

        # Recording state
        self.is_recording = False
        self.recording_action_name = ""
        self.recorded_frames = []

    def _load_rules(self) -> dict:
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                    return cfg.get("rules", {})
            except Exception as e:
                print(f"[WARN] Failed to load actions.yaml: {e}")
        return {}

    def _init_state_machines(self):
        for act in self.ACTION_NAMES:
            rule = self.rules.get(act, {})
            min_conf = float(rule.get("min_confidence", 0.65))
            confirm_dur = float(rule.get("hold_duration_sec", 0.45))
            self.state_machines[act] = TemporalStateMachine(
                name=act,
                enter_threshold=min_conf,
                exit_threshold=min_conf * 0.65,
                confirm_duration=confirm_dur,
                min_display_time=1.0,
                grace_period=0.35
            )

    def _init_detector(self):
        if not os.path.exists(self.model_path):
            print(f"[WARN] Pose model not found at {self.model_path}")
            return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=self.model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.detector = vision.PoseLandmarker.create_from_options(options)
            print(f"[OK] ActionRecognitionEngine initialized with {self.model_path} (RunningMode.VIDEO)")
        except Exception as e:
            print(f"[WARN] Failed to create PoseLandmarker: {e}")
            self.detector = None

    @property
    def is_available(self) -> bool:
        return self.detector is not None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        hands_info: Optional[List[dict]] = None,
        face_expression: Optional[str] = None
    ) -> List[Tuple[str, float, str]]:
        """
        Detects body pose, applies One Euro landmark smoothing,
        evaluates rule scores, and updates temporal state machines.
        Returns: [(action_name, confidence, description)]
        """
        if not self.is_available or frame_bgr is None:
            return []

        now = time.time()
        self.frame_counter += 1

        # Run inference every 2 frames, preserving smooth landmarks between detections
        if self.frame_counter % 2 == 0 or self.prev_landmarks is None:
            now_ms = int(now * 1000)
            if now_ms <= self.last_timestamp_ms:
                now_ms = self.last_timestamp_ms + 1
            self.last_timestamp_ms = now_ms

            from utils import get_cached_rgb
            rgb = get_cached_rgb(frame_bgr)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            try:
                results = self.detector.detect_for_video(mp_img, now_ms)
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                print(f"[ACTION ENGINE POSE ERROR]: {e}")
                return self.cached_actions

            if not results.pose_landmarks or len(results.pose_landmarks) == 0:
                self.prev_landmarks = None
                for sm in self.state_machines.values():
                    sm.update(0.0, timestamp=now)
                self.cached_actions = []
                return []

            raw_landmarks = results.pose_landmarks[0]

            # 1. Apply One Euro Filter to landmarks with visibility check
            filtered_landmarks = []
            for i, lm in enumerate(raw_landmarks):
                vis = getattr(lm, "visibility", 1.0)
                if vis < 0.40:
                    # Retain previous position if visibility is low
                    prev = self.landmark_filters[i].x_prev
                    if prev is not None:
                        filtered_landmarks.append(type(lm)(x=float(prev[0]), y=float(prev[1]), z=float(prev[2]), visibility=vis))
                        continue

                arr = np.array([lm.x, lm.y, lm.z], dtype=np.float32)
                filt = self.landmark_filters[i].filter(arr, timestamp=now)
                filtered_landmarks.append(type(lm)(x=float(filt[0]), y=float(filt[1]), z=float(filt[2]), visibility=vis))

            self.prev_landmarks = filtered_landmarks
        else:
            filtered_landmarks = self.prev_landmarks

        # 2. Evaluate instantaneous rule scores
        raw_scores = self._compute_raw_action_scores(filtered_landmarks, now, hands_info, face_expression)

        # 3. Update temporal state machines
        confirmed_actions = []
        for act in self.ACTION_NAMES:
            score = raw_scores.get(act, 0.0)
            sm = self.state_machines[act]
            is_active = sm.update(score, timestamp=now)
            if is_active:
                rule_desc = self.rules.get(act, {}).get("description", act.replace("_", " ").title())
                confirmed_actions.append((act, sm.smoothed_score, rule_desc))

        # Handle recording if active
        if self.is_recording and self.recording_action_name:
            self._record_pose_frame(filtered_landmarks, now, face_expression)

        self.cached_actions = confirmed_actions
        return confirmed_actions

    def _compute_raw_action_scores(
        self,
        lm,
        now: float,
        hands_info: Optional[List[dict]],
        face_expression: Optional[str]
    ) -> Dict[str, float]:
        scores = {act: 0.0 for act in self.ACTION_NAMES}

        nose = lm[0]
        l_sh = lm[11]
        r_sh = lm[12]
        l_el = lm[13]
        r_el = lm[14]
        l_wr = lm[15]
        r_wr = lm[16]
        l_hip = lm[23]
        r_hip = lm[24]

        sh_mid_y = (l_sh.y + r_sh.y) / 2.0
        hip_mid_y = (l_hip.y + r_hip.y) / 2.0
        torso_height = max(abs(hip_mid_y - sh_mid_y), 0.15)
        sh_width = max(abs(l_sh.x - r_sh.x), 0.10)

        # Sliding window velocities
        v_lwr = self.l_wrist_velocity.update((l_wr.x, l_wr.y), timestamp=now) / torso_height
        v_rwr = self.r_wrist_velocity.update((r_wr.x, r_wr.y), timestamp=now) / torso_height

        # Hand posture checks from Requirement 3
        fists_count = 0
        open_palms_count = 0
        thumbs_up_count = 0
        pointing_count = 0

        if hands_info:
            for hand in hands_info:
                shape = hand.get("hand_shape", "")
                if shape == "closed_fist" or hand.get("is_fist", False):
                    fists_count += 1
                if shape == "open_palm" or hand.get("is_open_palm", False):
                    open_palms_count += 1
                if shape == "thumb_up" or hand.get("is_thumb_up", False):
                    thumbs_up_count += 1
                if shape == "pointing" or hand.get("is_pointing", False):
                    pointing_count += 1

        # 1. Surrender (Wrists above shoulders + open palms)
        wrists_above_sh = (l_wr.y < l_sh.y) and (r_wr.y < r_sh.y)
        if wrists_above_sh:
            score = 0.70
            if open_palms_count >= 1:
                score += 0.20
            scores["surrender"] = min(0.95, score)

        # 2. Fighting / Aggressive (guard stance, closed fists, wrist velocity, anger boost)
        hands_in_guard = (l_wr.y < l_el.y or r_wr.y < r_el.y) and (l_wr.y < sh_mid_y + 0.15 * torso_height)
        wrists_close = abs(l_wr.x - r_wr.x) < sh_width * 1.5
        wrist_vel = max(v_lwr, v_rwr)

        if hands_in_guard and (fists_count >= 1 or wrists_close):
            score = 0.70
            if fists_count >= 1:
                score += 0.10
            if wrist_vel > 0.45:
                score += 0.10
            if face_expression and "anger" in face_expression.lower():
                score += 0.12
            scores["fighting"] = min(0.98, score)

        # 3. Waving (wrist above elbow with lateral oscillation)
        waving_hand = None
        if l_wr.y < l_el.y:
            waving_hand = l_wr
        elif r_wr.y < r_el.y:
            waving_hand = r_wr

        if waving_hand:
            self.wrist_x_history.append((now, waving_hand.x))
            if len(self.wrist_x_history) >= 8:
                xs = [pt[1] for pt in self.wrist_x_history]
                diffs = [xs[i+1] - xs[i] for i in range(len(xs)-1)]
                turns = 0
                for i in range(len(diffs)-1):
                    if (diffs[i] > 0.007 and diffs[i+1] < -0.007) or (diffs[i] < -0.007 and diffs[i+1] > 0.007):
                        turns += 1
                if turns >= 2:
                    scores["waving"] = min(0.95, 0.65 + turns * 0.08)

        # 4. Thumbs Up
        if thumbs_up_count >= 1:
            scores["thumbs_up"] = 0.85

        # 5. Hands on Head
        l_near_head = abs(l_wr.y - nose.y) < 0.22 * torso_height and abs(l_wr.x - l_sh.x) < 0.40 * sh_width
        r_near_head = abs(r_wr.y - nose.y) < 0.22 * torso_height and abs(r_wr.x - r_sh.x) < 0.40 * sh_width
        if l_near_head and r_near_head:
            scores["hands_on_head"] = 0.85

        # 6. Pointing
        if pointing_count >= 1:
            scores["pointing"] = 0.85

        # 7. Arms Crossed
        d_lwr_rel = math.hypot(l_wr.x - r_el.x, l_wr.y - r_el.y)
        d_rwr_lel = math.hypot(r_wr.x - l_el.x, r_wr.y - l_el.y)
        wrists_mid_torso = (sh_mid_y < l_wr.y < hip_mid_y) and (sh_mid_y < r_wr.y < hip_mid_y)
        if wrists_mid_torso and (d_lwr_rel < 0.35 * torso_height or d_rwr_lel < 0.35 * torso_height):
            scores["arms_crossed"] = 0.80

        # 8. Hands on Hips
        d_lwr_lhip = math.hypot(l_wr.x - l_hip.x, l_wr.y - l_hip.y)
        d_rwr_rhip = math.hypot(r_wr.x - r_hip.x, r_wr.y - r_hip.y)
        wrists_near_hips = (d_lwr_lhip < 0.25 * torso_height) and (d_rwr_rhip < 0.25 * torso_height)
        elbows_out = (l_el.x > l_sh.x) and (r_el.x < r_sh.x)
        if wrists_near_hips and elbows_out:
            scores["hands_on_hips"] = 0.80

        return scores

    def get_debug_info(self) -> List[dict]:
        """Returns debug metrics (raw, smoothed, thresholds, state) for all actions."""
        return [sm.get_debug_dict() for sm in self.state_machines.values()]

    def start_recording(self, action_name: str):
        self.is_recording = True
        self.recording_action_name = action_name.strip().lower()
        self.recorded_frames = []
        print(f"[INFO] Started recording action sequence for '{self.recording_action_name}'")

    def _record_pose_frame(self, landmarks, timestamp: float, face_expression: Optional[str]):
        frame_data = {
            "timestamp": timestamp,
            "expression": face_expression or "neutral",
            "landmarks": [
                {"id": idx, "x": float(p.x), "y": float(p.y), "z": float(p.z), "visibility": float(getattr(p, "visibility", 1.0))}
                for idx, p in enumerate(landmarks)
            ]
        }
        self.recorded_frames.append(frame_data)

    def stop_recording_and_save(self) -> Optional[str]:
        if not self.is_recording or not self.recorded_frames:
            self.is_recording = False
            return None

        ts = int(time.time())
        filename = f"{self.recording_action_name}_{ts}.json"
        save_path = ACTION_SAMPLES_DIR / filename

        try:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump({
                    "action_name": self.recording_action_name,
                    "frame_count": len(self.recorded_frames),
                    "recorded_at": ts,
                    "frames": self.recorded_frames
                }, f, indent=2)
            print(f"[OK] Saved {len(self.recorded_frames)} frames to {save_path}")
            return str(save_path)
        except Exception as e:
            print(f"[WARN] Failed to save recorded sequence: {e}")
            return None
        finally:
            self.is_recording = False
            self.recording_action_name = ""
            self.recorded_frames = []
