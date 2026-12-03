"""
gestures.py
Hand gesture command controller using sequential pinches and double fist detection.
- Enforces strict finger disambiguation with relative margin checks (e.g. thumb-middle vs thumb-index).
- Rejects static holds (e.g. OK sign, raised middle finger, or long pinch holds) from triggering double-pinch commands.
- Dual-tap temporal state machine (OPEN -> PINCH_1 -> RELEASE_1 -> PINCH_2 -> TRIGGER).
- Double-fist ("fist x2") state machine safely closing active foreground window with cancel on open hand.
- Comprehensive telemetry and debug inspector data export.
- All code, comments, and strings in English.
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import actions
import config


class HandGestureController:
    """
    Robust state machine and gesture classifier for pinch sequences and double-fist window closure.
    """

    FINGER_TIPS = {
        "yellow": 8,   # Index (Yellow)
        "green": 12,   # Middle (Green)
        "blue": 16,    # Ring (Blue)
        "purple": 20   # Pinky (Purple)
    }

    THUMB_TIP = 4      # Thumb (Red)
    REF_START = 0      # Wrist
    REF_END = 9        # Middle MCP for hand metric scale

    def __init__(self, commands_path: Optional[Path] = None):
        self.commands_path = commands_path or config.COMMANDS_JSON_PATH
        self.commands = self.load_commands()

        # Operational toggle (defaults to True from config.SHOW_GESTURES)
        self.enabled = getattr(config, "SHOW_GESTURES", True)

        # Pinch hysteresis and distance thresholds
        self.thresh_close = 0.30
        self.thresh_open = 0.42
        self.pinch_margin = 0.05       # Target finger must be closest by at least 0.05 margin

        # Pinch temporal parameters
        self.min_tap_dt = 0.06         # Minimum release time before 2nd tap
        self.double_tap_window = 0.85  # Maximum window between tap 1 release and tap 2
        self.max_tap_duration = 0.38   # Pinch held > 0.38s is classified as STATIC_HOLD
        self.pinch_cooldown_duration = 1.3
        self.last_pinch_execution_time = 0.0

        # Per-finger pinch state tracking
        self.finger_states: Dict[str, str] = {f: "IDLE" for f in self.FINGER_TIPS}
        self.finger_tap_time: Dict[str, float] = {f: 0.0 for f in self.FINGER_TIPS}
        self.finger_release_time: Dict[str, float] = {f: 0.0 for f in self.FINGER_TIPS}
        self.finger_hold_start: Dict[str, float] = {f: 0.0 for f in self.FINGER_TIPS}
        self.norm_distances: Dict[str, float] = {f: 1.0 for f in self.FINGER_TIPS}
        self.current_pinched_finger: Optional[str] = None

        # Static gesture inhibitors
        self.is_ok_sign: bool = False
        self.is_middle_finger_gesture: bool = False

        # Fist state machine variables
        self.fist_state = "IDLE"  # "IDLE", "FIST_1_HOLD", "FIST_1_CONFIRMED", "RELEASED", "FIST_2_HOLD"
        self.fist_start_time = 0.0
        self.fist_release_time = 0.0
        self.fist_hold_min = 0.18
        self.fist_release_max = 1.20
        self.fist_cooldown_duration = 2.0
        self.last_fist_execution_time = 0.0
        self.last_fist_score = 0.0

        # Pending window close confirmation (0.7s delay)
        self.pending_close_active = False
        self.pending_close_start_time = 0.0
        self.pending_close_window_title = ""
        self.close_confirm_duration = config.CLOSE_WINDOW_CONFIRM_SEC

        # Telemetry and notifications
        self.last_action_name = ""
        self.last_action_msg = ""
        self.last_action_time = 0.0
        self.closest_finger_info = {"finger": "none", "margin": 0.0}

    def load_commands(self) -> dict:
        """Load gesture command definitions from commands.json."""
        if self.commands_path.exists():
            try:
                with open(self.commands_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[WARN] Error reading commands.json: {e}")
        return {}

    def toggle(self) -> bool:
        """Toggle gesture command recognition (key 'g')."""
        self.enabled = not self.enabled
        self.reset_states()
        return self.enabled

    def reset_states(self):
        """Reset internal temporal states and cancel pending actions."""
        self.finger_states = {f: "IDLE" for f in self.FINGER_TIPS}
        self.finger_tap_time = {f: 0.0 for f in self.FINGER_TIPS}
        self.finger_release_time = {f: 0.0 for f in self.FINGER_TIPS}
        self.finger_hold_start = {f: 0.0 for f in self.FINGER_TIPS}
        self.fist_state = "IDLE"
        self.pending_close_active = False
        self.current_pinched_finger = None
        self.is_ok_sign = False
        self.is_middle_finger_gesture = False

    def check_is_fist(self, landmarks_px: list, ref_dist: float) -> Tuple[bool, bool, float]:
        """
        Evaluate if hand is in a closed fist or open hand using finger curl.
        Returns (is_fist, is_open_hand, fist_score [0.0 - 1.0]).
        """
        p_wrist = landmarks_px[0]

        def dist(p1, p2):
            return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

        finger_indices = [
            (8, 6, 5),    # Index: tip, pip, mcp
            (12, 10, 9),  # Middle: tip, pip, mcp
            (16, 14, 13), # Ring: tip, pip, mcp
            (20, 18, 17)  # Pinky: tip, pip, mcp
        ]

        fingers_curled = 0
        fingers_extended = 0

        for tip, pip, mcp in finger_indices:
            d_tip_wrist = dist(landmarks_px[tip], p_wrist)
            d_pip_wrist = dist(landmarks_px[pip], p_wrist)
            d_tip_mcp = dist(landmarks_px[tip], landmarks_px[mcp])

            # Curled: tip is close to MCP (knuckle), or folded inside PIP
            if d_tip_mcp < ref_dist * 0.45 or (d_tip_mcp < ref_dist * 0.55 and d_tip_wrist < d_pip_wrist * 1.05):
                fingers_curled += 1
            elif d_tip_mcp > ref_dist * 0.70 and d_tip_wrist > d_pip_wrist * 1.10:
                fingers_extended += 1

        # Thumb curl (tip 4 to index MCP 5)
        d_thumb_tip_mcp = dist(landmarks_px[4], landmarks_px[5])
        thumb_curled = d_thumb_tip_mcp < ref_dist * 0.60

        # Compute metric fist score (0.0 to 1.0)
        fist_score = (fingers_curled + (1.0 if thumb_curled else 0.0)) / 5.0
        self.last_fist_score = fist_score

        is_fist = (fingers_curled >= 4 and thumb_curled)
        is_open_hand = (fingers_curled <= 1 and fingers_extended >= 3)

        return is_fist, is_open_hand, fist_score

    def check_static_gestures(self, landmarks_px: list, ref_dist: float) -> Tuple[bool, bool]:
        """
        Detect static hand signs that must NEVER trigger dynamic commands:
        1. OK sign (Thumb & Index tips touching with Middle, Ring, Pinky extended).
        2. Raised Middle Finger (Middle extended, other digits curled).
        """
        p_wrist = landmarks_px[0]

        def dist(p1, p2):
            return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

        def is_finger_extended(tip_idx, mcp_idx, pip_idx):
            d_tm = dist(landmarks_px[tip_idx], landmarks_px[mcp_idx])
            d_tw = dist(landmarks_px[tip_idx], p_wrist)
            d_pw = dist(landmarks_px[pip_idx], p_wrist)
            return (d_tm > ref_dist * 0.65) and (d_tw > d_pw * 1.15)

        idx_ext = is_finger_extended(8, 5, 6)
        mid_ext = is_finger_extended(12, 9, 10)
        rng_ext = is_finger_extended(16, 13, 14)
        pnk_ext = is_finger_extended(20, 17, 18)

        d_thumb_index = dist(landmarks_px[4], landmarks_px[8]) / ref_dist

        # 1. OK Sign: Thumb + Index tip circle, other three fingers clearly extended
        is_ok = (d_thumb_index < 0.36) and mid_ext and rng_ext and pnk_ext

        # 2. Raised Middle Finger: Middle extended while Index, Ring, Pinky curled
        is_mid_raised = mid_ext and (not idx_ext) and (not rng_ext) and (not pnk_ext)

        return is_ok, is_mid_raised

    def process_hand_landmarks(self, landmarks_px: list) -> Tuple[Optional[str], str]:
        """
        Analyze hand landmarks to detect pinches and double-fist gesture sequences.
        Disambiguates finger touches, rejects static holds, and enforces double-tap windows.
        Returns (triggered_gesture_key, action_message).
        """
        if not self.enabled or len(landmarks_px) < 21:
            self.current_pinched_finger = None
            return None, ""

        now = time.time()

        # Compute metric hand scale (wrist to middle MCP)
        p_wrist = landmarks_px[self.REF_START]
        p_mcp = landmarks_px[self.REF_END]
        ref_dist = math.hypot(p_mcp[0] - p_wrist[0], p_mcp[1] - p_wrist[1])
        if ref_dist < 5.0:
            return None, ""

        # --- 1. STATIC GESTURE CHECKS (OK SIGN & MIDDLE FINGER) ---
        is_ok, is_mid_raised = self.check_static_gestures(landmarks_px, ref_dist)
        self.is_ok_sign = is_ok
        self.is_middle_finger_gesture = is_mid_raised

        # --- 2. DOUBLE FIST GESTURE ("fist x2") FOR ACTIVE WINDOW CLOSE ---
        is_fist, is_open, fist_score = self.check_is_fist(landmarks_px, ref_dist)

        # Handle pending confirmation countdown
        if self.pending_close_active:
            if is_open:
                # User opened hand: CANCEL close action!
                self.pending_close_active = False
                self.last_action_msg = "Window close cancelled (hand opened)"
                self.last_action_time = now
                print("[GESTURE] Window close cancelled by user opening hand.")
                return None, self.last_action_msg
            elif (now - self.pending_close_start_time) >= self.close_confirm_duration:
                # Countdown finished: execute close action!
                self.pending_close_active = False
                success, msg = actions.execute_action("close_active_window")
                self.last_action_name = "close_active_window"
                self.last_action_msg = msg
                self.last_action_time = now
                self.last_fist_execution_time = now
                self.fist_state = "IDLE"
                return "fist x2", msg
            else:
                remaining = self.close_confirm_duration - (now - self.pending_close_start_time)
                self.last_action_msg = f"Closing: '{self.pending_close_window_title[:16]}' in {remaining:.1f}s (open hand to cancel)"
                return None, self.last_action_msg

        # Fist state machine (IDLE -> FIST_1_HOLD -> FIST_1_CONFIRMED -> RELEASED -> FIST_2_HOLD -> TRIGGER)
        # Inhibited if static middle finger or OK sign is active
        if not is_mid_raised and not is_ok:
            if (now - self.last_fist_execution_time) > self.fist_cooldown_duration:
                if self.fist_state == "IDLE":
                    if is_fist:
                        self.fist_state = "FIST_1_HOLD"
                        self.fist_start_time = now

                elif self.fist_state == "FIST_1_HOLD":
                    if is_fist:
                        if (now - self.fist_start_time) >= self.fist_hold_min:
                            self.fist_state = "FIST_1_CONFIRMED"
                    else:
                        self.fist_state = "IDLE"

                elif self.fist_state == "FIST_1_CONFIRMED":
                    if not is_fist and is_open:
                        self.fist_state = "RELEASED"
                        self.fist_release_time = now
                    elif (now - self.fist_start_time) > self.fist_release_max:
                        self.fist_state = "IDLE"

                elif self.fist_state == "RELEASED":
                    if (now - self.fist_release_time) > self.fist_release_max:
                        self.fist_state = "IDLE"
                    elif is_fist:
                        self.fist_state = "FIST_2_HOLD"
                        self.fist_start_time = now

                elif self.fist_state == "FIST_2_HOLD":
                    if is_fist:
                        if (now - self.fist_start_time) >= self.fist_hold_min:
                            # Double fist confirmed!
                            self.fist_state = "IDLE"
                            _, win_title = actions.get_foreground_window_info()
                            self.pending_close_window_title = win_title or "Active Window"

                            if config.CLOSE_WINDOW_REQUIRE_CONFIRM:
                                self.pending_close_active = True
                                self.pending_close_start_time = now
                                self.last_action_msg = f"Closing: '{self.pending_close_window_title[:16]}' (open hand to cancel)"
                                self.last_action_time = now
                                return None, self.last_action_msg
                            else:
                                success, msg = actions.execute_action("close_active_window")
                                self.last_action_name = "close_active_window"
                                self.last_action_msg = msg
                                self.last_action_time = now
                                self.last_fist_execution_time = now
                                return "fist x2", msg
                    else:
                        self.fist_state = "IDLE"

        # --- 3. PINCH GESTURES WITH DISAMBIGUATION & STATIC REJECTION ---
        if (now - self.last_pinch_execution_time) < self.pinch_cooldown_duration:
            return None, ""

        p_thumb = landmarks_px[self.THUMB_TIP]

        # Compute normalized distances for all 4 fingers to thumb
        dists: Dict[str, float] = {}
        for fname, tip_idx in self.FINGER_TIPS.items():
            pt = landmarks_px[tip_idx]
            d_px = math.hypot(pt[0] - p_thumb[0], pt[1] - p_thumb[1])
            dists[fname] = d_px / ref_dist
        self.norm_distances = dists

        # Find closest and runner-up finger
        sorted_fingers = sorted(dists.items(), key=lambda item: item[1])
        closest_finger, closest_dist = sorted_fingers[0]
        second_finger, second_dist = sorted_fingers[1]
        margin = second_dist - closest_dist
        self.closest_finger_info = {"finger": closest_finger, "margin": margin}

        # Check if closest finger meets pinch contact criteria with strict margin
        valid_pinch_candidate = None
        if closest_dist < self.thresh_close and (margin >= self.pinch_margin or closest_dist <= second_dist * 0.82):
            valid_pinch_candidate = closest_finger

        # Inhibit pinch commands if hand is curled into a fist or active in fist state machine
        if is_fist or fist_score >= 0.60 or self.fist_state != "IDLE":
            valid_pinch_candidate = None

        # Static OK sign handling: if static OK sign is held, force yellow into STATIC_HOLD
        if is_ok:
            self.is_ok_sign = True
            if self.finger_states["yellow"] == "TAP_1":
                if (now - self.finger_hold_start["yellow"]) > 0.20:
                    self.finger_states["yellow"] = "STATIC_HOLD"
                    valid_pinch_candidate = None
        else:
            self.is_ok_sign = False

        # Inhibit any pinch if raised middle finger is shown
        if is_mid_raised:
            valid_pinch_candidate = None

        triggered_gesture = None
        triggered_msg = ""
        self.current_pinched_finger = valid_pinch_candidate

        # Update per-finger state machine
        for fname in self.FINGER_TIPS:
            cur_dist = dists[fname]
            cur_state = self.finger_states[fname]
            is_active_candidate = (valid_pinch_candidate == fname)

            if is_active_candidate:
                # Finger is currently in contact with thumb
                if cur_state == "IDLE":
                    self.finger_states[fname] = "TAP_1"
                    self.finger_tap_time[fname] = now
                    self.finger_hold_start[fname] = now

                elif cur_state == "TAP_1":
                    # Check if user is statically holding the pinch
                    if (now - self.finger_hold_start[fname]) > self.max_tap_duration:
                        self.finger_states[fname] = "STATIC_HOLD"

                elif cur_state == "RELEASED":
                    # Second tap within double-tap window!
                    dt = now - self.finger_release_time[fname]
                    if self.min_tap_dt <= dt <= self.double_tap_window:
                        gesture_key = f"red+{fname} x2"
                        triggered_gesture = gesture_key
                        triggered_msg = self._execute_gesture(gesture_key)
                        self.last_pinch_execution_time = now
                        self.reset_states()
                        return triggered_gesture, triggered_msg
                    else:
                        # Too fast or timed out: start as new TAP_1
                        self.finger_states[fname] = "TAP_1"
                        self.finger_tap_time[fname] = now
                        self.finger_hold_start[fname] = now

                elif cur_state == "STATIC_HOLD":
                    # Keep ignoring static holds until fully released
                    pass

            else:
                # Finger is not the active pinch candidate (or distance is open)
                if cur_dist > self.thresh_open:
                    if cur_state == "TAP_1":
                        hold_dur = now - self.finger_hold_start[fname]
                        if 0.03 <= hold_dur <= self.max_tap_duration:
                            # Valid tap release!
                            self.finger_states[fname] = "RELEASED"
                            self.finger_release_time[fname] = now
                        else:
                            self.finger_states[fname] = "IDLE"

                    elif cur_state == "RELEASED":
                        if (now - self.finger_release_time[fname]) > self.double_tap_window:
                            self.finger_states[fname] = "IDLE"

                    elif cur_state == "STATIC_HOLD":
                        # User finally released static hold
                        self.finger_states[fname] = "IDLE"

        return triggered_gesture, triggered_msg

    def _execute_gesture(self, gesture_key: str) -> str:
        """Dispatch action configured for given gesture key."""
        cmd_info = self.commands.get(gesture_key)
        if not cmd_info:
            return f"Unassigned gesture: {gesture_key}"

        action_name = cmd_info.get("action", "")
        desc = cmd_info.get("description", action_name)
        success, msg = actions.execute_action(action_name)

        self.last_action_name = action_name
        self.last_action_msg = msg
        self.last_action_time = time.time()
        print(f"[GESTURE] '{gesture_key}' -> {desc} ({msg})")
        return msg

    def get_notification(self) -> str:
        """Return temporary on-screen notification string if active."""
        if self.pending_close_active:
            return self.last_action_msg
        if self.last_action_msg and (time.time() - self.last_action_time) < 3.0:
            return self.last_action_msg
        return ""

    def get_debug_info(self) -> Dict[str, Any]:
        """
        Exposes full telemetry data for HUD and live gesture debug overlay.
        """
        now = time.time()
        pending_remaining = 0.0
        if self.pending_close_active:
            pending_remaining = max(0.0, self.close_confirm_duration - (now - self.pending_close_start_time))

        return {
            "enabled": self.enabled,
            "norm_distances": dict(self.norm_distances),
            "closest_finger": self.closest_finger_info.get("finger", "none"),
            "closest_margin": self.closest_finger_info.get("margin", 0.0),
            "thresh_close": self.thresh_close,
            "thresh_open": self.thresh_open,
            "fist_score": self.last_fist_score,
            "fist_state": self.fist_state,
            "finger_states": dict(self.finger_states),
            "active_pinch": self.current_pinched_finger,
            "is_ok_sign": self.is_ok_sign,
            "is_middle_finger_gesture": self.is_middle_finger_gesture,
            "last_action_name": self.last_action_name,
            "last_action_msg": self.last_action_msg,
            "last_action_time": self.last_action_time,
            "pending_close": self.pending_close_active,
            "pending_close_remaining": pending_remaining
        }
