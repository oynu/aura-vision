"""
vision/gesture_engine.py
Extensible, intentionality-guarded Gesture Command Engine.
Preserves all 5 legacy commands.json double-tap / double-fist commands while adding
customizable hold and swipe gesture bindings persisted in data/gesture_bindings.json.
"""

import copy
import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import actions
from gestures import HandGestureController
from vision.models import GestureFeedback, HandDetection
from vision.runtime import ROOT_DIR

BINDINGS_PATH = ROOT_DIR / "data" / "gesture_bindings.json"
LEGACY_COMMANDS_PATH = ROOT_DIR / "commands.json"

DEFAULT_MODERN_BINDINGS: Dict[str, dict] = {
    "swipe_right": {
        "label": "Swipe Hand Right",
        "trigger_type": "swipe",
        "action": "app_next_section",
        "hold_sec": 0.0,
        "cooldown_sec": 0.85,
        "min_confidence": 0.60,
        "enabled": True,
    },
    "swipe_left": {
        "label": "Swipe Hand Left",
        "trigger_type": "swipe",
        "action": "app_prev_section",
        "hold_sec": 0.0,
        "cooldown_sec": 0.85,
        "min_confidence": 0.60,
        "enabled": True,
    },
    "pinch_index": {
        "label": "Pinch Hold (Thumb + Index)",
        "trigger_type": "hold",
        "action": "next_tab",
        "hold_sec": 0.55,
        "cooldown_sec": 1.20,
        "min_confidence": 0.65,
        "enabled": True,
    },
    "open_palm": {
        "label": "Open Hand Hold",
        "trigger_type": "hold",
        "action": "app_toggle_overlays",
        "hold_sec": 0.85,
        "cooldown_sec": 1.50,
        "min_confidence": 0.70,
        "enabled": True,
    },
    "pointing": {
        "label": "One Finger Raised (Pointing)",
        "trigger_type": "hold",
        "action": "app_capture_snapshot",
        "hold_sec": 0.75,
        "cooldown_sec": 1.50,
        "min_confidence": 0.70,
        "enabled": True,
    },
    "victory": {
        "label": "Victory / Peace Hold",
        "trigger_type": "hold",
        "action": "app_cycle_preset",
        "hold_sec": 0.80,
        "cooldown_sec": 1.50,
        "min_confidence": 0.70,
        "enabled": True,
    },
    "thumbs_up": {
        "label": "Thumbs Up Hold",
        "trigger_type": "hold",
        "action": "none",
        "hold_sec": 0.80,
        "cooldown_sec": 1.50,
        "min_confidence": 0.70,
        "enabled": False,
    },
    "ok_sign": {
        "label": "OK Sign Hold",
        "trigger_type": "hold",
        "action": "none",
        "hold_sec": 0.80,
        "cooldown_sec": 1.50,
        "min_confidence": 0.70,
        "enabled": False,
    },
}


class GestureEngine:
    """Evaluates legacy double-tap commands and modern configurable hold/swipe bindings."""

    def __init__(
        self,
        bindings_path: Path = BINDINGS_PATH,
        legacy_path: Path = LEGACY_COMMANDS_PATH,
        on_app_action: Optional[Callable[[str], Tuple[bool, str]]] = None,
    ):
        self.bindings_path = Path(bindings_path)
        self.legacy_path = Path(legacy_path)
        self.on_app_action = on_app_action
        self.lock = threading.RLock()

        self.legacy_ctrl = HandGestureController(commands_path=self.legacy_path)
        self.bindings: Dict[str, dict] = {}
        self.load_bindings()

        # Intentionality / anti-accidental state
        self._hold_gesture: Optional[str] = None
        self._hold_start_t: float = 0.0
        self._hold_consumed: bool = False  # Requires releasing gesture before re-triggering
        self._last_trigger_by_key: Dict[str, float] = {}
        self._last_global_trigger_t: float = 0.0
        self._global_cooldown_sec: float = 0.60

        self._last_feedback = GestureFeedback()

    def load_bindings(self) -> Dict[str, dict]:
        with self.lock:
            merged = copy.deepcopy(DEFAULT_MODERN_BINDINGS)
            if self.bindings_path.exists():
                try:
                    raw = json.loads(self.bindings_path.read_text(encoding="utf-8"))
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            if k in merged:
                                merged[k].update(v)
                            else:
                                merged[k] = v
                except Exception as exc:
                    print(f"[GESTURE WARN] Failed loading {self.bindings_path}: {exc}")
            self.bindings = merged
            self.save_bindings()
            return copy.deepcopy(self.bindings)

    def save_bindings(self) -> None:
        with self.lock:
            self.bindings_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.bindings_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.bindings, indent=2), encoding="utf-8")
            tmp.replace(self.bindings_path)

    def reset_defaults(self) -> Dict[str, dict]:
        with self.lock:
            self.bindings = copy.deepcopy(DEFAULT_MODERN_BINDINGS)
            self.save_bindings()
            return copy.deepcopy(self.bindings)

    def update_binding(
        self,
        gesture_key: str,
        action: Optional[str] = None,
        enabled: Optional[bool] = None,
        hold_sec: Optional[float] = None,
        cooldown_sec: Optional[float] = None,
        min_confidence: Optional[float] = None,
    ) -> None:
        with self.lock:
            if gesture_key.startswith("legacy:"):
                raw_k = gesture_key[len("legacy:"):]
                if raw_k in self.legacy_ctrl.commands:
                    if action is not None:
                        self.legacy_ctrl.commands[raw_k]["action"] = action
                        info = actions.AVAILABLE_ACTIONS.get(action)
                        if info:
                            self.legacy_ctrl.commands[raw_k]["description"] = info["label"]
                    self.legacy_path.write_text(json.dumps(self.legacy_ctrl.commands, indent=2), encoding="utf-8")
                return
            if gesture_key in self.bindings:
                b = self.bindings[gesture_key]
                if action is not None:
                    b["action"] = action
                if enabled is not None:
                    b["enabled"] = bool(enabled)
                if hold_sec is not None:
                    b["hold_sec"] = max(0.0, float(hold_sec))
                if cooldown_sec is not None:
                    b["cooldown_sec"] = max(0.2, float(cooldown_sec))
                if min_confidence is not None:
                    b["min_confidence"] = max(0.3, min(0.95, float(min_confidence)))
                self.save_bindings()
            elif gesture_key in self.legacy_ctrl.commands:
                if action is not None:
                    self.legacy_ctrl.commands[gesture_key]["action"] = action
                    info = actions.AVAILABLE_ACTIONS.get(action)
                    if info:
                        self.legacy_ctrl.commands[gesture_key]["description"] = info["label"]
                self.legacy_path.write_text(json.dumps(self.legacy_ctrl.commands, indent=2), encoding="utf-8")

    def get_all_bindings_view(self) -> List[dict]:
        """Returns unified list of modern and legacy bindings for the UI."""
        with self.lock:
            rows = []
            for k, b in self.bindings.items():
                rows.append({"key": k, "kind": b.get("trigger_type", "hold"), **b})
            for k, lc in self.legacy_ctrl.commands.items():
                rows.append({
                    "key": f"legacy:{k}",
                    "kind": "double_tap",
                    "label": f"Legacy: {k}",
                    "trigger_type": "double_tap",
                    "action": lc.get("action", "none"),
                    "hold_sec": 0.0,
                    "cooldown_sec": 1.3,
                    "min_confidence": 0.70,
                    "enabled": True,
                })
            return rows

    def _dispatch_action(self, gesture_key: str, action_id: str) -> Tuple[bool, str]:
        if not action_id or action_id == "none":
            return False, "No action"
        if action_id.startswith("app_"):
            if self.on_app_action is not None:
                return self.on_app_action(action_id)
            return False, f"App action '{action_id}' has no handler"
        return actions.execute_action(action_id)

    def process(
        self,
        hands: List[HandDetection],
        enabled: bool = True,
        default_hold_scale: float = 1.0,
        global_cooldown_scale: float = 1.0,
        min_conf_override: Optional[float] = None,
    ) -> GestureFeedback:
        now = time.time()
        if not enabled or not hands:
            self._hold_gesture = None
            self._hold_consumed = False
            self.legacy_ctrl.current_pinched_finger = None
            if (now - self._last_feedback.timestamp) < 2.5:
                return GestureFeedback(
                    triggered_gesture=self._last_feedback.triggered_gesture,
                    triggered_action=self._last_feedback.triggered_action,
                    message=self._last_feedback.message,
                    timestamp=self._last_feedback.timestamp,
                )
            return GestureFeedback()

        primary = hands[0]

        # 1. Run preserved legacy double-pinch & double-fist state machine
        self.legacy_ctrl.enabled = True
        trig_key, trig_msg = self.legacy_ctrl.process_hand_landmarks(primary.landmarks_px)
        if trig_key:
            self._hold_gesture = None
            self._hold_consumed = True
            self._last_global_trigger_t = now
            self._last_feedback = GestureFeedback(
                triggered_gesture=trig_key,
                triggered_action=self.legacy_ctrl.last_action_name,
                message=trig_msg,
                timestamp=now,
            )
            return self._last_feedback

        if self.legacy_ctrl.pending_close_active:
            return GestureFeedback(message=self.legacy_ctrl.last_action_msg, timestamp=now)

        # Inhibit modern triggers if legacy double-tap is mid-sequence
        legacy_in_flight = (
            self.legacy_ctrl.fist_state != "IDLE"
            or any(st in ("TAP_1", "RELEASED") for st in self.legacy_ctrl.finger_states.values())
        )
        if legacy_in_flight:
            self._hold_gesture = None
            return GestureFeedback(
                triggered_gesture=self._last_feedback.triggered_gesture if (now - self._last_feedback.timestamp) < 2.5 else None,
                triggered_action=self._last_feedback.triggered_action if (now - self._last_feedback.timestamp) < 2.5 else None,
                message=self._last_feedback.message if (now - self._last_feedback.timestamp) < 2.5 else "",
                timestamp=self._last_feedback.timestamp,
            )

        with self.lock:
            # 2. Check horizontal swipe bindings
            if primary.swipe_dir and primary.swipe_dir in self.bindings:
                b = self.bindings[primary.swipe_dir]
                cd = float(b.get("cooldown_sec", 0.85)) * global_cooldown_scale
                last_t = self._last_trigger_by_key.get(primary.swipe_dir, 0.0)
                if (
                    b.get("enabled")
                    and b.get("action", "none") != "none"
                    and (now - last_t) >= cd
                    and (now - self._last_global_trigger_t) >= self._global_cooldown_sec
                ):
                    ok, msg = self._dispatch_action(primary.swipe_dir, b["action"])
                    if ok:
                        self._last_trigger_by_key[primary.swipe_dir] = now
                        self._last_global_trigger_t = now
                        self._hold_gesture = None
                        self._last_feedback = GestureFeedback(
                            triggered_gesture=b.get("label", primary.swipe_dir),
                            triggered_action=b["action"],
                            message=msg,
                            timestamp=now,
                        )
                        return self._last_feedback

            # 3. Check intentional hold bindings
            sign = primary.gesture
            b = self.bindings.get(sign)
            min_c = max(float(b.get("min_confidence", 0.65)), float(min_conf_override or 0.0)) if b else 1.0

            if b and b.get("enabled") and b.get("trigger_type") == "hold" and b.get("action", "none") != "none" and primary.gesture_conf >= min_c:
                cd = float(b.get("cooldown_sec", 1.2)) * global_cooldown_scale
                last_t = self._last_trigger_by_key.get(sign, 0.0)
                hold_req = max(0.20, float(b.get("hold_sec", 0.6)) * default_hold_scale)

                if self._hold_gesture != sign:
                    self._hold_gesture = sign
                    self._hold_start_t = now
                    self._hold_consumed = False

                if self._hold_consumed or (now - last_t) < cd or (now - self._last_global_trigger_t) < self._global_cooldown_sec:
                    prog = 0.0
                else:
                    elapsed = now - self._hold_start_t
                    prog = min(1.0, elapsed / hold_req)
                    if elapsed >= hold_req:
                        ok, msg = self._dispatch_action(sign, b["action"])
                        self._hold_consumed = True
                        if ok:
                            self._last_trigger_by_key[sign] = now
                            self._last_global_trigger_t = now
                            self._last_feedback = GestureFeedback(
                                active_hold_gesture=None,
                                hold_progress=0.0,
                                triggered_gesture=b.get("label", sign),
                                triggered_action=b["action"],
                                message=msg,
                                timestamp=now,
                            )
                            return self._last_feedback

                return GestureFeedback(
                    active_hold_gesture=sign if (not self._hold_consumed and (now - last_t) >= cd and (now - self._last_global_trigger_t) >= self._global_cooldown_sec) else None,
                    hold_progress=round(prog, 2),
                    triggered_gesture=self._last_feedback.triggered_gesture if (now - self._last_feedback.timestamp) < 2.5 else None,
                    triggered_action=self._last_feedback.triggered_action if (now - self._last_feedback.timestamp) < 2.5 else None,
                    message=self._last_feedback.message if (now - self._last_feedback.timestamp) < 2.5 else "",
                    timestamp=self._last_feedback.timestamp,
                )
            else:
                self._hold_gesture = None
                self._hold_consumed = False

        if (now - self._last_feedback.timestamp) < 2.5:
            return GestureFeedback(
                triggered_gesture=self._last_feedback.triggered_gesture,
                triggered_action=self._last_feedback.triggered_action,
                message=self._last_feedback.message,
                timestamp=self._last_feedback.timestamp,
            )
        return GestureFeedback()
