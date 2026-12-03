"""
posture_attention.py
Neutral, explainable posture signals and strictly governed attention level scoring.

Key Rules:
  1. Posture signals ('hand not visible', 'hand in pocket', 'hand behind back', 'standing still')
     remain neutral informational tags only. They can NEVER raise the alert level.
  2. Alert level formula:
       - 'High': strictly requires confirmed weapon candidate ('Possible firearm - verify' or 'Possible knife - verify').
       - 'Low': explicit aggressive physical action ('fighting', 'punching') confirmed by state machine,
                optionally boosted by apparent angry expression.
       - 'None': default.
  3. 'Why' breakdown explanation panel lists exact contributing signals and weights.
  4. Explicit research & heuristic disclaimer: informational heuristics only, not reliable for real security decisions.

All comments and symbols in English.
"""

from collections import deque
import math
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

import config
from temporal_filter import TemporalStateMachine


class PostureAttentionEngine:
    """
    Evaluates neutral body posture signals and computes explainable, strictly-governed Attention Levels.
    """

    LEVEL_NONE = "None"
    LEVEL_LOW = "Low"
    LEVEL_HIGH = "High"

    DISCLAIMER = (
        "Notice: Heuristic research indicators only. Posture tags are informational. "
        "Not validated, suitable, or reliable for real-world safety or security decisions."
    )

    AGGRESSIVE_ACTIONS = {"fighting", "punching", "kicking", "aggressive"}

    def __init__(
        self,
        still_duration_sec: float = 10.0,
        still_motion_threshold: float = 0.025,
        weights: Optional[dict] = None
    ):
        self.enabled = False  # Toggle with 's'
        self.still_duration_sec = still_duration_sec
        self.still_motion_threshold = still_motion_threshold

        # Configurable signal weights for Explainable Why panel
        self.weights = weights or {
            "weapon_candidate": 1.00,
            "aggressive_action": 0.70,
            "angry_expression_boost": 0.20,
            "hand_not_visible": 0.00,  # 0.00 because posture alone cannot raise alert
            "hand_in_pocket": 0.00,
            "hand_behind_back": 0.00,
            "standing_still": 0.00
        }

        # Track history for motion estimation: person_id -> deque of (timestamp, torso_pos)
        self.motion_history: Dict[str, deque] = {}

        # Temporal state machines per signal per person
        self.signal_sms: Dict[str, Dict[str, TemporalStateMachine]] = {}

    def toggle(self) -> bool:
        """Toggles posture signals and attention level evaluation on/off (key 's')."""
        self.enabled = not self.enabled
        return self.enabled

    def _get_sm(self, person_id: str, signal_name: str) -> TemporalStateMachine:
        if person_id not in self.signal_sms:
            self.signal_sms[person_id] = {}
        if signal_name not in self.signal_sms[person_id]:
            self.signal_sms[person_id][signal_name] = TemporalStateMachine(
                name=signal_name,
                enter_threshold=0.60,
                exit_threshold=0.35,
                confirm_duration=0.50,
                min_display_time=1.2,
                grace_period=0.4
            )
        return self.signal_sms[person_id][signal_name]

    def evaluate_person(
        self,
        person_id: str,
        pose_landmarks,
        hands_info: Optional[List[dict]] = None,
        has_confirmed_weapon: bool = False,
        confirmed_actions: Optional[List[Tuple[str, float, str]]] = None,
        face_expression: Optional[str] = None
    ) -> dict:
        """
        Evaluates body posture, hand visibility, actions, expressions, and weapons.
        Strict rule: Posture signals alone can NEVER raise the alert level.
        """
        now = time.time()
        if not self.enabled or pose_landmarks is None:
            return {
                "attention_level": self.LEVEL_NONE,
                "active_flags": [],
                "why_breakdown": [],
                "total_score": 0.0,
                "disclaimer": self.DISCLAIMER
            }

        lm = pose_landmarks
        l_sh = lm[11]
        r_sh = lm[12]
        l_wr = lm[15]
        r_wr = lm[16]
        l_hip = lm[23]
        r_hip = lm[24]

        torso_height = max(abs((l_hip.y + r_hip.y) / 2.0 - (l_sh.y + r_sh.y) / 2.0), 0.15)
        torso_mid_x = (l_sh.x + r_sh.x) / 2.0
        torso_mid_y = (l_sh.y + r_sh.y) / 2.0

        # Motion tracking
        if person_id not in self.motion_history:
            self.motion_history[person_id] = deque(maxlen=60)
        self.motion_history[person_id].append((now, np.array([torso_mid_x, torso_mid_y], dtype=np.float32)))

        active_flags = []
        why_breakdown = []

        # -------------------------------------------------------------
        # 1. Informational Posture: Hand not visible
        # -------------------------------------------------------------
        lw_vis = getattr(l_wr, "visibility", 1.0)
        rw_vis = getattr(r_wr, "visibility", 1.0)
        hand_count = len(hands_info) if hands_info else 0

        hand_missing_signal = (lw_vis < 0.40 or rw_vis < 0.40) or (hand_count < 2 and (l_wr.y > l_sh.y or r_wr.y > r_sh.y))
        sm_hand_missing = self._get_sm(person_id, "hand_not_visible")
        if sm_hand_missing.update(0.85 if hand_missing_signal else 0.10, timestamp=now):
            flag_desc = "hand not visible"
            active_flags.append(flag_desc)
            why_breakdown.append({
                "signal": flag_desc,
                "weight": 0.00,
                "description": "Wrist / hand landmark occluded (neutral tag, 0 alert weight)"
            })

        # -------------------------------------------------------------
        # 2. Informational Posture: Hand in pocket
        # -------------------------------------------------------------
        l_near_hip = math.hypot(l_wr.x - l_hip.x, l_wr.y - l_hip.y) < 0.22 * torso_height
        r_near_hip = math.hypot(r_wr.x - r_hip.x, r_wr.y - r_hip.y) < 0.22 * torso_height
        pocket_signal = (l_near_hip and lw_vis < 0.65) or (r_near_hip and rw_vis < 0.65)

        sm_pocket = self._get_sm(person_id, "hand_in_pocket")
        if sm_pocket.update(0.90 if pocket_signal else 0.10, timestamp=now):
            flag_desc = "hand in pocket"
            active_flags.append(flag_desc)
            why_breakdown.append({
                "signal": flag_desc,
                "weight": 0.00,
                "description": "Wrist near hip boundary with hand occluded (neutral tag, 0 alert weight)"
            })

        # -------------------------------------------------------------
        # 3. Informational Posture: Hand behind back
        # -------------------------------------------------------------
        l_behind = (l_wr.z > l_hip.z + 0.10) or (abs(l_wr.x - torso_mid_x) < 0.12 * torso_height and lw_vis < 0.50)
        r_behind = (r_wr.z > r_hip.z + 0.10) or (abs(r_wr.x - torso_mid_x) < 0.12 * torso_height and rw_vis < 0.50)
        behind_signal = (l_behind or r_behind)

        sm_behind = self._get_sm(person_id, "hand behind back")
        if sm_behind.update(0.85 if behind_signal else 0.10, timestamp=now):
            flag_desc = "hand behind back"
            active_flags.append(flag_desc)
            why_breakdown.append({
                "signal": flag_desc,
                "weight": 0.00,
                "description": "Wrist positioned behind torso boundary (neutral tag, 0 alert weight)"
            })

        # -------------------------------------------------------------
        # 4. Informational Posture: Standing still for a long time
        # -------------------------------------------------------------
        history = self.motion_history[person_id]
        still_signal = False
        if len(history) >= 20:
            dt = history[-1][0] - history[0][0]
            if dt >= min(self.still_duration_sec, 6.0):
                positions = [item[1] for item in history]
                spread = np.max(positions, axis=0) - np.min(positions, axis=0)
                displacement = float(np.linalg.norm(spread))
                if displacement < self.still_motion_threshold:
                    still_signal = True

        sm_still = self._get_sm(person_id, "standing_still")
        if sm_still.update(0.85 if still_signal else 0.10, timestamp=now):
            flag_desc = "standing still"
            active_flags.append(flag_desc)
            why_breakdown.append({
                "signal": flag_desc,
                "weight": 0.00,
                "description": f"Torso motion < {self.still_motion_threshold:.2f} over sustained window (neutral tag, 0 alert weight)"
            })

        # -------------------------------------------------------------
        # 5. Strict Alert Level Calculation
        # - High: strictly requires confirmed weapon candidate
        # - Low: explicit aggressive physical action (fighting, punching) confirmed by state machine
        # - None: default (posture flags alone NEVER raise alert level)
        # -------------------------------------------------------------
        attention_level = self.LEVEL_NONE
        total_score = 0.0

        if has_confirmed_weapon:
            attention_level = self.LEVEL_HIGH
            w_weight = self.weights.get("weapon_candidate", 1.00)
            total_score = w_weight
            why_breakdown.insert(0, {
                "signal": "CONFIRMED WEAPON CANDIDATE",
                "weight": w_weight,
                "description": "Two-stage verified firearm / blade detected (CLIP verified)"
            })
        else:
            # Check for confirmed aggressive physical action
            has_aggressive = False
            act_name_found = ""
            for act_tuple in (confirmed_actions or []):
                act_name = act_tuple[0].lower()
                if any(agg in act_name for agg in self.AGGRESSIVE_ACTIONS):
                    has_aggressive = True
                    act_name_found = act_name
                    break

            if has_aggressive:
                attention_level = self.LEVEL_LOW
                act_weight = self.weights.get("aggressive_action", 0.70)
                total_score = act_weight
                why_breakdown.insert(0, {
                    "signal": f"AGGRESSIVE ACTION: {act_name_found.upper()}",
                    "weight": act_weight,
                    "description": f"Physical aggressive action confirmed by temporal state machine"
                })

                # Optional boost if face expression is angry
                if face_expression and face_expression.lower() in ("anger", "angry"):
                    boost = self.weights.get("angry_expression_boost", 0.20)
                    total_score = min(0.95, total_score + boost)
                    why_breakdown.insert(1, {
                        "signal": "APPARENT EXPRESSION: ANGRY",
                        "weight": boost,
                        "description": "Aggression score boosted by apparent angry facial expression"
                    })

        return {
            "attention_level": attention_level,
            "active_flags": active_flags,
            "why_breakdown": why_breakdown,
            "total_score": total_score,
            "disclaimer": self.DISCLAIMER
        }

    def cleanup_old_tracks(self, active_person_ids: set):
        stale = [pid for pid in self.signal_sms if pid not in active_person_ids]
        for pid in stale:
            del self.signal_sms[pid]
            self.motion_history.pop(pid, None)
