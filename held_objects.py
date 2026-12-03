"""
held_objects.py
Spatial-temporal association between detected hands and held objects.
Associates YOLO objects, custom taught objects, or detected weapons
with a person's left and right hands using expanded boundary regions
and hysteresis state machines.
All comments and symbols in English.
"""

import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

import config
from temporal_filter import TemporalStateMachine


class HeldObjectAssociator:
    """
    Associates objects with left and right hands.
    Uses expanded hand boundary boxes and temporal persistence.
    """

    def __init__(self, expansion_factor: float = 1.45):
        self.expansion_factor = expansion_factor
        # person_id -> {"left": {"object": str, "state_machine": TemporalStateMachine}, "right": ...}
        self.hand_associations: Dict[str, dict] = {}

    def _get_expanded_box(self, hand_bbox: Tuple[int, int, int, int], frame_shape: tuple) -> Tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = hand_bbox
        bw = x2 - x1
        bh = y2 - y1

        pad_w = int(bw * (self.expansion_factor - 1.0) / 2.0)
        pad_h = int(bh * (self.expansion_factor - 1.0) / 2.0)

        ex1 = max(0, x1 - pad_w)
        ey1 = max(0, y1 - pad_h)
        ex2 = min(w, x2 + pad_w)
        ey2 = min(h, y2 + pad_h)
        return (ex1, ey1, ex2, ey2)

    def associate_hands_with_objects(
        self,
        hands_info: List[dict],
        detected_objects: List[dict],
        person_id: str,
        frame_shape: tuple
    ) -> Dict[str, Optional[dict]]:
        """
        Determines what each hand is holding.
        Returns: {"left_hand": obj_dict or None, "right_hand": obj_dict or None}
        """
        result = {"left_hand": None, "right_hand": None}
        now = time.time()

        if person_id not in self.hand_associations:
            self.hand_associations[person_id] = {
                "left": {
                    "object_name": None,
                    "sm": TemporalStateMachine("held_left", enter_threshold=0.55, exit_threshold=0.30, confirm_duration=0.35, min_display_time=1.0)
                },
                "right": {
                    "object_name": None,
                    "sm": TemporalStateMachine("held_right", enter_threshold=0.55, exit_threshold=0.30, confirm_duration=0.35, min_display_time=1.0)
                }
            }

        for hand in hands_info:
            hand_label = hand.get("label", "")
            is_left = "left" in hand_label.lower()
            hand_key = "left" if is_left else "right"
            res_key = "left_hand" if is_left else "right_hand"

            hand_bbox = hand.get("bbox")
            if not hand_bbox:
                continue

            ex_box = self._get_expanded_box(hand_bbox, frame_shape)
            hx1, hy1, hx2, hy2 = ex_box
            hcx = (hand_bbox[0] + hand_bbox[2]) / 2.0
            hcy = (hand_bbox[1] + hand_bbox[3]) / 2.0

            best_obj = None
            best_dist = float("inf")

            for obj in detected_objects:
                # Do not associate a person with their own hand
                cls_name = obj.get("cls_name", "").lower()
                if cls_name == "person":
                    continue

                # Object coordinates
                if "xyxy" in obj:
                    ox1, oy1, ox2, oy2 = obj["xyxy"]
                elif "box" in obj:
                    bx, by, bw, bh = obj["box"]
                    ox1, oy1, ox2, oy2 = bx, by, bx + bw, by + bh
                else:
                    continue

                ocx = (ox1 + ox2) / 2.0
                ocy = (oy1 + oy2) / 2.0

                # Check if object center is inside expanded hand box or overlaps
                overlap = not (ox2 < hx1 or ox1 > hx2 or oy2 < hy1 or oy1 > hy2)
                inside = (hx1 <= ocx <= hx2 and hy1 <= ocy <= hy2)

                if overlap or inside:
                    dist = math.hypot(ocx - hcx, ocy - hcy)
                    if dist < best_dist:
                        best_dist = dist
                        best_obj = obj

            entry = self.hand_associations[person_id][hand_key]
            if best_obj is not None:
                obj_name = best_obj.get("display_name") or best_obj.get("name") or best_obj.get("cls_name", "object")
                entry["sm"].update(0.85, timestamp=now)
                entry["object_name"] = obj_name
                best_obj_copy = dict(best_obj)
                best_obj_copy["held_name"] = obj_name
                result[res_key] = best_obj_copy
            else:
                entry["sm"].update(0.10, timestamp=now)
                if entry["sm"].is_active(timestamp=now) and entry["object_name"]:
                    result[res_key] = {"held_name": entry["object_name"]}

        return result

    def get_held_summary_str(self, held_dict: Dict[str, Optional[dict]]) -> str:
        """Formats held items into a clean display subtitle."""
        parts = []
        if held_dict.get("right_hand"):
            name = held_dict["right_hand"].get("held_name", "object")
            parts.append(f"Right hand: {name}")
        if held_dict.get("left_hand"):
            name = held_dict["left_hand"].get("held_name", "object")
            parts.append(f"Left hand: {name}")
        return " • ".join(parts)
