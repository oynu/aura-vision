"""
detection_mode.py
Mode 2: Object detection, tracking, taught object search, and held-object association.
Features:
  - Asynchronous threaded YOLO worker with decoupled cadence.
  - Open-vocabulary YOLO-World switchable to fast COCO YOLO (key 'w').
  - False positive rejection: suppresses hallucinated objects on hands/faces while retaining held items.
  - Dedicated search for taught objects: hand-vicinity proposals, instant classifier, priority override.
  - Lightweight KCF/CSRT object tracking between detection frames with periodic re-verification.
  - Integration with TeachManager, MemoryStore, WeaponDetector, and HeldObjectAssociator.
  - EMA box smoothing and track confirmation hits.
All comments and symbols in English.
"""

import math
import os
import threading
import time
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np
from ultralytics import YOLO

import config
from teach_manager import TeachManager
from weapon_detector import WeaponDetector
from held_objects import HeldObjectAssociator
from tracking_mode import create_opencv_tracker
from utils import (
    draw_minimal_brackets,
    draw_clean_entity_card,
    draw_input_modal,
    draw_teaching_hud,
    draw_badge,
    smooth_box_ema
)


def compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return float(inter_area) / float(areaA + areaB - inter_area)


class YOLOTrackingWorker:
    """Asynchronous worker running YOLO + ByteTrack at decoupled cadence."""

    def __init__(self, mode: str = config.YOLO_MODE, imgsz: int = config.YOLO_IMGSZ):
        self.mode = mode
        self.imgsz = imgsz
        self.lock = threading.Lock()
        self.new_frame_event = threading.Event()
        self.stop_event = threading.Event()

        self.current_frame = None
        self.latest_detections = []
        self.is_running = True
        self.frame_counter = 0
        self.last_error = None

        self.model = None
        self._load_model(self.mode)

        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()
        print(f"[YOLO] Worker started in '{self.mode}' mode with imgsz={self.imgsz}.")

    def _load_model(self, mode: str):
        with self.lock:
            self.mode = mode
            if mode == "world":
                print(f"[YOLO] Loading YOLO-World ({config.YOLO_WORLD_MODEL})...")
                self.model = YOLO(config.YOLO_WORLD_MODEL)
                if hasattr(self.model, "set_classes"):
                    try:
                        self.model.set_classes(config.YOLO_WORLD_CLASSES)
                        print(f"[YOLO-World] Custom vocabulary configured: {len(config.YOLO_WORLD_CLASSES)} classes.")
                    except Exception as e:
                        print(f"[WARN] Failed to set YOLO-World classes: {e}")
                else:
                    print(f"[YOLO-World] Pre-baked ONNX vocabulary active ({len(config.YOLO_WORLD_CLASSES)} classes).")
            else:
                print(f"[YOLO] Loading COCO YOLO ({config.YOLO_COCO_MODEL})...")
                self.model = YOLO(config.YOLO_COCO_MODEL)

    def switch_mode(self) -> str:
        new_mode = "coco" if self.mode == "world" else "world"
        self._load_model(new_mode)
        return new_mode

    def update_taught_classes(self, taught_names: List[str]):
        """Dynamically includes custom taught object names into YOLO-World vocabulary in a non-blocking thread."""
        if self.mode == "world" and self.model is not None and taught_names:
            import threading
            def _async_set():
                try:
                    combined = list(set(config.YOLO_WORLD_CLASSES + taught_names))
                    with self.lock:
                        if self.model is not None and hasattr(self.model, "set_classes"):
                            self.model.set_classes(combined)
                            print(f"[YOLO-World] Vocabulary expanded asynchronously with {len(taught_names)} objects.")
                except Exception as e:
                    print(f"[WARN] Failed to set YOLO-World classes: {e}")
            threading.Thread(target=_async_set, daemon=True).start()

    def update_frame(self, frame: np.ndarray):
        self.frame_counter += 1
        if self.frame_counter % config.CADENCE_YOLO == 0:
            with self.lock:
                self.current_frame = frame.copy()
            self.new_frame_event.set()

    def get_latest_detections(self) -> list:
        with self.lock:
            return list(self.latest_detections)

    def _worker_loop(self):
        while self.is_running and not self.stop_event.is_set():
            self.new_frame_event.wait(timeout=0.1)
            self.new_frame_event.clear()

            with self.lock:
                if self.current_frame is None or self.model is None:
                    continue
                frame_to_process = self.current_frame
                self.current_frame = None
                active_model = self.model

            try:
                results = active_model.track(
                    frame_to_process,
                    persist=True,
                    tracker=config.YOLO_TRACKER,
                    conf=config.YOLO_CONFIDENCE,
                    iou=config.YOLO_IOU_THRESH,
                    imgsz=self.imgsz,
                    verbose=False
                )

                dets = []
                if results and len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes
                    for box in boxes:
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                        conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        cls_name = active_model.names.get(cls_id, f"obj_{cls_id}")
                        track_id = int(box.id[0].cpu().numpy()) if box.id is not None else -1

                        dets.append({
                            "track_id": track_id,
                            "box": (x1, y1, x2, y2),
                            "conf": conf,
                            "cls_id": cls_id,
                            "cls_name": cls_name
                        })

                with self.lock:
                    self.latest_detections = dets

            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                print(f"[YOLO WORKER ERROR]: {e}")

    def stop(self):
        self.is_running = False
        self.stop_event.set()


class YOLODetectionMode:
    """Manages Mode 2: Detection, Re-ID, Teach Mode, and Held Object Association."""

    def __init__(self, memory_store):
        self.memory = memory_store
        self.teach_manager = TeachManager(device="cpu")
        self.weapon_detector = WeaponDetector(
            clip_model=self.teach_manager.clip_model,
            clip_preprocess=self.teach_manager.clip_preprocess
        )
        self.held_associator = HeldObjectAssociator()
        self.worker = YOLOTrackingWorker(config.YOLO_MODE, config.YOLO_IMGSZ)

        # Active tracks dictionary: track_id -> dict
        self.active_tracks: Dict[int, dict] = {}

        # Dedicated trackers for taught objects: name -> {"tracker": cv2.Tracker, "box": (x,y,w,h), "last_check": int}
        self.taught_trackers: Dict[str, dict] = {}
        self.frame_counter = 0

        # Interactive naming state ('n')
        self.naming_active = False
        self.naming_track_id = None
        self.naming_input_text = ""
        self.naming_prompt = ""

        # Interactive teach mode state ('t')
        self.teaching_modal_active = False
        self.teaching_roi_selecting = False
        self.teaching_selected_box = None
        self.teaching_is_dragging = False
        self.teaching_drag_start = (0, 0)
        self.teaching_drag_end = (0, 0)
        self.teaching_input_name = ""
        self.teaching_progress = 0.0
        self.teaching_phase = "IDLE"
        self.last_frame = None

    @property
    def is_available(self) -> bool:
        return hasattr(self, "worker") and self.worker is not None

    def toggle_yolo_mode(self) -> str:
        new_mode = self.worker.switch_mode()
        print(f"[MODE] YOLO detector switched to: {new_mode.upper()}")
        return new_mode

    @property
    def current_yolo_mode(self) -> str:
        return self.worker.mode

    def process_frame(
        self,
        frame: np.ndarray,
        hands_info: Optional[List[dict]] = None,
        faces_info: Optional[List[dict]] = None
    ):
        """Synchronizes detections, applies false-positive filtering, EMA smoothing, and visual memory/teach matching."""
        self.frame_counter += 1
        self.last_frame = frame.copy()
        self.worker.update_frame(frame)
        raw_detections = self.worker.get_latest_detections()
        now = time.time()

        # Update active teach mode sampling
        if self.teach_manager.is_teaching:
            phase, prog = self.teach_manager.process_teach_frame(frame, hands_info=hands_info, face_items=faces_info)
            self.teaching_phase = phase
            self.teaching_progress = float(prog)
            if self.teaching_progress >= 1.0 or not self.teach_manager.is_teaching:
                self.teaching_modal_active = False
                # Update YOLO-World vocabulary with newly taught classes
                self.worker.update_taught_classes(list(self.teach_manager.objects_meta.keys()))

        # 1. Dedicated Search for Taught Objects (Do not rely only on generic detector!)
        has_active_trackers = any(t.get("status") == "TRACKING" for t in self.teach_manager.live_trackers.values())
        if self.teach_manager.class_labels and ((self.frame_counter % 2 == 0) or has_active_trackers):
            taught_dets = self.teach_manager.update_live_tracking_and_proposals(frame, hands_info)
            for item in taught_dets:
                fake_tid = 9000 + abs(hash(item["name"])) % 999
                raw_detections.append({
                    "track_id": fake_tid,
                    "box": item["xyxy"],
                    "conf": item.get("confidence", 0.90),
                    "cls_id": -1,
                    "cls_name": item["name"],
                    "display_name": item["name"],
                    "is_taught": True,
                    "margin": item.get("margin", 0.20)
                })

        # 2. Weapon Detector Integration (Asynchronous non-blocking)
        if self.weapon_detector.is_available and (self.frame_counter % 3 == 0):
            weapon_detections = self.weapon_detector.detect_weapons(frame)
            for w_det in weapon_detections:
                fake_tid = 8000 + abs(hash(w_det["display_name"])) % 999
                raw_detections.append({
                    "track_id": fake_tid,
                    "box": w_det["xyxy"],
                    "conf": w_det["raw_conf"],
                    "cls_id": -2,
                    "cls_name": w_det["category"],
                    "display_name": w_det["display_name"],
                    "is_weapon": True
                })

        filtered_detections = self._filter_detections(raw_detections, hands_info, faces_info)
        current_visible_track_ids = set()

        for det in filtered_detections:
            track_id = det["track_id"]
            x1, y1, x2, y2 = det["box"]
            cls_name = det["cls_name"]
            conf = det["conf"]

            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            current_visible_track_ids.add(track_id)

            crop = frame[max(0, y1):min(frame.shape[0], y2),
                         max(0, x1):min(frame.shape[1], x2)]

            if track_id not in self.active_tracks:
                mem_id = None
                display_name = det.get("display_name", cls_name)
                is_known = False
                is_taught = det.get("is_taught", False)
                is_weapon = det.get("is_weapon", False)
                taught_sim = 0.0

                if is_taught:
                    mem_id = f"taught_{display_name}"
                    is_known = True
                    taught_sim = float(det.get("conf", 0.90))
                elif is_weapon:
                    mem_id = f"weapon_{display_name}"
                    is_known = True
                elif crop.size > 0 and w >= config.MIN_CROP_SIZE and h >= config.MIN_CROP_SIZE and cls_name != "person":
                    # Check taught objects with discriminative classifier (top priority)
                    taught_match, prob, margin = self.teach_manager.classify_crop(crop)
                    if taught_match:
                        display_name = taught_match
                        is_known = True
                        is_taught = True
                        taught_sim = prob
                        mem_id = f"taught_{taught_match}"
                    else:
                        # Persistent visual memory Re-ID
                        match_obj, sim_score, crop_emb = self.memory.find_match(crop, cls_name)
                        if match_obj is not None:
                            mem_id = match_obj["id"]
                            display_name = match_obj.get("custom_name") or cls_name
                            is_known = True
                        else:
                            new_obj = self.memory.register_new_object(
                                crop, cls_name, precomputed_emb=crop_emb
                            )
                            mem_id = new_obj["id"]
                            display_name = new_obj["custom_name"]
                            is_known = False

                self.active_tracks[track_id] = {
                    "mem_id": mem_id,
                    "display_name": display_name,
                    "is_known": is_known,
                    "is_taught": is_taught,
                    "is_weapon": is_weapon,
                    "taught_sim": taught_sim,
                    "cls_name": cls_name,
                    "conf": conf,
                    "box": (x1, y1, w, h),
                    "smooth_box": [float(x1), float(y1), float(x1 + w), float(y1 + h)],
                    "consecutive_hits": 1,
                    "last_seen": now
                }
            else:
                tr = self.active_tracks[track_id]
                tr["consecutive_hits"] += 1
                tr["conf"] = conf
                tr["last_seen"] = now

                # If this incoming detection is a confirmed taught object, keep it confirmed
                if det.get("is_taught"):
                    tr["is_taught"] = True
                    tr["display_name"] = det.get("display_name", tr["display_name"])
                    tr["mem_id"] = f"taught_{tr['display_name']}"

                # Periodically re-check generic tracks against taught classifier (every ~0.5s)
                if (self.frame_counter % 15 == 0) and not tr.get("is_taught", False) and not tr.get("is_weapon", False) and cls_name != "person" and crop.size > 0:
                    taught_match, prob, margin = self.teach_manager.classify_crop(crop)
                    if taught_match:
                        tr["display_name"] = taught_match
                        tr["is_known"] = True
                        tr["is_taught"] = True
                        tr["taught_sim"] = prob
                        tr["mem_id"] = f"taught_{taught_match}"

                raw_box = [float(x1), float(y1), float(x2), float(y2)]
                tr["smooth_box"] = smooth_box_ema(tr.get("smooth_box"), raw_box, alpha=config.EMA_BOX_ALPHA)
                sx1, sy1, sx2, sy2 = tr["smooth_box"]
                tr["box"] = (int(sx1), int(sy1), int(max(1, sx2 - sx1)), int(max(1, sy2 - sy1)))

        # Evict stale tracks
        to_delete = []
        for tid, data in self.active_tracks.items():
            if tid not in current_visible_track_ids and (now - data["last_seen"]) > 1.2:
                to_delete.append(tid)
        for tid in to_delete:
            del self.active_tracks[tid]

    def _filter_detections(
        self,
        detections: List[dict],
        hands_info: Optional[List[dict]],
        faces_info: Optional[List[dict]]
    ) -> List[dict]:
        valid = []

        hand_boxes = [h["bbox"] for h in (hands_info or []) if "bbox" in h]
        face_boxes = [f["bbox"] for f in (faces_info or []) if "bbox" in f]
        taught_boxes = [d["box"] for d in detections if d.get("is_taught", False)]

        for det in detections:
            cls_lower = det["cls_name"].lower()
            conf = det["conf"]

            # Retain taught objects and weapons
            if det.get("is_taught", False) or det.get("is_weapon", False):
                valid.append(det)
                continue

            det_box = det["box"]

            # 0. Suppress generic detections that overlap with a confirmed taught object
            is_taught_overlap = False
            for t_box in taught_boxes:
                if compute_iou(det_box, t_box) > 0.15:
                    is_taught_overlap = True
                    break
            if is_taught_overlap:
                continue

            # 1. Blacklist
            if cls_lower in config.CLASS_BLACKLIST:
                continue

            # 2. Per-class confidence check
            req_conf = config.CLASS_THRESHOLDS.get(cls_lower, config.YOLO_CONFIDENCE)
            if conf < req_conf:
                continue

            if cls_lower == "person":
                valid.append(det)
                continue

            det_box = det["box"]
            det_area = max(1, (det_box[2] - det_box[0]) * (det_box[3] - det_box[1]))

            # 3. Hand false-positive check
            is_hand_hallucination = False
            for h_box in hand_boxes:
                iou = compute_iou(det_box, h_box)
                h_area = max(1, (h_box[2] - h_box[0]) * (h_box[3] - h_box[1]))
                area_ratio = det_area / float(h_area)

                if iou > config.HAND_OVERLAP_IOU_THRESHOLD and 0.65 < area_ratio < 1.45:
                    is_hand_hallucination = True
                    break

            if is_hand_hallucination:
                continue

            # 4. Face false-positive check
            is_face_hallucination = False
            for f_box in face_boxes:
                iou = compute_iou(det_box, f_box)
                f_area = max(1, (f_box[2] - f_box[0]) * (f_box[3] - f_box[1]))
                area_ratio = det_area / float(f_area)

                if iou > config.FACE_OVERLAP_IOU_THRESHOLD and 0.60 < area_ratio < 1.40:
                    is_face_hallucination = True
                    break

            if is_face_hallucination:
                continue

            valid.append(det)

        return valid

    def trigger_naming(self, frame_center: tuple = None) -> bool:
        if not self.active_tracks:
            return False

        best_tid = None
        min_dist = float("inf")

        for tid, data in self.active_tracks.items():
            if data.get("cls_name") == "person":
                continue
            x, y, w, h = data["box"]
            cx, cy = x + w // 2, y + h // 2
            d = math.hypot(cx - frame_center[0], cy - frame_center[1]) if frame_center else 0
            if d < min_dist:
                min_dist = d
                best_tid = tid

        if best_tid is not None:
            self.naming_active = True
            self.naming_track_id = best_tid
            curr_name = self.active_tracks[best_tid]["display_name"]
            self.naming_input_text = ""
            self.naming_prompt = f"Name [{curr_name}]:"
            return True

        return False

    def start_teaching_selection(self):
        """Enters mouse ROI drag selection mode for teaching custom objects."""
        self.teaching_roi_selecting = True
        self.teaching_modal_active = False
        self.teaching_selected_box = None
        self.teaching_is_dragging = False
        self.teaching_input_name = ""

    def cancel_teaching_selection(self):
        """Cancels ROI selection or modal."""
        self.teaching_roi_selecting = False
        self.teaching_modal_active = False
        self.teaching_is_dragging = False
        self.teaching_selected_box = None
        self.teach_manager.cancel_teaching()

    def start_teaching_roi_drag(self, x: int, y: int):
        self.teaching_is_dragging = True
        self.teaching_drag_start = (x, y)
        self.teaching_drag_end = (x, y)

    def update_teaching_roi_drag(self, x: int, y: int):
        if self.teaching_is_dragging:
            self.teaching_drag_end = (x, y)

    def finish_teaching_roi_drag(self, x: int, y: int) -> bool:
        if not self.teaching_is_dragging:
            return False
        self.teaching_is_dragging = False
        self.teaching_drag_end = (x, y)

        x1 = min(self.teaching_drag_start[0], self.teaching_drag_end[0])
        y1 = min(self.teaching_drag_start[1], self.teaching_drag_end[1])
        x2 = max(self.teaching_drag_start[0], self.teaching_drag_end[0])
        y2 = max(self.teaching_drag_start[1], self.teaching_drag_end[1])
        w = x2 - x1
        h = y2 - y1

        if w >= 16 and h >= 16:
            self.teaching_selected_box = (x1, y1, w, h)
            self.teaching_roi_selecting = False
            self.teaching_modal_active = True
            self.teaching_input_name = ""
            return True
        else:
            self.teaching_selected_box = None
            return False

    def trigger_teach_mode(self, frame_center: tuple = None) -> bool:
        """
        Trigger teach mode:
        If an active track is near center (<140px), pre-select it.
        Otherwise, enter mouse ROI drag selection mode immediately.
        """
        best_tid = None
        min_dist = float("inf")

        if self.active_tracks:
            for tid, data in self.active_tracks.items():
                if data.get("cls_name") == "person":
                    continue
                x, y, w, h = data["box"]
                cx, cy = x + w // 2, y + h // 2
                d = math.hypot(cx - frame_center[0], cy - frame_center[1]) if frame_center else 0
                if d < min_dist and d < 140:
                    min_dist = d
                    best_tid = tid

        if best_tid is not None:
            self.teaching_selected_box = self.active_tracks[best_tid]["box"]
            self.naming_track_id = best_tid
            self.teaching_modal_active = True
            self.teaching_roi_selecting = False
            self.teaching_input_name = ""
            self.teaching_progress = 0.0
            return True
        else:
            self.start_teaching_selection()
            return True

    def handle_text_input_key(self, key: int) -> bool:
        if self.naming_active:
            return self._handle_naming_key(key)
        elif self.teaching_modal_active:
            return self._handle_teaching_key(key)
        return False

    def _handle_naming_key(self, key: int) -> bool:
        if key == 13:  # ENTER
            new_name = self.naming_input_text.strip()
            if new_name and self.naming_track_id in self.active_tracks:
                data = self.active_tracks[self.naming_track_id]
                mem_id = data.get("mem_id")
                if mem_id:
                    self.memory.set_custom_name(mem_id, new_name)
                data["display_name"] = new_name
                data["is_known"] = True

            self.naming_active = False
            self.naming_track_id = None
            self.naming_input_text = ""
            return True

        elif key == 27:  # ESC
            self.naming_active = False
            self.naming_track_id = None
            self.naming_input_text = ""
            return True

        elif key in (8, 127):
            if len(self.naming_input_text) > 0:
                self.naming_input_text = self.naming_input_text[:-1]
            return True

        elif 32 <= key <= 126:
            if len(self.naming_input_text) < 26:
                self.naming_input_text += chr(key)
            return True

        return True

    def _handle_teaching_key(self, key: int) -> bool:
        if key == 13:  # ENTER
            name = self.teaching_input_name.strip()
            if name:
                box = self.teaching_selected_box
                if box is None and self.naming_track_id in self.active_tracks:
                    box = self.active_tracks[self.naming_track_id]["box"]
                if box is not None:
                    self.teach_manager.start_teaching(name, box, self.last_frame)
                    self.teaching_modal_active = False
            return True

        elif key == 27:  # ESC
            self.cancel_teaching_selection()
            return True

        elif key in (8, 127):
            if len(self.teaching_input_name) > 0:
                self.teaching_input_name = self.teaching_input_name[:-1]
            return True

        elif 32 <= key <= 126:
            if len(self.teaching_input_name) < 24:
                self.teaching_input_name += chr(key)
            return True

        return True

    def draw_direct(self, frame: np.ndarray, class_filter: list = None):
        now = time.time()
        for tid, data in self.active_tracks.items():
            if (now - data["last_seen"]) > 0.4:
                continue
            if data.get("consecutive_hits", 0) < config.TRACK_CONFIRM_HITS:
                continue

            cls_name = data.get("cls_name")
            if class_filter and cls_name not in class_filter:
                continue

            x, y, w, h = data["box"]
            display_name = data["display_name"]
            conf = data.get("conf", 0.0)
            is_known = data.get("is_known", False)
            is_taught = data.get("is_taught", False)
            is_weapon = data.get("is_weapon", False)
            is_target_for_naming = (self.naming_active and tid == self.naming_track_id)

            if is_target_for_naming:
                color = config.COLOR_NEON_YELLOW
            elif is_weapon:
                color = config.COLOR_NEON_RED
            elif is_taught:
                color = config.COLOR_NEON_MAGENTA
            elif is_known:
                color = config.COLOR_NEON_GREEN
            else:
                color = config.COLOR_NEON_CYAN

            draw_minimal_brackets(frame, x, y, x + w, y + h, color, thickness=2, bracket_len=14)

            # Display card
            if is_weapon:
                card_title = display_name
            else:
                card_title = f"{display_name} ({conf * 100:.0f}%)"

            draw_clean_entity_card(frame, x, y, card_title, color=color, is_starred=(is_known or is_taught or is_weapon))

        # Render interactive teaching ROI selection state
        if self.teaching_roi_selecting:
            if self.teaching_is_dragging:
                x1 = min(self.teaching_drag_start[0], self.teaching_drag_end[0])
                y1 = min(self.teaching_drag_start[1], self.teaching_drag_end[1])
                x2 = max(self.teaching_drag_start[0], self.teaching_drag_end[0])
                y2 = max(self.teaching_drag_start[1], self.teaching_drag_end[1])
                w, h = max(1, x2 - x1), max(1, y2 - y1)

                draw_minimal_brackets(frame, x1, y1, x2, y2, config.COLOR_NEON_MAGENTA, thickness=2, bracket_len=18)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 60, 200), 1, cv2.LINE_AA)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                cv2.line(frame, (cx - 8, cy), (cx + 8, cy), (255, 60, 200), 1)
                cv2.line(frame, (cx, cy - 8), (cx, cy + 8), (255, 60, 200), 1)
                dim_str = f"TARGET ROI // {w}x{h} px"
                draw_badge(frame, dim_str, (x1, max(0, y1 - 24)), bg_color=(25, 10, 35), text_color=(255, 120, 240))
            else:
                fh, fw = frame.shape[:2]
                banner_txt = "DRAG MOUSE OVER OBJECT TO ENROLL  //  [ESC] CANCEL"
                draw_badge(frame, banner_txt, (fw // 2 - 220, 52), bg_color=(35, 12, 45), text_color=(255, 120, 240), font_scale=0.52)

        elif self.naming_active:
            draw_input_modal(frame, "NAME OBJECT", self.naming_prompt, self.naming_input_text)
        elif self.teaching_modal_active:
            draw_input_modal(frame, "TEACH OBJECT", "Enter object name (e.g. Sharpie, Pencil):", self.teaching_input_name)
        elif self.teach_manager.is_teaching:
            draw_teaching_hud(
                frame,
                target_name=self.teach_manager.target_name,
                progress=self.teaching_progress,
                target_box=self.teach_manager.target_box
            )
