"""
weapon_detector.py
Dedicated firearm and bladed-weapon detection module with two-stage verification:
  Stage 1: Dedicated YOLO ONNX weapon detector (pistol, knife) with temporal confirmation (>= 3 frames).
  Stage 2: Second-stage zero-shot verification using CLIP ViT-B/32 against confusable items
           (phone, remote control, hairdryer, pen, toy, tool, hand, camera).
Confirmed detections are strictly labeled as "Possible firearm - verify" or "Possible knife - verify" (never certainties).
All comments and symbols in English.
"""

from collections import deque
import os
import threading
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
import clip
from ultralytics import YOLO

import config
from temporal_filter import TemporalStateMachine


class WeaponDetector:
    """
    Dedicated weapon detection module with CLIP zero-shot false positive rejection.
    """

    WEAPON_CLASSES = {
        0: "firearm",  # pistol / gun
        1: "knife"     # knife / blade
    }

    CONFUSABLE_PROMPTS = [
        "a photo of a smartphone or cell phone",
        "a photo of a TV remote control",
        "a photo of a hairdryer",
        "a photo of a pen or marker or pencil",
        "a photo of a plastic toy or replica",
        "a photo of a power tool",
        "a photo of a human hand or fist",
        "a photo of a camera or lens"
    ]

    FIREARM_PROMPTS = [
        "a photo of a handgun or pistol or firearm",
        "a photo of a revolver or gun"
    ]

    KNIFE_PROMPTS = [
        "a photo of a knife or dagger or blade",
        "a photo of a pocket knife or hunting knife"
    ]

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.65,
        consecutive_confirm_hits: int = 3,
        clip_model=None,
        clip_preprocess=None,
        device: str = "cpu"
    ):
        self.model_path = str(model_path or (config.MODELS_DIR / "weapon_detection.onnx"))
        self.confidence_threshold = confidence_threshold
        self.consecutive_confirm_hits = consecutive_confirm_hits
        self.device = device

        self.model = None
        self.last_error = None
        self._init_yolo_model()

        # Shared or new CLIP model
        self.clip_model = clip_model
        self.clip_preprocess = clip_preprocess
        self._init_clip()

        # Precompute text embeddings for fast zero-shot verification
        self._precompute_clip_text_features()

        # Track history for temporal confirmation:
        # candidate_id -> {"hits": int, "last_seen": float, "box": (x1,y1,x2,y2), "weapon_type": str, "sm": TemporalStateMachine}
        self.active_candidates: Dict[str, dict] = {}
        self.frame_counter = 0

        # Asynchronous worker pipeline to guarantee >= 30 FPS display loop
        self.lock = threading.Lock()
        self.new_frame_event = threading.Event()
        self.stop_event = threading.Event()
        self.pending_frame = None
        self.latest_weapons: List[dict] = []
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

    def _init_yolo_model(self):
        if not os.path.exists(self.model_path):
            print(f"[WARN] Dedicated weapon detection model not found at {self.model_path}")
            return

        try:
            self.model = YOLO(self.model_path)
            print(f"[OK] Dedicated weapon detector loaded from {self.model_path}")
        except Exception as e:
            print(f"[WARN] Failed to load weapon model: {e}")
            self.model = None

    def _init_clip(self):
        if self.clip_model is None:
            try:
                self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
                self.clip_model.eval()
            except Exception as e:
                print(f"[WARN] Weapon detector failed to initialize CLIP: {e}")

    def _precompute_clip_text_features(self):
        if self.clip_model is None:
            return

        try:
            self.all_prompts = self.FIREARM_PROMPTS + self.KNIFE_PROMPTS + self.CONFUSABLE_PROMPTS
            self.firearm_indices = list(range(0, len(self.FIREARM_PROMPTS)))
            self.knife_indices = list(range(len(self.FIREARM_PROMPTS), len(self.FIREARM_PROMPTS) + len(self.KNIFE_PROMPTS)))
            self.confusable_indices = list(range(len(self.FIREARM_PROMPTS) + len(self.KNIFE_PROMPTS), len(self.all_prompts)))

            tokens = clip.tokenize(self.all_prompts).to(self.device)
            with torch.no_grad():
                text_feats = self.clip_model.encode_text(tokens)
                text_feats /= text_feats.norm(dim=-1, keepdim=True)
                self.text_features = text_feats
        except Exception as e:
            print(f"[WARN] Failed to precompute CLIP text features: {e}")
            self.text_features = None

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def verify_crop_with_clip(self, crop_bgr: np.ndarray, weapon_category: str) -> Tuple[bool, float, float]:
        """
        Stage 2 verification: Evaluates candidate crop against weapon vs confusable text prompts.
        Returns: (is_confirmed: bool, weapon_prob: float, margin_over_confusables: float)
        """
        if self.clip_model is None or self.text_features is None or crop_bgr is None or crop_bgr.size == 0:
            return False, 0.0, 0.0

        try:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            img_tensor = self.clip_preprocess(pil_img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                img_feat = self.clip_model.encode_image(img_tensor)
                img_feat /= img_feat.norm(dim=-1, keepdim=True)

                similarity = (100.0 * img_feat @ self.text_features.T).softmax(dim=-1)[0].cpu().numpy()

            if weapon_category == "firearm":
                weapon_score = float(np.sum(similarity[self.firearm_indices]))
            else:
                weapon_score = float(np.sum(similarity[self.knife_indices]))

            # Highest score among confusable everyday items
            confusable_score = float(np.max(similarity[self.confusable_indices]))
            margin = weapon_score - confusable_score

            # Strictly require that weapon prompt clearly wins with a substantial margin
            is_confirmed = (weapon_score >= 0.40) and (margin >= 0.12)
            return is_confirmed, weapon_score, margin
        except Exception:
            return False, 0.0, 0.0

    def update_frame(self, frame_bgr: np.ndarray):
        """Dispatches frame to background weapon detection worker."""
        if not self.is_available or frame_bgr is None:
            return
        with self.lock:
            self.pending_frame = frame_bgr.copy()
        self.new_frame_event.set()

    def get_latest_weapons(self) -> List[dict]:
        """Returns the most recent confirmed weapon detections without blocking."""
        with self.lock:
            return list(self.latest_weapons)

    def _worker_loop(self):
        """Asynchronous background worker running weapon detection & CLIP confirmation."""
        while not self.stop_event.is_set():
            self.new_frame_event.wait(timeout=0.1)
            self.new_frame_event.clear()

            with self.lock:
                if self.pending_frame is None or self.model is None:
                    continue
                frame_to_process = self.pending_frame
                self.pending_frame = None

            try:
                dets = self._run_detection_sync(frame_to_process)
                with self.lock:
                    self.latest_weapons = dets
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                print(f"[WEAPON WORKER ERROR]: {e}")

    def detect_weapons(self, frame_bgr: np.ndarray) -> List[dict]:
        """
        Dispatches frame to worker and immediately returns latest detections.
        Guarantees zero stall in the UI thread.
        """
        self.update_frame(frame_bgr)
        return self.get_latest_weapons()

    def _run_detection_sync(self, frame_bgr: np.ndarray) -> List[dict]:
        """Runs dedicated detector, applies temporal confirmation and CLIP verification."""
        if not self.is_available or frame_bgr is None:
            return []

        now = time.time()
        self.frame_counter += 1
        h_frame, w_frame = frame_bgr.shape[:2]

        try:
            results = self.model(frame_bgr, conf=self.confidence_threshold, verbose=False)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            print(f"[WEAPON DETECTOR ERROR]: {e}")
            return []

        current_detections = []
        if results and len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())

                # Map class (0: pistol/firearm, 1: knife)
                category = self.WEAPON_CLASSES.get(cls_id, "firearm")

                # Bounding box bounds check
                x1 = max(0, min(w_frame - 1, x1))
                y1 = max(0, min(h_frame - 1, y1))
                x2 = max(0, min(w_frame, x2))
                y2 = max(0, min(h_frame, y2))

                if (x2 - x1) < 24 or (y2 - y1) < 24:
                    continue

                crop = frame_bgr[y1:y2, x1:x2]

                # Key identifier for tracking across consecutive frames
                cand_key = f"{category}_{x1 // 40}_{y1 // 40}"

                if cand_key not in self.active_candidates:
                    self.active_candidates[cand_key] = {
                        "hits": 1,
                        "last_seen": now,
                        "box": (x1, y1, x2, y2),
                        "category": category,
                        "conf": conf,
                        "verified_by_clip": False,
                        "sm": TemporalStateMachine(f"weapon_{cand_key}", enter_threshold=0.60, exit_threshold=0.35, confirm_duration=0.45)
                    }
                else:
                    cand = self.active_candidates[cand_key]
                    cand["hits"] += 1
                    cand["last_seen"] = now
                    cand["box"] = (x1, y1, x2, y2)
                    cand["conf"] = conf

                cand = self.active_candidates[cand_key]

                # Stage 2: Verify with CLIP once candidate has reached consecutive hits
                if cand["hits"] >= self.consecutive_confirm_hits and not cand["verified_by_clip"]:
                    verified, w_prob, margin = self.verify_crop_with_clip(crop, category)
                    cand["verified_by_clip"] = verified
                    cand["clip_score"] = w_prob
                    cand["clip_margin"] = margin

                cand["sm"].update(conf if cand["verified_by_clip"] else 0.1, timestamp=now)

                if cand["verified_by_clip"] and cand["sm"].is_active(timestamp=now):
                    display_label = (
                        f"Possible firearm - verify ({int(conf * 100)}%)"
                        if category == "firearm" else
                        f"Possible knife - verify ({int(conf * 100)}%)"
                    )

                    current_detections.append({
                        "category": category,
                        "display_name": display_label,
                        "raw_conf": conf,
                        "clip_score": cand.get("clip_score", 0.0),
                        "clip_margin": cand.get("clip_margin", 0.0),
                        "box": (x1, y1, x2 - x1, y2 - y1),
                        "xyxy": (x1, y1, x2, y2),
                        "is_weapon": True
                    })

        # Evict stale candidates
        stale_keys = [k for k, v in self.active_candidates.items() if (now - v["last_seen"]) > 1.2]
        for k in stale_keys:
            del self.active_candidates[k]

        return current_detections

    def stop(self):
        """Stops background worker thread."""
        self.stop_event.set()
        self.new_frame_event.set()
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=0.5)
