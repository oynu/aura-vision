"""
attributes.py
Estimated facial attributes module (age range, apparent gender, hair color).
Features:
- Facial alignment using canonical 5-point biometric landmarks.
- Age estimation with temporal median filtering to output realistic age ranges (e.g. 25-32 yrs).
- Hair segmentation using MediaPipe Selfie Multiclass, Gray-World white balancing,
  specular/shadow filtering, and CIELAB k-means color clustering.
- Explicit [Estimated] labeling; strictly avoids race/ethnicity inference.
All comments and symbols in English.
"""

from collections import deque
import math
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import config

# Standard canonical landmarks for 112x112 facial alignment
CANONICAL_5_POINTS = np.array([
    [38.2946, 51.6963],   # Left eye
    [73.5318, 51.5014],   # Right eye
    [56.0252, 71.7366],   # Nose
    [41.5493, 92.3655],   # Left mouth corner
    [70.7299, 92.2041]    # Right mouth corner
], dtype=np.float32)


class FaceAttributesEstimator:
    """Robust and decoupled facial attributes estimator."""

    def __init__(self):
        self.enabled = False  # Toggle key 'a'
        # Cache per track_id:
        # {track_id: {"age_history": deque, "hair_history": deque, "last_updated": int, "cached_result": dict}}
        self.track_cache: Dict[int, dict] = {}
        self.frame_counter = 0

        # MediaPipe hair segmenter
        self.segmenter = None
        self._init_hair_segmenter()

    def _init_hair_segmenter(self):
        """Initializes MediaPipe multiclass selfie segmenter."""
        model_path = str(config.HAIR_MODEL_FILE)
        if os.path.exists(model_path):
            try:
                base_options = python.BaseOptions(model_asset_path=model_path)
                options = vision.ImageSegmenterOptions(
                    base_options=base_options,
                    output_category_mask=True
                )
                self.segmenter = vision.ImageSegmenter.create_from_options(options)
                print("[OK] Hair segmenter initialized successfully.")
            except Exception as e:
                print(f"[WARN] Failed to initialize hair segmenter: {e}")

    def toggle(self) -> bool:
        """Toggles attribute estimation on/off (key 'a')."""
        self.enabled = not self.enabled
        return self.enabled

    def align_face(self, frame_bgr: np.ndarray, kps: np.ndarray) -> Optional[np.ndarray]:
        """Aligns face horizontally using 5 biometric landmarks."""
        if kps is None or len(kps) < 5:
            return None
        src_pts = np.array(kps[:5], dtype=np.float32)
        M, _ = cv2.estimateAffinePartial2D(src_pts, CANONICAL_5_POINTS)
        if M is None:
            return None
        aligned = cv2.warpAffine(frame_bgr, M, (112, 112), borderMode=cv2.BORDER_REFLECT)
        return aligned

    def apply_gray_world_white_balance(self, img_bgr: np.ndarray) -> np.ndarray:
        """Applies Gray-World white balancing to neutralize lighting color temperature."""
        if img_bgr is None or img_bgr.size == 0:
            return img_bgr

        b_mean = np.mean(img_bgr[:, :, 0])
        g_mean = np.mean(img_bgr[:, :, 1])
        r_mean = np.mean(img_bgr[:, :, 2])
        avg = (b_mean + g_mean + r_mean) / 3.0

        if b_mean < 1 or g_mean < 1 or r_mean < 1:
            return img_bgr

        kb = avg / b_mean
        kg = avg / g_mean
        kr = avg / r_mean

        balanced = img_bgr.astype(np.float32)
        balanced[:, :, 0] = np.clip(balanced[:, :, 0] * kb, 0, 255)
        balanced[:, :, 1] = np.clip(balanced[:, :, 1] * kg, 0, 255)
        balanced[:, :, 2] = np.clip(balanced[:, :, 2] * kr, 0, 255)
        return balanced.astype(np.uint8)

    def segment_and_classify_hair(self, frame_bgr: np.ndarray, bbox: list, kps: np.ndarray = None) -> str:
        """
        Segments hair region, removes specular highlights and deep shadows,
        and runs CIELAB k-means to determine dominant color.
        """
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        fw = x2 - x1
        fh = y2 - y1

        if fw < 30 or fh < 30:
            return "Unknown"

        # Expanded crop with margins to capture crown and sides of hair
        margin_x = int(fw * 0.20)
        margin_top = int(fh * 0.40)
        margin_bottom = int(fh * 0.10)

        cx1 = max(0, x1 - margin_x)
        cy1 = max(0, y1 - margin_top)
        cx2 = min(w_img, x2 + margin_x)
        cy2 = min(h_img, y2 + margin_bottom)

        if cy2 <= cy1 or cx2 <= cx1:
            return "Unknown"

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return "Unknown"

        crop_wb = self.apply_gray_world_white_balance(crop)
        hair_mask = None

        # 1. MediaPipe ImageSegmenter (Category 1 = Hair)
        if self.segmenter is not None:
            try:
                crop_rgb = cv2.cvtColor(crop_wb, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
                seg_res = self.segmenter.segment(mp_img)
                cat_mask = seg_res.category_mask.numpy_view()
                hair_mask = (cat_mask[:, :, 0] == 1).astype(np.uint8) * 255
            except Exception:
                hair_mask = None

        # 2. Geometric fallback if segmentation mask is sparse
        if hair_mask is None or cv2.countNonZero(hair_mask) < 80:
            h_c, w_c = crop_wb.shape[:2]
            hair_mask = np.zeros((h_c, w_c), dtype=np.uint8)
            forehead_split = int(h_c * 0.55)
            hair_mask[:forehead_split, :] = 255

            hsv = cv2.cvtColor(crop_wb, cv2.COLOR_BGR2HSV)
            skin1 = cv2.inRange(hsv, np.array([0, 30, 50]), np.array([25, 210, 255]))
            skin2 = cv2.inRange(hsv, np.array([165, 30, 50]), np.array([180, 210, 255]))
            skin = cv2.bitwise_or(skin1, skin2)
            hair_mask = cv2.bitwise_and(hair_mask, cv2.bitwise_not(skin))

        # 3. Filter specular glare (V > 238 or L > 88) and deep shadows (V < 25 or L < 15)
        hsv_wb = cv2.cvtColor(crop_wb, cv2.COLOR_BGR2HSV)
        lab_wb = cv2.cvtColor(crop_wb, cv2.COLOR_BGR2LAB)

        val_channel = hsv_wb[:, :, 2]
        light_channel = lab_wb[:, :, 0]

        specular_mask = (val_channel > 238) | (light_channel > 88)
        shadow_mask = (val_channel < 25) | (light_channel < 15)
        clean_hair_mask = cv2.bitwise_and(hair_mask, cv2.bitwise_not(specular_mask.astype(np.uint8) * 255))
        clean_hair_mask = cv2.bitwise_and(clean_hair_mask, cv2.bitwise_not(shadow_mask.astype(np.uint8) * 255))

        valid_pixels = lab_wb[clean_hair_mask > 0]
        if len(valid_pixels) < 120:
            return "Unknown"

        # 4. CIELAB k-means clustering (K=3)
        data = valid_pixels.astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(data, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

        counts = np.bincount(labels.flatten())
        dominant_idx = np.argmax(counts)
        dom_L, dom_a, dom_b = centers[dominant_idx]

        # 5. Map centroid to color category
        L_val = dom_L * (100.0 / 255.0)
        a_val = dom_a - 128.0
        b_val = dom_b - 128.0

        if L_val < 32.0:
            return "Black"
        elif L_val >= 58.0 and abs(a_val) < 6.0 and abs(b_val) < 6.0:
            return "Gray/White"
        elif a_val >= 15.0 and b_val >= 12.0:
            return "Red"
        elif L_val >= 64.0 and b_val >= 20.0:
            return "Blonde"
        elif 56.0 <= L_val < 66.0 and 8.0 < b_val < 25.0:
            return "Light Brown"
        elif 32.0 <= L_val < 44.0 and b_val > 2.0:
            return "Dark Brown"
        else:
            return "Brown"

    def estimate_attributes(
        self,
        frame_bgr: np.ndarray,
        face_obj,
        track_id: int = -1,
        quality: float = 1.0,
        expression_str: Optional[str] = None
    ) -> Optional[dict]:
        """Calculates or retrieves cached attributes for a face track."""
        if not self.enabled:
            return None

        self.frame_counter += 1

        if track_id not in self.track_cache:
            self.track_cache[track_id] = {
                "age_history": deque(maxlen=8),
                "hair_history": deque(maxlen=8),
                "last_updated": 0,
                "cached_result": None
            }

        entry = self.track_cache[track_id]
        needs_refresh = (
            entry["cached_result"] is None or
            (self.frame_counter - entry["last_updated"]) > config.CADENCE_HEAVY_ATTRIBUTES
        )

        if quality < config.FACE_QUALITY_MIN and entry["cached_result"] is not None:
            res = dict(entry["cached_result"])
            if expression_str:
                res["display_label"] += f" | {expression_str}"
            return res

        if needs_refresh:
            kps = getattr(face_obj, "kps", None)
            raw_age = float(getattr(face_obj, "age", 27.0))
            raw_gender = int(getattr(face_obj, "gender", 1))

            entry["age_history"].append(raw_age)
            median_age = float(np.median(entry["age_history"]))

            min_age = max(1, int(round(median_age - 3)))
            max_age = int(round(median_age + 4))
            age_range_str = f"{min_age}-{max_age} yrs"

            gender_str = "Male" if raw_gender == 1 else "Female"

            bbox = face_obj.bbox if hasattr(face_obj, "bbox") else [0, 0, 50, 50]
            raw_hair = self.segment_and_classify_hair(frame_bgr, bbox, kps)

            if raw_hair != "Unknown":
                entry["hair_history"].append(raw_hair)

            if entry["hair_history"]:
                final_hair = max(set(entry["hair_history"]), key=entry["hair_history"].count)
            else:
                final_hair = raw_hair

            display_label = f"[Estimated] {age_range_str} | {gender_str} | Hair: {final_hair}"

            entry["cached_result"] = {
                "age_range": age_range_str,
                "gender": gender_str,
                "hair_color": final_hair,
                "display_label": display_label
            }
            entry["last_updated"] = self.frame_counter

        res = dict(entry["cached_result"])
        if expression_str:
            res["display_label"] += f" | {expression_str}"
        return res

    def cleanup_old_tracks(self, active_track_ids: set):
        to_del = [tid for tid in self.track_cache if tid not in active_track_ids]
        for tid in to_del:
            del self.track_cache[tid]
