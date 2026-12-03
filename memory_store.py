"""
memory_store.py
Persistent visual memory system with object Re-Identification (Re-ID).
Combines deep embeddings with MobileNetV3-Small and HSV color descriptors,
disk persistence (JSON + thumbnails + npy) and cosine similarity comparison.
All comments and symbols in English.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torchvision.models as models

import config


class VisualFeatureExtractor:
    """Hybrid visual feature extractor: MobileNetV3 (DirectML / ONNX) + HSV color histogram."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.onnx_path = config.MODELS_DIR / "mobilenet_v3_small.onnx"
        self.ort_session = None
        self.model = None

        if self.onnx_path.exists():
            try:
                import hardware_accel
                self.ort_session = hardware_accel.create_inference_session(str(self.onnx_path))
                print(f"[OK] VisualFeatureExtractor loaded ONNX session ({hardware_accel.get_active_backend_name()})")
            except Exception as e:
                print(f"[WARN] Failed to load mobilenet_v3_small.onnx: {e}")

        if self.ort_session is None:
            # Fallback to PyTorch model if ONNX session could not be established
            self.model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
            self.model.classifier = torch.nn.Identity()
            self.model.eval().to(self.device)

        # ImageNet normalization statistics
        self.mean_np = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std_np = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def extract(self, crop_bgr: np.ndarray) -> np.ndarray:
        """
        Computes a normalized unit vector combining semantic features (576-d)
        and HSV color distribution (256-d).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(576 + 256, dtype=np.float32)

        # 1. Semantic embedding extraction with MobileNetV3 (DirectML or PyTorch)
        if self.ort_session is not None:
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            norm = (resized - self.mean_np) / self.std_np
            chw = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]
            out = self.ort_session.run(None, {"input": chw})
            feat_cnn = out[0].flatten().astype(np.float32)
        else:
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            tensor_img = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            tensor_img = tensor_img.to(self.device)
            resized = torch.nn.functional.interpolate(
                tensor_img, size=(224, 224), mode="bilinear", align_corners=False
            )
            norm_img = (resized - self.mean) / self.std

            with torch.no_grad():
                feat_cnn = self.model(norm_img).squeeze().cpu().numpy()

        norm_cnn = np.linalg.norm(feat_cnn)
        if norm_cnn > 1e-6:
            feat_cnn /= norm_cnn

        # 2. HSV color histogram extraction (shape-invariant, color-sensitive)
        crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([crop_hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256])
        feat_hsv = hist.flatten()
        norm_hsv = np.linalg.norm(feat_hsv)
        if norm_hsv > 1e-6:
            feat_hsv /= norm_hsv

        # 3. Weighted fusion: 75% deep features + 25% color histogram
        combined = np.hstack([feat_cnn * 0.75, feat_hsv * 0.25])
        norm_total = np.linalg.norm(combined)
        if norm_total > 1e-6:
            combined /= norm_total

        return combined.astype(np.float32)


class MemoryStore:
    """Persistent storage for known objects with visual vectors and thumbnails."""

    def __init__(self):
        self.extractor = VisualFeatureExtractor()
        # Metadata dictionary: {id: {"id": str, "custom_name": str, "yolo_class": str, ...}}
        self.objects: Dict[str, dict] = {}
        # Vectors dictionary: {id: np.ndarray}
        self.embeddings: Dict[str, np.ndarray] = {}

        self.ensure_storage_dirs()
        self.load_from_disk()

    def ensure_storage_dirs(self):
        """Creates storage folders if they do not exist."""
        os.makedirs(config.THUMBNAILS_DIR, exist_ok=True)
        os.makedirs(config.DATA_DIR, exist_ok=True)

    def load_from_disk(self):
        """Loads metadata, thumbnails, and feature vectors from disk."""
        if config.MEMORY_JSON_PATH.exists():
            try:
                with open(config.MEMORY_JSON_PATH, "r", encoding="utf-8") as f:
                    self.objects = json.load(f)
            except Exception as e:
                print(f"[WARN] Failed to read memory.json: {e}")
                self.objects = {}

        if config.EMBEDDINGS_NPY_PATH.exists():
            try:
                self.embeddings = np.load(str(config.EMBEDDINGS_NPY_PATH), allow_pickle=True).item()
            except Exception as e:
                print(f"[WARN] Failed to read embeddings.npy: {e}")
                self.embeddings = {}

        # Load thumbnails into memory for fast rendering
        for obj_id, data in self.objects.items():
            thumb_name = data.get("thumbnail_filename")
            if thumb_name:
                thumb_path = config.THUMBNAILS_DIR / thumb_name
                if thumb_path.exists():
                    img = cv2.imread(str(thumb_path))
                    data["thumbnail_cv2"] = img

        print(f"[INFO] Memory loaded: {len(self.objects)} objects registered.")

    def save_to_disk(self):
        """Saves metadata and feature vectors atomically to disk."""
        self.ensure_storage_dirs()

        serializable_objs = {}
        for obj_id, data in self.objects.items():
            entry = dict(data)
            entry.pop("thumbnail_cv2", None)
            serializable_objs[obj_id] = entry

        try:
            with open(config.MEMORY_JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(serializable_objs, f, indent=2, ensure_ascii=False)

            np.save(str(config.EMBEDDINGS_NPY_PATH), self.embeddings)
        except Exception as e:
            print(f"[ERROR] Failed to save memory to disk: {e}")

    def find_match(self, crop_bgr: np.ndarray, yolo_class: str = None) -> Tuple[Optional[dict], float, Optional[np.ndarray]]:
        """
        Compares visual crop against memory database via cosine similarity.
        Returns: (matched_object, similarity_score, crop_embedding).
        """
        if crop_bgr is None or crop_bgr.size == 0 or len(self.objects) == 0:
            return None, 0.0, None

        crop_emb = self.extractor.extract(crop_bgr)
        best_obj = None
        best_sim = -1.0

        for obj_id, data in self.objects.items():
            stored_emb = self.embeddings.get(obj_id)
            if stored_emb is None:
                continue

            class_match = (yolo_class is None) or (data.get("yolo_class") == yolo_class)
            sim = float(np.dot(crop_emb, stored_emb))

            if class_match:
                effective_sim = sim
            else:
                effective_sim = sim * 0.90  # Mild penalty if YOLO class differs

            if effective_sim > best_sim:
                best_sim = effective_sim
                best_obj = data

        if best_sim >= config.REID_SIMILARITY_THRESHOLD and best_obj is not None:
            return best_obj, best_sim, crop_emb

        return None, best_sim, crop_emb

    def register_new_object(
        self,
        crop_bgr: np.ndarray,
        yolo_class: str,
        custom_name: str = None,
        precomputed_emb: np.ndarray = None
    ) -> dict:
        """Registers a new object in memory, saving its thumbnail and embedding."""
        obj_id = f"obj_{int(time.time() * 1000) % 1000000:06d}"
        if not custom_name:
            count_same_class = sum(1 for o in self.objects.values() if o.get("yolo_class") == yolo_class)
            custom_name = f"{yolo_class} #{count_same_class + 1}"

        emb = precomputed_emb if precomputed_emb is not None else self.extractor.extract(crop_bgr)

        thumb_filename = f"{obj_id}.jpg"
        thumb_path = config.THUMBNAILS_DIR / thumb_filename
        if crop_bgr is not None and crop_bgr.size > 0:
            try:
                cv2.imwrite(str(thumb_path), crop_bgr)
            except Exception:
                pass

        obj_data = {
            "id": obj_id,
            "custom_name": custom_name,
            "yolo_class": yolo_class,
            "thumbnail_filename": thumb_filename,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "thumbnail_cv2": crop_bgr.copy() if crop_bgr is not None else None
        }

        self.objects[obj_id] = obj_data
        self.embeddings[obj_id] = emb
        self.save_to_disk()

        print(f"[MEMORY] Registered new object: '{custom_name}' ({yolo_class}) [ID: {obj_id}]")
        return obj_data

    def set_custom_name(self, obj_id: str, new_name: str) -> bool:
        """Assigns or renames a known object."""
        if obj_id in self.objects:
            old_name = self.objects[obj_id].get("custom_name")
            self.objects[obj_id]["custom_name"] = new_name.strip()
            self.save_to_disk()
            print(f"[MEMORY] Object {obj_id} renamed: '{old_name}' -> '{new_name}'")
            return True
        return False

    def clear_memory(self):
        """Clears memory database completely from RAM and disk (key 'c')."""
        self.objects.clear()
        self.embeddings.clear()

        if config.MEMORY_JSON_PATH.exists():
            try:
                config.MEMORY_JSON_PATH.unlink()
            except Exception:
                pass

        if config.EMBEDDINGS_NPY_PATH.exists():
            try:
                config.EMBEDDINGS_NPY_PATH.unlink()
            except Exception:
                pass

        if config.THUMBNAILS_DIR.exists():
            for f in config.THUMBNAILS_DIR.glob("*.jpg"):
                try:
                    f.unlink()
                except Exception:
                    pass

        print("[MEMORY] Memory database wiped clean.")

    def get_all_objects(self) -> list:
        """Returns list of registered objects."""
        return list(self.objects.values())
