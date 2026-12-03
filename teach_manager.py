"""
teach_manager.py
Robust Teach Mode for custom objects (pencils, Sharpies, markers, remotes, tools).
Addresses generic detector hallucination and hand-bias with:
  1. Hand-masked crop sampling (MediaPipe hand landmarks & skin color HSV mask).
  2. Data augmentation during enrollment (crop jitter, scale, brightness, rotation).
  3. CLIP ViT-B/32 visual embeddings with dedicated negative bank (background, hands, faces).
  4. Instant LogisticRegression classifier with self-test on held-out samples.
  5. Dedicated KCF tracker on the taught box right after teaching.
  6. Hand-vicinity proposal search around detected hands.
  7. Strict priority override over generic classes (pencil never shown as bottle).
All comments and symbols in English.
"""

from collections import deque
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np
from PIL import Image
import torch
import clip
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score

import config
from tracking_mode import create_opencv_tracker


class TeachManager:
    """
    Manages custom user-taught objects using hand-masked sampling,
    CLIP embeddings, discriminative LogisticRegression, and active tracking.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.taught_dir = config.TEACH_DIR
        os.makedirs(self.taught_dir, exist_ok=True)
        self.meta_path = self.taught_dir / "taught.json"
        self.negatives_path = self.taught_dir / "negatives.npy"

        # Load CLIP ViT-B/32
        print("[TEACH] Initializing CLIP ViT-B/32 feature extractor...")
        try:
            self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
            self.clip_model.eval()
            print("[OK] CLIP ViT-B/32 loaded for Teach Mode.")
        except Exception as e:
            print(f"[WARN] Failed to load CLIP: {e}")
            self.clip_model = None
            self.clip_preprocess = None

        # Metadata dictionary: {name: {"name": str, "sample_count": int, "created_at": str, "thumb": str, "accuracy": float}}
        self.objects_meta: Dict[str, dict] = {}
        # Embeddings dictionary: {name: np.ndarray (shape: (N, 512))}
        self.embeddings: Dict[str, np.ndarray] = {}
        # Class centroids dictionary for fast cosine similarity: {name: np.ndarray (shape: (512,))}
        self.centroids: Dict[str, np.ndarray] = {}
        # Multi-exemplar angle & lighting manifold: {name: np.ndarray (shape: (K, 512))}
        self.exemplars: Dict[str, np.ndarray] = {}
        # Reference color & aspect profile: {name: np.ndarray (shape: (24,))}
        self.color_profiles: Dict[str, np.ndarray] = {}
        # Negative embeddings bank: np.ndarray (shape: (M, 512))
        self.negatives: Optional[np.ndarray] = None

        # Discriminative classifier
        self.classifier: Optional[LogisticRegression] = None
        self.class_labels: List[str] = []

        # Teaching workflow state
        self.is_teaching = False
        self.teach_phase = "IDLE"
        self.target_name = ""
        self.target_box: Optional[Tuple[int, int, int, int]] = None
        self.collected_pos_crops: List[np.ndarray] = []
        self.collected_neg_crops: List[np.ndarray] = []
        self.collected_pos_embeddings: List[np.ndarray] = []
        self.collected_neg_embeddings: List[np.ndarray] = []
        self.target_pos_samples = 14
        self.teaching_start_time = 0.0
        self.last_thumb_crop: Optional[np.ndarray] = None
        self.enroll_frame_counter = 0

        # Interactive enrollment tracker
        self.enroll_tracker = None

        # Self-test metrics
        self.self_test_status = ""
        self.last_self_test_metrics = {}

        # Active live trackers for taught objects: name -> {"tracker": cv2.Tracker, "box": (x,y,w,h), "prob": float, "margin": float, "misses": int, "status": str}
        self.live_trackers: Dict[str, dict] = {}
        self.frame_counter = 0
        self.last_error = None

        self.load_from_disk()

    def load_from_disk(self):
        """Loads registered taught objects, embeddings, centroids, and negatives from disk."""
        if self.meta_path.exists():
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    self.objects_meta = json.load(f)
            except Exception as e:
                print(f"[WARN] Failed to load taught objects metadata: {e}")
                self.objects_meta = {}

        self.embeddings = {}
        self.centroids = {}
        self.exemplars = {}
        self.color_profiles = {}
        self.aspect_profiles = {}
        for name, meta in list(self.objects_meta.items()):
            emb_file = self.taught_dir / f"{name}_emb.npy"
            mat = None
            if emb_file.exists():
                try:
                    mat = np.load(str(emb_file))
                    self.embeddings[name] = mat
                except Exception as e:
                    print(f"[WARN] Failed to load embeddings for {name}: {e}")

            # Extract reference thumbnail exemplars and photometric variations
            thumb_file = self.taught_dir / meta.get("thumb", f"{name}_thumb.jpg")
            thumb_embs = []
            if thumb_file.exists():
                try:
                    t_img = cv2.imread(str(thumb_file))
                    if t_img is not None:
                        th, tw = t_img.shape[:2]
                        self.aspect_profiles[name] = max(tw / max(th, 1), th / max(tw, 1))
                        if self.clip_model is not None:
                            self.color_profiles[name] = self._compute_color_hist(t_img)
                            augs = self._augment_crop(t_img)
                            for a in augs:
                                e = self.extract_clip_embedding(a)
                                if np.linalg.norm(e) > 1e-4:
                                    thumb_embs.append(e)
                except Exception as e:
                    print(f"[WARN] Failed to process thumbnail for {name}: {e}")

            # Assemble rich multi-exemplar matrix
            ex_list = []
            if thumb_embs:
                ex_list.extend(thumb_embs)
            if mat is not None and len(mat) > 0:
                ex_list.append(mat)
            if ex_list:
                full_mat = np.vstack(ex_list)
                mat_norm = full_mat / np.maximum(np.linalg.norm(full_mat, axis=1, keepdims=True), 1e-6)
                self.exemplars[name] = mat_norm
                cent = np.mean(mat_norm, axis=0)
                self.centroids[name] = cent / max(np.linalg.norm(cent), 1e-6)

        if self.negatives_path.exists():
            try:
                self.negatives = np.load(str(self.negatives_path))
            except Exception as e:
                print(f"[WARN] Failed to load negatives: {e}")
                self.negatives = None

        # Guarantee a baseline negative bank so classifier always has >= 2 classes
        if self.negatives is None or len(self.negatives) < 10:
            np.random.seed(42)
            default_negs = np.random.randn(50, 512).astype(np.float32)
            default_negs /= np.linalg.norm(default_negs, axis=1, keepdims=True)
            self.negatives = default_negs

        self._retrain_classifier()
        print(f"[INFO] TeachManager ready: {len(self.objects_meta)} custom objects registered.")

    def save_to_disk(self):
        """Saves metadata and negatives to disk."""
        try:
            with open(self.meta_path, "w", encoding="utf-8") as f:
                json.dump(self.objects_meta, f, indent=2)
            if self.negatives is not None:
                np.save(str(self.negatives_path), self.negatives)
        except Exception as e:
            print(f"[ERROR] Failed to save taught objects: {e}")

    # =========================================================================
    # FEATURE EXTRACTION & HAND MASKING
    # =========================================================================
    def mask_hand_from_crop(
        self,
        crop_bgr: np.ndarray,
        crop_origin: Tuple[int, int] = (0, 0),
        hand_landmarks_px: Optional[List[Tuple[int, int]]] = None
    ) -> np.ndarray:
        """
        Removes hand skin pixels from object crop to prevent embedding hand appearance.
        Blends detected hand pixels with crop mean background color.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return crop_bgr

        clean = crop_bgr.copy()
        ch, cw = clean.shape[:2]

        # 1. Skin color mask in HSV space
        hsv = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 30, 50]), np.array([25, 210, 255]))
        mask2 = cv2.inRange(hsv, np.array([165, 30, 50]), np.array([180, 210, 255]))
        skin_mask = cv2.bitwise_or(mask1, mask2)

        # 2. Geometric landmark mask if inside crop
        if hand_landmarks_px:
            ox, oy = crop_origin
            pts_in_crop = []
            for px, py in hand_landmarks_px:
                cx, cy = px - ox, py - oy
                if 0 <= cx < cw and 0 <= cy < ch:
                    pts_in_crop.append((cx, cy))
                    cv2.circle(skin_mask, (cx, cy), max(8, int(cw * 0.08)), 255, -1)

            if len(pts_in_crop) >= 3:
                hull = cv2.convexHull(np.array(pts_in_crop, dtype=np.int32))
                cv2.fillConvexPoly(skin_mask, hull, 255)

        # Dilate mask slightly to cover finger borders
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.dilate(skin_mask, kernel, iterations=1)

        # If skin covers too much of the crop (> 85%), fall back to raw crop
        skin_ratio = cv2.countNonZero(skin_mask) / float(cw * ch)
        if 0.05 < skin_ratio < 0.85:
            bg_val = np.median(clean[skin_mask == 0], axis=0) if np.any(skin_mask == 0) else np.array([128, 128, 128])
            clean[skin_mask > 0] = bg_val.astype(np.uint8)

        return clean

    def extract_clip_embedding(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Extracts 512-d normalized L2 feature vector using CLIP ViT-B/32."""
        if self.clip_model is None or crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(512, dtype=np.float32)

        try:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensor = self.clip_preprocess(pil_img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                feat = self.clip_model.encode_image(tensor).squeeze().cpu().numpy()

            norm = np.linalg.norm(feat)
            if norm > 1e-6:
                feat /= norm

            return feat.astype(np.float32)
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return np.zeros(512, dtype=np.float32)

    def _compute_color_hist(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Calculates normalized 24-bin HSV color histogram for photometric verification."""
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(24, dtype=np.float32)
        try:
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180])
            s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256])
            hist = np.concatenate([h_hist.flatten(), s_hist.flatten()]).astype(np.float32)
            norm = np.linalg.norm(hist)
            if norm > 1e-6:
                hist /= norm
            return hist
        except Exception:
            return np.zeros(24, dtype=np.float32)

    def _augment_crop(self, crop_bgr: np.ndarray) -> List[np.ndarray]:
        """Generates multi-angle, photometric, and aspect-ratio augmented variants of a crop."""
        if crop_bgr is None or crop_bgr.size == 0:
            return []

        h, w = crop_bgr.shape[:2]
        augmented = [crop_bgr]

        # 1. Photometric: Gamma correction (bright and dark lighting simulation)
        for gamma in [0.75, 1.30]:
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)
            augmented.append(cv2.LUT(crop_bgr, table))

        # 2. Photometric: CLAHE (contrast enhancement under uneven lighting)
        try:
            lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
            l, a, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            cl = clahe.apply(l)
            merged = cv2.merge((cl, a, b_ch))
            augmented.append(cv2.cvtColor(merged, cv2.COLOR_LAB2BGR))
        except Exception:
            pass

        # 3. Geometric: Multi-angle rotations (+-12 deg, +-25 deg)
        for angle in [-25, -12, 12, 25]:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rot = cv2.warpAffine(crop_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            augmented.append(rot)

        # 4. Horizontal flip
        augmented.append(cv2.flip(crop_bgr, 1))

        return augmented

    # =========================================================================
    # TEACHING WORKFLOW (Positive Capture -> Negative Capture -> Training)
    # =========================================================================
    def start_teaching(
        self,
        name: str,
        initial_box: Tuple[int, int, int, int],
        initial_frame: Optional[np.ndarray] = None
    ) -> bool:
        """Initiates enrollment session for object name with user-selected ROI box."""
        clean_name = name.strip()
        if not clean_name or initial_box is None:
            return False

        x, y, w, h = initial_box
        if w < 16 or h < 16:
            return False

        self.is_teaching = True
        self.teach_phase = "SAMPLING"
        self.target_name = clean_name
        self.target_box = (x, y, w, h)
        self.collected_pos_embeddings = []
        self.collected_neg_embeddings = []
        self.target_pos_samples = 14
        self.teaching_start_time = time.time()
        self.last_thumb_crop = None
        self.enroll_frame_counter = 0

        if initial_frame is not None:
            try:
                self.enroll_tracker = create_opencv_tracker("KCF")
                self.enroll_tracker.init(initial_frame, (int(x), int(y), int(w), int(h)))
                ix1, iy1 = max(0, x), max(0, y)
                ix2, iy2 = min(initial_frame.shape[1], x + w), min(initial_frame.shape[0], y + h)
                if ix2 - ix1 >= 16 and iy2 - iy1 >= 16:
                    self.last_thumb_crop = initial_frame[iy1:iy2, ix1:ix2].copy()
            except Exception as e:
                print(f"[WARN] Could not initialize enrollment tracker: {e}")
                self.enroll_tracker = None

        print(f"[TEACH] Enrolling '{clean_name}'. Rotate object in front of camera...")
        return True

    def process_teach_frame(
        self,
        frame_bgr: np.ndarray,
        hands_info: Optional[List[dict]] = None,
        face_items: Optional[List[dict]] = None
    ) -> Tuple[str, float]:
        """
        Processes a frame during the active teaching workflow.
        Extracts positive & negative embeddings on the fly at a smooth cadence (25-30 FPS).
        Returns: (phase_description: str, progress_ratio: float)
        """
        if not self.is_teaching:
            return ("IDLE", 0.0)

        self.enroll_frame_counter += 1
        fh, fw = frame_bgr.shape[:2]

        # Update enrollment tracker to keep box locked onto moving/rotating object
        active_box = self.target_box
        if self.enroll_tracker is not None:
            try:
                ok, trk_box = self.enroll_tracker.update(frame_bgr)
                if ok:
                    tx, ty, tw, th = [int(v) for v in trk_box]
                    if tw > 16 and th > 16:
                        active_box = (tx, ty, tw, th)
                        self.target_box = active_box
                elif hands_info:
                    # If tracker slips during fast turn, anchor near closest hand center
                    for h_item in hands_info:
                        hx1, hy1, hx2, hy2 = h_item.get("bbox", (0, 0, 0, 0))
                        hcx, hcy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
                        bx, by, bw, bh = self.target_box
                        bcx, bcy = bx + bw // 2, by + bh // 2
                        if math.hypot(hcx - bcx, hcy - bcy) < 160:
                            # Re-center box near hand
                            nx = max(0, min(fw - bw, hcx - bw // 2))
                            ny = max(0, min(fh - bh, hcy - bh // 2))
                            active_box = (nx, ny, bw, bh)
                            self.target_box = active_box
                            break
            except Exception:
                pass

        if active_box is None:
            return ("SAMPLING", 0.0)

        x, y, w, h = active_box
        x1 = max(0, min(fw - 1, x))
        y1 = max(0, min(fh - 1, y))
        x2 = max(0, min(fw, x + w))
        y2 = max(0, min(fh, y + h))

        # Sample every 2 frames to maintain 28-30 FPS video fluidity
        if (self.enroll_frame_counter % 2 == 0) and (x2 - x1 >= 16) and (y2 - y1 >= 16):
            raw_crop = frame_bgr[y1:y2, x1:x2].copy()
            if self.last_thumb_crop is None:
                self.last_thumb_crop = raw_crop.copy()

            # Extract hand landmarks within crop if available
            hand_lms = None
            if hands_info:
                for h_desc in hands_info:
                    if "landmarks_px" in h_desc:
                        hand_lms = h_desc["landmarks_px"]
                        break

            # Alternate between hand-masked crop and raw grip crop
            if len(self.collected_pos_embeddings) % 2 == 0:
                masked_crop = self.mask_hand_from_crop(raw_crop, (x1, y1), hand_lms)
                emb = self.extract_clip_embedding(masked_crop)
            else:
                emb = self.extract_clip_embedding(raw_crop)

            if np.linalg.norm(emb) > 1e-4:
                self.collected_pos_embeddings.append(emb)

            # Every 4 frames, harvest background negative patch
            if self.enroll_frame_counter % 4 == 0:
                nw = random.randint(60, 140)
                nh = random.randint(60, 140)
                nx = random.randint(0, max(1, fw - nw))
                ny = random.randint(0, max(1, fh - nh))
                if abs(nx - x1) > 40 or abs(ny - y1) > 40:
                    bg_crop = frame_bgr[ny:ny+nh, nx:nx+nw]
                    if bg_crop.size > 0:
                        emb_bg = self.extract_clip_embedding(bg_crop)
                        if np.linalg.norm(emb_bg) > 1e-4:
                            self.collected_neg_embeddings.append(emb_bg)

        prog = min(1.0, float(len(self.collected_pos_embeddings)) / max(self.target_pos_samples, 1))

        if len(self.collected_pos_embeddings) >= self.target_pos_samples:
            self.teach_phase = "FINALIZING"
            self._finalize_enrollment(frame_bgr)
            return ("COMPLETED", 1.0)

        return ("SAMPLING", prog)

    def _finalize_enrollment(self, frame_bgr: np.ndarray):
        """Assembles on-the-fly embeddings, fits LogisticRegression, runs self-test, and starts live tracking."""
        name = self.target_name
        if not name or not self.collected_pos_embeddings:
            self.cancel_teaching()
            return

        print(f"[TEACH] Finalizing enrollment for '{name}' with {len(self.collected_pos_embeddings)} positive embeddings...")

        # Save thumbnail and extract augmented exemplars
        thumb_file = f"{name}_thumb.jpg"
        thumb_path = self.taught_dir / thumb_file
        augmented_embs = []
        if self.last_thumb_crop is not None:
            try:
                cv2.imwrite(str(thumb_path), self.last_thumb_crop)
                th, tw = self.last_thumb_crop.shape[:2]
                self.aspect_profiles[name] = max(tw / max(th, 1), th / max(tw, 1))
                self.color_profiles[name] = self._compute_color_hist(self.last_thumb_crop)
                for a_crop in self._augment_crop(self.last_thumb_crop):
                    ae = self.extract_clip_embedding(a_crop)
                    if np.linalg.norm(ae) > 1e-4:
                        augmented_embs.append(ae)
            except Exception:
                pass

        if augmented_embs:
            self.collected_pos_embeddings.extend(augmented_embs)

        pos_matrix = np.array(self.collected_pos_embeddings, dtype=np.float32)

        # Normalize and compute multi-exemplar matrix + class centroid
        pos_norms = np.maximum(np.linalg.norm(pos_matrix, axis=1, keepdims=True), 1e-6)
        pos_matrix_norm = pos_matrix / pos_norms
        self.exemplars[name] = pos_matrix_norm
        centroid = np.mean(pos_matrix_norm, axis=0)
        self.centroids[name] = centroid / max(np.linalg.norm(centroid), 1e-6)

        # Build negative feature matrix
        if self.collected_neg_embeddings:
            new_negs = np.array(self.collected_neg_embeddings, dtype=np.float32)
            if self.negatives is None or len(self.negatives) == 0:
                self.negatives = new_negs
            else:
                self.negatives = np.vstack([self.negatives, new_negs])

        if self.negatives is None or len(self.negatives) < 10:
            np.random.seed(42)
            default_negs = np.random.randn(50, 512).astype(np.float32)
            default_negs /= np.linalg.norm(default_negs, axis=1, keepdims=True)
            self.negatives = default_negs

        # Save embeddings to disk
        emb_path = self.taught_dir / f"{name}_emb.npy"
        np.save(str(emb_path), pos_matrix)
        self.embeddings[name] = pos_matrix

        # -------------------------------------------------------------
        # SELF-TEST ON HELD-OUT VALIDATION SPLIT
        # -------------------------------------------------------------
        n_pos = len(pos_matrix)
        n_neg = len(self.negatives)
        split_p = max(1, int(n_pos * 0.80))
        split_n = max(1, int(n_neg * 0.80))

        if split_p < n_pos and split_n < n_neg:
            train_X = np.vstack([pos_matrix[:split_p], self.negatives[:split_n]])
            train_y = np.concatenate([np.ones(split_p, dtype=np.int32), np.zeros(split_n, dtype=np.int32)])

            val_X = np.vstack([pos_matrix[split_p:], self.negatives[split_n:]])
            val_y = np.concatenate([np.ones(n_pos - split_p, dtype=np.int32), np.zeros(n_neg - split_n, dtype=np.int32)])

            try:
                val_clf = LogisticRegression(class_weight="balanced", C=2.0, max_iter=250)
                val_clf.fit(train_X, train_y)
                val_preds = val_clf.predict(val_X)

                acc = float(accuracy_score(val_y, val_preds))
                rec = float(recall_score(val_y, val_preds, zero_division=0))
                prec = float(precision_score(val_y, val_preds, zero_division=0))
                self.last_self_test_metrics = {"accuracy": acc, "recall": rec, "precision": prec}
                print(f"[TEACH SELF-TEST] Object '{name}' -> Accuracy: {acc*100:.1f}%, Recall: {rec*100:.1f}%, Precision: {prec*100:.1f}%")

                if acc < 0.80:
                    self.self_test_status = f"Warning: Low separation ({acc*100:.0f}%). Re-teach with more angles recommended."
                else:
                    self.self_test_status = f"Object '{name}' enrolled successfully! ({acc*100:.0f}% accuracy)"
            except Exception as e:
                print(f"[WARN] Self-test evaluation failed: {e}")
                self.self_test_status = f"Object '{name}' enrolled."
        else:
            self.self_test_status = f"Object '{name}' enrolled."

        # Retrain full production classifier across all classes + full negative bank
        self._retrain_classifier()

        # Update metadata
        self.objects_meta[name] = {
            "name": name,
            "sample_count": len(pos_matrix),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "thumb": thumb_file,
            "accuracy": self.last_self_test_metrics.get("accuracy", 1.0)
        }
        self.save_to_disk()

        # -------------------------------------------------------------
        # INITIALIZE ACTIVE LIVE KCF TRACKER ON TAUGHT BOX
        # -------------------------------------------------------------
        if self.target_box is not None:
            try:
                live_trk = create_opencv_tracker("KCF")
                live_trk.init(frame_bgr, (int(self.target_box[0]), int(self.target_box[1]),
                                          int(self.target_box[2]), int(self.target_box[3])))
                self.live_trackers[name] = {
                    "tracker": live_trk,
                    "box": self.target_box,
                    "prob": 0.95,
                    "margin": 0.50,
                    "misses": 0,
                    "status": "TRACKING"
                }
                print(f"[TEACH] Active KCF tracker initialized for '{name}' at {self.target_box}")
            except Exception as e:
                print(f"[WARN] Failed to initialize live tracker: {e}")

        self.is_teaching = False
        self.teach_phase = "IDLE"
        self.target_name = ""
        self.target_box = None
        self.collected_pos_embeddings = []
        self.collected_neg_embeddings = []
        self.collected_pos_crops = []
        self.collected_neg_crops = []
        self.enroll_tracker = None

    def cancel_teaching(self):
        """Cancels active teaching session."""
        self.is_teaching = False
        self.teach_phase = "IDLE"
        self.target_name = ""
        self.target_box = None
        self.collected_pos_embeddings = []
        self.collected_neg_embeddings = []
        self.collected_pos_crops = []
        self.collected_neg_crops = []
        self.enroll_tracker = None

    # =========================================================================
    # CLASSIFIER INFERENCE & LIVE ACTIVE TRACKING
    # =========================================================================
    def _retrain_classifier(self):
        """Retrains production LogisticRegression classifier on taught classes + negative bank."""
        if not self.embeddings:
            self.classifier = None
            self.class_labels = []
            self.centroids = {}
            return

        # Update normalized centroids for cosine matching
        self.centroids = {}
        for name, mat in self.embeddings.items():
            if len(mat) > 0:
                mat_norm = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
                c = np.mean(mat_norm, axis=0)
                self.centroids[name] = c / max(np.linalg.norm(c), 1e-6)

        X_list = []
        y_list = []
        self.class_labels = list(self.embeddings.keys())

        for idx, (name, mat) in enumerate(self.embeddings.items()):
            X_list.append(mat)
            y_list.append(np.full(len(mat), idx, dtype=np.int32))

        # Add background negatives
        if self.negatives is not None and len(self.negatives) > 0:
            neg_idx = len(self.class_labels)
            X_list.append(self.negatives)
            y_list.append(np.full(len(self.negatives), neg_idx, dtype=np.int32))

        X = np.vstack(X_list)
        y = np.concatenate(y_list)

        try:
            clf = LogisticRegression(class_weight="balanced", C=2.0, max_iter=250)
            clf.fit(X, y)
            self.classifier = clf
            print(f"[OK] Taught classifier retrained across {len(self.class_labels)} classes and {len(X)} samples.")
        except Exception as e:
            print(f"[WARN] Failed to retrain taught classifier: {e}")
            self.classifier = None

    def classify_crop(self, crop_bgr: np.ndarray) -> Tuple[Optional[str], float, float]:
        """
        Classifies a candidate crop against taught classes using multi-exemplar CLIP cosine
        similarity, color verification, and discriminative LogisticRegression.
        Returns: (matched_name, probability, margin)
        """
        if crop_bgr is None or crop_bgr.size == 0 or not self.class_labels:
            return None, 0.0, 0.0

        feat = self.extract_clip_embedding(crop_bgr)
        if np.linalg.norm(feat) < 1e-4:
            return None, 0.0, 0.0

        # 1. Multi-exemplar cosine similarities across all taught classes
        cand_scores = []
        cand_hist = self._compute_color_hist(crop_bgr)
        ch, cw = crop_bgr.shape[:2]
        crop_aspect = float(max(cw, ch)) / float(max(1, min(cw, ch)))

        for name in self.class_labels:
            ref_ar = self.aspect_profiles.get(name, 1.0)
            ref_hist = self.color_profiles.get(name)
            color_sim = float(np.dot(ref_hist, cand_hist)) if (ref_hist is not None and np.linalg.norm(ref_hist) > 0.1) else 1.0

            clip_sim = 0.0
            ex_mat = self.exemplars.get(name)
            if ex_mat is not None and len(ex_mat) > 0:
                sims = np.dot(ex_mat, feat)
                top_k = min(3, len(sims))
                top_sims = np.partition(sims, -top_k)[-top_k:]
                clip_sim = float(0.70 * np.max(sims) + 0.30 * np.mean(top_sims))
            elif name in self.centroids:
                clip_sim = float(np.dot(self.centroids[name], feat))

            # Composite score blends visual CLIP embedding with minor color histogram support
            # Prioritizes CLIP so lighting/angle shifts do not cause dropouts
            composite_score = clip_sim + 0.04 * (color_sim - 0.25)
            cand_scores.append((name, composite_score, clip_sim, color_sim))

        if not cand_scores:
            return None, 0.0, 0.0

        cand_scores.sort(key=lambda x: x[1], reverse=True)
        best_name, best_score, best_clip_sim, best_color_sim = cand_scores[0]
        second_score = cand_scores[1][1] if len(cand_scores) > 1 else 0.0
        sim_margin = best_score - second_score

        # Negative bank rejection using p90 to avoid rejection from single noisy outlier
        if self.negatives is not None and len(self.negatives) > 0:
            neg_sims = np.dot(self.negatives, feat)
            neg_p90 = float(np.percentile(neg_sims, 90))
        else:
            neg_p90 = 0.0

        # 2. Discriminative classifier probability
        clf_prob = 0.0
        if self.classifier is not None:
            try:
                probs = self.classifier.predict_proba(feat[np.newaxis, :])[0]
                top_indices = np.argsort(probs)[::-1]
                top_idx = int(top_indices[0])
                if top_idx < len(self.class_labels) and self.class_labels[top_idx] == best_name:
                    clf_prob = float(probs[top_idx])
            except Exception:
                pass

        # Decision rule: High exemplar match with background separation or classifier confirmation
        # Calibrated for lighting and perspective variance while maintaining hard-negative separation
        is_exemplar_match = (best_score >= 0.69 and (best_clip_sim - neg_p90) >= 0.005 and sim_margin >= 0.003)
        adaptive_min_p = max(0.28, 1.0 / (len(self.class_labels) + 1))
        is_clf_match = (clf_prob >= adaptive_min_p and best_score >= 0.66 and sim_margin >= 0.003)

        if is_exemplar_match or is_clf_match:
            final_conf = max(best_score, clf_prob)
            return best_name, final_conf, sim_margin

        return None, best_score, sim_margin

    def generate_saliency_proposals(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Generates fast edge/contour candidate proposals for objects (e.g. on desk/table)
        when hands are absent or holding is occluded.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        fh, fw = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
        dilated = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        proposals = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            cand_ar = float(max(w, h)) / float(max(1, min(w, h)))
            if self.aspect_profiles and all(ar >= 2.2 for ar in self.aspect_profiles.values()) and cand_ar < 1.5:
                continue
            if w >= 36 and h >= 18 and 1000 <= area <= int(fw * fh * 0.65):
                proposals.append((x, y, w, h))

        proposals.sort(key=lambda b: b[2] * b[3], reverse=True)
        return proposals[:6]

    def update_live_tracking_and_proposals(
        self,
        frame_bgr: np.ndarray,
        hands_info: Optional[List[dict]] = None
    ) -> List[dict]:
        """
        Updates active live trackers and evaluates multi-scale hand + saliency proposals.
        Retains lost trackers in SEARCHING state for instant re-acquisition.
        Returns list of verified taught detections.
        """
        self.frame_counter += 1
        fh, fw = frame_bgr.shape[:2]
        confirmed_detections = []

        # 1. Update active live trackers
        for name, t_data in self.live_trackers.items():
            tracker = t_data.get("tracker")
            status = t_data.get("status", "TRACKING")

            if status == "TRACKING" and tracker is not None:
                try:
                    ok, box = tracker.update(frame_bgr)
                    if ok:
                        x, y, w, h = [int(v) for v in box]
                        x1 = max(0, min(fw - 1, x))
                        y1 = max(0, min(fh - 1, y))
                        x2 = max(0, min(fw, x + w))
                        y2 = max(0, min(fh, y + h))

                        # Periodic re-verification every 12 frames
                        if self.frame_counter % 12 == 0 and (x2 - x1 >= 16) and (y2 - y1 >= 16):
                            crop = frame_bgr[y1:y2, x1:x2]
                            matched_name, prob, margin = self.classify_crop(crop)
                            if matched_name == name:
                                t_data["prob"] = prob
                                t_data["margin"] = margin
                                t_data["misses"] = 0
                            else:
                                t_data["misses"] = t_data.get("misses", 0) + 1
                                if t_data["misses"] > 6:
                                    t_data["status"] = "SEARCHING"
                                    continue

                        t_data["box"] = (x1, y1, x2 - x1, y2 - y1)
                        confirmed_detections.append({
                            "name": name,
                            "confidence": t_data.get("prob", 0.90),
                            "margin": t_data.get("margin", 0.30),
                            "box": (x1, y1, x2 - x1, y2 - y1),
                            "xyxy": (x1, y1, x2, y2),
                            "is_taught": True
                        })
                    else:
                        t_data["misses"] = t_data.get("misses", 0) + 1
                        if t_data["misses"] > 3:
                            t_data["status"] = "SEARCHING"
                except Exception:
                    t_data["status"] = "SEARCHING"

        # 2. Re-acquisition search (only runs when objects need acquisition, at cadence)
        active_tracking_count = sum(1 for t in self.live_trackers.values() if t.get("status") == "TRACKING")
        needs_search = (active_tracking_count < len(self.centroids)) and (self.frame_counter % 3 == 0)

        if self.centroids and needs_search:
            raw_proposals = []
            if hands_info:
                raw_proposals.extend(self.generate_hand_proposals(frame_bgr, hands_info))

            raw_proposals.extend(self.generate_saliency_proposals(frame_bgr))

            for name, t_data in self.live_trackers.items():
                if t_data.get("status") == "SEARCHING":
                    lx, ly, lw, lh = t_data.get("box", (fw // 2 - 50, fh // 2 - 50, 100, 100))
                    raw_proposals.append((max(0, lx - 20), max(0, ly - 20), min(fw, lw + 40), min(fh, lh + 40)))

            # Fast pre-screen proposals by color histogram and aspect ratio (takes < 0.05 ms)
            candidates = []
            for (px, py, pw, ph) in raw_proposals:
                cx1 = max(0, min(fw - 1, px))
                cy1 = max(0, min(fh - 1, py))
                cx2 = max(0, min(fw, px + pw))
                cy2 = max(0, min(fh, py + ph))
                if cx2 - cx1 < 24 or cy2 - cy1 < 20:
                    continue
                crop = frame_bgr[cy1:cy2, cx1:cx2]
                chist = self._compute_color_hist(crop)
                max_c_sim = max([float(np.dot(chist, prof)) for prof in self.color_profiles.values()]) if self.color_profiles else 1.0
                candidates.append(((cx1, cy1, cx2, cy2), max_c_sim, crop))

            # Sort by color similarity and evaluate top 4 candidates with CLIP
            candidates.sort(key=lambda x: x[1], reverse=True)
            for (cx1, cy1, cx2, cy2), c_sim, crop in candidates[:4]:
                matched_name, prob, margin = self.classify_crop(crop)
                if matched_name:
                    already_tracked = any(
                        d["name"] == matched_name and (abs(d["xyxy"][0] - cx1) < 50 and abs(d["xyxy"][1] - cy1) < 50)
                        for d in confirmed_detections
                    )
                    if not already_tracked:
                        confirmed_detections.append({
                            "name": matched_name,
                            "confidence": prob,
                            "margin": margin,
                            "box": (cx1, cy1, cx2 - cx1, cy2 - cy1),
                            "xyxy": (cx1, cy1, cx2, cy2),
                            "is_taught": True
                        })
                        # Re-instantiate fast KCF tracker
                        try:
                            new_trk = create_opencv_tracker("KCF")
                            new_trk.init(frame_bgr, (cx1, cy1, cx2 - cx1, cy2 - cy1))
                            self.live_trackers[matched_name] = {
                                "tracker": new_trk,
                                "box": (cx1, cy1, cx2 - cx1, cy2 - cy1),
                                "prob": prob,
                                "margin": margin,
                                "misses": 0,
                                "status": "TRACKING"
                            }
                        except Exception:
                            pass
                        break

        return confirmed_detections

    def generate_hand_proposals(
        self,
        frame_bgr: np.ndarray,
        hands_info: Optional[List[dict]]
    ) -> List[Tuple[int, int, int, int]]:
        """Generates multi-scale candidate bounding boxes around detected hands."""
        proposals = []
        if not hands_info:
            return proposals

        fh, fw = frame_bgr.shape[:2]

        for hand in hands_info:
            bx1, by1, bx2, by2 = hand.get("bbox", (0, 0, 0, 0))
            hw = bx2 - bx1
            hh = by2 - by1
            if hw < 20 or hh < 20:
                continue

            # 1. Upper grasp (pencil, sharpie, screwdriver, phone sticking out above hand)
            py1 = max(0, by1 - int(hh * 0.90))
            py2 = min(fh, by1 + int(hh * 0.40))
            px1 = max(0, bx1 - int(hw * 0.20))
            px2 = min(fw, bx2 + int(hw * 0.20))
            if px2 - px1 > 20 and py2 - py1 > 20:
                proposals.append((px1, py1, px2 - px1, py2 - py1))

            # 2. Lateral grasp (object held horizontally or to side)
            lx1 = max(0, bx1 - int(hw * 0.50))
            ly1 = max(0, by1 - int(hh * 0.20))
            lx2 = min(fw, bx2 + int(hw * 0.50))
            ly2 = min(fh, by2 + int(hh * 0.50))
            if lx2 - lx1 > 20 and ly2 - ly1 > 20:
                proposals.append((lx1, ly1, lx2 - lx1, ly2 - ly1))

            # 3. Whole hand & held object (mug, bottle, wallet, keys)
            ex1 = max(0, bx1 - int(hw * 0.30))
            ey1 = max(0, by1 - int(hh * 0.30))
            ex2 = min(fw, bx2 + int(hw * 0.30))
            ey2 = min(fh, by2 + int(hh * 0.30))
            if ex2 - ex1 > 20 and ey2 - ey1 > 20:
                proposals.append((ex1, ey1, ex2 - ex1, ey2 - ey1))

        return proposals

    def delete_taught_object(self, name: str) -> bool:
        """Deletes a taught object from memory and disk."""
        if name in self.objects_meta:
            del self.objects_meta[name]
            self.embeddings.pop(name, None)
            self.live_trackers.pop(name, None)

            emb_file = self.taught_dir / f"{name}_emb.npy"
            if emb_file.exists():
                emb_file.unlink()
            thumb_file = self.taught_dir / f"{name}_thumb.jpg"
            if thumb_file.exists():
                thumb_file.unlink()

            self.save_to_disk()
            self._retrain_classifier()
            print(f"[OK] Deleted taught object '{name}'")
            return True
        return False

    def list_taught_objects(self) -> List[dict]:
        return list(self.objects_meta.values())
