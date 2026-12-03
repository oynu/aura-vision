"""
vision/object_learner.py
Custom AI Object Learning & Recognition using CLIP ViT-B/32 ONNX on DirectML (device 0).
Features:
  - Guided 16-sample multi-angle/lighting enrollment with duplicate filtering & augmentation.
  - Persistent library (data/taught_objects/) with visible sample thumbnails, rename, retrain, delete.
  - Hard-negative bank + strict margin & cosine gating + Unknown Object state (never forces bad guesses).
  - Temporal consensus across consecutive matches.
"""

from collections import deque
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from tracking_mode import create_opencv_tracker
from vision.models import HandDetection, LearningStatus, ObjectDetection
from vision.runtime import DML_LOCK, MODELS_DIR, ROOT_DIR, create_ort_session

TEACH_DIR = ROOT_DIR / "data" / "taught_objects"

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

GUIDE_PROMPTS = [
    "1/4 Hold object centered in frame",
    "2/4 Rotate & tilt object slowly",
    "3/4 Move slightly closer or farther",
    "4/4 Vary angle & lighting",
]


def _slugify(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return clean or f"obj_{int(time.time())}"


class CustomObjectLearner:
    """GPU-accelerated CLIP ONNX custom object learner and verifier."""

    def __init__(self, teach_dir: Path = TEACH_DIR, use_gpu: bool = True):
        self.teach_dir = Path(teach_dir)
        self.teach_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.teach_dir / "taught.json"
        self.negatives_path = self.teach_dir / "negatives.npy"
        self.use_gpu = bool(use_gpu)

        self._sess = None
        self._inp_name = "image"
        self._embed_dim = 512
        self._init_embedder()

        self.objects_meta: Dict[str, dict] = {}
        self.embeddings: Dict[str, np.ndarray] = {}
        self.exemplars: Dict[str, np.ndarray] = {}
        self.centroids: Dict[str, np.ndarray] = {}
        self.negatives: Optional[np.ndarray] = None
        self.classifier: Optional[LogisticRegression] = None
        self.class_labels: List[str] = []

        # Active learning session state
        self.is_learning = False
        self.append_mode = False
        self.target_name = ""
        self.target_slug = ""
        self.target_box: Optional[Tuple[int, int, int, int]] = None
        self.target_count = 16
        self._enroll_tracker = None
        self._pos_embs: List[np.ndarray] = []
        self._pos_crops: List[np.ndarray] = []
        self._neg_embs: List[np.ndarray] = []
        self._last_capture_t = 0.0
        self._last_status_msg = ""
        self._last_finished_ok = False
        self._eval_counter = 0
        self._consensus_hist: deque = deque(maxlen=4)

        self.load_library()

    def _init_embedder(self) -> None:
        clip_onnx = MODELS_DIR / "clip_visual_vitb32.onnx"
        if clip_onnx.exists():
            try:
                self._sess = create_ort_session(clip_onnx, use_gpu=self.use_gpu, intra_threads=2)
                self._inp_name = self._sess.get_inputs()[0].name
                self._embed_dim = 512
                return
            except Exception as exc:
                print(f"[LEARN WARN] CLIP ONNX load failed: {exc}")

        mobilenet_onnx = MODELS_DIR / "mobilenet_v3_small.onnx"
        if mobilenet_onnx.exists():
            try:
                self._sess = create_ort_session(mobilenet_onnx, use_gpu=self.use_gpu, intra_threads=2)
                self._inp_name = self._sess.get_inputs()[0].name
                self._embed_dim = 576
            except Exception as exc:
                print(f"[LEARN WARN] MobileNet ONNX load failed: {exc}")

    @property
    def is_available(self) -> bool:
        return self._sess is not None

    def _normalize_crop(self, crop_bgr: np.ndarray, apply_wb: bool = True) -> np.ndarray:
        """Prepares 224x224 normalized float32 NCHW tensor with optional mild gray-world WB."""
        resized = cv2.resize(crop_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
        if apply_wb:
            b, g, r = cv2.split(resized.astype(np.float32))
            mb, mg, mr = max(10.0, float(np.mean(b))), max(10.0, float(np.mean(g))), max(10.0, float(np.mean(r)))
            avg = (mb + mg + mr) / 3.0
            b = np.clip(b * np.clip(avg / mb, 0.80, 1.25), 0, 255)
            g = np.clip(g * np.clip(avg / mg, 0.80, 1.25), 0, 255)
            r = np.clip(r * np.clip(avg / mr, 0.80, 1.25), 0, 255)
            rgb = cv2.merge((r, g, b)) * (1.0 / 255.0)
        else:
            rgb = resized[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
        norm = (rgb - CLIP_MEAN) / CLIP_STD
        return np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    def extract_embedding(self, crop_bgr: np.ndarray, apply_wb: bool = True) -> np.ndarray:
        if self._sess is None or crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(self._embed_dim, dtype=np.float32)
        tensor = self._normalize_crop(crop_bgr, apply_wb=apply_wb)
        try:
            with DML_LOCK:
                feat = self._sess.run(None, {self._inp_name: tensor})[0].reshape(-1).astype(np.float32)
            n = float(np.linalg.norm(feat))
            if n > 1e-6:
                feat /= n
            return feat
        except Exception as exc:
            print(f"[LEARN WARN] extract_embedding failed: {exc}")
            return np.zeros(self._embed_dim, dtype=np.float32)

    def _mask_hand_pixels(
        self,
        crop_bgr: np.ndarray,
        origin_xy: Tuple[int, int],
        hand_pts_px: Optional[List[Tuple[int, int]]],
    ) -> np.ndarray:
        if crop_bgr is None or crop_bgr.size == 0:
            return crop_bgr
        ch, cw = crop_bgr.shape[:2]
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 30, 50]), np.array([25, 210, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 30, 50]), np.array([180, 210, 255]))
        mask = cv2.bitwise_or(m1, m2)
        if hand_pts_px:
            ox, oy = origin_xy
            pts_in = []
            for px, py in hand_pts_px:
                cx, cy = px - ox, py - oy
                if 0 <= cx < cw and 0 <= cy < ch:
                    pts_in.append((cx, cy))
                    cv2.circle(mask, (cx, cy), max(6, int(cw * 0.07)), 255, -1)
            if len(pts_in) >= 3:
                hull = cv2.convexHull(np.array(pts_in, dtype=np.int32))
                cv2.fillConvexPoly(mask, hull, 255)
        ratio = cv2.countNonZero(mask) / float(max(1, cw * ch))
        if 0.05 < ratio < 0.80:
            out = crop_bgr.copy()
            bg = np.median(out[mask == 0], axis=0) if np.any(mask == 0) else np.array([128, 128, 128])
            out[mask > 0] = bg.astype(np.uint8)
            return out
        return crop_bgr

    def _augment_crop(self, crop_bgr: np.ndarray) -> List[np.ndarray]:
        out = [crop_bgr]
        for g in (0.72, 1.32):
            lut = np.array([min(255, int(((i / 255.0) ** (1.0 / g)) * 255.0)) for i in range(256)], dtype=np.uint8)
            out.append(cv2.LUT(crop_bgr, lut))
        try:
            lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l)
            out.append(cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR))
        except Exception:
            pass
        out.append(cv2.flip(crop_bgr, 1))
        return out

    # =========================================================================
    # PERSISTENT LIBRARY CRUD
    # =========================================================================
    def load_library(self) -> None:
        if self.meta_path.exists():
            try:
                self.objects_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self.objects_meta = {}
        else:
            self.objects_meta = {}

        self.embeddings.clear()
        self.exemplars.clear()
        self.centroids.clear()

        for name, meta in list(self.objects_meta.items()):
            slug = meta.get("slug") or _slugify(name)
            emb_file = self.teach_dir / f"{slug}_emb.npy"
            if not emb_file.exists():
                emb_file = self.teach_dir / f"{name}_emb.npy"
            if emb_file.exists():
                try:
                    mat = np.load(str(emb_file)).astype(np.float32)
                    if mat.ndim == 2 and mat.shape[1] == self._embed_dim and len(mat) > 0:
                        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
                        mat_n = mat / norms
                        self.embeddings[name] = mat_n
                        self.exemplars[name] = mat_n
                        c = np.mean(mat_n, axis=0)
                        self.centroids[name] = c / max(float(np.linalg.norm(c)), 1e-6)
                except Exception as exc:
                    print(f"[LEARN WARN] Failed loading {emb_file}: {exc}")

        if self.negatives_path.exists():
            try:
                negs = np.load(str(self.negatives_path)).astype(np.float32)
                if negs.ndim == 2 and negs.shape[1] == self._embed_dim and len(negs) >= 5:
                    norms = np.maximum(np.linalg.norm(negs, axis=1, keepdims=True), 1e-6)
                    self.negatives = negs / norms
            except Exception:
                self.negatives = None
        else:
            self.negatives = None

        self._retrain_classifier()

    def save_library(self) -> None:
        self.meta_path.write_text(json.dumps(self.objects_meta, indent=2), encoding="utf-8")
        if self.negatives is not None:
            np.save(str(self.negatives_path), self.negatives)

    def list_objects(self) -> List[dict]:
        out = []
        for name, meta in self.objects_meta.items():
            thumb = self.teach_dir / meta.get("thumb", f"{name}_thumb.jpg")
            samples_dir = self.teach_dir / f"{meta.get('slug', _slugify(name))}_samples"
            sample_paths = sorted(str(p) for p in samples_dir.glob("*.jpg")) if samples_dir.exists() else []
            out.append({
                "name": name,
                "sample_count": meta.get("sample_count", 0),
                "accuracy": float(meta.get("accuracy", 0.0)),
                "created_at": meta.get("created_at", ""),
                "thumb_path": str(thumb) if thumb.exists() else "",
                "sample_paths": sample_paths,
            })
        return out

    def rename_object(self, old_name: str, new_name: str) -> bool:
        new_clean = new_name.strip()
        if not old_name or not new_clean or old_name not in self.objects_meta or new_clean == old_name:
            return False
        if new_clean in self.objects_meta:
            return False

        meta = self.objects_meta.pop(old_name)
        meta["name"] = new_clean
        self.objects_meta[new_clean] = meta
        for d in (self.embeddings, self.exemplars, self.centroids):
            if old_name in d:
                d[new_clean] = d.pop(old_name)
        self._retrain_classifier()
        self.save_library()
        return True

    def delete_object(self, name: str) -> bool:
        if name not in self.objects_meta:
            return False
        meta = self.objects_meta.pop(name)
        slug = meta.get("slug") or _slugify(name)
        for cand in [
            self.teach_dir / f"{slug}_emb.npy",
            self.teach_dir / f"{name}_emb.npy",
            self.teach_dir / meta.get("thumb", f"{name}_thumb.jpg"),
        ]:
            if cand.exists():
                try:
                    cand.unlink()
                except Exception:
                    pass
        sdir = self.teach_dir / f"{slug}_samples"
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)
        for d in (self.embeddings, self.exemplars, self.centroids):
            d.pop(name, None)
        self._retrain_classifier()
        self.save_library()
        return True

    def _retrain_classifier(self) -> None:
        if not self.embeddings:
            self.classifier = None
            self.class_labels = []
            return
        self.class_labels = list(self.embeddings.keys())
        xs, ys = [], []
        for idx, name in enumerate(self.class_labels):
            mat = self.embeddings[name]
            xs.append(mat)
            ys.append(np.full(len(mat), idx, dtype=np.int32))
        if self.negatives is not None and len(self.negatives) > 0:
            xs.append(self.negatives)
            ys.append(np.full(len(self.negatives), len(self.class_labels), dtype=np.int32))
        X = np.vstack(xs)
        y = np.concatenate(ys)
        if len(np.unique(y)) < 2:
            self.classifier = None
            return
        try:
            clf = LogisticRegression(class_weight="balanced", C=2.0, max_iter=250)
            clf.fit(X, y)
            self.classifier = clf
        except Exception:
            self.classifier = None

    # =========================================================================
    # INTERACTIVE MULTI-EXAMPLE TEACHING WORKFLOW
    # =========================================================================
    def start_learning(
        self,
        name: str,
        initial_box: Tuple[int, int, int, int],
        initial_frame_bgr: Optional[np.ndarray] = None,
        append: bool = False,
        target_count: int = 16,
    ) -> bool:
        clean = name.strip()
        if not clean:
            return False
        self.target_name = clean
        meta = self.objects_meta.get(clean, {})
        self.target_slug = meta.get("slug") or _slugify(clean)
        self.append_mode = bool(append and clean in self.embeddings)
        self.target_count = max(8, int(target_count))
        self.is_learning = True
        self._pos_embs = []
        self._pos_crops = []
        self._neg_embs = []
        self._last_capture_t = 0.0
        self._last_status_msg = GUIDE_PROMPTS[0]
        self._last_finished_ok = False

        x, y, w, h = [int(v) for v in initial_box]
        self.target_box = (max(0, x), max(0, y), max(24, w), max(24, h))
        self._enroll_tracker = None
        if initial_frame_bgr is not None:
            fh, fw = initial_frame_bgr.shape[:2]
            bx = max(0, min(fw - 25, self.target_box[0]))
            by = max(0, min(fh - 25, self.target_box[1]))
            bw = min(self.target_box[2], fw - bx)
            bh = min(self.target_box[3], fh - by)
            self.target_box = (bx, by, bw, bh)
            try:
                trk = create_opencv_tracker("KCF")
                trk.init(initial_frame_bgr, self.target_box)
                self._enroll_tracker = trk
            except Exception:
                self._enroll_tracker = None
        return True

    def cancel_learning(self) -> None:
        self.is_learning = False
        self._enroll_tracker = None
        self._pos_embs.clear()
        self._pos_crops.clear()
        self._neg_embs.clear()

    def get_learning_status(self) -> LearningStatus:
        return LearningStatus(
            active=self.is_learning,
            object_name=self.target_name,
            target_box=self.target_box,
            captured_count=len(self._pos_crops),
            target_count=self.target_count,
            stage_prompt=self._last_status_msg,
            quality_msg=self._last_status_msg if not self.is_learning else "",
            finished_ok=self._last_finished_ok,
        )

    def process_learning_frame(
        self,
        frame_bgr: np.ndarray,
        hands: Optional[List[HandDetection]] = None,
    ) -> LearningStatus:
        if not self.is_learning or frame_bgr is None or self.target_box is None:
            return self.get_learning_status()

        now = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = self.target_box

        # Update tracking box so object stays centered during rotation
        if self._enroll_tracker is not None:
            try:
                ok, trk_box = self._enroll_tracker.update(frame_bgr)
                if ok:
                    tx, ty, tw, th = [int(v) for v in trk_box]
                    if tw >= 20 and th >= 20:
                        x = max(0, min(fw - tw, tx))
                        y = max(0, min(fh - th, ty))
                        w, h = tw, th
                        self.target_box = (x, y, w, h)
                elif hands:
                    # Anchor softly toward nearest hand if KCF slips on fast turn
                    bcx, bcy = x + w // 2, y + h // 2
                    for hd in hands:
                        hx1, hy1, hx2, hy2 = hd.bbox_px
                        hcx, hcy = (hx1 + hx2) // 2, (hy1 + hy2) // 2
                        if (hcx - bcx) ** 2 + (hcy - bcy) ** 2 < 160 ** 2:
                            x = max(0, min(fw - w, hcx - w // 2))
                            y = max(0, min(fh - h, hcy - h // 2))
                            self.target_box = (x, y, w, h)
                            break
            except Exception:
                pass

        # Capture sample every ~0.16s or if embedding changed noticeably
        if (now - self._last_capture_t) >= 0.14:
            crop = frame_bgr[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)]
            if crop.size > 0 and crop.shape[0] >= 20 and crop.shape[1] >= 20:
                hand_pts = hands[0].landmarks_px if hands else None
                sample_crop = (
                    self._mask_hand_pixels(crop, (x, y), hand_pts)
                    if len(self._pos_crops) % 2 == 1
                    else crop
                )
                emb = self.extract_embedding(sample_crop, apply_wb=True)
                if np.linalg.norm(emb) > 1e-4:
                    # Skip duplicate angle unless 0.35s passed
                    is_dup = False
                    if self._pos_embs and (now - self._last_capture_t) < 0.35:
                        last_sim = float(np.dot(self._pos_embs[-1], emb))
                        if last_sim > 0.985:
                            is_dup = True
                    if not is_dup:
                        self._pos_embs.append(emb)
                        self._pos_crops.append(crop.copy())
                        self._last_capture_t = now

                        # Harvest up to 2 disjoint non-overlapping background negative patches outside target box
                        neg_got = 0
                        for _ in range(12):
                            nw, nh = random.randint(64, 130), random.randint(64, 130)
                            nx = random.randint(0, max(1, fw - nw))
                            ny = random.randint(0, max(1, fh - nh))
                            overlaps = not (nx + nw <= x or nx >= x + w or ny + nh <= y or ny >= y + h)
                            if not overlaps:
                                bg = frame_bgr[ny:ny + nh, nx:nx + nw]
                                if bg.size > 0:
                                    ne = self.extract_embedding(bg, apply_wb=True)
                                    if np.linalg.norm(ne) > 1e-4:
                                        self._neg_embs.append(ne)
                                        neg_got += 1
                                        if neg_got >= 2:
                                            break

        stage_idx = min(3, int(4 * len(self._pos_crops) / max(1, self.target_count)))
        self._last_status_msg = GUIDE_PROMPTS[stage_idx]

        if len(self._pos_crops) >= self.target_count:
            self._finalize_learning()

        return self.get_learning_status()

    def _finalize_learning(self) -> None:
        name = self.target_name
        slug = self.target_slug
        all_embs = list(self._pos_embs)

        # Save up to 6 diverse sample thumbnails so user can inspect & manage them
        sdir = self.teach_dir / f"{slug}_samples"
        sdir.mkdir(parents=True, exist_ok=True)
        step = max(1, len(self._pos_crops) // 6)
        saved_crops = self._pos_crops[::step][:6]
        for idx, c in enumerate(saved_crops):
            cv2.imwrite(str(sdir / f"sample_{idx:02d}.jpg"), c)
            for aug in self._augment_crop(c):
                ae = self.extract_embedding(aug, apply_wb=True)
                if np.linalg.norm(ae) > 1e-4:
                    all_embs.append(ae)

        thumb_file = f"{slug}_thumb.jpg"
        if self._pos_crops:
            cv2.imwrite(str(self.teach_dir / thumb_file), self._pos_crops[0])

        new_mat = np.array(all_embs, dtype=np.float32)
        norms = np.maximum(np.linalg.norm(new_mat, axis=1, keepdims=True), 1e-6)
        new_mat /= norms

        if self.append_mode and name in self.embeddings:
            pos_mat = np.vstack([self.embeddings[name], new_mat])
        else:
            pos_mat = new_mat

        if self._neg_embs:
            new_negs = np.array(self._neg_embs, dtype=np.float32)
            new_negs /= np.maximum(np.linalg.norm(new_negs, axis=1, keepdims=True), 1e-6)
            self.negatives = np.vstack([self.negatives, new_negs])[-250:] if self.negatives is not None else new_negs

        # Self-test separation on deterministically shuffled held-out split
        acc = 1.0
        n_pos = len(pos_mat)
        n_neg = len(self.negatives) if self.negatives is not None else 0
        sp, sn = int(n_pos * 0.8), int(n_neg * 0.8)
        if 0 < sp < n_pos and 0 < sn < n_neg:
            try:
                rng = np.random.default_rng(7)
                pos_shuf = pos_mat[rng.permutation(n_pos)]
                neg_shuf = self.negatives[rng.permutation(n_neg)]
                tr_X = np.vstack([pos_shuf[:sp], neg_shuf[:sn]])
                tr_y = np.concatenate([np.ones(sp, np.int32), np.zeros(sn, np.int32)])
                va_X = np.vstack([pos_shuf[sp:], neg_shuf[sn:]])
                va_y = np.concatenate([np.ones(n_pos - sp, np.int32), np.zeros(n_neg - sn, np.int32)])
                vclf = LogisticRegression(class_weight="balanced", C=2.0, max_iter=200)
                vclf.fit(tr_X, tr_y)
                acc = float(accuracy_score(va_y, vclf.predict(va_X)))
            except Exception:
                pass

        np.save(str(self.teach_dir / f"{slug}_emb.npy"), pos_mat)
        self.embeddings[name] = pos_mat
        self.exemplars[name] = pos_mat
        cent = np.mean(pos_mat, axis=0)
        self.centroids[name] = cent / max(float(np.linalg.norm(cent)), 1e-6)

        self.objects_meta[name] = {
            "name": name,
            "slug": slug,
            "sample_count": len(pos_mat),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "thumb": thumb_file,
            "accuracy": acc,
        }
        self._retrain_classifier()
        self.save_library()

        self.is_learning = False
        self._enroll_tracker = None
        self._last_finished_ok = acc >= 0.75
        self._last_status_msg = (
            f"Learned '{name}' ({acc * 100:.0f}% separation)"
            if acc >= 0.75
            else f"Learned '{name}' (low separation {acc * 100:.0f}% — retrain recommended)"
        )

    # =========================================================================
    # RECOGNITION WITH STRICT UNKNOWN REJECTION
    # =========================================================================
    def classify_crop(
        self,
        crop_bgr: np.ndarray,
        min_conf: float = 0.76,
        min_margin: float = 0.045,
    ) -> Tuple[Optional[str], float, float]:
        """Returns (matched_name or None, score, margin)."""
        if self._sess is None or crop_bgr is None or crop_bgr.size == 0 or not self.class_labels:
            return None, 0.0, 0.0

        feat = self.extract_embedding(crop_bgr, apply_wb=True)
        if float(np.linalg.norm(feat)) < 1e-4:
            return None, 0.0, 0.0

        scores = []
        for name in self.class_labels:
            ex_mat = self.exemplars.get(name)
            if ex_mat is None or len(ex_mat) == 0:
                continue
            sims = np.dot(ex_mat, feat)
            top_k = min(3, len(sims))
            top_sims = np.partition(sims, -top_k)[-top_k:]
            s = float(0.65 * np.max(sims) + 0.35 * np.mean(top_sims))
            scores.append((name, s))

        if not scores:
            return None, 0.0, 0.0

        scores.sort(key=lambda t: t[1], reverse=True)
        best_name, best_sim = scores[0]
        second_sim = scores[1][1] if len(scores) > 1 else 0.0
        margin_cls = best_sim - second_sim

        neg_p90 = 0.0
        if self.negatives is not None and len(self.negatives) > 0:
            neg_p90 = float(np.percentile(np.dot(self.negatives, feat), 90))
        margin_neg = best_sim - neg_p90
        effective_margin = min(margin_cls, margin_neg) if len(scores) > 1 else margin_neg

        if best_sim >= min_conf and effective_margin >= min_margin:
            return best_name, round(best_sim, 2), round(effective_margin, 3)

        return None, round(best_sim, 2), round(effective_margin, 3)

    def _propose_hand_and_desk_boxes(
        self,
        frame_bgr: np.ndarray,
        hands: Optional[List[HandDetection]],
        existing_boxes: List[Tuple[int, int, int, int]],
    ) -> List[Tuple[int, int, int, int]]:
        fh, fw = frame_bgr.shape[:2]
        proposals: List[Tuple[int, int, int, int]] = []
        if hands:
            for hd in hands:
                x1, y1, x2, y2 = hd.bbox_px
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                bw = max(90, int((x2 - x1) * 1.35))
                bh = max(90, int((y2 - y1) * 1.35))
                proposals.append((max(0, cx - bw // 2), max(0, cy - bh // 2), min(fw, cx + bw // 2), min(fh, cy + bh // 2)))

        # Up to 2 clean contour proposals not already covered by YOLO boxes
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 130)
        dilated = cv2.dilate(edges, np.ones((7, 7), np.uint8), iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            if w >= 36 and h >= 28 and 1800 <= area <= int(fw * fh * 0.45):
                box = (x, y, x + w, y + h)
                covered = any(
                    max(0, min(box[2], eb[2]) - max(box[0], eb[0])) * max(0, min(box[3], eb[3]) - max(box[1], eb[1]))
                    > 0.35 * area
                    for eb in existing_boxes
                )
                if not covered:
                    cands.append((area, box))
        cands.sort(key=lambda t: t[0], reverse=True)
        for _, b in cands[:2]:
            proposals.append(b)
        return proposals[:3]

    def recognize_in_frame(
        self,
        frame_bgr: np.ndarray,
        yolo_objects: List[ObjectDetection],
        hands: Optional[List[HandDetection]] = None,
        min_conf: float = 0.76,
        min_margin: float = 0.045,
        show_unknown: bool = True,
    ) -> List[ObjectDetection]:
        """
        Refines YOLO non-person detections against the custom learned library and screens
        up to 3 hand/desk proposals. Unmatched low-confidence proposals stay 'Unknown Object'.
        """
        if frame_bgr is None or not self.class_labels:
            return list(yolo_objects)

        fh, fw = frame_bgr.shape[:2]
        refined: List[ObjectDetection] = []
        non_person_boxes: List[Tuple[int, int, int, int]] = []

        for obj in yolo_objects:
            if obj.category.lower() == "person":
                refined.append(obj)
                continue
            x1, y1, x2, y2 = obj.bbox_px
            non_person_boxes.append((x1, y1, x2, y2))
            crop = frame_bgr[max(0, y1):min(fh, y2), max(0, x1):min(fw, x2)]
            matched, score, _ = self.classify_crop(crop, min_conf=min_conf, min_margin=min_margin)
            if matched:
                refined.append(ObjectDetection(
                    track_id=obj.track_id,
                    label=matched,
                    category="custom",
                    confidence=score,
                    bbox_px=obj.bbox_px,
                    is_custom=True,
                    is_unknown=False,
                ))
            elif obj.confidence < 0.45 and show_unknown:
                refined.append(ObjectDetection(
                    track_id=obj.track_id,
                    label="Unknown Object",
                    category="unknown",
                    confidence=obj.confidence,
                    bbox_px=obj.bbox_px,
                    is_custom=False,
                    is_unknown=True,
                ))
            else:
                refined.append(obj)

        # Also inspect hand/desk proposals not already labeled as custom objects
        props = self._propose_hand_and_desk_boxes(frame_bgr, hands, non_person_boxes)
        matched_custom_this_frame = []
        for idx, pbox in enumerate(props):
            x1, y1, x2, y2 = pbox
            crop = frame_bgr[max(0, y1):min(fh, y2), max(0, x1):min(fw, x2)]
            matched, score, _ = self.classify_crop(crop, min_conf=min_conf, min_margin=min_margin)
            if matched:
                matched_custom_this_frame.append(matched)
                # Require 2 recent frame matches to prevent single-frame flash
                if matched_custom_this_frame.count(matched) + list(self._consensus_hist).count(matched) >= 2:
                    refined.append(ObjectDetection(
                        track_id=9500 + idx,
                        label=matched,
                        category="custom",
                        confidence=score,
                        bbox_px=pbox,
                        is_custom=True,
                        is_unknown=False,
                    ))

        self._consensus_hist.append(matched_custom_this_frame[0] if matched_custom_this_frame else None)
        return refined
