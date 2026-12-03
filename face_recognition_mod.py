"""
face_recognition_mod.py
Robust face recognition module using InsightFace (buffalo_l, ArcFace embeddings).
Features:
- Accelerated face detection (det_size=320, DirectML / CPU).
- Face quality index Q (size, sharpness, yaw/pitch pose).
- Anti-confusion rules with margin over second candidate.
- Majority temporal voting over sliding window to eliminate flickering.
- Decoupled Re-ID cadence (runs on track entry or major quality improvements).
- Interactive enrollment with guided poses ("Look straight", "Turn left", "Turn right", "Smile").
- Ability to append samples to existing persons.
- Debug view ('d') inspection metadata (candidate, similarity, threshold, margin, quality).
All comments and symbols in English.
"""

from collections import deque
import json
import math
import os
import threading
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

import config
from utils import smooth_box_ema


class FaceTrack:
    """Represents temporal track of a face across successive video frames."""

    def __init__(self, track_id: int, bbox: list, first_seen: float):
        self.track_id = track_id
        self.bbox = [float(v) for v in bbox]
        self.smooth_bbox = [float(v) for v in bbox]
        self.last_seen = first_seen
        self.consecutive_hits = 1

        # Identity voting history
        self.identity_history = deque(maxlen=config.FACE_VOTING_WINDOW)
        self.score_history = deque(maxlen=config.FACE_VOTING_WINDOW)

        self.confirmed_person_id = None
        self.confirmed_name = "Unknown"
        self.country = ""
        self.notes = ""
        self.last_quality = 1.0
        self.is_known = False
        self.last_embedding_time = 0.0
        self.best_quality = 0.0

        # Debug inspection data ('d')
        self.debug_info = {
            "candidate": "None",
            "similarity": 0.0,
            "threshold": config.FACE_CONFIDENCE_THRESHOLD,
            "margin": 0.0,
            "quality": 0.0
        }

    def update_box(self, new_bbox: list, now: float):
        self.consecutive_hits += 1
        self.bbox = [float(v) for v in new_bbox]
        self.smooth_bbox = smooth_box_ema(self.smooth_bbox, new_bbox, alpha=config.EMA_BOX_ALPHA)
        self.last_seen = now

    def add_vote(self, person_id: str, person_data: dict, score: float, quality: float, debug_data: dict = None):
        self.last_quality = quality
        if quality > self.best_quality:
            self.best_quality = quality

        self.identity_history.append(person_id)
        self.score_history.append(score)

        if debug_data:
            self.debug_info = debug_data

        counts = {}
        for pid in self.identity_history:
            counts[pid] = counts.get(pid, 0) + 1

        majority_pid, votes = max(counts.items(), key=lambda item: item[1])
        min_votes_needed = max(3, int(len(self.identity_history) * 0.40))

        if votes >= min_votes_needed and majority_pid not in (None, "unknown", "low_quality", "ambiguous"):
            self.confirmed_person_id = majority_pid
            if person_data:
                self.confirmed_name = person_data.get("name", "Unknown")
                self.country = person_data.get("country", "")
                self.notes = person_data.get("notes", "")
            self.is_known = True
        elif majority_pid in ("unknown", "low_quality", "ambiguous") and quality >= config.FACE_QUALITY_MIN:
            if votes >= min_votes_needed:
                self.confirmed_person_id = None
                self.confirmed_name = "Unknown"
                self.country = ""
                self.notes = ""
                self.is_known = False


class FaceRecognitionEngine:
    """Unified engine for face detection, quality rating, enrollment, and recognition."""

    GUIDANCE_STEPS = [
        ("Look straight", 4),
        ("Turn slightly left", 4),
        ("Turn slightly right", 4),
        ("Smile at camera", 4)
    ]

    def __init__(self):
        self.storage_dir = config.FACES_DIR
        self.people_json = config.PEOPLE_JSON_PATH
        self.embeddings_dir = config.FACE_EMBEDDINGS_DIR
        self.thumbnails_dir = config.FACE_THUMBNAILS_DIR
        self._ensure_storage_dirs()

        self.people: Dict[str, dict] = {}
        self.embeddings_db: Dict[str, np.ndarray] = {}
        self.load_database()

        # InsightFace buffalo_l (SCRFD + ArcFace) runs on CPU with multi-threading
        providers = ["CPUExecutionProvider"]
        print(f"[FACE] ONNX Execution Providers: {providers}")

        print("[INFO] Initializing InsightFace buffalo_l...")
        self.app = FaceAnalysis(name=config.INSIGHTFACE_MODEL_NAME, providers=providers)
        self.app.prepare(ctx_id=0, det_size=(config.FACE_DET_SIZE, config.FACE_DET_SIZE))
        print("[INFO] InsightFace buffalo_l ready.")
        self._ensure_thumbnail_exemplars()

        self.tracks: Dict[int, FaceTrack] = {}
        self.next_track_id = 1

        # Interactive enrollment state ('p' or face click)
        self.enrolling = False
        self.enroll_target_track_id = None
        self.enroll_person_id = None
        self.enroll_metadata = {}
        self.enroll_collected_embeddings = []
        self.enroll_samples_target = sum(s[1] for s in self.GUIDANCE_STEPS)  # 16 samples
        self.enroll_start_time = 0.0
        self.current_guidance_text = ""
        self.last_error = None

        # Decoupled threading pipeline
        self.frame_counter = 0
        self.lock = threading.Lock()
        self.latest_faces = []
        self.worker_thread = None
        self.stop_worker = False
        self.pending_frame = None
        self.pending_roi = None
        self.roi_tracking_enabled = True
        self.full_redetect_interval = 30
        self.new_frame_event = threading.Event()
        self._start_worker()

    @property
    def is_available(self) -> bool:
        return hasattr(self, "app") and self.app is not None

    def _ensure_storage_dirs(self):
        os.makedirs(self.storage_dir, exist_ok=True)
        os.makedirs(self.embeddings_dir, exist_ok=True)
        os.makedirs(self.thumbnails_dir, exist_ok=True)

    def load_database(self):
        """Loads metadata and embeddings database from disk."""
        if self.people_json.exists():
            try:
                with open(self.people_json, "r", encoding="utf-8") as f:
                    self.people = json.load(f)
            except Exception as e:
                print(f"[WARN] Failed to load people.json: {e}")
                self.people = {}

        self.embeddings_db.clear()
        for pid in list(self.people.keys()):
            npy_path = self.embeddings_dir / f"{pid}.npy"
            if npy_path.exists():
                try:
                    mat = np.load(str(npy_path))
                    self.embeddings_db[pid] = mat
                except Exception as e:
                    print(f"[WARN] Failed to load embeddings for {pid}: {e}")

        print(f"[INFO] Face database loaded: {len(self.people)} persons registered.")

    def _ensure_thumbnail_exemplars(self):
        """Ensures enrollment thumbnail reference embeddings are registered in gallery."""
        updated = False
        for pid, pdata in self.people.items():
            thumb_file = pdata.get("thumbnail")
            if not thumb_file:
                continue
            thumb_path = self.thumbnails_dir / thumb_file
            if not thumb_path.exists():
                continue
            try:
                img = cv2.imread(str(thumb_path))
                if img is None:
                    continue
                faces = self.app.get(img)
                if faces:
                    ref_emb = getattr(faces[0], "normed_embedding", None)
                    if ref_emb is None and hasattr(faces[0], "embedding"):
                        ref_emb = faces[0].embedding / max(1e-6, np.linalg.norm(faces[0].embedding))
                    if ref_emb is not None:
                        current_mat = self.embeddings_db.get(pid)
                        if current_mat is None or len(current_mat) == 0:
                            self.embeddings_db[pid] = ref_emb[np.newaxis, :]
                            updated = True
                        else:
                            max_sim = float(np.max(np.dot(current_mat, ref_emb)))
                            if max_sim < 0.96:
                                self.embeddings_db[pid] = np.vstack([current_mat, ref_emb])
                                npy_path = self.embeddings_dir / f"{pid}.npy"
                                np.save(str(npy_path), self.embeddings_db[pid])
                                updated = True
            except Exception as e:
                print(f"[WARN] Failed extracting thumbnail exemplar for {pid}: {e}")
        if updated:
            print("[INFO] Thumbnail reference exemplars synced into face gallery.")

    def save_database(self):
        try:
            with open(self.people_json, "w", encoding="utf-8") as f:
                json.dump(self.people, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[ERROR] Failed to save people.json: {e}")

    def _start_worker(self):
        def worker_loop():
            while not self.stop_worker:
                self.new_frame_event.wait(timeout=0.1)
                self.new_frame_event.clear()

                frame = None
                with self.lock:
                    if self.pending_frame is not None:
                        frame = self.pending_frame
                        self.pending_frame = None

                if frame is None:
                    continue

                try:
                    detected_faces = self.app.get(frame)
                    with self.lock:
                        self.latest_faces = detected_faces
                except Exception as e:
                    self.last_error = f"{type(e).__name__}: {e}"
                    print(f"[INSIGHTFACE WORKER ERROR]: {e}")

        self.worker_thread = threading.Thread(target=worker_loop, daemon=True)
        self.worker_thread.start()

    def update_frame(self, frame_bgr: np.ndarray):
        """Dispatches frame to face detector at configured cadence without blocking."""
        self.frame_counter += 1
        if self.frame_counter % config.CADENCE_FACE_DET == 0:
            with self.lock:
                self.pending_frame = frame_bgr.copy()
            self.new_frame_event.set()

    def get_latest_faces(self) -> list:
        with self.lock:
            return list(self.latest_faces)

    def calculate_face_quality(self, face_obj, frame_bgr: np.ndarray) -> Tuple[float, dict]:
        """Calculates face quality index Q in [0.0, 1.0]."""
        bbox = [int(v) for v in face_obj.bbox]
        x1, y1, x2, y2 = bbox
        h_img, w_img = frame_bgr.shape[:2]
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)

        area = w * h
        score_size = min(1.0, max(0.0, (area - 1200) / 16000.0))

        crop = frame_bgr[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]
        if crop.size > 0:
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
            score_sharpness = min(1.0, max(0.0, lap_var / 90.0))
        else:
            score_sharpness = 0.0

        score_pose = 1.0
        pose = getattr(face_obj, "pose", None)
        yaw, pitch = 0.0, 0.0
        if pose is not None and len(pose) >= 2:
            yaw = float(pose[0])
            pitch = float(pose[1])
            penal_yaw = max(0.0, (abs(yaw) - 15.0) / 45.0)
            penal_pitch = max(0.0, (abs(pitch) - 12.0) / 35.0)
            score_pose = max(0.0, 1.0 - (penal_yaw + penal_pitch))

        det_score = float(getattr(face_obj, "det_score", 0.8))

        quality = float(np.clip(
            0.35 * score_pose +
            0.30 * score_sharpness +
            0.20 * score_size +
            0.15 * det_score,
            0.0, 1.0
        ))

        return quality, {"yaw": yaw, "pitch": pitch, "sharpness": score_sharpness}

    def match_embedding(self, candidate_emb: np.ndarray) -> Tuple[Optional[str], float, float, str]:
        """
        Compares candidate ArcFace embedding against database with anti-confusion margin.
        Returns: (best_pid, best_sim, margin, candidate_name)
        """
        if candidate_emb is None or len(self.embeddings_db) == 0:
            return None, 0.0, 0.0, "None"

        c_norm = candidate_emb / max(1e-6, np.linalg.norm(candidate_emb))
        person_scores = []

        for pid, emb_mat in self.embeddings_db.items():
            if emb_mat is None or len(emb_mat) == 0:
                continue
            sims = np.dot(emb_mat, c_norm)
            max_sim = float(sims.max())
            top3 = np.partition(sims, -min(3, len(sims)))[-min(3, len(sims)):]
            top3_mean = float(np.mean(top3))
            # Multi-exemplar composite score: 75% best matching exemplar + 25% top-3 consistency
            score = 0.75 * max_sim + 0.25 * top3_mean
            person_scores.append((pid, score, max_sim))

        if not person_scores:
            return None, 0.0, 0.0, "None"

        person_scores.sort(key=lambda x: x[1], reverse=True)
        best_pid, best_sim, best_max = person_scores[0]
        second_sim = person_scores[1][1] if len(person_scores) > 1 else 0.0
        margin = best_sim - second_sim
        cand_name = self.people.get(best_pid, {}).get("name", best_pid)

        if best_sim >= config.FACE_CONFIDENCE_THRESHOLD and margin >= config.FACE_MARGIN_THRESHOLD:
            return best_pid, best_sim, margin, cand_name
        elif best_sim >= config.FACE_CONFIDENCE_THRESHOLD and margin < config.FACE_MARGIN_THRESHOLD:
            return "ambiguous", best_sim, margin, f"Ambiguous ({cand_name})"

        return None, best_sim, margin, cand_name

    def process_frame(self, frame_bgr: np.ndarray) -> List[dict]:
        """Processes faces, tracks entities, updates voting, and handles guided enrollment."""
        self.update_frame(frame_bgr)
        detected_faces = self.get_latest_faces()
        now = time.time()

        matched_tracks = set()
        active_face_items = []

        for face in detected_faces:
            bbox = [int(v) for v in face.bbox]
            quality, _ = self.calculate_face_quality(face, frame_bgr)

            best_tid = None
            best_iou = 0.20

            for tid, track in self.tracks.items():
                if tid in matched_tracks:
                    continue
                iou = self._compute_iou(bbox, track.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self.next_track_id
                self.next_track_id += 1
                self.tracks[best_tid] = FaceTrack(best_tid, bbox, now)

            matched_tracks.add(best_tid)
            track = self.tracks[best_tid]
            track.update_box(bbox, now)

            candidate_emb = getattr(face, "normed_embedding", None)
            if candidate_emb is None and hasattr(face, "embedding"):
                candidate_emb = face.embedding / max(1e-6, np.linalg.norm(face.embedding))

            should_run_reid = (
                not track.is_known or
                (now - track.last_embedding_time) > 1.2 or
                (quality - track.best_quality) > 0.10
            )

            if quality < config.FACE_QUALITY_MIN:
                if not track.is_known:
                    dbg = {
                        "candidate": "Low Quality",
                        "similarity": 0.0,
                        "threshold": config.FACE_CONFIDENCE_THRESHOLD,
                        "margin": 0.0,
                        "quality": quality
                    }
                    track.add_vote("low_quality", None, 0.0, quality, dbg)
            elif should_run_reid and candidate_emb is not None:
                track.last_embedding_time = now
                matched_pid, sim_score, margin, cand_name = self.match_embedding(candidate_emb)
                p_data = self.people.get(matched_pid) if matched_pid else None
                vote_id = matched_pid if (matched_pid and matched_pid != "ambiguous") else "unknown"

                dbg = {
                    "candidate": cand_name,
                    "similarity": sim_score,
                    "threshold": config.FACE_CONFIDENCE_THRESHOLD,
                    "margin": margin,
                    "quality": quality
                }
                track.add_vote(vote_id, p_data, sim_score, quality, dbg)

            # Guided enrollment progression
            if self.enrolling and best_tid == self.enroll_target_track_id:
                if quality >= 0.40 and candidate_emb is not None:
                    self.enroll_collected_embeddings.append(candidate_emb.copy())
                    self._update_guidance_text()
                    if len(self.enroll_collected_embeddings) >= self.enroll_samples_target:
                        self._finalize_enrollment(frame_bgr, bbox)

            if track.consecutive_hits >= config.TRACK_CONFIRM_HITS:
                active_face_items.append({
                    "track_id": best_tid,
                    "face_obj": face,
                    "track": track,
                    "bbox": [int(v) for v in track.smooth_bbox],
                    "quality": quality,
                    "debug_info": track.debug_info,
                    "is_enrolling": (self.enrolling and best_tid == self.enroll_target_track_id)
                })

        # Evict old tracks
        to_del = [tid for tid, trk in self.tracks.items() if (now - trk.last_seen) > 1.2]
        for tid in to_del:
            del self.tracks[tid]

        return active_face_items

    def _update_guidance_text(self):
        """Updates current prompt based on sample progress."""
        count = len(self.enroll_collected_embeddings)
        cum = 0
        for prompt, needed in self.GUIDANCE_STEPS:
            cum += needed
            if count < cum:
                self.current_guidance_text = prompt
                return
        self.current_guidance_text = "Finishing enrollment..."

    def _compute_iou(self, boxA, boxB) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        inter_area = max(0, xB - xA) * max(0, yB - yA)
        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        union_area = float(areaA + areaB - inter_area)
        return inter_area / union_area if union_area > 0 else 0.0

    def start_enrollment(
        self,
        target_track_id: int,
        name: str,
        country: str = "",
        notes: str = "",
        existing_pid: Optional[str] = None
    ):
        """Starts guided enrollment for a new profile or appends to an existing person."""
        pid = existing_pid or f"person_{int(time.time() * 1000) % 1000000:06d}"
        self.enrolling = True
        self.enroll_target_track_id = target_track_id
        self.enroll_person_id = pid

        if pid in self.people:
            # Updating existing profile
            self.enroll_metadata = self.people[pid]
            if name.strip():
                self.enroll_metadata["name"] = name.strip()
            if country.strip():
                self.enroll_metadata["country"] = country.strip()
            if notes.strip():
                self.enroll_metadata["notes"] = notes.strip()
        else:
            self.enroll_metadata = {
                "id": pid,
                "name": name.strip() or "Person",
                "country": country.strip(),
                "notes": notes.strip(),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }

        self.enroll_collected_embeddings = []
        self.enroll_start_time = time.time()
        self.current_guidance_text = self.GUIDANCE_STEPS[0][0]
        print(f"[ENROLL] Starting guided enrollment for '{self.enroll_metadata['name']}'...")

    def _finalize_enrollment(self, frame_bgr: np.ndarray, bbox: list):
        pid = self.enroll_person_id
        if not self.enroll_collected_embeddings:
            self.enrolling = False
            return

        new_samples = np.array(self.enroll_collected_embeddings, dtype=np.float32)

        # Merge with existing embeddings if person already existed
        if pid in self.embeddings_db and self.embeddings_db[pid] is not None:
            existing_mat = self.embeddings_db[pid]
            emb_matrix = np.vstack([existing_mat, new_samples])
        else:
            emb_matrix = new_samples

        npy_path = self.embeddings_dir / f"{pid}.npy"
        np.save(str(npy_path), emb_matrix)
        self.embeddings_db[pid] = emb_matrix

        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        crop = frame_bgr[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]
        thumb_name = f"{pid}.jpg"
        if crop.size > 0:
            cv2.imwrite(str(self.thumbnails_dir / thumb_name), crop)

        self.enroll_metadata["thumbnail"] = thumb_name
        self.enroll_metadata["embedding_count"] = len(emb_matrix)
        self.people[pid] = self.enroll_metadata
        self.save_database()

        if self.enroll_target_track_id in self.tracks:
            tr = self.tracks[self.enroll_target_track_id]
            tr.confirmed_person_id = pid
            tr.confirmed_name = self.enroll_metadata["name"]
            tr.country = self.enroll_metadata["country"]
            tr.notes = self.enroll_metadata["notes"]
            tr.is_known = True

        self.enrolling = False
        print(f"[OK] Enrollment complete: {len(emb_matrix)} total embeddings saved for '{self.enroll_metadata['name']}'.")

    def delete_person(self, person_id: str) -> bool:
        if person_id in self.people:
            name = self.people[person_id].get("name", person_id)
            del self.people[person_id]
            self.embeddings_db.pop(person_id, None)

            npy_path = self.embeddings_dir / f"{person_id}.npy"
            if npy_path.exists():
                npy_path.unlink()

            thumb_path = self.thumbnails_dir / f"{person_id}.jpg"
            if thumb_path.exists():
                thumb_path.unlink()

            self.save_database()
            print(f"[OK] Deleted person '{name}' ({person_id}).")
            return True
        return False

    def clear_all_faces(self):
        self.people.clear()
        self.embeddings_db.clear()
        if self.people_json.exists():
            self.people_json.unlink()
        for f in self.embeddings_dir.glob("*.npy"):
            f.unlink()
        for f in self.thumbnails_dir.glob("*.jpg"):
            f.unlink()
        print("[FACE] Face database wiped clean.")

    def stop(self):
        self.stop_worker = True
