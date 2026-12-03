"""
expression_model.py
Dual-signal facial expression recognition and guided 5-expression calibration module.
Combines:
  1. HSEmotion EfficientNet ONNX model (8 AffectNet classes).
  2. MediaPipe FaceLandmarker 52 blendshapes (facial muscle activation).
Features:
  - 60-dimensional joint feature representation (52 blendshapes + 8 CNN probabilities).
  - Guided 5-expression user calibration ('c'): Neutral, Happy, Sad, Angry, Surprised.
  - Personalized scikit-learn classifier with accuracy & 5x5 confusion matrix calculation.
  - Persistent storage in data/user_expression_model.pkl.
  - EMA probability smoothing and temporal state machines to eliminate flicker.
  - Confidence thresholding: fall back to Neutral when top confidence < 45%.
  - Top 2 expressions with confidence readout.
All comments and symbols in English.
"""

from collections import deque
import os
import pickle
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.linear_model import LogisticRegression

import config
from temporal_filter import TemporalStateMachine


class FacialExpressionRecognizer:
    """
    Dual-signal facial emotion recognizer:
    HSEmotion ONNX + MediaPipe Face Blendshapes with 5-expression personalized calibration.
    """

    EMOTIONS = [
        "Anger",
        "Contempt",
        "Disgust",
        "Fear",
        "Happy",
        "Neutral",
        "Sad",
        "Surprised"
    ]

    HSEMOTION_MAP = {
        0: "Anger",
        1: "Contempt",
        2: "Disgust",
        3: "Fear",
        4: "Happy",
        5: "Neutral",
        6: "Sad",
        7: "Surprised"
    }

    CALIBRATION_CLASSES = ["Neutral", "Happy", "Sad", "Angry", "Surprised"]

    BLENDSHAPE_NAMES = [
        '_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft',
        'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft',
        'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight',
        'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft',
        'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft',
        'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight',
        'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft',
        'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight',
        'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft',
        'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft',
        'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight'
    ]

    def __init__(
        self,
        cnn_model_path: Optional[str] = None,
        face_task_path: Optional[str] = None,
        cnn_weight: float = config.EXPR_CNN_WEIGHT,
        blendshape_weight: float = config.EXPR_BLEND_WEIGHT,
        confidence_threshold: float = config.EXPR_CONF_MIN
    ):
        self.cnn_model_path = str(cnn_model_path or (config.MODELS_DIR / "enet_b0_8_best_vgaf.onnx"))
        self.face_task_path = str(face_task_path or (config.MODELS_DIR / "face_landmarker.task"))
        self.user_model_path = config.DATA_DIR / "user_expression_model.pkl"

        self.cnn_weight = cnn_weight
        self.blendshape_weight = blendshape_weight
        self.confidence_threshold = confidence_threshold

        self.cnn_session = None
        self.face_detector = None
        self.last_error = None
        self._init_cnn_model()
        self._init_face_landmarker()

        # Personalized user model and neutral calibration
        self.user_classifier = None
        self.user_model_classes = []
        self.user_model_acc = 0.0
        self.user_model_cm = None
        self.neutral_baseline = np.zeros(52, dtype=np.float32)
        self.has_neutral_baseline = False
        self._load_user_model()

        # Per-track smoothed distributions and state machines
        self.track_states: Dict[int, dict] = {}

        # Guided 5-stage calibration state
        self.is_calibrating = False
        self.calib_stage_idx = 0
        self.calib_stage_start_time = 0.0
        self.calib_duration_per_stage = 2.2
        self.calib_features_per_stage: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(self.CALIBRATION_CLASSES))}
        self.current_guidance_text = ""

    def _init_cnn_model(self):
        if not os.path.exists(self.cnn_model_path):
            fallback = config.MODELS_DIR / "emotion_ferplus.onnx"
            if fallback.exists():
                self.cnn_model_path = str(fallback)

        if os.path.exists(self.cnn_model_path):
            try:
                available = ort.get_available_providers()
                providers = [p for p in ["DmlExecutionProvider", "CPUExecutionProvider"] if p in available]
                self.cnn_session = ort.InferenceSession(self.cnn_model_path, providers=providers)
                print(f"[OK] FacialExpressionRecognizer CNN loaded from {self.cnn_model_path}")
            except Exception as e:
                print(f"[WARN] Failed to load emotion CNN: {e}")
                self.cnn_session = None

    def _init_face_landmarker(self):
        if os.path.exists(self.face_task_path):
            try:
                base_options = mp_python.BaseOptions(model_asset_path=self.face_task_path)
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    output_face_blendshapes=True,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1
                )
                self.face_detector = vision.FaceLandmarker.create_from_options(options)
                print(f"[OK] FaceLandmarker blendshape detector loaded from {self.face_task_path}")
            except Exception as e:
                print(f"[WARN] Failed to create FaceLandmarker: {e}")
                self.face_detector = None

    def _load_user_model(self) -> bool:
        """Loads trained user calibration model if available."""
        if self.user_model_path.exists():
            try:
                with open(self.user_model_path, "rb") as f:
                    data = pickle.load(f)
                self.user_classifier = data["classifier"]
                self.user_model_classes = data["classes"]
                self.user_model_acc = data.get("accuracy", 0.0)
                self.user_model_cm = data.get("confusion_matrix", None)
                if "neutral_baseline" in data and data["neutral_baseline"] is not None:
                    self.neutral_baseline = np.array(data["neutral_baseline"], dtype=np.float32)
                    self.has_neutral_baseline = True
                print(f"[OK] Loaded user expression model ({self.user_model_acc * 100:.1f}% accuracy, neutral calibrated: {self.has_neutral_baseline}).")
                return True
            except Exception as e:
                print(f"[WARN] Failed to load user expression model: {e}")
                self.user_classifier = None
        return False

    @property
    def is_available(self) -> bool:
        return self.cnn_session is not None or self.face_detector is not None

    @property
    def has_user_model(self) -> bool:
        return self.user_classifier is not None

    def start_calibration(self, duration_per_expr: float = 2.2):
        """Starts 5-expression guided calibration workflow."""
        self.is_calibrating = True
        self.calib_stage_idx = 0
        self.calib_duration_per_stage = max(1.2, duration_per_expr)
        self.calib_stage_start_time = time.time()
        self.calib_features_per_stage = {i: [] for i in range(len(self.CALIBRATION_CLASSES))}
        first_expr = self.CALIBRATION_CLASSES[0]
        self.current_guidance_text = f"CALIBRATION [1/5]: LOOK {first_expr.upper()}"
        print(f"\n[CALIBRATION] Starting 5-expression guided calibration: {self.CALIBRATION_CLASSES}")

    def cancel_calibration(self):
        """Cancels active calibration."""
        self.is_calibrating = False
        self.current_guidance_text = ""

    def update_calibration_progress(self) -> Optional[float]:
        """Updates calibration timers and stage transitions."""
        if not self.is_calibrating:
            return None

        now = time.time()
        elapsed = now - self.calib_stage_start_time
        stage_prog = min(1.0, elapsed / self.calib_duration_per_stage)
        overall_prog = (self.calib_stage_idx + stage_prog) / float(len(self.CALIBRATION_CLASSES))

        target_expr = self.CALIBRATION_CLASSES[self.calib_stage_idx]
        rem_sec = max(0.0, self.calib_duration_per_stage - elapsed)
        self.current_guidance_text = f"CALIBRATION [{self.calib_stage_idx + 1}/5]: LOOK {target_expr.upper()} ({rem_sec:.1f}s)"

        if elapsed >= self.calib_duration_per_stage:
            # Advance to next stage or finalize
            self.calib_stage_idx += 1
            if self.calib_stage_idx >= len(self.CALIBRATION_CLASSES):
                self._finalize_5class_calibration()
                return 1.0
            else:
                self.calib_stage_start_time = time.time()
                next_expr = self.CALIBRATION_CLASSES[self.calib_stage_idx]
                self.current_guidance_text = f"CALIBRATION [{self.calib_stage_idx + 1}/5]: LOOK {next_expr.upper()}"

        return overall_prog

    def extract_60d_feature(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Extracts 60-dimensional joint feature vector:
        [52 MediaPipe blendshapes (0-51), 8 HSEmotion probabilities (52-59)].
        """
        feat = np.zeros(60, dtype=np.float32)
        if face_crop is None or face_crop.size == 0:
            return feat

        # 1. Blendshapes (52-d)
        if self.face_detector is not None:
            try:
                rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self.face_detector.detect(mp_img)
                if res.face_blendshapes and len(res.face_blendshapes) > 0:
                    bs_dict = {cat.category_name: float(cat.score) for cat in res.face_blendshapes[0]}
                    for i, name in enumerate(self.BLENDSHAPE_NAMES):
                        feat[i] = bs_dict.get(name, 0.0)
            except Exception:
                pass

        # 2. HSEmotion CNN probabilities (8-d)
        cnn_probs = self._infer_cnn(face_crop)
        feat[52:60] = cnn_probs

        return feat

    def _infer_cnn(self, face_crop: np.ndarray) -> np.ndarray:
        """Runs HSEmotion (or FERPlus) ONNX model and returns probability vector of shape (8,)."""
        probs = np.zeros(len(self.EMOTIONS), dtype=np.float32)
        if self.cnn_session is None or face_crop is None or face_crop.size == 0:
            probs[self.EMOTIONS.index("Neutral")] = 1.0
            return probs

        try:
            inp_meta = self.cnn_session.get_inputs()[0]
            in_shape = inp_meta.shape
            in_h = in_shape[2] if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 224
            in_w = in_shape[3] if len(in_shape) >= 4 and isinstance(in_shape[3], int) else 224
            in_c = in_shape[1] if len(in_shape) >= 4 and isinstance(in_shape[1], int) else 3

            if in_c == 1:
                gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                resized = cv2.resize(gray, (in_w, in_h), interpolation=cv2.INTER_AREA).astype(np.float32)
                tensor = resized[np.newaxis, np.newaxis, :, :]
            else:
                rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                norm = (resized - mean) / std
                tensor = np.transpose(norm, (2, 0, 1))[np.newaxis, :, :, :]

            outputs = self.cnn_session.run(None, {inp_meta.name: tensor})
            logits = outputs[0][0]

            exp_logits = np.exp(logits - np.max(logits))
            cnn_probs = exp_logits / np.sum(exp_logits)

            if len(cnn_probs) == 8:
                for idx, val in enumerate(cnn_probs):
                    emo_name = self.HSEMOTION_MAP.get(idx, self.EMOTIONS[idx])
                    if emo_name in self.EMOTIONS:
                        probs[self.EMOTIONS.index(emo_name)] = float(val)

            return probs
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            probs[self.EMOTIONS.index("Neutral")] = 1.0
            return probs

    def calibrate_neutral_baseline(self, samples: List[np.ndarray]):
        """Calibrates neutral blendshape baseline from a sequence of resting face feature vectors."""
        if samples:
            bs_vectors = [s[:52] for s in samples if len(s) >= 52]
            if bs_vectors:
                self.neutral_baseline = np.mean(bs_vectors, axis=0).astype(np.float32)
                self.has_neutral_baseline = True
                print(f"[OK] Calibrated resting neutral baseline across {len(bs_vectors)} samples.")

    def _infer_blendshapes_rule_based(self, feat_60d: np.ndarray) -> np.ndarray:
        """Calculates rule-based probabilities from the 52 blendshapes relative to calibrated neutral baseline."""
        probs = np.zeros(len(self.EMOTIONS), dtype=np.float32)

        raw_bs = feat_60d[:52]
        delta_bs = np.maximum(0.0, raw_bs - self.neutral_baseline) if self.has_neutral_baseline else raw_bs
        bs_dict = {name: float(delta_bs[i]) for i, name in enumerate(self.BLENDSHAPE_NAMES)}

        smile = (bs_dict.get("mouthSmileLeft", 0.0) + bs_dict.get("mouthSmileRight", 0.0)) / 2.0
        squint = (bs_dict.get("eyeSquintLeft", 0.0) + bs_dict.get("eyeSquintRight", 0.0)) / 2.0
        score_happy = np.clip(smile * 1.4 + squint * 0.3, 0.0, 1.0)

        frown = (bs_dict.get("mouthFrownLeft", 0.0) + bs_dict.get("mouthFrownRight", 0.0)) / 2.0
        inner_up = bs_dict.get("browInnerUp", 0.0)
        score_sad = np.clip(frown * 1.5 + inner_up * 0.6, 0.0, 1.0)

        brow_down = (bs_dict.get("browDownLeft", 0.0) + bs_dict.get("browDownRight", 0.0)) / 2.0
        score_angry = np.clip(brow_down * 1.4 + squint * 0.25, 0.0, 1.0)

        eye_wide = (bs_dict.get("eyeWideLeft", 0.0) + bs_dict.get("eyeWideRight", 0.0)) / 2.0
        jaw_open = bs_dict.get("jawOpen", 0.0)
        score_surprised = np.clip(eye_wide * 1.2 + jaw_open * 0.7, 0.0, 1.0)

        sneer = (bs_dict.get("noseSneerLeft", 0.0) + bs_dict.get("noseSneerRight", 0.0)) / 2.0
        score_disgust = np.clip(sneer * 1.5, 0.0, 1.0)

        max_action = max(score_happy, score_sad, score_angry, score_surprised, score_disgust)
        neutral_prior = max(0.40, 1.0 - max_action * 1.2)

        probs[self.EMOTIONS.index("Neutral")] = neutral_prior
        probs[self.EMOTIONS.index("Happy")] = score_happy
        probs[self.EMOTIONS.index("Sad")] = score_sad
        probs[self.EMOTIONS.index("Anger")] = score_angry
        probs[self.EMOTIONS.index("Surprised")] = score_surprised
        probs[self.EMOTIONS.index("Disgust")] = score_disgust

        tot = float(np.sum(probs))
        if tot > 1e-4:
            probs /= tot
        return probs

    def _finalize_5class_calibration(self):
        """Trains LogisticRegression classifier on the 60-d feature vectors for all 5 classes."""
        self.is_calibrating = False

        X_list, y_list = [], []
        for stage_i, samples in self.calib_features_per_stage.items():
            for s in samples:
                X_list.append(s)
                y_list.append(stage_i)

        if len(X_list) < 20:
            print("[WARN] Insufficient calibration samples. Calibration discarded.")
            return

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int32)

        # Train multi-class LogisticRegression
        clf = LogisticRegression(C=1.0, max_iter=250)
        clf.fit(X, y)

        preds = clf.predict(X)
        acc = float(np.mean(preds == y))

        # Compute 5x5 confusion matrix
        n_cls = len(self.CALIBRATION_CLASSES)
        cm = np.zeros((n_cls, n_cls), dtype=np.int32)
        for true_y, pred_y in zip(y, preds):
            cm[true_y, pred_y] += 1

        self.user_classifier = clf
        self.user_model_classes = self.CALIBRATION_CLASSES
        self.user_model_acc = acc
        self.user_model_cm = cm

        # Extract neutral baseline from stage 0 (Neutral)
        if 0 in self.calib_features_per_stage and self.calib_features_per_stage[0]:
            neutral_samples = [s[:52] for s in self.calib_features_per_stage[0] if len(s) >= 52]
            if neutral_samples:
                self.neutral_baseline = np.mean(neutral_samples, axis=0).astype(np.float32)
                self.has_neutral_baseline = True

        # Save to disk
        save_data = {
            "classifier": clf,
            "classes": self.CALIBRATION_CLASSES,
            "accuracy": acc,
            "confusion_matrix": cm,
            "neutral_baseline": self.neutral_baseline if self.has_neutral_baseline else None,
            "timestamp": time.time(),
            "n_samples": len(X)
        }
        os.makedirs(self.user_model_path.parent, exist_ok=True)
        with open(self.user_model_path, "wb") as f:
            pickle.dump(save_data, f)

        print("\n" + "=" * 64)
        print("     USER FACIAL EXPRESSION CALIBRATION COMPLETE")
        print("=" * 64)
        print(f" Total Samples: {len(X)} across 5 classes")
        print(f" Training Accuracy: {acc * 100:.1f}%")
        print(" Confusion Matrix (Rows: True, Cols: Predicted):")
        print("          " + "  ".join(f"{c[:4]:>4}" for c in self.CALIBRATION_CLASSES))
        for i, row in enumerate(cm):
            row_str = "  ".join(f"{v:4d}" for v in row)
            print(f" {self.CALIBRATION_CLASSES[i][:8]:<8} {row_str}")
        print(f" Model saved to: {self.user_model_path}")
        print("=" * 64 + "\n")

    def predict(
        self,
        face_crop: np.ndarray,
        track_id: Optional[int] = None
    ) -> Tuple[str, float, str, float, str]:
        """
        Fuses HSEmotion and blendshapes with user personalized calibration model.
        Returns: (top_emotion, top_conf, second_emotion, second_conf, display_string)
        """
        if not self.is_available or face_crop is None or face_crop.size == 0:
            return "Neutral", 1.0, "None", 0.0, "Apparent Expression: Neutral (100%)"

        # 1. Extract 60-dimensional joint feature vector
        feat_60d = self.extract_60d_feature(face_crop)

        # 2. If calibrating, collect sample for current stage
        if self.is_calibrating:
            self.calib_features_per_stage[self.calib_stage_idx].append(feat_60d.copy())
            self.update_calibration_progress()

        # 3. Predict emotion distribution
        if self.user_classifier is not None:
            # Use personalized 5-class user model
            probs_5c = self.user_classifier.predict_proba([feat_60d])[0]
            # Map into full emotions list
            fused = np.zeros(len(self.EMOTIONS), dtype=np.float32)
            for i, c_name in enumerate(self.CALIBRATION_CLASSES):
                if c_name == "Angry" and "Anger" in self.EMOTIONS:
                    fused[self.EMOTIONS.index("Anger")] = probs_5c[i]
                elif c_name in self.EMOTIONS:
                    fused[self.EMOTIONS.index(c_name)] = probs_5c[i]
        else:
            # Generic ensemble: 65% CNN + 35% Blendshape rules
            p_cnn = feat_60d[52:60]
            p_blend = self._infer_blendshapes_rule_based(feat_60d)
            fused = (self.cnn_weight * p_cnn) + (self.blendshape_weight * p_blend)

        # Normalize
        tot = float(np.sum(fused))
        if tot > 1e-5:
            fused /= tot
        else:
            fused[self.EMOTIONS.index("Neutral")] = 1.0

        # Temporal smoothing via EMA per track
        now = time.time()
        if track_id is not None:
            if track_id not in self.track_states:
                self.track_states[track_id] = {
                    "ema_probs": fused.copy(),
                    "state_machines": {
                        emo: TemporalStateMachine(
                            name=emo,
                            enter_threshold=self.confidence_threshold,
                            exit_threshold=self.confidence_threshold * 0.65,
                            confirm_duration=0.35,
                            min_display_time=0.8,
                            grace_period=0.3
                        )
                        for emo in self.EMOTIONS
                    }
                }

            entry = self.track_states[track_id]
            entry["ema_probs"] = 0.35 * fused + 0.65 * entry["ema_probs"]
            smooth_probs = entry["ema_probs"]

            for idx, emo in enumerate(self.EMOTIONS):
                entry["state_machines"][emo].update(smooth_probs[idx], timestamp=now)
        else:
            smooth_probs = fused

        # Determine top 2 emotions
        ranked = np.argsort(smooth_probs)[::-1]
        top_idx = int(ranked[0])
        sec_idx = int(ranked[1])

        top_emo = self.EMOTIONS[top_idx]
        top_conf = float(smooth_probs[top_idx])
        sec_emo = self.EMOTIONS[sec_idx]
        sec_conf = float(smooth_probs[sec_idx])

        # If confidence is below threshold, display Neutral rather than guessing
        if top_emo != "Neutral" and top_conf < self.confidence_threshold:
            top_emo = "Neutral"
            display_str = "Apparent Expression: Neutral"
        else:
            display_str = (
                f"Apparent Expression: {top_emo} ({int(top_conf * 100)}%), "
                f"{sec_emo} ({int(sec_conf * 100)}%)"
            )

        return top_emo, top_conf, sec_emo, sec_conf, display_str

    def cleanup_tracks(self, active_track_ids: set):
        stale = [tid for tid in self.track_states if tid not in active_track_ids]
        for tid in stale:
            del self.track_states[tid]
