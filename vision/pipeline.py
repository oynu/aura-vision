"""
vision/pipeline.py
Central decoupled VisionPipeline coordinator.
Separates CameraCapture, asynchronous AI Inference, and Qt UI rendering via atomic
AnalysisSnapshot publication. Handles clean startup, model isolation, recording flush,
snapshot capture, and deterministic MediaPipe cleanup.
"""

from pathlib import Path
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from vision.body_tracker import BodyTracker
from vision.camera import CameraManager
from vision.face_tracker import FaceTracker
from vision.gesture_engine import GestureEngine
from vision.hand_tracker import HandTracker
from vision.models import (
    AnalysisSnapshot,
    BodyPose,
    FaceDetection,
    GestureFeedback,
    HandDetection,
    LearningStatus,
    ObjectDetection,
    PerfMetrics,
    ROIBoxState,
)
from vision.object_detector import ObjectDetector
from vision.object_learner import CustomObjectLearner
from vision.perf_monitor import PerfMonitor
from vision.roi_tracker import RobustROITracker
from vision.runtime import ROOT_DIR
from vision.settings import AppSettings


class VisionPipeline(QObject):
    """Coordinates camera, AI inference workers, gesture commands, and telemetry."""

    ai_status_changed = Signal(str, bool)
    recording_changed = Signal(bool, str)
    learning_finished = Signal(bool, str)
    app_action_requested = Signal(str)

    def __init__(
        self,
        settings: Optional[AppSettings] = None,
        replay_clip: Optional[str] = None,
        camera_index_override: Optional[int] = None,
        pace_replay: bool = True,
        loop_replay: bool = True,
    ):
        super().__init__()
        self.settings = settings or AppSettings()
        cam_cfg = self.settings.get("camera")
        cam_idx = int(camera_index_override) if camera_index_override is not None else int(cam_cfg.get("index", 0))

        self.camera = CameraManager(
            camera_index=cam_idx,
            width=int(cam_cfg.get("width", 1280)),
            height=int(cam_cfg.get("height", 720)),
            fps=int(cam_cfg.get("fps", 30)),
            mirror=bool(cam_cfg.get("mirror", True)),
            replay_path=replay_clip,
            pace_replay=pace_replay,
            loop_replay=loop_replay,
        )
        self.perf = PerfMonitor(sample_interval_sec=1.0)
        self.roi_tracker = RobustROITracker(base_algo="KCF")
        self.gesture_engine = GestureEngine(on_app_action=self._handle_app_action)

        # AI engines (initialized cleanly in background thread)
        self.face_tracker: Optional[FaceTracker] = None
        self.body_tracker: Optional[BodyTracker] = None
        self.hand_tracker: Optional[HandTracker] = None
        self.object_detector: Optional[ObjectDetector] = None
        self.object_learner: Optional[CustomObjectLearner] = None

        self.ai_initialized = False
        self.ai_status_text = "Starting AI..."
        self._running = False
        self._infer_thread: Optional[threading.Thread] = None
        self._init_thread: Optional[threading.Thread] = None

        # Latest atomic snapshot
        self._snap_lock = threading.Lock()
        self._snapshot = AnalysisSnapshot()
        self._cached_faces: List[FaceDetection] = []
        self._cached_body: BodyPose = BodyPose()
        self._cached_hands: List[HandDetection] = []
        self._cached_objects: List[ObjectDetection] = []

        # Pending interactive requests (thread-safe)
        self._req_lock = threading.Lock()
        self._pending_roi: Optional[Tuple[int, int, int, int]] = None
        self._pending_learn: Optional[Tuple[str, Tuple[int, int, int, int], bool]] = None

        # Recording state (explicit user toggle only, never records by default)
        self.is_recording = False
        self._rec_lock = threading.Lock()
        self._rec_writer: Optional[cv2.VideoWriter] = None
        self._rec_path: Optional[Path] = None
        self._rec_frames = 0

        self._last_app_action_msg = ""

    def _handle_app_action(self, action_id: str) -> Tuple[bool, str]:
        self.app_action_requested.emit(action_id)
        label = action_id.replace("app_", "").replace("_", " ").title()
        return True, f"Action: {label}"

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.camera.start()
        self.perf.start()
        self._init_thread = threading.Thread(target=self._init_models, name="AIInit", daemon=True)
        self._init_thread.start()
        self._infer_thread = threading.Thread(target=self._inference_loop, name="AIInference", daemon=True)
        self._infer_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._infer_thread and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=2.0)
        if self._init_thread and self._init_thread.is_alive():
            self._init_thread.join(timeout=2.0)
        self._release_recorder()

        for engine in (self.face_tracker, self.body_tracker, self.hand_tracker):
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass

        self.camera.stop()
        self.perf.stop()

    def _init_models(self) -> None:
        use_gpu = bool(self.settings.get("performance", "use_gpu", default=True))
        loaded, failed = [], []

        for name, factory in [
            ("Hand", lambda: HandTracker()),
            ("Face", lambda: FaceTracker()),
            ("Body", lambda: BodyTracker()),
            ("Object", lambda: ObjectDetector()),
            ("Learner", lambda: CustomObjectLearner(use_gpu=use_gpu)),
        ]:
            if not self._running:
                return
            try:
                inst = factory()
                if name == "Hand":
                    self.hand_tracker = inst
                elif name == "Face":
                    self.face_tracker = inst
                elif name == "Body":
                    self.body_tracker = inst
                elif name == "Object":
                    self.object_detector = inst
                elif name == "Learner":
                    self.object_learner = inst
                loaded.append(name)
            except Exception as exc:
                failed.append(f"{name}:{exc}")
                print(f"[AI INIT WARN] {name} failed: {exc}")

        self.ai_initialized = True
        if failed:
            self.ai_status_text = f"AI Partial ({len(loaded)}/5)"
            self.ai_status_changed.emit(self.ai_status_text, False)
        else:
            self.ai_status_text = "AI Online"
            self.ai_status_changed.emit("AI Online", True)

    # =========================================================================
    # THREAD-SAFE COMMANDS FROM UI
    # =========================================================================
    def request_roi_lock(self, box_xywh: Tuple[int, int, int, int]) -> None:
        with self._req_lock:
            self._pending_roi = tuple(int(v) for v in box_xywh)

    def clear_roi(self) -> None:
        with self._req_lock:
            self._pending_roi = None
        self.roi_tracker.reset()

    def request_learn_object(
        self,
        name: str,
        box_xywh: Optional[Tuple[int, int, int, int]] = None,
        append: bool = False,
    ) -> None:
        _, _, _, sz = self.camera.get_latest()
        fw, fh = sz if sz[0] > 0 else (1280, 720)
        if box_xywh is None:
            bw = max(140, int(fw * 0.24))
            bh = max(140, int(fh * 0.30))
            box_xywh = ((fw - bw) // 2, (fh - bh) // 2, bw, bh)
        with self._req_lock:
            self._pending_learn = (name.strip(), tuple(int(v) for v in box_xywh), bool(append))

    def cancel_learning(self) -> None:
        with self._req_lock:
            self._pending_learn = None
        if self.object_learner is not None:
            self.object_learner.cancel_learning()

    def toggle_recording(self) -> Tuple[bool, str]:
        with self._rec_lock:
            if not self.is_recording:
                rec_dir = ROOT_DIR / "data" / "recordings"
                rec_dir.mkdir(parents=True, exist_ok=True)
                self._rec_path = rec_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                self._rec_frames = 0
                self.is_recording = True
                msg = f"Recording -> {self._rec_path.name}"
                self.recording_changed.emit(True, msg)
                return True, msg
            else:
                self.is_recording = False
                frames_saved = self._rec_frames
                path_str = self._rec_path.name if self._rec_path else "recording.mp4"
                self._release_recorder_locked()
                msg = f"Saved {path_str} ({frames_saved} frames)"
                self.recording_changed.emit(False, msg)
                return False, msg

    def _release_recorder(self) -> None:
        with self._rec_lock:
            self._release_recorder_locked()

    def _release_recorder_locked(self) -> None:
        if self._rec_writer is not None:
            try:
                self._rec_writer.release()
            except Exception:
                pass
            self._rec_writer = None

    def capture_clean_snapshot(self) -> Tuple[bool, str]:
        _, _, frame, _ = self.camera.get_latest()
        if frame is None:
            return False, "No camera frame available"
        out_dir = ROOT_DIR / "screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(str(out_path), frame)
        return True, f"Saved {out_path.name}"

    def get_latest_snapshot(self) -> AnalysisSnapshot:
        with self._snap_lock:
            return self._snapshot

    def get_perf_metrics(self) -> PerfMetrics:
        preset = str(self.settings.get("performance", "preset", default="balanced"))
        det_res = int(self.settings.get("performance", "detection_resolution", default=384))
        return self.perf.get_metrics(self.camera.get_camera_fps(), det_res, preset)

    # =========================================================================
    # INFERENCE WORKER LOOP
    # =========================================================================
    def _inference_loop(self) -> None:
        last_seq = 0
        ai_idx = 0

        while self._running:
            seq, cap_ts, frame_bgr, fsize = self.camera.wait_for_frame(last_seq, timeout=0.05)
            if not self._running:
                break

            if self.camera.is_paused or frame_bgr is None or seq == last_seq:
                if self.camera.is_paused:
                    with self._snap_lock:
                        self._snapshot = AnalysisSnapshot(seq_id=seq, timestamp=cap_ts, frame_size=fsize)
                continue

            last_seq = seq
            ai_idx += 1
            t_cycle0 = time.perf_counter()
            stage_ms: Dict[str, float] = {}

            # Explicit user recording write (never runs unless toggled ON)
            with self._rec_lock:
                if self.is_recording and self._rec_path is not None:
                    if self._rec_writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        h_f, w_f = frame_bgr.shape[:2]
                        self._rec_writer = cv2.VideoWriter(str(self._rec_path), fourcc, 30.0, (w_f, h_f))
                    if self._rec_writer is not None:
                        self._rec_writer.write(frame_bgr)
                        self._rec_frames += 1

            # Handle queued interactive ROI or Teach requests
            with self._req_lock:
                roi_req = self._pending_roi
                self._pending_roi = None
                learn_req = self._pending_learn
                self._pending_learn = None

            if roi_req is not None:
                self.roi_tracker.init(frame_bgr, roi_req)

            if learn_req is not None and self.object_learner is not None:
                lname, lbox, lappend = learn_req
                self.object_learner.start_learning(lname, lbox, frame_bgr, append=lappend)

            # Read current module & performance settings
            cfg = self.settings.data
            perf_cfg = cfg["performance"]
            mod_cfg = cfg["modules"]
            cam_mirror = bool(cfg["camera"].get("mirror", True))
            use_gpu = bool(perf_cfg.get("use_gpu", True))
            det_res = int(perf_cfg.get("detection_resolution", 384))
            adaptive_on = bool(perf_cfg.get("adaptive_scaling", True))
            offset = self.perf.adaptive_offset if adaptive_on else 0

            # Convert BGR -> RGB once per AI cycle
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            learning_active = bool(self.object_learner and self.object_learner.is_learning)

            # 1. Hand Tracking
            h_cfg = mod_cfg["hand"]
            if h_cfg["enabled"] and self.hand_tracker and self.hand_tracker.is_available:
                h_iv = max(1, int(h_cfg.get("interval", 1)))
                if ai_idx == 1 or (ai_idx % h_iv == 0):
                    t0 = time.perf_counter()
                    self._cached_hands = self.hand_tracker.process(
                        rgb, mirror=cam_mirror, min_confidence=float(h_cfg.get("confidence", 0.50))
                    )
                    stage_ms["hand"] = (time.perf_counter() - t0) * 1000.0
            else:
                self._cached_hands = []
                stage_ms["hand"] = 0.0

            # 2. Custom Object Learning Capture (if active, prioritizes fast acquisition)
            learn_status = LearningStatus()
            if self.object_learner is not None:
                was_learning = self.object_learner.is_learning
                if was_learning:
                    t0 = time.perf_counter()
                    learn_status = self.object_learner.process_learning_frame(frame_bgr, self._cached_hands)
                    stage_ms["custom_objects"] = (time.perf_counter() - t0) * 1000.0
                    if was_learning and not self.object_learner.is_learning:
                        self.learning_finished.emit(learn_status.finished_ok, learn_status.quality_msg)
                else:
                    learn_status = self.object_learner.get_learning_status()

            # 3. Face Tracking (non-identifying)
            f_cfg = mod_cfg["face"]
            if not learning_active and f_cfg["enabled"] and self.face_tracker and self.face_tracker.is_available:
                f_iv = max(1, int(f_cfg.get("interval", 2)) + offset)
                if ai_idx == 1 or (ai_idx % f_iv == 0):
                    t0 = time.perf_counter()
                    self._cached_faces = self.face_tracker.process(
                        rgb, min_confidence=float(f_cfg.get("confidence", 0.45))
                    )
                    stage_ms["face"] = (time.perf_counter() - t0) * 1000.0
            elif not f_cfg["enabled"]:
                self._cached_faces = []
                stage_ms["face"] = 0.0

            # 4. Body Pose Tracking
            b_cfg = mod_cfg["body"]
            if not learning_active and b_cfg["enabled"] and self.body_tracker and self.body_tracker.is_available:
                b_iv = max(1, int(b_cfg.get("interval", 2)) + offset)
                if ai_idx == 1 or (ai_idx % b_iv == 0):
                    t0 = time.perf_counter()
                    self._cached_body = self.body_tracker.process(
                        rgb, min_confidence=float(b_cfg.get("confidence", 0.45))
                    )
                    stage_ms["body"] = (time.perf_counter() - t0) * 1000.0
            elif not b_cfg["enabled"]:
                self._cached_body = BodyPose()
                stage_ms["body"] = 0.0

            # 5. Object Detection & Custom Object Verification
            o_cfg = mod_cfg["objects"]
            c_cfg = mod_cfg["custom_objects"]
            if not learning_active and (o_cfg["enabled"] or c_cfg["enabled"]):
                o_iv = max(1, int(o_cfg.get("interval", 2)) + offset)
                c_iv = max(1, int(c_cfg.get("interval", 3)) + offset)
                run_yolo = o_cfg["enabled"] and (ai_idx == 1 or (ai_idx % o_iv == 0))
                run_custom = c_cfg["enabled"] and self.object_learner is not None and bool(self.object_learner.class_labels) and (ai_idx == 1 or (ai_idx % c_iv == 0) or run_yolo)
                if run_yolo or run_custom:
                    hand_boxes = [h.bbox_px for h in self._cached_hands]
                    face_boxes = [f.bbox_px for f in self._cached_faces]
                    dets: List[ObjectDetection] = []
                    if o_cfg["enabled"] and self.object_detector is not None:
                        t0 = time.perf_counter()
                        dets = self.object_detector.detect_and_track(
                            frame_bgr,
                            backend=str(o_cfg.get("backend", "coco")),
                            det_res=det_res,
                            conf_threshold=float(o_cfg.get("confidence", 0.38)),
                            use_gpu=use_gpu,
                            hand_boxes=hand_boxes,
                            face_boxes=face_boxes,
                        )
                        stage_ms["objects"] = (time.perf_counter() - t0) * 1000.0
                    else:
                        stage_ms["objects"] = 0.0

                    if run_custom:
                        t0 = time.perf_counter()
                        dets = self.object_learner.recognize_in_frame(
                            frame_bgr,
                            dets,
                            hands=self._cached_hands,
                            min_conf=float(c_cfg.get("confidence", 0.76)),
                            min_margin=float(c_cfg.get("min_margin", 0.045)),
                            show_unknown=bool(o_cfg.get("show_unknown", True)),
                        )
                        stage_ms["custom_objects"] = (time.perf_counter() - t0) * 1000.0
                    self._cached_objects = dets
            elif not o_cfg["enabled"] and not c_cfg["enabled"]:
                self._cached_objects = []
                stage_ms["objects"] = 0.0

            # 6. Manual Focus ROI Tracker
            face_boxes_px = [f.bbox_px for f in self._cached_faces]
            roi_state = self.roi_tracker.update(frame_bgr, face_boxes_px=face_boxes_px)

            # 7. Gesture Engine
            g_cfg = mod_cfg["gestures"]
            t0 = time.perf_counter()
            g_fb = self.gesture_engine.process(
                self._cached_hands,
                enabled=bool(g_cfg.get("enabled", True)),
                default_hold_scale=max(0.3, float(g_cfg.get("default_hold_sec", 0.55)) / 0.55),
                global_cooldown_scale=max(0.3, float(g_cfg.get("default_cooldown_sec", 1.2)) / 1.2),
                min_conf_override=float(g_cfg.get("min_confidence", 0.65)),
            )
            stage_ms["gesture"] = (time.perf_counter() - t0) * 1000.0

            total_ms = (time.perf_counter() - t_cycle0) * 1000.0
            self.perf.record_ai_cycle(total_ms, stage_ms, adaptive_enabled=adaptive_on)

            snap = AnalysisSnapshot(
                seq_id=seq,
                timestamp=cap_ts,
                frame_size=fsize,
                faces=list(self._cached_faces),
                body=self._cached_body,
                hands=list(self._cached_hands),
                objects=list(self._cached_objects),
                roi=roi_state,
                gesture_feedback=g_fb,
                learning=learn_status,
                active_modules={k: bool(v.get("enabled", False)) for k, v in mod_cfg.items()},
            )
            with self._snap_lock:
                self._snapshot = snap
