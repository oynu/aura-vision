"""
quality_governor.py
Adaptive Quality Governor and Auto-Scaling Engine for Vision AI Suite.
Monitors real-time FPS and latency to dynamically balance workload across 3 presets:
  - FAST: High throughput / lower-spec, disables heavy secondary models, increases skip cadences.
  - BALANCED: Standard balanced profile maintaining steady 30 FPS.
  - ACCURATE: Maximum fidelity, frequent re-detections, full resolution.
Supports both manual locking and dynamic AUTO scaling.
All comments and symbols in English.
"""

from collections import deque
import time
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

import config


class QualityPreset:
    """Settings profile defining cadences, image sizes, and secondary model toggles."""

    def __init__(
        self,
        name: str,
        target_fps: float,
        yolo_imgsz: int,
        cadence_yolo: int,
        face_det_size: int,
        cadence_face_det: int,
        cadence_pose: int,
        cadence_emotion: int,
        cadence_weapons: int,
        hair_enabled: bool,
        full_redetect_interval: int,
        roi_tracking_enabled: bool = True
    ):
        self.name = name
        self.target_fps = target_fps
        self.yolo_imgsz = yolo_imgsz
        self.cadence_yolo = cadence_yolo
        self.face_det_size = face_det_size
        self.cadence_face_det = cadence_face_det
        self.cadence_pose = cadence_pose
        self.cadence_emotion = cadence_emotion
        self.cadence_weapons = cadence_weapons
        self.hair_enabled = hair_enabled
        self.full_redetect_interval = full_redetect_interval
        self.roi_tracking_enabled = roi_tracking_enabled


PRESETS: Dict[str, QualityPreset] = {
    "fast": QualityPreset(
        name="FAST",
        target_fps=60.0,
        yolo_imgsz=320,
        cadence_yolo=3,
        face_det_size=224,
        cadence_face_det=4,
        cadence_pose=3,
        cadence_emotion=4,
        cadence_weapons=4,
        hair_enabled=False,
        full_redetect_interval=45,
        roi_tracking_enabled=True
    ),
    "balanced": QualityPreset(
        name="BALANCED",
        target_fps=30.0,
        yolo_imgsz=384,
        cadence_yolo=2,
        face_det_size=320,
        cadence_face_det=3,
        cadence_pose=2,
        cadence_emotion=3,
        cadence_weapons=3,
        hair_enabled=True,
        full_redetect_interval=30,
        roi_tracking_enabled=True
    ),
    "accurate": QualityPreset(
        name="ACCURATE",
        target_fps=30.0,
        yolo_imgsz=384,
        cadence_yolo=1,
        face_det_size=320,
        cadence_face_det=2,
        cadence_pose=1,
        cadence_emotion=2,
        cadence_weapons=2,
        hair_enabled=True,
        full_redetect_interval=15,
        roi_tracking_enabled=False
    )
}


class QualityGovernor:
    """
    Monitors loop metrics (instant FPS and frame times) and adjusts pipeline
    parameters to maintain rock-solid target frame rates without stutter.
    """

    def __init__(self, initial_preset: str = "balanced", auto_mode: bool = True):
        self.auto_mode = auto_mode
        self.current_key = initial_preset.lower() if initial_preset.lower() in PRESETS else "balanced"
        self.preset = PRESETS[self.current_key]

        # Metric history
        self.fps_history = deque(maxlen=45)
        self.latency_history = deque(maxlen=45)
        self.last_transition_time = time.time()
        self.min_dwell_sec = 2.5  # Prevents rapid flapping between presets

        # Notification / status string
        self.status_message = f"Governor: {self.preset.name} ({'AUTO' if self.auto_mode else 'MANUAL'})"
        self.status_change_time = time.time()

    def cycle_mode(self) -> str:
        """
        Cycles through modes: AUTO (BALANCED) -> FAST -> BALANCED -> ACCURATE -> AUTO.
        Key shortcut: '0'.
        """
        if self.auto_mode:
            self.auto_mode = False
            self.set_preset("fast")
        elif self.current_key == "fast":
            self.set_preset("balanced")
        elif self.current_key == "balanced":
            self.set_preset("accurate")
        else:
            self.auto_mode = True
            self.set_preset("balanced")

        mode_str = f"{self.preset.name} [AUTO]" if self.auto_mode else f"{self.preset.name} [MANUAL]"
        self.status_message = f"Governor Profile: {mode_str}"
        self.status_change_time = time.time()
        print(f"[GOVERNOR] Mode switched: {self.status_message}")
        return mode_str

    def set_preset(self, preset_key: str):
        """Applies a specific preset profile and updates global configuration."""
        if preset_key not in PRESETS:
            return
        self.current_key = preset_key
        self.preset = PRESETS[preset_key]
        self._apply_preset(self.preset)

    def _apply_preset(self, p: QualityPreset):
        """Propagates preset cadences and sizes into runtime modules."""
        config.CADENCE_YOLO = p.cadence_yolo
        config.CADENCE_FACE_DET = p.cadence_face_det
        config.CADENCE_POSE = p.cadence_pose
        config.CADENCE_EMOTION = p.cadence_emotion
        config.CADENCE_WEAPONS = p.cadence_weapons
        config.YOLO_IMGSZ = p.yolo_imgsz

    def update_metrics(self, current_fps: float, frame_time_ms: float):
        """
        Ingests real-time metrics and executes auto-scaling logic if auto_mode is True.
        """
        if current_fps > 0:
            self.fps_history.append(current_fps)
        if frame_time_ms > 0:
            self.latency_history.append(frame_time_ms)

        if not self.auto_mode or len(self.fps_history) < 30:
            return

        now = time.time()
        if (now - self.last_transition_time) < self.min_dwell_sec:
            return

        avg_fps = float(np.mean(self.fps_history)) if self.fps_history else 30.0
        avg_lat = float(np.mean(self.latency_history)) if self.latency_history else 33.3
        target_fps = 30.0

        # Condition 1: Drop quality if FPS is below 88% of target or latency > 38 ms
        if avg_fps < (target_fps * 0.88) or avg_lat > 38.0:
            if self.current_key == "accurate":
                self._transition_to("balanced", f"FPS below target ({avg_fps:.1f} FPS, {avg_lat:.1f} ms)")
            elif self.current_key == "balanced":
                self._transition_to("fast", f"High latency detected ({avg_lat:.1f} ms)")

        # Condition 2: Raise quality if sustained headroom exists (>= 29.5 FPS and < 26 ms)
        elif avg_fps >= (target_fps * 0.98) and avg_lat < 26.0:
            if self.current_key == "fast":
                self._transition_to("balanced", f"Sustained throughput ({avg_fps:.1f} FPS, {avg_lat:.1f} ms)")
            elif self.current_key == "balanced" and avg_fps >= 30.0 and avg_lat < 20.0:
                self._transition_to("accurate", f"Ample GPU headroom ({avg_fps:.1f} FPS, {avg_lat:.1f} ms)")

    def _transition_to(self, new_key: str, reason: str):
        if new_key == self.current_key:
            return
        old_name = self.preset.name
        self.set_preset(new_key)
        self.last_transition_time = time.time()
        self.status_message = f"Governor: {old_name} -> {self.preset.name} ({reason})"
        self.status_change_time = time.time()
        print(f"[GOVERNOR AUTO-SCALE] {self.status_message}")

    def get_hud_text(self) -> str:
        """Returns short badge text for display in header."""
        mode_tag = "AUTO" if self.auto_mode else "MAN"
        return f"{self.preset.name}:{mode_tag}"
