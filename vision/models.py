"""
vision/models.py
Clean immutable-friendly dataclasses for thread-safe snapshot exchange between
capture, AI inference workers, gesture engine, and the Qt Liquid Glass UI.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class FaceDetection:
    track_id: int
    bbox_norm: Tuple[float, float, float, float]
    bbox_px: Tuple[int, int, int, int]
    confidence: float
    landmarks_norm: List[Tuple[float, float]] = field(default_factory=list)
    expression_cue: str = "Neutral"
    expression_conf: float = 0.0
    yaw_hint: str = "Front"


@dataclass
class BodyPose:
    present: bool = False
    confidence: float = 0.0
    keypoints_norm: List[Tuple[float, float, float]] = field(default_factory=list)
    visibility: List[float] = field(default_factory=list)
    orientation: str = "Unknown"
    posture_label: str = "None"
    motion_state: str = "Still"


@dataclass
class HandDetection:
    track_id: int
    handedness: str
    handedness_conf: float
    bbox_px: Tuple[int, int, int, int]
    landmarks_norm: List[Tuple[float, float, float]] = field(default_factory=list)
    landmarks_px: List[Tuple[int, int]] = field(default_factory=list)
    finger_states: Dict[str, str] = field(default_factory=dict)
    finger_curls: Dict[str, float] = field(default_factory=dict)
    palm_orientation: str = "Front"
    palm_center_px: Tuple[int, int] = (0, 0)
    rotation_deg: float = 0.0
    gesture: str = "unknown"
    gesture_conf: float = 0.0
    pinch_distances: Dict[str, float] = field(default_factory=dict)
    swipe_dir: Optional[str] = None


@dataclass
class ObjectDetection:
    track_id: int
    label: str
    category: str
    confidence: float
    bbox_px: Tuple[int, int, int, int]
    is_custom: bool = False
    is_unknown: bool = False


@dataclass
class ROIBoxState:
    active: bool = False
    state: str = "IDLE"  # IDLE | TRACKING | OCCLUDED | LOST
    bbox_px: Optional[Tuple[int, int, int, int]] = None
    trail: List[Tuple[int, int]] = field(default_factory=list)
    algorithm: str = "KCF+Kalman"


@dataclass
class GestureFeedback:
    active_hold_gesture: Optional[str] = None
    hold_progress: float = 0.0
    triggered_gesture: Optional[str] = None
    triggered_action: Optional[str] = None
    message: str = ""
    timestamp: float = 0.0


@dataclass
class LearningStatus:
    active: bool = False
    object_name: str = ""
    target_box: Optional[Tuple[int, int, int, int]] = None
    captured_count: int = 0
    target_count: int = 16
    stage_prompt: str = ""
    quality_msg: str = ""
    finished_ok: bool = False


@dataclass
class PerfMetrics:
    camera_fps: float = 0.0
    render_fps: float = 0.0
    ai_fps: float = 0.0
    avg_infer_ms: float = 0.0
    e2e_latency_ms: float = 0.0
    stage_ms_dict: Dict[str, float] = field(default_factory=dict)
    cpu_proc_pct: float = 0.0
    cpu_sys_pct: float = 0.0
    gpu_util_pct: float = 0.0
    gpu_name: str = "RTX 5060 / DirectML"
    ram_mb: float = 0.0
    threads: int = 0
    det_resolution: int = 384
    preset_name: str = "Balanced"


@dataclass
class AnalysisSnapshot:
    seq_id: int = 0
    timestamp: float = 0.0
    frame_size: Tuple[int, int] = (1280, 720)
    faces: List[FaceDetection] = field(default_factory=list)
    body: BodyPose = field(default_factory=BodyPose)
    hands: List[HandDetection] = field(default_factory=list)
    objects: List[ObjectDetection] = field(default_factory=list)
    roi: ROIBoxState = field(default_factory=ROIBoxState)
    gesture_feedback: GestureFeedback = field(default_factory=GestureFeedback)
    learning: LearningStatus = field(default_factory=LearningStatus)
    active_modules: Dict[str, bool] = field(default_factory=dict)
