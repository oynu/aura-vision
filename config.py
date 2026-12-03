"""
config.py
Global configuration and constants for Object Tracker & Vision AI Suite.
Loads parameters from config.yaml with robust defaults. All variables in English.
"""

import os
from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parent
CONFIG_YAML_PATH = BASE_DIR / "config.yaml"

_yaml_cfg = {}
if CONFIG_YAML_PATH.exists():
    try:
        with open(CONFIG_YAML_PATH, "r", encoding="utf-8") as f:
            _yaml_cfg = yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[WARN] Failed to read config.yaml: {e}. Using defaults.")

_cam = _yaml_cfg.get("camera", {})
_models = _yaml_cfg.get("models", {})
_cadences = _yaml_cfg.get("cadences", {})
_thresholds = _yaml_cfg.get("thresholds", {})
_overlay = _yaml_cfg.get("overlay", {})
_teach = _yaml_cfg.get("teach_mode", {})
_gestures = _yaml_cfg.get("gestures", {})
_filters = _yaml_cfg.get("filters", {})
_weapons = _yaml_cfg.get("weapons", {})
_posture = _yaml_cfg.get("posture_attention", {})
_expr = _yaml_cfg.get("facial_expression", {})
_temporal = _yaml_cfg.get("temporal_smoothing", {})

# =============================================================================
# CAMERA & VIDEO SETTINGS
# =============================================================================
CAMERA_INDEX = _cam.get("index", 0)
FRAME_WIDTH = _cam.get("width", 640)
FRAME_HEIGHT = _cam.get("height", 480)
TARGET_FPS = _cam.get("fps", 30)
BUFFER_SIZE = _cam.get("buffer_size", 1)
FOURCC = _cam.get("fourcc", "MJPG")
MIRROR_VIEW = _cam.get("mirror", True)

# =============================================================================
# MODE 1: MANUAL TRACKERS (OPENCV)
# =============================================================================
DEFAULT_TRACKER = "CSRT"
AVAILABLE_TRACKERS = ["CSRT", "KCF", "MOSSE"]
TRAIL_MAX_POINTS = 35
TRAIL_COLOR = (0, 255, 255)

# =============================================================================
# MODE 2: OBJECT DETECTION (YOLO-WORLD & COCO YOLO)
# =============================================================================
YOLO_MODE = _models.get("yolo_mode", "world")  # "world" or "coco"
_pref_world = _models.get("yolo_world_model", "yolov8s-worldv2.onnx")
if not (BASE_DIR / _pref_world).exists() and (BASE_DIR / "yolov8s-worldv2.pt").exists():
    _pref_world = "yolov8s-worldv2.pt"
YOLO_WORLD_MODEL = _pref_world

_pref_coco = _models.get("yolo_coco_model", "yolov8n.onnx")
if not (BASE_DIR / _pref_coco).exists() and (BASE_DIR / "yolov8n.pt").exists():
    _pref_coco = "yolov8n.pt"
YOLO_COCO_MODEL = _pref_coco
YOLO_IMGSZ = _models.get("yolo_imgsz", 384)
YOLO_CONFIDENCE = _models.get("yolo_conf", 0.40)
YOLO_IOU_THRESH = _models.get("yolo_iou", 0.45)
YOLO_TRACKER = "bytetrack.yaml"

YOLO_WORLD_CLASSES = _yaml_cfg.get("yolo_world_classes", [
    "marker", "sharpie", "pen", "pencil", "phone", "bottle", "cup",
    "keys", "remote control", "headphones", "scissors", "book", "laptop",
    "mouse", "person"
])

CLASS_THRESHOLDS = _yaml_cfg.get("class_thresholds", {
    "toothbrush": 0.85,
    "remote control": 0.70,
    "phone": 0.65,
    "scissors": 0.70
})

CLASS_BLACKLIST = set(_yaml_cfg.get("class_blacklist", ["toothbrush"]))

# Teach Mode Settings
TEACH_SAMPLES_TARGET = _teach.get("samples_target", 35)
TEACH_SIMILARITY_THRESHOLD = _teach.get("similarity_threshold", 0.70)
TEACH_MARGIN_THRESHOLD = _teach.get("margin_threshold", 0.12)
TEACH_DIR = BASE_DIR / _teach.get("taught_dir", "data/taught_objects")

# Filtering thresholds
HAND_OVERLAP_IOU_THRESHOLD = _filters.get("hand_overlap_iou_threshold", 0.60)
FACE_OVERLAP_IOU_THRESHOLD = _filters.get("face_overlap_iou_threshold", 0.65)

# =============================================================================
# CADENCES (DECOUPLED FOR HIGH FPS)
# =============================================================================
CADENCE_HANDS = _cadences.get("hands", 1)
CADENCE_YOLO = _cadences.get("yolo", 2)
CADENCE_FACE_DET = _cadences.get("face_det", 3)
CADENCE_POSE = _cadences.get("pose", 2)
CADENCE_EMOTION = _cadences.get("emotion", 3)
CADENCE_WEAPONS = _cadences.get("weapons", 3)
CADENCE_HEAVY_ATTRIBUTES = _cadences.get("heavy_attributes_refresh", 60)

# =============================================================================
# MEMORY & OBJECT PERSISTENCE
# =============================================================================
DATA_DIR = BASE_DIR / "data"
MEMORY_DIR = DATA_DIR / "memory"
THUMBNAILS_DIR = MEMORY_DIR / "thumbnails"
MEMORY_JSON_PATH = MEMORY_DIR / "memory.json"
EMBEDDINGS_NPY_PATH = MEMORY_DIR / "embeddings.npy"
RECORDINGS_DIR = DATA_DIR / "recordings"

REID_SIMILARITY_THRESHOLD = 0.72
MIN_CROP_SIZE = 24

# =============================================================================
# FACE RECOGNITION (INSIGHTFACE BUFFALO_L / ARCFACE)
# =============================================================================
INSIGHTFACE_MODEL_NAME = _models.get("insightface_name", "buffalo_l")
FACE_DET_SIZE = _models.get("face_det_size", 320)
FACE_CONFIDENCE_THRESHOLD = _thresholds.get("face_sim_threshold", 0.55)
FACE_MARGIN_THRESHOLD = _thresholds.get("face_margin_threshold", 0.10)
FACE_QUALITY_MIN = _thresholds.get("face_quality_min", 0.40)
FACE_VOTING_WINDOW = 10

FACES_DIR = DATA_DIR / "faces"
PEOPLE_JSON_PATH = FACES_DIR / "people.json"
FACE_EMBEDDINGS_DIR = FACES_DIR / "embeddings"
FACE_THUMBNAILS_DIR = FACES_DIR / "thumbnails"

# =============================================================================
# TRACK CONFIRMATION & TEMPORAL SMOOTHING
# =============================================================================
TRACK_CONFIRM_HITS = _thresholds.get("track_confirm_hits", 2)
EMA_BOX_ALPHA = _thresholds.get("ema_box_alpha", 0.65)
CLASS_FILTER = _overlay.get("class_filter", [])

CONFIRM_DURATION_SEC = _temporal.get("confirm_duration_sec", 0.45)
MIN_DISPLAY_SEC = _temporal.get("min_display_sec", 1.0)
GRACE_PERIOD_SEC = _temporal.get("grace_period_sec", 0.35)

# =============================================================================
# MODELS & PATHS
# =============================================================================
MODELS_DIR = BASE_DIR / "models"
HAND_MODEL_FILE = MODELS_DIR / _models.get("hand_model_path", "gesture_recognizer.task").split("/")[-1]
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
MAX_NUM_HANDS = 2
MIN_HAND_CONFIDENCE = 0.50

HAIR_MODEL_FILE = MODELS_DIR / "selfie_multiclass_256x256.tflite"
POSE_MODEL_FILE = MODELS_DIR / "pose_landmarker_lite.task"
FACE_LANDMARKER_FILE = MODELS_DIR / "face_landmarker.task"
EMOTION_CNN_FILE = MODELS_DIR / "enet_b0_8_best_vgaf.onnx"
WEAPON_MODEL_FILE = MODELS_DIR / "weapon_detection.onnx"

COMMANDS_JSON_PATH = BASE_DIR / "commands.json"
ACTIONS_YAML_PATH = BASE_DIR / "actions.yaml"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
CAPTURES_DIR = SCREENSHOTS_DIR
ACTION_SAMPLES_DIR = DATA_DIR / "action_samples"

# Overlay default settings
SHOW_GESTURES = _overlay.get("show_gestures", True)
SHOW_HANDS = _overlay.get("show_hands", True)
SHOW_DEBUG = _overlay.get("show_debug", False)

# =============================================================================
# WEAPON DETECTION & POSTURE ATTENTION
# =============================================================================
WEAPONS_CONFIDENCE = _weapons.get("confidence_threshold", 0.65)
WEAPONS_CONFIRM_HITS = _weapons.get("consecutive_hits", 3)
WEAPONS_CLIP_MARGIN = _weapons.get("clip_margin_threshold", 0.12)

POSTURE_STILL_DURATION = _posture.get("still_duration_sec", 10.0)
POSTURE_STILL_MOTION = _posture.get("still_motion_threshold", 0.025)
POSTURE_WEIGHTS = _posture.get("weights", {
    "hand_not_visible": 0.20,
    "hand_in_pocket": 0.35,
    "hand_behind_back": 0.35,
    "standing_still": 0.25,
    "confirmed_weapon": 1.00
})

EXPR_CNN_WEIGHT = _expr.get("cnn_weight", 0.65)
EXPR_BLEND_WEIGHT = _expr.get("blendshape_weight", 0.35)
EXPR_CONF_MIN = _expr.get("confidence_min", 0.45)
EXPR_CALIBRATION_SEC = _expr.get("calibration_duration_sec", 2.0)

CLOSE_WINDOW_CONFIRM_SEC = _gestures.get("close_window_confirm_sec", 0.7)
CLOSE_WINDOW_REQUIRE_CONFIRM = bool(_gestures.get("close_window_require_confirm", True))

# =============================================================================
# UI THEME COLORS (BGR) - SERIOUS DEFENSE-TECH PALETTE (MATTE GRAPHITE & SUBTLE ACCENTS)
# =============================================================================
COLOR_BG_DARK = (16, 18, 22)        # #161210 Matte Deep Graphite Background
COLOR_PANEL_BG = (24, 28, 36)      # #241c18 Sleek Slate Surface
COLOR_BORDER = (50, 58, 70)        # #463a32 Subtle 1px Hairline Border
COLOR_TEXT_WHITE = (245, 246, 248) # #f8f6f5 Crisp Neutral Light
COLOR_TEXT_MUTED = (150, 155, 165) # #a59b96 Muted Slate
COLOR_NEON_GREEN = (90, 195, 110)  # #6ec35a Subtle Emerald (Verified / Safe)
COLOR_NEON_CYAN = (210, 165, 80)   # #50a5d2 Ice Sky Blue (Primary / Focus)
COLOR_NEON_ORANGE = (60, 160, 225) # #e1a03c Muted Amber (Elevated Warning)
COLOR_NEON_RED = (85, 85, 225)     # #e15555 Subtle Crimson (Critical Threat / Weapon)
COLOR_NEON_MAGENTA = (210, 130, 180)# #b482d2 Subtle Violet (Teach Target)
COLOR_NEON_YELLOW = (40, 180, 230) # #e6b428 Subtle Gold (Caution)

FINGER_COLORS = {
    "thumb": (70, 70, 240),       # Warm Crimson Red
    "index": (11, 190, 245),      # Gold Yellow
    "middle": (120, 210, 60),     # Emerald Green
    "ring": (240, 140, 50),       # Sky Blue
    "pinky": (230, 110, 200),     # Purple Violet
    "palm": (200, 205, 215)       # Titanium Silver
}

# =============================================================================
# AUTOMATIC DIRECTORY CREATION
# =============================================================================
os.makedirs(THUMBNAILS_DIR, exist_ok=True)
os.makedirs(FACE_EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(FACE_THUMBNAILS_DIR, exist_ok=True)
os.makedirs(TEACH_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
os.makedirs(ACTION_SAMPLES_DIR, exist_ok=True)
os.makedirs(RECORDINGS_DIR, exist_ok=True)
