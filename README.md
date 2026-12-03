# AURA Vision — Real-Time Computer Vision Platform

AURA Vision is a privacy-first, hardware-accelerated desktop computer vision application built with **PySide6**, **MediaPipe Tasks**, and **ONNX Runtime (DirectML GPU)**. It decouples camera capture, asynchronous AI inference, and UI rendering so video playback stays smooth even when heavy models run on demand.

---

## Core Privacy & Safety Architecture

- **100% Local Processing**: All frames, models, learned object embeddings, and settings stay strictly on your machine under `data/` (gitignored by default).
- **Non-Identifying Face Tracking**: Detects multi-face bounding boxes, 478-point landmark contours, head yaw hints, and visual expression cues (`Face #1`, `Face #2`, ...) without biometric identification or face recognition profiles.
- **Objective Detections Only**: Displays observable keypoints, hand signs, objects, and confidence values without threat scoring or weapon/intent profiling.
- **Privacy Controls**: Instant **Privacy Pause** (`Space` or toolbar button) halts both capture and inference immediately. Video recording (`MP4`) is **never active by default** and runs only on explicit user toggle.

---

## Key Capabilities

### Computer Vision Modules
- **Face & Expression Tracking** (`vision/face_tracker.py`): Multi-face detection, anonymous track association, landmark overlays, smoothed expression cues, toggleable bounding boxes/landmarks/cues.
- **Body & Posture Tracking** (`vision/body_tracker.py`): 33-keypoint pose estimation with One Euro temporal smoothing, body orientation, posture & motion labels, and configurable skeleton visibility, joint markers, connection lines, opacity, and line thickness.
- **Hand & Finger Tracking + Gesture Engine** (`vision/hand_tracker.py`, `vision/gesture_engine.py`): 21-keypoint hand skeleton, finger extension states & curls, palm orientation & rotation, left/right handedness, thumb-index pinch proximity cues, horizontal swipes, radial hold-delay indicator, cooldowns, and customizable gesture-to-action mappings (plus backwards-compatible `commands.json` support).
- **Everyday Object Detection & Manual ROI** (`vision/object_detector.py`, `vision/roi_tracker.py`): Switchable DirectML GPU ONNX backends (**COCO 80** at `384x384` / `640x640` and **Open-Vocab YOLO-World** at `384x384`) plus a Kalman-stabilized **KCF/CSRT Manual Focus ROI Tracker** that freezes cleanly during face occlusion and reacquires small targets.
- **Custom AI Object Learning** (`vision/object_learner.py`): Guided multi-example object enrollment (`CLIP ViT-B/32` ONNX on GPU) across angles and lighting with non-overlapping background negative sampling, persistent local storage (`data/taught_objects/`), `"Unknown Object"` rejection when confidence/margin is insufficient, and live library management (**Retrain**, **Rename**, **Delete**).

### Liquid Glass 4-Zone Desktop UI (`vision/ui/`)
- **Left Navigation Rail**: Quick switching across 9 sections (`Overview`, `Face Tracking`, `Body & Pose`, `Hand & Fingers`, `Objects & ROI`, `AI Learning`, `Gestures`, `Performance`, `Settings`).
- **Center Video Workspace**: Hardware-lightweight `QPainter` canvas supporting `Fit` / `Fill` aspect modes, optical frosted HUD pills, interactive drag-to-select boxes, and a compact floating toolbar (`Pause`, `Overlays`, `Snapshot`, `Inspector`, `Full`).
- **Right Contextual Inspector Drawer**: Collapsible panel (`Tab`) synchronized live with persistent `data/app_settings.json`.
- **Performance & Resource Dashboard** (`vision/perf_monitor.py`): Live **Camera FPS**, **Render FPS**, **AI FPS**, per-stage latency breakdown, **End-to-End Capture-to-Paint Latency**, CPU %, GPU % (DXGI/PDH + `nvidia-smi`), RAM MB, compute presets (**Performance / Balanced / Accuracy**), adaptive load scaling, and per-module execution intervals.

---

## Setup & Running

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Fetch / Export Required Models
All large weights (`*.onnx`, `*.task`, `*.pt`) are excluded from git cleanly. Run the bootstrap script once to download official MediaPipe tasks and export static DirectML-compatible ONNX encoders:
```bash
python setup_models.py
```

### 3. Launch Application
```bash
python main.py
```
Optional CLI flags:
- `--cam N`: Select camera index `N`
- `--replay path/to/video.mp4`: Replay a local video file cleanly without a webcam
- `--ui cv`: Legacy OpenCV fallback UI

---

## Keyboard Shortcuts

| Key | Action |
| :---: | :--- |
| `1` – `9` | Switch Inspector Sections (`Overview` through `Settings`) |
| `Space` | Privacy Pause / Resume camera & inference |
| `H` | Toggle Hand Tracking |
| `G` | Toggle Gesture Command Engine |
| `O` | Toggle Tracking Overlays |
| `Tab` | Collapse / Expand Right Inspector Drawer |
| `F11` / `Esc` | Toggle Fullscreen / Cancel active selection box |
| `Q` | Quit application cleanly |

---

## Verification & Benchmarking

Run the automated test suites (using isolated temporary directories so local user settings and taught objects remain untouched):
```bash
python test_vision_suite.py
python test_gestures_replay.py
python test_replay.py
```

Measure end-to-end live webcam FPS, capture-to-paint latency, UI stalls, CPU/RAM, and DirectML GPU utilization:
```bash
python bench_live.py --live --seconds 60
```
