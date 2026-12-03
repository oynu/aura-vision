"""
setup_models.py
Fetches official MediaPipe task bundles and exports GPU-ready ONNX models for AURA Vision.
Skips any model file that already exists locally.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
import urllib.request

from vision.runtime import (
    MODELS_DIR,
    ROOT_DIR,
    ensure_clip_visual_onnx,
    ensure_yolo640_onnx,
)

MEDIAPIPE_MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}


def download_mediapipe_models() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in MEDIAPIPE_MODELS.items():
        dst = MODELS_DIR / fname
        if dst.exists() and dst.stat().st_size > 100_000:
            print(f"[SKIP] {dst.relative_to(ROOT_DIR)} already present")
            continue
        print(f"[GET]  Downloading {fname}...")
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(url, str(tmp))
        shutil.move(str(tmp), str(dst))
        print(f"[OK]   Saved {dst.relative_to(ROOT_DIR)}")


def _export_yolo_384(pt_name: str, onnx_out: Path) -> None:
    if onnx_out.exists() and onnx_out.stat().st_size > 1_000_000:
        print(f"[SKIP] {onnx_out.relative_to(ROOT_DIR)} already present")
        return
    from ultralytics import YOLO

    print(f"[EXP]  Exporting {pt_name} -> {onnx_out.name} (384x384 ONNX)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        src = ROOT_DIR / pt_name
        yolo = YOLO(str(src) if src.exists() else pt_name)
        exported = yolo.export(format="onnx", imgsz=384, opset=17, simplify=False)
        exp_path = Path(exported)
        if not src.exists():
            # Clean any auto-downloaded .pt left in cwd if needed
            cwd_pt = Path.cwd() / pt_name
            if cwd_pt.exists() and cwd_pt.parent != ROOT_DIR:
                shutil.move(str(cwd_pt), str(ROOT_DIR / pt_name))
        shutil.move(str(exp_path), str(onnx_out))
    print(f"[OK]   Exported {onnx_out.relative_to(ROOT_DIR)}")


def main() -> int:
    download_mediapipe_models()
    _export_yolo_384("yolov8n.pt", ROOT_DIR / "yolov8n.onnx")
    _export_yolo_384("yolov8s-worldv2.pt", ROOT_DIR / "yolov8s-worldv2.onnx")
    ensure_yolo640_onnx()
    ensure_clip_visual_onnx()
    print("[DONE] All AURA Vision models ready in ./models and project root.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
