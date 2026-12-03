"""
vision/runtime.py
Shared ONNX Runtime hardware-accelerated session factory and lazy model exporters.
All DirectML sessions pin device_id=0 (dedicated RTX 5060 GPU), disable memory pattern
to prevent DirectX allocation spikes, and serialize execution cleanly via DML_LOCK.
"""

import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import onnxruntime as ort

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DML_LOCK = threading.RLock()


def get_preferred_providers(use_gpu: bool = True, device_id: int = 0) -> List[Any]:
    """Returns ONNX Runtime execution providers ordered by hardware capability."""
    available = ort.get_available_providers()
    providers: List[Any] = []
    if use_gpu:
        if "CUDAExecutionProvider" in available:
            providers.append(("CUDAExecutionProvider", {"device_id": device_id}))
        elif "DmlExecutionProvider" in available:
            providers.append(("DmlExecutionProvider", {"device_id": device_id}))
        elif "OpenVINOExecutionProvider" in available:
            providers.append("OpenVINOExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def create_ort_session(
    model_path: Any,
    use_gpu: bool = True,
    intra_threads: int = 2,
    device_id: int = 0,
) -> ort.InferenceSession:
    """
    Creates an optimized ONNX Runtime session.
    For DirectML: sets enable_mem_pattern=False and wraps sess.run with DML_LOCK.
    """
    providers = get_preferred_providers(use_gpu=use_gpu, device_id=device_id)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = max(1, int(intra_threads))
    opts.inter_op_num_threads = 1

    using_dml = any(
        (isinstance(p, tuple) and p[0] == "DmlExecutionProvider") or p == "DmlExecutionProvider"
        for p in providers
    )
    if using_dml:
        opts.enable_mem_pattern = False

    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)

    if "DmlExecutionProvider" in sess.get_providers():
        orig_run = sess.run

        def locked_run(*args, **kwargs):
            with DML_LOCK:
                return orig_run(*args, **kwargs)

        sess.run = locked_run

    return sess


def ensure_clip_visual_onnx(out_path: Optional[Path] = None) -> Path:
    """
    Ensures static CLIP ViT-B/32 visual encoder ONNX exists on disk.
    Lazy-imports torch & clip only if export is needed; normal app startups stay PyTorch-free.
    """
    target = Path(out_path) if out_path else (MODELS_DIR / "clip_visual_vitb32.onnx")
    if target.exists() and target.stat().st_size > 1_000_000:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    import torch
    import clip

    model, _ = clip.load("ViT-B/32", device="cpu")
    model.eval()
    visual = model.visual.float().eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    tmp_path = target.with_suffix(".onnx.tmp")
    torch.onnx.export(
        visual,
        dummy,
        str(tmp_path),
        input_names=["image"],
        output_names=["embedding"],
        opset_version=17,
        dynamo=False,
    )
    shutil.move(str(tmp_path), str(target))
    return target


def ensure_yolo640_onnx(
    pt_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
) -> Path:
    """
    Exports static 640x640 YOLOv8n ONNX inside an isolated temp directory so root
    yolov8n.onnx (384x384) is never overwritten.
    """
    src_pt = Path(pt_path) if pt_path else (ROOT_DIR / "yolov8n.pt")
    target = Path(out_path) if out_path else (MODELS_DIR / "yolov8n_640.onnx")
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    if not src_pt.exists():
        raise FileNotFoundError(f"Source YOLO weights not found: {src_pt}")

    target.parent.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_pt = Path(tmpdir) / src_pt.name
        shutil.copy2(src_pt, tmp_pt)
        yolo = YOLO(str(tmp_pt))
        exported = yolo.export(format="onnx", imgsz=640, opset=17, simplify=False)
        exported_path = Path(exported)
        if not exported_path.exists():
            exported_path = tmp_pt.with_suffix(".onnx")
        shutil.move(str(exported_path), str(target))
    return target
