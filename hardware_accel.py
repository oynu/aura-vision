"""
hardware_accel.py
Unified Hardware Acceleration Manager for Object Tracker & Vision AI Suite.
Detects available execution providers (DirectML, CUDA, OpenVINO, CPU),
optimizes ONNX Runtime sessions, serializes DirectML multi-threaded calls,
and accelerates Ultralytics YOLO models on Windows.
All comments and symbols in English.
"""

import os
import platform
import threading
from pathlib import Path
from typing import List, Optional, Sequence, Any
import numpy as np

import onnxruntime as ort
import torch

_INITIALIZED = False
_BEST_PROVIDERS: List[str] = []
_ACTIVE_BACKEND: str = "CPU"
_ORIG_INFERENCE_SESSION = ort.InferenceSession

# DirectML DirectX 12 command queue lock for multi-threaded safety
_DML_LOCK = threading.RLock()


def get_best_ort_providers() -> List[str]:
    """
    Evaluates available execution providers in priority order:
    1. CUDAExecutionProvider (NVIDIA CUDA)
    2. DmlExecutionProvider (DirectML for NVIDIA & Intel GPUs on Windows)
    3. OpenVINOExecutionProvider (Intel OpenVINO)
    4. CPUExecutionProvider (Fallback)
    """
    global _BEST_PROVIDERS, _ACTIVE_BACKEND
    if _BEST_PROVIDERS:
        return list(_BEST_PROVIDERS)

    available = ort.get_available_providers()
    chosen = []

    if "CUDAExecutionProvider" in available and torch.cuda.is_available():
        chosen.append("CUDAExecutionProvider")
        _ACTIVE_BACKEND = "CUDA (NVIDIA GPU)"
    elif "DmlExecutionProvider" in available:
        chosen.append("DmlExecutionProvider")
        _ACTIVE_BACKEND = "DirectML (GPU Accelerated)"
    elif "OpenVINOExecutionProvider" in available:
        chosen.append("OpenVINOExecutionProvider")
        _ACTIVE_BACKEND = "OpenVINO (Intel Accelerator)"

    chosen.append("CPUExecutionProvider")
    _BEST_PROVIDERS = chosen
    return list(_BEST_PROVIDERS)


def get_active_backend_name() -> str:
    """Returns human-readable name of the active acceleration backend."""
    get_best_ort_providers()
    return _ACTIVE_BACKEND


def create_optimized_session_options() -> ort.SessionOptions:
    """Creates ONNX Runtime SessionOptions with graph optimization and threading."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Tune intra-op threads to avoid saturating all CPU cores
    opts.intra_op_num_threads = min(4, os.cpu_count() or 4)
    opts.inter_op_num_threads = 1
    return opts


def create_inference_session(
    model_path: Any,
    providers: Optional[List[str]] = None,
    options: Optional[ort.SessionOptions] = None
) -> ort.InferenceSession:
    """Creates a thread-safe ONNX Runtime InferenceSession with best available hardware provider."""
    provs = providers or get_best_ort_providers()
    opts = options or create_optimized_session_options()
    model_target = str(model_path) if isinstance(model_path, (str, Path)) else model_path
    sess = _ORIG_INFERENCE_SESSION(model_target, sess_options=opts, providers=provs)

    # Wrap session.run with mutex if running on DirectML to avoid DirectX queue contention
    if "DmlExecutionProvider" in sess.get_providers():
        orig_run = sess.run
        def thread_safe_run(*args, **kwargs):
            with _DML_LOCK:
                return orig_run(*args, **kwargs)
        sess.run = thread_safe_run

    return sess


def patch_ultralytics_onnx_backend():
    """
    Patches Ultralytics ONNXBackend to ensure DirectML hardware acceleration
    is used on Windows systems without double-loading models or crashing across threads.
    """
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True

    try:
        import ultralytics.nn.backends.onnx as onnx_backend
        orig_load = onnx_backend.ONNXBackend.load_model

        def load_model_accelerated(self, weight):
            best_providers = get_best_ort_providers()
            orig_session_cls = ort.InferenceSession

            def scoped_inference_session(w, sess_options=None, providers=None, **kwargs):
                model_str = str(w).lower() if isinstance(w, (str, Path)) else ""
                if "weapon" in model_str:
                    providers = ["CPUExecutionProvider"]
                elif providers is None or list(providers) == ["CPUExecutionProvider"]:
                    providers = best_providers
                if sess_options is None:
                    sess_options = create_optimized_session_options()
                model_target = str(w) if isinstance(w, (str, Path)) else w
                sess = _ORIG_INFERENCE_SESSION(model_target, sess_options=sess_options, providers=providers, **kwargs)

                # DirectML thread synchronization wrapper
                if "DmlExecutionProvider" in sess.get_providers():
                    orig_run = sess.run
                    def thread_safe_run(*r_args, **r_kwargs):
                        with _DML_LOCK:
                            return orig_run(*r_args, **r_kwargs)
                    sess.run = thread_safe_run

                return sess

            try:
                ort.InferenceSession = scoped_inference_session
                orig_load(self, weight)
            finally:
                ort.InferenceSession = orig_session_cls

        onnx_backend.ONNXBackend.load_model = load_model_accelerated
        print(f"[ACCEL] Hardware acceleration active: {get_active_backend_name()}")
    except Exception as e:
        print(f"[ACCEL WARN] Ultralytics ONNXBackend patch skipped: {e}")


# Automatically install accelerator upon import
patch_ultralytics_onnx_backend()
