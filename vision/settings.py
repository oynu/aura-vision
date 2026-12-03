"""
vision/settings.py
Persistent application settings (data/app_settings.json) with per-module configuration,
performance presets, and privacy defaults.
"""

import copy
import json
import threading
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT_DIR / "data" / "app_settings.json"

PRESET_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "performance": {
        "detection_resolution": 384,
        "intervals": {
            "face": 3,
            "body": 4,
            "hand": 2,
            "objects": 4,
            "custom_objects": 6,
        },
    },
    "balanced": {
        "detection_resolution": 384,
        "intervals": {
            "face": 2,
            "body": 2,
            "hand": 1,
            "objects": 2,
            "custom_objects": 3,
        },
    },
    "accuracy": {
        "detection_resolution": 640,
        "intervals": {
            "face": 1,
            "body": 1,
            "hand": 1,
            "objects": 1,
            "custom_objects": 2,
        },
    },
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    "camera": {
        "index": 0,
        "width": 1280,
        "height": 720,
        "fps": 30,
        "mirror": True,
        "aspect_mode": "fit",  # "fit" | "fill"
        "paused": False,
    },
    "performance": {
        "preset": "balanced",  # "performance" | "balanced" | "accuracy"
        "adaptive_scaling": True,
        "use_gpu": True,
        "detection_resolution": 384,  # 384 | 640
    },
    "modules": {
        "face": {
            "enabled": True,
            "interval": 2,
            "confidence": 0.45,
            "show_bbox": True,
            "show_landmarks": True,
            "show_expression": True,
        },
        "body": {
            "enabled": True,
            "interval": 2,
            "confidence": 0.45,
            "show_skeleton": True,
            "show_joints": True,
            "show_lines": True,
            "opacity": 0.85,
            "line_thickness": 2.0,
        },
        "hand": {
            "enabled": True,
            "interval": 1,
            "confidence": 0.50,
            "show_skeleton": True,
            "show_joints": True,
            "show_labels": True,
            "show_pinch_lines": True,
        },
        "objects": {
            "enabled": True,
            "interval": 2,
            "confidence": 0.38,
            "backend": "coco",  # "coco" | "world"
            "show_bbox": True,
            "show_labels": True,
            "show_unknown": True,
        },
        "custom_objects": {
            "enabled": True,
            "interval": 3,
            "confidence": 0.76,
            "min_margin": 0.045,
        },
        "gestures": {
            "enabled": True,
            "default_hold_sec": 0.55,
            "default_cooldown_sec": 1.20,
            "min_confidence": 0.65,
        },
    },
    "ui": {
        "global_overlay_opacity": 0.90,
        "show_overlays": True,
        "inspector_open": True,
        "active_section": "overview",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class AppSettings:
    """Thread-safe persistent configuration store backed by JSON."""

    def __init__(self, path: Path = SETTINGS_PATH):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.data: Dict[str, Any] = copy.deepcopy(DEFAULT_SETTINGS)
        self.load()

    def load(self) -> Dict[str, Any]:
        with self.lock:
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    self.data = _deep_merge(DEFAULT_SETTINGS, raw)
                except Exception as exc:
                    print(f"[SETTINGS WARN] Failed reading {self.path}: {exc}. Using defaults.")
                    self.data = copy.deepcopy(DEFAULT_SETTINGS)
            else:
                self.data = copy.deepcopy(DEFAULT_SETTINGS)
                self.save()
            return copy.deepcopy(self.data)

    def save(self) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            tmp.replace(self.path)

    def reset_defaults(self) -> Dict[str, Any]:
        with self.lock:
            self.data = copy.deepcopy(DEFAULT_SETTINGS)
            self.save()
            return copy.deepcopy(self.data)

    def get(self, *keys: str, default: Any = None) -> Any:
        with self.lock:
            cur: Any = self.data
            for k in keys:
                if not isinstance(cur, dict) or k not in cur:
                    return default
                cur = cur[k]
            return copy.deepcopy(cur) if isinstance(cur, (dict, list)) else cur

    def set(self, *keys_and_value: Any, persist: bool = True) -> None:
        if len(keys_and_value) < 2:
            raise ValueError("Expected at least one key and a value")
        *keys, value = keys_and_value
        with self.lock:
            cur = self.data
            for k in keys[:-1]:
                if k not in cur or not isinstance(cur[k], dict):
                    cur[k] = {}
                cur = cur[k]
            cur[keys[-1]] = value
            if persist:
                self.save()

    def apply_preset(self, preset_name: str, persist: bool = True) -> str:
        key = preset_name.strip().lower()
        if key not in PRESET_DEFINITIONS:
            key = "balanced"
        spec = PRESET_DEFINITIONS[key]
        with self.lock:
            self.data["performance"]["preset"] = key
            self.data["performance"]["detection_resolution"] = spec["detection_resolution"]
            for mod_name, iv in spec["intervals"].items():
                if mod_name in self.data["modules"]:
                    self.data["modules"][mod_name]["interval"] = iv
            if persist:
                self.save()
        return key
