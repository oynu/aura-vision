"""
tools/make_synthetic_clip.py
Builds a deterministic, automatically labelled 60-second evaluation clip from
data that already exists in this project (enrolled face thumbnails and taught
object thumbnails), composited onto a textured background with camera-like
noise, motion, scale/rotation and lighting changes.

This clip lets the performance and evaluation harnesses run without a webcam.
LIMITATIONS (stated in every report): faces/objects come from the same
thumbnails the models were enrolled/taught with, so recognition recall is
optimistic; there are no real hands or bodies, so hands/gestures/actions are
only scored for false positives. Use tools/record_labeled_clip.py for real data.

Usage
  python tools/make_synthetic_clip.py            # -> data/recordings/eval_synthetic_60s.mp4 (+ .labels.json)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

W, H, FPS, DURATION = config.FRAME_WIDTH, config.FRAME_HEIGHT, 30, 60


def make_background(rng):
    bg = np.zeros((H, W, 3), np.float32)
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    bg[..., 0] = 70 + 40 * gx / W
    bg[..., 1] = 80 + 30 * gy / H
    bg[..., 2] = 95 + 20 * (gx + gy) / (W + H)
    for _ in range(14):  # furniture-like blocks
        x, y = rng.integers(0, W - 60), rng.integers(0, H - 60)
        w, h = rng.integers(40, 200), rng.integers(30, 160)
        col = rng.integers(30, 200, 3).astype(np.float32)
        cv2.rectangle(bg, (int(x), int(y)), (int(x + w), int(y + h)), col.tolist(), -1)
    bg = cv2.GaussianBlur(bg, (0, 0), 2.0)
    return bg


def paste(frame, patch, cx, cy, scale=1.0, angle=0.0, gain=1.0):
    ph, pw = patch.shape[:2]
    m = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, scale)
    nw, nh = int(pw * scale * 1.5), int(ph * scale * 1.5)
    m[0, 2] += nw / 2 - pw / 2
    m[1, 2] += nh / 2 - ph / 2
    warped = cv2.warpAffine(patch.astype(np.float32) * gain, m, (nw, nh), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.ones((ph, pw), np.float32), m, (nw, nh), flags=cv2.INTER_LINEAR)
    mask = cv2.GaussianBlur(mask, (0, 0), 1.2)[..., None]
    x0, y0 = int(cx - nw / 2), int(cy - nh / 2)
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(W, x0 + nw), min(H, y0 + nh)
    if x2 <= x1 or y2 <= y1:
        return None
    sx, sy = x1 - x0, y1 - y0
    roi = frame[y1:y2, x1:x2]
    wm = mask[sy:sy + (y2 - y1), sx:sx + (x2 - x1)]
    roi[:] = roi * (1 - wm) + warped[sy:sy + (y2 - y1), sx:sx + (x2 - x1)] * wm
    ys, xs = np.where(wm[..., 0] > 0.5)
    if len(xs) == 0:
        return None
    return [int(x1 + xs.min()), int(y1 + ys.min()), int(x1 + xs.max()), int(y1 + ys.max())]


def main():
    rng = np.random.default_rng(1234)
    out_mp4 = config.RECORDINGS_DIR / "eval_synthetic_60s.mp4"
    out_json = out_mp4.with_suffix(".labels.json")

    people = json.loads((config.FACES_DIR / "people.json").read_text(encoding="utf-8"))
    faces = []
    for pid, p in people.items():
        img = cv2.imread(str(config.FACE_THUMBNAILS_DIR / p["thumbnail"]))
        if img is not None:
            faces.append((p["name"], img))
    taught = json.loads((config.TEACH_DIR / "taught.json").read_text(encoding="utf-8"))
    objs = []
    for name, meta in taught.items():
        img = cv2.imread(str(config.TEACH_DIR / meta["thumb"]))
        if img is not None:
            objs.append((name, img))
    distractors = []
    for p in sorted(config.THUMBNAILS_DIR.glob("*.jpg"))[:40]:
        img = cv2.imread(str(p))
        if img is not None and min(img.shape[:2]) >= 40:
            distractors.append(img)
    distractors = distractors[:6]

    # Segment plan: (start, end, kind, payload)
    plan = [(0, 6, "empty", None)]
    t = 6
    for name, img in faces[:2]:
        plan.append((t, t + 12, "face", (name, img)))
        t += 12
    for name, img in objs[:2]:
        plan.append((t, t + 8, "object", (name, img)))
        t += 8
    plan.append((t, t + 6, "distractors", None))
    t += 6
    plan.append((t, DURATION, "empty_dark", None))

    bg = make_background(rng)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    segments, boxes = [], []
    for (s, e, kind, payload) in plan:
        seg = {"start": float(s), "end": float(e), "kind": kind, "hands_count": 0, "commands": [],
               "weapons": False, "action": "none", "faces": [], "objects": []}
        if kind == "face":
            seg["faces"] = [payload[0]]
        if kind == "object":
            seg["objects"] = [payload[0]]
        segments.append(seg)

    n = FPS * DURATION
    for i in range(n):
        ts = i / FPS
        frame = bg.copy()
        seg = next(p for p in plan if p[0] <= ts < p[1])
        s, e, kind, payload = seg
        u = (ts - s) / max(1e-6, (e - s))
        frame_boxes = []
        if kind == "face":
            name, img = payload
            scale = 150.0 / img.shape[1] * (0.85 + 0.3 * np.sin(2 * np.pi * u))
            b = paste(frame, img, W * (0.35 + 0.3 * u), H * 0.45 + 15 * np.sin(4 * np.pi * u),
                      scale, 8 * np.sin(2 * np.pi * u), 0.85 + 0.25 * np.cos(2 * np.pi * u))
            frame_boxes.append({"type": "face", "label": name, "box": b})
        elif kind == "object":
            name, img = payload
            scale = 2.0 * (0.8 + 0.4 * u)
            b = paste(frame, img, W * (0.3 + 0.4 * u), H * 0.55, scale, 30 * np.sin(2 * np.pi * u),
                      0.7 + 0.5 * u)
            frame_boxes.append({"type": "object", "label": name, "box": b})
        elif kind == "distractors":
            for k, img in enumerate(distractors[:3]):
                idx = (k + int(u * len(distractors))) % max(1, len(distractors))
                paste(frame, distractors[idx], W * (0.2 + 0.3 * k), H * 0.5, 120.0 / distractors[idx].shape[1])
        if kind == "empty_dark":
            frame *= 0.35
        frame += rng.normal(0, 4.0, frame.shape).astype(np.float32)  # sensor noise
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))
        boxes.append(frame_boxes)
    writer.release()

    labels = {
        "clip": out_mp4.name, "fps": FPS, "duration_s": DURATION, "source": "synthetic",
        "transition_ignore_s": 0.5,
        "limitations": [
            "Faces/objects are the enrolment/teaching thumbnails themselves: recognition recall is optimistic.",
            "No real hands or bodies: hands, gestures, commands and actions are scored for false positives only.",
            "Expression is not labelled (no ground truth for thumbnails).",
        ],
        "segments": segments,
        "frame_boxes": boxes,
    }
    out_json.write_text(json.dumps(labels), encoding="utf-8")
    print(f"[OK] Wrote {out_mp4} ({n} frames) and {out_json.name} with {len(segments)} segments.")


if __name__ == "__main__":
    main()
