"""
utils.py
Graphical utilities, HUD overlays, FPS counter, latency stage profiler,
cross-detector deduplication, minimal HUD brackets/cards, debug inspector ('d'),
'Why' explanation panel for attention levels, and interactive modals.
All comments and symbols in English.
"""

from collections import deque
import time
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

import config


class StageProfiler:
    """Lightweight profiler measuring latency per pipeline stage in milliseconds."""

    STAGES = ["capture", "hands", "yolo", "face_det", "face_recog", "pose_action", "attributes", "weapons", "dedup", "drawing"]

    def __init__(self, alpha: float = 0.12):
        self.alpha = alpha
        self.enabled = False
        self.stage_starts: Dict[str, float] = {}
        self.stage_times: Dict[str, float] = {s: 0.0 for s in self.STAGES}
        self.fps = 30.0
        self.last_frame_time = time.time()

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def start(self, stage_name: str):
        if self.enabled:
            self.stage_starts[stage_name] = time.perf_counter()

    def stop(self, stage_name: str):
        if self.enabled and stage_name in self.stage_starts:
            dt = (time.perf_counter() - self.stage_starts[stage_name]) * 1000.0
            prev = self.stage_times.get(stage_name, 0.0)
            self.stage_times[stage_name] = (self.alpha * dt) + ((1.0 - self.alpha) * prev)

    def tick(self) -> float:
        now = time.time()
        delta = now - self.last_frame_time
        self.last_frame_time = now
        if delta > 0.0001:
            inst_fps = 1.0 / delta
            self.fps = (self.alpha * inst_fps) + ((1.0 - self.alpha) * self.fps)
        return self.fps

    def draw_overlay(self, frame: np.ndarray):
        """Renders semi-transparent telemetry breakdown panel."""
        if not self.enabled:
            return

        h, w = frame.shape[:2]
        pw, ph = 270, 260
        px, py = 15, 45

        draw_overlay_rect(frame, px, py, pw, ph, (15, 15, 20), alpha=0.92)
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)

        cv2.putText(frame, "PERFORMANCE PROFILER [F]", (px + 12, py + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)

        total_ms = sum(self.stage_times.values())
        fps_color = config.COLOR_NEON_GREEN if self.fps >= 25 else (
            config.COLOR_NEON_ORANGE if self.fps >= 18 else config.COLOR_NEON_RED
        )
        fps_line = f"Total FPS: {self.fps:.1f}  ({total_ms:.1f} ms)"
        cv2.putText(frame, fps_line, (px + 12, py + 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, fps_color, 1, cv2.LINE_AA)

        cv2.line(frame, (px + 10, py + 50), (px + pw - 10, py + 50), (50, 50, 60), 1)

        labels = [
            ("Capture (Async)", "capture"),
            ("Hands (MediaPipe)", "hands"),
            ("YOLO Tracking", "yolo"),
            ("Face Detection", "face_det"),
            ("Face ArcFace / ReID", "face_recog"),
            ("Pose / Action Engine", "pose_action"),
            ("Attributes & Emotion", "attributes"),
            ("Weapon Detector", "weapons"),
            ("Deduplication", "dedup"),
            ("Rendering / HUD", "drawing")
        ]

        curr_y = py + 68
        for name, key in labels:
            ms = self.stage_times.get(key, 0.0)
            bar_w = int(min(60, ms * 2.5))
            cv2.putText(frame, f"{name}:", (px + 12, curr_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

            ms_text = f"{ms:.1f} ms"
            cv2.putText(frame, ms_text, (px + 165, curr_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)

            if bar_w > 0:
                bar_color = config.COLOR_NEON_GREEN if ms < 8 else (
                    config.COLOR_NEON_ORANGE if ms < 16 else config.COLOR_NEON_RED
                )
                cv2.rectangle(frame, (px + 220, curr_y - 8), (px + 220 + bar_w, curr_y - 2), bar_color, -1)

            curr_y += 18


class FPSCounter:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.prev_time = time.time()
        self.fps = 30.0

    def update(self) -> float:
        now = time.time()
        delta = now - self.prev_time
        self.prev_time = now
        if delta > 0.0001:
            instant_fps = 1.0 / delta
            self.fps = (self.alpha * instant_fps) + ((1.0 - self.alpha) * self.fps)
        return self.fps


# -----------------------------------------------------------------------------
# Zero-Copy Cached RGB Conversion (Avoids Redundant cvtColor across modules)
# -----------------------------------------------------------------------------
_LAST_FRAME_ID: Optional[int] = None
_CACHED_RGB_FRAME: Optional[np.ndarray] = None


def get_cached_rgb(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    Returns a cached RGB conversion of the frame to avoid repeated cv2.cvtColor
    calls across MediaPipe Hands, MediaPipe Pose, FaceLandmarker, and Hair Segmenter.
    Reuses the exact same ndarray during each main loop iteration.
    """
    global _LAST_FRAME_ID, _CACHED_RGB_FRAME
    if frame_bgr is None:
        return None
    curr_id = id(frame_bgr)
    if curr_id == _LAST_FRAME_ID and _CACHED_RGB_FRAME is not None:
        return _CACHED_RGB_FRAME
    _LAST_FRAME_ID = curr_id
    _CACHED_RGB_FRAME = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return _CACHED_RGB_FRAME


def draw_overlay_rect(img: np.ndarray, x: int, y: int, w: int, h: int, color: tuple, alpha: float = 0.6):
    h_img, w_img = img.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)

    if x2 <= x1 or y2 <= y1:
        return

    sub_img = img[y1:y2, x1:x2]
    rect = np.full_like(sub_img, color, dtype=np.uint8)
    cv2.addWeighted(rect, alpha, sub_img, 1.0 - alpha, 0, sub_img)


def draw_badge(img: np.ndarray, *args, **kwargs):
    """
    Robust HUD badge renderer supporting both (img, text, (x, y), ...) and (img, x, y, text, ...).
    """
    if len(args) >= 3 and isinstance(args[0], (int, float, np.integer)) and isinstance(args[1], (int, float, np.integer)):
        # Called as draw_badge(img, x, y, text, [bg_color])
        x, y = int(args[0]), int(args[1])
        text = str(args[2])
        bg_color = args[3] if len(args) > 3 else kwargs.pop("bg_color", config.COLOR_BG_DARK)
    elif len(args) >= 2 and isinstance(args[1], (tuple, list)):
        # Called as draw_badge(img, text, (x, y), [bg_color])
        text = str(args[0])
        x, y = int(args[1][0]), int(args[1][1])
        bg_color = args[2] if len(args) > 2 else kwargs.pop("bg_color", config.COLOR_BG_DARK)
    elif len(args) >= 1:
        text = str(args[0])
        pos = kwargs.pop("pos", (20, 40))
        x, y = int(pos[0]), int(pos[1])
        bg_color = kwargs.pop("bg_color", config.COLOR_BG_DARK)
    else:
        text = kwargs.pop("text", "")
        pos = kwargs.pop("pos", (20, 40))
        x, y = int(pos[0]), int(pos[1])
        bg_color = kwargs.pop("bg_color", config.COLOR_BG_DARK)

    text_color = kwargs.pop("text_color", (255, 255, 255))
    font_scale = kwargs.pop("font_scale", 0.5)
    thickness = kwargs.pop("thickness", 1)
    padding = kwargs.pop("padding", 5)

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    bx1 = x
    by1 = y - th - padding
    bw = tw + padding * 2
    bh = th + baseline + padding * 2

    draw_overlay_rect(img, bx1, by1, bw, bh, bg_color, alpha=0.85)
    cv2.rectangle(img, (bx1, by1), (bx1 + bw, by1 + bh), bg_color, 1, cv2.LINE_AA)
    cv2.putText(img, text, (bx1 + padding, by1 + th + padding),
                font, font_scale, text_color, thickness, cv2.LINE_AA)
    return bx1 + bw, by1 + bh


def draw_fancy_box(img: np.ndarray, x: int, y: int, w: int, h: int,
                   color: tuple, label: str = "", is_starred: bool = False,
                   sub_label: str = None, corner_len: int = 14, thickness: int = 2):
    x2, y2 = x + w, y + h

    cv2.rectangle(img, (x, y), (x2, y2), color, 1, cv2.LINE_AA)
    cl = min(corner_len, max(4, w // 3), max(4, h // 3))

    cv2.line(img, (x, y), (x + cl, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y), (x, y + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y), (x2 - cl, y), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y), (x2, y + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y2), (x + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x, y2), (x, y2 - cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX

    if label:
        display_label = f"* {label}" if is_starred else label
        font_scale = 0.5
        (tw, th), _ = cv2.getTextSize(display_label, font, font_scale, 1)

        tag_y1 = max(0, y - th - 8)
        tag_x1 = max(0, x)
        tag_w = tw + 10
        tag_h = th + 8

        draw_overlay_rect(img, tag_x1, tag_y1, tag_w, tag_h, color, alpha=0.88)
        text_color = (15, 15, 20) if sum(color) > 380 else (255, 255, 255)
        cv2.putText(img, display_label, (tag_x1 + 5, tag_y1 + th + 3),
                    font, font_scale, text_color, 1, cv2.LINE_AA)

    if sub_label:
        font_scale_sub = 0.42
        (stw, sth), _ = cv2.getTextSize(sub_label, font, font_scale_sub, 1)
        sub_y1 = min(img.shape[0] - sth - 6, y2 + 4)
        sub_x1 = max(0, x)
        draw_overlay_rect(img, sub_x1, sub_y1, stw + 8, sth + 6, (20, 20, 25), alpha=0.85)
        cv2.putText(img, sub_label, (sub_x1 + 4, sub_y1 + sth + 2),
                    font, font_scale_sub, config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)


def draw_minimal_brackets(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                          color: tuple, thickness: int = 2, bracket_len: int = 14):
    w = x2 - x1
    h = y2 - y1
    cl = min(bracket_len, max(4, w // 4), max(4, h // 4))

    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness, cv2.LINE_AA)


def draw_clean_entity_card(
    img: np.ndarray,
    x: int,
    y: int,
    title: str,
    subtitle: str = None,
    color: tuple = (50, 230, 50),
    is_starred: bool = False
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.44

    title_text = f"* {title}" if is_starred else title
    (tw, th), _ = cv2.getTextSize(title_text, font, font_scale, 1)

    card_w = tw + 12
    card_h = th + 8

    sub_lines = subtitle.split(" • ") if subtitle else []
    sub_sizes = [(cv2.getTextSize(line, font, 0.38, 1)[0]) for line in sub_lines]
    for (sw, sh) in sub_sizes:
        card_w = max(card_w, sw + 14)
        card_h += sh + 5

    h_img, w_img = img.shape[:2]
    cx = max(4, min(w_img - card_w - 4, x))
    cy = max(38, y - card_h - 4)

    draw_overlay_rect(img, cx, cy, card_w, card_h, (10, 14, 20), alpha=0.92)
    cv2.rectangle(img, (cx, cy), (cx + card_w, cy + card_h), (50, 60, 75), 1, cv2.LINE_AA)
    # Left accent indicator
    cv2.rectangle(img, (cx, cy), (cx + 3, cy + card_h), color, -1)

    cv2.putText(img, title_text, (cx + 8, cy + th + 4),
                font, font_scale, color, 1, cv2.LINE_AA)

    curr_line_y = cy + th + 10
    for line in sub_lines:
        cv2.putText(img, line, (cx + 8, curr_line_y + 8),
                    font, 0.38, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        curr_line_y += 15


def draw_face_debug_card(img: np.ndarray, x1: int, y2: int, debug_info: dict):
    if not debug_info:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    cand = debug_info.get("candidate", "None")
    sim = debug_info.get("similarity", 0.0)
    thresh = debug_info.get("threshold", config.FACE_CONFIDENCE_THRESHOLD)
    margin = debug_info.get("margin", 0.0)
    quality = debug_info.get("quality", 0.0)

    lines = [
        f"Match: {cand}",
        f"Sim: {sim:.2f} (Thresh: {thresh:.2f})",
        f"Margin: +{margin:.2f} | Qual Q: {quality:.2f}"
    ]

    card_w = 210
    card_h = len(lines) * 16 + 8
    h_img, w_img = img.shape[:2]
    cx = max(4, min(w_img - card_w - 4, x1))
    cy = min(h_img - card_h - 4, y2 + 6)

    draw_overlay_rect(img, cx, cy, card_w, card_h, (10, 10, 15), alpha=0.92)
    cv2.rectangle(img, (cx, cy), (cx + card_w, cy + card_h), config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)

    curr_y = cy + 14
    for line in lines:
        cv2.putText(img, line, (cx + 6, curr_y), font, 0.34, config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)
        curr_y += 16


def draw_gesture_debug_overlay(img: np.ndarray, debug_info: dict):
    """
    Renders live hand gesture telemetry and debug overlay (toggle 'd' or active gesture debug).
    Shows:
    - Live pinch distances (normalized by hand scale) for each finger pair with color dots
    - Target finger margin over runner-up
    - Fist score and fist state machine status
    - Per-finger pinch state (IDLE, TAP_1, RELEASED, STATIC_HOLD)
    - Static hold inhibition indicators (OK sign, Middle finger)
    - Last triggered command and notification
    """
    if not debug_info:
        return

    h, w = img.shape[:2]
    pw, ph = 310, 215
    px = max(10, w - pw - 15)
    py = max(45, h - ph - 25)

    draw_overlay_rect(img, px, py, pw, ph, (10, 12, 18), alpha=0.92)
    cv2.rectangle(img, (px, py), (px + pw, py + ph), config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Header
    enabled = debug_info.get("enabled", False)
    st_label = "ENABLED" if enabled else "DISABLED"
    st_color = config.COLOR_NEON_GREEN if enabled else config.COLOR_TEXT_MUTED
    cv2.putText(img, "GESTURE TELEMETRY [D/G]", (px + 10, py + 18), font, 0.42, config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)
    cv2.putText(img, st_label, (px + pw - 75, py + 18), font, 0.36, st_color, 1, cv2.LINE_AA)
    cv2.line(img, (px + 8, py + 24), (px + pw - 8, py + 24), (50, 50, 60), 1)

    # Fist Telemetry
    fist_score = debug_info.get("fist_score", 0.0)
    fist_state = debug_info.get("fist_state", "IDLE")
    f_col = config.COLOR_NEON_GREEN if fist_state.startswith("FIST") else (
        config.COLOR_NEON_ORANGE if fist_state == "RELEASED" else config.COLOR_TEXT_WHITE
    )
    cv2.putText(img, f"Fist Score: {fist_score:.2f} | State: {fist_state}", (px + 10, py + 40),
                font, 0.35, f_col, 1, cv2.LINE_AA)

    # Mini fist score bar
    bar_x = px + 10
    bar_y = py + 46
    bar_w = 290
    bar_h = 4
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 50), -1)
    fill_w = int(bar_w * min(1.0, max(0.0, fist_score)))
    cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), config.COLOR_NEON_GREEN if fist_score >= 0.8 else config.COLOR_NEON_CYAN, -1)

    # Normalized Pinch Distances
    norm_dists = debug_info.get("norm_distances", {})
    finger_states = debug_info.get("finger_states", {})
    closest_finger = debug_info.get("closest_finger", "none")
    closest_margin = debug_info.get("closest_margin", 0.0)
    th_close = debug_info.get("thresh_close", 0.30)
    th_open = debug_info.get("thresh_open", 0.42)

    finger_meta = [
        ("yellow", "Index", (0, 255, 255)),
        ("green",  "Middle", (0, 255, 0)),
        ("blue",   "Ring", (255, 0, 0)),
        ("purple", "Pinky", (255, 0, 255))
    ]

    curr_y = py + 68
    for fname, flabel, fcolor in finger_meta:
        d = norm_dists.get(fname, 1.0)
        st = finger_states.get(fname, "IDLE")
        is_closest = (fname == closest_finger)

        # Draw finger dot
        cv2.circle(img, (px + 16, curr_y - 4), 4, fcolor, -1, cv2.LINE_AA)

        # Status text
        st_color = config.COLOR_NEON_GREEN if st in ("TAP_1", "RELEASED") else (
            config.COLOR_NEON_RED if st == "STATIC_HOLD" else config.COLOR_TEXT_MUTED
        )
        tag = f"*{flabel}" if is_closest and d < th_close else flabel
        txt = f"{tag[:7]:<7} d={d:.2f} ({st[:6]})"
        cv2.putText(img, txt, (px + 26, curr_y), font, 0.33, st_color, 1, cv2.LINE_AA)

        # Distance progress bar
        mini_bx = px + 185
        mini_bw = 110
        cv2.rectangle(img, (mini_bx, curr_y - 6), (mini_bx + mini_bw, curr_y - 1), (40, 40, 50), -1)
        # Threshold markers at th_close and th_open
        mark_c = int(mini_bw * min(1.0, th_close / 1.0))
        mark_o = int(mini_bw * min(1.0, th_open / 1.0))
        cv2.line(img, (mini_bx + mark_c, curr_y - 8), (mini_bx + mark_c, curr_y + 1), (0, 255, 255), 1)
        cv2.line(img, (mini_bx + mark_o, curr_y - 8), (mini_bx + mark_o, curr_y + 1), (180, 180, 180), 1)

        d_fill = int(mini_bw * min(1.0, max(0.0, d / 1.0)))
        bar_fill_col = (50, 230, 50) if d < th_close else ((255, 200, 0) if d < th_open else (120, 120, 140))
        cv2.rectangle(img, (mini_bx, curr_y - 6), (mini_bx + d_fill, curr_y - 1), bar_fill_col, -1)

        curr_y += 18

    # Margin info & inhibitors
    cv2.line(img, (px + 8, curr_y - 4), (px + pw - 8, curr_y - 4), (50, 50, 60), 1)
    is_ok = debug_info.get("is_ok_sign", False)
    is_mid = debug_info.get("is_middle_finger_gesture", False)

    if is_ok:
        inhibit_txt = "OK Sign: STATIC (Pinches Inhibited)"
    elif is_mid:
        inhibit_txt = "Middle Finger: INHIBITED"
    else:
        inhibit_txt = f"Closest: {closest_finger} (margin: +{closest_margin:.2f})"

    inh_color = config.COLOR_NEON_ORANGE if (is_ok or is_mid) else config.COLOR_TEXT_MUTED
    cv2.putText(img, inhibit_txt, (px + 10, curr_y + 10), font, 0.32, inh_color, 1, cv2.LINE_AA)

    # Last command
    last_act = debug_info.get("last_action_name", "")
    last_msg = debug_info.get("last_action_msg", "")
    last_time = debug_info.get("last_action_time", 0.0)
    elapsed = time.time() - last_time if last_time > 0 else 999.0

    if last_act and elapsed < 5.0:
        cmd_str = f"Triggered: {last_act} ({elapsed:.1f}s ago)"
        cv2.putText(img, cmd_str[:38], (px + 10, curr_y + 26), font, 0.33, config.COLOR_NEON_GREEN, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "Triggered: None", (px + 10, curr_y + 26), font, 0.33, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)


def draw_actions_debug_overlay(img: np.ndarray, actions_debug_list):
    """Renders debug overlay (key 'd') for rule-based actions showing scores, thresholds, and state."""
    if not actions_debug_list:
        return

    if isinstance(actions_debug_list, dict):
        actions_debug_list = list(actions_debug_list.values())

    font = cv2.FONT_HERSHEY_SIMPLEX
    pw, ph = 310, len(actions_debug_list) * 20 + 36
    px, py = 15, 80

    draw_overlay_rect(img, px, py, pw, ph, (10, 10, 15), alpha=0.92)
    cv2.rectangle(img, (px, py), (px + pw, py + ph), config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)

    cv2.putText(img, "ACTIONS DEBUG & HYSTERESIS [D]", (px + 10, py + 18),
                font, 0.42, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)
    cv2.line(img, (px + 8, py + 24), (px + pw - 8, py + 24), (50, 50, 60), 1)

    curr_y = py + 40
    for act in actions_debug_list:
        name = act.get("name", "")
        raw = act.get("raw", 0.0)
        smooth = act.get("smoothed", 0.0)
        state = act.get("state", "IDLE")
        enter_th = act.get("enter_th", 0.6)

        st_col = config.COLOR_NEON_GREEN if state == "CONFIRMED" else (
            config.COLOR_NEON_YELLOW if state == "CANDIDATE" else config.COLOR_TEXT_MUTED
        )

        txt = f"{name[:12]}: raw={raw:.2f} sm={smooth:.2f} th={enter_th:.2f} [{state[:4]}]"
        cv2.putText(img, txt, (px + 10, curr_y), font, 0.33, st_col, 1, cv2.LINE_AA)
        curr_y += 20


class DiagnosticsTracker:
    """
    Centralized health and telemetry tracker for all system modules (Step 0).
    Tracks running state, latency, output counts, details, and recent exceptions.
    """

    def __init__(self):
        self.enabled = False  # Toggle with 'd'
        self.modules: Dict[str, dict] = {
            "capture": {"name": "Capture / Stream", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Active", "last_error": None},
            "hands": {"name": "MediaPipe Hands", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "objects": {"name": "YOLO / Taught Objs", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "faces": {"name": "InsightFace ArcFace", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "attributes": {"name": "Face Attributes", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "expressions": {"name": "Facial Expressions", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "pose_actions": {"name": "Pose & Actions", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "posture_alert": {"name": "Posture & Alert Level", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "weapons": {"name": "Weapon Detection", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "gestures": {"name": "Gesture Commands", "running": True, "latency_ms": 0.0, "outputs": 0, "details": "Ready", "last_error": None},
            "recorder": {"name": "Session Recorder", "running": False, "latency_ms": 0.0, "outputs": 0, "details": "Idle", "last_error": None},
        }

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def update(
        self,
        module_id: str,
        running: bool = True,
        latency_ms: float = 0.0,
        outputs: int = 0,
        details: str = "",
        last_error: Optional[str] = None
    ):
        """Updates diagnostic state for a specific module."""
        if module_id in self.modules:
            self.modules[module_id]["running"] = running
            self.modules[module_id]["latency_ms"] = latency_ms
            self.modules[module_id]["outputs"] = outputs
            if details:
                self.modules[module_id]["details"] = details
            if last_error is not None:
                self.modules[module_id]["last_error"] = last_error

    def record_error(self, module_id: str, error_msg: str):
        """Records an exception for a module and prints it in English."""
        if module_id in self.modules:
            self.modules[module_id]["last_error"] = error_msg
            print(f"[DIAGNOSTICS ERROR] [{self.modules[module_id]['name']}]: {error_msg}")


def draw_diagnostics_panel(img: np.ndarray, tracker: DiagnosticsTracker, actions_debug_list: Optional[list] = None):
    """
    Renders comprehensive diagnostics panel (key 'd').
    Shows running state, latency, outputs count, and last exception for all modules.
    """
    if not tracker.enabled:
        return

    h, w = img.shape[:2]
    pw, ph = 580, 310
    px, py = 15, 60

    draw_overlay_rect(img, px, py, pw, ph, (12, 14, 20), alpha=0.94)
    cv2.rectangle(img, (px, py), (px + pw, py + ph), config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Header
    cv2.putText(img, "SYSTEM DIAGNOSTICS & TELEMETRY [D]", (px + 12, py + 22),
                font, 0.48, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)
    cv2.line(img, (px + 10, py + 28), (px + pw - 10, py + 28), (60, 65, 80), 1)

    # Column titles
    col_y = py + 42
    cv2.putText(img, "MODULE", (px + 12, col_y), font, 0.34, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, "STATUS", (px + 160, col_y), font, 0.34, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, "LATENCY", (px + 230, col_y), font, 0.34, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, "OUT", (px + 300, col_y), font, 0.34, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, "DETAILS / ERROR", (px + 345, col_y), font, 0.34, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.line(img, (px + 10, col_y + 6), (px + pw - 10, col_y + 6), (40, 45, 55), 1)

    curr_y = col_y + 22
    for mod_id, data in tracker.modules.items():
        name = data["name"]
        running = data["running"]
        latency = data["latency_ms"]
        outs = data["outputs"]
        details = data.get("details", "")
        err = data.get("last_error")

        st_text = "RUNNING" if running else "OFF"
        st_color = config.COLOR_NEON_GREEN if running else config.COLOR_TEXT_MUTED
        if err:
            st_text = "ERROR"
            st_color = config.COLOR_NEON_RED

        # Name
        cv2.putText(img, name[:20], (px + 12, curr_y), font, 0.35, config.COLOR_TEXT_LIGHT, 1, cv2.LINE_AA)
        # Status
        cv2.putText(img, st_text, (px + 160, curr_y), font, 0.33, st_color, 1, cv2.LINE_AA)
        # Latency
        lat_text = f"{latency:.1f}ms" if running and latency > 0.0 else "-"
        cv2.putText(img, lat_text, (px + 230, curr_y), font, 0.33, config.COLOR_TEXT_LIGHT, 1, cv2.LINE_AA)
        # Outputs
        out_text = str(outs) if running else "-"
        cv2.putText(img, out_text, (px + 305, curr_y), font, 0.33, config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)
        # Details or Error
        if err:
            det_text = f"ERR: {err[:28]}"
            det_color = config.COLOR_NEON_RED
        else:
            det_text = details[:30]
            det_color = config.COLOR_TEXT_MUTED
        cv2.putText(img, det_text, (px + 345, curr_y), font, 0.32, det_color, 1, cv2.LINE_AA)

        curr_y += 22

    # Draw small actions hysteresis overlay if present
    if actions_debug_list:
        sub_px = px + pw + 10
        if sub_px + 280 <= w - 10:
            draw_actions_debug_overlay(img, actions_debug_list)


def draw_why_panel(img: np.ndarray, attention_dict: dict):
    """
    Renders 'Why' explanation panel for Attention Level (Requirement 6).
    Lists contributing signals, weights, and explicit security disclaimer.
    """
    if not attention_dict:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    level = attention_dict.get("attention_level", "None")
    breakdown = attention_dict.get("why_breakdown", [])
    disclaimer = attention_dict.get("disclaimer", "")

    pw, ph = 320, max(140, len(breakdown) * 26 + 110)
    h_img, w_img = img.shape[:2]
    px = w_img - pw - 15
    py = 80

    draw_overlay_rect(img, px, py, pw, ph, (15, 15, 20), alpha=0.94)

    lvl_color = config.COLOR_NEON_RED if level == "High" else (
        config.COLOR_NEON_YELLOW if level == "Low" else config.COLOR_NEON_GREEN
    )
    cv2.rectangle(img, (px, py), (px + pw, py + ph), lvl_color, 1, cv2.LINE_AA)

    cv2.putText(img, f"ATTENTION LEVEL: {level.upper()}", (px + 12, py + 22),
                font, 0.48, lvl_color, 2, cv2.LINE_AA)
    cv2.line(img, (px + 10, py + 30), (px + pw - 10, py + 30), (60, 60, 70), 1)

    cv2.putText(img, "Contributing Factor Breakdown (Why):", (px + 12, py + 48),
                font, 0.36, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    curr_y = py + 68
    if not breakdown:
        cv2.putText(img, "No elevated posture or object signals.", (px + 12, curr_y),
                    font, 0.34, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
        curr_y += 24
    else:
        for item in breakdown:
            sig = item.get("signal", "")
            wt = item.get("weight", 0.0)
            desc = item.get("description", "")
            cv2.putText(img, f"+{wt:.2f} | {sig}", (px + 12, curr_y),
                        font, 0.36, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)
            cv2.putText(img, f"   {desc[:40]}", (px + 12, curr_y + 14),
                        font, 0.30, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
            curr_y += 26

    # Bottom disclaimer text
    cv2.line(img, (px + 10, py + ph - 30), (px + pw - 10, py + ph - 30), (50, 50, 60), 1)
    cv2.putText(img, "DISCLAIMER: Heuristic tags only.", (px + 12, py + ph - 18),
                font, 0.30, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(img, "Not validated for security decisions.", (px + 12, py + ph - 6),
                font, 0.28, (140, 140, 140), 1, cv2.LINE_AA)


def smooth_box_ema(prev_box: list, new_box: list, alpha: float = config.EMA_BOX_ALPHA) -> list:
    if prev_box is None:
        return [float(v) for v in new_box]
    return [
        float(alpha * new_box[i] + (1.0 - alpha) * prev_box[i])
        for i in range(4)
    ]


def deduplicate_cross_detectors(
    yolo_tracks: dict,
    face_items: list,
    class_filter: list = None
) -> list:
    entities = []
    class_filter = class_filter or []
    matched_yolo_person_tids = set()

    for f in face_items:
        fbx = f["bbox"]
        fcx = (fbx[0] + fbx[2]) / 2.0
        fcy = (fbx[1] + fbx[3]) / 2.0

        parent_person_tid = None
        for ytid, ydata in yolo_tracks.items():
            if ydata.get("cls_name") == "person":
                yx1, yy1, yw, yh = ydata["box"]
                yx2, yy2 = yx1 + yw, yy1 + yh
                if yx1 <= fcx <= yx2 and yy1 <= fcy <= yy2:
                    parent_person_tid = ytid
                    matched_yolo_person_tids.add(ytid)
                    break

        entities.append({
            "type": "face",
            "bbox": fbx,
            "track": f["track"],
            "face_obj": f["face_obj"],
            "quality": f["quality"],
            "debug_info": f.get("debug_info", {}),
            "parent_person_tid": parent_person_tid,
            "is_enrolling": f.get("is_enrolling", False)
        })

    for ytid, ydata in yolo_tracks.items():
        cls_name = ydata.get("cls_name", "obj")
        if class_filter and cls_name not in class_filter:
            continue

        if cls_name == "person" and ytid in matched_yolo_person_tids:
            continue

        yx1, yy1, yw, yh = ydata["box"]
        yx2, yy2 = yx1 + yw, yy1 + yh

        entities.append({
            "type": "object",
            "bbox": [yx1, yy1, yx2, yy2],
            "track_id": ytid,
            "cls_name": cls_name,
            "conf": ydata.get("conf", 0.0),
            "display_name": ydata.get("display_name", cls_name),
            "is_known": ydata.get("is_known", False),
            "is_taught": ydata.get("is_taught", False),
            "is_weapon": ydata.get("is_weapon", False),
            "taught_sim": ydata.get("taught_sim", 0.0)
        })

    return entities


def draw_hud_header(
    frame: np.ndarray,
    mode_name: str,
    fps: float,
    hands_enabled: bool,
    gestures_enabled: bool = False,
    attributes_enabled: bool = False,
    expressions_enabled: bool = False,
    actions_enabled: bool = False,
    posture_enabled: bool = False,
    profiler_enabled: bool = False,
    debug_enabled: bool = False,
    yolo_mode: str = "world",
    is_recording: bool = False,
    extra_status: str = None,
    governor_mode: str = None
):
    h, w = frame.shape[:2]
    header_h = 36

    draw_overlay_rect(frame, 0, 0, w, header_h, config.COLOR_BG_DARK, alpha=0.88)
    cv2.line(frame, (0, header_h), (w, header_h), (50, 50, 60), 1, cv2.LINE_AA)

    mode_color = config.COLOR_NEON_CYAN if "MODE 1" in mode_name.upper() else config.COLOR_NEON_GREEN
    cv2.circle(frame, (16, header_h // 2), 4, mode_color, -1, cv2.LINE_AA)
    hud_title = f"VISION INTELLIGENCE // {mode_name}"
    cv2.putText(frame, hud_title, (28, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    if is_recording:
        # Red recording indicator
        cv2.circle(frame, (185, 23 - 4), 4, config.COLOR_NEON_RED, -1, cv2.LINE_AA)
        cv2.putText(frame, "REC", (194, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    config.COLOR_NEON_RED, 1, cv2.LINE_AA)

    offset_lead = 240 if is_recording else 185
    if "MODE 2" in mode_name.upper():
        m_txt = f"[{yolo_mode.upper()}]"
        cv2.putText(frame, m_txt, (offset_lead, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                    config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
        offset_lead += 65

    if governor_mode:
        gov_txt = f"[{governor_mode}]"
        cv2.putText(frame, gov_txt, (offset_lead, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
        offset_lead += int(len(gov_txt) * 7.5) + 6

    if extra_status:
        cv2.putText(frame, f"| {extra_status}", (offset_lead, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    toggles = [
        ("PROF [F]", profiler_enabled),
        ("GEST [G]", gestures_enabled),
        ("ACT [B]", actions_enabled),
        ("POSTURE [S]", posture_enabled),
        ("EXPR [E]", expressions_enabled),
        ("ATTR [A]", attributes_enabled),
        ("HANDS [H]", hands_enabled),
        ("DBG [D]", debug_enabled)
    ]

    offset_x = w - 65
    fps_color = config.COLOR_NEON_GREEN if fps >= 25 else (
        config.COLOR_NEON_ORANGE if fps >= 18 else config.COLOR_NEON_RED
    )
    cv2.putText(frame, f"{fps:.0f} FPS", (offset_x, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                fps_color, 1, cv2.LINE_AA)

    curr_rx = offset_x - 12
    for name, is_on in toggles:
        col = config.COLOR_TEXT_WHITE if is_on else config.COLOR_TEXT_MUTED
        txt = f"{name}: {'ON' if is_on else 'OFF'}"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        curr_rx -= (tw + 10)
        if curr_rx < 250:
            break
        cv2.putText(frame, txt, (curr_rx, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)


def draw_hud_footer(frame: np.ndarray, active_mode: int):
    h, w = frame.shape[:2]
    footer_h = 30
    y_start = h - footer_h

    draw_overlay_rect(frame, 0, y_start, w, footer_h, config.COLOR_BG_DARK, alpha=0.88)
    cv2.line(frame, (0, y_start), (w, y_start), (50, 50, 60), 1, cv2.LINE_AA)

    shortcuts = [
        ("1", "Manual"),
        ("2", "AI Suite"),
        ("w", "YOLO World/COCO"),
        ("t", "Teach"),
        ("c", "Calib Neutral"),
        ("s", "Posture/Why"),
        ("d", "Diag/Dbg"),
        ("v", "Record"),
        ("n", "Name"),
        ("p", "Enroll Face"),
        ("?", "Help"),
        ("q", "Quit")
    ]

    curr_x = 10
    for key, desc in shortcuts:
        k_text = f"[{key}]"
        cv2.putText(frame, k_text, (curr_x, y_start + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        tw_k, _ = cv2.getTextSize(k_text, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0]
        curr_x += tw_k + 3

        cv2.putText(frame, desc, (curr_x, y_start + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
        tw_d, _ = cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)[0]
        curr_x += tw_d + 12


def draw_side_panel(
    frame: np.ndarray,
    remembered_objects: list,
    visible_obj_ids: set,
    registered_people: list = None,
    visible_people_ids: set = None,
    panel_width: int = 240
):
    h, w = frame.shape[:2]
    panel_x = w - panel_width
    panel_y = 36
    panel_h = h - 36 - 30

    draw_overlay_rect(frame, panel_x, panel_y, panel_width, panel_h,
                      config.COLOR_PANEL_BG, alpha=0.90)
    cv2.line(frame, (panel_x, panel_y), (panel_x, panel_y + panel_h),
             (60, 60, 70), 1, cv2.LINE_AA)

    registered_people = registered_people or []
    visible_people_ids = visible_people_ids or set()

    cv2.putText(frame, "REGISTERED PEOPLE", (panel_x + 12, panel_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, config.COLOR_NEON_GREEN, 1, cv2.LINE_AA)

    curr_y = panel_y + 34
    if not registered_people:
        cv2.putText(frame, "Press 'p' or click face to enroll", (panel_x + 14, curr_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
        curr_y += 22
    else:
        for p in registered_people[:3]:
            pid = p.get("id")
            name = p.get("name", "Person")
            country = p.get("country", "")
            is_vis = pid in visible_people_ids

            dot_color = config.COLOR_NEON_GREEN if is_vis else (90, 90, 100)
            cv2.circle(frame, (panel_x + 18, curr_y + 6), 4, dot_color, -1, cv2.LINE_AA)

            p_label = f"{name} ({country})" if country else name
            p_color = config.COLOR_TEXT_WHITE if not is_vis else config.COLOR_NEON_GREEN
            cv2.putText(frame, p_label[:18], (panel_x + 28, curr_y + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.39, p_color, 1, cv2.LINE_AA)
            curr_y += 18

    curr_y += 6
    cv2.line(frame, (panel_x + 10, curr_y), (panel_x + panel_width - 10, curr_y), (50, 50, 60), 1)
    curr_y += 16

    cv2.putText(frame, "OBJECT MEMORY", (panel_x + 12, curr_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)
    curr_y += 14

    if not remembered_objects:
        cv2.putText(frame, "No saved objects", (panel_x + 14, curr_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)
        return

    max_items = max(1, (panel_y + panel_h - curr_y - 15) // 24)
    sorted_objs = sorted(
        remembered_objects,
        key=lambda o: (o.get("id") not in visible_obj_ids, o.get("custom_name", ""))
    )

    for obj in sorted_objs[:max_items]:
        obj_id = obj.get("id")
        name = obj.get("custom_name") or obj.get("yolo_class", "object")
        is_visible = obj_id in visible_obj_ids

        dot_color = config.COLOR_NEON_GREEN if is_visible else (80, 80, 90)
        cv2.circle(frame, (panel_x + 18, curr_y + 8), 4, dot_color, -1, cv2.LINE_AA)

        name_color = config.COLOR_TEXT_WHITE if not is_visible else config.COLOR_NEON_GREEN
        cv2.putText(frame, name[:17], (panel_x + 28, curr_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39, name_color, 1, cv2.LINE_AA)
        curr_y += 22


def draw_person_enroll_modal(
    frame: np.ndarray,
    fields: list,
    active_field_idx: int,
    samples_count: int = 0,
    samples_target: int = 16,
    guidance_text: str = ""
):
    h, w = frame.shape[:2]
    modal_w, modal_h = 490, 240
    mx = (w - modal_w) // 2
    my = (h - modal_h) // 2

    draw_overlay_rect(frame, mx, my, modal_w, modal_h, (15, 15, 22), alpha=0.95)
    cv2.rectangle(frame, (mx, my), (mx + modal_w, my + modal_h),
                  config.COLOR_NEON_GREEN, 2, cv2.LINE_AA)

    cv2.putText(frame, "FACE ENROLLMENT (ARCFACE BUFFALO_L)", (mx + 20, my + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, config.COLOR_NEON_GREEN, 2, cv2.LINE_AA)

    field_y = my + 50
    for i, (label, val) in enumerate(fields):
        is_active = (i == active_field_idx)
        border_col = config.COLOR_NEON_YELLOW if is_active else (70, 70, 80)
        bg_col = (45, 45, 55) if is_active else (30, 30, 35)

        cv2.putText(frame, f"{label}:", (mx + 20, field_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

        box_x = mx + 95
        box_w = modal_w - 115
        cv2.rectangle(frame, (box_x, field_y), (box_x + box_w, field_y + 24), bg_col, -1)
        cv2.rectangle(frame, (box_x, field_y), (box_x + box_w, field_y + 24), border_col, 1)

        cursor = ("_" if int(time.time() * 2) % 2 == 0 else "") if is_active else ""
        cv2.putText(frame, val + cursor, (box_x + 8, field_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        field_y += 32

    field_y += 6
    pct = min(1.0, samples_count / max(1, samples_target))
    prog_w = modal_w - 40

    guidance_banner = f"Pose Guidance: {guidance_text}" if guidance_text else f"Capturing: {samples_count}/{samples_target} samples"
    cv2.putText(frame, guidance_banner,
                (mx + 20, field_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)
    field_y += 8
    cv2.rectangle(frame, (mx + 20, field_y), (mx + 20 + prog_w, field_y + 8), (40, 40, 50), -1)
    if pct > 0:
        cv2.rectangle(frame, (mx + 20, field_y), (mx + 20 + int(prog_w * pct), field_y + 8),
                      config.COLOR_NEON_GREEN, -1)

    cv2.putText(frame, "TAB: Next field | ENTER: Confirm | ESC: Cancel",
                (mx + 20, my + modal_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                config.COLOR_TEXT_MUTED, 1, cv2.LINE_AA)


def draw_gesture_help_modal(frame: np.ndarray, commands_dict: dict):
    h, w = frame.shape[:2]
    modal_w, modal_h = 560, 350
    mx = (w - modal_w) // 2
    my = (h - modal_h) // 2

    # Obsidian Gotham card styling
    draw_overlay_rect(frame, mx, my, modal_w, modal_h, (12, 14, 20), alpha=0.96)
    draw_minimal_brackets(frame, mx, my, mx + modal_w, my + modal_h, config.COLOR_NEON_CYAN, thickness=2, bracket_len=18)
    cv2.rectangle(frame, (mx, my), (mx + modal_w, my + modal_h), (50, 55, 70), 1, cv2.LINE_AA)

    # Accent top banner
    cv2.rectangle(frame, (mx, my), (mx + modal_w, my + 30), (25, 30, 45), -1)
    cv2.putText(frame, "// HAND GESTURE COMMANDS & ACTIONS", (mx + 16, my + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)

    cv2.putText(frame, "Execute quick double-tap pinch (open-close-open-close) or double-fist:",
                (mx + 20, my + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    cv2.line(frame, (mx + 20, my + 60), (mx + modal_w - 20, my + 60), (50, 55, 65), 1)

    finger_dot_colors = {
        "yellow": (0, 255, 255),   # Index (Yellow)
        "green": (0, 255, 0),      # Middle (Green)
        "blue": (255, 0, 0),       # Ring (Blue)
        "purple": (255, 0, 255)    # Pinky (Purple)
    }

    item_y = my + 88
    for gesture_key, info in commands_dict.items():
        desc = info.get("description", "")
        icon = info.get("icon", "")

        if "fist" in gesture_key:
            # Fist icon with red badge
            cv2.rectangle(frame, (mx + 24, item_y - 14), (mx + 90, item_y + 8), (40, 20, 20), -1)
            cv2.rectangle(frame, (mx + 24, item_y - 14), (mx + 90, item_y + 8), config.COLOR_NEON_RED, 1)
            cv2.putText(frame, "FIST x2", (mx + 30, item_y - 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, config.COLOR_NEON_RED, 1, cv2.LINE_AA)
            cv2.putText(frame, f"->  {desc}", (mx + 105, item_y - 1), cv2.FONT_HERSHEY_SIMPLEX,
                        0.40, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        else:
            # Thumb (Red) dot
            cv2.circle(frame, (mx + 32, item_y - 5), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (mx + 32, item_y - 5), 6, (240, 240, 240), 1, cv2.LINE_AA)

            sec_color = (255, 255, 255)
            finger_name = ""
            for fn, col in finger_dot_colors.items():
                if fn in gesture_key:
                    sec_color = col
                    finger_name = fn.capitalize()
                    break

            # Target finger dot
            cv2.circle(frame, (mx + 48, item_y - 5), 5, sec_color, -1, cv2.LINE_AA)
            cv2.circle(frame, (mx + 48, item_y - 5), 6, (240, 240, 240), 1, cv2.LINE_AA)

            cv2.putText(frame, "x2", (mx + 60, item_y - 1), cv2.FONT_HERSHEY_SIMPLEX,
                        0.40, config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)
            cv2.putText(frame, f"->  {desc}", (mx + 105, item_y - 1), cv2.FONT_HERSHEY_SIMPLEX,
                        0.40, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

        item_y += 34

    cv2.line(frame, (mx + 20, item_y), (mx + modal_w - 20, item_y), (50, 55, 65), 1)
    cv2.putText(frame, "* Static holds (e.g. OK sign, raised middle finger) never trigger commands.",
                (mx + 20, item_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                config.COLOR_NEON_ORANGE, 1, cv2.LINE_AA)
    cv2.putText(frame, "Press 'g' to toggle gesture engine | '?' or ESC to close cheat sheet.",
                (mx + 20, item_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                config.COLOR_NEON_YELLOW, 1, cv2.LINE_AA)


def draw_input_modal(frame: np.ndarray, title: str, prompt: str, current_text: str):
    h, w = frame.shape[:2]
    modal_w, modal_h = 500, 150
    mx = (w - modal_w) // 2
    my = (h - modal_h) // 2

    # Palantir Gotham obsidian card styling
    draw_overlay_rect(frame, mx, my, modal_w, modal_h, (10, 14, 20), alpha=0.96)
    draw_minimal_brackets(frame, mx, my, mx + modal_w, my + modal_h, config.COLOR_NEON_MAGENTA, thickness=2, bracket_len=18)
    cv2.rectangle(frame, (mx, my), (mx + modal_w, my + modal_h), (60, 40, 80), 1, cv2.LINE_AA)

    # Accent top strip
    cv2.rectangle(frame, (mx, my), (mx + modal_w, my + 26), (35, 15, 45), -1)
    cv2.putText(frame, f"// {title.upper()}", (mx + 16, my + 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, config.COLOR_NEON_MAGENTA, 1, cv2.LINE_AA)

    cv2.putText(frame, prompt, (mx + 20, my + 54), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    box_x = mx + 20
    box_y = my + 66
    box_w = modal_w - 40
    box_h = 34

    cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), (18, 22, 30), -1)
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h),
                  config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)

    cursor = "|" if int(time.time() * 2.5) % 2 == 0 else ""
    cv2.putText(frame, current_text + cursor, (box_x + 12, box_y + 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, "[ENTER] CONFIRM ENROLLMENT    [ESC] CANCEL",
                (mx + 20, my + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                (160, 165, 180), 1, cv2.LINE_AA)


def draw_teaching_hud(
    frame: np.ndarray,
    target_name: str,
    progress: float,
    target_box: Optional[Tuple[int, int, int, int]] = None
):
    """
    Renders high-tech tactical target acquisition HUD during Teach Mode enrollment.
    Features dynamic tracking reticle on object and Palantir telemetry progress card.
    """
    h, w = frame.shape[:2]
    progress = max(0.0, min(1.0, float(progress)))
    pct = int(progress * 100)

    # 1. Dynamic target reticle on object if box is available
    if target_box is not None:
        bx, by, bw, bh = target_box
        bx1 = max(0, min(w - 1, bx))
        by1 = max(0, min(h - 1, by))
        bx2 = max(0, min(w, bx + bw))
        by2 = max(0, min(h, by + bh))

        if bx2 > bx1 + 10 and by2 > by1 + 10:
            reticle_color = config.COLOR_NEON_MAGENTA
            draw_minimal_brackets(frame, bx1, by1, bx2, by2, reticle_color, thickness=2, bracket_len=16)

            cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
            cv2.line(frame, (cx - 10, cy), (cx + 10, cy), reticle_color, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 10), (cx, cy + 10), reticle_color, 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 14, reticle_color, 1, cv2.LINE_AA)

            tag_text = f"ACQUIRING // {target_name.upper()} [{pct}%]"
            draw_badge(frame, tag_text, (bx1, max(38, by1 - 22)),
                       bg_color=(25, 10, 35), text_color=(255, 140, 240), font_scale=0.38)

    # 2. Palantir telemetry progress modal
    modal_w, modal_h = 520, 130
    mx = (w - modal_w) // 2
    my = h - modal_h - 45

    draw_overlay_rect(frame, mx, my, modal_w, modal_h, (10, 14, 20), alpha=0.94)
    draw_minimal_brackets(frame, mx, my, mx + modal_w, my + modal_h, config.COLOR_NEON_MAGENTA, thickness=2, bracket_len=18)
    cv2.rectangle(frame, (mx, my), (mx + modal_w, my + modal_h), (60, 40, 80), 1, cv2.LINE_AA)

    # Header bar
    cv2.rectangle(frame, (mx, my), (mx + modal_w, my + 24), (32, 14, 42), -1)
    cv2.putText(frame, "// TARGET ENROLLMENT & EMBEDDING SYNTHESIS", (mx + 14, my + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, config.COLOR_NEON_MAGENTA, 1, cv2.LINE_AA)

    # Instructions
    prompt_txt = f"Rotate '{target_name}' slowly in front of camera to capture angles..."
    cv2.putText(frame, prompt_txt, (mx + 18, my + 46), cv2.FONT_HERSHEY_SIMPLEX,
                0.40, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # Segmented progress bar
    bar_x = mx + 18
    bar_y = my + 58
    bar_w = modal_w - 36
    bar_h = 16

    # Bar background
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (20, 24, 32), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (60, 70, 85), 1, cv2.LINE_AA)

    # Filled progress
    filled_w = int(bar_w * progress)
    if filled_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), config.COLOR_NEON_MAGENTA, -1)
        for sx in range(bar_x + 20, bar_x + filled_w, 20):
            cv2.line(frame, (sx, bar_y), (sx, bar_y + bar_h), (40, 10, 50), 1)

    # Telemetry metrics below bar
    samples_count = int(progress * 14)
    meta_txt = f"SAMPLES: {samples_count}/14   SYNTHESIS: READY   TRACKER: LOCKED"
    cv2.putText(frame, meta_txt, (bar_x, my + 94), cv2.FONT_HERSHEY_SIMPLEX,
                0.35, config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)

    pct_txt = f"{pct}%"
    (pw, _), _ = cv2.getTextSize(pct_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    cv2.putText(frame, pct_txt, (bar_x + bar_w - pw, my + 94), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

    # Abort shortcut
    cv2.putText(frame, "[ESC] CANCEL ENROLLMENT", (mx + 18, my + 116), cv2.FONT_HERSHEY_SIMPLEX,
                0.34, (140, 145, 160), 1, cv2.LINE_AA)
