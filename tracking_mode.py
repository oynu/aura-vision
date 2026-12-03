"""
tracking_mode.py
Mode 1: Manual object tracking via mouse-selected Region of Interest (ROI).
Supports CSRT (accuracy), KCF, and MOSSE (speed) OpenCV trackers,
with motion trajectory trail and HUD status indicators.
All comments and symbols in English.
"""

from collections import deque
import cv2
import numpy as np
import config
from utils import draw_fancy_box, draw_badge, draw_overlay_rect


def create_opencv_tracker(tracker_name: str):
    """
    OpenCV tracker factory compatible across OpenCV 4.x / 5.x and opencv-contrib.
    """
    name = tracker_name.upper().strip()

    factories = {
        "CSRT": [
            lambda: cv2.TrackerCSRT_create(),
            lambda: cv2.legacy.TrackerCSRT_create()
        ],
        "KCF": [
            lambda: cv2.TrackerKCF_create(),
            lambda: cv2.legacy.TrackerKCF_create()
        ],
        "MOSSE": [
            lambda: cv2.legacy.TrackerMOSSE_create(),
            lambda: cv2.TrackerMOSSE_create()
        ]
    }

    if name not in factories:
        name = "CSRT"

    for factory in factories[name]:
        try:
            return factory()
        except (AttributeError, cv2.error):
            continue

    # Fallback to TrackerMIL if contrib trackers unavailable
    try:
        return cv2.TrackerMIL_create()
    except Exception as exc:
        raise RuntimeError(f"Failed to initialize OpenCV tracker: {exc}")


class ManualTracker:
    """Manages manual ROI tracking state machine and rendering."""

    def __init__(self, tracker_name: str = config.DEFAULT_TRACKER):
        self.tracker_name = tracker_name
        self.tracker = None
        self.state = "IDLE"  # "IDLE", "SELECTING", "TRACKING", "LOST"
        self.current_bbox = None
        self.trail = deque(maxlen=config.TRAIL_MAX_POINTS)

        # Mouse selection state
        self.is_dragging = False
        self.drag_start = (0, 0)
        self.drag_end = (0, 0)
        self.pending_roi = None

    def cycle_tracker_algorithm(self, current_frame: np.ndarray = None) -> str:
        """Cycles between CSRT, KCF, and MOSSE."""
        order = config.AVAILABLE_TRACKERS
        current_idx = order.index(self.tracker_name) if self.tracker_name in order else 0
        self.tracker_name = order[(current_idx + 1) % len(order)]

        if self.state == "TRACKING" and self.current_bbox is not None and current_frame is not None:
            self.init_tracker(current_frame, self.current_bbox)

        return self.tracker_name

    def reset(self):
        """Resets tracking state (key 'r')."""
        self.tracker = None
        self.state = "IDLE"
        self.current_bbox = None
        self.trail.clear()
        self.is_dragging = False
        self.pending_roi = None

    def init_tracker(self, frame: np.ndarray, roi: tuple):
        """Initializes tracker with bounding box (x, y, w, h)."""
        x, y, w, h = [int(v) for v in roi]
        x, y = max(0, x), max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)

        if w < 10 or h < 10:
            return False

        try:
            self.tracker = create_opencv_tracker(self.tracker_name)
            self.tracker.init(frame, (x, y, w, h))
            self.current_bbox = (x, y, w, h)
            self.state = "TRACKING"
            self.trail.clear()
            self.trail.append((x + w // 2, y + h // 2))
            return True
        except Exception as e:
            print(f"[ERROR] Failed to initialize tracker {self.tracker_name}: {e}")
            self.state = "LOST"
            return False

    def on_mouse(self, event, x, y, flags, param):
        """Mouse callback for ROI selection."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.is_dragging = True
            self.drag_start = (x, y)
            self.drag_end = (x, y)
            self.state = "SELECTING"

        elif event == cv2.EVENT_MOUSEMOVE and self.is_dragging:
            self.drag_end = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and self.is_dragging:
            self.is_dragging = False
            self.drag_end = (x, y)

            x0, y0 = self.drag_start
            x1, y1 = self.drag_end
            sx, sy = min(x0, x1), min(y0, y1)
            sw, sh = abs(x1 - x0), abs(y1 - y0)

            if sw > 12 and sh > 12:
                self.pending_roi = (sx, sy, sw, sh)
            else:
                self.state = "IDLE"

        elif event == cv2.EVENT_RBUTTONDOWN:
            self.reset()

    def update(self, frame: np.ndarray):
        """Updates tracker position on current frame."""
        if self.pending_roi is not None:
            roi = self.pending_roi
            self.pending_roi = None
            self.init_tracker(frame, roi)
            return

        if self.state != "TRACKING" or self.tracker is None:
            return

        try:
            success, bbox = self.tracker.update(frame)
            if success:
                x, y, w, h = [int(v) for v in bbox]
                if w > 5 and h > 5 and x < frame.shape[1] and y < frame.shape[0]:
                    self.current_bbox = (x, y, w, h)
                    cx, cy = x + w // 2, y + h // 2
                    self.trail.append((cx, cy))
                    self.state = "TRACKING"
                else:
                    self.state = "LOST"
            else:
                self.state = "LOST"
        except Exception:
            self.state = "LOST"

    def draw(self, frame: np.ndarray):
        """Renders tracking box, trail, and state indicators."""
        h_frame, w_frame = frame.shape[:2]

        # 1. Motion trail
        self._draw_trail(frame)

        # 2. State rendering
        if self.state == "TRACKING" and self.current_bbox is not None:
            x, y, w, h = self.current_bbox
            status_text = f"TARGET LOCKED // {self.tracker_name}"
            draw_fancy_box(frame, x, y, w, h, config.COLOR_NEON_GREEN,
                           label=status_text, is_starred=True, thickness=2)

            cx, cy = x + w // 2, y + h // 2
            cv2.line(frame, (cx - 8, cy), (cx + 8, cy), config.COLOR_NEON_GREEN, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy - 8), (cx, cy + 8), config.COLOR_NEON_GREEN, 1, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), 3, config.COLOR_NEON_YELLOW, -1, cv2.LINE_AA)

        elif self.state == "LOST":
            banner_w = 480
            banner_h = 60
            bx = (w_frame - banner_w) // 2
            by = 50
            draw_overlay_rect(frame, bx, by, banner_w, banner_h, (12, 16, 24), alpha=0.94)
            cv2.rectangle(frame, (bx, by), (bx + banner_w, by + banner_h), config.COLOR_NEON_RED, 1, cv2.LINE_AA)
            cv2.line(frame, (bx, by), (bx + 16, by), config.COLOR_NEON_RED, 2, cv2.LINE_AA)
            cv2.line(frame, (bx, by), (bx, by + 16), config.COLOR_NEON_RED, 2, cv2.LINE_AA)

            cv2.putText(frame, "// TARGET LOCK LOST", (bx + 16, by + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, config.COLOR_NEON_RED, 2, cv2.LINE_AA)
            cv2.putText(frame, "Press 'r' to re-acquire target  |  's' to cycle tracker algorithm",
                        (bx + 16, by + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                        config.COLOR_TEXT_WHITE, 1, cv2.LINE_AA)

        elif self.state == "SELECTING" and self.is_dragging:
            x0, y0 = self.drag_start
            x1, y1 = self.drag_end
            sx, sy = min(x0, x1), min(y0, y1)
            sw, sh = abs(x1 - x0), abs(y1 - y0)

            cv2.rectangle(frame, (sx, sy), (sx + sw, sy + sh), config.COLOR_NEON_CYAN, 1, cv2.LINE_AA)
            cl = min(12, max(3, sw // 3), max(3, sh // 3))
            cv2.line(frame, (sx, sy), (sx + cl, sy), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (sx, sy), (sx, sy + cl), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (sx + sw, sy), (sx + sw - cl, sy), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (sx + sw, sy), (sx + sw, sy + cl), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (sx, sy + sh), (sx + cl, sy + sh), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (sx, sy + sh), (sx, sy + sh - cl), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (sx + sw, sy + sh), (sx + sw - cl, sy + sh), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)
            cv2.line(frame, (sx + sw, sy + sh), (sx + sw, sy + sh - cl), config.COLOR_NEON_CYAN, 2, cv2.LINE_AA)

            dim_text = f"TARGET ROI // {sw}x{sh} px"
            draw_badge(frame, dim_text, (sx, max(20, sy - 8)),
                       config.COLOR_NEON_CYAN, (20, 20, 20), font_scale=0.42)

        elif self.state == "IDLE":
            info_text = "DRAG MOUSE OVER OBJECT TO LOCK TARGET  |  [R] RESET  [S] CYCLE TRACKER"
            draw_badge(frame, info_text, (20, 56), (30, 18, 40),
                       config.COLOR_NEON_CYAN, font_scale=0.42, padding=6)

    def _draw_trail(self, frame: np.ndarray):
        """Draws motion path trail with fading thickness and gradient."""
        trail_len = len(self.trail)
        if trail_len < 2:
            return

        for i in range(1, trail_len):
            pt1 = self.trail[i - 1]
            pt2 = self.trail[i]
            factor = i / float(trail_len)
            thickness = max(1, int(factor * 3.5))

            b = int(255 * (1.0 - factor * 0.5))
            g = int(210 + 45 * factor)
            r = int(255 * factor)
            color = (b, g, r)

            cv2.line(frame, pt1, pt2, color, thickness, cv2.LINE_AA)
            if i == trail_len - 1:
                cv2.circle(frame, pt2, 4, config.COLOR_NEON_GREEN, -1, cv2.LINE_AA)
