"""Full-bleed Liquid Glass camera canvas with QPainter CV overlays and ROI selection."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from vision.body_tracker import BODY_SKELETON_CONNECTIONS, CORE_KEYPOINT_INDICES
from vision.face_tracker import FACE_LANDMARK_GROUPS
from vision.hand_tracker import HAND_CONNECTIONS
from vision.models import AnalysisSnapshot
from vision.ui.theme import PALETTE


_FINGER_COLORS: Dict[str, str] = {
    "palm": "#64748B",
    "thumb": "#38BDF8",
    "index": "#5AC8FA",
    "middle": "#34D399",
    "ring": "#A78BFA",
    "pinky": "#F472B6",
}


class CameraWorkspaceCanvas(QWidget):
    """Hardware-lightweight PySide6 video workspace with frosted HUD pills and interactive selection."""

    roi_selected = Signal(tuple)
    learn_box_selected = Signal(tuple)
    selection_cancelled = Signal()

    def __init__(self, pipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self.setMouseTracking(True)
        self.setMinimumSize(480, 320)
        self.setFocusPolicy(Qt.StrongFocus)

        self._last_seq_id: int = -1
        self._last_snap_seq: int = -1
        self._last_paused: bool = False
        self._last_rec: bool = False
        self._frame_w: int = 0
        self._frame_h: int = 0
        self._rgb_buf: Optional[np.ndarray] = None
        self._qimage: Optional[QImage] = None
        self._blur_qimage: Optional[QImage] = None
        self._blur_buf: Optional[np.ndarray] = None
        self._snapshot: Optional[AnalysisSnapshot] = None

        self._selection_mode: Optional[str] = None  # None | "roi" | "learn"
        self._dragging: bool = False
        self._drag_start: Optional[QPoint] = None
        self._drag_curr: Optional[QPoint] = None

        self._draw_rect: QRectF = QRectF()
        self._hover_pos: Optional[QPoint] = None

        self._font_label = QFont("Segoe UI", 9, QFont.DemiBold)
        self._font_small = QFont("Segoe UI", 8, QFont.Medium)
        self._font_title = QFont("Segoe UI", 13, QFont.DemiBold)

    def set_selection_mode(self, mode: Optional[str]) -> None:
        """Enable interactive drag-to-select mode ('roi', 'learn', or None)."""
        self._selection_mode = mode
        self._dragging = False
        self._drag_start = None
        self._drag_curr = None
        if mode in ("roi", "learn"):
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def get_selection_mode(self) -> Optional[str]:
        return self._selection_mode

    def grab_current_frame_pixmap(self) -> Optional[QPixmap]:
        """Return a snapshot of the widget for diagnostics/screenshots."""
        return self.grab()

    def refresh_from_pipeline(self) -> None:
        """Pull latest frame (zero redundant conversion) & snapshot, repainting only on new state."""
        seq_id, cap_ts, frame_bgr, size = self.pipeline.camera.get_latest()
        snap = self.pipeline.get_latest_snapshot()
        self._snapshot = snap

        is_new = seq_id != self._last_seq_id and frame_bgr is not None and frame_bgr.size > 0
        if is_new:
            self._last_seq_id = seq_id
            h, w = frame_bgr.shape[:2]
            self._frame_w = w
            self._frame_h = h

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self._rgb_buf = np.ascontiguousarray(rgb)
            self._qimage = QImage(
                self._rgb_buf.data, w, h, 3 * w, QImage.Format_RGB888
            )

            # Build 1/8 blurred backdrop once per frame for cheap frosted glass badges
            bw = max(24, w // 8)
            bh = max(18, h // 8)
            small = cv2.resize(self._rgb_buf, (bw, bh), interpolation=cv2.INTER_AREA)
            blurred = cv2.GaussianBlur(small, (9, 9), 0)
            self._blur_buf = np.ascontiguousarray(blurred)
            self._blur_qimage = QImage(
                self._blur_buf.data, bw, bh, 3 * bw, QImage.Format_RGB888
            )

        snap_seq = snap.seq_id if snap is not None else -1
        snap_changed = snap_seq != self._last_snap_seq
        paused = self.pipeline.camera.is_paused
        rec = self.pipeline.is_recording
        state_changed = (paused != self._last_paused) or (rec != self._last_rec)

        if not (is_new or snap_changed or state_changed or self._dragging):
            return

        self._last_snap_seq = snap_seq
        self._last_paused = paused
        self._last_rec = rec

        if paused:
            self.pipeline.perf.record_render(e2e_ms=None)
        elif is_new and cap_ts > 0:
            e2e_ms = max(0.0, (time.perf_counter() - cap_ts) * 1000.0)
            self.pipeline.perf.record_render(e2e_ms=e2e_ms)
        else:
            self.pipeline.perf.record_render(e2e_ms=None)

        self.update()

    # ------------------------------------------------------------------
    # Geometry mapping (Fit / Fill)
    # ------------------------------------------------------------------
    def _compute_draw_rect(self) -> QRectF:
        w_wid = float(max(1, self.width()))
        h_wid = float(max(1, self.height()))
        if self._frame_w <= 0 or self._frame_h <= 0:
            return QRectF(0.0, 0.0, w_wid, h_wid)

        aspect_mode = self.pipeline.settings.get("camera", "aspect_mode", default="fit")
        scale_x = w_wid / float(self._frame_w)
        scale_y = h_wid / float(self._frame_h)
        scale = max(scale_x, scale_y) if aspect_mode == "fill" else min(scale_x, scale_y)

        dw = float(self._frame_w) * scale
        dh = float(self._frame_h) * scale
        dx = (w_wid - dw) * 0.5
        dy = (h_wid - dh) * 0.5
        return QRectF(dx, dy, dw, dh)

    def _frame_to_widget(self, x: float, y: float) -> QPointF:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return QPointF(0.0, 0.0)
        sx = self._draw_rect.width() / float(self._frame_w)
        sy = self._draw_rect.height() / float(self._frame_h)
        return QPointF(self._draw_rect.x() + x * sx, self._draw_rect.y() + y * sy)

    def _norm_to_widget(self, nx: float, ny: float) -> QPointF:
        return QPointF(
            self._draw_rect.x() + nx * self._draw_rect.width(),
            self._draw_rect.y() + ny * self._draw_rect.height(),
        )

    def _rect_xyxy_to_widget(self, box_px: Tuple[int, int, int, int]) -> QRectF:
        x1, y1, x2, y2 = box_px
        p1 = self._frame_to_widget(float(x1), float(y1))
        p2 = self._frame_to_widget(float(x2), float(y2))
        return QRectF(p1, p2)

    def _rect_xywh_to_widget(self, box_px: Tuple[int, int, int, int]) -> QRectF:
        x, y, w, h = box_px
        p1 = self._frame_to_widget(float(x), float(y))
        p2 = self._frame_to_widget(float(x + w), float(y + h))
        return QRectF(p1, p2)

    def _widget_rect_to_frame(self, r: QRect) -> Optional[Tuple[int, int, int, int]]:
        if self._frame_w <= 0 or self._frame_h <= 0 or self._draw_rect.width() <= 1:
            return None
        nr = r.normalized()
        x1 = (nr.left() - self._draw_rect.x()) * self._frame_w / self._draw_rect.width()
        y1 = (nr.top() - self._draw_rect.y()) * self._frame_h / self._draw_rect.height()
        x2 = (nr.right() - self._draw_rect.x()) * self._frame_w / self._draw_rect.width()
        y2 = (nr.bottom() - self._draw_rect.y()) * self._frame_h / self._draw_rect.height()

        ix1 = int(max(0, min(self._frame_w - 1, round(x1))))
        iy1 = int(max(0, min(self._frame_h - 1, round(y1))))
        ix2 = int(max(0, min(self._frame_w, round(x2))))
        iy2 = int(max(0, min(self._frame_h, round(y2))))
        bw = ix2 - ix1
        bh = iy2 - iy1
        if bw < 14 or bh < 14:
            return None
        return (ix1, iy1, bw, bh)

    # ------------------------------------------------------------------
    # Mouse events for ROI / Learn box selection
    # ------------------------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton and self._selection_mode is not None:
            self.set_selection_mode(None)
            self.selection_cancelled.emit()
            return
        if event.button() == Qt.LeftButton and self._selection_mode in ("roi", "learn"):
            self._dragging = True
            self._drag_start = event.pos()
            self._drag_curr = event.pos()
            self.update()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self._hover_pos = event.pos()
        if self._dragging:
            self._drag_curr = event.pos()
            self.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._dragging and self._drag_start and self._drag_curr:
            self._dragging = False
            rect = QRect(self._drag_start, self._drag_curr)
            box = self._widget_rect_to_frame(rect)
            mode = self._selection_mode
            self.set_selection_mode(None)
            if box is not None:
                if mode == "roi":
                    self.roi_selected.emit(box)
                elif mode == "learn":
                    self.learn_box_selected.emit(box)
            else:
                self.selection_cancelled.emit()
            return
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------
    # Frosted HUD helper & vector primitives
    # ------------------------------------------------------------------
    def _draw_frosted_pill(
        self,
        p: QPainter,
        anchor_x: float,
        anchor_y: float,
        text: str,
        accent_hex: str = "#5AC8FA",
        alpha_scale: float = 1.0,
        align_above: bool = True,
    ) -> QRectF:
        p.setFont(self._font_label)
        fm = QFontMetrics(self._font_label)
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        pw = tw + 18.0
        ph = th + 8.0
        px = max(8.0, min(float(self.width()) - pw - 8.0, anchor_x))
        py = anchor_y - ph - 6.0 if align_above else anchor_y + 6.0
        py = max(8.0, min(float(self.height()) - ph - 8.0, py))
        pill_rect = QRectF(px, py, pw, ph)

        path = QPainterPath()
        path.addRoundedRect(pill_rect, ph * 0.5, ph * 0.5)

        p.save()
        p.setClipPath(path)
        if self._blur_qimage is not None and not self._blur_qimage.isNull() and self._draw_rect.width() > 1:
            p.drawImage(self._draw_rect, self._blur_qimage)
        bg = QColor(10, 14, 22, int(190 * alpha_scale))
        p.fillPath(path, QBrush(bg))
        p.restore()

        border = QColor(255, 255, 255, int(44 * alpha_scale))
        p.setPen(QPen(border, 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

        # Specular top glint + accent dot
        dot_c = QColor(accent_hex)
        dot_c.setAlpha(int(240 * alpha_scale))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(dot_c))
        p.drawEllipse(QPointF(px + 9.0, py + ph * 0.5), 2.8, 2.8)

        txt_c = QColor("#F8FAFC")
        txt_c.setAlpha(int(245 * alpha_scale))
        p.setPen(txt_c)
        p.drawText(
            QRectF(px + 15.0, py, pw - 19.0, ph),
            Qt.AlignVCenter | Qt.AlignLeft,
            text,
        )
        return pill_rect

    @staticmethod
    def _draw_corner_brackets(
        p: QPainter,
        rect: QRectF,
        color: QColor,
        thickness: float = 1.8,
        bracket_frac: float = 0.22,
    ) -> None:
        bw = max(8.0, min(22.0, rect.width() * bracket_frac))
        bh = max(8.0, min(22.0, rect.height() * bracket_frac))
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        pen = QPen(color, thickness, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        # Subtle full outline
        subtle = QColor(color)
        subtle.setAlpha(max(20, int(color.alpha() * 0.25)))
        p.setPen(QPen(subtle, 1.0))
        p.drawRoundedRect(rect, 4.0, 4.0)
        # Corner brackets
        p.setPen(pen)
        p.drawLine(QPointF(x1, y1 + bh), QPointF(x1, y1))
        p.drawLine(QPointF(x1, y1), QPointF(x1 + bw, y1))
        p.drawLine(QPointF(x2 - bw, y1), QPointF(x2, y1))
        p.drawLine(QPointF(x2, y1), QPointF(x2, y1 + bh))
        p.drawLine(QPointF(x1, y2 - bh), QPointF(x1, y2))
        p.drawLine(QPointF(x1, y2), QPointF(x1 + bw, y2))
        p.drawLine(QPointF(x2 - bw, y2), QPointF(x2, y2))
        p.drawLine(QPointF(x2, y2), QPointF(x2, y2 - bh))

    # ------------------------------------------------------------------
    # Main Paint Routine
    # ------------------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)

        p.fillRect(self.rect(), QColor(PALETTE["bg_base"]))
        self._draw_rect = self._compute_draw_rect()

        if self.pipeline.camera.is_paused:
            self._paint_paused_state(p)
            p.end()
            return

        if self._qimage is not None and not self._qimage.isNull():
            p.drawImage(self._draw_rect, self._qimage)
        else:
            self._paint_waiting_state(p)
            p.end()
            return

        show_overlays = bool(self.pipeline.settings.get("ui", "show_overlays", default=True))
        global_alpha = float(
            self.pipeline.settings.get("ui", "global_overlay_opacity", default=0.92)
        )
        snap = self._snapshot
        if show_overlays and snap is not None and global_alpha > 0.02:
            self._paint_objects(p, snap, global_alpha)
            self._paint_body(p, snap, global_alpha)
            self._paint_faces(p, snap, global_alpha)
            self._paint_hands(p, snap, global_alpha)
            self._paint_roi(p, snap, global_alpha)
            self._paint_learning_guide(p, snap, global_alpha)
            self._paint_gesture_toast(p, snap, global_alpha)

        if self._selection_mode is not None:
            self._paint_selection_prompt(p)

        if self.pipeline.is_recording:
            self._paint_recording_badge(p)

        p.end()

    def _paint_waiting_state(self, p: QPainter) -> None:
        p.setPen(QColor(PALETTE["text_muted"]))
        p.setFont(self._font_title)
        msg = self.pipeline.camera.status or "Initializing camera stream..."
        p.drawText(self.rect(), Qt.AlignCenter, msg)

    def _paint_paused_state(self, p: QPainter) -> None:
        if self._blur_qimage is not None and not self._blur_qimage.isNull():
            p.drawImage(self._draw_rect, self._blur_qimage)
        p.fillRect(self.rect(), QColor(7, 10, 16, 215))

        box = QRectF(0, 0, 360, 118)
        box.moveCenter(QPointF(self.width() * 0.5, self.height() * 0.5))
        path = QPainterPath()
        path.addRoundedRect(box, 16, 16)
        p.fillPath(path, QColor(18, 24, 38, 220))
        p.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
        p.drawPath(path)

        p.setPen(QColor(PALETTE["text_primary"]))
        p.setFont(self._font_title)
        p.drawText(
            QRectF(box.left(), box.top() + 24, box.width(), 28),
            Qt.AlignCenter,
            "CAMERA PAUSED — PRIVACY MODE",
        )
        p.setPen(QColor(PALETTE["text_secondary"]))
        p.setFont(self._font_label)
        p.drawText(
            QRectF(box.left(), box.top() + 60, box.width(), 30),
            Qt.AlignCenter,
            "Video capture & AI inference suspended · Click Pause or Space to resume",
        )

    def _paint_faces(self, p: QPainter, snap: AnalysisSnapshot, alpha: float) -> None:
        cfg = self.pipeline.settings.get("modules", "face", default={}) or {}
        if not cfg.get("enabled", True) or not snap.faces:
            return
        show_box = bool(cfg.get("show_bbox", True))
        show_landmarks = bool(cfg.get("show_landmarks", True))
        show_expr = bool(cfg.get("show_expression", True))

        accent = QColor(PALETTE["accent"])
        accent.setAlpha(int(215 * alpha))

        for face in snap.faces:
            rect = self._rect_xyxy_to_widget(face.bbox_px)
            if show_box:
                self._draw_corner_brackets(p, rect, accent, thickness=1.6, bracket_frac=0.20)

            if show_landmarks and face.landmarks_norm:
                lm_c = QColor("#8CE0FF")
                lm_c.setAlpha(int(155 * alpha))
                p.setPen(QPen(lm_c, 1.15, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setBrush(Qt.NoBrush)
                pts = face.landmarks_norm
                n_pts = len(pts)
                for group_name, indices in FACE_LANDMARK_GROUPS.items():
                    poly: List[QPointF] = []
                    for idx in indices:
                        if 0 <= idx < n_pts:
                            poly.append(self._norm_to_widget(pts[idx][0], pts[idx][1]))
                    if len(poly) >= 2:
                        if group_name == "face_oval":
                            g_c = QColor("#5AC8FA")
                            g_c.setAlpha(int(68 * alpha))
                            p.setPen(QPen(g_c, 1.0))
                        else:
                            p.setPen(QPen(lm_c, 1.25))
                        for i in range(len(poly) - 1):
                            p.drawLine(poly[i], poly[i + 1])

            # Strictly non-identifying label
            if show_expr and face.expression_cue:
                label = f"Face #{face.track_id} · {face.expression_cue} {int(face.expression_conf * 100)}%"
            else:
                label = f"Face #{face.track_id} · {int(face.confidence * 100)}%"
            self._draw_frosted_pill(
                p,
                rect.left(),
                rect.top(),
                label,
                accent_hex=PALETTE["accent"],
                alpha_scale=alpha,
                align_above=True,
            )

    def _paint_body(self, p: QPainter, snap: AnalysisSnapshot, alpha: float) -> None:
        cfg = self.pipeline.settings.get("modules", "body", default={}) or {}
        if not cfg.get("enabled", True) or not cfg.get("show_skeleton", True):
            return
        body = snap.body
        if body is None or not body.present or not body.keypoints_norm:
            return

        op = alpha * float(cfg.get("opacity", 0.85))
        if op <= 0.02:
            return
        min_vis = float(cfg.get("confidence", 0.45))
        show_lines = bool(cfg.get("show_lines", True))
        show_joints = bool(cfg.get("show_joints", True))
        thickness = float(cfg.get("line_thickness", 2.2))

        pts = body.keypoints_norm
        vis = body.visibility
        n = min(len(pts), len(vis))

        if show_lines:
            line_c = QColor("#67E8F9")
            line_c.setAlpha(int(195 * op))
            p.setPen(QPen(line_c, thickness, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            for a, b in BODY_SKELETON_CONNECTIONS:
                if a < n and b < n and vis[a] >= min_vis and vis[b] >= min_vis:
                    pa = self._norm_to_widget(pts[a][0], pts[a][1])
                    pb = self._norm_to_widget(pts[b][0], pts[b][1])
                    p.drawLine(pa, pb)

        if show_joints:
            joint_fill = QColor("#F8FAFC")
            joint_fill.setAlpha(int(235 * op))
            joint_ring = QColor("#0EA5E9")
            joint_ring.setAlpha(int(220 * op))
            r = max(2.4, thickness + 1.1)
            for idx in CORE_KEYPOINT_INDICES:
                if idx < n and vis[idx] >= min_vis:
                    pt = self._norm_to_widget(pts[idx][0], pts[idx][1])
                    p.setPen(QPen(joint_ring, 1.4))
                    p.setBrush(QBrush(joint_fill))
                    p.drawEllipse(pt, r, r)

        # Compact posture badge anchored above shoulders/head if visible
        anchor_idx = 0 if (n > 0 and vis[0] >= min_vis) else (11 if n > 11 and vis[11] >= min_vis else -1)
        if anchor_idx >= 0:
            ap = self._norm_to_widget(pts[anchor_idx][0], pts[anchor_idx][1])
            badge_txt = f"Body · {body.orientation} · {body.posture_label} ({body.motion_state})"
            self._draw_frosted_pill(
                p,
                ap.x() - 70.0,
                ap.y() - 26.0,
                badge_txt,
                accent_hex="#34D399",
                alpha_scale=op,
                align_above=True,
            )

    def _paint_hands(self, p: QPainter, snap: AnalysisSnapshot, alpha: float) -> None:
        cfg = self.pipeline.settings.get("modules", "hand", default={}) or {}
        if not cfg.get("enabled", True) or not snap.hands:
            return
        show_skel = bool(cfg.get("show_skeleton", True))
        show_joints = bool(cfg.get("show_joints", True))
        show_labels = bool(cfg.get("show_labels", True))
        show_pinch = bool(cfg.get("show_pinch_lines", True))

        fb = snap.gesture_feedback
        for hand in snap.hands:
            lms = hand.landmarks_norm
            n_lm = len(lms)
            if show_skel and n_lm >= 21:
                for finger, edges in HAND_CONNECTIONS.items():
                    fc = QColor(_FINGER_COLORS.get(finger, "#5AC8FA"))
                    fc.setAlpha(int(215 * alpha))
                    p.setPen(QPen(fc, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                    for a, b in edges:
                        pa = self._norm_to_widget(lms[a][0], lms[a][1])
                        pb = self._norm_to_widget(lms[b][0], lms[b][1])
                        p.drawLine(pa, pb)

                if show_joints:
                    node_fill = QColor("#F8FAFC")
                    node_fill.setAlpha(int(240 * alpha))
                    for idx in range(21):
                        pt = self._norm_to_widget(lms[idx][0], lms[idx][1])
                        is_tip = idx in (4, 8, 12, 16, 20)
                        rad = 3.6 if is_tip else 2.2
                        ring_c = QColor("#5AC8FA" if is_tip else "#94A3B8")
                        ring_c.setAlpha(int(230 * alpha))
                        p.setPen(QPen(ring_c, 1.3))
                        p.setBrush(QBrush(node_fill))
                        p.drawEllipse(pt, rad, rad)

            if show_pinch and n_lm >= 21:
                # Pinch proximity cue between thumb tip (4) and index tip (8)
                pinch_ti = hand.pinch_distances.get("yellow", hand.pinch_distances.get("thumb_index", 1.0))
                if pinch_ti < 0.55:
                    p4 = self._norm_to_widget(lms[4][0], lms[4][1])
                    p8 = self._norm_to_widget(lms[8][0], lms[8][1])
                    pc = QColor("#34D399" if pinch_ti < 0.34 else "#FBBF24")
                    pc.setAlpha(int(230 * alpha))
                    p.setPen(QPen(pc, 1.8, Qt.DashLine))
                    p.drawLine(p4, p8)

            rect = self._rect_xyxy_to_widget(hand.bbox_px)
            if show_labels:
                side = hand.handedness if hand.handedness != "Unknown" else f"Hand #{hand.track_id}"
                sign = hand.gesture.replace("_", " ").title() if hand.gesture != "none" else "Open/Idle"
                swipe_txt = f" · {hand.swipe_dir.title()}" if hand.swipe_dir else ""
                label = f"{side} · {sign}{swipe_txt}"
                self._draw_frosted_pill(
                    p,
                    rect.left(),
                    rect.top(),
                    label,
                    accent_hex="#A78BFA",
                    alpha_scale=alpha,
                    align_above=True,
                )

            # Radial hold progress indicator around palm center
            if (
                fb is not None
                and fb.active_hold_gesture
                and fb.hold_progress > 0.02
                and (hand.gesture == fb.active_hold_gesture)
            ):
                pc = self._frame_to_widget(hand.palm_center_px[0], hand.palm_center_px[1])
                rad_rect = QRectF(pc.x() - 24, pc.y() - 24, 48, 48)
                track_c = QColor(255, 255, 255, int(45 * alpha))
                p.setPen(QPen(track_c, 3.0))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(rad_rect)
                arc_c = QColor(PALETTE["success"] if fb.hold_progress >= 0.99 else PALETTE["accent"])
                arc_c.setAlpha(int(240 * alpha))
                p.setPen(QPen(arc_c, 3.2, Qt.SolidLine, Qt.RoundCap))
                span_angle = int(-360.0 * min(1.0, fb.hold_progress) * 16.0)
                p.drawArc(rad_rect, 90 * 16, span_angle)

    def _paint_objects(self, p: QPainter, snap: AnalysisSnapshot, alpha: float) -> None:
        cfg = self.pipeline.settings.get("modules", "objects", default={}) or {}
        if not snap.objects:
            return
        show_bbox = bool(cfg.get("show_bbox", True))
        show_labels = bool(cfg.get("show_labels", True))
        show_unknown = bool(cfg.get("show_unknown", True))

        for obj in snap.objects:
            if obj.is_unknown and not show_unknown:
                continue
            rect = self._rect_xyxy_to_widget(obj.bbox_px)
            if obj.is_unknown:
                hex_c = PALETTE["warning"]
                label = f"Unknown Object · {int(obj.confidence * 100)}%"
            elif obj.is_custom:
                hex_c = PALETTE["success"]
                label = f"{obj.label} · Learned {int(obj.confidence * 100)}%"
            else:
                hex_c = "#93C5FD"
                label = f"{obj.label} · {int(obj.confidence * 100)}%"

            col = QColor(hex_c)
            col.setAlpha(int(210 * alpha))
            if show_bbox:
                self._draw_corner_brackets(p, rect, col, thickness=1.8, bracket_frac=0.22)
            if show_labels:
                self._draw_frosted_pill(
                    p,
                    rect.left(),
                    rect.bottom(),
                    label,
                    accent_hex=hex_c,
                    alpha_scale=alpha,
                    align_above=False,
                )

    def _paint_roi(self, p: QPainter, snap: AnalysisSnapshot, alpha: float) -> None:
        roi = snap.roi
        if roi is None or not roi.active:
            return
        if roi.trail and len(roi.trail) >= 2:
            n = len(roi.trail)
            for i in range(1, n):
                p1 = self._frame_to_widget(roi.trail[i - 1][0], roi.trail[i - 1][1])
                p2 = self._frame_to_widget(roi.trail[i][0], roi.trail[i][1])
                tc = QColor(PALETTE["accent"])
                tc.setAlpha(int(alpha * 180.0 * (i / float(n))))
                p.setPen(QPen(tc, 1.8, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(p1, p2)

        rect = self._rect_xyxy_to_widget(roi.bbox_px)
        color_hex = PALETTE["success"] if roi.state == "TRACKING" else PALETTE["warning"]
        col = QColor(color_hex)
        col.setAlpha(int(235 * alpha))
        self._draw_corner_brackets(p, rect, col, thickness=2.2, bracket_frac=0.28)
        self._draw_frosted_pill(
            p,
            rect.left(),
            rect.top(),
            f"ROI · {roi.state} ({roi.algorithm})",
            accent_hex=color_hex,
            alpha_scale=alpha,
            align_above=True,
        )

    def _paint_learning_guide(self, p: QPainter, snap: AnalysisSnapshot, alpha: float) -> None:
        lr = snap.learning
        if lr is None or not lr.active or lr.target_box is None:
            return
        rect = self._rect_xywh_to_widget(lr.target_box)
        col = QColor(PALETTE["accent"])
        col.setAlpha(235)
        self._draw_corner_brackets(p, rect, col, thickness=2.4, bracket_frac=0.26)
        self._draw_frosted_pill(
            p,
            rect.left(),
            rect.top(),
            f"Learning '{lr.object_name}' · {lr.captured_count}/{lr.target_count}",
            accent_hex=PALETTE["accent"],
            alpha_scale=1.0,
            align_above=True,
        )

    def _paint_gesture_toast(self, p: QPainter, snap: AnalysisSnapshot, alpha: float) -> None:
        fb = snap.gesture_feedback
        if fb is None or not fb.message:
            return
        if (time.time() - fb.timestamp) > 2.2:
            return
        self._draw_frosted_pill(
            p,
            16.0,
            float(self.height()) - 46.0,
            fb.message,
            accent_hex=PALETTE["success"],
            alpha_scale=alpha,
            align_above=False,
        )

    def _paint_selection_prompt(self, p: QPainter) -> None:
        hint = (
            "Drag rectangle around target for Manual Focus ROI · Right-click to cancel"
            if self._selection_mode == "roi"
            else "Drag rectangle around object to Teach · Right-click to cancel"
        )
        self._draw_frosted_pill(
            p,
            16.0,
            16.0,
            hint,
            accent_hex=PALETTE["accent"],
            alpha_scale=1.0,
            align_above=False,
        )
        if self._dragging and self._drag_start is not None and self._drag_curr is not None:
            sel = QRectF(QRect(self._drag_start, self._drag_curr).normalized())
            fill = QColor(90, 200, 250, 38)
            border = QColor(PALETTE["accent"])
            p.fillRect(sel, fill)
            p.setPen(QPen(border, 2.0, Qt.DashLine))
            p.drawRect(sel)

    def _paint_recording_badge(self, p: QPainter) -> None:
        self._draw_frosted_pill(
            p,
            16.0,
            16.0,
            "REC · Recording MP4",
            accent_hex=PALETTE["danger"],
            alpha_scale=1.0,
            align_above=False,
        )
