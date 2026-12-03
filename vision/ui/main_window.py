"""4-zone Apple Liquid Glass main window (VisionMainWindow) & PySide6 runner."""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vision.pipeline import VisionPipeline
from vision.settings import AppSettings
from vision.ui.glass_widgets import GlassPanel
from vision.ui.icons import make_icon
from vision.ui.inspector import ContextualInspectorPanel
from vision.ui.theme import APP_QSS
from vision.ui.video_canvas import CameraWorkspaceCanvas


NAV_ITEMS: List[Tuple[str, str, str]] = [
    ("overview", "Overview", "overview"),
    ("face", "Face Tracking", "face"),
    ("body", "Body && Pose", "body"),
    ("hand", "Hand && Fingers", "hand"),
    ("objects", "Objects && ROI", "objects"),
    ("learning", "AI Learning", "learning"),
    ("gestures", "Gestures", "gestures"),
    ("performance", "Performance", "performance"),
    ("settings", "Settings", "settings"),
]


class VisionMainWindow(QMainWindow):
    """Real-time Computer Vision Platform window with 4-zone Liquid Glass architecture."""

    status_banner_changed = Signal(str)

    def __init__(
        self,
        camera_index: Optional[int] = None,
        replay_clip: Optional[str] = None,
        settings: Optional[AppSettings] = None,
        auto_start: bool = True,
    ):
        super().__init__()
        self.setObjectName("RootWindow")
        self.setWindowTitle("AURA Vision — Real-Time Computer Vision Platform")
        self.resize(1380, 840)
        self.setMinimumSize(1020, 640)

        self.settings = settings or AppSettings()
        if camera_index is not None:
            self.settings.set("camera", "index", int(camera_index), persist=False)

        self.pipeline = VisionPipeline(
            settings=self.settings,
            replay_clip=replay_clip,
            camera_index_override=camera_index,
        )

        self._nav_buttons: Dict[str, QPushButton] = {}
        self._nav_order: List[str] = [k for k, _, _ in NAV_ITEMS]
        self._active_section: str = self.settings.get("ui", "active_section", default="overview")
        if self._active_section not in self._nav_order:
            self._active_section = "overview"

        self._inspector_open: bool = bool(self.settings.get("ui", "inspector_open", default=True))
        self._tick_count: int = 0
        self._transient_status: str = "Initializing Vision Engine..."

        self._build_ui()
        self._connect_signals()
        self._register_shortcuts()

        self.select_section(self._active_section)
        self._sync_toolbar_states()

        # 16 ms PreciseTimer loop so every unique 30 FPS camera frame paints immediately
        self._render_timer = QTimer(self)
        self._render_timer.setTimerType(Qt.PreciseTimer)
        self._render_timer.setInterval(16)
        self._render_timer.timeout.connect(self._on_render_tick)

        if auto_start:
            self.pipeline.start()
            self._render_timer.start()

    # ------------------------------------------------------------------
    # UI Construction (4-zone Liquid Glass Architecture)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("RootWindow")
        self.setCentralWidget(central)

        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        body_row = QHBoxLayout()
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(8)

        # Zone 1: Left Navigation Rail
        self._nav_panel = self._build_nav_rail()
        body_row.addWidget(self._nav_panel)

        # Zone 2: Center Camera Workspace + floating glass top-right toolbar
        canvas_host = QFrame()
        canvas_host.setStyleSheet(
            "QFrame { background-color: #05070A; border: 1px solid rgba(255,255,255,0.10); border-radius: 14px; }"
        )
        grid = QGridLayout(canvas_host)
        grid.setContentsMargins(2, 2, 2, 2)

        self.canvas = CameraWorkspaceCanvas(self.pipeline, parent=canvas_host)
        grid.addWidget(self.canvas, 0, 0)

        self._floating_bar = self._build_floating_toolbar(canvas_host)
        grid.addWidget(self._floating_bar, 0, 0, Qt.AlignTop | Qt.AlignRight)

        body_row.addWidget(canvas_host, 1)

        # Zone 3: Right Contextual Inspector Drawer
        self.inspector = ContextualInspectorPanel(self.pipeline, parent=central)
        self.inspector.setMaximumWidth(368 if self._inspector_open else 0)
        self.inspector.setVisible(self._inspector_open)
        body_row.addWidget(self.inspector)

        self._insp_anim = QPropertyAnimation(self.inspector, b"maximumWidth", self)
        self._insp_anim.setDuration(180)
        self._insp_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._insp_anim.finished.connect(self._on_inspector_anim_done)

        outer.addLayout(body_row, 1)

        # Zone 4: Bottom Glass Status Bar
        self._status_bar = self._build_status_bar()
        outer.addWidget(self._status_bar)

    def _build_nav_rail(self) -> GlassPanel:
        panel = GlassPanel(radius=14, alpha_top=205, alpha_bot=228)
        panel.setFixedWidth(206)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(10, 14, 10, 12)
        lay.setSpacing(4)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(4, 0, 4, 8)
        brand_title = QLabel("AURA VISION")
        brand_title.setStyleSheet(
            "font-size: 13px; font-weight: 700; letter-spacing: 1.4px; color: #F3F5F8;"
        )
        brand_badge = QLabel("PRO")
        brand_badge.setStyleSheet(
            "font-size: 9px; font-weight: 700; color: #7DB0FF; "
            "background: rgba(79,140,255,0.16); border: 1px solid rgba(79,140,255,0.38); "
            "border-radius: 5px; padding: 2px 5px;"
        )
        brand_row.addWidget(brand_title)
        brand_row.addStretch()
        brand_row.addWidget(brand_badge)
        lay.addLayout(brand_row)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)

        for key, label, icon_name in NAV_ITEMS:
            btn = QPushButton(f"  {label}")
            btn.setProperty("class", "NavBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setIcon(make_icon(icon_name, "#CBD5E1", 15))
            btn.clicked.connect(lambda _=False, k=key: self.select_section(k))
            self._nav_group.addButton(btn)
            self._nav_buttons[key] = btn
            lay.addWidget(btn)

        lay.addStretch()

        priv = QLabel("Local Inference Only · Non-Biometric")
        priv.setWordWrap(True)
        priv.setStyleSheet(
            "font-size: 10px; color: #7C8798; padding: 6px 8px; "
            "background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07); border-radius: 8px;"
        )
        lay.addWidget(priv)
        return panel

    def _build_floating_toolbar(self, parent: QWidget) -> GlassPanel:
        bar = GlassPanel(parent=parent, radius=11, alpha_top=185, alpha_bot=212)
        bar.setContentsMargins(0, 0, 0, 0)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(6)

        self._btn_pause = QPushButton(" Pause")
        self._btn_pause.setProperty("class", "IconToolBtn")
        self._btn_pause.setCheckable(True)
        self._btn_pause.setIcon(make_icon("pause", "#CBD5E1", 14))
        self._btn_pause.setCursor(Qt.PointingHandCursor)
        self._btn_pause.clicked.connect(self._toggle_pause)

        self._btn_overlays = QPushButton(" Overlays")
        self._btn_overlays.setProperty("class", "IconToolBtn")
        self._btn_overlays.setCheckable(True)
        self._btn_overlays.setIcon(make_icon("eye", "#CBD5E1", 14))
        self._btn_overlays.setCursor(Qt.PointingHandCursor)
        self._btn_overlays.clicked.connect(self._toggle_overlays)

        self._btn_snapshot = QPushButton(" Snapshot")
        self._btn_snapshot.setProperty("class", "IconToolBtn")
        self._btn_snapshot.setIcon(make_icon("camera", "#CBD5E1", 14))
        self._btn_snapshot.setCursor(Qt.PointingHandCursor)
        self._btn_snapshot.clicked.connect(self._take_snapshot)

        self._btn_inspector = QPushButton(" Inspector")
        self._btn_inspector.setProperty("class", "IconToolBtn")
        self._btn_inspector.setCheckable(True)
        self._btn_inspector.setIcon(make_icon("panel", "#CBD5E1", 14))
        self._btn_inspector.setCursor(Qt.PointingHandCursor)
        self._btn_inspector.clicked.connect(self.toggle_inspector)

        self._btn_fullscreen = QPushButton(" Full")
        self._btn_fullscreen.setProperty("class", "IconToolBtn")
        self._btn_fullscreen.setCheckable(True)
        self._btn_fullscreen.setIcon(make_icon("fullscreen", "#CBD5E1", 14))
        self._btn_fullscreen.setCursor(Qt.PointingHandCursor)
        self._btn_fullscreen.clicked.connect(self.toggle_fullscreen)

        for b in (
            self._btn_pause,
            self._btn_overlays,
            self._btn_snapshot,
            self._btn_inspector,
            self._btn_fullscreen,
        ):
            lay.addWidget(b)

        wrap = QWidget(parent)
        wrap.setAttribute(Qt.WA_TranslucentBackground, True)
        wlay = QHBoxLayout(wrap)
        wlay.setContentsMargins(12, 12, 12, 0)
        wlay.addWidget(bar)
        return wrap

    def _build_status_bar(self) -> GlassPanel:
        bar = GlassPanel(radius=11, alpha_top=195, alpha_bot=220)
        bar.setFixedHeight(36)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 4, 12, 4)
        lay.setSpacing(14)

        self._sb_status = QLabel("AI Warming up...")
        self._sb_status.setStyleSheet("font-size: 11px; color: #C5D0DF;")
        lay.addWidget(self._sb_status, 1)

        self._sb_metrics = QLabel("Cam -- FPS · Render -- FPS · AI -- FPS · E2E -- ms · RAM -- MB")
        self._sb_metrics.setProperty("class", "MonoValue")
        lay.addWidget(self._sb_metrics)

        self._btn_preset_chip = QPushButton("Profile: Balanced")
        self._btn_preset_chip.setProperty("class", "GlassBtn")
        self._btn_preset_chip.setStyleSheet("padding: 3px 10px; font-size: 10px;")
        self._btn_preset_chip.setCursor(Qt.PointingHandCursor)
        self._btn_preset_chip.clicked.connect(self._cycle_preset)
        lay.addWidget(self._btn_preset_chip)
        return bar

    # ------------------------------------------------------------------
    # Signals, Shortcuts & Actions
    # ------------------------------------------------------------------
    def _connect_signals(self) -> None:
        self.pipeline.ai_status_changed.connect(self._on_ai_status)
        self.pipeline.recording_changed.connect(self._on_recording_changed)
        self.pipeline.learning_finished.connect(self._on_learning_finished)
        self.pipeline.app_action_requested.connect(self._on_app_action)

        self.canvas.roi_selected.connect(self._on_roi_selected)
        self.canvas.learn_box_selected.connect(self._on_learn_box_selected)
        self.canvas.selection_cancelled.connect(lambda: self._set_status("Box selection cancelled"))

        self.inspector.request_canvas_mode.connect(self.canvas.set_selection_mode)
        self.inspector.status_message.connect(self._set_status)

    def _register_shortcuts(self) -> None:
        for i, (key, _, _) in enumerate(NAV_ITEMS, start=1):
            sc = QShortcut(QKeySequence(str(i)), self)
            sc.activated.connect(lambda k=key: self.select_section(k))

        QShortcut(QKeySequence("F11"), self).activated.connect(self.toggle_fullscreen)
        QShortcut(QKeySequence("Escape"), self).activated.connect(self._on_escape)
        QShortcut(QKeySequence("Tab"), self).activated.connect(self.toggle_inspector)
        QShortcut(QKeySequence("H"), self).activated.connect(lambda: self._toggle_module("hand", "Hand tracking"))
        QShortcut(QKeySequence("G"), self).activated.connect(lambda: self._toggle_module("gestures", "Gesture engine"))
        QShortcut(QKeySequence("O"), self).activated.connect(self._toggle_overlays)
        QShortcut(QKeySequence("Q"), self).activated.connect(self.close)

        sp = QShortcut(QKeySequence("Space"), self)
        sp.activated.connect(self._on_space_shortcut)

    def _on_space_shortcut(self) -> None:
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return
        self._toggle_pause()

    def _on_escape(self) -> None:
        if self.canvas.get_selection_mode() is not None:
            self.canvas.set_selection_mode(None)
            self._set_status("Selection cancelled")
            return
        if self.isFullScreen():
            self.toggle_fullscreen()

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------
    def select_section(self, key: str) -> None:
        if key not in self._nav_buttons:
            key = "overview"
        self._active_section = key
        self.settings.set("ui", "active_section", key)
        btn = self._nav_buttons[key]
        btn.blockSignals(True)
        btn.setChecked(True)
        btn.blockSignals(False)
        self.inspector.set_section(key)

    def toggle_inspector(self) -> None:
        self._inspector_open = not self._inspector_open
        self.settings.set("ui", "inspector_open", self._inspector_open)
        self._sync_toolbar_states()
        self._insp_anim.stop()
        if self._inspector_open:
            self.inspector.setVisible(True)
            self._insp_anim.setStartValue(self.inspector.maximumWidth())
            self._insp_anim.setEndValue(368)
        else:
            self._insp_anim.setStartValue(self.inspector.maximumWidth())
            self._insp_anim.setEndValue(0)
        self._insp_anim.start()

    def _on_inspector_anim_done(self) -> None:
        if not self._inspector_open:
            self.inspector.setVisible(False)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self._sync_toolbar_states()

    def _toggle_pause(self) -> None:
        new_val = not self.pipeline.camera.is_paused
        self.pipeline.camera.set_paused(new_val)
        self.settings.set("camera", "paused", new_val)
        self.inspector.sync_controls_from_settings()
        self._sync_toolbar_states()
        self._set_status("Camera paused (Privacy Mode)" if new_val else "Camera resumed")

    def _toggle_overlays(self) -> None:
        cur = bool(self.settings.get("ui", "show_overlays", default=True))
        self.settings.set("ui", "show_overlays", not cur)
        self._sync_toolbar_states()
        self._set_status("Tracking overlays visible" if not cur else "Tracking overlays hidden")

    def _toggle_module(self, mod_key: str, label: str) -> None:
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return
        cur = bool(self.settings.get("modules", mod_key, "enabled", default=True))
        self.settings.set("modules", mod_key, "enabled", not cur)
        self.inspector.sync_controls_from_settings()
        self._set_status(f"{label} {'enabled' if not cur else 'disabled'}")

    def _take_snapshot(self) -> None:
        ok, msg = self.pipeline.capture_clean_snapshot()
        self._set_status(msg)

    def _cycle_preset(self) -> None:
        order = ["performance", "balanced", "accuracy"]
        cur = str(self.settings.get("performance", "preset", default="balanced")).lower()
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "balanced"
        self.settings.apply_preset(nxt)
        self.inspector.sync_controls_from_settings()
        self._sync_toolbar_states()
        self._set_status(f"Compute profile: {nxt.capitalize()}")

    def _sync_toolbar_states(self) -> None:
        self._btn_pause.setChecked(self.pipeline.camera.is_paused)
        self._btn_overlays.setChecked(bool(self.settings.get("ui", "show_overlays", default=True)))
        self._btn_inspector.setChecked(self._inspector_open)
        self._btn_fullscreen.setChecked(self.isFullScreen())
        preset = str(self.settings.get("performance", "preset", default="balanced")).capitalize()
        self._btn_preset_chip.setText(f"Profile: {preset}")

    # ------------------------------------------------------------------
    # Pipeline callbacks & render loop
    # ------------------------------------------------------------------
    def _set_status(self, msg: str) -> None:
        self._transient_status = msg
        self._sb_status.setText(msg)
        self.status_banner_changed.emit(msg)

    def _on_ai_status(self, msg: str, ready: bool) -> None:
        self._set_status(msg)
        if ready:
            self.inspector._refresh_library_cards(force=True)

    def _on_recording_changed(self, active: bool, msg: str) -> None:
        self.inspector.sync_controls_from_settings()
        self._set_status(msg)

    def _on_learning_finished(self, ok: bool, msg: str) -> None:
        self._set_status(msg)
        self.inspector._refresh_library_cards(force=True)

    def _on_roi_selected(self, box_xywh: tuple) -> None:
        self.pipeline.request_roi_lock(box_xywh)
        self._set_status(f"Manual ROI locked ({box_xywh[2]}x{box_xywh[3]})")

    def _on_learn_box_selected(self, box_xywh: tuple) -> None:
        self.inspector.complete_learn_box_selection(box_xywh)

    def _on_app_action(self, action_id: str) -> None:
        if action_id == "app_next_section":
            idx = (self._nav_order.index(self._active_section) + 1) % len(self._nav_order)
            self.select_section(self._nav_order[idx])
            self._set_status(f"Gesture -> {self._nav_order[idx].title()}")
        elif action_id == "app_prev_section":
            idx = (self._nav_order.index(self._active_section) - 1) % len(self._nav_order)
            self.select_section(self._nav_order[idx])
            self._set_status(f"Gesture -> {self._nav_order[idx].title()}")
        elif action_id == "app_toggle_overlays":
            self._toggle_overlays()
        elif action_id == "app_toggle_fullscreen":
            self.toggle_fullscreen()
        elif action_id == "app_toggle_pause_camera":
            self._toggle_pause()
        elif action_id == "app_capture_snapshot":
            self._take_snapshot()
        elif action_id == "app_cycle_preset":
            self._cycle_preset()

    def _on_render_tick(self) -> None:
        self.canvas.refresh_from_pipeline()
        self._tick_count += 1
        if self._tick_count % 6 != 0:
            return
        snap = self.pipeline.get_latest_snapshot()
        perf = self.pipeline.get_perf_metrics()

        # Refresh status bar + inspector telemetry at ~10 Hz
        self._sb_metrics.setText(
            f"Cam {perf.camera_fps:.1f} · Render {perf.render_fps:.1f} · AI {perf.ai_fps:.1f} FPS · "
            f"E2E {perf.e2e_latency_ms:.0f} ms · CPU {perf.cpu_sys_pct:.0f}% · GPU {perf.gpu_util_pct:.0f}% · "
            f"RAM {perf.ram_mb:.0f} MB"
        )
        preset = str(perf.preset_name or "balanced").capitalize()
        self._btn_preset_chip.setText(f"Profile: {preset}")
        self.inspector.update_live_telemetry(snap, perf)

    def closeEvent(self, event):
        self._render_timer.stop()
        self.pipeline.stop()
        super().closeEvent(event)


def run_app(args=None) -> int:
    """Launch the PySide6 desktop GUI application."""
    app = QApplication.instance()
    created = app is None
    if created:
        app = QApplication(sys.argv)
    app.setStyleSheet(APP_QSS)

    cam_idx = getattr(args, "cam", None) if args is not None else None
    replay = getattr(args, "replay", None) if args is not None else None
    win = VisionMainWindow(camera_index=cam_idx, replay_clip=replay)
    win.show()

    max_frames = getattr(args, "frames", 0) if args is not None else 0
    if max_frames and max_frames > 0:
        QTimer.singleShot(int(max(600, max_frames * 40)), win.close)

    return app.exec() if created else 0
