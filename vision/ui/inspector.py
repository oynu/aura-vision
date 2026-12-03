"""Collapsible 9-section Liquid Glass contextual inspector wired live to VisionPipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import actions
from vision.models import AnalysisSnapshot, PerfMetrics
from vision.object_learner import TEACH_DIR
from vision.ui.glass_widgets import (
    GlassPanel,
    LabeledSlider,
    MetricReadout,
    SegmentedPresetBar,
    ToggleRow,
    ToggleSwitch,
)


def _compact_combo(cb: QComboBox) -> QComboBox:
    cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(10)
    return cb


def _make_scrollable_page() -> Tuple[QScrollArea, QVBoxLayout]:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    inner = QWidget()
    inner.setStyleSheet("background: transparent;")
    lay = QVBoxLayout(inner)
    lay.setContentsMargins(2, 2, 10, 12)
    lay.setSpacing(10)
    scroll.setWidget(inner)
    return scroll, lay


def _make_card(title: str = "") -> Tuple[GlassPanel, QVBoxLayout]:
    card = GlassPanel(radius=12, alpha_top=175, alpha_bot=205)
    lay = QVBoxLayout(card)
    lay.setContentsMargins(12, 10, 12, 10)
    lay.setSpacing(6)
    if title:
        cap = QLabel(title.upper())
        cap.setProperty("class", "GroupCaption")
        lay.addWidget(cap)
    return card, lay


class ContextualInspectorPanel(GlassPanel):
    """Right-hand contextual glass drawer supporting all 9 platform sections."""

    request_canvas_mode = Signal(str)  # "roi" | "learn"
    status_message = Signal(str)

    SECTIONS = [
        "overview",
        "face",
        "body",
        "hand",
        "objects",
        "learning",
        "gestures",
        "performance",
        "settings",
    ]

    def __init__(self, pipeline, parent=None):
        super().__init__(parent=parent, radius=14, alpha_top=208, alpha_bot=230)
        self.pipeline = pipeline
        self.settings = pipeline.settings
        self.setFixedWidth(368)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        self.stack = QStackedWidget()
        root.addWidget(self.stack)

        self._pages: Dict[str, int] = {}
        self._library_sig: Any = None
        self._sync_callbacks: List[Callable[[], None]] = []

        self._build_overview_page()
        self._build_face_page()
        self._build_body_page()
        self._build_hand_page()
        self._build_objects_page()
        self._build_learning_page()
        self._build_gestures_page()
        self._build_performance_page()
        self._build_settings_page()

        self.sync_controls_from_settings()

    def set_section(self, section_key: str) -> None:
        idx = self._pages.get(section_key, 0)
        self.stack.setCurrentIndex(idx)
        if section_key == "learning":
            self._refresh_library_cards(force=True)
        elif section_key == "gestures":
            self._rebuild_gesture_rows()

    def _add_page(self, key: str, scroll: QScrollArea) -> None:
        idx = self.stack.addWidget(scroll)
        self._pages[key] = idx

    def sync_controls_from_settings(self) -> None:
        for cb in self._sync_callbacks:
            cb()

    # ------------------------------------------------------------------
    # 1. Overview
    # ------------------------------------------------------------------
    def _build_overview_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Live Environment Overview")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Active Detections")
        self._ov_summary = QLabel("Waiting for frames...")
        self._ov_summary.setWordWrap(True)
        self._ov_summary.setStyleSheet("font-size: 12px; color: #D8E2F0; line-height: 1.35;")
        c1_lay.addWidget(self._ov_summary)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Module Master Toggles")
        mods = [
            ("face", "Face & Expression Cues"),
            ("body", "Body Pose & Posture"),
            ("hand", "Hand Skeleton & Signs"),
            ("objects", "Everyday Objects (YOLO)"),
            ("custom_objects", "Learned Custom Objects"),
            ("gestures", "Gesture Command Engine"),
        ]
        self._ov_toggles: Dict[str, ToggleRow] = {}
        for mkey, title in mods:
            tr = ToggleRow(title, bool(self.settings.get("modules", mkey, "enabled", default=True)))
            tr.toggled.connect(lambda v, k=mkey: self._set_module_flag(k, "enabled", v))
            self._ov_toggles[mkey] = tr
            c2_lay.addWidget(tr)
        lay.addWidget(c2)

        c3, c3_lay = _make_card("Runtime Health")
        self._ov_health = QLabel("AI warmup pending...")
        self._ov_health.setProperty("class", "MonoValue")
        self._ov_health.setWordWrap(True)
        c3_lay.addWidget(self._ov_health)
        lay.addWidget(c3)

        lay.addStretch()
        self._add_page("overview", scroll)

        def _sync():
            for mkey, tr in self._ov_toggles.items():
                tr.setChecked(bool(self.settings.get("modules", mkey, "enabled", default=True)))

        self._sync_callbacks.append(_sync)

    # ------------------------------------------------------------------
    # 2. Face Tracking (Non-Identifying)
    # ------------------------------------------------------------------
    def _build_face_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Face & Expression Tracking")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        note = QLabel("Privacy-preserving non-identifying landmarks & visual expression cues only.")
        note.setProperty("class", "MutedText")
        note.setWordWrap(True)
        lay.addWidget(note)

        c1, c1_lay = _make_card("Controls")
        f_en = ToggleRow("Enable Face Tracking", True)
        f_box = ToggleRow("Show Bounding Box", True)
        f_lm = ToggleRow("Show Facial Landmarks", True)
        f_ex = ToggleRow("Show Expression Cues", True)
        f_conf = LabeledSlider("Detection Confidence", 0.25, 0.90, 0.05, 0.45, "{:.2f}")
        f_iv = LabeledSlider("Inference Interval (frames)", 1, 8, 1, 2, "{:d}")

        f_en.toggled.connect(lambda v: self._set_module_flag("face", "enabled", v))
        f_box.toggled.connect(lambda v: self._set_module_flag("face", "show_bbox", v))
        f_lm.toggled.connect(lambda v: self._set_module_flag("face", "show_landmarks", v))
        f_ex.toggled.connect(lambda v: self._set_module_flag("face", "show_expression", v))
        f_conf.valueChanged.connect(lambda v: self.settings.set("modules", "face", "confidence", round(v, 2)))
        f_iv.valueChanged.connect(lambda v: self.settings.set("modules", "face", "interval", int(round(v))))

        for w in (f_en, f_box, f_lm, f_ex, f_conf, f_iv):
            c1_lay.addWidget(w)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Tracked Faces")
        self._face_live = QLabel("No faces in view")
        self._face_live.setWordWrap(True)
        self._face_live.setProperty("class", "MonoValue")
        c2_lay.addWidget(self._face_live)
        lay.addWidget(c2)

        lay.addStretch()
        self._add_page("face", scroll)

        def _sync():
            f_en.setChecked(bool(self.settings.get("modules", "face", "enabled", default=True)))
            f_box.setChecked(bool(self.settings.get("modules", "face", "show_bbox", default=True)))
            f_lm.setChecked(bool(self.settings.get("modules", "face", "show_landmarks", default=True)))
            f_ex.setChecked(bool(self.settings.get("modules", "face", "show_expression", default=True)))
            f_conf.setValue(float(self.settings.get("modules", "face", "confidence", default=0.45)))
            f_iv.setValue(int(self.settings.get("modules", "face", "interval", default=2)))

        self._sync_callbacks.append(_sync)

    # ------------------------------------------------------------------
    # 3. Body & Posture
    # ------------------------------------------------------------------
    def _build_body_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Body & Posture Estimation")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Skeleton & Visibility")
        b_en = ToggleRow("Enable Body Tracking", True)
        b_skel = ToggleRow("Show Skeleton Overlay", True)
        b_joints = ToggleRow("Show Joint Markers", True)
        b_lines = ToggleRow("Show Connection Lines", True)
        b_conf = LabeledSlider("Keypoint Confidence", 0.20, 0.85, 0.05, 0.45, "{:.2f}")
        b_op = LabeledSlider("Skeleton Opacity", 0.15, 1.00, 0.05, 0.85, "{:.2f}")
        b_th = LabeledSlider("Line Thickness (px)", 1.0, 5.0, 0.5, 2.0, "{:.1f}")
        b_iv = LabeledSlider("Inference Interval (frames)", 1, 8, 1, 2, "{:d}")

        b_en.toggled.connect(lambda v: self._set_module_flag("body", "enabled", v))
        b_skel.toggled.connect(lambda v: self.settings.set("modules", "body", "show_skeleton", v))
        b_joints.toggled.connect(lambda v: self.settings.set("modules", "body", "show_joints", v))
        b_lines.toggled.connect(lambda v: self.settings.set("modules", "body", "show_lines", v))
        b_conf.valueChanged.connect(lambda v: self.settings.set("modules", "body", "confidence", round(v, 2)))
        b_op.valueChanged.connect(lambda v: self.settings.set("modules", "body", "opacity", round(v, 2)))
        b_th.valueChanged.connect(lambda v: self.settings.set("modules", "body", "line_thickness", round(v, 1)))
        b_iv.valueChanged.connect(lambda v: self.settings.set("modules", "body", "interval", int(round(v))))

        for w in (b_en, b_skel, b_joints, b_lines, b_conf, b_op, b_th, b_iv):
            c1_lay.addWidget(w)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Posture State")
        self._body_live = QLabel("No person detected")
        self._body_live.setWordWrap(True)
        self._body_live.setProperty("class", "MonoValue")
        c2_lay.addWidget(self._body_live)
        lay.addWidget(c2)

        lay.addStretch()
        self._add_page("body", scroll)

        def _sync():
            b_en.setChecked(bool(self.settings.get("modules", "body", "enabled", default=True)))
            b_skel.setChecked(bool(self.settings.get("modules", "body", "show_skeleton", default=True)))
            b_joints.setChecked(bool(self.settings.get("modules", "body", "show_joints", default=True)))
            b_lines.setChecked(bool(self.settings.get("modules", "body", "show_lines", default=True)))
            b_conf.setValue(float(self.settings.get("modules", "body", "confidence", default=0.45)))
            b_op.setValue(float(self.settings.get("modules", "body", "opacity", default=0.85)))
            b_th.setValue(float(self.settings.get("modules", "body", "line_thickness", default=2.0)))
            b_iv.setValue(int(self.settings.get("modules", "body", "interval", default=2)))

        self._sync_callbacks.append(_sync)

    # ------------------------------------------------------------------
    # 4. Hands & Finger Tracking
    # ------------------------------------------------------------------
    def _build_hand_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Hand & Finger Tracking")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Skeleton & Visualization")
        h_en = ToggleRow("Enable Hand Tracking", True)
        h_skel = ToggleRow("Show Hand Skeleton", True)
        h_joints = ToggleRow("Show Finger Joints", True)
        h_lbl = ToggleRow("Show Handedness & Sign", True)
        h_pinch = ToggleRow("Show Pinch Proximity Line", True)
        h_conf = LabeledSlider("Hand Confidence", 0.25, 0.90, 0.05, 0.50, "{:.2f}")
        h_iv = LabeledSlider("Inference Interval (frames)", 1, 6, 1, 1, "{:d}")

        h_en.toggled.connect(lambda v: self._set_module_flag("hand", "enabled", v))
        h_skel.toggled.connect(lambda v: self.settings.set("modules", "hand", "show_skeleton", v))
        h_joints.toggled.connect(lambda v: self.settings.set("modules", "hand", "show_joints", v))
        h_lbl.toggled.connect(lambda v: self.settings.set("modules", "hand", "show_labels", v))
        h_pinch.toggled.connect(lambda v: self.settings.set("modules", "hand", "show_pinch_lines", v))
        h_conf.valueChanged.connect(lambda v: self.settings.set("modules", "hand", "confidence", round(v, 2)))
        h_iv.valueChanged.connect(lambda v: self.settings.set("modules", "hand", "interval", int(round(v))))

        for w in (h_en, h_skel, h_joints, h_lbl, h_pinch, h_conf, h_iv):
            c1_lay.addWidget(w)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Live Hand Telemetry")
        self._hand_live = QLabel("No hands visible")
        self._hand_live.setWordWrap(True)
        self._hand_live.setProperty("class", "MonoValue")
        c2_lay.addWidget(self._hand_live)
        lay.addWidget(c2)

        lay.addStretch()
        self._add_page("hand", scroll)

        def _sync():
            h_en.setChecked(bool(self.settings.get("modules", "hand", "enabled", default=True)))
            h_skel.setChecked(bool(self.settings.get("modules", "hand", "show_skeleton", default=True)))
            h_joints.setChecked(bool(self.settings.get("modules", "hand", "show_joints", default=True)))
            h_lbl.setChecked(bool(self.settings.get("modules", "hand", "show_labels", default=True)))
            h_pinch.setChecked(bool(self.settings.get("modules", "hand", "show_pinch_lines", default=True)))
            h_conf.setValue(float(self.settings.get("modules", "hand", "confidence", default=0.50)))
            h_iv.setValue(int(self.settings.get("modules", "hand", "interval", default=1)))

        self._sync_callbacks.append(_sync)

    # ------------------------------------------------------------------
    # 5. Object Detection & Manual ROI Focus
    # ------------------------------------------------------------------
    def _build_objects_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Object Detection & ROI Tracker")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Detector Configuration")
        o_en = ToggleRow("Enable Everyday Object Detection", True)
        cu_en = ToggleRow("Enable Custom Learned Objects", True)
        o_bbox = ToggleRow("Show Bounding Boxes", True)
        o_lbl = ToggleRow("Show Object Labels", True)
        o_unk = ToggleRow("Highlight Unknown Objects", True)

        row_be = QHBoxLayout()
        row_be.addWidget(QLabel("Detector Backend"))
        self._obj_backend = _compact_combo(QComboBox())
        self._obj_backend.addItem("COCO 80 (Fast GPU)", "coco")
        self._obj_backend.addItem("Open-Vocab World (GPU)", "world")
        row_be.addWidget(self._obj_backend, 1)
        c1_lay.addWidget(o_en)
        c1_lay.addWidget(cu_en)
        c1_lay.addWidget(o_bbox)
        c1_lay.addWidget(o_lbl)
        c1_lay.addWidget(o_unk)
        c1_lay.addLayout(row_be)

        row_res = QHBoxLayout()
        row_res.addWidget(QLabel("Input Resolution"))
        self._obj_res = _compact_combo(QComboBox())
        self._obj_res.addItem("384 px (Real-Time)", 384)
        self._obj_res.addItem("640 px (High Detail)", 640)
        row_res.addWidget(self._obj_res, 1)
        c1_lay.addLayout(row_res)

        o_conf = LabeledSlider("YOLO Confidence", 0.20, 0.85, 0.05, 0.38, "{:.2f}")
        cu_conf = LabeledSlider("Custom Object Confidence", 0.55, 0.92, 0.02, 0.76, "{:.2f}")
        o_iv = LabeledSlider("Detector Interval (frames)", 1, 10, 1, 2, "{:d}")

        o_en.toggled.connect(lambda v: self._set_module_flag("objects", "enabled", v))
        cu_en.toggled.connect(lambda v: self._set_module_flag("custom_objects", "enabled", v))
        o_bbox.toggled.connect(lambda v: self.settings.set("modules", "objects", "show_bbox", v))
        o_lbl.toggled.connect(lambda v: self.settings.set("modules", "objects", "show_labels", v))
        o_unk.toggled.connect(lambda v: self.settings.set("modules", "objects", "show_unknown", v))
        self._obj_backend.currentIndexChanged.connect(
            lambda _i: self.settings.set("modules", "objects", "backend", self._obj_backend.currentData())
        )
        self._obj_res.currentIndexChanged.connect(
            lambda _i: self.settings.set("performance", "detection_resolution", int(self._obj_res.currentData()))
        )
        o_conf.valueChanged.connect(lambda v: self.settings.set("modules", "objects", "confidence", round(v, 2)))
        cu_conf.valueChanged.connect(lambda v: self.settings.set("modules", "custom_objects", "confidence", round(v, 2)))
        o_iv.valueChanged.connect(lambda v: self.settings.set("modules", "objects", "interval", int(round(v))))

        c1_lay.addWidget(o_conf)
        c1_lay.addWidget(cu_conf)
        c1_lay.addWidget(o_iv)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Manual Focus ROI Tracker")
        self._roi_status = QLabel("ROI Idle")
        self._roi_status.setProperty("class", "MonoValue")
        c2_lay.addWidget(self._roi_status)
        r_btns = QHBoxLayout()
        btn_drag_roi = QPushButton("Drag Box ROI")
        btn_drag_roi.setProperty("class", "PrimaryBtn")
        btn_drag_roi.clicked.connect(lambda: self.request_canvas_mode.emit("roi"))
        btn_center_roi = QPushButton("Center Lock")
        btn_center_roi.setProperty("class", "GlassBtn")
        btn_center_roi.clicked.connect(self._lock_center_roi)
        btn_clear_roi = QPushButton("Clear")
        btn_clear_roi.setProperty("class", "DangerBtn")
        btn_clear_roi.clicked.connect(lambda: self.pipeline.clear_roi())
        r_btns.addWidget(btn_drag_roi)
        r_btns.addWidget(btn_center_roi)
        r_btns.addWidget(btn_clear_roi)
        c2_lay.addLayout(r_btns)
        lay.addWidget(c2)

        c3, c3_lay = _make_card("Detected Objects")
        self._obj_live = QLabel("No objects detected")
        self._obj_live.setWordWrap(True)
        self._obj_live.setProperty("class", "MonoValue")
        c3_lay.addWidget(self._obj_live)
        lay.addWidget(c3)

        lay.addStretch()
        self._add_page("objects", scroll)

        def _sync():
            o_en.setChecked(bool(self.settings.get("modules", "objects", "enabled", default=True)))
            cu_en.setChecked(bool(self.settings.get("modules", "custom_objects", "enabled", default=True)))
            o_bbox.setChecked(bool(self.settings.get("modules", "objects", "show_bbox", default=True)))
            o_lbl.setChecked(bool(self.settings.get("modules", "objects", "show_labels", default=True)))
            o_unk.setChecked(bool(self.settings.get("modules", "objects", "show_unknown", default=True)))
            be = self.settings.get("modules", "objects", "backend", default="coco")
            idx_b = self._obj_backend.findData(be)
            if idx_b >= 0:
                self._obj_backend.blockSignals(True)
                self._obj_backend.setCurrentIndex(idx_b)
                self._obj_backend.blockSignals(False)
            res = int(self.settings.get("performance", "detection_resolution", default=384))
            idx_r = self._obj_res.findData(res)
            if idx_r >= 0:
                self._obj_res.blockSignals(True)
                self._obj_res.setCurrentIndex(idx_r)
                self._obj_res.blockSignals(False)
            o_conf.setValue(float(self.settings.get("modules", "objects", "confidence", default=0.38)))
            cu_conf.setValue(float(self.settings.get("modules", "custom_objects", "confidence", default=0.76)))
            o_iv.setValue(int(self.settings.get("modules", "objects", "interval", default=2)))

        self._sync_callbacks.append(_sync)

    def _lock_center_roi(self) -> None:
        _, _, frame, size = self.pipeline.camera.get_latest()
        w, h = size if size else (1280, 720)
        bw, bh = max(80, w // 5), max(80, h // 4)
        self.pipeline.request_roi_lock(((w - bw) // 2, (h - bh) // 2, bw, bh))

    # ------------------------------------------------------------------
    # 6. Custom AI Object Learning
    # ------------------------------------------------------------------
    def _build_learning_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("AI Object Learning Library")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Teach New Object (CLIP ViT-B/32 GPU)")
        self._learn_name = QLineEdit()
        self._learn_name.setPlaceholderText("Object name (e.g. Sharpie, Keys, Mug)")
        c1_lay.addWidget(self._learn_name)

        btn_row = QHBoxLayout()
        btn_center = QPushButton("Teach Center Box")
        btn_center.setProperty("class", "PrimaryBtn")
        btn_center.clicked.connect(lambda: self._start_teach(drag=False, append=False))
        btn_drag = QPushButton("Draw Box && Teach")
        btn_drag.setProperty("class", "GlassBtn")
        btn_drag.clicked.connect(lambda: self._start_teach(drag=True, append=False))
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setProperty("class", "DangerBtn")
        btn_cancel.clicked.connect(lambda: self.pipeline.cancel_learning())
        btn_row.addWidget(btn_center)
        btn_row.addWidget(btn_drag)
        btn_row.addWidget(btn_cancel)
        c1_lay.addLayout(btn_row)

        self._learn_prompt = QLabel("Enter a name, show object cleanly, capture multiple angles & lighting.")
        self._learn_prompt.setWordWrap(True)
        self._learn_prompt.setProperty("class", "MutedText")
        c1_lay.addWidget(self._learn_prompt)

        self._learn_metric = MetricReadout("Enrollment Progress", max_range=100)
        self._learn_metric.set_value("Idle", 0)
        c1_lay.addWidget(self._learn_metric)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Learned Objects (Persistent)")
        self._library_container = QVBoxLayout()
        self._library_container.setSpacing(8)
        c2_lay.addLayout(self._library_container)
        lay.addWidget(c2)

        lay.addStretch()
        self._add_page("learning", scroll)
        self._refresh_library_cards(force=True)

    def _start_teach(self, drag: bool = False, append: bool = False, explicit_name: str = "") -> None:
        name = (explicit_name or self._learn_name.text()).strip()
        if not name:
            self._learn_prompt.setText("Enter an object name before starting enrollment.")
            return
        if drag:
            self._learn_name.setText(name)
            self._learn_prompt.setText(f"Drag a tight box around '{name}' on the video feed.")
            self.request_canvas_mode.emit("learn")
            return
        self.pipeline.request_learn_object(name, box_xywh=None, append=append)
        self.status_message.emit(f"Learning '{name}' — rotate slowly for multi-angle capture")

    def complete_learn_box_selection(self, box_xywh: tuple) -> None:
        name = self._learn_name.text().strip() or "Custom Object"
        self.pipeline.request_learn_object(name, box_xywh=box_xywh, append=False)
        self.status_message.emit(f"Learning '{name}' from selected region")

    def _refresh_library_cards(self, force: bool = False) -> None:
        learner = self.pipeline.object_learner
        if learner is None:
            if force or self._library_sig != "__loading__":
                self._library_sig = "__loading__"
                while self._library_container.count():
                    item = self._library_container.takeAt(0)
                    w = item.widget()
                    if w is not None:
                        w.hide()
                        w.setParent(None)
                        w.deleteLater()
                loading = QLabel("Loading object library...")
                loading.setProperty("class", "MutedText")
                self._library_container.addWidget(loading)
            return

        objs = learner.list_objects()
        sig = [(o["name"], o["sample_count"], round(o["accuracy"], 3), o["thumb_path"]) for o in objs]
        if not force and sig == self._library_sig:
            return
        self._library_sig = sig

        while self._library_container.count():
            item = self._library_container.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if not objs:
            empty = QLabel("No learned objects saved yet.")
            empty.setProperty("class", "MutedText")
            self._library_container.addWidget(empty)
            return

        for obj in objs:
            card = QFrame()
            card.setStyleSheet(
                "QFrame { background: rgba(255,255,255,0.04); "
                "border: 1px solid rgba(255,255,255,0.09); border-radius: 9px; }"
            )
            cl = QHBoxLayout(card)
            cl.setContentsMargins(8, 7, 8, 7)
            cl.setSpacing(8)

            thumb_lbl = QLabel()
            thumb_lbl.setFixedSize(46, 46)
            thumb_lbl.setStyleSheet("background: rgba(0,0,0,0.45); border-radius: 6px; border: none;")
            thumb_lbl.setAlignment(Qt.AlignCenter)
            tp = obj.get("thumb_path", "")
            if tp and Path(tp).exists():
                pix = QPixmap(tp).scaled(46, 46, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                thumb_lbl.setPixmap(pix)
            else:
                thumb_lbl.setText("OBJ")
            cl.addWidget(thumb_lbl)

            info = QVBoxLayout()
            info.setSpacing(2)
            t_lbl = QLabel(obj["name"])
            t_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #F3F5F8; border: none;")
            acc_pct = int(round(obj.get("accuracy", 0.0) * 100))
            sub_lbl = QLabel(f"{obj['sample_count']} samples · {acc_pct}% LOO")
            sub_lbl.setStyleSheet("font-size: 10px; color: #949EAD; border: none;")
            info.addWidget(t_lbl)
            info.addWidget(sub_lbl)

            actions_row = QHBoxLayout()
            actions_row.setSpacing(4)
            btn_retrain = QPushButton("Retrain")
            btn_retrain.setProperty("class", "GlassBtn")
            btn_retrain.setStyleSheet("padding: 3px 7px; font-size: 10px;")
            btn_retrain.clicked.connect(lambda _=False, n=obj["name"]: self._retrain_object(n))

            btn_rename = QPushButton("Rename")
            btn_rename.setProperty("class", "GlassBtn")
            btn_rename.setStyleSheet("padding: 3px 7px; font-size: 10px;")
            btn_rename.clicked.connect(lambda _=False, n=obj["name"]: self._rename_object_dialog(n))

            btn_del = QPushButton("Delete")
            btn_del.setProperty("class", "DangerBtn")
            btn_del.setStyleSheet("padding: 3px 7px; font-size: 10px;")
            btn_del.clicked.connect(lambda _=False, n=obj["name"]: self._delete_object(n))

            actions_row.addWidget(btn_retrain)
            actions_row.addWidget(btn_rename)
            actions_row.addWidget(btn_del)
            info.addLayout(actions_row)
            cl.addLayout(info, 1)

            self._library_container.addWidget(card)

    def _retrain_object(self, name: str) -> None:
        self._learn_name.setText(name)
        self.pipeline.request_learn_object(name, box_xywh=None, append=True)
        self.status_message.emit(f"Appending multi-angle samples to '{name}'")

    def _rename_object_dialog(self, old_name: str) -> None:
        if self.pipeline.object_learner is None:
            return
        new_name, ok = QInputDialog.getText(self, "Rename Object", f"New name for '{old_name}':", text=old_name)
        if ok and new_name.strip():
            if self.pipeline.object_learner.rename_object(old_name, new_name.strip()):
                self._refresh_library_cards(force=True)
                self.status_message.emit(f"Renamed '{old_name}' -> '{new_name.strip()}'")

    def _delete_object(self, name: str) -> None:
        if self.pipeline.object_learner is None:
            return
        if self.pipeline.object_learner.delete_object(name):
            self._refresh_library_cards(force=True)
            self.status_message.emit(f"Deleted learned object '{name}'")

    # ------------------------------------------------------------------
    # 7. Gesture Engine & Custom Action Mapping
    # ------------------------------------------------------------------
    def _build_gestures_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Gesture & Action Engine")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Intentionality Guards")
        g_en = ToggleRow("Enable Gesture Command Engine", True)
        g_conf = LabeledSlider("Global Min Confidence", 0.45, 0.92, 0.05, 0.65, "{:.2f}")
        g_hold = LabeledSlider("Default Hold Delay (s)", 0.25, 1.50, 0.05, 0.55, "{:.2f}")
        g_cd = LabeledSlider("Default Cooldown (s)", 0.40, 2.50, 0.10, 1.20, "{:.2f}")

        g_en.toggled.connect(lambda v: self.settings.set("modules", "gestures", "enabled", v))
        g_conf.valueChanged.connect(lambda v: self.settings.set("modules", "gestures", "min_confidence", round(v, 2)))
        g_hold.valueChanged.connect(lambda v: self.settings.set("modules", "gestures", "default_hold_sec", round(v, 2)))
        g_cd.valueChanged.connect(lambda v: self.settings.set("modules", "gestures", "default_cooldown_sec", round(v, 2)))

        for w in (g_en, g_conf, g_hold, g_cd):
            c1_lay.addWidget(w)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Live Trigger Monitor")
        self._gest_live = QLabel("Show an intentional sign or swipe to test")
        self._gest_live.setWordWrap(True)
        self._gest_live.setProperty("class", "MonoValue")
        c2_lay.addWidget(self._gest_live)
        lay.addWidget(c2)

        c3, c3_lay = _make_card("Customizable Gesture Bindings")
        self._gest_rows_lay = QVBoxLayout()
        self._gest_rows_lay.setSpacing(7)
        c3_lay.addLayout(self._gest_rows_lay)

        btn_reset = QPushButton("Reset Bindings to Defaults")
        btn_reset.setProperty("class", "GlassBtn")
        btn_reset.clicked.connect(self._reset_gesture_defaults)
        c3_lay.addWidget(btn_reset)
        lay.addWidget(c3)

        lay.addStretch()
        self._add_page("gestures", scroll)
        self._rebuild_gesture_rows()

        def _sync():
            g_en.setChecked(bool(self.settings.get("modules", "gestures", "enabled", default=True)))
            g_conf.setValue(float(self.settings.get("modules", "gestures", "min_confidence", default=0.65)))
            g_hold.setValue(float(self.settings.get("modules", "gestures", "default_hold_sec", default=0.55)))
            g_cd.setValue(float(self.settings.get("modules", "gestures", "default_cooldown_sec", default=1.20)))

        self._sync_callbacks.append(_sync)

    def _rebuild_gesture_rows(self) -> None:
        while self._gest_rows_lay.count():
            item = self._gest_rows_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        rows = self.pipeline.gesture_engine.get_all_bindings_view()
        for row in rows:
            gkey = row["key"]
            box = QFrame()
            box.setStyleSheet(
                "QFrame { background: rgba(255,255,255,0.035); "
                "border: 1px solid rgba(255,255,255,0.08); border-radius: 8px; }"
            )
            bl = QVBoxLayout(box)
            bl.setContentsMargins(8, 7, 8, 7)
            bl.setSpacing(5)

            top = QHBoxLayout()
            lbl = QLabel(row.get("label", gkey))
            lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #E6EAF0; border: none;")
            top.addWidget(lbl, 1)

            if row["kind"] != "double_tap":
                sw = ToggleSwitch(bool(row.get("enabled", True)))
                sw.toggled.connect(lambda v, k=gkey: self.pipeline.gesture_engine.update_binding(k, enabled=v))
                top.addWidget(sw)
            bl.addLayout(top)

            act_combo = _compact_combo(QComboBox())
            for aid, info in actions.AVAILABLE_ACTIONS.items():
                act_combo.addItem(info["label"], aid)
            idx = act_combo.findData(row.get("action", "none"))
            if idx >= 0:
                act_combo.setCurrentIndex(idx)
            act_combo.currentIndexChanged.connect(
                lambda _i, k=gkey, cb=act_combo: self.pipeline.gesture_engine.update_binding(
                    k, action=cb.currentData()
                )
            )
            bl.addWidget(act_combo)

            if row["kind"] != "double_tap":
                timing = QHBoxLayout()
                timing.setSpacing(6)
                lbl_h = QLabel("Hold:")
                lbl_h.setStyleSheet("font-size: 10px; color: #949EAD; border: none;")
                spin_h = QDoubleSpinBox()
                spin_h.setRange(0.0, 2.5)
                spin_h.setSingleStep(0.1)
                spin_h.setSuffix("s")
                spin_h.setValue(float(row.get("hold_sec", 0.55)))
                spin_h.valueChanged.connect(
                    lambda v, k=gkey: self.pipeline.gesture_engine.update_binding(k, hold_sec=v)
                )

                lbl_c = QLabel("CD:")
                lbl_c.setStyleSheet("font-size: 10px; color: #949EAD; border: none;")
                spin_c = QDoubleSpinBox()
                spin_c.setRange(0.2, 5.0)
                spin_c.setSingleStep(0.1)
                spin_c.setSuffix("s")
                spin_c.setValue(float(row.get("cooldown_sec", 1.2)))
                spin_c.valueChanged.connect(
                    lambda v, k=gkey: self.pipeline.gesture_engine.update_binding(k, cooldown_sec=v)
                )

                timing.addWidget(lbl_h)
                timing.addWidget(spin_h, 1)
                timing.addWidget(lbl_c)
                timing.addWidget(spin_c, 1)
                bl.addLayout(timing)

            self._gest_rows_lay.addWidget(box)

    def _reset_gesture_defaults(self) -> None:
        self.pipeline.gesture_engine.reset_defaults()
        self._rebuild_gesture_rows()
        self.status_message.emit("Gesture bindings restored to defaults")

    # ------------------------------------------------------------------
    # 8. Performance Dashboard
    # ------------------------------------------------------------------
    def _build_performance_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Performance & Resource Dashboard")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Compute Profile")
        self._perf_preset = SegmentedPresetBar(
            ["performance", "balanced", "accuracy"],
            initial=self.settings.get("performance", "preset", default="balanced"),
        )
        self._perf_preset.presetSelected.connect(self._apply_preset)
        c1_lay.addWidget(self._perf_preset)

        p_adap = ToggleRow("Adaptive Load Scaling", True, "Relax intervals automatically under heavy load")
        p_gpu = ToggleRow("GPU Acceleration (DirectML)", True, "Applies across ONNX Runtime models")
        p_adap.toggled.connect(lambda v: self.settings.set("performance", "adaptive_scaling", v))
        p_gpu.toggled.connect(lambda v: self.settings.set("performance", "use_gpu", v))
        c1_lay.addWidget(p_adap)
        c1_lay.addWidget(p_gpu)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Detection Resolution"))
        self._perf_res = _compact_combo(QComboBox())
        self._perf_res.addItem("384 x 384 (Fast)", 384)
        self._perf_res.addItem("640 x 640 (Accurate)", 640)
        self._perf_res.currentIndexChanged.connect(
            lambda _i: self.settings.set("performance", "detection_resolution", int(self._perf_res.currentData()))
        )
        res_row.addWidget(self._perf_res, 1)
        c1_lay.addLayout(res_row)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Live System Telemetry")
        grid = QGridLayout()
        grid.setSpacing(6)
        self._m_cam = MetricReadout("Camera FPS", 60)
        self._m_ren = MetricReadout("Render FPS", 60)
        self._m_ai = MetricReadout("AI FPS", 60)
        self._m_inf = MetricReadout("Avg Inference", 100)
        self._m_e2e = MetricReadout("E2E Latency", 150)
        self._m_cpu = MetricReadout("CPU Util", 100)
        self._m_gpu = MetricReadout("GPU Util", 100)
        self._m_ram = MetricReadout("Process RAM", 2500)

        tiles = [
            self._m_cam, self._m_ren, self._m_ai, self._m_inf,
            self._m_e2e, self._m_cpu, self._m_gpu, self._m_ram,
        ]
        for idx, tile in enumerate(tiles):
            grid.addWidget(tile, idx // 2, idx % 2)
        c2_lay.addLayout(grid)

        self._perf_stages = QLabel("Stage latency: --")
        self._perf_stages.setWordWrap(True)
        self._perf_stages.setProperty("class", "MonoValue")
        c2_lay.addWidget(self._perf_stages)
        lay.addWidget(c2)

        c3, c3_lay = _make_card("Module Execution Intervals")
        iv_defs = [
            ("face", "Face Interval (frames)", 2),
            ("body", "Body Interval (frames)", 2),
            ("hand", "Hand Interval (frames)", 1),
            ("objects", "Object Detector Interval", 2),
            ("custom_objects", "Custom Embedding Interval", 3),
        ]
        self._perf_iv_sliders: Dict[str, LabeledSlider] = {}
        for mkey, label, dflt in iv_defs:
            sl = LabeledSlider(label, 1, 12, 1, dflt, "{:d}")
            sl.valueChanged.connect(lambda v, k=mkey: self.settings.set("modules", k, "interval", int(round(v))))
            self._perf_iv_sliders[mkey] = sl
            c3_lay.addWidget(sl)
        lay.addWidget(c3)

        lay.addStretch()
        self._add_page("performance", scroll)

        def _sync():
            self._perf_preset.setCurrent(self.settings.get("performance", "preset", default="balanced"))
            p_adap.setChecked(bool(self.settings.get("performance", "adaptive_scaling", default=True)))
            p_gpu.setChecked(bool(self.settings.get("performance", "use_gpu", default=True)))
            res = int(self.settings.get("performance", "detection_resolution", default=384))
            idx = self._perf_res.findData(res)
            if idx >= 0:
                self._perf_res.blockSignals(True)
                self._perf_res.setCurrentIndex(idx)
                self._perf_res.blockSignals(False)
            for mkey, sl in self._perf_iv_sliders.items():
                sl.setValue(int(self.settings.get("modules", mkey, "interval", default=2)))

        self._sync_callbacks.append(_sync)

    def _apply_preset(self, preset_name: str) -> None:
        self.settings.apply_preset(preset_name)
        self.sync_controls_from_settings()
        self.status_message.emit(f"Applied '{preset_name.capitalize()}' compute profile")

    # ------------------------------------------------------------------
    # 9. Settings & Camera Hardware
    # ------------------------------------------------------------------
    def _build_settings_page(self) -> None:
        scroll, lay = _make_scrollable_page()
        hdr = QLabel("Camera & Application Settings")
        hdr.setProperty("class", "SectionTitle")
        lay.addWidget(hdr)

        c1, c1_lay = _make_card("Camera Input & Display")
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Camera"))
        self._set_cam_combo = _compact_combo(QComboBox())
        self._refresh_cameras_list()
        self._set_cam_combo.currentIndexChanged.connect(self._on_camera_changed)
        btn_ref = QPushButton("Refresh")
        btn_ref.setProperty("class", "GlassBtn")
        btn_ref.clicked.connect(lambda: self._refresh_cameras_list(force=True))
        cam_row.addWidget(self._set_cam_combo, 1)
        cam_row.addWidget(btn_ref)
        c1_lay.addLayout(cam_row)

        res_row = QHBoxLayout()
        res_row.addWidget(QLabel("Capture Size"))
        self._set_res_combo = _compact_combo(QComboBox())
        for w, h in ((640, 480), (1280, 720), (1920, 1080)):
            self._set_res_combo.addItem(f"{w} x {h} @ 30 FPS", (w, h))
        self._set_res_combo.currentIndexChanged.connect(self._on_resolution_changed)
        res_row.addWidget(self._set_res_combo, 1)
        c1_lay.addLayout(res_row)

        asp_row = QHBoxLayout()
        asp_row.addWidget(QLabel("Canvas Aspect"))
        self._set_aspect = _compact_combo(QComboBox())
        self._set_aspect.addItem("Fit (Full Frame)", "fit")
        self._set_aspect.addItem("Fill (Edge-to-Edge)", "fill")
        self._set_aspect.currentIndexChanged.connect(
            lambda _i: self.settings.set("camera", "aspect_mode", self._set_aspect.currentData())
        )
        asp_row.addWidget(self._set_aspect, 1)
        c1_lay.addLayout(asp_row)

        s_mirror = ToggleRow("Mirror Self-View", True)
        s_mirror.toggled.connect(self._on_mirror_toggled)
        s_pause = ToggleRow("Privacy Pause Camera", False, "Stops capture and AI processing")
        s_pause.toggled.connect(self._on_pause_toggled)
        s_ov_op = LabeledSlider("Global Overlay Opacity", 0.15, 1.00, 0.05, 0.90, "{:.2f}")
        s_ov_op.valueChanged.connect(lambda v: self.settings.set("ui", "global_overlay_opacity", round(v, 2)))

        c1_lay.addWidget(s_mirror)
        c1_lay.addWidget(s_pause)
        c1_lay.addWidget(s_ov_op)
        lay.addWidget(c1)

        c2, c2_lay = _make_card("Explicit Capture & Data")
        note = QLabel("Processing is strictly 100% local. Recording only runs when toggled explicitly.")
        note.setWordWrap(True)
        note.setProperty("class", "MutedText")
        c2_lay.addWidget(note)

        self._btn_record = QPushButton("Start Explicit Recording (MP4)")
        self._btn_record.setProperty("class", "GlassBtn")
        self._btn_record.clicked.connect(self._toggle_recording)

        btn_snap = QPushButton("Save Clean Snapshot (PNG)")
        btn_snap.setProperty("class", "GlassBtn")
        btn_snap.clicked.connect(self._capture_snapshot)

        btn_folder = QPushButton("Open Taught Objects Folder")
        btn_folder.setProperty("class", "GlassBtn")
        btn_folder.clicked.connect(self._open_library_folder)

        btn_reset = QPushButton("Reset All Settings")
        btn_reset.setProperty("class", "DangerBtn")
        btn_reset.clicked.connect(self._reset_all_settings)

        for b in (self._btn_record, btn_snap, btn_folder, btn_reset):
            c2_lay.addWidget(b)
        lay.addWidget(c2)

        lay.addStretch()
        self._add_page("settings", scroll)

        def _sync():
            s_mirror.setChecked(bool(self.settings.get("camera", "mirror", default=True)))
            s_pause.setChecked(bool(self.pipeline.camera.is_paused))
            s_ov_op.setValue(float(self.settings.get("ui", "global_overlay_opacity", default=0.90)))
            cw = int(self.settings.get("camera", "width", default=1280))
            ch = int(self.settings.get("camera", "height", default=720))
            idx_r = self._set_res_combo.findData((cw, ch))
            if idx_r >= 0:
                self._set_res_combo.blockSignals(True)
                self._set_res_combo.setCurrentIndex(idx_r)
                self._set_res_combo.blockSignals(False)
            am = self.settings.get("camera", "aspect_mode", default="fit")
            idx_a = self._set_aspect.findData(am)
            if idx_a >= 0:
                self._set_aspect.blockSignals(True)
                self._set_aspect.setCurrentIndex(idx_a)
                self._set_aspect.blockSignals(False)
            self._btn_record.setText(
                "Stop Recording (MP4)" if self.pipeline.is_recording else "Start Explicit Recording (MP4)"
            )

        self._sync_callbacks.append(_sync)

    def _refresh_cameras_list(self, force: bool = False) -> None:
        cur = int(self.settings.get("camera", "index", default=0))
        if force:
            cams = self.pipeline.camera.enumerate_cameras(max_idx=4, force_refresh=True)
        else:
            cams = [cur]
        self._set_cam_combo.blockSignals(True)
        self._set_cam_combo.clear()
        for idx in (cams or [cur]):
            self._set_cam_combo.addItem(f"Camera #{idx}", idx)
        pos = self._set_cam_combo.findData(cur)
        if pos >= 0:
            self._set_cam_combo.setCurrentIndex(pos)
        self._set_cam_combo.blockSignals(False)

    def _on_camera_changed(self) -> None:
        idx = int(self._set_cam_combo.currentData() or 0)
        w = int(self.settings.get("camera", "width", default=1280))
        h = int(self.settings.get("camera", "height", default=720))
        self.settings.set("camera", "index", idx)
        self.pipeline.camera.reconfigure(idx, w, h, 30)
        self.status_message.emit(f"Switched to Camera #{idx} ({w}x{h})")

    def _on_resolution_changed(self) -> None:
        data = self._set_res_combo.currentData()
        if not data:
            return
        w, h = data
        idx = int(self.settings.get("camera", "index", default=0))
        self.settings.set("camera", "width", w)
        self.settings.set("camera", "height", h)
        self.pipeline.camera.reconfigure(idx, w, h, 30)
        self.status_message.emit(f"Camera resolution set to {w}x{h}")

    def _on_mirror_toggled(self, val: bool) -> None:
        self.settings.set("camera", "mirror", val)
        self.pipeline.camera.set_mirror(val)

    def _on_pause_toggled(self, val: bool) -> None:
        self.settings.set("camera", "paused", val)
        self.pipeline.camera.set_paused(val)
        self.status_message.emit("Camera paused (Privacy Mode)" if val else "Camera resumed")

    def _toggle_recording(self) -> None:
        ok, msg = self.pipeline.toggle_recording()
        self.sync_controls_from_settings()
        self.status_message.emit(msg)

    def _capture_snapshot(self) -> None:
        ok, msg = self.pipeline.capture_clean_snapshot()
        self.status_message.emit(msg)

    def _open_library_folder(self) -> None:
        TEACH_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(TEACH_DIR))
        except Exception as exc:
            self.status_message.emit(f"Library path: {TEACH_DIR} ({exc})")

    def _reset_all_settings(self) -> None:
        self.settings.reset_defaults()
        self.sync_controls_from_settings()
        self.status_message.emit("All settings reset to defaults")

    # ------------------------------------------------------------------
    # Shared helper & live 10Hz telemetry update
    # ------------------------------------------------------------------
    def _set_module_flag(self, module_key: str, field: str, val: Any) -> None:
        self.settings.set("modules", module_key, field, val)
        if module_key == "custom_objects" and field == "enabled":
            pass
        # Keep overview & module tab toggles synced
        if field == "enabled" and module_key in self._ov_toggles:
            self._ov_toggles[module_key].setChecked(bool(val))

    def update_live_telemetry(self, snap: AnalysisSnapshot, perf: PerfMetrics) -> None:
        """Update visible labels cleanly at ~8-10 Hz without allocating heavy widgets."""
        cur_idx = self.stack.currentIndex()

        if cur_idx == self._pages.get("overview"):
            cues = ", ".join(f"Face #{f.track_id} ({f.expression_cue})" for f in snap.faces) or "None"
            body_txt = (
                f"{snap.body.orientation}, {snap.body.posture_label}, {snap.body.motion_state}"
                if (snap.body and snap.body.present)
                else "Not visible"
            )
            hands_txt = (
                ", ".join(f"{h.handedness} ({h.gesture})" for h in snap.hands) or "None"
            )
            objs_txt = ", ".join(f"{o.label}" for o in snap.objects[:6]) or "None"
            self._ov_summary.setText(
                f"Faces ({len(snap.faces)}): {cues}\n"
                f"Body: {body_txt}\n"
                f"Hands ({len(snap.hands)}): {hands_txt}\n"
                f"Objects ({len(snap.objects)}): {objs_txt}"
            )
            self._ov_health.setText(
                f"Render {perf.render_fps:.1f} FPS · AI {perf.ai_fps:.1f} FPS\n"
                f"E2E {perf.e2e_latency_ms:.1f} ms · Infer {perf.avg_infer_ms:.1f} ms\n"
                f"CPU {perf.cpu_sys_pct:.0f}% · GPU {perf.gpu_util_pct:.0f}% ({perf.gpu_name})\n"
                f"RAM {perf.ram_mb:.0f} MB · Det {perf.det_resolution}px"
            )

        elif cur_idx == self._pages.get("face"):
            if not snap.faces:
                self._face_live.setText("No faces detected in frame")
            else:
                lines = [
                    f"Face #{f.track_id}: {f.expression_cue} ({int(f.expression_conf*100)}%) · Yaw {f.yaw_hint}"
                    for f in snap.faces
                ]
                self._face_live.setText("\n".join(lines))

        elif cur_idx == self._pages.get("body"):
            if snap.body and snap.body.present:
                vis_cnt = sum(1 for v in snap.body.visibility if v >= 0.45)
                self._body_live.setText(
                    f"Orientation: {snap.body.orientation}\n"
                    f"Posture: {snap.body.posture_label}\n"
                    f"Motion: {snap.body.motion_state}\n"
                    f"Visible Keypoints: {vis_cnt}/33"
                )
            else:
                self._body_live.setText("No body keypoints in view")

        elif cur_idx == self._pages.get("hand"):
            if not snap.hands:
                self._hand_live.setText("No hands detected")
            else:
                lines = []
                for h in snap.hands:
                    up = [f for f, s in h.finger_states.items() if s == "extended"]
                    pinch = h.pinch_distances.get("yellow", h.pinch_distances.get("thumb_index", 1.0))
                    lines.append(
                        f"{h.handedness} ({h.palm_orientation}, {h.rotation_deg:+.0f}°)\n"
                        f"  Sign: {h.gesture} ({int(h.gesture_conf*100)}%) · Extended: {', '.join(up) or 'none'}\n"
                        f"  Thumb-Index Dist: {pinch:.3f} · Swipe: {h.swipe_dir or '--'}"
                    )
                self._hand_live.setText("\n".join(lines))

        elif cur_idx == self._pages.get("objects"):
            roi = snap.roi
            if roi and roi.active:
                self._roi_status.setText(f"{roi.state} · {roi.algorithm} · Box {roi.bbox_px}")
            else:
                self._roi_status.setText("ROI Idle (drag box on video or click Center Lock)")
            if not snap.objects:
                self._obj_live.setText("No objects detected")
            else:
                lines = [
                    f"{'[Custom] ' if o.is_custom else ('[Unknown] ' if o.is_unknown else '')}"
                    f"{o.label}: {int(o.confidence*100)}%"
                    for o in snap.objects[:12]
                ]
                self._obj_live.setText("\n".join(lines))

        elif cur_idx == self._pages.get("learning"):
            lr = snap.learning
            if lr and lr.active:
                pct = int(round(100.0 * lr.captured_count / max(1, lr.target_count)))
                self._learn_prompt.setText(f"{lr.stage_prompt}\n{lr.quality_msg}")
                self._learn_metric.set_value(f"{lr.captured_count}/{lr.target_count}", pct)
            else:
                if lr and lr.quality_msg and lr.finished_ok:
                    self._learn_prompt.setText(lr.quality_msg)
                self._learn_metric.set_value("Idle", 0)
            self._refresh_library_cards(force=False)

        elif cur_idx == self._pages.get("gestures"):
            fb = snap.gesture_feedback
            if fb and fb.active_hold_gesture:
                g_name = fb.active_hold_gesture.replace("_", " ").title()
                self._gest_live.setText(
                    f"Holding '{g_name}' ({int(fb.hold_progress*100)}%)"
                )
            elif fb and fb.message:
                self._gest_live.setText(f"Last Trigger: {fb.message}")
            else:
                self._gest_live.setText("Ready · waiting for intentional gesture")

        elif cur_idx == self._pages.get("performance"):
            self._m_cam.set_value(f"{perf.camera_fps:.1f}", perf.camera_fps)
            self._m_ren.set_value(f"{perf.render_fps:.1f}", perf.render_fps)
            self._m_ai.set_value(f"{perf.ai_fps:.1f}", perf.ai_fps)
            self._m_inf.set_value(f"{perf.avg_infer_ms:.1f} ms", perf.avg_infer_ms)
            self._m_e2e.set_value(f"{perf.e2e_latency_ms:.1f} ms", perf.e2e_latency_ms)
            self._m_cpu.set_value(f"{perf.cpu_sys_pct:.0f}%", perf.cpu_sys_pct)
            self._m_gpu.set_value(f"{perf.gpu_util_pct:.0f}%", perf.gpu_util_pct)
            self._m_ram.set_value(f"{perf.ram_mb:.0f} MB", perf.ram_mb)

            if perf.stage_ms_dict:
                st_str = " · ".join(f"{k}: {v:.1f}ms" for k, v in perf.stage_ms_dict.items())
            else:
                st_str = "Waiting for inference stages..."
            self._perf_stages.setText(f"GPU: {perf.gpu_name}\nStages: {st_str}")
