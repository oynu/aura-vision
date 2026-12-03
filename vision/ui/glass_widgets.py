"""
vision/ui/glass_widgets.py
Reusable Liquid Glass UI components: layered GlassPanel with specular top rim,
animated ToggleSwitch, LabeledSlider, SegmentedPresetBar, and MetricReadout tiles.
"""

from typing import List, Optional

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    Property,
    Signal,
)
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class GlassPanel(QFrame):
    """Layered dark frosted-glass container with specular top rim and hairline border."""

    def __init__(self, parent=None, radius: int = 12, alpha_top: int = 205, alpha_bot: int = 225):
        super().__init__(parent)
        self._radius = radius
        self._alpha_top = alpha_top
        self._alpha_bot = alpha_bot
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(r, self._radius, self._radius)

        grad = QLinearGradient(0, 0, 0, self.height())
        grad.setColorAt(0.0, QColor(24, 29, 39, self._alpha_top))
        grad.setColorAt(1.0, QColor(12, 15, 21, self._alpha_bot))
        p.fillPath(path, grad)

        # Delicate outer hairline
        p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        p.drawPath(path)

        # Subtle top specular highlight
        p.setPen(QPen(QColor(255, 255, 255, 52), 1.0))
        p.drawLine(
            QPointF(self._radius, 1.0),
            QPointF(max(self._radius, self.width() - self._radius), 1.0),
        )


class ToggleSwitch(QAbstractButton):
    """Smooth animated pill toggle switch."""

    def __init__(self, checked: bool = False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(36, 20)
        self.setCursor(Qt.PointingHandCursor)
        self._offset = 1.0 if checked else 0.0
        self._anim = QPropertyAnimation(self, b"thumbOffset", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate)

    def _get_offset(self) -> float:
        return self._offset

    def _set_offset(self, val: float) -> None:
        self._offset = float(val)
        self.update()

    thumbOffset = Property(float, _get_offset, _set_offset)

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def setCheckedSilent(self, checked: bool) -> None:
        self.blockSignals(True)
        self.setChecked(checked)
        self._offset = 1.0 if checked else 0.0
        self.blockSignals(False)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        if self.isChecked():
            track_col = QColor(79, 140, 255, 230)
            border_col = QColor(125, 175, 255, 180)
        else:
            track_col = QColor(255, 255, 255, 26)
            border_col = QColor(255, 255, 255, 38)

        p.setBrush(track_col)
        p.setPen(QPen(border_col, 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), h / 2.0, h / 2.0)

        knob_d = h - 6.0
        x = 3.0 + self._offset * (w - knob_d - 6.0)
        p.setBrush(QColor(245, 248, 252))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QRectF(x, 3.0, knob_d, knob_d))


class ToggleRow(QWidget):
    """Label + optional sublabel paired with a ToggleSwitch."""

    toggled = Signal(bool)

    def __init__(self, title: str, checked: bool = False, subtitle: str = "", parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(8)

        text_box = QVBoxLayout()
        text_box.setContentsMargins(0, 0, 0, 0)
        text_box.setSpacing(1)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("font-size: 12px; font-weight: 500; color: #E6EAF0;")
        text_box.addWidget(self.lbl_title)
        if subtitle:
            self.lbl_sub = QLabel(subtitle)
            self.lbl_sub.setProperty("class", "MutedText")
            self.lbl_sub.setStyleSheet("font-size: 10px; color: #7C8798;")
            text_box.addWidget(self.lbl_sub)

        self.switch = ToggleSwitch(checked)
        self.switch.toggled.connect(self.toggled)

        lay.addLayout(text_box, 1)
        lay.addWidget(self.switch)

    def setChecked(self, val: bool) -> None:
        self.switch.setCheckedSilent(val)


class LabeledSlider(QWidget):
    """Header with title + tabular readout above a clean horizontal QSlider."""

    valueChanged = Signal(float)

    def __init__(
        self,
        title: str,
        min_val: float,
        max_val: float,
        step: float,
        initial: float,
        fmt: str = "{:.2f}",
        parent=None,
    ):
        super().__init__(parent)
        self._min = float(min_val)
        self._max = float(max_val)
        self._step = float(step)
        self._fmt = fmt
        self._steps = max(1, int(round((self._max - self._min) / self._step)))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(title)
        lbl.setStyleSheet("font-size: 11px; color: #BAC3D0;")
        self.val_lbl = QLabel(self._format(initial))
        self.val_lbl.setProperty("class", "MonoValue")
        top.addWidget(lbl)
        top.addStretch()
        top.addWidget(self.val_lbl)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, self._steps)
        self.setValue(initial)
        self.slider.valueChanged.connect(self._on_int_changed)

        lay.addLayout(top)
        lay.addWidget(self.slider)

    def _format(self, val: float) -> str:
        if "{:d}" in self._fmt:
            return self._fmt.format(int(round(val)))
        return self._fmt.format(val)

    def _on_int_changed(self, iv: int) -> None:
        val = self._min + iv * self._step
        val = max(self._min, min(self._max, val))
        self.val_lbl.setText(self._format(val))
        self.valueChanged.emit(val)

    def setValue(self, val: float) -> None:
        iv = int(round((float(val) - self._min) / self._step))
        iv = max(0, min(self._steps, iv))
        self.slider.blockSignals(True)
        self.slider.setValue(iv)
        self.val_lbl.setText(self._format(self._min + iv * self._step))
        self.slider.blockSignals(False)


class SegmentedPresetBar(QFrame):
    """3-way segmented pill selector (Performance / Balanced / Accuracy)."""

    presetSelected = Signal(str)

    def __init__(self, options: Optional[List[str]] = None, initial: str = "balanced", parent=None):
        super().__init__(parent)
        self._options = options or ["performance", "balanced", "accuracy"]
        self._buttons: dict[str, QPushButton] = {}
        self.setStyleSheet(
            "background-color: rgba(10, 13, 19, 0.85); "
            "border: 1px solid rgba(255, 255, 255, 0.11); border-radius: 9px; padding: 2px;"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(3)

        for opt in self._options:
            btn = QPushButton(opt.capitalize())
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background: transparent; border: none; border-radius: 6px; "
                "padding: 5px 8px; font-size: 11px; font-weight: 600; color: #8E97A6; }"
                "QPushButton:hover { color: #F3F5F8; }"
                "QPushButton:checked { background: rgba(79, 140, 255, 0.28); "
                "border: 1px solid rgba(79, 140, 255, 0.55); color: #FFFFFF; }"
            )
            btn.clicked.connect(lambda _=False, k=opt: self._select(k))
            self._buttons[opt] = btn
            lay.addWidget(btn)

        self.setCurrent(initial)

    def _select(self, key: str) -> None:
        self.setCurrent(key)
        self.presetSelected.emit(key)

    def setCurrent(self, key: str) -> None:
        lk = key.lower()
        for k, b in self._buttons.items():
            b.blockSignals(True)
            b.setChecked(k == lk)
            b.blockSignals(False)


class MetricReadout(QFrame):
    """Compact glass metric tile with label, tabular numeric readout, and subtle bar."""

    def __init__(self, label: str, max_range: int = 100, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            "QFrame { background-color: rgba(255, 255, 255, 0.04); "
            "border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 7, 9, 7)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.lbl_name = QLabel(label)
        self.lbl_name.setStyleSheet("font-size: 10px; color: #8E97A6; border: none;")
        self.lbl_val = QLabel("--")
        self.lbl_val.setStyleSheet(
            "font-family: 'Cascadia Code', 'Consolas', monospace; "
            "font-size: 12px; font-weight: 700; color: #F3F5F8; border: none;"
        )
        top.addWidget(self.lbl_name)
        top.addStretch()
        top.addWidget(self.lbl_val)

        self.bar = QProgressBar()
        self.bar.setRange(0, max_range)
        self.bar.setFixedHeight(4)
        self.bar.setValue(0)

        lay.addLayout(top)
        lay.addWidget(self.bar)

    def set_value(self, text: str, bar_val: float) -> None:
        self.lbl_val.setText(text)
        self.bar.setValue(int(max(0, min(self.bar.maximum(), round(bar_val)))))
