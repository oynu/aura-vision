"""
vision/ui/icons.py
Consistent programmatic vector stroke icons rendered with QPainter (zero emoji clutter).
"""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap


def make_icon(name: str, color: str = "#CBD5E1", size: int = 16) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color), 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)

    s = float(size)
    m = 2.5

    if name == "overview":
        h = (s - 2 * m - 2.0) / 2.0
        p.drawRoundedRect(QRectF(m, m, h, h), 1.5, 1.5)
        p.drawRoundedRect(QRectF(m + h + 2.0, m, h, h), 1.5, 1.5)
        p.drawRoundedRect(QRectF(m, m + h + 2.0, h, h), 1.5, 1.5)
        p.drawRoundedRect(QRectF(m + h + 2.0, m + h + 2.0, h, h), 1.5, 1.5)
    elif name == "face":
        p.drawEllipse(QRectF(m, m, s - 2 * m, s - 2 * m))
        p.drawPoint(QPointF(s * 0.38, s * 0.43))
        p.drawPoint(QPointF(s * 0.62, s * 0.43))
        p.drawArc(QRectF(s * 0.33, s * 0.42, s * 0.34, s * 0.28), 200 * 16, 140 * 16)
    elif name == "body":
        p.drawEllipse(QRectF(s * 0.38, m, s * 0.24, s * 0.24))
        p.drawLine(QPointF(s * 0.50, s * 0.38), QPointF(s * 0.50, s * 0.65))
        p.drawLine(QPointF(s * 0.22, s * 0.46), QPointF(s * 0.78, s * 0.46))
        p.drawLine(QPointF(s * 0.50, s * 0.65), QPointF(s * 0.32, s - m))
        p.drawLine(QPointF(s * 0.50, s * 0.65), QPointF(s * 0.68, s - m))
    elif name == "hand":
        p.drawRoundedRect(QRectF(s * 0.30, s * 0.45, s * 0.40, s * 0.38), 2.5, 2.5)
        for fx in (0.32, 0.44, 0.56, 0.68):
            p.drawLine(QPointF(s * fx, s * 0.45), QPointF(s * fx, s * 0.22))
        p.drawLine(QPointF(s * 0.30, s * 0.62), QPointF(s * 0.18, s * 0.48))
    elif name == "objects":
        p.drawRoundedRect(QRectF(m, m, s - 2 * m, s - 2 * m), 2.0, 2.0)
        p.drawLine(QPointF(s * 0.35, s * 0.50), QPointF(s * 0.65, s * 0.50))
        p.drawLine(QPointF(s * 0.50, s * 0.35), QPointF(s * 0.50, s * 0.65))
    elif name == "learning":
        p.drawRoundedRect(QRectF(m, m + 1.0, s - 2 * m, s - 2 * m - 1.0), 2.0, 2.0)
        p.drawLine(QPointF(s * 0.50, s * 0.35), QPointF(s * 0.50, s * 0.70))
        p.drawLine(QPointF(s * 0.32, s * 0.52), QPointF(s * 0.68, s * 0.52))
    elif name == "gestures":
        p.drawLine(QPointF(s * 0.58, m), QPointF(s * 0.36, s * 0.54))
        p.drawLine(QPointF(s * 0.36, s * 0.54), QPointF(s * 0.56, s * 0.54))
        p.drawLine(QPointF(s * 0.56, s * 0.54), QPointF(s * 0.40, s - m))
    elif name == "performance":
        p.drawArc(QRectF(m, m + 1.0, s - 2 * m, s - 2 * m), 0, 180 * 16)
        p.drawLine(QPointF(s * 0.50, s * 0.68), QPointF(s * 0.70, s * 0.40))
    elif name == "settings":
        p.drawEllipse(QRectF(s * 0.34, s * 0.34, s * 0.32, s * 0.32))
        for ang in (0, 60, 120, 180, 240, 300):
            import math
            r1, r2 = s * 0.24, s * 0.36
            rad = math.radians(ang)
            p.drawLine(
                QPointF(s * 0.5 + r1 * math.cos(rad), s * 0.5 + r1 * math.sin(rad)),
                QPointF(s * 0.5 + r2 * math.cos(rad), s * 0.5 + r2 * math.sin(rad)),
            )
    elif name == "fullscreen":
        p.drawLine(QPointF(m, m + 4), QPointF(m, m))
        p.drawLine(QPointF(m, m), QPointF(m + 4, m))
        p.drawLine(QPointF(s - m - 4, m), QPointF(s - m, m))
        p.drawLine(QPointF(s - m, m), QPointF(s - m, m + 4))
        p.drawLine(QPointF(m, s - m - 4), QPointF(m, s - m))
        p.drawLine(QPointF(m, s - m), QPointF(m + 4, s - m))
        p.drawLine(QPointF(s - m - 4, s - m), QPointF(s - m, s - m))
        p.drawLine(QPointF(s - m, s - m), QPointF(s - m, s - m - 4))
    elif name == "pause":
        p.drawLine(QPointF(s * 0.38, m + 1), QPointF(s * 0.38, s - m - 1))
        p.drawLine(QPointF(s * 0.62, m + 1), QPointF(s * 0.62, s - m - 1))
    elif name == "eye":
        p.drawArc(QRectF(m, s * 0.25, s - 2 * m, s * 0.50), 0, 180 * 16)
        p.drawArc(QRectF(m, s * 0.25, s - 2 * m, s * 0.50), 180 * 16, 180 * 16)
        p.drawEllipse(QRectF(s * 0.42, s * 0.42, s * 0.16, s * 0.16))
    elif name == "panel":
        p.drawRoundedRect(QRectF(m, m, s - 2 * m, s - 2 * m), 2.0, 2.0)
        p.drawLine(QPointF(s * 0.64, m), QPointF(s * 0.64, s - m))
    elif name == "camera":
        p.drawRoundedRect(QRectF(m, m + 2.0, s - 2 * m, s - 2 * m - 2.0), 2.5, 2.5)
        p.drawEllipse(QRectF(s * 0.34, s * 0.38, s * 0.32, s * 0.32))
    else:
        p.drawEllipse(QRectF(m, m, s - 2 * m, s - 2 * m))

    p.end()
    return QIcon(pm)
