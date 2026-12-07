"""Vector move-quality badges drawn in the chess.com style.

The badges are deliberately self-contained (no image files): a coloured disc
with a white star / check / book / thumbs-up, or the familiar ``!!``, ``!``,
``?!``, ``?``, ``??`` and ``X`` glyphs.
"""
from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

from .models import QUALITIES


def _text_color(color: QColor) -> QColor:
    return QColor(18, 18, 20) if color.lightness() > 170 else QColor(255, 255, 255)


def _star(painter: QPainter, center: QPointF, radius: float) -> None:
    points: list[QPointF] = []
    for index in range(10):
        angle = -90.0 + index * 36.0
        length = radius if index % 2 == 0 else radius * 0.44
        import math
        radians = math.radians(angle)
        points.append(QPointF(
            center.x() + math.cos(radians) * length,
            center.y() + math.sin(radians) * length,
        ))
    painter.drawPolygon(QPolygonF(points))


def _check(painter: QPainter, center: QPointF, radius: float) -> None:
    path = QPainterPath(QPointF(center.x() - radius * 0.52, center.y() + radius * 0.02))
    path.lineTo(center.x() - radius * 0.12, center.y() + radius * 0.42)
    path.lineTo(center.x() + radius * 0.56, center.y() - radius * 0.45)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(painter.pen().color(), max(1.8, radius * 0.30),
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.drawPath(path)


def _cross(painter: QPainter, center: QPointF, radius: float) -> None:
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(painter.pen().color(), max(1.8, radius * 0.30),
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(
        QPointF(center.x() - radius * 0.42, center.y() - radius * 0.42),
        QPointF(center.x() + radius * 0.42, center.y() + radius * 0.42),
    )
    painter.drawLine(
        QPointF(center.x() + radius * 0.42, center.y() - radius * 0.42),
        QPointF(center.x() - radius * 0.42, center.y() + radius * 0.42),
    )


def _book(painter: QPainter, center: QPointF, radius: float) -> None:
    left = QPainterPath(QPointF(center.x() - radius * 0.62, center.y() - radius * 0.40))
    left.lineTo(center.x() - radius * 0.04, center.y() - radius * 0.24)
    left.lineTo(center.x() - radius * 0.04, center.y() + radius * 0.48)
    left.lineTo(center.x() - radius * 0.62, center.y() + radius * 0.32)
    left.closeSubpath()
    right = QPainterPath(QPointF(center.x() + radius * 0.62, center.y() - radius * 0.40))
    right.lineTo(center.x() + radius * 0.04, center.y() - radius * 0.24)
    right.lineTo(center.x() + radius * 0.04, center.y() + radius * 0.48)
    right.lineTo(center.x() + radius * 0.62, center.y() + radius * 0.32)
    right.closeSubpath()
    painter.setPen(QPen(painter.pen().color(), max(1.0, radius * 0.10)))
    painter.drawPath(left)
    painter.drawPath(right)
    painter.drawLine(
        QPointF(center.x() - radius * 0.04, center.y() - radius * 0.24),
        QPointF(center.x() + radius * 0.04, center.y() - radius * 0.24),
    )


def _thumb_up(painter: QPainter, center: QPointF, radius: float) -> None:
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(painter.pen().color(), max(1.5, radius * 0.18),
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    body = QPainterPath(QPointF(center.x() - radius * 0.50, center.y() + radius * 0.30))
    body.lineTo(center.x() + radius * 0.05, center.y() + radius * 0.30)
    body.lineTo(center.x() + radius * 0.36, center.y() + radius * 0.52)
    body.lineTo(center.x() + radius * 0.36, center.y() + radius * 0.06)
    body.lineTo(center.x() + radius * 0.06, center.y() + radius * 0.06)
    body.lineTo(center.x() - radius * 0.02, center.y() - radius * 0.30)
    body.quadTo(center.x() - radius * 0.06, center.y() - radius * 0.52,
                center.x() + radius * 0.12, center.y() - radius * 0.52)
    body.lineTo(center.x() + radius * 0.20, center.y() - radius * 0.08)
    body.lineTo(center.x() + radius * 0.48, center.y() - radius * 0.08)
    body.quadTo(center.x() + radius * 0.58, center.y() - radius * 0.06,
                center.x() + radius * 0.52, center.y() + radius * 0.12)
    body.lineTo(center.x() + radius * 0.40, center.y() + radius * 0.52)
    body.lineTo(center.x() - radius * 0.50, center.y() + radius * 0.52)
    body.closeSubpath()
    painter.drawPath(body)
    painter.drawLine(
        QPointF(center.x() - radius * 0.52, center.y() + radius * 0.08),
        QPointF(center.x() - radius * 0.52, center.y() + radius * 0.50),
    )


def paint_quality_icon(painter: QPainter, rect: QRectF, key: str,
                       *, border: bool = True, shadow: bool = True) -> None:
    """Paint one circular move-quality badge inside ``rect``."""
    quality = QUALITIES.get(key, QUALITIES["unknown"])
    size = min(rect.width(), rect.height())
    if size <= 2.0:
        return
    center = rect.center()
    radius = size * 0.5
    color = QColor(quality.color)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if shadow:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 80))
        painter.drawEllipse(QPointF(center.x(), center.y() + max(1.0, size * 0.035)),
                            radius * 0.96, radius * 0.96)
    if border:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(20, 22, 26, 235))
        painter.drawEllipse(center, radius * 0.98, radius * 0.98)
        painter.setBrush(QColor(255, 255, 255, 220))
        painter.drawEllipse(center, radius * 0.88, radius * 0.88)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawEllipse(center, radius * 0.78, radius * 0.78)

    text_color = _text_color(color)
    painter.setPen(QPen(text_color))
    painter.setBrush(text_color)
    inner = radius * 0.58
    if key == "best":
        _star(painter, center, inner)
    elif key == "excellent":
        _check(painter, center, inner)
    elif key == "good":
        _thumb_up(painter, center, inner)
    elif key == "book":
        _book(painter, center, inner)
    elif key == "miss":
        _cross(painter, center, inner)
    else:
        text = quality.symbol or "…"
        if len(text) == 1:
            font_size = max(6.0, inner * 1.55)
        elif len(text) == 2:
            font_size = max(6.0, inner * 1.18)
        else:
            font_size = max(6.0, inner * 0.95)
        font = QFont("Segoe UI", 1)
        font.setPixelSize(max(6, int(round(font_size))))
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QRectF(
            center.x() - radius, center.y() - radius, size, size,
        ), int(Qt.AlignmentFlag.AlignCenter), text)
    painter.restore()


def quality_pixmap(key: str, size: int = 18) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        paint_quality_icon(painter, QRectF(0, 0, size, size), key, border=True, shadow=False)
    finally:
        painter.end()
    return pixmap


def quality_icon(key: str, size: int = 18) -> QIcon:
    return QIcon(quality_pixmap(key, size))
