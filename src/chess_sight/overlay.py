"""Click-through Qt overlay: evaluation bar, candidate arrows, move history."""
from __future__ import annotations

import math

import chess
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QApplication, QWidget

from .classify import format_eval, win_prob_white
from .config import OverlayConfig
from .geometry import BoardGeometry
from .icons import paint_quality_icon
from .models import AnalysisSnapshot, Line, MoveRecord

ARROW_COLORS = (
    QColor(129, 182, 76, 240),
    QColor(64, 158, 255, 215),
    QColor(255, 170, 60, 200),
    QColor(196, 120, 255, 185),
)
ARROW_WIDTHS = (0.165, 0.125, 0.105, 0.095)
WHITE_PIECE = QColor(246, 246, 246)
BLACK_PIECE = QColor(46, 46, 46)


def _qcolor(hex_color: str, alpha: int = 255) -> QColor:
    color = QColor(hex_color)
    color.setAlpha(alpha)
    return color


class Overlay(QWidget):
    def __init__(self, config: OverlayConfig):
        super().__init__()
        self.config = config
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._board = QRectF()
        self._flipped = False
        self._panel_left = False
        self._lines: tuple[Line, ...] = ()
        self._depth = 0
        self._history: list[MoveRecord] = []
        self._quality: MoveRecord | None = None
        self._last_move: chess.Move | None = None
        self._status = ""
        self._visible = True

    # ------------------------------------------------------------------ setup
    def place(self, board_screen: QRectF, flipped: bool) -> None:
        """Position the overlay around a board rectangle given in screen pixels."""
        screen = QApplication.screenAt(board_screen.center().toPoint())
        if screen is None:
            screen = QApplication.primaryScreen()
        avail = QRectF(screen.availableGeometry()) if screen is not None else QRectF(0, 0, 1920, 1080)

        panel_w = 300.0 if self.config.show_history else 0.0
        right_space = avail.right() - board_screen.right()
        panel_left = bool(panel_w) and right_space < panel_w + 18.0
        if panel_left:
            left_ext = panel_w + 20.0
            right_ext = 28.0 if self.config.show_eval_bar else 10.0
        else:
            left_ext = 28.0 if self.config.show_eval_bar else 10.0
            right_ext = panel_w + 20.0 if panel_w else 10.0
        top_ext = 12.0

        rect = QRectF(
            board_screen.left() - left_ext,
            board_screen.top() - top_ext,
            board_screen.width() + left_ext + right_ext,
            board_screen.height() + top_ext + 28.0,
        )
        if rect.left() < avail.left():
            rect.moveLeft(avail.left())
        if rect.right() > avail.right():
            rect.moveRight(avail.right())
        if rect.top() < avail.top():
            rect.moveTop(avail.top())
        if rect.bottom() > avail.bottom():
            rect.moveBottom(avail.bottom())

        self._panel_left = panel_left
        self._board = board_screen.translated(-rect.topLeft())
        self._flipped = flipped
        target = rect.toRect()
        if self.geometry() != target:
            self.setGeometry(target)
        if self._visible and not self.isVisible():
            self.show()
        self.raise_()
        self.update()

    def set_visible_overlay(self, visible: bool) -> None:
        self._visible = visible
        if visible and not self._board.isEmpty():
            self.show()
            self.raise_()
        else:
            self.hide()

    # ------------------------------------------------------------------- data
    def set_analysis(self, snapshot: AnalysisSnapshot) -> None:
        self._lines = snapshot.lines
        self._depth = snapshot.depth
        self.update()

    def set_history(self, records: list[MoveRecord]) -> None:
        self._history = list(records)
        # Keep the quality badge and last-move highlight in sync when a record
        # is updated in place after a deeper Stockfish snapshot arrives.
        self._quality = self._history[-1] if self._history else None
        self._last_move = self._quality.move if self._quality is not None else None
        self.update()

    def add_record(self, record: MoveRecord) -> None:
        self._history.append(record)
        self._quality = record
        self._last_move = record.move
        self.update()

    def reset(self) -> None:
        self._lines = ()
        self._depth = 0
        self._history.clear()
        self._quality = None
        self._last_move = None
        self._status = ""
        self.update()

    def set_status(self, text: str) -> None:
        if text != self._status:
            self._status = text
            self.update()

    # ------------------------------------------------------------------ paint
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._board.isEmpty():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        try:
            board = self._board
            geom = BoardGeometry(board.x(), board.y(), board.width(), board.height(), self._flipped)
            if self._last_move is not None:
                self._paint_last_move(painter, geom)
            if self.config.show_arrows and self._lines:
                self._paint_arrows(painter, geom)
            if self.config.show_eval_bar:
                self._paint_eval_bar(painter, board)
            if self.config.show_history:
                self._paint_panel(painter, board)
            if self.config.show_quality and self._quality is not None:
                self._paint_move_badge(painter, geom)
        finally:
            painter.end()

    def _paint_last_move(self, painter: QPainter, geom: BoardGeometry) -> None:
        assert self._last_move is not None
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 214, 64, 42))
        for square in (self._last_move.from_square, self._last_move.to_square):
            row, col = geom.square_to_rc(square)
            painter.drawRect(QRectF(
                geom.left + col * geom.cell,
                geom.top + row * geom.cell,
                geom.cell,
                geom.cell,
            ))
        painter.restore()

    def _paint_arrows(self, painter: QPainter, geom: BoardGeometry) -> None:
        count = max(1, min(int(self.config.arrow_count), len(self._lines), len(ARROW_COLORS)))
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(count - 1, -1, -1):
            line = self._lines[index]
            if not line.pv:
                continue
            move = line.pv[0]
            start = QPointF(*geom.square_center(move.from_square))
            end = QPointF(*geom.square_center(move.to_square))
            width = max(4.0, geom.cell * ARROW_WIDTHS[min(index, len(ARROW_WIDTHS) - 1)])
            polygon = self._arrow_polygon(start, end, width)
            if polygon is None:
                continue
            painter.setBrush(ARROW_COLORS[index])
            painter.drawPolygon(polygon)
        painter.restore()

    @staticmethod
    def _arrow_polygon(start: QPointF, end: QPointF, width: float) -> QPolygonF | None:
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        length = math.hypot(dx, dy)
        if length < 2.0:
            return None
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        head_len = min(length * 0.38, width * 2.4)
        head_w = width * 2.05
        sx = end.x() - ux * head_len
        sy = end.y() - uy * head_len
        half = width / 2.0
        head_half = head_w / 2.0
        return QPolygonF([
            QPointF(start.x() + nx * half, start.y() + ny * half),
            QPointF(sx + nx * half, sy + ny * half),
            QPointF(sx + nx * head_half, sy + ny * head_half),
            QPointF(end.x(), end.y()),
            QPointF(sx - nx * head_half, sy - ny * head_half),
            QPointF(sx - nx * half, sy - ny * half),
            QPointF(start.x() - nx * half, start.y() - ny * half),
        ])

    def _paint_eval_bar(self, painter: QPainter, board: QRectF) -> None:
        width = 14.0
        if self._panel_left:
            x = board.right() + 9.0
        else:
            x = board.left() - width - 9.0
        bar = QRectF(x, board.top(), width, board.height())
        value = 50.0
        line: Line | None = self._lines[0] if self._lines else None
        if line is not None:
            value = win_prob_white(line.score_cp, line.mate)

        painter.save()
        path = QPainterPath()
        path.addRoundedRect(bar, 7.0, 7.0)
        painter.setClipPath(path)
        painter.fillRect(bar, BLACK_PIECE)
        if self._flipped:
            white = QRectF(bar.left(), bar.top(), bar.width(), bar.height() * value / 100.0)
        else:
            white = QRectF(bar.left(), bar.bottom() - bar.height() * value / 100.0,
                           bar.width(), bar.height() * value / 100.0)
        painter.fillRect(white, WHITE_PIECE)
        painter.setClipping(False)
        painter.setPen(QPen(QColor(255, 255, 255, 38), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(bar, 7.0, 7.0)

        if line is not None:
            text = format_eval(line.score_cp, line.mate)
            font = QFont("Segoe UI", 8)
            font.setBold(True)
            painter.setFont(font)
            metrics = QFontMetrics(font)
            pill_w = max(38.0, metrics.horizontalAdvance(text) + 14.0)
            pill = QRectF(bar.center().x() - pill_w / 2.0, bar.bottom() + 4.0, pill_w, 18.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(12, 14, 18, 225))
            painter.drawRoundedRect(pill, 5.0, 5.0)
            painter.setPen(QColor(235, 235, 235))
            painter.drawText(pill, int(Qt.AlignmentFlag.AlignCenter), text)
        painter.restore()

    def _paint_move_badge(self, painter: QPainter, geom: BoardGeometry) -> None:
        """Draw the chess.com-style quality badge at the destination square.

        The badge sits in the upper-right corner of the square where the piece
        landed; the small label next to it explains the icon without having to
        look at the move list.
        """
        record = self._quality
        if record is None or record.quality == "unknown":
            return
        row, col = geom.square_to_rc(record.move.to_square)
        cell = geom.cell
        size = max(14.0, min(cell * 0.34, 44.0))
        right = geom.left + (col + 1) * cell
        top = geom.top + row * cell
        badge = QRectF(right - size * 0.92, top + size * 0.06, size, size)
        if badge.right() > self.width() - 2.0:
            badge.moveRight(self.width() - 2.0)
        if badge.top() < 2.0:
            badge.moveTop(2.0)
        paint_quality_icon(painter, badge, record.quality)

        if not self.config.quality_labels:
            return
        text = record.label
        font = QFont("Segoe UI", 9)
        font.setBold(True)
        metrics = QFontMetrics(font)
        pill_h = max(17.0, min(cell * 0.26, 25.0))
        pill_w = metrics.horizontalAdvance(text) + 16.0
        px = badge.right() + 4.0
        py = badge.center().y() - pill_h / 2.0
        if px + pill_w > self.width() - 4.0:
            px = badge.left() - 4.0 - pill_w
        if px < 4.0:
            px = min(max(4.0, badge.left()), self.width() - pill_w - 4.0)
            py = badge.bottom() + 3.0
        if py < 2.0:
            py = 2.0
        pill = QRectF(px, py, pill_w, pill_h)
        color = QColor(record.color)
        color.setAlpha(238)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 100))
        painter.drawRoundedRect(pill.translated(0, 1.5), pill_h / 2.0, pill_h / 2.0)
        painter.setBrush(color)
        painter.drawRoundedRect(pill, pill_h / 2.0, pill_h / 2.0)
        painter.setFont(font)
        painter.setPen(QColor(16, 16, 16) if color.lightness() > 165 else QColor(255, 255, 255))
        painter.drawText(pill, int(Qt.AlignmentFlag.AlignCenter), text)
        painter.restore()

    def _paint_panel(self, painter: QPainter, board: QRectF) -> None:
        panel_w = 300.0
        if self._panel_left:
            panel = QRectF(board.left() - panel_w - 10.0, board.top(), panel_w, board.height())
        else:
            panel = QRectF(board.right() + 10.0, board.top(), panel_w, board.height())

        painter.save()
        painter.setPen(QPen(QColor(255, 255, 255, 30), 1.0))
        alpha = int(232 * max(0.35, min(1.0, self.config.opacity)))
        painter.setBrush(QColor(14, 16, 20, alpha))
        painter.drawRoundedRect(panel, 12.0, 12.0)
        painter.setClipRect(panel.adjusted(1, 1, -1, -1))

        title_font = QFont("Segoe UI", 10)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor(232, 232, 232))
        painter.drawText(
            QRectF(panel.left() + 14, panel.top() + 8, 160, 20),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            "Chess Sight",
        )
        info_font = QFont("Segoe UI", 8)
        painter.setFont(info_font)
        painter.setPen(QColor(150, 155, 165))
        depth_text = f"глубина {self._depth}" if self._depth else "ожидание"
        painter.drawText(
            QRectF(panel.right() - 110, panel.top() + 8, 96, 20),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            depth_text,
        )
        painter.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        painter.drawLine(
            QPointF(panel.left() + 12, panel.top() + 34),
            QPointF(panel.right() - 12, panel.top() + 34),
        )

        line_h = 20.0
        footer_h = 52.0
        rows_top = panel.top() + 42.0
        max_rows = max(1, int((panel.height() - footer_h - 48.0) / line_h))
        records = self._history[-max_rows:]

        move_font = QFont("Segoe UI", 9)
        san_font = QFont("Segoe UI", 9)
        san_font.setBold(True)
        eval_font = QFont("Consolas", 9)
        label_font = QFont("Segoe UI", 8)

        if not records:
            painter.setFont(QFont("Segoe UI", 9))
            painter.setPen(QColor(150, 155, 165))
            painter.drawText(
                QRectF(panel.left() + 14, rows_top, panel.width() - 28, 60),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
                "Сделайте ход на доске — здесь появится оценка каждого хода.",
            )
        else:
            for index, record in enumerate(records):
                y = rows_top + index * line_h
                row = QRectF(panel.left() + 12, y, panel.width() - 24, line_h)
                number = f"{record.ply // 2 + 1}{'.' if record.mover == chess.WHITE else '…'}"
                painter.setFont(move_font)
                painter.setPen(QColor(135, 140, 150))
                painter.drawText(
                    QRectF(row.left(), row.top(), 28, row.height()),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    number,
                )
                painter.setFont(san_font)
                painter.setPen(QColor(240, 240, 240) if record.mover == chess.WHITE else QColor(198, 202, 210))
                painter.drawText(
                    QRectF(row.left() + 28, row.top(), 62, row.height()),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    record.san,
                )
                icon_size = min(17.0, row.height() - 3.0)
                icon_rect = QRectF(
                    row.left() + 94, row.center().y() - icon_size / 2.0,
                    icon_size, icon_size,
                )
                paint_quality_icon(painter, icon_rect, record.quality,
                                   border=False, shadow=False)
                painter.setFont(label_font)
                painter.setPen(QColor(record.color))
                painter.drawText(
                    QRectF(row.left() + 114, row.top(), 116, row.height()),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    record.label,
                )
                painter.setFont(eval_font)
                painter.setPen(QColor(210, 214, 220))
                painter.drawText(
                    QRectF(row.right() - 54, row.top(), 54, row.height()),
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    record.eval_text,
                )

        footer_y = panel.bottom() - footer_h
        painter.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
        painter.drawLine(
            QPointF(panel.left() + 12, footer_y),
            QPointF(panel.right() - 12, footer_y),
        )
        accuracies = [r.accuracy for r in self._history if r.accuracy is not None]
        footer_font = QFont("Segoe UI", 8)
        painter.setFont(footer_font)
        painter.setPen(QColor(160, 165, 175))
        if accuracies:
            accuracy = sum(accuracies) / len(accuracies)
            painter.drawText(
                QRectF(panel.left() + 14, footer_y + 4, 130, 18),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                f"Точность: {accuracy:.1f}%",
            )
        status = self._status or ("Анализ включён" if self._lines else "Ожидание позиции")
        painter.setPen(QColor(210, 160, 90) if self._status else QColor(130, 136, 146))
        painter.drawText(
            QRectF(panel.left() + 14, footer_y + 22, panel.width() - 28, 26),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            status,
        )
        painter.restore()
