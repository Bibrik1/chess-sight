"""Board calibration: pick the game window, grab a frame, select the 8x8 board."""
from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .capture import grab_window_frame, is_window, list_windows, window_title
from .config import AppConfig, BoardConfig
from .game import board_from_grid
from .geometry import BoardGeometry
from .vision import Recognizer, UNKNOWN

HINT = "Выделите мышью область 8×8 клеток — без рамки и координат."


class FrameView(QWidget):
    selectionChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(720, 460)
        self.setMouseTracking(True)
        self._pixmap: QPixmap | None = None
        self._selection = QRectF()
        self._grid: tuple[tuple[str | None, ...], ...] | None = None
        self._image_rect = QRectF()
        self._scale = 1.0
        self._drag_origin: QPointF | None = None

    # ---------------------------------------------------------------- data
    def set_frame(self, frame_bgra: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgra[:, :, :3], cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(image)
        self._grid = None
        self.update()

    def frame_size(self) -> tuple[int, int]:
        if self._pixmap is None:
            return 0, 0
        return self._pixmap.width(), self._pixmap.height()

    def set_selection(self, rect: QRectF) -> None:
        if self._pixmap is None:
            return
        rect = rect.normalized().intersected(QRectF(0, 0, self._pixmap.width(), self._pixmap.height()))
        self._selection = rect
        self.update()

    def selection(self) -> QRectF:
        return QRectF(self._selection)

    def set_grid(self, grid: tuple[tuple[str | None, ...], ...] | None) -> None:
        self._grid = grid
        self.update()

    # ------------------------------------------------------------ geometry
    def _recalc(self) -> None:
        if self._pixmap is None:
            self._image_rect = QRectF()
            self._scale = 1.0
            return
        pw = self._pixmap.width()
        ph = self._pixmap.height()
        scale = min(self.width() / max(1, pw), self.height() / max(1, ph))
        w = pw * scale
        h = ph * scale
        self._image_rect = QRectF((self.width() - w) / 2.0, (self.height() - h) / 2.0, w, h)
        self._scale = scale

    def _view_to_frame(self, point: QPointF) -> QPointF:
        if self._scale <= 0:
            return QPointF(0, 0)
        x = (point.x() - self._image_rect.left()) / self._scale
        y = (point.y() - self._image_rect.top()) / self._scale
        if self._pixmap is not None:
            x = min(max(0.0, x), float(self._pixmap.width()))
            y = min(max(0.0, y), float(self._pixmap.height()))
        return QPointF(x, y)

    def _frame_to_view(self, rect: QRectF) -> QRectF:
        return QRectF(
            self._image_rect.left() + rect.left() * self._scale,
            self._image_rect.top() + rect.top() * self._scale,
            rect.width() * self._scale,
            rect.height() * self._scale,
        )

    # -------------------------------------------------------------- events
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._recalc()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._pixmap is None:
            return
        if not self._image_rect.contains(event.position()):
            return
        self._drag_origin = self._view_to_frame(event.position())
        self._selection = QRectF(self._drag_origin, self._drag_origin)
        self._grid = None
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_origin is None:
            return
        current = self._view_to_frame(event.position())
        self._selection = QRectF(self._drag_origin, current).normalized()
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag_origin is None or event.button() != Qt.MouseButton.LeftButton:
            return
        current = self._view_to_frame(event.position())
        self._selection = QRectF(self._drag_origin, current).normalized()
        self._drag_origin = None
        if self._selection.width() >= 40 and self._selection.height() >= 40:
            self.selectionChanged.emit()
        self.update()

    # --------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(24, 26, 30))
        self._recalc()
        if self._pixmap is None:
            painter.setPen(QColor(140, 145, 155))
            painter.setFont(QFont("Segoe UI", 11))
            painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter),
                             "Выберите окно игры и нажмите «Снимок»")
            painter.end()
            return

        painter.drawPixmap(self._image_rect, self._pixmap, QRectF(self._pixmap.rect()))
        painter.setPen(QPen(QColor(255, 255, 255, 40), 1.0))
        painter.drawRect(self._image_rect)

        if self._selection.width() > 2 and self._selection.height() > 2:
            view_rect = self._frame_to_view(self._selection)
            painter.fillRect(view_rect, QColor(64, 158, 255, 46))
            painter.setPen(QPen(QColor(90, 180, 255), 2.0))
            painter.drawRect(view_rect)

            painter.save()
            painter.setClipRect(view_rect)
            painter.setPen(QPen(QColor(255, 255, 255, 90), 1.0))
            for i in range(1, 8):
                x = view_rect.left() + view_rect.width() * i / 8.0
                y = view_rect.top() + view_rect.height() * i / 8.0
                painter.drawLine(QPointF(x, view_rect.top()), QPointF(x, view_rect.bottom()))
                painter.drawLine(QPointF(view_rect.left(), y), QPointF(view_rect.right(), y))

            if self._grid is not None:
                cell_font = QFont("Segoe UI", 8)
                cell_font.setBold(True)
                painter.setFont(cell_font)
                for row in range(8):
                    for col in range(8):
                        code = self._grid[row][col]
                        if not code or code == UNKNOWN:
                            continue
                        center = QPointF(
                            view_rect.left() + (col + 0.5) * view_rect.width() / 8.0,
                            view_rect.top() + (row + 0.5) * view_rect.height() / 8.0,
                        )
                        text_rect = QRectF(center.x() - 20, center.y() - 9, 40, 18)
                        painter.setPen(QColor(0, 0, 0, 220))
                        painter.drawText(text_rect.translated(1, 1), int(Qt.AlignmentFlag.AlignCenter), code)
                        painter.setPen(QColor(255, 235, 90))
                        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignCenter), code)
            painter.restore()
        painter.end()


class CalibrationDialog(QDialog):
    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.result_board: BoardConfig | None = None
        self._frame: np.ndarray | None = None
        self._recognizer: Recognizer | None = None
        self._flipped = bool(config.board.flipped) if config.board else False
        self._hwnd: int | None = None

        self.setWindowTitle("Chess Sight — калибровка доски")
        self.resize(1120, 780)
        self.setStyleSheet("""
            QDialog { background: #1b1d22; color: #e6e6e6; }
            QLabel { color: #d6d8dd; }
            QComboBox { background: #2a2d34; color: #e6e6e6; border: 1px solid #3a3e47;
                        border-radius: 4px; padding: 4px 8px; }
            QPushButton { background: #2f6fed; color: white; border: none; border-radius: 5px;
                          padding: 7px 14px; font-weight: 600; }
            QPushButton:hover { background: #3d7df5; }
            QPushButton:disabled { background: #3a3e47; color: #8a8f99; }
            QPushButton#secondary { background: #343841; }
            QPushButton#secondary:hover { background: #3f4450; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        window_row = QHBoxLayout()
        window_row.addWidget(QLabel("Окно игры:"))
        self.window_combo = QComboBox()
        self.window_combo.setMinimumWidth(560)
        window_row.addWidget(self.window_combo, 1)
        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.setObjectName("secondary")
        self.refresh_button.clicked.connect(self.refresh_windows)
        window_row.addWidget(self.refresh_button)
        self.grab_button = QPushButton("Снимок")
        self.grab_button.clicked.connect(self.grab_frame)
        window_row.addWidget(self.grab_button)
        root.addLayout(window_row)

        self.view = FrameView()
        self.view.selectionChanged.connect(self.preview)
        root.addWidget(self.view, 1)

        hint = QLabel(HINT + "  Клавиша F переворачивает доску, Enter подтверждает.")
        hint.setStyleSheet("color: #9aa0aa;")
        root.addWidget(hint)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Чей ход:"))
        self.turn_combo = QComboBox()
        self.turn_combo.addItem("Авто", "auto")
        self.turn_combo.addItem("Белые", "white")
        self.turn_combo.addItem("Чёрные", "black")
        if config.board:
            index = self.turn_combo.findData(config.board.start_turn)
            if index >= 0:
                self.turn_combo.setCurrentIndex(index)
        self.turn_combo.currentIndexChanged.connect(self.preview)
        controls.addWidget(self.turn_combo)

        self.flip_button = QPushButton("Перевернуть (F)")
        self.flip_button.setObjectName("secondary")
        self.flip_button.clicked.connect(self.toggle_flip)
        controls.addWidget(self.flip_button)

        self.status = QLabel(HINT)
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #a9b0bb;")
        controls.addWidget(self.status, 1)

        cancel = QPushButton("Отмена")
        cancel.setObjectName("secondary")
        cancel.clicked.connect(self.reject)
        controls.addWidget(cancel)
        self.ok_button = QPushButton("Готово")
        self.ok_button.clicked.connect(self.accept)
        controls.addWidget(self.ok_button)
        root.addLayout(controls)

        self.refresh_windows()
        self._restore_previous_selection()

    # ---------------------------------------------------------------- windows
    def refresh_windows(self) -> None:
        previous = self._hwnd
        self.window_combo.clear()
        windows = list_windows()
        for info in windows:
            self.window_combo.addItem(info.label, info.hwnd)
        if not windows:
            self.status.setText("Не найдено видимых окон. Разверните игру и нажмите «Обновить».")
            return
        index = -1
        target = previous or (self.config.board.window_hwnd if self.config.board else None)
        if target:
            for i in range(self.window_combo.count()):
                if int(self.window_combo.itemData(i)) == int(target):
                    index = i
                    break
        if index < 0:
            for i in range(self.window_combo.count()):
                label = self.window_combo.itemText(i).lower()
                if "chess" in label or "lichess" in label or "шахмат" in label:
                    index = i
                    break
        if index < 0:
            index = 0
        self.window_combo.setCurrentIndex(index)

    def _selected_hwnd(self) -> int | None:
        data = self.window_combo.currentData()
        return int(data) if data is not None else None

    def _restore_previous_selection(self) -> None:
        board = self.config.board
        if board is None or board.window_hwnd is None:
            return
        if self._selected_hwnd() != int(board.window_hwnd):
            return
        self.view.set_selection(QRectF(board.x, board.y, board.w, board.h))
        if self.view.selection().width() > 0:
            self.status.setText("Нажмите «Снимок», чтобы обновить кадр, или измените выделение.")

    # ---------------------------------------------------------------- capture
    def grab_frame(self) -> None:
        hwnd = self._selected_hwnd()
        if hwnd is None:
            self.status.setText("Сначала выберите окно игры.")
            return
        if not is_window(hwnd):
            self.status.setText("Окно закрыто. Нажмите «Обновить».")
            return
        self.grab_button.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            frame = grab_window_frame(hwnd, timeout=4.0)
        finally:
            QApplication.restoreOverrideCursor()
            self.grab_button.setEnabled(True)
        if frame is None:
            self.status.setText(
                "Не удалось захватить окно. Убедитесь, что оно не свёрнуто и видимо на экране."
            )
            return
        self._frame = frame
        self._hwnd = hwnd
        self.view.set_frame(frame)
        self.view.set_grid(None)
        self.status.setText(f"Кадр {frame.shape[1]}×{frame.shape[0]}. {HINT}")

        board = self.config.board
        if board is not None and board.window_hwnd == hwnd and board.frame_w and board.frame_h:
            sx = frame.shape[1] / board.frame_w
            sy = frame.shape[0] / board.frame_h
            self.view.set_selection(QRectF(board.x * sx, board.y * sy, board.w * sx, board.h * sy))
            if self.view.selection().width() >= 40:
                self.preview()

    # ---------------------------------------------------------------- preview
    def toggle_flip(self) -> None:
        self._flipped = not self._flipped
        self.preview()

    def preview(self) -> None:
        if self._frame is None:
            return
        selection = self.view.selection()
        if selection.width() < 40 or selection.height() < 40:
            self.view.set_grid(None)
            self.status.setText(HINT)
            return
        if self._recognizer is None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self._recognizer = Recognizer()
            finally:
                QApplication.restoreOverrideCursor()
        geometry = BoardGeometry(
            selection.left(), selection.top(), selection.width(), selection.height(), self._flipped
        )
        observation = self._recognizer.recognize(self._frame, geometry)
        self.view.set_grid(observation.grid)

        unknown = sum(1 for row in observation.grid for cell in row if cell == UNKNOWN)
        pieces = sum(1 for row in observation.grid for cell in row if cell)
        start_turn = self.turn_combo.currentData() or "auto"
        board = board_from_grid(observation.grid, self._flipped, start_turn)
        flip_note = " · перевёрнута" if self._flipped else ""
        if board is None:
            self.status.setText(
                f"Фигур: {pieces}, не распознано: {unknown}{flip_note}. "
                "Позиция невалидна — попробуйте сдвинуть рамку или нажать F."
            )
            self.status.setStyleSheet("color: #ffb74d;")
            return
        self.status.setStyleSheet("color: #9ccc65;")
        self.status.setText(f"Фигур: {pieces}, не распознано: {unknown}{flip_note} · FEN: {board.fen()}")

    # ---------------------------------------------------------------- accept
    def accept(self) -> None:  # noqa: D401
        hwnd = self._hwnd or self._selected_hwnd()
        selection = self.view.selection()
        if hwnd is None or self._frame is None:
            self.status.setText("Сначала сделайте снимок окна.")
            return
        if selection.width() < 80 or selection.height() < 80:
            self.status.setText("Выделение слишком маленькое — обведите доску целиком.")
            return
        title = window_title(hwnd)
        self.result_board = BoardConfig(
            x=int(round(selection.left())),
            y=int(round(selection.top())),
            w=int(round(selection.width())),
            h=int(round(selection.height())),
            flipped=bool(self._flipped),
            window_hwnd=int(hwnd),
            window_title=title,
            frame_w=int(self._frame.shape[1]),
            frame_h=int(self._frame.shape[0]),
            frame_origin="window",
            start_turn=self.turn_combo.currentData() or "auto",
        )
        super().accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_F:
            self.toggle_flip()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)
