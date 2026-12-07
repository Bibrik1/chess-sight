"""Demo window: renders a chess.com-like board and auto-plays a game.

Used for end-to-end testing of capture -> recognition -> engine -> overlay.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import chess
import cv2
from PyQt6.QtCore import QRectF, QTimer, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from synth import render_board  # noqa: E402

TITLE = "Chess Sight Test Board"
BOARD_X = 40
BOARD_Y = 72
BOARD_SIZE = 640
CLIENT_W = 900
CLIENT_H = 760

MOVES = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
    "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8",
]
MOVE_INTERVAL_MS = 2200
RESTART_DELAY_MS = 5000


class DemoWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setFixedSize(CLIENT_W, CLIENT_H)
        self.board = chess.Board()
        self.index = 0
        self.sans: list[str] = []
        self._last_move: chess.Move | None = None
        self._done = False
        self._pixmap = self._render()

        self.timer = QTimer(self)
        self.timer.setInterval(MOVE_INTERVAL_MS)
        self.timer.timeout.connect(self.play_next)
        self.timer.start()

    def _render(self) -> QPixmap:
        image = render_board(
            self.board.fen(), BOARD_SIZE, theme_idx=0,
            flipped=False, hats=False, highlights=False,
            last_move=self._last_move, seed=2000 + self.index,
        )
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        qimage = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(qimage)

    def play_next(self) -> None:
        if self.index >= len(MOVES):
            self.timer.stop()
            self._done = True
            self.update()
            QTimer.singleShot(RESTART_DELAY_MS, self.restart)
            return
        uci = MOVES[self.index]
        move = chess.Move.from_uci(uci)
        san = self.board.san(move)
        self.board.push(move)
        self.sans.append(san)
        self._last_move = move
        self.index += 1
        self._pixmap = self._render()
        print(f"{self.index:02d} {san}", flush=True)
        self.update()

    def restart(self) -> None:
        self.board = chess.Board()
        self.index = 0
        self.sans.clear()
        self._last_move = None
        self._done = False
        self._pixmap = self._render()
        print("-- new game --", flush=True)
        self.timer.start()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(30, 31, 34))

        painter.setPen(QColor(232, 232, 232))
        title_font = QFont("Segoe UI", 13)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.drawText(QRectF(BOARD_X, 14, 520, 30),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         "Chess Sight — тестовая доска")
        painter.setPen(QColor(150, 155, 165))
        painter.setFont(QFont("Segoe UI", 9))
        painter.drawText(QRectF(BOARD_X, 42, 560, 22),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         "Автоигра · 1.e4 e5 2.Nf3 Nc6 3.Bb5 a6" if not self._done else "Партия завершена, рестарт…")

        painter.drawPixmap(BOARD_X, BOARD_Y, self._pixmap)
        painter.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        painter.drawRect(BOARD_X - 1, BOARD_Y - 1, BOARD_SIZE + 2, BOARD_SIZE + 2)

        panel = QRectF(BOARD_X + BOARD_SIZE + 18, BOARD_Y, 170, BOARD_SIZE)
        painter.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
        painter.setBrush(QColor(22, 23, 26))
        painter.drawRoundedRect(panel, 10, 10)
        painter.setPen(QColor(190, 195, 205))
        header = QFont("Segoe UI", 9)
        header.setBold(True)
        painter.setFont(header)
        painter.drawText(QRectF(panel.left() + 12, panel.top() + 8, 140, 20),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         "Ходы")
        painter.setFont(QFont("Consolas", 9))
        y = panel.top() + 34
        for i in range(0, len(self.sans), 2):
            white = self.sans[i]
            black = self.sans[i + 1] if i + 1 < len(self.sans) else ""
            painter.setPen(QColor(215, 218, 224))
            painter.drawText(QRectF(panel.left() + 12, y, 145, 18),
                             int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                             f"{i // 2 + 1}. {white:6s} {black}")
            y += 18
        painter.end()


def main() -> None:
    app = QApplication(sys.argv)
    window = DemoWindow()
    window.move(160, 140)
    window.show()
    window.raise_()
    window.activateWindow()
    print(f"demo window ready: {TITLE}", flush=True)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
