"""Offscreen smoke test for the calibration dialog and its preview."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import chess  # noqa: E402
from PyQt6.QtCore import QRectF  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from synth import render_board  # noqa: E402

from chess_sight.calibration import CalibrationDialog  # noqa: E402
from chess_sight.config import AppConfig  # noqa: E402


def main() -> None:
    app = QApplication(sys.argv)
    config = AppConfig()
    dialog = CalibrationDialog(config)
    dialog.resize(1120, 780)

    frame = render_board(chess.STARTING_FEN, 640, theme_idx=0, jitter=True)
    dialog._frame = frame
    dialog._hwnd = 123456
    dialog.view.set_frame(frame)
    dialog.view.set_selection(QRectF(0, 0, 640, 640))
    dialog.preview()
    text = dialog.status.text()
    print("preview:", text)
    assert "FEN:" in text and chess.STARTING_FEN.split()[0] in text, text

    dialog.toggle_flip()
    flipped = dialog.status.text()
    print("flipped:", flipped)
    assert "FEN:" in flipped, flipped

    dialog.show()
    app.processEvents()
    pixmap = dialog.grab()
    out = ROOT / "samples" / "calibration_preview.png"
    pixmap.save(str(out))
    print("saved", out, pixmap.width(), pixmap.height())
    dialog.reject()
    print("CALIBRATION SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
