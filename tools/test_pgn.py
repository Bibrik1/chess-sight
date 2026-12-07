"""Offscreen test of the PGN review dialog and analyzer."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from chess_sight.config import AppConfig  # noqa: E402
from chess_sight.pgn import PgnReviewDialog  # noqa: E402


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    app = QApplication(sys.argv)
    config = AppConfig()
    config.engine.pgn_depth = 10
    config.engine.pgn_movetime_ms = 150

    dialog = PgnReviewDialog(ROOT / "samples" / "test_game.pgn", config)
    dialog.show()
    deadline = time.monotonic() + 90.0
    while dialog.report is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.03)
    if dialog.report is None:
        print("status:", dialog.status.text())
        raise SystemExit("PGN analysis did not finish")

    report = dialog.report
    print(f"positions={report.positions} records={len(report.records)} elapsed={report.elapsed:.1f}s")
    for record in report.records:
        print(f"  {record.ply // 2 + 1}{'.' if record.mover else '...'} {record.san:7s} "
              f"{record.symbol:2s} {record.label:12s} {record.eval_text}")
    print("white accuracy:", report.white_accuracy)
    print("black accuracy:", report.black_accuracy)
    print("counts:", report.counts)
    print("table rows:", dialog.table.rowCount())

    assert len(report.records) == 7, len(report.records)
    assert dialog.table.rowCount() == 4
    assert report.records[-1].quality == "best", report.records[-1].quality
    nf6 = report.records[5]
    assert nf6.quality in ("mistake", "blunder"), f"Nf6 quality: {nf6.quality}"
    assert report.white_accuracy is not None and report.black_accuracy is not None

    app.processEvents()
    pixmap = dialog.grab()
    out = ROOT / "samples" / "pgn_review.png"
    pixmap.save(str(out))
    print("saved", out, pixmap.width(), pixmap.height())
    dialog.reject()
    print("PGN TEST PASSED")


if __name__ == "__main__":
    main()
