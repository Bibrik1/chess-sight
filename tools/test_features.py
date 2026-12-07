"""Tests for opening-book labels, brilliant/miss detection, badges and training.

Run with::

    .venv\\Scripts\\python.exe tools\\test_features.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chess  # noqa: E402

from chess_sight.book import OpeningBook  # noqa: E402
from chess_sight.classify import (  # noqa: E402
    classify_move,
    is_sacrifice,
    see_move,
)
from chess_sight.config import ClassifyConfig  # noqa: E402
from chess_sight.models import AnalysisSnapshot, Line, QUALITIES  # noqa: E402
from chess_sight.training import TrainOptions, learn_piece_style  # noqa: E402
from chess_sight.vision import discover_style_dirs  # noqa: E402

BOOK_PATH = ROOT / "assets" / "openings.txt"
START_IMAGE = ROOT / "samples" / "real" / "chesscom_start.png"
MIDGAME_IMAGE = ROOT / "samples" / "real" / "chesscom_midgame.png"
MIDGAME_FEN = "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 0 1"


def snapshot(board: chess.Board, score_cp: int | None,
             mate: int | None = None,
             pv: tuple[chess.Move, ...] = ()) -> AnalysisSnapshot:
    return AnalysisSnapshot(
        fen=board.fen(),
        generation=0,
        lines=(Line(1, score_cp, mate, pv, depth=12),),
        depth=12,
        final=True,
        timestamp=0.0,
    )


def test_book() -> None:
    book = OpeningBook([BOOK_PATH])
    board = chess.Board()
    assert book.contains(board, chess.Move.from_uci("e2e4"))
    assert not book.contains(board, chess.Move.from_uci("h2h4"))
    for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
        board.push_san(san)
    assert book.contains(board, chess.Move.from_uci("a7a6"))
    assert book.line_count >= 90, book.line_count
    # A move that is not in the book after leaving theory is rejected.
    board = chess.Board()
    for san in ("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Nxe4", "d4", "b5", "Bb3", "d5"):
        board.push_san(san)
    assert not book.contains(board, chess.Move.from_uci("h2h3"))
    print(f"book: {book.line_count} lines / {book.position_count} positions")


def test_see() -> None:
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    assert see_move(board, chess.Move.from_uci("e4d5")) == 1.0
    board = chess.Board("4k3/8/8/3q4/4R3/8/8/4K3 w - - 0 1")
    assert see_move(board, chess.Move.from_uci("e4d5")) == 9.0
    print("SEE: simple captures OK")


def test_sacrifice() -> None:
    # Nxe5 is met by dxe5: the knight is lost for a pawn.
    board = chess.Board("4k3/8/3p1p2/4p3/8/5N2/8/4K3 w - - 0 1")
    move = chess.Move.from_uci("f3e5")
    after = board.copy()
    after.push(move)
    assert is_sacrifice(board, after, move, chess.WHITE)
    # Same capture but the pawn is defended by another knight of equal value:
    # the exchange is balanced, so it is not a sacrifice.
    board = chess.Board("4k3/8/5n2/4p3/8/5N2/8/4K3 w - - 0 1")
    after = board.copy()
    after.push(move)
    assert not is_sacrifice(board, after, move, chess.WHITE)
    print("sacrifice detection: OK")


def test_brilliant() -> None:
    board = chess.Board("4k3/8/3p1p2/4p3/8/5N2/8/4K3 w - - 0 1")
    move = chess.Move.from_uci("f3e5")
    after = board.copy()
    after.push(move)
    before_snap = snapshot(board, 100, pv=(move,))
    after_snap = snapshot(after, 80)
    record = classify_move(before_snap, after_snap, move, board, after, ClassifyConfig())
    assert record.quality == "brilliant", record.quality
    print("brilliant: OK")


def test_miss() -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    best = chess.Move.from_uci("a1a8")
    blunder = chess.Move.from_uci("a1a2")
    after = board.copy()
    after.push(blunder)
    before_snap = snapshot(board, None, mate=2, pv=(best,))
    after_snap = snapshot(after, -150)
    record = classify_move(before_snap, after_snap, blunder, board, after, ClassifyConfig())
    assert record.quality == "miss", record.quality
    print("miss: OK")


def test_badges() -> None:
    from PyQt6.QtWidgets import QApplication
    from chess_sight.icons import quality_pixmap

    app = QApplication.instance() or QApplication([])
    for key in QUALITIES:
        pixmap = quality_pixmap(key, 24)
        assert not pixmap.isNull(), key
        image = pixmap.toImage()
        opaque = sum(
            1 for y in range(image.height()) for x in range(image.width())
            if image.pixelColor(x, y).alpha() > 0
        )
        assert opaque > 10, (key, opaque)
    app.processEvents()
    print(f"badges: {len(QUALITIES)} icons OK")


def test_training() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="chess-sight-train-test-"))
    try:
        result = learn_piece_style(TrainOptions(
            images=[START_IMAGE], name="unit", out=tmp, force=True,
            save_debug=False,
        ))
        assert result.fallback == [], result.fallback
        assert result.accuracy is not None and result.accuracy >= 0.95, result.accuracy
        assert all(result.samples[code] > 0 for code in result.samples), result.samples
        assert (result.out_dir / "contact_sheet.png").exists()

        # FEN sidecar gives exact labels for a mid-game screenshot.
        image = tmp / "midgame.png"
        shutil.copyfile(MIDGAME_IMAGE, image)
        image.with_suffix(".fen").write_text(MIDGAME_FEN, encoding="utf-8")
        result = learn_piece_style(TrainOptions(
            images=[image], name="unit_fen", out=tmp, force=True,
            save_debug=False, self_train=False,
        ))
        assert result.accuracy is not None and result.accuracy >= 0.95, result.accuracy

        styles = discover_style_dirs(tmp)
        assert {path.name for path in styles} >= {"unit", "unit_fen"}, styles
        print(f"training: accuracy {result.accuracy:.1%}, styles={[p.name for p in styles]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    test_book()
    test_see()
    test_sacrifice()
    test_brilliant()
    test_miss()
    test_badges()
    test_training()
    print("ALL FEATURE TESTS PASSED")


if __name__ == "__main__":
    main()
