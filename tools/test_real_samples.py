"""Regression test on real chess.com screenshots stored in samples/real."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_sight.game import GameTracker, MoveEvent, board_from_grid  # noqa: E402
from chess_sight.geometry import BoardGeometry  # noqa: E402
from chess_sight.vision import Recognizer, UNKNOWN  # noqa: E402

SAMPLES = ROOT / "samples" / "real"
CASES = (
    ("chesscom_start.png", False,
     "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"),
    ("chesscom_midgame.png", False,
     "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1"),
    ("chesscom_flipped.png", True,
     "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1"),
    ("chesscom_selected.png", True,
     "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1"),
    ("chesscom_lastmove_settled.png", True,
     "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/3PP3/1BP2N2/PP3PPP/RNBQR1K1"),
)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    recognizer = Recognizer()
    failed = 0
    for name, flipped, expected in CASES:
        path = SAMPLES / name
        image = cv2.imread(str(path))
        if image is None:
            print(f"MISSING {name}")
            failed += 1
            continue
        geometry = BoardGeometry(0, 0, image.shape[1], image.shape[0], flipped)
        observation = recognizer.recognize(image, geometry)
        unknown = sum(1 for row in observation.grid for cell in row if cell == UNKNOWN)
        pieces = sum(1 for row in observation.grid for cell in row if cell)
        board = board_from_grid(observation.grid, flipped, "auto")
        actual = board.fen().split()[0] if board is not None else "<invalid>"
        ok = actual == expected and unknown == 0 and pieces == 32
        print(f"{'OK  ' if ok else 'FAIL'} {name}: pieces={pieces} unknown={unknown}")
        if not ok:
            print(f"     expected {expected}")
            print(f"     actual   {actual}")
            failed += 1

    # Track a real move and an auto-flip between two real screenshots.
    def observe(name: str):
        image = cv2.imread(str(SAMPLES / name))
        if image is None:
            raise SystemExit(f"missing {name}")
        geometry = BoardGeometry(0, 0, image.shape[1], image.shape[0], False)
        return recognizer.recognize(image, geometry)

    first = observe("chesscom_midgame.png")
    second = observe("chesscom_lastmove_settled.png")
    tracker = GameTracker(flipped=False, auto_flip=True, start_turn="auto")
    tracker.update(first, 0.0)
    tracker.update(first, 0.3)
    tracker.update(second, 0.6)
    result = tracker.update(second, 0.9)
    tracked = isinstance(result.event, MoveEvent) and result.event.move.uci() == "d2d4"
    print(
        f"{'OK  ' if tracked and tracker.flipped else 'FAIL'} real move d2-d4 with auto-flip: "
        f"event={type(result.event).__name__} flipped={tracker.flipped}"
    )
    if not (tracked and tracker.flipped):
        failed += 1

    if failed:
        raise SystemExit(f"{failed} real-sample checks failed")
    print("REAL SAMPLE TESTS PASSED")


if __name__ == "__main__":
    main()
