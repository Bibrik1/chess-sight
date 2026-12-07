"""Validate recognition on saved board screenshots.

Put board-only crops (just the 8x8 playing area, no coordinates or panels)
into ``samples/real/`` and run::

    python tools/validate_samples.py

The script prints the recognised piece grid, a FEN candidate and saves an
annotated copy next to each screenshot.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_sight.game import board_from_grid  # noqa: E402
from chess_sight.geometry import BoardGeometry  # noqa: E402
from chess_sight.vision import Recognizer, UNKNOWN, draw_debug  # noqa: E402

DEFAULT_DIR = ROOT / "samples" / "real"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def describe(grid, flipped: bool) -> str:
    board = board_from_grid(grid, flipped, "auto")
    if board is None:
        return "невалидная позиция"
    return board.fen()


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Проверка распознавания на скриншотах доски.")
    parser.add_argument("images", nargs="*", help="файлы изображений (по умолчанию samples/real/*)")
    parser.add_argument("--rect", help="область доски в кадре: x,y,w,h")
    parser.add_argument("--out", default=str(DEFAULT_DIR / "annotated"), help="папка для размеченных копий")
    args = parser.parse_args()

    if args.images:
        paths = [Path(item) for item in args.images]
    else:
        paths = sorted(
            path for path in DEFAULT_DIR.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES
        )
    if not paths:
        print(f"Нет изображений. Положите PNG в {DEFAULT_DIR} или передайте пути аргументами.")
        return

    rect = None
    if args.rect:
        parts = [int(round(float(v))) for v in args.rect.split(",")]
        if len(parts) != 4:
            raise SystemExit("--rect ожидает x,y,w,h")
        rect = tuple(parts)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    recognizer = Recognizer()
    failures = 0

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"{path.name}: не удалось открыть")
            failures += 1
            continue
        if rect is not None:
            x, y, w, h = rect
            image = image[y:y + h, x:x + w]
        geometry = BoardGeometry(0, 0, image.shape[1], image.shape[0], False)
        observation = recognizer.recognize(image, geometry)

        unknown = sum(1 for row in observation.grid for cell in row if cell == UNKNOWN)
        pieces = sum(1 for row in observation.grid for cell in row if cell)
        valid = []
        for flipped in (False, True):
            fen = describe(observation.grid, flipped)
            if fen != "невалидная позиция":
                valid.append(("чёрные снизу" if flipped else "белые снизу", fen))

        annotated = draw_debug(image, geometry, observation)
        target = out_dir / f"{path.stem}_annotated.png"
        cv2.imwrite(str(target), annotated)

        print(f"\n{path.name}: {image.shape[1]}x{image.shape[0]}, фигур {pieces}, не распознано {unknown}")
        for row in observation.grid:
            print("  " + " ".join(cell or ".." for cell in row))
        if valid:
            for orientation, fen in valid:
                print(f"  {orientation}: {fen}")
        else:
            print("  позиция не прошла валидацию — проверьте обрезку доски или переворот")
            failures += 1
        print(f"  разметка: {target}")

    print(f"\nГотово: {len(paths)} файлов, проблем: {failures}.")


if __name__ == "__main__":
    main()
