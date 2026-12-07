"""Learn a custom chess piece style from board screenshots.

Examples::

    python tools/learn_piece_set.py
    python tools/learn_piece_set.py samples/my_style/*.png --name candy
    python tools/learn_piece_set.py shot.png --board 40 72 640 640 --bottom black
    python tools/learn_piece_set.py --list

By default the script reads every image in ``training/incoming`` and writes a
new folder into ``assets/pieces/<name>/``.  The running overlay picks learned
styles up on restart or via the tray action «Перечитать стили фигур».

Labeling rules:

* a screenshot of the **starting position** is labeled automatically;
* any image with a sidecar ``image.fen`` (or ``image.txt`` containing a FEN)
  is labeled exactly from that FEN;
* other (mid-game) screenshots are self-trained with the preliminary sprites;
* if there is no starting position at all, the script bootstraps piece types
  from the built-in neo silhouettes and splits colours by clustering.

For best results add one starting-position screenshot and a few mid-game
screenshots of the same piece set.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chess_sight.config import PIECES_ROOT, TRAINING_INCOMING  # noqa: E402
from chess_sight.training import (  # noqa: E402
    IMAGE_SUFFIXES,
    TrainOptions,
    learn_piece_style,
)
from chess_sight.vision import discover_style_dirs  # noqa: E402


def parse_board(values: list[int] | None) -> tuple[int, int, int, int] | None:
    if not values:
        return None
    if len(values) != 4:
        raise argparse.ArgumentTypeError("--board needs four numbers: x y width height")
    return values[0], values[1], values[2], values[3]


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="Learn a custom piece set from screenshots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("images", nargs="*", type=Path,
                        help=f"images or folders (default: {TRAINING_INCOMING})")
    parser.add_argument("--name", help="style folder name (default: <first image>_style)")
    parser.add_argument("--out", type=Path, default=PIECES_ROOT,
                        help=f"output root (default: {PIECES_ROOT})")
    parser.add_argument("--board", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="explicit board rectangle in image pixels")
    parser.add_argument("--bottom", choices=("auto", "white", "black"), default="auto",
                        help="which side is at the bottom of the screenshots")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing style folder")
    parser.add_argument("--no-self-train", action="store_true",
                        help="do not label mid-game screenshots automatically")
    parser.add_argument("--no-debug", action="store_true",
                        help="do not write annotated debug boards")
    parser.add_argument("--list", action="store_true",
                        help="list installed piece styles and exit")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    if args.list:
        styles = discover_style_dirs(PIECES_ROOT)
        if not styles:
            print(f"Стили не найдены в {PIECES_ROOT}")
            return 1
        print(f"Стили в {PIECES_ROOT}:")
        for path in styles:
            marker = " (встроенный)" if path.name == "neo" else ""
            print(f"  - {path.name}{marker}")
        return 0

    options = TrainOptions(
        images=list(args.images),
        name=args.name,
        out=args.out,
        board=parse_board(args.board),
        bottom=args.bottom,
        force=args.force,
        self_train=not args.no_self_train,
        save_debug=not args.no_debug,
        verbose=args.verbose,
    )

    if not options.images:
        options.images = [TRAINING_INCOMING]
        if not TRAINING_INCOMING.exists():
            print(f"Папка не существует: {TRAINING_INCOMING}")
            print("Создайте её и положите туда скриншоты доски.")
            return 2
        pending = [
            p for p in TRAINING_INCOMING.rglob("*")
            if p.suffix.lower() in IMAGE_SUFFIXES
        ]
        if not pending:
            print(f"В папке нет изображений: {TRAINING_INCOMING}")
            print("Поддерживаются PNG, JPG, JPEG, BMP, WEBP.")
            return 2

    def progress(index: int, total: int, name: str) -> None:
        print(f"[{index}/{total}] {name}")

    print("Источник: " + (str(TRAINING_INCOMING) if not args.images
                          else ", ".join(str(p) for p in args.images)))
    print(f"Результат: {options.out}")
    try:
        result = learn_piece_style(options, progress=progress)
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}")
        return 2
    except Exception as exc:  # pragma: no cover - CLI guard
        logging.exception("learning failed")
        print(f"Ошибка обучения: {exc}")
        return 1

    print()
    print(f"Готово: стиль «{result.name}»")
    print(f"Папка: {result.out_dir}")
    print(f"Изображений: {result.images}")
    print("Примеров по фигурам:")
    for code, count in result.samples.items():
        if count:
            print(f"  {code}: {count}")
    if result.fallback:
        print(f"Запасные спрайты neo: {', '.join(result.fallback)}")
    if result.accuracy is not None:
        print(f"Самопроверка: {result.accuracy:.1%}")
    for warning in result.warnings:
        print(f"Внимание: {warning}")
    print()
    print("Перезапустите оверлей или выберите в трее «Перечитать стили фигур».")
    print(f"Контактный лист: {result.out_dir / 'contact_sheet.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
