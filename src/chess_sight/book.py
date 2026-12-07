"""Small offline opening book used to label theoretical moves.

The book is a plain-text collection of SAN lines.  Every position/move pair
along each line is stored by Zobrist hash, so transpositions are recognised
automatically.  Users can add their own lines to ``assets/openings.txt`` or put
extra ``*.txt`` files into ``assets/book/``.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import chess
import chess.polyglot

from .config import ASSETS_DIR, OPENINGS_PATH

log = logging.getLogger("chess_sight.book")

MOVE_NUMBER = re.compile(r"^\d+\.(?:\.\.)?$")
RESULT = {"1-0", "0-1", "1/2-1/2", "*"}
UCI = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


def _strip_comments(line: str) -> str:
    line = line.split("#", 1)[0]
    # Drop PGN-style comments and variations; the book only needs main lines.
    line = re.sub(r"\{[^}]*\}", " ", line)
    line = re.sub(r"\([^)]*\)", " ", line)
    return line.strip()


def _san_tokens(line: str) -> list[str]:
    cleaned = _strip_comments(line)
    if not cleaned:
        return []
    tokens: list[str] = []
    for token in cleaned.split():
        token = token.strip()
        if not token or token in RESULT or MOVE_NUMBER.match(token):
            continue
        if token.endswith("."):
            token = token.rstrip(".")
        if token:
            tokens.append(token)
    return tokens


class OpeningBook:
    """Lazy Zobrist-indexed opening book."""

    def __init__(self, paths: list[Path] | None = None, max_plies: int = 28):
        self.paths = list(paths or [])
        self.max_plies = max_plies
        self._moves: dict[int, set[str]] = {}
        self._loaded = False
        self._line_count = 0
        self._error: str | None = None

    # ------------------------------------------------------------------ load
    def _book_paths(self) -> list[Path]:
        paths = list(self.paths)
        if not paths:
            paths.append(OPENINGS_PATH)
        extra = ASSETS_DIR / "book"
        if extra.is_dir():
            paths.extend(sorted(extra.glob("*.txt")))
        seen: set[Path] = set()
        result: list[Path] = []
        for path in paths:
            path = Path(path)
            if path in seen:
                continue
            seen.add(path)
            if path.exists():
                result.append(path)
        return result

    def load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self._moves.clear()
        self._line_count = 0
        self._error = None
        for path in self._book_paths():
            try:
                text = path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                try:
                    text = path.read_text(encoding="cp1251")
                except Exception as exc:  # pragma: no cover - defensive
                    log.warning("cannot read book %s: %s", path, exc)
                    continue
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("cannot read book %s: %s", path, exc)
                continue
            for number, raw_line in enumerate(text.splitlines(), start=1):
                tokens = _san_tokens(raw_line)
                if not tokens:
                    continue
                board = chess.Board()
                ok = True
                line_moves: list[tuple[int, str]] = []
                for token in tokens:
                    try:
                        if UCI.match(token):
                            move = chess.Move.from_uci(token)
                        else:
                            move = board.parse_san(token)
                    except ValueError:
                        ok = False
                        break
                    if move not in board.legal_moves:
                        ok = False
                        break
                    key = chess.polyglot.zobrist_hash(board)
                    line_moves.append((key, move.uci()))
                    if len(line_moves) <= self.max_plies:
                        self._moves.setdefault(key, set()).add(move.uci())
                    board.push(move)
                if ok and line_moves:
                    self._line_count += 1
                elif not ok:
                    log.debug("skip invalid book line %s:%s: %s", path.name, number, raw_line)
        if self._line_count == 0:
            self._error = "opening book is empty"
            log.warning("opening book is empty (looked in %s)", self._book_paths())
        else:
            log.info("opening book loaded: %s lines, %s positions",
                     self._line_count, len(self._moves))

    # --------------------------------------------------------------- queries
    def contains(self, board: chess.Board, move: chess.Move) -> bool:
        self.load()
        if not self._moves or board.ply() >= self.max_plies:
            return False
        key = chess.polyglot.zobrist_hash(board)
        return move.uci() in self._moves.get(key, set())

    def position_known(self, board: chess.Board) -> bool:
        self.load()
        if not self._moves:
            return False
        return chess.polyglot.zobrist_hash(board) in self._moves

    def clear(self) -> None:
        self._moves.clear()
        self._loaded = False
        self._line_count = 0
        self._error = None

    @property
    def line_count(self) -> int:
        self.load()
        return self._line_count

    @property
    def position_count(self) -> int:
        self.load()
        return len(self._moves)


BOOK = OpeningBook()


def is_book_move(board: chess.Board, move: chess.Move) -> bool:
    return BOOK.contains(board, move)
