from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class BoardGeometry:
    """Board rectangle in *captured frame* pixels.

    The rectangle is expected to describe the 8x8 playing area (without
    coordinates or the outer frame). ``flipped`` means Black is at the bottom.
    """

    x: float
    y: float
    w: float
    h: float
    flipped: bool = False

    @property
    def size(self) -> float:
        return min(self.w, self.h)

    @property
    def cell(self) -> float:
        return self.size / 8.0

    @property
    def left(self) -> float:
        return self.x + (self.w - self.size) / 2.0

    @property
    def top(self) -> float:
        return self.y + (self.h - self.size) / 2.0

    @property
    def right(self) -> float:
        return self.left + self.size

    @property
    def bottom(self) -> float:
        return self.top + self.size

    def cell_rect(self, row: int, col: int, inset: float = 0.03) -> tuple[int, int, int, int]:
        """Pixel rectangle of a visual cell, with a small inset to drop grid lines."""
        c = self.cell
        x0 = self.left + col * c + c * inset
        y0 = self.top + row * c + c * inset
        x1 = self.left + (col + 1) * c - c * inset
        y1 = self.top + (row + 1) * c - c * inset
        return int(round(x0)), int(round(y0)), max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0)))

    def square_to_rc(self, square: chess.Square) -> tuple[int, int]:
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        if self.flipped:
            return rank, 7 - file
        return 7 - rank, file

    def rc_to_square(self, row: int, col: int) -> chess.Square:
        if self.flipped:
            return chess.square(7 - col, row)
        return chess.square(col, 7 - row)

    def square_center(self, square: chess.Square) -> tuple[float, float]:
        row, col = self.square_to_rc(square)
        c = self.cell
        return self.left + (col + 0.5) * c, self.top + (row + 0.5) * c

    def point_to_square(self, x: float, y: float) -> chess.Square | None:
        if not (self.left <= x < self.right and self.top <= y < self.bottom):
            return None
        col = int((x - self.left) / self.cell)
        row = int((y - self.top) / self.cell)
        if 0 <= row < 8 and 0 <= col < 8:
            return self.rc_to_square(row, col)
        return None

    def with_flip(self, flipped: bool | None = None) -> BoardGeometry:
        return BoardGeometry(
            self.x, self.y, self.w, self.h,
            (not self.flipped) if flipped is None else flipped,
        )

    def scaled(self, sx: float, sy: float) -> BoardGeometry:
        return BoardGeometry(self.x * sx, self.y * sy, self.w * sx, self.h * sy, self.flipped)

    def translated(self, dx: float, dy: float) -> BoardGeometry:
        return BoardGeometry(self.x + dx, self.y + dy, self.w, self.h, self.flipped)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return self.x, self.y, self.w, self.h
