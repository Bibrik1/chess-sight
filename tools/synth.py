"""Synthetic chess.com-style board renderer used by tests and the demo window."""
from __future__ import annotations

import random
from pathlib import Path

import chess
import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "pieces" / "neo"
CODES = ("wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk")

# BGR colours, chess.com-like palettes.
THEMES = (
    ((238, 238, 210), (118, 150, 86)),
    ((240, 217, 181), (181, 136, 99)),
    ((222, 227, 230), (165, 179, 189)),
    ((235, 236, 208), (118, 150, 86)),
)
HIGHLIGHTS = ((80, 210, 255), (255, 170, 90), (120, 220, 120), (255, 210, 80))
LAST_MOVE_TINT = (80, 200, 255)  # BGR, yellow-ish


def load_sprites(size: int) -> dict[str, np.ndarray]:
    sprites: dict[str, np.ndarray] = {}
    for code in CODES:
        img = cv2.imread(str(ASSETS / f"{code}.png"), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(ASSETS / f"{code}.png")
        sprites[code] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return sprites


def render_board(
    fen: str,
    size: int = 640,
    theme_idx: int = 0,
    *,
    flipped: bool = False,
    hats: bool = False,
    highlights: bool = False,
    jitter: bool = True,
    last_move: chess.Move | None = None,
    seed: int = 1,
) -> np.ndarray:
    """Render a position to a BGR image of ``size`` x ``size`` pixels."""
    board = chess.Board(fen)
    rng = random.Random(seed)
    cell = size // 8
    size = cell * 8
    light, dark = THEMES[theme_idx % len(THEMES)]
    img = np.zeros((size, size, 3), np.uint8)
    sprites = load_sprites(cell)

    highlighted: set[tuple[int, int]] = set()
    if highlights:
        for _ in range(rng.randint(2, 5)):
            highlighted.add((rng.randrange(8), rng.randrange(8)))
    hl = HIGHLIGHTS[rng.randrange(len(HIGHLIGHTS))]

    last_squares: set[int] = set()
    if last_move is not None:
        last_squares = {last_move.from_square, last_move.to_square}

    for r in range(8):
        for c in range(8):
            base = light if (r + c) % 2 == 0 else dark
            color = base
            if (r, c) in highlighted:
                color = tuple(int(base[i] * 0.55 + hl[i] * 0.45) for i in range(3))
            square = chess.square(7 - c, r) if flipped else chess.square(c, 7 - r)
            if square in last_squares:
                color = tuple(int(color[i] * 0.62 + LAST_MOVE_TINT[i] * 0.38) for i in range(3))
            img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = color

    for square, piece in board.piece_map().items():
        code = ("w" if piece.color == chess.WHITE else "b") + piece.symbol().lower()
        sprite = sprites[code]
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        if flipped:
            row, col = rank, 7 - file
        else:
            row, col = 7 - rank, file
        y, x = row * cell, col * cell
        scale = rng.uniform(0.94, 1.02) if jitter else 1.0
        dx = rng.randint(-1, 1) if jitter else 0
        dy = rng.randint(-1, 1) if jitter else 0
        s = max(8, min(cell, int(cell * scale)))
        sp = cv2.resize(sprite, (s, s), interpolation=cv2.INTER_AREA)
        ox = max(0, min(size - s, x + (cell - s) // 2 + dx))
        oy = max(0, min(size - s, y + (cell - s) // 2 + dy))
        alpha = sp[:, :, 3:4].astype(np.float32) / 255.0
        region = img[oy:oy + s, ox:ox + s].astype(np.float32)
        img[oy:oy + s, ox:ox + s] = (sp[:, :, :3] * alpha + region * (1 - alpha)).astype(np.uint8)

        if hats and rng.random() < 0.35:
            hw = int(s * rng.uniform(0.30, 0.44))
            hh = int(s * rng.uniform(0.10, 0.16))
            hx = ox + s // 2 - hw // 2
            hy = oy + int(s * rng.uniform(0.04, 0.12))
            hat_rng = np.random.default_rng(rng.randrange(1 << 30))
            color = tuple(int(v) for v in hat_rng.integers(0, 255, 3))
            cv2.ellipse(img, (hx + hw // 2, hy + hh // 2), (hw // 2, hh // 2), 0, 0, 360, color, -1, cv2.LINE_AA)
            cv2.rectangle(img, (hx + hw // 5, hy - hh // 2), (hx + hw - hw // 5, hy + hh // 2),
                          color, -1, cv2.LINE_AA)
    return img
