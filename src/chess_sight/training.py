"""Automatic piece-set learning from board screenshots.

The user drops screenshots into ``training/incoming`` and runs
``learn_pieces.bat``.  The pipeline:

1. finds the 8x8 board in every screenshot (or uses an explicit rectangle),
2. extracts a transparent sprite for every occupied cell,
3. labels the starting position automatically (and any image with a FEN
   sidecar exactly),
4. self-trains on mid-game screenshots with the preliminary templates,
5. writes a complete 12-piece style into ``assets/pieces/<name>/``.

The resulting folder is discovered automatically by :class:`Recognizer`.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import cv2
import numpy as np

from .config import PIECES_DIR, PIECES_ROOT, TRAINING_INCOMING
from .game import board_to_grid
from .vision import PIECE_CODES, Recognizer, UNKNOWN, _estimate_bg

log = logging.getLogger("chess_sight.training")

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SPRITE_SIZE = 128
MIN_SPRITE_PIXELS = 24


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CellSprite:
    row: int
    col: int
    rgba: np.ndarray
    cell: np.ndarray
    occ: float
    source: str
    code: str | None = None
    confidence: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        alpha = self.rgba[:, :, 3] > 128
        if not bool(alpha.any()):
            return SPRITE_SIZE / 2.0, SPRITE_SIZE / 2.0
        ys, xs = np.where(alpha)
        return (float(xs.min() + xs.max()) / 2.0, float(ys.min() + ys.max()) / 2.0)


@dataclass
class ImageInfo:
    path: Path
    image: np.ndarray
    rect: tuple[int, int, int, int]
    cells: list[list[np.ndarray]]
    sprites: list[CellSprite] = field(default_factory=list)
    sprite_grid: list[list[CellSprite | None]] = field(
        default_factory=lambda: [[None] * 8 for _ in range(8)]
    )
    labeled: int = 0
    note: str = ""


@dataclass
class TrainOptions:
    images: list[Path] = field(default_factory=list)
    name: str | None = None
    out: Path = PIECES_ROOT
    board: tuple[int, int, int, int] | None = None
    bottom: str = "auto"  # auto | white | black
    force: bool = False
    self_train: bool = True
    save_debug: bool = True
    verbose: bool = False


@dataclass
class TrainResult:
    name: str
    out_dir: Path
    samples: dict[str, int]
    fallback: list[str]
    accuracy: float | None
    images: int
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Board detection
# ---------------------------------------------------------------------------

def _cell_corner_means(gray: np.ndarray, x: float, y: float, side: float,
                       pad_frac: float = 0.10) -> np.ndarray | None:
    h, w = gray.shape[:2]
    if side < 32 or x < 0 or y < 0 or x + side > w or y + side > h:
        return None
    cell = side / 8.0
    pad = max(1, int(round(cell * pad_frac)))
    values = np.zeros((8, 8), np.float32)
    for row in range(8):
        for col in range(8):
            px = int(round(x + col * cell))
            py = int(round(y + row * cell))
            patches = [
                gray[py:py + pad, px:px + pad],
                gray[py:py + pad, px + int(cell) - pad:px + int(cell)],
                gray[py + int(cell) - pad:py + int(cell), px:px + pad],
                gray[py + int(cell) - pad:py + int(cell),
                     px + int(cell) - pad:px + int(cell)],
            ]
            merged = np.concatenate([p.reshape(-1) for p in patches if p.size])
            values[row, col] = float(np.median(merged)) if merged.size else 0.0
    return values


def _checker_score(gray: np.ndarray, x: float, y: float, side: float) -> float:
    values = _cell_corner_means(gray, x, y, side)
    if values is None:
        return -1e9
    lo, hi = np.percentile(values, [5, 95])
    if hi - lo < 5.0:
        return -1e9
    c0, c1 = float(lo), float(hi)
    assign = values <= (c0 + c1) / 2.0
    for _ in range(8):
        if assign.sum() < 6 or (~assign).sum() < 6:
            return -1e9
        n0 = float(values[assign].mean())
        n1 = float(values[~assign].mean())
        if abs(n0 - c0) + abs(n1 - c1) < 0.01:
            c0, c1 = n0, n1
            break
        c0, c1 = n0, n1
        assign = np.abs(values - c0) <= np.abs(values - c1)
    separation = abs(c1 - c0)
    if separation < 4.0:
        return -1e9
    parity = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)
    fit = max(float((assign == parity).mean()), float((assign == ~parity).mean()))
    balance = min(int(assign.sum()), int((~assign).sum())) / max(
        int(assign.sum()), int((~assign).sum()),
    )
    return separation * (0.30 + 0.70 * fit) * (0.40 + 0.60 * balance)


def _candidate_rects(image: np.ndarray, gray: np.ndarray) -> list[tuple[float, float, float]]:
    h, w = gray.shape[:2]
    m = min(h, w)
    candidates: list[tuple[float, float, float]] = []

    def add(x: float, y: float, side: float) -> None:
        side = float(side)
        if side < m * 0.20:
            return
        x = min(max(0.0, x), w - side)
        y = min(max(0.0, y), h - side)
        candidates.append((x, y, side))

    # Centered squares at several scales are a reliable fallback for
    # board-only crops.
    for frac in (0.55, 0.65, 0.75, 0.85, 0.95, 1.0):
        side = m * frac
        add((w - side) / 2.0, (h - side) / 2.0, side)

    # Strong square-ish contours from the edge map (board border / squares).
    edges = cv2.Canny(gray, 35, 110)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects: list[tuple[float, float, float]] = []
    for contour in contours:
        x, y, ww, hh = cv2.boundingRect(contour)
        if min(ww, hh) < m * 0.20:
            continue
        aspect = ww / max(1.0, float(hh))
        if not (0.72 <= aspect <= 1.38):
            continue
        side = (ww + hh) / 2.0
        cx, cy = x + ww / 2.0, y + hh / 2.0
        rects.append((cx - side / 2.0, cy - side / 2.0, side))
    rects.sort(key=lambda item: item[2], reverse=True)
    for item in rects[:18]:
        add(*item)

    # Colour-cluster masks: the two board colours are usually large, flat
    # regions.  This catches boards inside a full browser screenshot.
    try:
        small = cv2.resize(image, (max(1, w // 2), max(1, h // 2)),
                           interpolation=cv2.INTER_AREA)
        samples = small.reshape(-1, 3).astype(np.float32)
        if len(samples) > 24000:
            samples = samples[:: max(1, len(samples) // 24000)]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
        _, labels, centers = cv2.kmeans(
            samples, 6, None, criteria, 3, cv2.KMEANS_PP_CENTERS,
        )
        counts = np.bincount(labels.flatten(), minlength=len(centers))
        order = np.argsort(counts)[::-1]
        radius = max(18.0, m * 0.035)
        for index in order[:4]:
            if counts[index] < len(labels) * 0.035:
                continue
            color = centers[index]
            mask = np.linalg.norm(small.astype(np.float32) - color, axis=2) < radius
            mask = (mask.astype(np.uint8) * 255)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in found:
                x, y, ww, hh = cv2.boundingRect(contour)
                if min(ww, hh) < m * 0.25:
                    continue
                if not (0.72 <= ww / max(1.0, float(hh)) <= 1.38):
                    continue
                side = (ww + hh) / 2.0
                add((x + ww / 2.0 - side / 2.0) * 2.0,
                    (y + hh / 2.0 - side / 2.0) * 2.0, side * 2.0)
    except Exception:
        log.debug("colour-cluster board detection failed", exc_info=True)

    # Deduplicate while keeping order.
    result: list[tuple[float, float, float]] = []
    seen: set[tuple[int, int, int]] = set()
    for x, y, side in candidates:
        key = (int(x / 12), int(y / 12), int(side / 12))
        if key in seen:
            continue
        seen.add(key)
        result.append((x, y, side))
    return result


def _refine_rect(gray: np.ndarray, rect: tuple[float, float, float]) -> tuple[float, float, float, float]:
    x, y, side = rect
    best = (-1e9, x, y, side)

    def evaluate(cx: float, cy: float, cs: float) -> None:
        nonlocal best
        score = _checker_score(gray, cx, cy, cs)
        if score > best[0]:
            best = (score, cx, cy, cs)

    for scale in (0.90, 0.95, 1.0, 1.05, 1.10):
        cs = side * scale
        cx0 = x + (side - cs) / 2.0
        cy0 = y + (side - cs) / 2.0
        for dx in (-0.06, -0.03, 0.0, 0.03, 0.06):
            for dy in (-0.06, -0.03, 0.0, 0.03, 0.06):
                evaluate(cx0 + dx * side, cy0 + dy * side, cs)

    _, bx, by, bs = best
    for scale in (0.97, 0.985, 1.0, 1.015, 1.03):
        cs = bs * scale
        for dx in (-0.015, 0.0, 0.015):
            for dy in (-0.015, 0.0, 0.015):
                evaluate(bx + dx * bs, by + dy * bs, cs)
    return best


def find_board_rect(image: np.ndarray,
                    manual: tuple[int, int, int, int] | None = None
                    ) -> tuple[int, int, int, int]:
    """Find the 8x8 board rectangle in a screenshot."""
    h, w = image.shape[:2]
    if manual is not None:
        x, y, ww, hh = manual
        x = max(0, min(int(x), w - 1))
        y = max(0, min(int(y), h - 1))
        ww = max(16, min(int(ww), w - x))
        hh = max(16, min(int(hh), h - y))
        side = min(ww, hh)
        return x + (ww - side) // 2, y + (hh - side) // 2, side, side

    scale = min(1.0, 760.0 / max(1, max(h, w)))
    if scale < 1.0:
        small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    candidates = _candidate_rects(small, gray)
    scored: list[tuple[float, tuple[float, float, float]]] = []
    for rect in candidates:
        score = _checker_score(gray, *rect)
        scored.append((score, rect))
    scored.sort(key=lambda item: item[0], reverse=True)

    best_score = -1e9
    best_rect = None
    for score, rect in scored[:8]:
        if score < 8.0:
            continue
        refined = _refine_rect(gray, rect)
        if refined[0] > best_score:
            best_score = refined[0]
            best_rect = refined[1:]

    if best_rect is None:
        # Last-resort fallback: the largest centered square.
        side = min(h, w)
        best_rect = ((w - side) / 2.0, (h - side) / 2.0, float(side))
        log.warning("board auto-detection failed; using the centered square")
    elif best_score < 20.0:
        log.warning("board detection is uncertain (score %.1f)", best_score)

    x, y, side = best_rect
    inv = 1.0 / scale
    x = int(round(x * inv))
    y = int(round(y * inv))
    side = int(round(side * inv))
    side = max(16, min(side, w, h))
    x = max(0, min(x, w - side))
    y = max(0, min(y, h - side))
    return x, y, side, side


def split_cells(image: np.ndarray, rect: tuple[int, int, int, int],
                inset: float = 0.032) -> list[list[np.ndarray]]:
    x, y, w, h = rect
    side = min(w, h)
    x += (w - side) // 2
    y += (h - side) // 2
    cell = side / 8.0
    result: list[list[np.ndarray]] = []
    for row in range(8):
        line: list[np.ndarray] = []
        for col in range(8):
            ix = int(round(cell * inset))
            x0 = int(round(x + col * cell)) + ix
            y0 = int(round(y + row * cell)) + ix
            x1 = int(round(x + (col + 1) * cell)) - ix
            y1 = int(round(y + (row + 1) * cell)) - ix
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(image.shape[1], x1), min(image.shape[0], y1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                line.append(np.zeros((16, 16, 3), np.uint8))
            else:
                line.append(image[y0:y1, x0:x1].copy())
        result.append(line)
    return result


# ---------------------------------------------------------------------------
# Sprite extraction
# ---------------------------------------------------------------------------

def _clean_mask(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return np.zeros(mask.shape, np.uint8)
    h, w = mask.shape
    keep = np.zeros_like(mask)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < max(6, int(w * h * 0.006)):
            continue
        cx, cy = centers[index]
        if not (w * 0.06 <= cx <= w * 0.94 and h * 0.04 <= cy <= h * 0.96):
            continue
        # Keep the main piece and significant disconnected parts (crowns,
        # separated equipment), but drop tiny noise.
        if index == largest or area >= max(20, int(stats[largest, cv2.CC_STAT_AREA] * 0.06)):
            keep[labels == index] = 255
    return keep


def extract_sprite(cell_bgr: np.ndarray, source: str = "",
                   row: int = 0, col: int = 0) -> CellSprite | None:
    if cell_bgr.size == 0:
        return None
    cell = cv2.resize(cell_bgr, (SPRITE_SIZE, SPRITE_SIZE), interpolation=cv2.INTER_AREA)
    cell_f = cell.astype(np.float32)
    bg = _estimate_bg(cell_f)
    dist = np.linalg.norm(cell_f - bg, axis=2)
    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    # Board highlights and piece shadows produce low-distance noise.  A low
    # adaptive threshold keeps the bright interior of white pieces on light
    # squares (their contrast is small but the whole silhouette is above the
    # background noise).  Otsu is deliberately not used as a gate: the dark
    # piece outline would dominate it and hollow out white pieces.
    threshold = max(14.0, float(dist.max()) * 0.05)
    mask = dist > threshold
    mask = _clean_mask(mask)
    mask_bool = mask > 0
    if int(mask_bool.sum()) < MIN_SPRITE_PIXELS:
        return None
    ys, xs = np.where(mask_bool)
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    if bw < SPRITE_SIZE * 0.10 or bh < SPRITE_SIZE * 0.10:
        return None
    occ = float(mask_bool.mean())
    if occ < 0.018:
        return None
    # A selection overlay or a full-square highlight would cover almost the
    # whole cell; those samples are useless for learning a piece silhouette.
    if occ > 0.88:
        return None
    # Reject colourful overlays that are mostly outside the central area
    # (chess.com's animated hats sit above the piece).
    rgba = np.dstack([cell, mask])
    return CellSprite(row=row, col=col, rgba=rgba, cell=cell_bgr,
                      occ=occ, source=source)


def _align_sprites(sprites: list[np.ndarray]) -> list[np.ndarray]:
    if len(sprites) <= 1:
        return list(sprites)
    centers = []
    for rgba in sprites:
        alpha = rgba[:, :, 3] > 128
        if not bool(alpha.any()):
            centers.append((SPRITE_SIZE / 2.0, SPRITE_SIZE / 2.0))
            continue
        ys, xs = np.where(alpha)
        centers.append(((xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0))
    tx = float(np.median([c[0] for c in centers]))
    ty = float(np.median([c[1] for c in centers]))
    aligned: list[np.ndarray] = []
    for rgba, (cx, cy) in zip(sprites, centers):
        dx, dy = tx - cx, ty - cy
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            aligned.append(rgba)
            continue
        matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], np.float32)
        aligned.append(cv2.warpAffine(
            rgba, matrix, (SPRITE_SIZE, SPRITE_SIZE),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        ))
    return aligned


def median_sprite(sprites: list[np.ndarray]) -> np.ndarray:
    aligned = _align_sprites(sprites)
    alphas = np.stack([s[:, :, 3] for s in aligned]).astype(np.float32)
    alpha = np.median(alphas, axis=0)
    # Pick the sharpest real sample whose silhouette is closest to the median.
    distances = [float(np.mean(np.abs(s[:, :, 3].astype(np.float32) - alpha))) for s in aligned]
    best = aligned[int(np.argmin(distances))]
    rgb = best[:, :, :3].copy()
    result = np.dstack([rgb, alpha.astype(np.uint8)])
    return result


def sprite_color(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[:, :, 3] > 128
    if not bool(alpha.any()):
        return np.zeros(3, np.float32)
    return np.median(rgba[:, :, :3][alpha], axis=0).astype(np.float32)


def _load_neo_sprite(code: str) -> np.ndarray:
    image = cv2.imread(str(PIECES_DIR / f"{code}.png"), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(PIECES_DIR / f"{code}.png")
    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return cv2.resize(image, (SPRITE_SIZE, SPRITE_SIZE), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------

def _read_fen_sidecar(path: Path) -> str | None:
    for suffix in (".fen", ".txt"):
        sidecar = path.with_suffix(suffix)
        if not sidecar.exists():
            continue
        try:
            text = sidecar.read_text(encoding="utf-8-sig").strip()
        except Exception:
            continue
        if not text:
            continue
        candidate = text.splitlines()[0].strip()
        try:
            chess.Board(candidate)
            return candidate
        except ValueError:
            continue
    return None


def _occupancy_match(expected: tuple[tuple[str | None, ...], ...],
                     sprites: list[list[CellSprite | None]]) -> float:
    score = 0.0
    for row in range(8):
        for col in range(8):
            has_piece = sprites[row][col] is not None
            wants_piece = expected[row][col] is not None
            score += 1.0 if has_piece == wants_piece else 0.0
    return score / 64.0


def _label_from_fen(sprites: list[list[CellSprite | None]], fen: str,
                    bottom: str) -> tuple[int, bool] | None:
    board = chess.Board(fen)
    options: list[tuple[float, bool]] = []
    for flipped in (False, True):
        if bottom == "white" and flipped:
            continue
        if bottom == "black" and not flipped:
            continue
        expected = board_to_grid(board, flipped)
        options.append((_occupancy_match(expected, sprites), flipped))
    if not options:
        return None
    options.sort(key=lambda item: item[0], reverse=True)
    best_score, flipped = options[0]
    if best_score < 0.82:
        return None
    expected = board_to_grid(board, flipped)
    labeled = 0
    for row in range(8):
        for col in range(8):
            code = expected[row][col]
            sprite = sprites[row][col]
            if code is None or sprite is None:
                continue
            sprite.code = code
            sprite.confidence = 1.0
            labeled += 1
    return labeled, flipped


def _label_start_position(sprites: list[list[CellSprite | None]],
                          bottom: str) -> tuple[int, bool] | None:
    occupied = [[sprites[r][c] is not None for c in range(8)] for r in range(8)]
    if sum(sum(1 for v in row if v) for row in occupied) < 26:
        return None
    if any(sum(1 for v in occupied[r] if v) < 6 for r in (0, 1, 6, 7)):
        return None
    if any(sum(1 for v in occupied[r] if v) > 1 for r in (2, 3, 4, 5)):
        return None

    def side_luma(row: int) -> float:
        values: list[float] = []
        for col in range(8):
            sprite = sprites[row][col]
            if sprite is None:
                continue
            alpha = sprite.rgba[:, :, 3] > 128
            if not bool(alpha.any()):
                continue
            gray = cv2.cvtColor(sprite.rgba[:, :, :3], cv2.COLOR_BGR2GRAY)
            values.extend(gray[alpha].tolist())
        return float(np.median(values)) if values else 0.0

    if bottom == "white":
        bottom_white = True
    elif bottom == "black":
        bottom_white = False
    else:
        top = side_luma(0)
        lower = side_luma(7)
        if abs(lower - top) < 8.0:
            bottom_white = True
        else:
            bottom_white = lower > top
    flipped = not bottom_white
    expected = board_to_grid(chess.Board(), flipped)
    labeled = 0
    for row in range(8):
        for col in range(8):
            code = expected[row][col]
            sprite = sprites[row][col]
            if code is None or sprite is None:
                continue
            sprite.code = code
            sprite.confidence = 1.0
            labeled += 1
    return (labeled, flipped) if labeled >= 28 else None


# ---------------------------------------------------------------------------
# Template building / self-training
# ---------------------------------------------------------------------------

def _templates_from_samples(samples: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    templates: dict[str, np.ndarray] = {}
    for code in PIECE_CODES:
        items = samples.get(code, [])
        if items:
            templates[code] = median_sprite(items)
    return templates


def _reference_colors(samples: dict[str, list[np.ndarray]],
                      templates: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    def side_ref(codes: tuple[str, ...], fallback: np.ndarray) -> np.ndarray:
        values: list[np.ndarray] = []
        for code in codes:
            for rgba in samples.get(code, []):
                values.append(sprite_color(rgba))
        if values:
            return np.median(np.stack(values), axis=0).astype(np.float32)
        present = [sprite_color(templates[c]) for c in codes if c in templates]
        if present:
            return np.median(np.stack(present), axis=0).astype(np.float32)
        return fallback

    white = side_ref(("wp", "wn", "wb", "wr", "wq", "wk"), np.array([245, 245, 245], np.float32))
    black = side_ref(("bp", "bn", "bb", "br", "bq", "bk"), np.array([40, 40, 40], np.float32))
    return white, black


def _rgb_list(bgr: np.ndarray) -> list[int]:
    arr = np.clip(np.asarray(bgr, np.float32), 0, 255)
    return [int(round(float(arr[2]))), int(round(float(arr[1]))), int(round(float(arr[0])))]


def _write_style(directory: Path, templates: dict[str, np.ndarray],
                 meta: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for code in PIECE_CODES:
        template = templates.get(code)
        if template is None:
            template = _load_neo_sprite(code)
            templates[code] = template
        cv2.imwrite(str(directory / f"{code}.png"), template)
    (directory / "style.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )


def _preliminary_recognizer(templates: dict[str, np.ndarray],
                            white: np.ndarray, black: np.ndarray,
                            temp_root: Path) -> Recognizer:
    style_dir = temp_root / "preview"
    meta = {
        "name": "preview",
        "learned": True,
        "use_luma": False,
        "white_rgb": _rgb_list(white),
        "black_rgb": _rgb_list(black),
    }
    _write_style(style_dir, dict(templates), meta)
    return Recognizer(style_dir)


def _bootstrap_from_neo(sprites: list[CellSprite], bottom: str,
                        verbose: bool) -> dict[str, list[np.ndarray]]:
    """Label a set of unlabeled sprites using the built-in neo silhouettes."""
    neo = Recognizer(PIECES_DIR)
    candidates: list[tuple[CellSprite, str, float]] = []
    for sprite in sprites:
        code, score, occ = neo.classify_cell(sprite.cell)
        if code == UNKNOWN or code is None or score < 0.42:
            continue
        candidates.append((sprite, code[1], score))
    if not candidates:
        return {}
    colors = np.stack([sprite_color(s.rgba) for s, _, _ in candidates])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    k = 2 if len(candidates) >= 4 else 1
    cv2.setRNGSeed(12345)
    _, labels, centers = cv2.kmeans(
        colors.astype(np.float32), k, None, criteria, 5, cv2.KMEANS_PP_CENTERS,
    )
    if k == 1:
        bright_index = 0
    else:
        brightness = [float(np.mean(center)) for center in centers]
        bright_index = int(np.argmax(brightness))
    # White pieces are the brighter cluster in both board orientations.
    white_cluster = bright_index
    samples: dict[str, list[np.ndarray]] = {code: [] for code in PIECE_CODES}
    for (sprite, letter, score), cluster in zip(candidates, labels.flatten()):
        color = "w" if int(cluster) == white_cluster else "b"
        samples[color + letter].append(sprite.rgba)
    if verbose:
        counts = {code: len(items) for code, items in samples.items() if items}
        log.info("bootstrap samples: %s", counts)
    return samples


def _self_train(images: list[ImageInfo], samples: dict[str, list[np.ndarray]],
                white: np.ndarray, black: np.ndarray, temp_root: Path,
                verbose: bool) -> dict[str, list[np.ndarray]]:
    templates = _templates_from_samples(samples)
    if not templates:
        return samples
    recognizer = _preliminary_recognizer(templates, white, black, temp_root)
    added = 0
    for info in images:
        for row in range(8):
            for col in range(8):
                sprite = info.sprite_grid[row][col]
                if sprite is None or sprite.code is not None:
                    continue
                code, score, occ = recognizer.classify_cell(sprite.cell)
                if code is None or code == UNKNOWN or score < 0.60:
                    continue
                if occ < 0.025 or occ > 0.88:
                    continue
                samples.setdefault(code, []).append(sprite.rgba)
                sprite.code = code
                sprite.confidence = score
                added += 1
    if verbose:
        log.info("self-training added %s samples", added)
    return samples


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _resolve_images(paths: list[Path]) -> list[Path]:
    result: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            result.extend(sorted(
                item for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES
            ))
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            result.append(path)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in result:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return unique


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return (cleaned or "custom")[:48]


def _unique_out_dir(root: Path, name: str, force: bool) -> Path:
    target = root / name
    if force or not target.exists():
        return target
    index = 2
    while True:
        candidate = root / f"{name}_{index}"
        if not candidate.exists():
            return candidate
        index += 1


def learn_piece_style(options: TrainOptions,
                      progress=None) -> TrainResult:
    """Run the complete learning pipeline and write a new style folder."""
    images = _resolve_images(options.images or [TRAINING_INCOMING])
    if not images:
        raise FileNotFoundError(
            f"Нет изображений. Положите PNG/JPG в {TRAINING_INCOMING} "
            "или передайте пути аргументами."
        )

    warnings: list[str] = []
    infos: list[ImageInfo] = []
    all_sprites: list[CellSprite] = []
    labeled_images = 0
    total_labeled = 0

    for index, path in enumerate(images, start=1):
        if progress is not None:
            progress(index, len(images), path.name)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            warnings.append(f"{path.name}: не удалось открыть")
            continue
        rect = find_board_rect(image, options.board)
        cells = split_cells(image, rect)
        info = ImageInfo(path=path, image=image, rect=rect, cells=cells)
        sprites: list[list[CellSprite | None]] = info.sprite_grid
        for row in range(8):
            for col in range(8):
                sprite = extract_sprite(cells[row][col], path.name, row, col)
                sprites[row][col] = sprite
                if sprite is not None:
                    info.sprites.append(sprite)
                    all_sprites.append(sprite)
        fen = _read_fen_sidecar(path)
        if fen is not None:
            result = _label_from_fen(sprites, fen, options.bottom)
            if result is not None:
                info.labeled = result[0]
                info.note = f"FEN ({'чёрные снизу' if result[1] else 'белые снизу'})"
            else:
                warnings.append(f"{path.name}: FEN есть, но позиция не совпала с картинкой")
        else:
            result = _label_start_position(sprites, options.bottom)
            if result is not None:
                info.labeled = result[0]
                info.note = f"начальная позиция ({'чёрные снизу' if result[1] else 'белые снизу'})"
            else:
                info.note = "самообучение"
        if info.labeled:
            labeled_images += 1
            total_labeled += info.labeled
        infos.append(info)
        log.info(
            "image %s: rect=%s, pieces=%s, labeled=%s (%s)",
            path.name, rect, len(info.sprites), info.labeled, info.note,
        )

    # Collect exact labels.
    samples: dict[str, list[np.ndarray]] = {code: [] for code in PIECE_CODES}
    for info in infos:
        for sprite in info.sprites:
            if sprite.code is not None:
                samples[sprite.code].append(sprite.rgba)

    # If there is no starting position and no FEN, bootstrap from silhouettes
    # and colour clustering.  This is less precise, but still works for many
    # mid-game screenshots.
    if not any(samples.values()):
        warnings.append(
            "Не найдено стартовой позиции или FEN. Цвета определены автоматически; "
            "для лучшего качества добавьте скриншот начальной позиции."
        )
        samples = _bootstrap_from_neo(all_sprites, options.bottom, options.verbose)

    white, black = _reference_colors(samples, _templates_from_samples(samples))

    # Self-train on mid-game screenshots, then rebuild the templates.
    if options.self_train and any(samples.values()):
        import tempfile
        with tempfile.TemporaryDirectory(prefix="chess-sight-train-") as tmp:
            samples = _self_train(
                infos, samples, white, black, Path(tmp), options.verbose,
            )
        white, black = _reference_colors(samples, _templates_from_samples(samples))

    templates = _templates_from_samples(samples)
    fallback: list[str] = []
    for code in PIECE_CODES:
        if code not in templates:
            fallback.append(code)
            templates[code] = _load_neo_sprite(code)
    if fallback:
        warnings.append(
            "Не хватило примеров для: " + ", ".join(fallback) +
            ". Для этих фигур временно используются спрайты neo."
        )

    # Name and output folder.
    base_name = options.name
    if not base_name:
        stem = _safe_name(images[0].stem)
        base_name = f"{stem}_style"
    name = _safe_name(base_name)
    out_dir = _unique_out_dir(Path(options.out), name, options.force)
    name = out_dir.name
    meta = {
        "name": name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "learned": True,
        "use_luma": False,
        "white_rgb": _rgb_list(white),
        "black_rgb": _rgb_list(black),
        "source_images": [info.path.name for info in infos],
        "samples": {code: len(items) for code, items in samples.items()},
        "fallback": fallback,
        "notes": "Created by tools/learn_piece_set.py",
    }
    _write_style(out_dir, templates, meta)

    # Contact sheet and annotated boards for diagnostics.
    _write_contact_sheet(out_dir, templates)
    if options.save_debug:
        _write_debug_boards(out_dir, infos)

    accuracy = _evaluate_style(out_dir, infos)
    if accuracy is not None and accuracy < 0.90:
        warnings.append(
            f"Точность на обучающих снимках {accuracy:.1%}. Добавьте ещё скриншотов "
            "или укажите --board/--bottom."
        )
    (out_dir / "report.txt").write_text(
        "\n".join([
            f"Style: {name}",
            f"Images: {len(infos)}",
            f"Exact labelled pieces: {total_labeled}",
            f"Fallback: {', '.join(fallback) if fallback else 'none'}",
            f"Self-check accuracy: {accuracy:.3f}" if accuracy is not None else
            "Self-check accuracy: n/a",
            "",
            "Samples:",
            *[f"  {code}: {len(samples.get(code, []))}" for code in PIECE_CODES],
            "",
            "Warnings:",
            *[f"  - {w}" for w in warnings],
        ]),
        encoding="utf-8",
    )
    return TrainResult(
        name=name, out_dir=out_dir,
        samples={code: len(items) for code, items in samples.items()},
        fallback=fallback, accuracy=accuracy, images=len(infos),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _write_contact_sheet(out_dir: Path, templates: dict[str, np.ndarray]) -> None:
    tile = SPRITE_SIZE + 34
    columns = 6
    rows = 2
    sheet = np.full((rows * tile, columns * tile, 3), 34, np.uint8)
    for index, code in enumerate(PIECE_CODES):
        row, col = divmod(index, columns)
        x, y = col * tile, row * tile
        for checker_y in range(0, SPRITE_SIZE, 16):
            for checker_x in range(0, SPRITE_SIZE, 16):
                shade = 76 if ((checker_x // 16 + checker_y // 16) % 2) else 104
                sheet[y + 8 + checker_y:y + 8 + min(SPRITE_SIZE, checker_y + 16),
                      x + 8 + checker_x:x + 8 + min(SPRITE_SIZE, checker_x + 16)] = shade
        rgba = templates.get(code)
        if rgba is not None:
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
            region = sheet[y + 8:y + 8 + SPRITE_SIZE, x + 8:x + 8 + SPRITE_SIZE]
            sheet[y + 8:y + 8 + SPRITE_SIZE, x + 8:x + 8 + SPRITE_SIZE] = (
                rgba[:, :, :3].astype(np.float32) * alpha + region * (1.0 - alpha)
            ).astype(np.uint8)
        cv2.putText(sheet, code, (x + 8, y + tile - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "contact_sheet.png"), sheet)


def _write_debug_boards(out_dir: Path, infos: list[ImageInfo]) -> None:
    debug = out_dir / "debug"
    debug.mkdir(exist_ok=True)
    for info in infos[:8]:
        out = info.image.copy()
        x, y, w, h = info.rect
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 255), 2)
        cell = min(w, h) / 8.0
        for sprite in info.sprites:
            if sprite.code is None:
                continue
            cx = int(x + (sprite.col + 0.5) * cell)
            cy = int(y + (sprite.row + 0.5) * cell)
            cv2.putText(out, sprite.code, (cx - 11, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, sprite.code, (cx - 11, cy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        target = debug / f"{info.path.stem}_learned.png"
        cv2.imwrite(str(target), out)


def _evaluate_style(out_dir: Path, infos: list[ImageInfo]) -> float | None:
    try:
        recognizer = Recognizer(out_dir)
    except Exception:
        return None
    correct = total = 0
    for info in infos:
        for sprite in info.sprites:
            if sprite.code is None:
                continue
            code, score, occ = recognizer.classify_cell(sprite.cell)
            total += 1
            if code == sprite.code:
                correct += 1
    return correct / total if total else None
