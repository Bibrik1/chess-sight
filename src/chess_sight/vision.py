from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import PIECES_DIR, PIECES_ROOT
from .geometry import BoardGeometry

log = logging.getLogger("chess_sight.vision")

PIECE_CODES = ("wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk")
WHITE_CODES = ("wp", "wn", "wb", "wr", "wq", "wk")
BLACK_CODES = ("bp", "bn", "bb", "br", "bq", "bk")
INPUT_SIZE = 64
SCALES = (0.86, 0.94, 1.0, 1.06)
OFFSETS = ((-1, 0), (0, 0), (1, 0), (0, -1), (0, 1))
UNKNOWN = "?"
EMPTY = None


@dataclass(frozen=True)
class Observation:
    grid: tuple[tuple[str | None, ...], ...]
    scores: tuple[tuple[float, ...], ...]
    occ: tuple[tuple[float, ...], ...]
    timestamp: float
    frame_w: int
    frame_h: int

    @property
    def grid_hash(self) -> tuple:
        return self.grid

    def flat(self) -> list[str | None]:
        return [cell for row in self.grid for cell in row]


@dataclass
class PieceStyle:
    name: str
    path: Path
    templates: dict[str, list[tuple[np.ndarray, float]]]
    white_lab: np.ndarray
    black_lab: np.ndarray
    white_bgr: np.ndarray
    black_bgr: np.ndarray
    use_luma: bool = False
    learned: bool = False
    min_score: float = 0.40


def _place_alpha(alpha: np.ndarray, size: int, scale: float, dx: int, dy: int) -> np.ndarray:
    s = max(8, int(round(size * scale)))
    resized = cv2.resize(alpha, (s, s), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), np.float32)
    x = (size - s) // 2 + dx
    y = (size - s) // 2 + dy
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(size, x + s), min(size, y + s)
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    canvas[y0:y1, x0:x1] = resized[sy0:sy1, sx0:sx1]
    return canvas


def _estimate_bg(cell: np.ndarray) -> np.ndarray:
    h, w = cell.shape[:2]
    m = max(2, int(min(h, w) * 0.12))
    patches = [
        cell[:m, :m], cell[:m, -m:], cell[-m:, :m], cell[-m:, -m:],
        cell[h // 2 - m // 2:h // 2 + m // 2, :m],
        cell[h // 2 - m // 2:h // 2 + m // 2, -m:],
    ]
    vals = np.concatenate([p.reshape(-1, 3) for p in patches], axis=0)
    return np.median(vals, axis=0)


def _bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    # cv2.cvtColor expects float images in 0..1; use uint8 for the usual 0..255 values.
    arr = np.clip(np.asarray(bgr, np.float32), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def _median_piece_bgr(image: np.ndarray) -> np.ndarray:
    alpha = image[:, :, 3]
    mask = alpha > 128
    if not bool(mask.any()):
        return np.zeros(3, np.float32)
    return np.median(image[:, :, :3][mask], axis=0).astype(np.float32)


def discover_style_dirs(root: Path) -> list[Path]:
    """Return all piece-style folders below ``root``.

    A folder is a style when it contains all twelve ``wp.png`` … ``bk.png``
    sprites.  ``neo`` is always tried first so the built-in style remains the
    default when several styles happen to fit equally well.
    """
    root = Path(root)
    if (root / "wp.png").exists():
        return [root]
    if not root.is_dir():
        return []
    styles = [
        path for path in root.iterdir()
        if path.is_dir() and all((path / f"{code}.png").exists() for code in PIECE_CODES)
    ]
    styles.sort(key=lambda p: (p.name.lower() != "neo", p.name.lower()))
    return styles


def _load_style(path: Path) -> PieceStyle:
    meta: dict = {}
    meta_path = path / "style.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log.warning("cannot read %s: %s", meta_path, exc)
            meta = {}

    templates: dict[str, list[tuple[np.ndarray, float]]] = {}
    medians: dict[str, np.ndarray] = {}
    for code in PIECE_CODES:
        sprite_path = path / f"{code}.png"
        image = cv2.imread(str(sprite_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"piece sprite not found: {sprite_path}")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        alpha = image[:, :, 3].astype(np.float32) / 255.0
        variants = [
            _place_alpha(alpha, INPUT_SIZE, scale, dx, dy)
            for scale in SCALES
            for dx, dy in OFFSETS
        ]
        templates[code] = [(item, float(item.sum())) for item in variants]
        medians[code] = _median_piece_bgr(image)

    def _side_color(codes) -> np.ndarray:
        return np.median(np.stack([medians[c] for c in codes]), axis=0).astype(np.float32)

    white_bgr = _side_color(WHITE_CODES)
    black_bgr = _side_color(BLACK_CODES)

    # style.json stores readable RGB values; accept BGR as a fallback.
    if isinstance(meta.get("white_rgb"), (list, tuple)) and len(meta["white_rgb"]) == 3:
        white_bgr = np.array(meta["white_rgb"][::-1], dtype=np.float32)
    elif isinstance(meta.get("white_bgr"), (list, tuple)) and len(meta["white_bgr"]) == 3:
        white_bgr = np.array(meta["white_bgr"], dtype=np.float32)
    if isinstance(meta.get("black_rgb"), (list, tuple)) and len(meta["black_rgb"]) == 3:
        black_bgr = np.array(meta["black_rgb"][::-1], dtype=np.float32)
    elif isinstance(meta.get("black_bgr"), (list, tuple)) and len(meta["black_bgr"]) == 3:
        black_bgr = np.array(meta["black_bgr"], dtype=np.float32)

    white_lab = _bgr_to_lab(white_bgr)
    black_lab = _bgr_to_lab(black_bgr)
    learned = bool(meta.get("learned", path.name.lower() != "neo"))
    use_luma = bool(meta.get("use_luma", path.name.lower() == "neo"))
    if float(np.linalg.norm(white_lab - black_lab)) < 12.0:
        use_luma = True

    log.info("piece style loaded: %s%s", path.name, " (learned)" if learned else "")
    return PieceStyle(
        name=path.name,
        path=path,
        templates=templates,
        white_lab=white_lab,
        black_lab=black_lab,
        white_bgr=white_bgr,
        black_bgr=black_bgr,
        use_luma=use_luma,
        learned=learned,
    )


class Recognizer:
    """Recognises chess pieces in 64x64 cell crops.

    The classifier is colour/shape based rather than a neural net: it compares
    the observed silhouette with the piece sprites and determines the piece
    colour from the sprite palette.  The built-in ``neo`` style uses absolute
    luminance, while learned styles use the actual colours sampled during
    training (so green/blue and other custom sets work).  Saturated cosmetic
    overlays ("hats") are masked out, so a king in a blue hat is still a king.
    """

    def __init__(self, pieces_dir: Path = PIECES_ROOT):
        self.styles: list[PieceStyle] = []
        for path in discover_style_dirs(Path(pieces_dir)):
            try:
                self.styles.append(_load_style(path))
            except Exception:
                log.exception("cannot load piece style %s", path)
        if not self.styles:
            # A very old installation may only have the neo directory.
            if Path(pieces_dir) != PIECES_DIR and (PIECES_DIR / "wp.png").exists():
                self.styles.append(_load_style(PIECES_DIR))
            if not self.styles:
                raise FileNotFoundError(f"no piece styles found in {pieces_dir}")
        # Reuse recognition results for cells whose pixels did not change.
        # A static board then costs almost nothing, while a move or a highlight
        # still reclassifies the affected squares.
        self._cache: dict[tuple[int, int], tuple[np.ndarray, str | None, float, float]] = {}

    @property
    def style_names(self) -> tuple[str, ...]:
        return tuple(style.name for style in self.styles)

    @staticmethod
    def _cosmetic_mask(style: PieceStyle, cell_lab: np.ndarray, dist: np.ndarray,
                       sat: np.ndarray, generic_hat: np.ndarray) -> np.ndarray:
        if style.use_luma or not style.learned:
            return generic_hat
        # A learned style can itself be very colourful (green/blue pieces), so
        # "saturated" alone must not be treated as a hat.  Only pixels that are
        # both saturated and far from the style's two piece palettes are masked.
        dw = np.linalg.norm(cell_lab - style.white_lab, axis=2)
        db = np.linalg.norm(cell_lab - style.black_lab, axis=2)
        far = np.minimum(dw, db)
        mask = (sat > 0.35) & (dist > 28.0) & (far > 55.0)
        mask |= generic_hat & (far > 45.0)
        return mask

    @staticmethod
    def _shape_score(dn: np.ndarray, dn_sum: float, alpha: np.ndarray,
                     alpha_sum: float, cosmetic: np.ndarray) -> float:
        inter = float(np.minimum(dn, alpha).sum())
        a_sum = alpha_sum
        if bool(cosmetic.any()):
            inter -= float(np.minimum(dn[cosmetic], alpha[cosmetic]).sum())
            a_sum -= float(alpha[cosmetic].sum())
        return 2.0 * inter / max(1e-6, dn_sum + a_sum)

    def classify_cell(self, cell_bgr: np.ndarray) -> tuple[str | None, float, float]:
        """Return (piece code | None | '?', shape score, occupancy)."""
        if cell_bgr.shape[0] != INPUT_SIZE or cell_bgr.shape[1] != INPUT_SIZE:
            cell_bgr = cv2.resize(cell_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        cell = cell_bgr.astype(np.float32)
        bg = _estimate_bg(cell)
        diff = cell - bg
        dist = np.linalg.norm(diff, axis=2)

        hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1].astype(np.float32) / 255.0
        # Generic cosmetic overlay detection for the built-in monochrome style.
        generic_hat = (sat > 0.42) & (dist > 35.0)
        cell_lab = cv2.cvtColor(
            np.clip(cell, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB,
        ).astype(np.float32)

        core = dist[12:59, 12:59]
        occ = float(np.mean(core > 35.0))
        # A real piece covers a large part of the cell (20%+).  Small values
        # come from square highlights, the last-move tint or selection
        # outlines, which must not turn an empty square into UNKNOWN.
        if occ < 0.06:
            return None, 1.0, occ

        # Find the best silhouette for every style, then combine it with the
        # style's colour confidence.  This lets a learned green/blue style win
        # over neo even when both silhouettes are similar.
        best: tuple[float, float, str, PieceStyle] | None = None
        for style in self.styles:
            cosmetic = self._cosmetic_mask(style, cell_lab, dist, sat, generic_hat)
            dn = dist.copy()
            dn[cosmetic] = 0.0
            scale = max(1e-6, float(np.percentile(dn, 99.5)))
            dn /= scale
            np.clip(dn, 0.0, 1.0, out=dn)
            dn_sum = float(dn.sum())

            best_shape = -1.0
            best_code: str | None = None
            best_alpha: np.ndarray | None = None
            for code, variants in style.templates.items():
                for alpha, alpha_sum in variants:
                    score = self._shape_score(dn, dn_sum, alpha, alpha_sum, cosmetic)
                    if score > best_shape:
                        best_shape = score
                        best_code = code
                        best_alpha = alpha
            if best_code is None or best_alpha is None:
                continue

            mask = best_alpha > 0.5
            if bool(cosmetic.any()):
                mask = mask & ~cosmetic
            if int(mask.sum()) < 20:
                continue
            median_luma = float(np.median(
                cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)[mask]
            ))
            median_lab = np.median(cell_lab[mask], axis=0)
            dw = float(np.linalg.norm(median_lab - style.white_lab))
            db = float(np.linalg.norm(median_lab - style.black_lab))

            if style.use_luma:
                color = "w" if median_luma > 140.0 else "b"
            elif abs(dw - db) < 3.0 and float(
                np.linalg.norm(style.white_lab - style.black_lab)
            ) < 10.0:
                color = "w" if median_luma > 140.0 else "b"
            else:
                color = "w" if dw <= db else "b"

            color_conf = max(0.0, 1.0 - min(dw, db) / 70.0)
            combined = best_shape * (0.5 + 0.5 * color_conf)
            candidate = (combined, best_shape, color + best_code[1], style)
            if best is None or candidate[0] > best[0]:
                best = candidate

        if best is None or best[1] < 0.40:
            return UNKNOWN, 0.0 if best is None else best[1], occ
        return best[2], best[1], occ

    def recognize(self, frame_bgr: np.ndarray, geometry: BoardGeometry,
                  timestamp: float | None = None) -> Observation:
        fh, fw = frame_bgr.shape[:2]
        grid: list[list[str | None]] = []
        scores: list[list[float]] = []
        occs: list[list[float]] = []
        for row in range(8):
            grid_row: list[str | None] = []
            score_row: list[float] = []
            occ_row: list[float] = []
            for col in range(8):
                x, y, w, h = geometry.cell_rect(row, col)
                x0, y0 = max(0, x), max(0, y)
                x1, y1 = min(fw, x + w), min(fh, y + h)
                if x1 - x0 < 4 or y1 - y0 < 4:
                    grid_row.append(UNKNOWN)
                    score_row.append(0.0)
                    occ_row.append(0.0)
                    continue
                cell = frame_bgr[y0:y1, x0:x1]
                cached = self._cache.get((row, col))
                if (cached is not None
                        and cached[0].shape == cell.shape
                        and float(cv2.absdiff(cell, cached[0]).mean()) < 0.5):
                    code, score, occ = cached[1], cached[2], cached[3]
                else:
                    code, score, occ = self.classify_cell(cell)
                    self._cache[(row, col)] = (cell.copy(), code, score, occ)
                grid_row.append(code)
                score_row.append(score)
                occ_row.append(occ)
            grid.append(grid_row)
            scores.append(score_row)
            occs.append(occ_row)
        return Observation(
            grid=tuple(tuple(r) for r in grid),
            scores=tuple(tuple(r) for r in scores),
            occ=tuple(tuple(r) for r in occs),
            timestamp=time.monotonic() if timestamp is None else timestamp,
            frame_w=fw,
            frame_h=fh,
        )

    def clear_cache(self) -> None:
        self._cache.clear()


def draw_debug(frame_bgr: np.ndarray, geometry: BoardGeometry,
               observation: Observation | None = None) -> np.ndarray:
    """Draw the board grid and recognised codes on a copy of the frame."""
    out = frame_bgr.copy()
    x, y, w, h = (int(round(v)) for v in geometry.as_tuple())
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 220, 255), 2)
    for i in range(9):
        cx = int(round(geometry.left + i * geometry.cell))
        cy = int(round(geometry.top + i * geometry.cell))
        cv2.line(out, (cx, int(geometry.top)), (cx, int(geometry.bottom)), (0, 220, 255), 1)
        cv2.line(out, (int(geometry.left), cy), (int(geometry.right), cy), (0, 220, 255), 1)
    if observation is not None:
        for row in range(8):
            for col in range(8):
                code = observation.grid[row][col]
                if not code or code == UNKNOWN:
                    continue
                px = int(geometry.left + (col + 0.5) * geometry.cell)
                py = int(geometry.top + (row + 0.5) * geometry.cell)
                cv2.putText(out, code, (px - 12, py + 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, code, (px - 12, py + 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out
