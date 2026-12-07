from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.json"
ASSETS_DIR = PROJECT_ROOT / "assets"
PIECES_ROOT = ASSETS_DIR / "pieces"
PIECES_DIR = PIECES_ROOT / "neo"
OPENINGS_PATH = ASSETS_DIR / "openings.txt"
TRAINING_DIR = PROJECT_ROOT / "training"
TRAINING_INCOMING = TRAINING_DIR / "incoming"
BIN_DIR = PROJECT_ROOT / "bin"
SAMPLES_DIR = PROJECT_ROOT / "samples"


def find_stockfish() -> Path | None:
    candidates = [
        BIN_DIR / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe",
        BIN_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
        BIN_DIR / "stockfish" / "stockfish.exe",
    ]
    for path in candidates:
        if path.exists():
            return path
    for path in BIN_DIR.rglob("stockfish*.exe"):
        return path
    return None


@dataclass
class BoardConfig:
    # Board rectangle relative to the captured window frame.
    x: int = 0
    y: int = 0
    w: int = 800
    h: int = 800
    flipped: bool = False
    window_hwnd: int | None = None
    window_title: str = ""
    frame_w: int = 0
    frame_h: int = 0
    # Whether the WGC frame corresponds to the client area or the whole window.
    frame_origin: str = "client"  # client | window
    start_turn: str = "auto"  # auto | white | black

    def is_valid(self) -> bool:
        return self.w >= 80 and self.h >= 80 and self.window_hwnd is not None


@dataclass
class EngineConfig:
    path: str = ""
    depth: int = 20
    movetime_ms: int = 1800
    multipv: int = 3
    threads: int = 6
    hash_mb: int = 256
    classify_depth: int = 11
    pgn_depth: int = 14
    pgn_movetime_ms: int = 400

    def resolved_path(self) -> str:
        if self.path and Path(self.path).exists():
            return self.path
        found = find_stockfish()
        return str(found) if found else self.path


@dataclass
class OverlayConfig:
    show_eval_bar: bool = True
    show_arrows: bool = True
    show_history: bool = True
    show_quality: bool = True
    quality_labels: bool = True
    arrow_count: int = 3
    opacity: float = 0.94
    panel_side: str = "auto"  # auto | left | right
    hide_when_inactive: bool = False


@dataclass
class ClassifyConfig:
    excellent: float = 0.02
    good: float = 0.05
    inaccuracy: float = 0.10
    mistake: float = 0.20
    brilliant: bool = True
    great: bool = True
    book: bool = True
    miss: bool = True
    # chess.com brilliant criteria (expected-points percentages).
    brilliant_max_loss: float = 4.0
    brilliant_min_win: float = 25.0


@dataclass
class AppConfig:
    board: BoardConfig | None = None
    engine: EngineConfig = field(default_factory=EngineConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    classify: ClassifyConfig = field(default_factory=ClassifyConfig)
    capture_fps: float = 8.0
    auto_flip: bool = True
    version: int = 3

    def __post_init__(self) -> None:
        if not self.engine.path:
            found = find_stockfish()
            if found:
                self.engine.path = str(found)


def _from_dict(cls, data: dict[str, Any]):
    allowed = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in allowed})


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    if not path.exists():
        cfg = AppConfig()
        save_config(cfg, path)
        return cfg
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return AppConfig()
    board_raw = raw.get("board")
    board = _from_dict(BoardConfig, board_raw) if isinstance(board_raw, dict) else None
    version = int(raw.get("version", 1))
    capture_fps = float(raw.get("capture_fps", 8.0))
    if version < 2:
        # The recogniser now caches unchanged cells, so a higher frame rate is
        # cheap and makes move detection much less sensitive to animations.
        capture_fps = max(8.0, capture_fps)
    return AppConfig(
        board=board,
        engine=_from_dict(EngineConfig, raw.get("engine", {})),
        overlay=_from_dict(OverlayConfig, raw.get("overlay", {})),
        classify=_from_dict(ClassifyConfig, raw.get("classify", {})),
        capture_fps=capture_fps,
        auto_flip=bool(raw.get("auto_flip", True)),
        version=3,
    )


def save_config(cfg: AppConfig, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(cfg)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def default_cpu_threads() -> int:
    count = os.cpu_count() or 4
    return max(1, min(8, count // 2))
