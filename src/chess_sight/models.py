from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class Line:
    multipv: int
    score_cp: int | None  # White POV, mate scores are +/-30000
    mate: int | None      # White POV, positive = White mates
    pv: tuple[chess.Move, ...]
    depth: int = 0
    seldepth: int = 0


@dataclass(frozen=True)
class AnalysisSnapshot:
    fen: str
    generation: int
    lines: tuple[Line, ...]
    depth: int
    final: bool
    timestamp: float


@dataclass(frozen=True)
class Quality:
    key: str
    label: str
    symbol: str
    color: str


QUALITIES: dict[str, Quality] = {
    "brilliant": Quality("brilliant", "Бриллиант", "!!", "#00e5ff"),
    "great": Quality("great", "Сильный ход", "!", "#448aff"),
    "best": Quality("best", "Лучший", "★", "#4caf50"),
    "excellent": Quality("excellent", "Отличный", "✓", "#26a69a"),
    "good": Quality("good", "Хороший", "·", "#9ccc65"),
    "book": Quality("book", "Теория", "▤", "#b08968"),
    "inaccuracy": Quality("inaccuracy", "Неточность", "?!", "#ffc107"),
    "mistake": Quality("mistake", "Ошибка", "?", "#ff9800"),
    "miss": Quality("miss", "Упущен шанс", "✗", "#ff5252"),
    "blunder": Quality("blunder", "Зевок", "??", "#f44336"),
    "unknown": Quality("unknown", "—", "", "#9e9e9e"),
}


@dataclass
class MoveRecord:
    ply: int
    move: chess.Move
    san: str
    quality: str
    label: str
    symbol: str
    color: str
    loss: float = 0.0            # win-percentage points lost
    accuracy: float | None = None
    eval_after_cp: int | None = None
    eval_after_mate: int | None = None
    eval_before_cp: int | None = None
    best_move: chess.Move | None = None
    depth: int | None = None
    mover: chess.Color = chess.WHITE
    is_book: bool = False

    @property
    def eval_after_white(self) -> int | None:
        return self.eval_after_cp

    @property
    def eval_text(self) -> str:
        from .classify import format_eval
        return format_eval(self.eval_after_cp, self.eval_after_mate)
