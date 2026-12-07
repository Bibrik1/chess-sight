from __future__ import annotations

import math

import chess

from .book import BOOK
from .config import ClassifyConfig
from .models import AnalysisSnapshot, MoveRecord, QUALITIES, Quality

PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 100.0,
}

# A brilliant move may not lose more than this many win-probability points.
BRILLIANT_MAX_LOSS = 4.0
# The player must still have at least this much winning chances afterwards.
BRILLIANT_MIN_WIN = 25.0


def cp_to_win(cp: float) -> float:
    """Lichess-style winning probability in percent (White POV)."""
    cp = max(-1000.0, min(1000.0, float(cp)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def win_prob(score_cp: int | None, mate: int | None, mover: chess.Color) -> float:
    if mate is not None:
        white = 100.0 if mate > 0 else 0.0
    elif score_cp is not None:
        white = cp_to_win(score_cp)
    else:
        white = 50.0
    return white if mover == chess.WHITE else 100.0 - white


def win_prob_white(score_cp: int | None, mate: int | None) -> float:
    if mate is not None:
        return 100.0 if mate > 0 else 0.0
    if score_cp is None:
        return 50.0
    return cp_to_win(score_cp)


def move_accuracy(win_before: float, win_after: float) -> float:
    loss = max(0.0, win_before - win_after)
    acc = 103.1668 * math.exp(-0.04354 * loss) - 3.1669
    return max(0.0, min(100.0, acc))


def format_eval(score_cp: int | None, mate: int | None = None) -> str:
    if mate is not None:
        return f"M{mate}" if mate > 0 else f"-M{abs(mate)}"
    if score_cp is None:
        return "—"
    value = score_cp / 100.0
    if abs(value) < 0.05:
        return "0.0"
    return f"{value:+.1f}"


# ---------------------------------------------------------------------------
# Static exchange evaluation (SEE)
#
# python-chess does not ship a public SEE routine, so a small recursive
# evaluator is used here.  It is only invoked for a handful of candidate
# moves per game, therefore clarity is more important than raw speed.
# ---------------------------------------------------------------------------

def _value(piece: chess.Piece | None) -> float:
    if piece is None:
        return 0.0
    return PIECE_VALUES.get(piece.piece_type, 0.0)


def _captures_to(board: chess.Board, target: chess.Square,
                 side: chess.Color) -> list[chess.Move]:
    moves: list[chess.Move] = []
    for square in board.attackers(side, target):
        piece = board.piece_at(square)
        if piece is None:
            continue
        move = chess.Move(square, target)
        if piece.piece_type == chess.PAWN and chess.square_rank(target) in (0, 7):
            move = chess.Move(square, target, promotion=chess.QUEEN)
        if board.is_legal(move):
            moves.append(move)
    moves.sort(key=lambda m: _value(board.piece_at(m.from_square)))
    return moves


def see_best_gain(board: chess.Board, target: chess.Square,
                  side: chess.Color, depth: int = 0) -> float:
    """Best material gain for ``side`` from captures on ``target``.

    Recaptures are included, so x-ray attacks and defended pieces are handled
    correctly.  A side may always decline a capture, hence the initial 0.
    """
    if depth >= 12:
        return 0.0
    best = 0.0
    for move in _captures_to(board, target, side):
        captured = board.piece_at(target)
        gain = _value(captured)
        child = board.copy(stack=False)
        child.push(move)
        reply = see_best_gain(child, target, not side, depth + 1)
        best = max(best, gain - reply)
    return best


def see_move(board: chess.Board, move: chess.Move) -> float:
    """SEE of ``move`` from the point of view of the side that plays it."""
    captured = board.piece_at(move.to_square)
    gain = _value(captured)
    child = board.copy(stack=False)
    child.push(move)
    reply = see_best_gain(child, move.to_square, not board.turn)
    return gain - reply


def is_sacrifice(board_before: chess.Board, board_after: chess.Board,
                 move: chess.Move, mover: chess.Color) -> bool:
    """Chess.com-style sacrifice test for the piece that just moved.

    The piece must be en prise, worth more than anything it captured, and the
    opponent must be able to win material by capturing it (SEE > 0).  SEE also
    verifies that the material cannot simply be recovered by an immediate
    recapture.
    """
    if move.promotion is not None:
        return False
    piece = board_after.piece_at(move.to_square)
    if piece is None or piece.piece_type == chess.KING:
        return False
    captured = board_before.piece_at(move.to_square)
    sacrificed = _value(piece) - _value(captured)
    if sacrificed <= 0.5:
        return False
    if not board_after.attackers(not mover, move.to_square):
        return False
    gain = see_best_gain(board_after, move.to_square, not mover)
    return gain >= 1.0


def _is_great(before: AnalysisSnapshot, before_win: float, mover: chess.Color) -> bool:
    if before_win >= 95.0 or len(before.lines) < 2:
        return False
    second = before.lines[1]
    second_win = win_prob(second.score_cp, second.mate, mover)
    # The move is the only move that keeps the game alive / winning.
    return (before_win - second_win) >= 12.0


def _only_winning_move(before: AnalysisSnapshot, before_win: float,
                       mover: chess.Color) -> bool:
    if len(before.lines) < 2:
        return False
    second = before.lines[1]
    second_win = win_prob(second.score_cp, second.mate, mover)
    return (before_win - second_win) >= 12.0


def _is_brilliant(before: AnalysisSnapshot, board_before: chess.Board,
                  board_after: chess.Board, move: chess.Move, mover: chess.Color,
                  best_move: chess.Move, before_win: float, after_win: float,
                  loss: float, cfg: ClassifyConfig) -> bool:
    if not cfg.brilliant or board_after.is_checkmate():
        return False
    if move.promotion is not None:
        return False
    max_loss = max(0.0, float(cfg.brilliant_max_loss))
    min_win = max(0.0, float(cfg.brilliant_min_win))
    if loss > max_loss or after_win < min_win:
        return False

    engine_best = move == best_move
    only_move = _only_winning_move(before, before_win, mover)
    if not engine_best and not (only_move and loss <= 2.0):
        return False

    return is_sacrifice(board_before, board_after, move, mover)


def _is_miss(before: AnalysisSnapshot, move: chess.Move, best_move: chess.Move,
             before_win: float, after_win: float, loss: float,
             cfg: ClassifyConfig) -> bool:
    """A winning chance (often a forced mate) was missed."""
    if not cfg.miss or move == best_move:
        return False
    if before_win < 85.0 or after_win >= 60.0 or loss < 15.0:
        return False
    best_line = before.lines[0] if before.lines else None
    return bool(best_line is not None and best_line.mate is not None) or before_win >= 92.0


def _set_quality(base: MoveRecord, key: str) -> None:
    q: Quality = QUALITIES[key]
    base.quality = q.key
    base.label = q.label
    base.symbol = q.symbol
    base.color = q.color


def classify_move(
    before: AnalysisSnapshot | None,
    after: AnalysisSnapshot | None,
    move: chess.Move,
    board_before: chess.Board,
    board_after: chess.Board,
    cfg: ClassifyConfig,
) -> MoveRecord:
    mover = board_before.turn
    san = board_before.san(move)
    base = MoveRecord(
        ply=board_before.ply(),
        move=move,
        san=san,
        quality="unknown",
        label=QUALITIES["unknown"].label,
        symbol=QUALITIES["unknown"].symbol,
        color=QUALITIES["unknown"].color,
        mover=mover,
    )

    # Theory can be recognised even before Stockfish has replied, so the book
    # icon appears immediately with the move.
    is_book = bool(cfg.book and BOOK.contains(board_before, move))
    base.is_book = is_book
    if board_after.is_checkmate():
        _set_quality(base, "best")
    elif is_book:
        _set_quality(base, "book")

    if after is not None and after.lines:
        after_line = after.lines[0]
        base.eval_after_cp = after_line.score_cp
        base.eval_after_mate = after_line.mate
        base.depth = after.depth

    if before is None or not before.lines or after is None or not after.lines:
        return base

    best_line = before.lines[0]
    if not best_line.pv:
        return base
    best_move = best_line.pv[0]
    after_line = after.lines[0]

    before_win = win_prob(best_line.score_cp, best_line.mate, mover)
    after_win = win_prob(after_line.score_cp, after_line.mate, mover)
    loss = max(0.0, before_win - after_win)
    ep_loss = loss / 100.0

    if board_after.is_checkmate():
        key = "best"
    elif is_book:
        key = "book"
    elif _is_brilliant(
        before, board_before, board_after, move, mover, best_move,
        before_win, after_win, loss, cfg,
    ):
        key = "brilliant"
    elif move == best_move:
        if cfg.great and _is_great(before, before_win, mover):
            key = "great"
        else:
            key = "best"
    elif _only_winning_move(before, before_win, mover):
        key = "great" if cfg.great else "best"
    elif _is_miss(before, move, best_move, before_win, after_win, loss, cfg):
        key = "miss"
    elif ep_loss <= cfg.excellent:
        key = "excellent"
    elif ep_loss <= cfg.good:
        key = "good"
    elif ep_loss <= cfg.inaccuracy:
        key = "inaccuracy"
    elif ep_loss <= cfg.mistake:
        key = "mistake"
    else:
        key = "blunder"

    _set_quality(base, key)
    base.loss = loss
    base.accuracy = None if key == "book" else move_accuracy(before_win, after_win)
    base.eval_after_cp = after_line.score_cp
    base.eval_after_mate = after_line.mate
    base.eval_before_cp = best_line.score_cp
    base.best_move = best_move
    base.depth = after.depth
    return base


def quality_for(key: str) -> Quality:
    return QUALITIES.get(key, QUALITIES["unknown"])
