from __future__ import annotations

import time
from dataclasses import dataclass, field

import chess

from .geometry import BoardGeometry
from .vision import Observation, UNKNOWN

START_FEN = chess.STARTING_FEN

# Matching tolerances, expressed in "wrong cells".  A single misread cell costs
# 1.0, an unrecognised cell costs 0.25, and cells whose recognition score is low
# are down-weighted by :func:`grid_mismatch`.
SAME_TOLERANCE = 0.75      # treat as the same position
MOVE_TOLERANCE = 1.5       # accept a single legal move
NOISE_TOLERANCE = 2.0      # keep the current position instead of resetting
RESET_TOLERANCE = 6.0      # a clearly different position may be a new game
RESET_AFTER = 6.0          # seconds of persistent mismatch before resyncing
STABLE_SECONDS = 0.22      # grid must stay unchanged this long


@dataclass
class MoveEvent:
    move: chess.Move
    san: str
    board_before: chess.Board
    board_after: chess.Board
    flipped: bool


@dataclass
class ResetEvent:
    board: chess.Board
    flipped: bool
    reason: str
    keep_history: bool = False


@dataclass
class UpdateResult:
    events: list[MoveEvent | ResetEvent] = field(default_factory=list)
    flipped_changed: bool = False
    status: str = ""

    @property
    def event(self) -> MoveEvent | ResetEvent | None:
        """Last event, kept for compatibility with single-event callers."""
        return self.events[-1] if self.events else None


def board_to_grid(board: chess.Board, flipped: bool) -> tuple[tuple[str | None, ...], ...]:
    grid: list[list[str | None]] = [[None] * 8 for _ in range(8)]
    for square, piece in board.piece_map().items():
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        if flipped:
            row, col = rank, 7 - file
        else:
            row, col = 7 - rank, file
        grid[row][col] = ("w" if piece.color == chess.WHITE else "b") + piece.symbol().lower()
    return tuple(tuple(row) for row in grid)


def grid_mismatch(expected: tuple[tuple[str | None, ...], ...],
                  observed: tuple[tuple[str | None, ...], ...],
                  scores: tuple[tuple[float, ...], ...] | None = None) -> float:
    """Distance between two grids.

    ``scores`` is the recogniser confidence for every observed cell.  Cells
    with a low score are treated as uncertain, so one unstable sprite cannot
    make the tracker abandon a good position.
    """
    total = 0.0
    for row in range(8):
        for col in range(8):
            exp = expected[row][col]
            obs = observed[row][col]
            if obs == UNKNOWN:
                total += 0.25
                continue
            if exp == obs:
                continue
            if scores is not None and scores[row][col] < 0.50:
                total += 0.25
            else:
                total += 1.0
    return total


def _piece_from_code(code: str) -> chess.Piece | None:
    if not code or code == UNKNOWN or len(code) != 2:
        return None
    color = chess.WHITE if code[0] == "w" else chess.BLACK
    try:
        return chess.Piece.from_symbol(code[1].upper() if color == chess.WHITE else code[1])
    except ValueError:
        return None


def _grid_to_board(grid: tuple[tuple[str | None, ...], ...], flipped: bool) -> chess.Board:
    board = chess.Board(None)  # type: ignore[arg-type]
    for row in range(8):
        for col in range(8):
            code = grid[row][col]
            if not code or code == UNKNOWN:
                continue
            piece = _piece_from_code(code)
            if piece is None:
                continue
            if flipped:
                square = chess.square(7 - col, row)
            else:
                square = chess.square(col, 7 - row)
            board.set_piece_at(square, piece)
    board.turn = chess.WHITE
    board.castling_rights = 0
    board.ep_square = None
    board.halfmove_clock = 0
    board.fullmove_number = 1
    board.clear_stack()
    return board


def _infer_castling(board: chess.Board) -> int:
    rights = 0
    wk = board.piece_at(chess.E1)
    bk = board.piece_at(chess.E8)
    if wk == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights |= chess.BB_H1
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights |= chess.BB_A1
    if bk == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights |= chess.BB_H8
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights |= chess.BB_A8
    return rights


def _set_turn_and_validate(board: chess.Board, start_turn: str) -> chess.Board | None:
    kings_ok = (
        board.king(chess.WHITE) is not None
        and board.king(chess.BLACK) is not None
    )
    if not kings_ok:
        return None
    for square, piece in board.piece_map().items():
        if piece.piece_type == chess.PAWN and chess.square_rank(square) in (0, 7):
            return None

    board.castling_rights = _infer_castling(board)

    if start_turn == "white":
        turns = [chess.WHITE]
    elif start_turn == "black":
        turns = [chess.BLACK]
    else:
        white_check = board.is_attacked_by(chess.BLACK, board.king(chess.WHITE))
        black_check = board.is_attacked_by(chess.WHITE, board.king(chess.BLACK))
        if white_check and not black_check:
            turns = [chess.WHITE]
        elif black_check and not white_check:
            turns = [chess.BLACK]
        else:
            turns = [chess.WHITE, chess.BLACK]

    for turn in turns:
        board.turn = turn
        board.ep_square = None
        board.halfmove_clock = 0
        board.fullmove_number = 1
        board.clear_stack()
        if board.is_valid():
            return board
    return None


def board_from_grid(grid: tuple[tuple[str | None, ...], ...], flipped: bool,
                    start_turn: str = "auto") -> chess.Board | None:
    """Build a validated board from a recognised grid (used by calibration)."""
    board = _grid_to_board(grid, flipped)
    return _set_turn_and_validate(board, start_turn)


class GameTracker:
    """Follows the board on screen and converts observations into legal moves.

    The tracker is deliberately forgiving: a single unstable sprite must not
    reset the game.  It first tries to explain the observed grid with one legal
    move, then with a short legal sequence (to recover from a missed frame),
    and only after a long, clearly different observation does it resynchronise.
    """

    def __init__(self, flipped: bool = False, auto_flip: bool = True,
                 start_turn: str = "auto"):
        self.flipped = flipped
        self.auto_flip = auto_flip
        self.start_turn = start_turn
        self.board: chess.Board | None = None
        self._last_hash: tuple | None = None
        self._stable_since = 0.0
        self._processed = False
        self._unmatched_since: float | None = None
        self._last_reset_attempt = 0.0
        self._last_status = ""

    def reset(self) -> None:
        self.board = None
        self._last_hash = None
        self._stable_since = 0.0
        self._processed = False
        self._unmatched_since = None
        self._last_reset_attempt = 0.0
        self._last_status = ""

    def set_flipped(self, flipped: bool) -> None:
        self.flipped = flipped
        self._last_hash = None
        self._processed = False
        self._unmatched_since = None

    def update(self, obs: Observation, now: float | None = None) -> UpdateResult:
        now = time.monotonic() if now is None else now
        h = obs.grid
        if h != self._last_hash:
            self._last_hash = h
            self._stable_since = now
            self._processed = False
            return UpdateResult()

        if not self._processed:
            if now - self._stable_since < STABLE_SECONDS:
                return UpdateResult()
            self._processed = True
            return self._process_stable(obs, now)

        if self.board is not None and self._unmatched_since is not None:
            if (now - self._unmatched_since >= RESET_AFTER
                    and now - self._last_reset_attempt >= 2.0):
                self._last_reset_attempt = now
                expected = board_to_grid(self.board, self.flipped)
                mismatch = grid_mismatch(expected, obs.grid, obs.scores)
                if mismatch >= RESET_TOLERANCE:
                    return self._initialize(
                        obs, "Позиция восстановлена", keep_history=True,
                    )
        return UpdateResult()

    def _process_stable(self, obs: Observation, now: float) -> UpdateResult:
        if self.board is None:
            return self._initialize(obs, "Позиция распознана")

        expected = board_to_grid(self.board, self.flipped)
        mismatch = grid_mismatch(expected, obs.grid, obs.scores)
        if mismatch <= SAME_TOLERANCE:
            self._unmatched_since = None
            self._last_status = ""
            return UpdateResult()

        # The board may simply have been flipped (chess.com does this
        # automatically when playing as Black, and the user can do it by hand).
        if self.auto_flip:
            alt_flipped = not self.flipped
            alt_mismatch = grid_mismatch(
                board_to_grid(self.board, alt_flipped), obs.grid, obs.scores,
            )
            if alt_mismatch <= SAME_TOLERANCE:
                self.flipped = alt_flipped
                self._unmatched_since = None
                self._last_status = ""
                return UpdateResult(flipped_changed=True, status="Доска перевёрнута")

        # One legal move, in the current orientation and with the current turn.
        move = self._match_move(self.board, obs)
        if move is not None:
            return self._apply_move(move)

        # If the game was picked up mid-way, the side to move may have been
        # guessed incorrectly.  Try the other side before giving up.
        move = self._match_move(self.board, obs, turn=not self.board.turn)
        if move is not None:
            self.board.turn = not self.board.turn
            return self._apply_move(move)

        # The board may have been flipped *and* a move may have been played.
        if self.auto_flip:
            alt_flipped = not self.flipped
            move = self._match_move(self.board, obs, flipped=alt_flipped)
            if move is None:
                move = self._match_move(
                    self.board, obs, flipped=alt_flipped, turn=not self.board.turn,
                )
                if move is not None:
                    self.board.turn = not self.board.turn
            if move is not None:
                self.flipped = alt_flipped
                return self._apply_move(move, flipped_changed=True)

        # A fast opponent reply may have arrived between two captured frames.
        # Recover a whole sequence of legal moves instead of resetting.
        moves = self._match_sequence(self.board, obs)
        if moves is None:
            moves = self._match_sequence(self.board, obs, turn=not self.board.turn)
            if moves is not None:
                self.board.turn = not self.board.turn
        if moves is not None:
            return self._apply_sequence(moves)

        if self.auto_flip:
            alt_flipped = not self.flipped
            moves = self._match_sequence(self.board, obs, flipped=alt_flipped)
            if moves is None:
                moves = self._match_sequence(
                    self.board, obs, flipped=alt_flipped, turn=not self.board.turn,
                )
                if moves is not None:
                    self.board.turn = not self.board.turn
            if moves is not None:
                self.flipped = alt_flipped
                return self._apply_sequence(moves, flipped_changed=True)

        # A clearly different observation may be the beginning of a new game.
        # Detect it before the generic resync timeout so the opening moves are
        # not missed.  This is deliberately limited to the first few plies.
        if mismatch >= RESET_TOLERANCE:
            new_game = self._detect_new_game(obs)
            if new_game is not None:
                flip, moves = new_game
                flipped_changed = flip != self.flipped
                self.flipped = flip
                self.board = chess.Board()
                self._unmatched_since = None
                self._last_status = ""
                events: list[MoveEvent | ResetEvent] = [ResetEvent(
                    self.board.copy(stack=False), flip, "Новая партия",
                    keep_history=False,
                )]
                for move in moves:
                    events.extend(self._apply_move(move).events)
                return UpdateResult(events=events, flipped_changed=flipped_changed)

        # One or two unstable cells are noise, not a new game.  Keep the
        # current board and wait for a cleaner frame.
        if mismatch <= NOISE_TOLERANCE:
            self._unmatched_since = None
            self._last_status = ""
            return UpdateResult()

        if self._unmatched_since is None:
            self._unmatched_since = now
        self._last_status = "Не удаётся сопоставить позицию"
        return UpdateResult(status=self._last_status)

    def _apply_move(self, move: chess.Move, flipped_changed: bool = False) -> UpdateResult:
        assert self.board is not None
        before = self.board.copy(stack=False)
        san = before.san(move)
        self.board.push(move)
        self._unmatched_since = None
        self._last_status = ""
        return UpdateResult(
            events=[MoveEvent(
                move=move,
                san=san,
                board_before=before,
                board_after=self.board.copy(stack=False),
                flipped=self.flipped,
            )],
            flipped_changed=flipped_changed,
        )

    def _apply_sequence(self, moves: list[chess.Move],
                        flipped_changed: bool = False) -> UpdateResult:
        events: list[MoveEvent | ResetEvent] = []
        for index, move in enumerate(moves):
            result = self._apply_move(
                move, flipped_changed=flipped_changed and index == 0,
            )
            events.extend(result.events)
        return UpdateResult(
            events=events,
            flipped_changed=flipped_changed,
            status="",
        )

    def _match_move(self, board: chess.Board, obs: Observation,
                    flipped: bool | None = None,
                    turn: chess.Color | None = None) -> chess.Move | None:
        flip = self.flipped if flipped is None else flipped
        side = board.turn if turn is None else turn
        probe = board.copy(stack=False)
        probe.turn = side
        scored: list[tuple[float, chess.Move]] = []
        for move in probe.legal_moves:
            candidate = probe.copy(stack=False)
            candidate.push(move)
            expected = board_to_grid(candidate, flip)
            scored.append((grid_mismatch(expected, obs.grid, obs.scores), move))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0])
        best_score, best_move = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 999.0
        if best_score <= MOVE_TOLERANCE and (
            best_score == 0.0 or second_score > best_score + 0.5
        ):
            return best_move
        if best_score <= 1.0 and second_score > best_score + 0.25:
            return best_move
        return None

    def _match_sequence(self, board: chess.Board, obs: Observation,
                        flipped: bool | None = None,
                        turn: chess.Color | None = None,
                        max_depth: int = 2) -> list[chess.Move] | None:
        flip = self.flipped if flipped is None else flipped
        side = board.turn if turn is None else turn
        start = board.copy(stack=False)
        start.turn = side
        frontier: list[tuple[chess.Board, list[chess.Move]]] = [(start, [])]
        for depth in range(1, max_depth + 1):
            best: tuple[float, int, list[chess.Move]] | None = None
            next_frontier: list[tuple[chess.Board, list[chess.Move]]] = []
            for current, moves in frontier:
                for move in current.legal_moves:
                    candidate = current.copy(stack=False)
                    candidate.push(move)
                    score = grid_mismatch(
                        board_to_grid(candidate, flip), obs.grid, obs.scores,
                    )
                    if score <= 1.0:
                        option = (score, len(moves) + 1, moves + [move])
                        if best is None or option[:2] < best[:2]:
                            best = option
                    if depth < max_depth:
                        next_frontier.append((candidate, moves + [move]))
            if best is not None:
                return best[2]
            frontier = next_frontier
        return None

    def _detect_new_game(self, obs: Observation) -> tuple[bool, list[chess.Move]] | None:
        """Return (flip, opening moves) if the observation starts a new game."""
        start = chess.Board()
        for flip in (self.flipped, not self.flipped):
            if grid_mismatch(
                board_to_grid(start, flip), obs.grid, obs.scores,
            ) <= SAME_TOLERANCE:
                return flip, []
        for flip in (self.flipped, not self.flipped):
            moves = self._match_sequence(start, obs, flipped=flip, max_depth=3)
            if moves is not None:
                return flip, moves
        return None

    def _initialize(self, obs: Observation, reset_reason: str,
                    keep_history: bool = False) -> UpdateResult:
        unknown = sum(1 for row in obs.grid for cell in row if cell == UNKNOWN)
        if unknown > 6:
            self._last_status = "Мало уверенности в распознавании"
            return UpdateResult(status=self._last_status)

        start_board = chess.Board()
        for flip in (self.flipped, not self.flipped):
            if grid_mismatch(
                board_to_grid(start_board, flip), obs.grid, obs.scores,
            ) <= 1.0:
                self.flipped = flip
                self.board = start_board
                self._unmatched_since = None
                self._last_status = ""
                return UpdateResult(events=[ResetEvent(
                    start_board.copy(stack=False), flip, "Новая партия",
                    keep_history=False,
                )])

        for flip in (self.flipped, not self.flipped):
            board = _grid_to_board(obs.grid, flip)
            prepared = _set_turn_and_validate(board, self.start_turn)
            if prepared is not None:
                self.flipped = flip
                self.board = prepared
                self._unmatched_since = None
                self._last_status = ""
                return UpdateResult(events=[ResetEvent(
                    prepared.copy(stack=False), flip, reset_reason,
                    keep_history=keep_history,
                )])

        self._last_status = "Позиция не распознана"
        return UpdateResult(status=self._last_status)

    @property
    def status(self) -> str:
        return self._last_status

    def current_fen(self) -> str | None:
        return self.board.fen() if self.board is not None else None

    def turn(self) -> chess.Color | None:
        return self.board.turn if self.board is not None else None
