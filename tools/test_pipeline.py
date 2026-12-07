"""Core pipeline test: recognition -> tracking -> Stockfish -> classification."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from synth import render_board  # noqa: E402

from chess_sight.classify import classify_move  # noqa: E402
from chess_sight.config import ClassifyConfig, find_stockfish  # noqa: E402
from chess_sight.game import GameTracker, MoveEvent, ResetEvent, board_to_grid  # noqa: E402
from chess_sight.geometry import BoardGeometry  # noqa: E402
from chess_sight.models import AnalysisSnapshot, Line  # noqa: E402
from chess_sight.vision import Observation, Recognizer, UNKNOWN  # noqa: E402

MOVES = [
    "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
    "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8",
]
SIZE = 640


class Analyzer:
    def __init__(self) -> None:
        path = find_stockfish()
        if path is None:
            raise RuntimeError("Stockfish not found")
        self.engine = chess.engine.SimpleEngine.popen_uci(str(path))
        self.engine.configure({"Threads": 4, "Hash": 128})
        self.cache: dict[str, AnalysisSnapshot] = {}

    def snapshot(self, board: chess.Board, depth: int = 12, multipv: int = 3) -> AnalysisSnapshot:
        key = f"{board.fen()}|{depth}|{multipv}"
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        infos = self.engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)
        lines = []
        for info in infos:
            score = info["score"].pov(chess.WHITE)
            if score.is_mate():
                mate = score.mate()
                cp = 30000 if (mate or 0) > 0 else -30000
            else:
                mate = None
                cp = score.score(mate_score=30000)
            lines.append(Line(
                multipv=int(info.get("multipv", 1)),
                score_cp=cp,
                mate=mate,
                pv=tuple(info.get("pv", ())),
                depth=int(info.get("depth", depth)),
            ))
        snap = AnalysisSnapshot(
            fen=board.fen(), generation=0, lines=tuple(lines),
            depth=depth, final=True, timestamp=time.monotonic(),
        )
        self.cache[key] = snap
        return snap

    def close(self) -> None:
        self.engine.quit()


def recognize(recognizer: Recognizer, fen: str, *, flipped: bool, index: int,
              last_move: chess.Move | None = None) -> tuple[object, chess.Board]:
    board = chess.Board(fen)
    img = render_board(
        fen, SIZE, theme_idx=index % 4,
        flipped=flipped,
        hats=(index % 3 == 0),
        highlights=(index % 4 == 1),
        last_move=last_move,
        seed=1000 + index,
    )
    geometry = BoardGeometry(0, 0, SIZE, SIZE, flipped)
    return recognizer.recognize(img, geometry), board


def cell_accuracy(observation, board: chess.Board, flipped: bool) -> tuple[int, int]:
    expected = board_to_grid(board, flipped)
    correct = 0
    total = 0
    for row in range(8):
        for col in range(8):
            total += 1
            obs = observation.grid[row][col]
            if obs != UNKNOWN and obs == expected[row][col]:
                correct += 1
    return correct, total


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    recognizer = Recognizer()
    analyzer = Analyzer()
    classify_cfg = ClassifyConfig()
    try:
        print("== 1. tracking a scripted game with hats/highlights ==")
        board = chess.Board()
        tracker = GameTracker(flipped=False, auto_flip=True, start_turn="auto")
        now = 0.0
        obs, _ = recognize(recognizer, board.fen(), flipped=False, index=0)
        tracker.update(obs, now); now += 0.3
        result = tracker.update(obs, now); now += 0.3
        assert isinstance(result.event, ResetEvent), f"init failed: {result}"
        print(f"init ok, flipped={tracker.flipped}, fen={tracker.current_fen()}")

        before_snapshot = analyzer.snapshot(board)
        records = []
        total_correct = total_cells = 0
        detected = 0
        for index, uci in enumerate(MOVES, start=1):
            move = chess.Move.from_uci(uci)
            board.push(move)
            obs, _ = recognize(recognizer, board.fen(), flipped=False, index=index, last_move=move)
            correct, total = cell_accuracy(obs, board, False)
            total_correct += correct
            total_cells += total
            result = tracker.update(obs, now); now += 0.3
            result = tracker.update(obs, now); now += 0.3
            if isinstance(result.event, MoveEvent):
                detected += 1
                assert result.event.move.uci() == uci, (
                    f"move {index}: expected {uci}, got {result.event.move.uci()}"
                )
                after_snapshot = analyzer.snapshot(board)
                record = classify_move(
                    before_snapshot, after_snapshot, move,
                    result.event.board_before, result.event.board_after, classify_cfg,
                )
                records.append(record)
                before_snapshot = after_snapshot
                print(
                    f"  {record.ply // 2 + 1}{'.' if record.mover == chess.WHITE else '...'} "
                    f"{record.san:6s} {record.symbol:2s} {record.label:12s} "
                    f"eval={record.eval_text:>6s} loss={record.loss:5.1f}%"
                )
            else:
                print(f"  MISSED {uci}: event={result.event} status={result.status!r}")

        accuracy = total_correct / max(1, total_cells)
        print(f"detected {detected}/{len(MOVES)} moves, cell accuracy {accuracy:.2%}")
        assert detected == len(MOVES), "not all moves were tracked"
        assert accuracy >= 0.97, f"recognition accuracy too low: {accuracy:.2%}"
        assert sum(1 for r in records if r.quality != "unknown") >= len(MOVES) - 2

        print("\n== 2. flipped board ==")
        tracker2 = GameTracker(flipped=False, auto_flip=True, start_turn="auto")
        obs, _ = recognize(recognizer, chess.STARTING_FEN, flipped=True, index=3)
        tracker2.update(obs, 0.0)
        result = tracker2.update(obs, 0.3)
        assert isinstance(result.event, ResetEvent), f"flipped init failed: {result}"
        assert tracker2.flipped is True, "auto-flip did not detect the flipped board"
        board2 = chess.Board()
        board2.push_uci("e2e4")
        obs, _ = recognize(recognizer, board2.fen(), flipped=True, index=4, last_move=chess.Move.from_uci("e2e4"))
        tracker2.update(obs, 0.6)
        result = tracker2.update(obs, 0.9)
        assert isinstance(result.event, MoveEvent) and result.event.move.uci() == "e2e4"
        print("flipped board + move e4: OK")

        print("\n== 3. auto-flip while tracking ==")
        tracker3 = GameTracker(flipped=False, auto_flip=True, start_turn="auto")
        obs, _ = recognize(recognizer, chess.STARTING_FEN, flipped=False, index=5)
        tracker3.update(obs, 0.0)
        tracker3.update(obs, 0.3)
        obs, _ = recognize(recognizer, chess.STARTING_FEN, flipped=True, index=6)
        tracker3.update(obs, 0.6)
        result = tracker3.update(obs, 0.9)
        assert result.flipped_changed and tracker3.flipped is True, "mid-game auto flip failed"
        print("mid-game auto flip: OK")

        print("\n== 4. blunder classification ==")
        blunder_board = chess.Board()
        blunder_board.push_uci("f2f3")
        blunder_board.push_uci("e7e5")
        before = analyzer.snapshot(blunder_board)
        before_board = blunder_board.copy(stack=False)
        move = chess.Move.from_uci("g2g4")
        blunder_board.push(move)
        after = analyzer.snapshot(blunder_board)
        record = classify_move(before, after, move, before_board, blunder_board, classify_cfg)
        print(f"  2.g4 -> {record.symbol} {record.label} (eval {record.eval_text}, loss {record.loss:.1f}%)")
        assert record.quality in ("mistake", "blunder"), f"g4 not punished: {record.quality}"

        print("\n== 5. recovery: missed frames, wrong turn, noise ==")
        def synthetic(board: chess.Board, flipped: bool = False) -> Observation:
            grid = board_to_grid(board, flipped)
            scores = tuple(tuple(0.9 for _ in range(8)) for _ in range(8))
            occ = tuple(tuple(0.5 for _ in range(8)) for _ in range(8))
            return Observation(grid=grid, scores=scores, occ=occ,
                               timestamp=0.0, frame_w=640, frame_h=640)

        def feed(t: GameTracker, observation: Observation, start: float,
                 count: int = 2) -> list:
            events = []
            moment = start
            for _ in range(count):
                events.extend(t.update(observation, moment).events)
                moment += 0.3
            return events

        base = chess.Board("r1bq1rk1/2p1bppp/p1np1n2/1p2p3/4P3/1BP2N2/PP1P1PPP/RNBQR1K1 w - - 0 9")

        # Two moves arrived between two captured frames.
        jump = GameTracker(flipped=False, auto_flip=True)
        feed(jump, synthetic(base), 0.0)
        after_two = base.copy(stack=False)
        after_two.push_uci("d2d4")
        after_two.push_uci("c6b8")
        events = feed(jump, synthetic(after_two), 0.6)
        assert [e.move.uci() for e in events if isinstance(e, MoveEvent)] == ["d2d4", "c6b8"]
        assert jump.board.turn == chess.WHITE
        print("  2-ply jump recovered: d4, Nb8")

        # The side to move was guessed wrong when joining mid-game.
        black_to_move = chess.Board(
            "r1bq1rk1/2p1bppp/p1np1n2/1p2p3/3PP3/1BP2N2/PP3PPP/RNBQR1K1 b - - 0 9"
        )
        wrong = GameTracker(flipped=False, auto_flip=True)
        feed(wrong, synthetic(black_to_move), 0.0)
        reply = black_to_move.copy(stack=False)
        reply.push_uci("c6b8")
        events = feed(wrong, synthetic(reply), 0.6)
        assert len(events) == 1 and isinstance(events[0], MoveEvent)
        assert events[0].move.uci() == "c6b8"
        print("  wrong side-to-move corrected: Nb8")

        # A single misread cell must not reset a good position.
        noisy_tracker = GameTracker(flipped=False, auto_flip=True)
        feed(noisy_tracker, synthetic(base), 0.0)
        grid = [list(row) for row in board_to_grid(base, False)]
        grid[4][4] = "wq"
        scores = [[0.9] * 8 for _ in range(8)]
        occ = [[0.5] * 8 for _ in range(8)]
        noisy = Observation(
            tuple(tuple(row) for row in grid),
            tuple(tuple(row) for row in scores),
            tuple(tuple(row) for row in occ), 0.0, 640, 640,
        )
        events = feed(noisy_tracker, noisy, 0.6)
        events.extend(noisy_tracker.update(noisy, 7.0).events)
        assert not events
        assert board_to_grid(noisy_tracker.board, False) == board_to_grid(base, False)
        print("  one-cell noise ignored")

        # A clearly different, persistent position resyncs but keeps history.
        resync = GameTracker(flipped=False, auto_flip=True)
        feed(resync, synthetic(base), 0.0)
        other = chess.Board("rnbqkbnr/ppp2ppp/8/3pp3/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 1")
        events = feed(resync, synthetic(other), 0.6)
        events.extend(resync.update(synthetic(other), 7.0).events)
        resets = [e for e in events if isinstance(e, ResetEvent)]
        assert resets and resets[0].keep_history
        print("  large mismatch resynced, history kept")

        # The beginning of a new game is recognised immediately, including
        # the opening moves that were already played.
        new_game = GameTracker(flipped=False, auto_flip=True)
        feed(new_game, synthetic(base), 0.0)
        opening = chess.Board()
        opening.push_uci("e2e4")
        opening.push_uci("e7e5")
        events = feed(new_game, synthetic(opening), 0.6)
        assert any(isinstance(e, ResetEvent) and not e.keep_history for e in events)
        assert [e.move.uci() for e in events if isinstance(e, MoveEvent)] == ["e2e4", "e7e5"]
        print("  new game detected with e4, e5")

        print("\nALL CORE TESTS PASSED")
    finally:
        analyzer.close()


if __name__ == "__main__":
    main()
