from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
from PyQt6.QtCore import QThread, pyqtSignal

from .config import EngineConfig
from .models import AnalysisSnapshot, Line

log = logging.getLogger("chess_sight.engine")


@dataclass(frozen=True)
class EngineRequest:
    fen: str
    generation: int
    depth: int
    movetime_ms: int
    multipv: int


class EngineWorker(QThread):
    """Stockfish worker with automatic restart.

    A crashed or externally killed engine used to stop the analysis silently.
    The worker now reports the termination, starts a fresh process and replays
    the latest position request.
    """

    snapshot = pyqtSignal(object)
    error = pyqtSignal(str)
    ready = pyqtSignal()
    terminated = pyqtSignal(str)

    def __init__(self, config: EngineConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self._queue: queue.Queue[EngineRequest | None] = queue.Queue()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._analysis = None
        self._current_gen = 0
        self._last_request: EngineRequest | None = None
        self._stop = False
        self._restart_requested = False
        self._engine: chess.engine.SimpleEngine | None = None

    def request(self, fen: str, generation: int, *,
                depth: int | None = None, movetime_ms: int | None = None,
                multipv: int | None = None) -> None:
        req = EngineRequest(
            fen=fen,
            generation=generation,
            depth=self.config.depth if depth is None else depth,
            movetime_ms=self.config.movetime_ms if movetime_ms is None else movetime_ms,
            multipv=self.config.multipv if multipv is None else multipv,
        )
        with self._lock:
            self._current_gen = generation
            self._last_request = req
            self._stop_analysis_locked()
        self._queue.put(req)
        self._wake.set()

    def restart(self) -> None:
        """Ask the worker to throw away the current Stockfish process."""
        log.warning("Stockfish restart requested")
        with self._lock:
            self._restart_requested = True
            self._stop_analysis_locked()
        self._wake.set()

    def stop(self) -> None:
        self._stop = True
        with self._lock:
            self._stop_analysis_locked()
        self._queue.put(None)
        self._wake.set()
        self.wait(5000)

    def _stop_analysis_locked(self) -> None:
        if self._analysis is not None:
            try:
                self._analysis.stop()
            except Exception:
                pass

    def run(self) -> None:
        while not self._stop:
            with self._lock:
                self._restart_requested = False
            started = False
            try:
                self._start_engine()
                started = True
                self.ready.emit()
            except Exception as exc:
                log.exception("could not start Stockfish")
                self.error.emit(f"Не удалось запустить Stockfish: {exc}")

            if started:
                try:
                    self._loop()
                except chess.engine.EngineTerminatedError as exc:
                    message = f"Stockfish завершился: {exc}"
                    log.error(message)
                    self.terminated.emit(message)
                except Exception as exc:
                    log.exception("Stockfish worker failed")
                    self.error.emit(f"Stockfish: {exc}")
                finally:
                    self._shutdown_engine()

            if self._stop:
                break

            # Replay the latest position after a crash or an explicit restart.
            with self._lock:
                last = self._last_request
            if last is not None:
                self._queue.put(last)
            self._wake.wait(1.0)
            self._wake.clear()

        self._shutdown_engine()

    def _loop(self) -> None:
        while not self._stop:
            with self._lock:
                if self._restart_requested:
                    return
            try:
                req = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if req is None:
                self._stop = True
                break
            # Drop superseded requests, keep only the freshest one.
            while True:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop = True
                    break
                req = nxt
            if self._stop:
                break
            with self._lock:
                if req.generation != self._current_gen:
                    continue
            try:
                self._analyse(req)
            except chess.engine.EngineTerminatedError:
                raise
            except Exception as exc:
                if not self._stop:
                    log.exception("analysis failed")
                    self.error.emit(f"Stockfish: {exc}")

    def _start_engine(self) -> None:
        path = self.config.resolved_path()
        if not path or not Path(path).exists():
            raise FileNotFoundError(path or "Stockfish не найден")
        log.info("starting Stockfish: %s", path)
        self._engine = chess.engine.SimpleEngine.popen_uci(path)
        self._engine.configure({
            "Threads": max(1, int(self.config.threads)),
            "Hash": max(16, int(self.config.hash_mb)),
        })
        log.info("Stockfish ready")

    def _shutdown_engine(self) -> None:
        engine = self._engine
        self._engine = None
        if engine is None:
            return
        try:
            engine.quit()
        except chess.engine.EngineTerminatedError:
            pass
        except Exception:
            log.exception("error while stopping Stockfish")

    def _analyse(self, req: EngineRequest) -> None:
        assert self._engine is not None
        board = chess.Board(req.fen)
        limit = chess.engine.Limit(
            depth=max(1, int(req.depth)),
            time=max(0.05, req.movetime_ms / 1000.0),
        )
        lines: dict[int, Line] = {}
        multipv = max(1, int(req.multipv))
        with self._engine.analysis(board, limit=limit, multipv=multipv) as analysis:
            with self._lock:
                if req.generation != self._current_gen or self._stop:
                    analysis.stop()
                    return
                self._analysis = analysis
            last_emit = 0.0
            try:
                for info in analysis:
                    if self._stop or req.generation != self._current_gen:
                        analysis.stop()
                        break
                    self._parse_info(info, req.multipv, lines)
                    now = time.monotonic()
                    if now - last_emit >= 0.12:
                        self._emit(req, lines, final=False)
                        last_emit = now
                self._emit(req, lines, final=True)
            finally:
                with self._lock:
                    self._analysis = None

    @staticmethod
    def _parse_info(info: dict, multipv_limit: int, lines: dict[int, Line]) -> None:
        if "pv" not in info or "score" not in info:
            return
        multipv = int(info.get("multipv", 1))
        if multipv > multipv_limit:
            return
        score = info["score"].pov(chess.WHITE)
        if score.is_mate():
            mate = score.mate()
            cp = 30000 if (mate or 0) > 0 else -30000
        else:
            mate = None
            cp = score.score(mate_score=30000)
        lines[multipv] = Line(
            multipv=multipv,
            score_cp=cp,
            mate=mate,
            pv=tuple(info["pv"]),
            depth=int(info.get("depth", 0)),
            seldepth=int(info.get("seldepth", 0)),
        )

    def _emit(self, req: EngineRequest, lines: dict[int, Line], *, final: bool) -> None:
        if not lines:
            return
        ordered = tuple(lines[i] for i in sorted(lines))
        depth = max((line.depth for line in ordered), default=0)
        self.snapshot.emit(AnalysisSnapshot(
            fen=req.fen,
            generation=req.generation,
            lines=ordered,
            depth=depth,
            final=final,
            timestamp=time.monotonic(),
        ))
