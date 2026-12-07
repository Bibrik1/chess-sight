"""Application controller: capture -> vision -> tracker -> engine -> overlay."""
from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
from PyQt6.QtCore import QAbstractNativeEventFilter, QObject, QRectF, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QFileDialog, QMenu, QSystemTrayIcon

from .calibration import CalibrationDialog
from .capture import LiveWindowCapture, get_frame_bounds, is_window
from .classify import classify_move
from .config import AppConfig, TRAINING_INCOMING, load_config, save_config
from .engine import EngineWorker
from .game import GameTracker, MoveEvent, ResetEvent
from .geometry import BoardGeometry
from .models import AnalysisSnapshot, MoveRecord
from .overlay import Overlay
from .pgn import PgnReviewDialog
from .vision import Recognizer

log = logging.getLogger("chess_sight")

WM_HOTKEY = 0x0312
MOD_NOREPEAT = 0x4000
VK_F8 = 0x77
VK_F9 = 0x78
VK_F10 = 0x79

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
user32.RegisterHotKey.restype = wintypes.BOOL
user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
user32.UnregisterHotKey.restype = wintypes.BOOL


@dataclass
class PendingMove:
    event: MoveEvent
    record: MoveRecord
    before: AnalysisSnapshot | None
    finalized: bool = False


class VisionWorker(threading.Thread):
    """Runs template recognition away from the Qt main thread."""

    def __init__(self, recognizer: Recognizer, on_observation):
        super().__init__(daemon=True)
        self._recognizer = recognizer
        self._on_observation = on_observation
        self._lock = threading.Lock()
        self._job: tuple[np.ndarray, BoardGeometry] | None = None
        # NB: do not call this ``_stop``; that would shadow
        # ``threading.Thread._stop()`` and break ``join()``.
        self._stop_requested = False

    def submit(self, frame: np.ndarray, geometry: BoardGeometry) -> None:
        with self._lock:
            self._job = (frame, geometry)

    def stop(self) -> None:
        self._stop_requested = True
        self.join(timeout=3.0)

    def set_recognizer(self, recognizer: Recognizer) -> None:
        with self._lock:
            self._recognizer = recognizer

    def run(self) -> None:
        while not self._stop_requested:
            with self._lock:
                job = self._job
                self._job = None
            if job is None:
                time.sleep(0.012)
                continue
            frame, geometry = job
            try:
                observation = self._recognizer.recognize(frame, geometry)
            except Exception:
                log.exception("recognition failed")
                continue
            self._on_observation(observation)


class HotkeyFilter(QAbstractNativeEventFilter):
    """Global hotkeys: F8 calibrate, F9 toggle overlay, F10 flip board."""

    def __init__(self, callback):
        super().__init__()
        self._callback = callback
        self._registered: list[int] = []
        for ident, vk in ((1, VK_F8), (2, VK_F9), (3, VK_F10)):
            if user32.RegisterHotKey(None, ident, MOD_NOREPEAT, vk):
                self._registered.append(ident)
            else:
                log.warning("RegisterHotKey failed for id=%s vk=%#x", ident, vk)

    def unregister(self) -> None:
        for ident in self._registered:
            user32.UnregisterHotKey(None, ident)
        self._registered.clear()

    def nativeEventFilter(self, event_type, message):  # noqa: N802
        try:
            msg = wintypes.MSG.from_address(int(message))
        except Exception:
            return False, 0
        if msg.message == WM_HOTKEY:
            ident = int(msg.wParam)
            QTimer.singleShot(0, lambda i=ident: self._callback(i))
        return False, 0


class ChessSightApp(QObject):
    observation_ready = pyqtSignal(object)

    def __init__(self, qt_app: QApplication):
        super().__init__()
        self.qt_app = qt_app
        self.config: AppConfig = load_config()
        self.overlay = Overlay(self.config.overlay)
        self.overlay.set_visible_overlay(False)

        self.engine = EngineWorker(self.config.engine)
        self.engine.snapshot.connect(self.on_snapshot)
        self.engine.error.connect(self.on_engine_error)
        self.engine.ready.connect(self.on_engine_ready)
        self.engine.terminated.connect(self.on_engine_terminated)
        self.engine.start()

        self.recognizer = Recognizer()
        log.info("piece styles: %s", ", ".join(self.recognizer.style_names))
        self.vision = VisionWorker(self.recognizer, self.observation_ready.emit)
        self.observation_ready.connect(self.on_observation)
        self.vision.start()

        self.tracker: GameTracker | None = None
        self.capture: LiveWindowCapture | None = None
        self.history: list[MoveRecord] = []
        self.snapshots: dict[str, AnalysisSnapshot] = {}
        self.pending: list[PendingMove] = []
        self.current_fen: str | None = None
        self.generation = 0
        self.last_frame_id = -1
        self.last_screen_board: QRectF | None = None
        self.overlay_visible = True
        self._capture_down_since: float | None = None
        self._request_pending = False
        self._last_snapshot_at = 0.0
        self._last_restart_at = time.monotonic()

        self._setup_tracker()
        self.timer = QTimer(self)
        interval = int(1000.0 / max(1.0, min(15.0, self.config.capture_fps)))
        self.timer.setInterval(max(60, interval))
        self.timer.timeout.connect(self.tick)
        self.timer.start()

        self.hotkeys = HotkeyFilter(self.on_hotkey)
        qt_app.installNativeEventFilter(self.hotkeys)
        self._setup_tray()

        if self.config.board is not None and self.config.board.is_valid():
            QTimer.singleShot(300, self.start_capture)
        else:
            QTimer.singleShot(700, self.open_calibration)

    # ------------------------------------------------------------------ setup
    def _setup_tracker(self) -> None:
        board = self.config.board
        self.tracker = GameTracker(
            flipped=bool(board.flipped) if board else False,
            auto_flip=self.config.auto_flip,
            start_turn=board.start_turn if board else "auto",
        )
        self.history.clear()
        self.snapshots.clear()
        self.pending.clear()
        self.current_fen = None
        self._request_pending = False
        self.overlay.reset()
        self.overlay.set_history([])

    def _setup_tray(self) -> None:
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(28, 30, 36))
        painter.drawRoundedRect(2, 2, 60, 60, 14, 14)
        painter.setPen(QColor(129, 182, 76))
        font = QFont("Segoe UI Symbol", 34)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), int(Qt.AlignmentFlag.AlignCenter), "♞")
        painter.end()

        self.tray = QSystemTrayIcon(QIcon(pixmap), self.qt_app)
        self.tray.setToolTip("Chess Sight")
        menu = QMenu()
        menu.addAction("Калибровка доски (F8)", self.open_calibration)
        menu.addAction("Перевернуть доску (F10)", self.toggle_flip)
        menu.addAction("Показать/скрыть оверлей (F9)", self.toggle_overlay)
        menu.addSeparator()
        menu.addAction("Папка обучения фигур…", self.open_training_folder)
        menu.addAction("Перечитать стили фигур", self.reload_piece_styles)
        menu.addSeparator()
        menu.addAction("Разбор PGN…", self.open_pgn)
        menu.addSeparator()
        menu.addAction("Выход", self.quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    # --------------------------------------------------------------- capture
    def start_capture(self) -> None:
        self.stop_capture()
        board = self.config.board
        if board is None or not board.is_valid():
            return
        if not is_window(board.window_hwnd):
            self.overlay.set_status("Окно игры не найдено. F8 — выбрать окно.")
            self._notify("Окно игры не найдено", "Нажмите F8 и выберите окно игры.")
            return
        capture = LiveWindowCapture(int(board.window_hwnd))
        if not capture.start():
            self.overlay.set_status(f"Не удалось начать захват: {capture.error}")
            self._notify("Chess Sight", f"Захват не запущен: {capture.error}")
            return
        self.capture = capture
        self.last_frame_id = -1
        self._capture_down_since = None
        self.overlay.set_visible_overlay(self.overlay_visible)
        log.info("capture started for hwnd=%s", board.window_hwnd)

    def stop_capture(self) -> None:
        if self.capture is not None:
            self.capture.stop()
            self.capture = None
            log.info("capture stopped")

    def _frame_geometry(self, frame: np.ndarray) -> BoardGeometry | None:
        board = self.config.board
        if board is None:
            return None
        fh, fw = frame.shape[:2]
        sx = fw / board.frame_w if board.frame_w else 1.0
        sy = fh / board.frame_h if board.frame_h else 1.0
        return BoardGeometry(board.x * sx, board.y * sy, board.w * sx, board.h * sy, False)

    def _screen_board(self) -> QRectF | None:
        board = self.config.board
        if board is None or board.window_hwnd is None:
            return None
        bounds = get_frame_bounds(int(board.window_hwnd))
        if bounds is None:
            return None
        left, top, width, height = bounds
        sx = width / board.frame_w if board.frame_w else 1.0
        sy = height / board.frame_h if board.frame_h else 1.0
        return QRectF(
            left + board.x * sx,
            top + board.y * sy,
            board.w * sx,
            board.h * sy,
        )

    # ------------------------------------------------------------------- tick
    def tick(self) -> None:
        self._check_engine()
        board = self.config.board
        if board is None or self.capture is None:
            return
        if not is_window(board.window_hwnd):
            self.stop_capture()
            self.overlay.set_status("Окно игры закрыто. F8 — выбрать окно.")
            return
        if not self.capture.is_alive():
            self._capture_down_since = self._capture_down_since or time.monotonic()
            if time.monotonic() - self._capture_down_since > 1.0:
                self.stop_capture()
                self.overlay.set_status("Захват остановлен. F8 — выбрать окно заново.")
                self._notify("Chess Sight", "Захват окна остановлен. Нажмите F8.")
                return
        else:
            self._capture_down_since = None

        screen_board = self._screen_board()
        if screen_board is not None:
            self.last_screen_board = screen_board
            self.overlay.place(screen_board, self.tracker.flipped if self.tracker else board.flipped)

        frame_id, frame = self.capture.latest()
        if frame is None or frame_id == self.last_frame_id:
            return
        self.last_frame_id = frame_id
        geometry = self._frame_geometry(frame)
        if geometry is not None:
            self.vision.submit(frame, geometry)

    # ------------------------------------------------------------ recognition
    def on_observation(self, observation) -> None:
        if self.tracker is None:
            return
        result = self.tracker.update(observation)
        if result.flipped_changed:
            if self.config.board is not None:
                self.config.board.flipped = self.tracker.flipped
                save_config(self.config)
            self.overlay.set_status("Доска перевёрнута автоматически")
            log.info("auto flip -> %s", self.tracker.flipped)
        if result.status:
            self.overlay.set_status(result.status)
        move_events = [item for item in result.events if isinstance(item, MoveEvent)]
        for event in result.events:
            if isinstance(event, ResetEvent):
                if not event.keep_history:
                    self.history.clear()
                    self.pending.clear()
                    self.overlay.reset()
                    self.overlay.set_history([])
                self.overlay.set_status(event.reason)
                log.info("new position: %s (%s)", event.board.fen(), event.reason)
                self.request_analysis(event.board)
            elif isinstance(event, MoveEvent):
                # When a short sequence was recovered, only the final position
                # is worth analysing; the engine queue keeps just the freshest
                # request anyway.
                self._record_move(event, request=event is move_events[-1])

    def _record_move(self, event: MoveEvent, request: bool = True) -> None:
        """Add the move to the list immediately, before Stockfish replies.

        The record is provisional ("unknown" quality) and is updated in place
        as soon as a partial or final analysis snapshot for the new position
        arrives.  This guarantees that no detected move is lost when the user
        moves faster than the engine or when Stockfish has to be restarted.
        """
        before = self.snapshots.get(event.board_before.fen())
        record = classify_move(
            before, None, event.move, event.board_before, event.board_after,
            self.config.classify,
        )
        self.history.append(record)
        self.overlay.add_record(record)
        pending = PendingMove(event=event, record=record, before=before)
        self.pending.append(pending)
        self.overlay.set_status(f"Ход: {event.san}")
        log.info("move detected: %s", event.san)
        if request:
            self.request_analysis(event.board_after)

        after = self.snapshots.get(event.board_after.fen())
        if after is not None:
            self._update_pending(pending, after)

        # Older moves will not become the current position again; use their
        # cached partial snapshots and stop waiting for them.
        for older in list(self.pending):
            if older is pending or older.finalized:
                continue
            cached = self.snapshots.get(older.event.board_after.fen())
            if cached is not None:
                self._update_pending(older, cached)

        if len(self.pending) > 80:
            self.pending = [item for item in self.pending if not item.finalized][-40:]

    def request_analysis(self, board: chess.Board) -> None:
        self.generation += 1
        self.current_fen = board.fen()
        self._request_pending = True
        self._last_snapshot_at = time.monotonic()
        self.engine.request(self.current_fen, self.generation)

    def _check_engine(self) -> None:
        """Restart Stockfish if its thread died or it stopped answering."""
        now = time.monotonic()
        if not self.engine.isRunning():
            if now - self._last_restart_at < 3.0:
                return
            self._last_restart_at = now
            log.warning("engine thread is not running; starting it again")
            self.overlay.set_status("Stockfish перезапускается…")
            self.engine.start()
            if self.current_fen is not None:
                self.generation += 1
                self._request_pending = True
                self._last_snapshot_at = now
                self.engine.request(self.current_fen, self.generation)
            return
        if not self._request_pending:
            return
        if now - self._last_snapshot_at < 4.0:
            return
        if now - self._last_restart_at < 6.0:
            return
        self._last_restart_at = now
        self._last_snapshot_at = now
        log.warning("no Stockfish output for 4s; restarting engine")
        self.overlay.set_status("Stockfish не отвечает — перезапуск…")
        # The worker replays the latest request after the restart.
        self.engine.restart()

    # ----------------------------------------------------------------- engine
    def on_engine_ready(self) -> None:
        self.overlay.set_status("Stockfish готов")
        log.info("engine ready")

    def on_engine_error(self, text: str) -> None:
        self.overlay.set_status(text)
        log.error(text)

    def on_engine_terminated(self, text: str) -> None:
        self.overlay.set_status("Stockfish перезапускается…")
        log.error(text)

    def on_snapshot(self, snapshot: AnalysisSnapshot) -> None:
        self._last_snapshot_at = time.monotonic()
        previous = self.snapshots.get(snapshot.fen)
        if previous is None or snapshot.final or snapshot.depth >= previous.depth:
            self.snapshots[snapshot.fen] = snapshot
        if len(self.snapshots) > 120:
            oldest = sorted(self.snapshots.values(), key=lambda s: s.timestamp)[:30]
            for item in oldest:
                self.snapshots.pop(item.fen, None)

        if self.tracker is not None and self.tracker.current_fen() == snapshot.fen:
            self.overlay.set_analysis(snapshot)
        if snapshot.final and self.current_fen == snapshot.fen:
            self._request_pending = False

        for pending in list(self.pending):
            if pending.event.board_after.fen() == snapshot.fen:
                self._update_pending(pending, snapshot)

    def _update_pending(self, pending: PendingMove,
                        after: AnalysisSnapshot | None) -> None:
        if pending.finalized:
            return
        if after is None or not after.lines:
            if after is not None and after.final:
                pending.finalized = True
            return
        if not after.final and after.depth < 6:
            return
        if (pending.record.quality != "unknown"
                and pending.record.depth is not None
                and after.depth <= pending.record.depth
                and not after.final):
            return

        before = pending.before or self.snapshots.get(pending.event.board_before.fen())
        fresh = classify_move(
            before, after, pending.event.move, pending.event.board_before,
            pending.event.board_after, self.config.classify,
        )
        was_unknown = pending.record.quality == "unknown"
        for name in (
            "quality", "label", "symbol", "color", "loss", "accuracy",
            "eval_after_cp", "eval_after_mate", "eval_before_cp",
            "best_move", "depth", "is_book",
        ):
            setattr(pending.record, name, getattr(fresh, name))
        if after.final:
            pending.finalized = True
        self.overlay.set_history(self.history)
        if was_unknown or after.final:
            log.info(
                "classified %s: %s (%s, loss=%.1f, depth=%s)",
                pending.record.san, pending.record.quality,
                pending.record.label, pending.record.loss, after.depth,
            )

    # ---------------------------------------------------------------- hotkeys
    def on_hotkey(self, ident: int) -> None:
        if ident == 1:
            self.open_calibration()
        elif ident == 2:
            self.toggle_overlay()
        elif ident == 3:
            self.toggle_flip()

    def toggle_overlay(self) -> None:
        self.overlay_visible = not self.overlay_visible
        self.overlay.set_visible_overlay(self.overlay_visible)

    def toggle_flip(self) -> None:
        if self.tracker is None:
            return
        self.tracker.set_flipped(not self.tracker.flipped)
        if self.config.board is not None:
            self.config.board.flipped = self.tracker.flipped
            save_config(self.config)
        self.overlay.set_status("Доска перевёрнута вручную")
        log.info("manual flip -> %s", self.tracker.flipped)

    # ------------------------------------------------------------- calibration
    def open_calibration(self) -> None:
        was_capturing = self.capture is not None
        self.stop_capture()
        self.overlay.hide()
        dialog = CalibrationDialog(self.config)
        accepted = dialog.exec() == CalibrationDialog.DialogCode.Accepted
        if accepted and dialog.result_board is not None:
            self.config.board = dialog.result_board
            save_config(self.config)
            self._setup_tracker()
            self.overlay.set_visible_overlay(self.overlay_visible)
            self.start_capture()
            self._notify("Chess Sight", "Калибровка сохранена. Оверлей запущен.")
        else:
            if was_capturing:
                self.start_capture()
            self.overlay.set_visible_overlay(self.overlay_visible)
            if self.config.board is None:
                self._notify("Chess Sight", "Калибровка не завершена. Нажмите F8, чтобы выбрать окно.")

    # ---------------------------------------------------------------- training
    def open_training_folder(self) -> None:
        try:
            TRAINING_INCOMING.mkdir(parents=True, exist_ok=True)
            os.startfile(str(TRAINING_INCOMING))
        except Exception as exc:
            log.warning("cannot open training folder: %s", exc)
            self.overlay.set_status(f"Не удалось открыть {TRAINING_INCOMING}")
            self._notify("Chess Sight", f"Папка обучения: {TRAINING_INCOMING}")

    def reload_piece_styles(self) -> None:
        try:
            recognizer = Recognizer()
        except Exception as exc:
            log.exception("cannot reload piece styles")
            self.overlay.set_status(f"Не удалось перечитать стили фигур: {exc}")
            self._notify("Chess Sight", str(exc))
            return
        self.recognizer = recognizer
        self.vision.set_recognizer(recognizer)
        names = ", ".join(recognizer.style_names)
        log.info("piece styles reloaded: %s", names)
        self.overlay.set_status(f"Стили фигур: {names}")
        self._notify("Chess Sight", f"Стили фигур: {names}")

    # --------------------------------------------------------------------- pgn
    def open_pgn(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            None, "Открыть PGN для разбора", str(Path.home()),
            "PGN (*.pgn);;Все файлы (*.*)",
        )
        if not path:
            return
        was_capturing = self.capture is not None
        self.stop_capture()
        self.overlay.hide()
        dialog = PgnReviewDialog(Path(path), self.config)
        dialog.exec()
        if was_capturing or (self.config.board is not None and self.config.board.is_valid()):
            self.start_capture()
            self.overlay.set_visible_overlay(self.overlay_visible)

    # ------------------------------------------------------------------- misc
    def _on_tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.toggle_overlay()

    def _notify(self, title: str, text: str) -> None:
        try:
            self.tray.showMessage(title, text, QSystemTrayIcon.MessageIcon.Information, 3500)
        except Exception:
            pass

    def quit(self) -> None:
        log.info("shutting down")
        self.timer.stop()
        self.stop_capture()
        self.vision.stop()
        self.engine.stop()
        save_config(self.config)
        try:
            self.hotkeys.unregister()
        except Exception:
            pass
        self.tray.hide()
        self.overlay.hide()
        self.qt_app.quit()
