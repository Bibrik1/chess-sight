"""Post-game PGN analysis: Stockfish review with move quality and accuracy."""
from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.engine
import chess.pgn
from PyQt6.QtCore import QPointF, QRectF, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .classify import classify_move, format_eval
from .config import AppConfig
from .icons import quality_icon
from .models import AnalysisSnapshot, Line, MoveRecord, QUALITIES


@dataclass
class PgnReport:
    headers: dict[str, str]
    records: list[MoveRecord]
    white_accuracy: float | None
    black_accuracy: float | None
    counts: dict[str, dict[str, int]]
    positions: int
    elapsed: float
    engine_name: str
    depth: int
    movetime_ms: int


def read_pgn_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _terminal_snapshot(board: chess.Board, generation: int, depth: int) -> AnalysisSnapshot:
    if board.is_checkmate():
        mate = -1 if board.turn == chess.WHITE else 1
        cp = 30000 if mate > 0 else -30000
        line = Line(1, cp, mate, (), depth)
    else:
        line = Line(1, 0, None, (), depth)
    return AnalysisSnapshot(
        fen=board.fen(), generation=generation, lines=(line,),
        depth=depth, final=True, timestamp=time.monotonic(),
    )


class PgnAnalyzer(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, pgn_text: str, config: AppConfig, parent=None):
        super().__init__(parent)
        self.pgn_text = pgn_text
        self.config = config
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:  # noqa: D401
        engine = None
        started = time.monotonic()
        try:
            game = chess.pgn.read_game(io.StringIO(self.pgn_text))
            if game is None:
                self.failed.emit("Не удалось разобрать PGN.")
                return
            moves = list(game.mainline_moves())
            if not moves:
                self.failed.emit("В PGN нет ходов.")
                return

            board = game.board()
            positions = [board.copy(stack=False)]
            for move in moves:
                if move not in board.legal_moves:
                    self.failed.emit(f"Недопустимый ход в PGN: {move}")
                    return
                board.push(move)
                positions.append(board.copy(stack=False))

            path = self.config.engine.resolved_path()
            if not path or not Path(path).exists():
                self.failed.emit("Stockfish не найден.")
                return
            engine = chess.engine.SimpleEngine.popen_uci(path)
            engine.configure({
                "Threads": max(1, int(self.config.engine.threads)),
                "Hash": max(16, int(self.config.engine.hash_mb)),
            })
            engine_name = str(engine.id.get("name", "Stockfish"))
            depth = max(6, int(self.config.engine.pgn_depth))
            movetime = max(50, int(self.config.engine.pgn_movetime_ms))
            multipv = max(1, int(self.config.engine.multipv))

            snapshots: list[AnalysisSnapshot] = []
            total = len(positions)
            for index, position in enumerate(positions):
                if self._stop:
                    return
                snapshots.append(self._analyse_position(
                    engine, position, index, depth, movetime, multipv
                ))
                self.progress.emit(index + 1, total)
            if self._stop:
                return

            records: list[MoveRecord] = []
            for index, move in enumerate(moves):
                record = classify_move(
                    snapshots[index], snapshots[index + 1], move,
                    positions[index], positions[index + 1],
                    self.config.classify,
                )
                records.append(record)
                if self._stop:
                    return

            white_accuracy = self._accuracy(records, chess.WHITE)
            black_accuracy = self._accuracy(records, chess.BLACK)
            counts = self._counts(records)
            report = PgnReport(
                headers={k: v for k, v in game.headers.items()},
                records=records,
                white_accuracy=white_accuracy,
                black_accuracy=black_accuracy,
                counts=counts,
                positions=total,
                elapsed=time.monotonic() - started,
                engine_name=engine_name,
                depth=depth,
                movetime_ms=movetime,
            )
            self.done.emit(report)
        except Exception as exc:  # pragma: no cover - defensive
            self.failed.emit(f"Ошибка анализа: {exc}")
        finally:
            if engine is not None:
                try:
                    engine.quit()
                except Exception:
                    pass

    @staticmethod
    def _analyse_position(engine, board: chess.Board, generation: int,
                          depth: int, movetime_ms: int, multipv: int) -> AnalysisSnapshot:
        if board.is_game_over(claim_draw=False):
            return _terminal_snapshot(board, generation, depth)
        limit = chess.engine.Limit(depth=depth, time=movetime_ms / 1000.0)
        infos = engine.analyse(board, limit, multipv=multipv)
        if isinstance(infos, dict):
            infos = [infos]
        lines: list[Line] = []
        for info in infos:
            if "pv" not in info or "score" not in info:
                continue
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
                pv=tuple(info["pv"]),
                depth=int(info.get("depth", depth)),
                seldepth=int(info.get("seldepth", 0)),
            ))
        if not lines:
            lines.append(Line(1, 0, None, (), depth))
        return AnalysisSnapshot(
            fen=board.fen(), generation=generation, lines=tuple(lines),
            depth=depth, final=True, timestamp=time.monotonic(),
        )

    @staticmethod
    def _accuracy(records: list[MoveRecord], color: chess.Color) -> float | None:
        # Theoretical moves are not judged for accuracy, exactly like chess.com.
        values = [
            r.accuracy for r in records
            if r.mover == color and r.accuracy is not None and r.quality != "book"
        ]
        if not values:
            return None
        return sum(values) / len(values)

    @staticmethod
    def _counts(records: list[MoveRecord]) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {"white": {}, "black": {}}
        for record in records:
            side = "white" if record.mover == chess.WHITE else "black"
            result[side][record.quality] = result[side].get(record.quality, 0) + 1
        return result


class EvalGraph(QWidget):
    """Compact evaluation graph (White POV)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(110)
        self._values: list[float] = [0.0]

    def set_records(self, records: list[MoveRecord]) -> None:
        values = [0.0]
        for record in records:
            if record.eval_after_mate is not None:
                value = 900.0 if record.eval_after_mate > 0 else -900.0
            elif record.eval_after_cp is not None:
                value = max(-900.0, min(900.0, float(record.eval_after_cp)))
            else:
                value = values[-1]
            values.append(value)
        self._values = values
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(8, 8, -8, -8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(16, 18, 22))
        painter.drawRoundedRect(rect, 8, 8)
        mid = rect.center().y()
        painter.setPen(QPen(QColor(255, 255, 255, 30), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(rect.left(), mid), QPointF(rect.right(), mid))

        values = self._values
        if len(values) < 2:
            painter.end()
            return
        step = rect.width() / (len(values) - 1)
        points: list[QPointF] = []
        for index, value in enumerate(values):
            x = rect.left() + index * step
            y = mid - (value / 900.0) * (rect.height() / 2.0 - 4.0)
            points.append(QPointF(x, y))

        polygon = [QPointF(rect.left(), mid)]
        polygon.extend(points)
        polygon.append(QPointF(rect.right(), mid))

        painter.save()
        painter.setClipRect(QRectF(rect.left(), rect.top(), rect.width(), mid - rect.top()))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(129, 182, 76, 55))
        painter.drawPolygon(polygon)
        painter.restore()

        painter.save()
        painter.setClipRect(QRectF(rect.left(), mid, rect.width(), rect.bottom() - mid))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(244, 67, 54, 50))
        painter.drawPolygon(polygon)
        painter.restore()

        pen = QPen(QColor(235, 238, 242), 1.6)
        painter.setPen(pen)
        for i in range(len(points) - 1):
            painter.drawLine(points[i], points[i + 1])
        painter.end()


class PgnReviewDialog(QDialog):
    def __init__(self, path: Path, config: AppConfig, parent=None):
        super().__init__(parent)
        self.path = path
        self.config = config
        self.report: PgnReport | None = None
        self._analyzer: PgnAnalyzer | None = None

        self.setWindowTitle(f"Chess Sight — разбор {path.name}")
        self.resize(1040, 780)
        self.setStyleSheet("""
            QDialog { background: #1b1d22; color: #e6e6e6; }
            QLabel { color: #d6d8dd; }
            QTableWidget { background: #202228; alternate-background-color: #24262d;
                           color: #e6e6e6; gridline-color: #31343c; border: 1px solid #31343c; }
            QHeaderView::section { background: #2a2d34; color: #c9cdd4; border: none;
                                   padding: 5px; font-weight: 600; }
            QPushButton { background: #2f6fed; color: white; border: none; border-radius: 5px;
                          padding: 7px 16px; font-weight: 600; }
            QPushButton:hover { background: #3d7df5; }
            QPushButton#secondary { background: #343841; }
            QProgressBar { background: #2a2d34; border: none; border-radius: 4px; height: 8px;
                           text-align: center; color: transparent; }
            QProgressBar::chunk { background: #81b64c; border-radius: 4px; }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        self.title = QLabel("Разбор партии")
        title_font = QFont("Segoe UI", 13)
        title_font.setBold(True)
        self.title.setFont(title_font)
        root.addWidget(self.title)

        self.subtitle = QLabel(f"{path.name}")
        self.subtitle.setStyleSheet("color: #9aa0aa;")
        root.addWidget(self.subtitle)

        summary = QHBoxLayout()
        self.white_label = QLabel("Белые: —")
        self.black_label = QLabel("Чёрные: —")
        self.white_label.setStyleSheet("color: #e8e8e8; font-weight: 600;")
        self.black_label.setStyleSheet("color: #c8ccd4; font-weight: 600;")
        summary.addWidget(self.white_label, 1)
        summary.addWidget(self.black_label, 1)
        root.addLayout(summary)

        self.graph = EvalGraph()
        root.addWidget(self.graph)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["№", "Белые", "Оценка", "Качество", "Чёрные", "Оценка", "Качество"]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(28)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 44)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(3, 150)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(6, 150)
        root.addWidget(self.table, 1)

        self.status = QLabel("Подготовка…")
        self.status.setStyleSheet("color: #9aa0aa;")
        root.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        root.addWidget(self.progress)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Отмена")
        self.cancel_button.setObjectName("secondary")
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_button)
        self.close_button = QPushButton("Закрыть")
        self.close_button.clicked.connect(self.accept)
        self.close_button.setEnabled(False)
        buttons.addWidget(self.close_button)
        root.addLayout(buttons)

        text = read_pgn_text(path)
        self._analyzer = PgnAnalyzer(text, config, self)
        self._analyzer.progress.connect(self._on_progress)
        self._analyzer.done.connect(self._on_done)
        self._analyzer.failed.connect(self._on_failed)
        self._analyzer.start()

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(done)
        self.status.setText(f"Анализ позиции {done} из {total}…")

    def _on_failed(self, text: str) -> None:
        self.status.setText(text)
        self.status.setStyleSheet("color: #ff8a65;")
        self.cancel_button.setText("Закрыть")
        self.close_button.setEnabled(True)

    def _on_done(self, report: PgnReport) -> None:
        self.report = report
        headers = report.headers
        white = headers.get("White", "Белые")
        black = headers.get("Black", "Чёрные")
        result = headers.get("Result", "*")
        event = headers.get("Event", "")
        date = headers.get("Date", "")
        self.title.setText(f"{white} — {black}   {result}")
        details = " · ".join(part for part in (event, date) if part and part != "?")
        self.subtitle.setText(
            f"{self.path.name}  ·  {details}  ·  {report.engine_name}, глубина {report.depth}, "
            f"{report.movetime_ms} мс/позиция, {report.elapsed:.1f} с"
        )
        self.white_label.setText("Белые: " + self._summary(report, "white", report.white_accuracy))
        self.black_label.setText("Чёрные: " + self._summary(report, "black", report.black_accuracy))
        self.graph.set_records(report.records)
        self._fill_table(report)
        self.status.setText(f"Готово: {len(report.records)} полуходов, {report.positions} позиций.")
        self.status.setStyleSheet("color: #9ccc65;")
        self.progress.setVisible(False)
        self.cancel_button.setVisible(False)
        self.close_button.setEnabled(True)

    @staticmethod
    def _summary(report: PgnReport, side: str, accuracy: float | None) -> str:
        parts = [f"точность {accuracy:.1f}%" if accuracy is not None else "точность —"]
        counts = report.counts.get(side, {})
        for key, label in (
            ("brilliant", "бриллиантов"),
            ("great", "сильных"),
            ("book", "теории"),
            ("miss", "упущено"),
            ("blunder", "зевков"),
            ("mistake", "ошибок"),
            ("inaccuracy", "неточностей"),
        ):
            count = counts.get(key, 0)
            if count:
                parts.append(f"{label}: {count}")
        return " · ".join(parts)

    def _fill_table(self, report: PgnReport) -> None:
        records = report.records
        rows = (len(records) + 1) // 2
        self.table.setRowCount(rows)
        for row in range(rows):
            white = records[row * 2] if row * 2 < len(records) else None
            black = records[row * 2 + 1] if row * 2 + 1 < len(records) else None
            number = QTableWidgetItem(str(row + 1))
            number.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
            self.table.setItem(row, 0, number)
            self._set_move(row, 1, white)
            self._set_move(row, 4, black)

    def _set_move(self, row: int, column: int, record: MoveRecord | None) -> None:
        if record is None:
            for offset in range(3):
                self.table.setItem(row, column + offset, QTableWidgetItem(""))
            return
        san = QTableWidgetItem(record.san)
        san.setForeground(QColor(240, 240, 240))
        self.table.setItem(row, column, san)

        eval_item = QTableWidgetItem(record.eval_text)
        eval_item.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
        if record.eval_after_mate is not None:
            eval_item.setForeground(QColor(255, 138, 101))
        elif record.eval_after_cp is not None:
            if record.eval_after_cp > 60:
                eval_item.setForeground(QColor(156, 204, 101))
            elif record.eval_after_cp < -60:
                eval_item.setForeground(QColor(255, 138, 101))
        self.table.setItem(row, column + 1, eval_item)

        quality = QUALITIES.get(record.quality, QUALITIES["unknown"])
        quality_item = QTableWidgetItem(record.label if record.label else quality.label)
        quality_item.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
        quality_item.setForeground(QColor(record.color))
        quality_item.setIcon(quality_icon(record.quality, 16))
        background = QColor(record.color)
        background.setAlpha(40)
        quality_item.setBackground(background)
        best = record.best_move.uci() if record.best_move is not None else "—"
        if record.quality == "book":
            quality_item.setToolTip("Теоретический ход из дебютной книги")
        else:
            quality_item.setToolTip(
                f"Потеря {record.loss:.1f}% ожидаемых очков\nЛучший ход: {best}\n"
                f"Точность хода: {record.accuracy:.1f}%" if record.accuracy is not None else
                f"Потеря {record.loss:.1f}% ожидаемых очков\nЛучший ход: {best}"
            )
        self.table.setItem(row, column + 2, quality_item)

    def reject(self) -> None:  # noqa: D401
        self._stop_analyzer()
        super().reject()

    def accept(self) -> None:  # noqa: D401
        self._stop_analyzer()
        super().accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_analyzer()
        super().closeEvent(event)

    def _stop_analyzer(self) -> None:
        if self._analyzer is not None and self._analyzer.isRunning():
            self._analyzer.stop()
            self._analyzer.wait(4000)
