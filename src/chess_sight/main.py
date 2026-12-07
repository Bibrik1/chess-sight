from __future__ import annotations

import ctypes
import logging
import sys
import traceback

from .config import PROJECT_ROOT, load_config


def _set_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor v2
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _setup_logging() -> None:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root.addHandler(stream)
    try:
        file_handler = logging.FileHandler(log_dir / "chess-sight.log", encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except Exception:
        pass


def _excepthook(exc_type, exc_value, exc_tb) -> None:
    logging.getLogger("chess_sight").error(
        "unhandled exception:\n%s", "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    )
    sys.__excepthook__(exc_type, exc_value, exc_tb)


def main() -> None:
    _set_dpi_awareness()
    _setup_logging()
    sys.excepthook = _excepthook

    from PyQt6.QtWidgets import QApplication

    from .app import ChessSightApp

    app = QApplication(sys.argv)
    app.setApplicationName("Chess Sight")
    app.setQuitOnLastWindowClosed(False)

    controller = ChessSightApp(app)
    app.aboutToQuit.connect(controller.stop_capture)
    code = app.exec()
    try:
        controller.vision.stop()
        controller.engine.stop()
    except Exception:
        pass
    sys.exit(code)


if __name__ == "__main__":
    main()
