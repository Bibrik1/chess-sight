"""End-to-end test: demo window + real WGC capture + overlay + Stockfish."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from chess_sight.capture import get_client_rect_screen, get_frame_bounds, list_windows  # noqa: E402
from chess_sight.config import (  # noqa: E402
    CONFIG_PATH,
    AppConfig,
    BoardConfig,
    EngineConfig,
    OverlayConfig,
    save_config,
)

TITLE = "Chess Sight Test Board"
BOARD_X, BOARD_Y, BOARD_SIZE = 40, 72, 640
BASE_PY = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "python.exe"
SAMPLES = ROOT / "samples"
LOG = ROOT / "logs" / "chess-sight.log"


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'};{ROOT / '.venv' / 'Lib' / 'site-packages'}"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def wait_window(title: str, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for window in list_windows():
            if window.title == title:
                return window
        time.sleep(0.25)
    return None


def grab(region: dict, path: Path) -> None:
    with mss.MSS() as sct:
        raw = np.asarray(sct.grab(region))
    bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    cv2.imwrite(str(path), bgr)
    print(f"  screenshot: {path.name} {bgr.shape[1]}x{bgr.shape[0]}")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if not BASE_PY.exists():
        raise SystemExit(f"base python not found: {BASE_PY}")
    SAMPLES.mkdir(exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)

    backup = CONFIG_PATH.read_bytes() if CONFIG_PATH.exists() else None
    LOG.unlink(missing_ok=True)
    synth_proc = app_proc = None
    synth_log = open(SAMPLES / "e2e_synth.log", "w", encoding="utf-8")
    app_log_path = SAMPLES / "e2e_app.log"
    app_log = open(app_log_path, "w", encoding="utf-8")
    try:
        print("1) starting demo window...")
        synth_proc = subprocess.Popen(
            [str(BASE_PY), "-u", str(ROOT / "tools" / "synth_window.py")],
            cwd=str(ROOT), env=child_env(), stdout=synth_log, stderr=subprocess.STDOUT,
        )
        window = wait_window(TITLE)
        if window is None:
            raise SystemExit("demo window did not appear")
        client = get_client_rect_screen(window.hwnd)
        bounds = get_frame_bounds(window.hwnd)
        print(f"   hwnd={window.hwnd} client={client} frame={bounds}")
        assert client and bounds

        board = BoardConfig(
            x=int(client[0] - bounds[0] + BOARD_X),
            y=int(client[1] - bounds[1] + BOARD_Y),
            w=BOARD_SIZE,
            h=BOARD_SIZE,
            flipped=False,
            window_hwnd=int(window.hwnd),
            window_title=TITLE,
            frame_w=int(bounds[2]),
            frame_h=int(bounds[3]),
            frame_origin="window",
            start_turn="auto",
        )
        config = AppConfig(
            board=board,
            engine=EngineConfig(depth=12, movetime_ms=600, multipv=3, threads=4, hash_mb=128),
            overlay=OverlayConfig(arrow_count=3, show_eval_bar=True, show_history=True, show_quality=True),
            capture_fps=8.0,
            auto_flip=True,
        )
        save_config(config)
        print(f"   board in frame: {board.x},{board.y} {board.w}x{board.h}")

        print("2) starting Chess Sight...")
        app_proc = subprocess.Popen(
            [str(BASE_PY), "-u", "-m", "chess_sight"],
            cwd=str(ROOT), env=child_env(), stdout=app_log, stderr=subprocess.STDOUT,
        )
        time.sleep(3.0)
        if app_proc.poll() is not None:
            raise SystemExit(f"app exited early with code {app_proc.returncode}")

        screen = {"left": 0, "top": 0, "width": 2560, "height": 1080}
        crop = {
            "left": max(0, bounds[0] - 40),
            "top": max(0, bounds[1] - 40),
            "width": min(2560 - max(0, bounds[0] - 40), bounds[2] + 420),
            "height": min(1080 - max(0, bounds[1] - 40), bounds[3] + 70),
        }
        for index, delay in enumerate((10, 12, 12), start=1):
            time.sleep(delay)
            grab(screen, SAMPLES / f"e2e_full_{index}.png")
            grab(crop, SAMPLES / f"e2e_crop_{index}.png")

        print("3) stopping processes...")
        app_proc.terminate()
        try:
            app_proc.wait(10)
        except subprocess.TimeoutExpired:
            app_proc.kill()
        app_proc = None
        synth_proc.terminate()
        try:
            synth_proc.wait(10)
        except subprocess.TimeoutExpired:
            synth_proc.kill()
        synth_proc = None
        app_log.close()
        synth_log.close()

        text = app_log_path.read_text(encoding="utf-8", errors="replace")
        log_text = LOG.read_text(encoding="utf-8", errors="replace") if LOG.exists() else ""
        combined = text + "\n" + log_text
        moves = combined.count("move detected")
        classified = combined.count("classified")
        tracebacks = combined.count("Traceback")
        errors = [line for line in combined.splitlines() if " ERROR " in line]
        print(f"4) results: moves={moves} classified={classified} tracebacks={tracebacks} errors={len(errors)}")
        tail = [line for line in text.splitlines() if line.strip()][-18:]
        for line in tail:
            print("   |", line)
        if errors:
            for line in errors[:10]:
                print("   ERR:", line)
        assert moves >= 12, f"too few moves detected: {moves}"
        assert classified >= 8, f"too few classified moves: {classified}"
        assert tracebacks == 0, "traceback found in app log"
        print("E2E TEST PASSED")
    finally:
        for proc in (app_proc, synth_proc):
            if proc is not None and proc.poll() is None:
                proc.kill()
        try:
            app_log.close()
        except Exception:
            pass
        try:
            synth_log.close()
        except Exception:
            pass
        if backup is not None:
            CONFIG_PATH.write_bytes(backup)
        else:
            CONFIG_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
