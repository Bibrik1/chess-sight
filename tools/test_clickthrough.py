"""Verify that the overlay window is click-through and sits above the board."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetAncestor.restype = wintypes.HWND
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def windows_of_pid(pid: int) -> list[tuple[int, str, tuple[int, int, int, int]]]:
    result = []
    @WNDENUMPROC
    def callback(hwnd, _):
        owner = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value != pid:
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width < 50 or height < 50:
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        result.append((int(hwnd), buf.value, (rect.left, rect.top, width, height)))
        return True
    user32.EnumWindows(callback, 0)
    return result


def wait_window(title: str, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for window in list_windows():
            if window.title == title:
                return window
        time.sleep(0.25)
    return None


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'};{ROOT / '.venv' / 'Lib' / 'site-packages'}"
    env["PYTHONIOENCODING"] = "utf-8"
    backup = CONFIG_PATH.read_bytes() if CONFIG_PATH.exists() else None
    synth = app = None
    log = open(ROOT / "samples" / "clickthrough.log", "w", encoding="utf-8")
    try:
        synth = subprocess.Popen([str(BASE_PY), str(ROOT / "tools" / "synth_window.py")],
                                 cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        window = wait_window(TITLE)
        assert window is not None, "demo window not found"
        client = get_client_rect_screen(window.hwnd)
        bounds = get_frame_bounds(window.hwnd)
        config = AppConfig(
            board=BoardConfig(
                x=int(client[0] - bounds[0] + BOARD_X), y=int(client[1] - bounds[1] + BOARD_Y),
                w=BOARD_SIZE, h=BOARD_SIZE, window_hwnd=int(window.hwnd), window_title=TITLE,
                frame_w=int(bounds[2]), frame_h=int(bounds[3]), start_turn="auto",
            ),
            engine=EngineConfig(depth=8, movetime_ms=200, multipv=2, threads=2, hash_mb=64),
            overlay=OverlayConfig(arrow_count=2),
        )
        save_config(config)
        app = subprocess.Popen([str(BASE_PY), "-u", "-m", "chess_sight"], cwd=str(ROOT), env=env,
                               stdout=log, stderr=subprocess.STDOUT)
        time.sleep(7.0)

        overlay_windows = windows_of_pid(app.pid)
        print("app windows:")
        for hwnd, title, rect in overlay_windows:
            print(f"  hwnd={hwnd} title={title!r} rect={rect}")
        assert overlay_windows, "no visible app windows found"

        point = wintypes.POINT(
            int(client[0] + BOARD_X + BOARD_SIZE // 2),
            int(client[1] + BOARD_Y + BOARD_SIZE // 2),
        )
        hit = user32.WindowFromPoint(point)
        root = user32.GetAncestor(hit, 2) or hit
        print(f"WindowFromPoint{point.x, point.y} -> hwnd={int(hit)} root={int(root)} synth={window.hwnd}")
        assert int(root) == int(window.hwnd), "overlay intercepts mouse input (not click-through)"

        # The history panel area is outside the game window; the overlay must not capture it either.
        panel_point = wintypes.POINT(int(client[0] + BOARD_X + BOARD_SIZE + 120), int(client[1] + BOARD_Y + 200))
        panel_hit = user32.WindowFromPoint(panel_point)
        panel_root = user32.GetAncestor(panel_hit, 2) or panel_hit
        print(f"panel point -> root={int(panel_root)} (app windows: {[h for h, _, _ in overlay_windows]})")
        assert int(panel_root) not in {h for h, _, _ in overlay_windows}, "panel intercepts mouse input"
        print("CLICK-THROUGH TEST PASSED")
    finally:
        for proc in (app, synth):
            if proc is not None and proc.poll() is None:
                proc.kill()
        log.close()
        if backup is not None:
            CONFIG_PATH.write_bytes(backup)
        else:
            CONFIG_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
