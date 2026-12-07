"""Window discovery and Windows Graphics Capture (WGC) helpers.

WGC captures the game window surface directly, so our translucent overlay is
never part of the captured frame.  Only default-compatible options are used:
on Windows 10 the API rejects ``draw_border`` and ``minimum_update_interval``.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")

user32.EnumWindows.argtypes = [ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM), wintypes.LPARAM]
user32.EnumWindows.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsWindow.argtypes = [wintypes.HWND]
user32.IsWindow.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = wintypes.LONG
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL

GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000
DWMWA_CLOAKED = 14
DWMWA_EXTENDED_FRAME_BOUNDS = 9
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    exe: str
    left: int
    top: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def label(self) -> str:
        exe = f" — {self.exe}" if self.exe else ""
        return f"{self.title}{exe}  ({self.width}×{self.height})"


def _process_name(pid: int) -> str:
    if not pid:
        return ""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return Path(buf.value).name
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
    return buf.value


def _is_cloaked(hwnd: int) -> bool:
    value = wintypes.DWORD(0)
    try:
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd), DWMWA_CLOAKED, ctypes.byref(value), ctypes.sizeof(value)
        )
        return hr == 0 and value.value != 0
    except Exception:
        return False


def list_windows(*, include_own: bool = False, include_minimized: bool = False) -> list[WindowInfo]:
    """Return visible top-level windows, largest first."""
    own_pid = os.getpid()
    found: list[WindowInfo] = []

    @WNDENUMPROC
    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(wintypes.HWND(hwnd)):
            return True
        if not include_minimized and user32.IsIconic(wintypes.HWND(hwnd)):
            return True
        exstyle = user32.GetWindowLongW(wintypes.HWND(hwnd), GWL_EXSTYLE) & 0xFFFFFFFF
        if exstyle & WS_EX_TOOLWINDOW and not (exstyle & WS_EX_APPWINDOW):
            return True
        title = _window_title(hwnd)
        if not title.strip():
            return True
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        if not include_own and pid.value == own_pid:
            return True
        rect = get_window_rect(hwnd)
        if rect is None:
            return True
        left, top, width, height = rect
        if width < 120 or height < 120:
            return True
        if _is_cloaked(hwnd):
            return True
        found.append(WindowInfo(
            hwnd=int(hwnd),
            title=title.strip(),
            exe=_process_name(pid.value),
            left=left,
            top=top,
            width=width,
            height=height,
        ))
        return True

    user32.EnumWindows(callback, 0)
    found.sort(key=lambda w: w.area, reverse=True)
    return found


def is_window(hwnd: int | None) -> bool:
    return bool(hwnd) and bool(user32.IsWindow(wintypes.HWND(int(hwnd))))


def get_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return (left, top, width, height) of the window including its frame."""
    rect = wintypes.RECT()
    if not user32.GetWindowRect(wintypes.HWND(int(hwnd)), ctypes.byref(rect)):
        return None
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def get_client_rect_screen(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return the client area as (left, top, width, height) in screen pixels."""
    rect = wintypes.RECT()
    if not user32.GetClientRect(wintypes.HWND(int(hwnd)), ctypes.byref(rect)):
        return None
    point = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(wintypes.HWND(int(hwnd)), ctypes.byref(point)):
        return None
    return point.x, point.y, rect.right - rect.left, rect.bottom - rect.top


def get_frame_bounds(hwnd: int) -> tuple[int, int, int, int] | None:
    """Visible window bounds on screen, matching the WGC frame.

    DWM extended frame bounds exclude the invisible resize border that
    ``GetWindowRect`` reports, and match the size of WGC frames exactly.
    """
    rect = wintypes.RECT()
    try:
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(int(hwnd)),
            DWMWA_EXTENDED_FRAME_BOUNDS,
            ctypes.byref(rect),
            ctypes.sizeof(rect),
        )
        if hr == 0:
            width = rect.right - rect.left
            height = rect.bottom - rect.top
            if width > 0 and height > 0:
                return rect.left, rect.top, width, height
    except Exception:
        pass
    return get_window_rect(hwnd)


def window_title(hwnd: int) -> str:
    return _window_title(hwnd)


def grab_window_frame(hwnd: int, timeout: float = 3.0) -> np.ndarray | None:
    """Capture one BGR frame of the window using WGC."""
    from windows_capture import InternalCaptureControl, WindowsCapture

    if not is_window(hwnd):
        return None
    capture = WindowsCapture(window_hwnd=int(hwnd), cursor_capture=False)
    result: dict[str, np.ndarray] = {}
    done = threading.Event()

    @capture.event
    def on_frame_arrived(frame, control: InternalCaptureControl):
        try:
            result["frame"] = frame.frame_buffer[:, :, :3].copy()
        finally:
            done.set()

    @capture.event
    def on_closed():
        done.set()

    try:
        control = capture.start_free_threaded()
    except Exception:
        return None
    try:
        if not done.wait(timeout):
            return None
        return result.get("frame")
    finally:
        try:
            control.stop()
            control.wait()
        except Exception:
            pass


class LiveWindowCapture:
    """Continuously captures a window on a background thread.

    Frames are copied at most every ``min_interval`` seconds; the newest copy
    is exposed via :meth:`latest`.  Callbacks run on the capture thread, so
    never touch Qt widgets from them.
    """

    def __init__(self, hwnd: int, min_interval: float = 0.07):
        self.hwnd = int(hwnd)
        self.min_interval = max(0.01, float(min_interval))
        self._capture = None
        self._control = None
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._last_copy = 0.0
        self._last_frame_at = 0.0
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self.error: str | None = None

    def start(self) -> bool:
        from windows_capture import InternalCaptureControl, WindowsCapture

        if not is_window(self.hwnd):
            self.error = "Окно не найдено"
            return False
        capture = WindowsCapture(window_hwnd=self.hwnd, cursor_capture=False)

        @capture.event
        def on_frame_arrived(frame, control: InternalCaptureControl):
            now = time.monotonic()
            if now - self._last_copy < self.min_interval:
                return
            try:
                copy = frame.frame_buffer[:, :, :3].copy()
            except Exception:
                return
            with self._lock:
                self._frame = copy
                self._frame_id += 1
                self._last_copy = now
                self._last_frame_at = now

        @capture.event
        def on_closed():
            self._closed.set()

        try:
            self._control = capture.start_free_threaded()
        except Exception as exc:
            self.error = str(exc)
            return False
        self._capture = capture
        return True

    def latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._frame_id, self._frame

    def is_alive(self) -> bool:
        if self._control is None:
            return False
        if self._closed.is_set():
            return False
        try:
            return not self._control.is_finished()
        except Exception:
            return False

    def seconds_since_frame(self) -> float:
        if not self._last_frame_at:
            return 1e9
        return time.monotonic() - self._last_frame_at

    def stop(self) -> None:
        control = self._control
        self._control = None
        if control is not None:
            try:
                control.stop()
            except Exception:
                pass
            try:
                control.wait()
            except Exception:
                pass
        self._capture = None
