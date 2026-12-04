"""VICTOR — Windows Window Takeover & Control Subsystem.

Stage 2A: Deterministic window listing, focusing, minimizing, maximizing,
restoring, left/right snapping, and confirmation-gated closing behind a
clean WindowBackend interface (Win32WindowBackend + MockWindowBackend).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ctypes
from dataclasses import dataclass
import sys
from typing import Any

from core.reflex.contracts import ReflexResult


@dataclass(frozen=True)
class WindowInfo:
    """Immutable metadata describing a top-level desktop window."""

    hwnd: int
    title: str
    is_minimized: bool = False
    is_maximized: bool = False


class WindowBackend(ABC):
    """Abstract interface for desktop window management."""

    @abstractmethod
    def list_windows(self) -> list[WindowInfo]:
        """Return visible top-level titled windows."""
        raise NotImplementedError

    @abstractmethod
    def focus_window(self, hwnd: int) -> bool:
        """Restore if minimized and bring target window to foreground."""
        raise NotImplementedError

    @abstractmethod
    def minimize_window(self, hwnd: int) -> bool:
        """Minimize target window."""
        raise NotImplementedError

    @abstractmethod
    def maximize_window(self, hwnd: int) -> bool:
        """Maximize target window."""
        raise NotImplementedError

    @abstractmethod
    def restore_window(self, hwnd: int) -> bool:
        """Restore target window from minimized/maximized state."""
        raise NotImplementedError

    @abstractmethod
    def snap_window(self, hwnd: int, direction: str) -> bool:
        """Snap target window to 'left' or 'right' half of its active monitor work area."""
        raise NotImplementedError

    @abstractmethod
    def close_window(self, hwnd: int) -> bool:
        """Request graceful closure of target window (WM_CLOSE)."""
        raise NotImplementedError


class Win32WindowBackend(WindowBackend):
    """Production Win32 window control backend via ctypes.windll.user32."""

    SW_MAXIMIZE = 3
    SW_SHOW = 5
    SW_MINIMIZE = 6
    SW_RESTORE = 9
    WM_CLOSE = 0x0010
    MONITOR_DEFAULTTONEAREST = 2
    SWP_NOZORDER = 0x0004
    SWP_SHOWWINDOW = 0x0040
    DWMWA_CLOAKED = 14
    _EXCLUDED_TITLES = frozenset(
        {
            "program manager",
            "windows input experience",
            "nvidia geforce overlay",
            "microsoft text input application",
        }
    )

    def __init__(
        self,
        user32: Any | None = None,
        dwmapi: Any | None = None,
        kernel32: Any | None = None,
    ) -> None:
        if user32 is None and sys.platform != "win32":
            raise RuntimeError("Win32WindowBackend is only supported on Windows.")
        self._user32 = user32 if user32 is not None else ctypes.windll.user32
        self._kernel32 = (
            kernel32
            if kernel32 is not None
            else (ctypes.windll.kernel32 if user32 is None else None)
        )
        if dwmapi is not None:
            self._dwmapi: Any | None = dwmapi
        elif user32 is not None:
            self._dwmapi = None
        else:
            try:
                self._dwmapi = ctypes.windll.dwmapi
            except (AttributeError, OSError):
                self._dwmapi = None

    def _is_cloaked(self, hwnd: int) -> bool:
        if self._dwmapi is None:
            return False
        try:
            cloaked = ctypes.c_int(0)
            hr = self._dwmapi.DwmGetWindowAttribute(
                hwnd,
                self.DWMWA_CLOAKED,
                ctypes.byref(cloaked),
                ctypes.sizeof(cloaked),
            )
            return hr == 0 and cloaked.value != 0
        except Exception:
            return False

    def list_windows(self) -> list[WindowInfo]:
        windows: list[WindowInfo] = []
        enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def _callback(hwnd: int, _lparam: int) -> bool:
            if not self._user32.IsWindowVisible(hwnd):
                return True
            if self._is_cloaked(hwnd):
                return True
            length = self._user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            self._user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title or title.lower() in self._EXCLUDED_TITLES:
                return True
            windows.append(
                WindowInfo(
                    hwnd=int(hwnd),
                    title=title,
                    is_minimized=bool(self._user32.IsIconic(hwnd)),
                    is_maximized=bool(self._user32.IsZoomed(hwnd)),
                )
            )
            return True

        cb = enum_proc_type(_callback)
        self._user32.EnumWindows(cb, 0)
        return windows

    def focus_window(self, hwnd: int) -> bool:
        if not self._user32.IsWindow(hwnd):
            return False
        if self._user32.IsIconic(hwnd):
            self._user32.ShowWindow(hwnd, self.SW_RESTORE)
        if self._user32.SetForegroundWindow(hwnd):
            return True

        fg_hwnd = self._user32.GetForegroundWindow()
        fg_tid = int(self._user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        target_tid = int(self._user32.GetWindowThreadProcessId(hwnd, None))
        cur_tid = int(self._kernel32.GetCurrentThreadId()) if self._kernel32 is not None else 0

        attached_fg = False
        attached_target = False
        try:
            if cur_tid and fg_tid and fg_tid != cur_tid and hasattr(self._user32, "AttachThreadInput"):
                attached_fg = bool(self._user32.AttachThreadInput(cur_tid, fg_tid, True))
            if (
                cur_tid
                and target_tid
                and target_tid not in (cur_tid, fg_tid)
                and hasattr(self._user32, "AttachThreadInput")
            ):
                attached_target = bool(self._user32.AttachThreadInput(cur_tid, target_tid, True))

            self._user32.ShowWindow(hwnd, self.SW_SHOW)
            self._user32.BringWindowToTop(hwnd)
            ok = bool(self._user32.SetForegroundWindow(hwnd))
            if hasattr(self._user32, "SetFocus"):
                self._user32.SetFocus(hwnd)
            return ok
        finally:
            if attached_target and cur_tid and target_tid:
                self._user32.AttachThreadInput(cur_tid, target_tid, False)
            if attached_fg and cur_tid and fg_tid:
                self._user32.AttachThreadInput(cur_tid, fg_tid, False)

    def minimize_window(self, hwnd: int) -> bool:
        if not self._user32.IsWindow(hwnd):
            return False
        self._user32.ShowWindow(hwnd, self.SW_MINIMIZE)
        return True

    def maximize_window(self, hwnd: int) -> bool:
        if not self._user32.IsWindow(hwnd):
            return False
        self._user32.ShowWindow(hwnd, self.SW_MAXIMIZE)
        return True

    def restore_window(self, hwnd: int) -> bool:
        if not self._user32.IsWindow(hwnd):
            return False
        self._user32.ShowWindow(hwnd, self.SW_RESTORE)
        return True

    def snap_window(self, hwnd: int, direction: str) -> bool:
        if direction not in ("left", "right"):
            raise ValueError(f"Unsupported snap direction: {direction}")
        if not self._user32.IsWindow(hwnd):
            return False

        from ctypes import wintypes

        class _MONITORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        hmon = self._user32.MonitorFromWindow(hwnd, self.MONITOR_DEFAULTTONEAREST)
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if not self._user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            return False

        work = info.rcWork
        total_w = work.right - work.left
        total_h = work.bottom - work.top
        half_w = total_w // 2
        x = work.left if direction == "left" else work.left + half_w

        self._user32.ShowWindow(hwnd, self.SW_RESTORE)
        return bool(
            self._user32.SetWindowPos(
                hwnd,
                0,
                x,
                work.top,
                half_w,
                total_h,
                self.SWP_NOZORDER | self.SWP_SHOWWINDOW,
            )
        )

    def close_window(self, hwnd: int) -> bool:
        if not self._user32.IsWindow(hwnd):
            return False
        return bool(self._user32.PostMessageW(hwnd, self.WM_CLOSE, 0, 0))


class MockWindowBackend(WindowBackend):
    """Deterministic in-memory window backend for unit and integration testing."""

    def __init__(self, windows: list[WindowInfo] | None = None) -> None:
        self.windows: dict[int, WindowInfo] = {}
        default_windows = [
            WindowInfo(hwnd=101, title="Google Chrome"),
            WindowInfo(hwnd=102, title="Visual Studio Code"),
            WindowInfo(hwnd=103, title="Untitled - Notepad"),
            WindowInfo(hwnd=104, title="Windows PowerShell"),
        ]
        for w in (windows if windows is not None else default_windows):
            self.windows[w.hwnd] = w
        self.focused_hwnd: int | None = None
        self.snapped: dict[int, str] = {}
        self.actions: list[tuple[str, int, Any]] = []

    def list_windows(self) -> list[WindowInfo]:
        return list(self.windows.values())

    def focus_window(self, hwnd: int) -> bool:
        if hwnd not in self.windows:
            return False
        w = self.windows[hwnd]
        self.windows[hwnd] = WindowInfo(
            hwnd=w.hwnd, title=w.title, is_minimized=False, is_maximized=w.is_maximized
        )
        self.focused_hwnd = hwnd
        self.actions.append(("focus", hwnd, None))
        return True

    def minimize_window(self, hwnd: int) -> bool:
        if hwnd not in self.windows:
            return False
        w = self.windows[hwnd]
        self.windows[hwnd] = WindowInfo(
            hwnd=w.hwnd, title=w.title, is_minimized=True, is_maximized=False
        )
        self.actions.append(("minimize", hwnd, None))
        return True

    def maximize_window(self, hwnd: int) -> bool:
        if hwnd not in self.windows:
            return False
        w = self.windows[hwnd]
        self.windows[hwnd] = WindowInfo(
            hwnd=w.hwnd, title=w.title, is_minimized=False, is_maximized=True
        )
        self.actions.append(("maximize", hwnd, None))
        return True

    def restore_window(self, hwnd: int) -> bool:
        if hwnd not in self.windows:
            return False
        w = self.windows[hwnd]
        self.windows[hwnd] = WindowInfo(
            hwnd=w.hwnd, title=w.title, is_minimized=False, is_maximized=False
        )
        self.actions.append(("restore", hwnd, None))
        return True

    def snap_window(self, hwnd: int, direction: str) -> bool:
        if direction not in ("left", "right"):
            raise ValueError(f"Unsupported snap direction: {direction}")
        if hwnd not in self.windows:
            return False
        self.snapped[hwnd] = direction
        self.actions.append(("snap", hwnd, direction))
        return True

    def close_window(self, hwnd: int) -> bool:
        if hwnd not in self.windows:
            return False
        del self.windows[hwnd]
        self.actions.append(("close", hwnd, None))
        return True


def create_default_window_backend() -> WindowBackend:
    """Return Win32WindowBackend on Windows, or empty MockWindowBackend elsewhere."""
    if sys.platform == "win32":
        return Win32WindowBackend()
    return MockWindowBackend(windows=[])


class WindowControlHandler:
    """Deterministic window-action dispatcher with ambiguity checks and close confirmation."""

    _ALIASES: dict[str, tuple[str, ...]] = {
        "vscode": ("visual studio code", "code"),
        "vs code": ("visual studio code", "code"),
        "code": ("visual studio code",),
        "browser": ("chrome", "edge", "firefox", "brave"),
        "terminal": ("powershell", "windows terminal", "cmd", "command prompt"),
    }

    _KNOWN_SHORT_APPS = frozenset(
        {
            "google chrome",
            "visual studio code",
            "notepad",
            "microsoft edge",
            "brave",
            "firefox",
            "windows powershell",
            "windows terminal",
            "file explorer",
            "calculator",
            "settings",
        }
    )

    @classmethod
    def _short_title(cls, title: str) -> str:
        """Return a concise window/app name suitable for spoken TTS confirmation."""
        clean = " ".join(title.split())
        if " - " in clean:
            parts = [p.strip() for p in clean.split(" - ") if p.strip()]
            if len(parts) >= 2:
                tail = parts[-1]
                if tail.lower() in cls._KNOWN_SHORT_APPS:
                    return tail
                if len(clean) > 36 and len(tail) <= 28:
                    return tail
        if len(clean) > 40:
            return clean[:37].rstrip() + "..."
        return clean

    def __init__(self, backend: WindowBackend | None = None) -> None:
        self.backend = backend or create_default_window_backend()

    def _find_matches(self, query: str) -> list[WindowInfo]:
        needle = query.strip().lower()
        if not needle:
            return []

        windows = self.backend.list_windows()
        exact = [w for w in windows if w.title.lower() == needle]
        if exact:
            return exact

        search_terms = (needle,) + self._ALIASES.get(needle, ())
        matches: list[WindowInfo] = []
        seen: set[int] = set()
        for term in search_terms:
            for win in windows:
                if win.hwnd not in seen and term in win.title.lower():
                    matches.append(win)
                    seen.add(win.hwnd)
        return matches

    def _resolve_unique_target(self, intent: str, target: str) -> tuple[WindowInfo | None, ReflexResult | None]:
        if not target.strip():
            return None, ReflexResult(
                handled=False,
                intent=intent,
                response_text="Please specify which window title to target.",
                error="Empty window target.",
            )

        matches = self._find_matches(target)
        if not matches:
            return None, ReflexResult(
                handled=False,
                intent=intent,
                response_text=f"No open window matched '{target}'.",
                data={"target": target, "matches": []},
                error=f"Window not found: {target}",
            )

        if len(matches) > 1:
            candidates = matches[:5]
            titles = [m.title for m in candidates]
            numbered = ", ".join(
                f"{idx}) {self._short_title(m.title)}" for idx, m in enumerate(candidates, 1)
            )
            return None, ReflexResult(
                handled=False,
                intent=intent,
                response_text=f"Multiple windows match '{target}': {numbered}. Reply with 1-{len(candidates)}.",
                data={
                    "target": target,
                    "matches": titles,
                    "candidates": [{"hwnd": m.hwnd, "title": m.title} for m in candidates],
                },
                error="Ambiguous window target.",
            )

        return matches[0], None

    def handle(self, intent: str, args: dict[str, Any]) -> ReflexResult:
        """Execute a window reflex or return a confirmation request for destructive close."""
        if intent == "window.list":
            windows = self.backend.list_windows()
            titles = [w.title for w in windows]
            if not titles:
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text="No visible open windows found.",
                    data={"count": 0, "windows": []},
                )
            preview = "; ".join(titles[:10])
            suffix = f" (and {len(titles) - 10} more)" if len(titles) > 10 else ""
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Open windows ({len(titles)}): {preview}{suffix}.",
                data={
                    "count": len(titles),
                    "windows": [{"hwnd": w.hwnd, "title": w.title} for w in windows],
                },
            )

        target = str(args.get("target", "")).strip()
        win, err_res = self._resolve_unique_target(intent, target)
        if err_res is not None or win is None:
            return err_res  # type: ignore[return-value]

        return self.execute_window_action(intent, win, args)

    def execute_window_action(
        self,
        intent: str,
        win: WindowInfo,
        args: dict[str, Any] | None = None,
    ) -> ReflexResult:
        """Execute a resolved window intent directly on a target WindowInfo."""
        action_args = args or {}
        label = self._short_title(win.title)

        if intent == "window.focus":
            ok = self.backend.focus_window(win.hwnd)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=f"Focused {label}." if ok else f"Could not focus {label}.",
                data={"hwnd": win.hwnd, "title": win.title},
                error=None if ok else "focus_window failed",
            )

        if intent == "window.minimize":
            ok = self.backend.minimize_window(win.hwnd)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=f"Minimized {label}." if ok else f"Could not minimize {label}.",
                data={"hwnd": win.hwnd, "title": win.title},
                error=None if ok else "minimize_window failed",
            )

        if intent == "window.maximize":
            ok = self.backend.maximize_window(win.hwnd)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=f"Maximized {label}." if ok else f"Could not maximize {label}.",
                data={"hwnd": win.hwnd, "title": win.title},
                error=None if ok else "maximize_window failed",
            )

        if intent == "window.restore":
            ok = self.backend.restore_window(win.hwnd)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=f"Restored {label}." if ok else f"Could not restore {label}.",
                data={"hwnd": win.hwnd, "title": win.title},
                error=None if ok else "restore_window failed",
            )

        if intent == "window.snap":
            direction = str(action_args.get("direction", "")).lower()
            if direction not in ("left", "right"):
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="Please specify whether to snap left or right.",
                    error=f"Invalid snap direction: {direction}",
                )
            ok = self.backend.snap_window(win.hwnd, direction)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=(
                    f"Snapped {label} to the {direction}."
                    if ok
                    else f"Could not snap {label}."
                ),
                data={"hwnd": win.hwnd, "title": win.title, "direction": direction},
                error=None if ok else "snap_window failed",
            )

        if intent == "window.close":
            confirmed = bool(action_args.get("confirmed", False))
            if not confirmed:
                return ReflexResult(
                    handled=True,
                    intent=intent,
                    response_text=f"Confirm closing {label}? Reply 'yes' or 'no'.",
                    data={"hwnd": win.hwnd, "title": win.title, "pending_action": "window.close"},
                    requires_confirmation=True,
                )
            ok = self.backend.close_window(win.hwnd)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=f"Closed {label}." if ok else f"Could not close {label}.",
                data={"hwnd": win.hwnd, "title": win.title},
                error=None if ok else "close_window failed",
            )

        return ReflexResult(
            handled=False,
            intent=intent,
            response_text=f"Unsupported window intent: {intent}",
            error=f"Unsupported window intent: {intent}",
        )

    def execute_confirmed_close(self, hwnd: int, title: str) -> ReflexResult:
        """Execute a previously confirmed window close operation."""
        label = self._short_title(title)
        ok = self.backend.close_window(hwnd)
        return ReflexResult(
            handled=ok,
            intent="window.close",
            response_text=f"Closed {label}." if ok else f"Could not close {label} (it may have already closed).",
            data={"hwnd": hwnd, "title": title},
            error=None if ok else "close_window failed",
        )
