"""VICTOR — Deterministic System & Quick-Action Reflexes.

Stage 2A -> 3B: Handles local time, date, system status, and Win32/Mock
application launching and volume/mute controls behind SystemActionBackend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ctypes
from datetime import datetime
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Sequence

from core import __app_name__, __phase__, __version__
from core.main import get_system_status
from core.reflex.contracts import ReflexResult


ALLOWLISTED_APPS: dict[str, tuple[str, ...]] = {
    "chrome": ("chrome", "google chrome"),
    "brave": ("brave", "brave browser"),
    "vscode": ("vscode", "vs code", "visual studio code", "code"),
    "notepad": ("notepad",),
    "calculator": ("calculator", "calc"),
    "terminal": ("terminal", "windows terminal", "wt"),
    "powershell": ("powershell", "windows powershell"),
    "explorer": ("explorer", "files", "file explorer"),
    "settings": ("settings", "windows settings"),
}

_APP_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical
    for canonical, aliases in ALLOWLISTED_APPS.items()
    for alias in aliases
}

_APP_DISPLAY_NAMES: dict[str, str] = {
    "chrome": "Google Chrome",
    "brave": "Brave",
    "vscode": "Visual Studio Code",
    "notepad": "Notepad",
    "calculator": "Calculator",
    "terminal": "Windows Terminal",
    "powershell": "PowerShell",
    "explorer": "File Explorer",
    "settings": "Windows Settings",
}


def resolve_allowlisted_app(app_name: str) -> str | None:
    """Normalize and map user app input to an allowlisted canonical key, or None."""
    cleaned = re.sub(r"\s+", " ", (app_name or "").strip().lower())
    if cleaned.startswith("the "):
        cleaned = cleaned[4:].strip()
    return _APP_ALIAS_TO_CANONICAL.get(cleaned)


class SystemActionBackend(ABC):
    """Abstract interface for quick OS app-launch and audio controls."""

    @abstractmethod
    def open_app(self, app_name: str) -> tuple[bool, str]:
        """Launch or open an allowlisted application."""
        raise NotImplementedError

    @abstractmethod
    def set_mute(self, mute: bool) -> tuple[bool, str]:
        """Mute or unmute system audio."""
        raise NotImplementedError

    @abstractmethod
    def adjust_volume(self, action: str, level: int | None = None) -> tuple[bool, str]:
        """Adjust system volume ('up', 'down', or 'set' with optional level)."""
        raise NotImplementedError


class PlaceholderSystemActionBackend(SystemActionBackend):
    """Safe placeholder backend returning documented stub responses for corpus compatibility."""

    def open_app(self, app_name: str) -> tuple[bool, str]:
        return True, f"[Placeholder] App launch requested for '{app_name}'."

    def set_mute(self, mute: bool) -> tuple[bool, str]:
        state = "mute" if mute else "unmute"
        return True, f"[Placeholder] Audio {state} requested."

    def adjust_volume(self, action: str, level: int | None = None) -> tuple[bool, str]:
        detail = f"to {level}%" if level is not None else action
        return True, f"[Placeholder] Volume {detail} requested."


class MockSystemActionBackend(SystemActionBackend):
    """Deterministic recording backend enforcing app allowlists for unit tests."""

    def __init__(self, installed_apps: set[str] | None = None) -> None:
        self.installed_apps: set[str] | None = installed_apps
        self.opened_apps: list[str] = []
        self.mute_actions: list[bool] = []
        self.volume_actions: list[tuple[str, int | None]] = []

    def open_app(self, app_name: str) -> tuple[bool, str]:
        canonical = resolve_allowlisted_app(app_name)
        if canonical is None:
            return False, f"'{app_name}' is not in the allowlisted applications."
        if self.installed_apps is not None and canonical not in self.installed_apps:
            label = _APP_DISPLAY_NAMES[canonical]
            return False, f"{label} is not installed or could not be found."
        self.opened_apps.append(canonical)
        return True, f"Opened {_APP_DISPLAY_NAMES[canonical]}."

    def set_mute(self, mute: bool) -> tuple[bool, str]:
        self.mute_actions.append(bool(mute))
        return True, "Toggled audio mute."

    def adjust_volume(self, action: str, level: int | None = None) -> tuple[bool, str]:
        act = action.strip().lower()
        self.volume_actions.append((act, level))
        if act == "up":
            return True, "Turned volume up."
        if act == "down":
            return True, "Turned volume down."
        if act == "set":
            return (
                False,
                "Exact percentage volume setting isn't supported yet. Please say 'volume up', 'volume down', or 'mute'.",
            )
        return False, f"Unsupported volume action: {action}."


class Win32SystemActionBackend(SystemActionBackend):
    """Production Windows app-launch and media-key volume backend (100% Python stdlib)."""

    VK_VOLUME_MUTE = 0xAD
    VK_VOLUME_DOWN = 0xAE
    VK_VOLUME_UP = 0xAF
    KEYEVENTF_KEYUP = 0x0002

    def __init__(
        self,
        *,
        user32: Any | None = None,
        popen_fn: Callable[..., Any] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        exists_fn: Callable[[str], bool] | None = None,
        volume_steps: int = 2,
    ) -> None:
        if user32 is None and sys.platform != "win32":
            raise RuntimeError("Win32SystemActionBackend is only supported on Windows.")
        self._user32 = user32 if user32 is not None else ctypes.windll.user32
        self._popen = popen_fn or subprocess.Popen
        self._which = which_fn or shutil.which
        self._exists = exists_fn or os.path.isfile
        self._volume_steps = max(1, int(volume_steps))

    def _tap_vk(self, vk_code: int, times: int = 1) -> None:
        for _ in range(times):
            self._user32.keybd_event(vk_code, 0, 0, 0)
            self._user32.keybd_event(vk_code, 0, self.KEYEVENTF_KEYUP, 0)

    def _candidate_paths(self, canonical: str) -> list[Sequence[str]]:
        local_app = os.environ.get("LOCALAPPDATA", "")
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        prog_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")

        if canonical == "chrome":
            return [
                ["chrome.exe"],
                [os.path.join(prog_files, "Google", "Chrome", "Application", "chrome.exe")],
                [os.path.join(prog_x86, "Google", "Chrome", "Application", "chrome.exe")],
                [os.path.join(local_app, "Google", "Chrome", "Application", "chrome.exe")],
            ]
        if canonical == "brave":
            return [
                ["brave.exe"],
                [os.path.join(prog_files, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")],
                [os.path.join(prog_x86, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")],
                [os.path.join(local_app, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")],
            ]
        if canonical == "vscode":
            return [
                ["Code.exe"],
                [os.path.join(local_app, "Programs", "Microsoft VS Code", "Code.exe")],
                [os.path.join(prog_files, "Microsoft VS Code", "Code.exe")],
                ["code.cmd"],
            ]
        if canonical == "notepad":
            return [["notepad.exe"]]
        if canonical == "calculator":
            return [["calc.exe"]]
        if canonical == "terminal":
            return [["wt.exe"], ["powershell.exe"]]
        if canonical == "powershell":
            return [["powershell.exe"], ["pwsh.exe"]]
        if canonical == "explorer":
            return [["explorer.exe"]]
        if canonical == "settings":
            return [["explorer.exe", "ms-settings:"]]
        return []

    def _resolve_command(self, canonical: str) -> list[str] | None:
        for candidate in self._candidate_paths(canonical):
            exe = candidate[0]
            rest = list(candidate[1:])
            if os.path.isabs(exe):
                if self._exists(exe):
                    return [exe, *rest]
            else:
                found = self._which(exe)
                if found:
                    return [found, *rest]
        return None

    def open_app(self, app_name: str) -> tuple[bool, str]:
        canonical = resolve_allowlisted_app(app_name)
        if canonical is None:
            return False, f"'{app_name}' is not in the allowlisted applications."

        label = _APP_DISPLAY_NAMES[canonical]
        cmd = self._resolve_command(canonical)
        if not cmd:
            return False, f"Could not find {label} installed on this PC."

        try:
            self._popen(cmd, shell=False)
        except OSError as exc:
            return False, f"Failed to launch {label}: {exc}"
        return True, f"Opened {label}."

    def set_mute(self, mute: bool) -> tuple[bool, str]:
        self._tap_vk(self.VK_VOLUME_MUTE, times=1)
        return True, "Toggled audio mute."

    def adjust_volume(self, action: str, level: int | None = None) -> tuple[bool, str]:
        act = (action or "").strip().lower()
        if act == "up":
            self._tap_vk(self.VK_VOLUME_UP, times=self._volume_steps)
            return True, "Turned volume up."
        if act == "down":
            self._tap_vk(self.VK_VOLUME_DOWN, times=self._volume_steps)
            return True, "Turned volume down."
        if act == "set":
            return (
                False,
                "Exact percentage volume setting isn't supported yet. Please say 'volume up', 'volume down', or 'mute'.",
            )
        return False, f"Unsupported volume action: {action}."


def create_default_system_backend() -> SystemActionBackend:
    """Return Win32SystemActionBackend on Windows, or MockSystemActionBackend elsewhere."""
    if sys.platform == "win32":
        return Win32SystemActionBackend()
    return MockSystemActionBackend()


class SystemReflexHandler:
    """Deterministic handler for time, date, system health, and quick action placeholders."""

    def __init__(
        self,
        action_backend: SystemActionBackend | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.action_backend = action_backend or PlaceholderSystemActionBackend()
        self._now_fn = now_fn or datetime.now

    def handle(self, intent: str, args: dict[str, Any]) -> ReflexResult:
        """Execute a deterministic system reflex for the given intent."""
        now = self._now_fn()

        if intent == "system.time":
            time_str = now.strftime("%I:%M %p").lstrip("0")
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"The current time is {time_str}.",
                data={"time": time_str, "iso": now.isoformat()},
            )

        if intent == "system.date":
            date_str = now.strftime("%A, %B %d, %Y").replace(" 0", " ")
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=f"Today is {date_str}.",
                data={"date": date_str, "iso_date": now.date().isoformat()},
            )

        if intent == "system.status":
            status = get_system_status()
            sys_info = status.get("system", {})
            text = (
                f"{__app_name__} v{__version__} ({__phase__}) is {status.get('status', 'unknown').upper()} "
                f"on {sys_info.get('os_name', 'Unknown OS')} (Python {sys_info.get('python_version', '?')})."
            )
            return ReflexResult(
                handled=True,
                intent=intent,
                response_text=text,
                data=status,
            )

        if intent == "app.open":
            app_name = str(args.get("app", "")).strip()
            if not app_name:
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="Which application would you like me to open?",
                    error="Missing application name.",
                )
            ok, msg = self.action_backend.open_app(app_name)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=msg,
                data={"app": app_name},
            )

        if intent == "audio.mute":
            mute = bool(args.get("mute", True))
            ok, msg = self.action_backend.set_mute(mute)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=msg,
                data={"mute": mute},
            )

        if intent == "audio.volume":
            action = str(args.get("action", "up"))
            level = args.get("level")
            ok, msg = self.action_backend.adjust_volume(action, level=level)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=msg,
                data={"action": action, "level": level},
            )

        return ReflexResult(
            handled=False,
            intent=intent,
            response_text=f"Unsupported system reflex intent: {intent}",
            error=f"Unsupported system intent: {intent}",
        )
