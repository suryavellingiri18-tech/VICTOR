"""VICTOR — Deterministic System & Quick-Action Reflexes.

Stage 2A -> 3B: Handles local time, date, system status, and Win32/Mock
application launching and volume/mute controls behind SystemActionBackend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import ctypes
from ctypes import wintypes
from datetime import datetime
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Sequence
import uuid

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
    def get_volume(self) -> tuple[bool, int | None, str]:
        """Query current system master volume percentage (0-100)."""
        raise NotImplementedError

    @abstractmethod
    def adjust_volume(
        self,
        action: str,
        level: int | None = None,
        delta: int | None = None,
    ) -> tuple[bool, str]:
        """Adjust system volume ('up', 'down', 'set', or 'get')."""
        raise NotImplementedError

    def media_control(self, action: str) -> tuple[bool, str]:
        """Send media playback key ('play_pause', 'next', 'prev')."""
        raise NotImplementedError

    def lock_workstation(self) -> tuple[bool, str]:
        """Lock the active desktop session."""
        raise NotImplementedError


class PlaceholderSystemActionBackend(SystemActionBackend):
    """Safe placeholder backend returning documented stub responses for corpus compatibility."""

    def open_app(self, app_name: str) -> tuple[bool, str]:
        return True, f"[Placeholder] App launch requested for '{app_name}'."

    def set_mute(self, mute: bool) -> tuple[bool, str]:
        state = "mute" if mute else "unmute"
        return True, f"[Placeholder] Audio {state} requested."

    def get_volume(self) -> tuple[bool, int | None, str]:
        return True, 50, "[Placeholder] Volume query requested."

    def adjust_volume(
        self,
        action: str,
        level: int | None = None,
        delta: int | None = None,
    ) -> tuple[bool, str]:
        if action == "get":
            return True, "[Placeholder] Volume query requested."
        detail = f"to {level}%" if level is not None else (f"{action} by {delta}%" if delta is not None else action)
        return True, f"[Placeholder] Volume {detail} requested."

    def media_control(self, action: str) -> tuple[bool, str]:
        return True, f"[Placeholder] Media '{action}' requested."

    def lock_workstation(self) -> tuple[bool, str]:
        return True, "[Placeholder] Workstation lock requested."


class MockSystemActionBackend(SystemActionBackend):
    """Deterministic recording backend enforcing app allowlists for unit tests."""

    def __init__(self, installed_apps: set[str] | None = None, initial_volume: int = 50) -> None:
        self.installed_apps: set[str] | None = installed_apps
        self.current_volume: int = max(0, min(100, int(initial_volume)))
        self.is_muted: bool = False
        self.opened_apps: list[str] = []
        self.mute_actions: list[bool] = []
        self.volume_actions: list[tuple[str, int | None]] = []
        self.media_actions: list[str] = []
        self.lock_calls: int = 0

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
        state = bool(mute)
        self.is_muted = state
        self.mute_actions.append(state)
        return True, "Muted audio." if state else "Unmuted audio."

    def get_volume(self) -> tuple[bool, int | None, str]:
        return True, self.current_volume, f"Current volume is {self.current_volume}%."

    def adjust_volume(
        self,
        action: str,
        level: int | None = None,
        delta: int | None = None,
    ) -> tuple[bool, str]:
        act = action.strip().lower()
        if act == "get":
            ok, vol, msg = self.get_volume()
            self.volume_actions.append((act, vol))
            return ok, msg
        if act in ("up", "down"):
            if delta is not None:
                step = max(0, min(100, int(delta)))
                new_vol = self.current_volume + step if act == "up" else self.current_volume - step
                self.current_volume = max(0, min(100, new_vol))
                self.volume_actions.append((act, self.current_volume))
                return True, f"Set volume to {self.current_volume}%."
            self.volume_actions.append((act, level))
            return True, "Turned volume up." if act == "up" else "Turned volume down."
        if act == "set":
            if level is None:
                return False, "Please specify a target volume percentage between 0 and 100."
            clamped = max(0, min(100, int(level)))
            self.current_volume = clamped
            self.volume_actions.append((act, clamped))
            return True, f"Set volume to {clamped}%."
        self.volume_actions.append((act, level))
        return False, f"Unsupported volume action: {action}."

    def media_control(self, action: str) -> tuple[bool, str]:
        act = (action or "").strip().lower()
        if act not in ("play_pause", "next", "prev"):
            return False, f"Unsupported media action: {action}."
        self.media_actions.append(act)
        labels = {
            "play_pause": "Toggled media playback.",
            "next": "Skipped to next track.",
            "prev": "Returned to previous track.",
        }
        return True, labels[act]

    def lock_workstation(self) -> tuple[bool, str]:
        self.lock_calls += 1
        return True, "Locked workstation."


def _guid_bytes(guid_str: str) -> ctypes.Array[ctypes.c_ubyte]:
    return (ctypes.c_ubyte * 16).from_buffer_copy(uuid.UUID(guid_str).bytes_le)


class Win32CoreAudioEndpoint:
    """Pure-ctypes Windows Core Audio IAudioEndpointVolume COM controller."""

    _CLSID_MMDEVICE_ENUMERATOR = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
    _IID_IMMDEVICE_ENUMERATOR = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"
    _IID_IAUDIO_ENDPOINT_VOLUME = "{5CDF2C82-841E-4546-9722-0CF74078229A}"
    _CLSCTX_ALL = 23
    _E_RENDER = 0
    _E_MULTIMEDIA = 1
    _COINIT_MULTITHREADED = 0x0

    @staticmethod
    def _vtbl(ptr: ctypes.c_void_p) -> Any:
        return ctypes.cast(
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )

    @classmethod
    def _release(cls, ptr: ctypes.c_void_p | None) -> None:
        if ptr and ptr.value:
            release_fn = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(cls._vtbl(ptr)[2])
            release_fn(ptr)

    @classmethod
    def _run_on_endpoint(cls, callback: Callable[[ctypes.c_void_p], None]) -> None:
        ole32 = ctypes.windll.ole32
        hr_init = ole32.CoInitializeEx(None, cls._COINIT_MULTITHREADED)
        should_uninit = hr_init in (0, 1)

        p_enum = ctypes.c_void_p()
        p_dev = ctypes.c_void_p()
        p_ep = ctypes.c_void_p()
        try:
            clsid = _guid_bytes(cls._CLSID_MMDEVICE_ENUMERATOR)
            iid_enum = _guid_bytes(cls._IID_IMMDEVICE_ENUMERATOR)
            hr = ole32.CoCreateInstance(
                ctypes.byref(clsid),
                None,
                cls._CLSCTX_ALL,
                ctypes.byref(iid_enum),
                ctypes.byref(p_enum),
            )
            if hr < 0:
                raise OSError(f"CoCreateInstance failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")

            get_default_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                wintypes.UINT,
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
            )(cls._vtbl(p_enum)[4])
            hr = get_default_fn(p_enum, cls._E_RENDER, cls._E_MULTIMEDIA, ctypes.byref(p_dev))
            if hr < 0:
                raise OSError(f"GetDefaultAudioEndpoint failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")

            iid_ep = _guid_bytes(cls._IID_IAUDIO_ENDPOINT_VOLUME)
            activate_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(cls._vtbl(p_dev)[3])
            hr = activate_fn(p_dev, ctypes.byref(iid_ep), cls._CLSCTX_ALL, None, ctypes.byref(p_ep))
            if hr < 0:
                raise OSError(f"IMMDevice.Activate failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")

            callback(p_ep)
        finally:
            cls._release(p_ep)
            cls._release(p_dev)
            cls._release(p_enum)
            if should_uninit:
                ole32.CoUninitialize()

    def set_master_volume_scalar(self, scalar: float) -> None:
        """Set master endpoint volume scalar in [0.0, 1.0]."""
        level = max(0.0, min(1.0, float(scalar)))

        def _apply(p_ep: ctypes.c_void_p) -> None:
            set_scalar_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_float,
                ctypes.c_void_p,
            )(self._vtbl(p_ep)[7])
            hr = set_scalar_fn(p_ep, ctypes.c_float(level), None)
            if hr < 0:
                raise OSError(f"SetMasterVolumeLevelScalar failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")

        self._run_on_endpoint(_apply)

    def get_master_volume_scalar(self) -> float:
        """Read current master endpoint volume scalar in [0.0, 1.0]."""
        holder: list[float] = [0.0]

        def _read(p_ep: ctypes.c_void_p) -> None:
            get_scalar_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
            )(self._vtbl(p_ep)[9])
            val = ctypes.c_float()
            hr = get_scalar_fn(p_ep, ctypes.byref(val))
            if hr < 0:
                raise OSError(f"GetMasterVolumeLevelScalar failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")
            holder[0] = float(val.value)

        self._run_on_endpoint(_read)
        return max(0.0, min(1.0, holder[0]))

    def set_mute(self, mute: bool) -> None:
        """Set explicit endpoint mute state."""
        flag = 1 if mute else 0

        def _apply(p_ep: ctypes.c_void_p) -> None:
            set_mute_fn = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                wintypes.BOOL,
                ctypes.c_void_p,
            )(self._vtbl(p_ep)[14])
            hr = set_mute_fn(p_ep, flag, None)
            if hr < 0:
                raise OSError(f"SetMute failed: HRESULT=0x{hr & 0xFFFFFFFF:08X}")

        self._run_on_endpoint(_apply)


class Win32SystemActionBackend(SystemActionBackend):
    """Production Windows app-launch, media-key, and Core Audio volume backend (100% Python stdlib)."""

    VK_VOLUME_MUTE = 0xAD
    VK_VOLUME_DOWN = 0xAE
    VK_VOLUME_UP = 0xAF
    VK_MEDIA_NEXT_TRACK = 0xB0
    VK_MEDIA_PREV_TRACK = 0xB1
    VK_MEDIA_PLAY_PAUSE = 0xB3
    KEYEVENTF_KEYUP = 0x0002

    def __init__(
        self,
        *,
        user32: Any | None = None,
        audio_endpoint: Any | None = None,
        popen_fn: Callable[..., Any] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        exists_fn: Callable[[str], bool] | None = None,
        volume_steps: int = 2,
    ) -> None:
        if user32 is None and sys.platform != "win32":
            raise RuntimeError("Win32SystemActionBackend is only supported on Windows.")
        self._user32 = user32 if user32 is not None else ctypes.windll.user32
        self._audio_endpoint = (
            audio_endpoint
            if audio_endpoint is not None
            else (Win32CoreAudioEndpoint() if user32 is None else None)
        )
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
        state = bool(mute)
        if self._audio_endpoint is not None:
            try:
                self._audio_endpoint.set_mute(state)
                return True, "Muted audio." if state else "Unmuted audio."
            except (OSError, RuntimeError):
                pass
        self._tap_vk(self.VK_VOLUME_MUTE, times=1)
        return True, "Toggled audio mute."

    def get_volume(self) -> tuple[bool, int | None, str]:
        if self._audio_endpoint is None:
            return False, None, "Core Audio endpoint control is unavailable."
        try:
            scalar = self._audio_endpoint.get_master_volume_scalar()
        except (OSError, RuntimeError) as exc:
            return False, None, f"Could not read current volume: {exc}"
        pct = max(0, min(100, round(float(scalar) * 100)))
        return True, pct, f"Current volume is {pct}%."

    def adjust_volume(
        self,
        action: str,
        level: int | None = None,
        delta: int | None = None,
    ) -> tuple[bool, str]:
        act = (action or "").strip().lower()
        if act == "get":
            ok, _pct, msg = self.get_volume()
            return ok, msg
        if act in ("up", "down"):
            if delta is not None:
                ok, current_pct, msg = self.get_volume()
                if not ok or current_pct is None:
                    return False, msg
                step = max(0, min(100, int(delta)))
                target = current_pct + step if act == "up" else current_pct - step
                clamped = max(0, min(100, target))
                try:
                    self._audio_endpoint.set_master_volume_scalar(clamped / 100.0)
                except (OSError, RuntimeError) as exc:
                    return False, f"Could not set volume to {clamped}%: {exc}"
                return True, f"Set volume to {clamped}%."
            vk = self.VK_VOLUME_UP if act == "up" else self.VK_VOLUME_DOWN
            self._tap_vk(vk, times=self._volume_steps)
            return True, "Turned volume up." if act == "up" else "Turned volume down."
        if act == "set":
            if level is None:
                return False, "Please specify a target volume percentage between 0 and 100."
            clamped = max(0, min(100, int(level)))
            if self._audio_endpoint is None:
                return False, "Core Audio endpoint control is unavailable."
            try:
                self._audio_endpoint.set_master_volume_scalar(clamped / 100.0)
            except (OSError, RuntimeError) as exc:
                return False, f"Could not set volume to {clamped}%: {exc}"
            return True, f"Set volume to {clamped}%."
        return False, f"Unsupported volume action: {action}."

    def media_control(self, action: str) -> tuple[bool, str]:
        act = (action or "").strip().lower()
        vk_map = {
            "play_pause": (self.VK_MEDIA_PLAY_PAUSE, "Toggled media playback."),
            "next": (self.VK_MEDIA_NEXT_TRACK, "Skipped to next track."),
            "prev": (self.VK_MEDIA_PREV_TRACK, "Returned to previous track."),
        }
        spec = vk_map.get(act)
        if spec is None:
            return False, f"Unsupported media action: {action}."
        self._tap_vk(spec[0], times=1)
        return True, spec[1]

    def lock_workstation(self) -> tuple[bool, str]:
        ok = bool(self._user32.LockWorkStation())
        return ok, "Locked workstation." if ok else "Could not lock workstation."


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
            delta = args.get("delta")
            if action == "get":
                ok, pct, msg = self.action_backend.get_volume()
                return ReflexResult(
                    handled=ok,
                    intent=intent,
                    response_text=msg,
                    data={"action": "get", "level": pct},
                )
            ok, msg = self.action_backend.adjust_volume(action, level=level, delta=delta)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=msg,
                data={"action": action, "level": level, "delta": delta},
            )

        if intent == "audio.media":
            action = str(args.get("action", "")).strip().lower()
            ok, msg = self.action_backend.media_control(action)
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=msg,
                data={"action": action},
                error=None if ok else msg,
            )

        if intent == "system.lock":
            if not bool(args.get("confirmed", False)):
                return ReflexResult(
                    handled=False,
                    intent=intent,
                    response_text="Workstation lock requires explicit confirmation.",
                    error="Missing lock confirmation.",
                )
            ok, msg = self.action_backend.lock_workstation()
            return ReflexResult(
                handled=ok,
                intent=intent,
                response_text=msg,
                error=None if ok else msg,
            )

        return ReflexResult(
            handled=False,
            intent=intent,
            response_text=f"Unsupported system reflex intent: {intent}",
            error=f"Unsupported system intent: {intent}",
        )
