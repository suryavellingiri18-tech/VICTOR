"""VICTOR — Deterministic System & Quick-Action Reflexes.

Stage 2A: Handles local time, date, system status, and clean interface
placeholders for app launching and audio/volume control.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable

from core import __app_name__, __phase__, __version__
from core.main import get_system_status
from core.reflex.contracts import ReflexResult


class SystemActionBackend(ABC):
    """Abstract interface for quick OS app-launch and audio controls."""

    @abstractmethod
    def open_app(self, app_name: str) -> tuple[bool, str]:
        """Launch or open an application placeholder/implementation."""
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
    """Safe placeholder backend returning documented stub responses until Stage 2B/4."""

    def open_app(self, app_name: str) -> tuple[bool, str]:
        return True, f"[Placeholder] App launch requested for '{app_name}' (execution deferred to Stage 4)."

    def set_mute(self, mute: bool) -> tuple[bool, str]:
        state = "mute" if mute else "unmute"
        return True, f"[Placeholder] Audio {state} requested (OS mixer control deferred to Stage 2B/4)."

    def adjust_volume(self, action: str, level: int | None = None) -> tuple[bool, str]:
        detail = f"to {level}%" if level is not None else action
        return True, f"[Placeholder] Volume {detail} requested (OS mixer control deferred to Stage 2B/4)."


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
