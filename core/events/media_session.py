"""Windows SMTC (GlobalSystemMediaTransportControls) reader with long-video neglect filter."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import sys
import threading
import time
from typing import Any

logger = logging.getLogger("victor.events.media_session")

_MAX_BROWSER_MUSIC_DURATION_SEC = 720.0  # 12 minutes
_MAX_UNKNOWN_DURATION_SEC = 1800.0  # 30 minutes
_MAX_THUMBNAIL_PX = 128

_DEDICATED_VIDEO_APPS = (
    "vlc",
    "mpv",
    "potplayer",
    "mpc-hc",
    "mpc-be",
    "zunevideo",
    "movies & tv",
    "netflix",
    "primevideo",
    "amazonvideo",
    "disneyplus",
    "hulu",
    "plex",
    "kodi",
    "stremio",
    "twitch",
    "obs64",
    "quicktime",
)

_DEDICATED_MUSIC_APPS = (
    "spotify",
    "youtubemusic",
    "youtube music",
    "music.youtube",
    "applemusic",
    "apple music",
    "itunes",
    "zunemusic",
    "foobar2000",
    "musicbee",
    "tidal",
    "deezer",
    "soundcloud",
    "aimp",
    "winamp",
)

_BROWSER_APPS = (
    "chrome",
    "msedge",
    "edge",
    "brave",
    "firefox",
    "opera",
    "vivaldi",
    "arc",
)

_LONG_VIDEO_TITLE_RE = re.compile(
    r"(?:\bfull\s+movie\b|\bepisode\b|\bs\d{1,2}\s*e\d{1,2}\b|\bseason\s+\d+\b|"
    r"\blivestream\b|\blive\s+stream\b|\bwatch\s+online\b|\bofficial\s+trailer\b|"
    r"\bmovie\b.*\b(?:1080p|4k|hd)\b|\bvod\b)",
    re.IGNORECASE,
)


def should_ignore_media_session(
    source_app: str,
    title: str,
    duration_sec: float | None,
) -> bool:
    """Return True for dedicated video players and long browser videos/movies."""
    app = (source_app or "").strip().lower()
    clean_title = (title or "").strip().lower()
    if not clean_title:
        return True

    if any(token in app for token in _DEDICATED_VIDEO_APPS):
        return True

    if any(token in app for token in _DEDICATED_MUSIC_APPS):
        return False

    if any(token in app for token in _BROWSER_APPS):
        if duration_sec is not None and duration_sec > _MAX_BROWSER_MUSIC_DURATION_SEC:
            return True
        if _LONG_VIDEO_TITLE_RE.search(clean_title):
            return True
        return False

    if duration_sec is not None and duration_sec > _MAX_UNKNOWN_DURATION_SEC:
        return True
    if _LONG_VIDEO_TITLE_RE.search(clean_title):
        return True
    return False


def encode_thumbnail_jpeg_b64(raw_bytes: bytes, *, max_size: int = _MAX_THUMBNAIL_PX) -> str | None:
    """Decode image bytes with Pillow and re-encode as <= 128x128 RGB JPEG base64."""
    if not raw_bytes:
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            rgb.thumbnail((max_size, max_size), resampling)
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=78, optimize=True)
            return base64.b64encode(out.getvalue()).decode("ascii")
    except Exception:
        return None


def _normalize_playback_status(raw_status: Any) -> str:
    if isinstance(raw_status, str):
        low = raw_status.strip().lower()
        if low in ("playing", "paused", "stopped"):
            return low
    name = getattr(raw_status, "name", "")
    if isinstance(name, str):
        low = name.strip().lower()
        if low in ("playing", "paused", "stopped"):
            return low
    try:
        val = int(raw_status)
        if val == 4:
            return "playing"
        if val == 5:
            return "paused"
    except (TypeError, ValueError):
        pass
    return "stopped"


class MediaSessionReader:
    """Lightweight Windows SMTC reader with per-track thumbnail cache & timeout guard."""

    def __init__(
        self,
        *,
        timeout_s: float = 0.9,
        failure_backoff_s: float = 15.0,
        include_thumbnail: bool = True,
    ) -> None:
        self.timeout_s = max(0.2, float(timeout_s))
        self.failure_backoff_s = max(1.0, float(failure_backoff_s))
        self.include_thumbnail = bool(include_thumbnail)
        self._lock = threading.Lock()
        self._cached_track_key: tuple[str, str, str] | None = None
        self._cached_thumb_b64: str | None = None
        self._backoff_until_mono: float = 0.0
        self._loop: asyncio.AbstractEventLoop | None = None

    def _run_coro(self, coro: Any) -> Any:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop.run_until_complete(asyncio.wait_for(coro, timeout=self.timeout_s))

    async def _read_stream_bytes_async(self, thumb_ref: Any) -> bytes | None:
        from winrt.windows.storage.streams import DataReader

        stream = await thumb_ref.open_read_async()
        try:
            size = int(getattr(stream, "size", 0))
            if size <= 0 or size > 8 * 1024 * 1024:
                return None
            reader = DataReader(stream)
            try:
                loaded = int(await reader.load_async(size))
                if loaded <= 0:
                    return None
                buf = bytearray(loaded)
                reader.read_bytes(buf)
                return bytes(buf)
            finally:
                try:
                    reader.close()
                except Exception:
                    pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    async def _extract_session_async(self, session: Any) -> dict[str, Any] | None:
        source_app = str(getattr(session, "source_app_user_model_id", "") or "").strip()
        playback_info = session.get_playback_info()
        status = _normalize_playback_status(getattr(playback_info, "playback_status", None))

        duration_sec: float | None = None
        try:
            tl = session.get_timeline_properties()
            end_td = getattr(tl, "end_time", None)
            start_td = getattr(tl, "start_time", None)
            if end_td is not None and start_td is not None:
                diff = float((end_td - start_td).total_seconds())
                if diff > 0:
                    duration_sec = round(diff, 1)
        except Exception:
            duration_sec = None

        props = await session.try_get_media_properties_async()
        if props is None:
            return None
        title = str(getattr(props, "title", "") or "").strip()
        artist = str(getattr(props, "artist", "") or "").strip()
        if not title:
            return None

        if should_ignore_media_session(source_app, title, duration_sec):
            return None

        track_key = (source_app, title, artist)
        if not self.include_thumbnail:
            thumb_b64 = None
        elif track_key == self._cached_track_key:
            thumb_b64 = self._cached_thumb_b64
        else:
            thumb_b64 = None
            thumb_ref = getattr(props, "thumbnail", None)
            if thumb_ref is not None:
                try:
                    raw_bytes = await self._read_stream_bytes_async(thumb_ref)
                    if raw_bytes:
                        thumb_b64 = encode_thumbnail_jpeg_b64(raw_bytes)
                except Exception:
                    thumb_b64 = None
            self._cached_track_key = track_key
            self._cached_thumb_b64 = thumb_b64

        return {
            "active": True,
            "title": title,
            "artist": artist,
            "playback_status": status,
            "duration_sec": duration_sec,
            "source_app": source_app,
            "thumbnail_b64": thumb_b64,
        }

    async def _poll_winrt_async(self) -> dict[str, Any] | None:
        from winrt.windows.media.control import GlobalSystemMediaTransportControlsSessionManager

        mgr = await GlobalSystemMediaTransportControlsSessionManager.request_async()
        if mgr is None:
            return None

        current = mgr.get_current_session()
        if current is not None:
            extracted = await self._extract_session_async(current)
            if extracted is not None:
                return extracted

        try:
            sessions = mgr.get_sessions()
        except Exception:
            sessions = ()

        for sess in sessions or ():
            if current is not None and sess == current:
                continue
            try:
                pinfo = sess.get_playback_info()
                if _normalize_playback_status(getattr(pinfo, "playback_status", None)) != "playing":
                    continue
                extracted = await self._extract_session_async(sess)
                if extracted is not None:
                    return extracted
            except Exception:
                continue

        return None

    def read(self) -> dict[str, Any] | None:
        """Read current filtered Windows SMTC media metadata or return None cleanly."""
        if sys.platform != "win32":
            return None
        now_mono = time.monotonic()
        with self._lock:
            if now_mono < self._backoff_until_mono:
                return None
            try:
                return self._run_coro(self._poll_winrt_async())
            except ImportError:
                self._backoff_until_mono = time.monotonic() + 3600.0
                return None
            except Exception as exc:
                logger.debug("[MediaSessionReader] SMTC read unavailable: %s", exc)
                self._backoff_until_mono = time.monotonic() + self.failure_backoff_s
                return None
