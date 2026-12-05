"""Tests for Stage 5f Windows SMTC reader, long-video neglect filter, and thumbnail encoding."""

from __future__ import annotations

import asyncio
import base64
from datetime import timedelta
import io
import sys
import types
import unittest
from unittest.mock import patch

from PIL import Image

from core.events import EventBus, SystemTelemetrySampler
from core.events.media_session import (
    MediaSessionReader,
    encode_thumbnail_jpeg_b64,
    should_ignore_media_session,
)


def _make_png_bytes(width: int = 320, height: int = 240, color: tuple[int, int, int] = (227, 41, 63)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    img.save(buf, format="PNG")
    return buf.getvalue()


class MediaFilterTests(unittest.TestCase):
    def test_ignores_dedicated_video_players_regardless_of_duration(self) -> None:
        for app in ("vlc.exe", "mpv.exe", "PotPlayerMini64.exe", "Microsoft.ZuneVideo_8wekyb3d8bbwe!App", "Netflix.exe", "PrimeVideo"):
            self.assertTrue(
                should_ignore_media_session(app, "Short Clip", 90.0),
                msg=f"Expected video app {app} to be ignored",
            )

    def test_allows_dedicated_music_apps_even_for_long_mixes(self) -> None:
        for app in ("Spotify.exe", "YouTubeMusic.exe", "AppleMusic.exe", "foobar2000.exe"):
            self.assertFalse(
                should_ignore_media_session(app, "Lo-fi Mix", 3600.0),
                msg=f"Expected music app {app} to be allowed",
            )

    def test_browser_long_video_and_movie_filter(self) -> None:
        # Browser song <= 12 minutes allowed
        self.assertFalse(should_ignore_media_session("msedge.exe", "Daft Punk - Instant Crush", 337.0))
        self.assertFalse(should_ignore_media_session("chrome.exe", "Music Track", 720.0))

        # Browser video > 12 minutes ignored
        self.assertTrue(should_ignore_media_session("chrome.exe", "2 Hour Deep Focus Documentary", 721.0))
        self.assertTrue(should_ignore_media_session("msedge.exe", "Full Movie 1080p", None))
        self.assertTrue(should_ignore_media_session("brave.exe", "Severance S02E01 Episode", 450.0))
        self.assertTrue(should_ignore_media_session("firefox.exe", "Developer Livestream VOD", 600.0))

        # Empty title always ignored
        self.assertTrue(should_ignore_media_session("Spotify.exe", "   ", 120.0))


class ThumbnailEncodingTests(unittest.TestCase):
    def test_resizes_thumbnail_to_max_128_jpeg_b64(self) -> None:
        raw_png = _make_png_bytes(400, 300)
        b64 = encode_thumbnail_jpeg_b64(raw_png, max_size=128)
        self.assertIsNotNone(b64)
        assert b64 is not None
        decoded = base64.b64decode(b64)
        with Image.open(io.BytesIO(decoded)) as out_img:
            self.assertEqual(out_img.format, "JPEG")
            self.assertLessEqual(out_img.width, 128)
            self.assertLessEqual(out_img.height, 128)

        self.assertIsNone(encode_thumbnail_jpeg_b64(b"not-an-image"))


class FakeWinRTSessionTests(unittest.TestCase):
    def test_reader_extracts_music_caches_thumbnail_and_skips_video(self) -> None:
        thumb_loads = {"count": 0}
        sample_png = _make_png_bytes(256, 256)

        class _FakeStream:
            size = len(sample_png)

            def close(self) -> None:
                pass

        class _FakeThumbRef:
            async def open_read_async(self) -> _FakeStream:
                thumb_loads["count"] += 1
                return _FakeStream()

        class _FakeDataReader:
            def __init__(self, _stream: _FakeStream) -> None:
                pass

            async def load_async(self, n: int) -> int:
                return n

            def read_bytes(self, buf: bytearray) -> None:
                buf[:] = sample_png

            def close(self) -> None:
                pass

        class _FakePlaybackInfo:
            def __init__(self, status: str) -> None:
                self.playback_status = status

        class _FakeTimeline:
            def __init__(self, sec: int) -> None:
                self.start_time = timedelta(seconds=0)
                self.end_time = timedelta(seconds=sec)

        class _FakeProps:
            def __init__(self, title: str, artist: str, has_thumb: bool = True) -> None:
                self.title = title
                self.artist = artist
                self.thumbnail = _FakeThumbRef() if has_thumb else None

        class _FakeSession:
            def __init__(self, app: str, title: str, artist: str, status: str, dur: int) -> None:
                self.source_app_user_model_id = app
                self._title = title
                self._artist = artist
                self._status = status
                self._dur = dur

            def get_playback_info(self) -> _FakePlaybackInfo:
                return _FakePlaybackInfo(self._status)

            def get_timeline_properties(self) -> _FakeTimeline:
                return _FakeTimeline(self._dur)

            async def try_get_media_properties_async(self) -> _FakeProps:
                return _FakeProps(self._title, self._artist)

        class _FakeMgr:
            def __init__(self, cur: _FakeSession | None, sessions: list[_FakeSession]) -> None:
                self._cur = cur
                self._sessions = sessions

            def get_current_session(self) -> _FakeSession | None:
                return self._cur

            def get_sessions(self) -> list[_FakeSession]:
                return self._sessions

        spotify_sess = _FakeSession("Spotify.exe", "Midnight City", "M83", "playing", 244)
        vlc_sess = _FakeSession("vlc.exe", "Movie.mkv", "VLC", "playing", 5400)
        chrome_long = _FakeSession("chrome.exe", "Long Lecture", "Channel", "playing", 3200)

        active_mgr = _FakeMgr(spotify_sess, [spotify_sess])

        class _FakeMgrCls:
            @staticmethod
            async def request_async() -> _FakeMgr:
                return active_mgr

        fake_media_mod = types.ModuleType("winrt.windows.media.control")
        fake_media_mod.GlobalSystemMediaTransportControlsSessionManager = _FakeMgrCls  # type: ignore[attr-defined]
        fake_streams_mod = types.ModuleType("winrt.windows.storage.streams")
        fake_streams_mod.DataReader = _FakeDataReader  # type: ignore[attr-defined]

        with patch.object(sys, "platform", "win32"), patch.dict(
            sys.modules,
            {
                "winrt": types.ModuleType("winrt"),
                "winrt.windows": types.ModuleType("winrt.windows"),
                "winrt.windows.media": types.ModuleType("winrt.windows.media"),
                "winrt.windows.media.control": fake_media_mod,
                "winrt.windows.storage": types.ModuleType("winrt.windows.storage"),
                "winrt.windows.storage.streams": fake_streams_mod,
            },
        ):
            reader = MediaSessionReader()
            first = reader.read()
            self.assertIsNotNone(first)
            assert first is not None
            self.assertEqual(first["title"], "Midnight City")
            self.assertEqual(first["artist"], "M83")
            self.assertEqual(first["playback_status"], "playing")
            self.assertEqual(first["duration_sec"], 244.0)
            self.assertIsNotNone(first["thumbnail_b64"])
            self.assertEqual(thumb_loads["count"], 1)

            # Repeated poll for the same track reuses cached thumbnail
            second = reader.read()
            self.assertIsNotNone(second)
            self.assertEqual(thumb_loads["count"], 1)

            # Long video sessions are neglected cleanly -> returns None
            active_mgr._cur = vlc_sess
            active_mgr._sessions = [vlc_sess]
            self.assertIsNone(reader.read())

            active_mgr._cur = chrome_long
            active_mgr._sessions = [chrome_long]
            self.assertIsNone(reader.read())

    def test_telemetry_sampler_attaches_media_payload(self) -> None:
        bus = EventBus()
        expected = {
            "active": True,
            "title": "Nights",
            "artist": "Frank Ocean",
            "playback_status": "playing",
            "duration_sec": 307.0,
            "source_app": "Spotify.exe",
            "thumbnail_b64": None,
        }
        sampler = SystemTelemetrySampler(
            bus,
            media_reader=lambda: expected,
            volume_reader=lambda: 60,
            network_reader=lambda: (True, "Wi-Fi"),
        )
        sample = sampler.sample()
        self.assertEqual(sample["media"], expected)


if __name__ == "__main__":
    unittest.main()
