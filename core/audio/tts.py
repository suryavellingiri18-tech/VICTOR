"""VICTOR — Local Text-to-Speech (TTS) Subsystem.

Stage 2B: Provides pluggable TTS output via BaseTTS, a zero-dependency
WindowsSapiTTS backend using Windows System.Speech over a persistent
PowerShell worker, and MockTTS for deterministic unit testing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from core.audio.contracts import TTSConfig

logger = logging.getLogger("victor.audio.tts")

_SAPI_WORKER_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voiceName = $env:VICTOR_TTS_VOICE
if ($voiceName) {
    try { $synth.SelectVoice($voiceName) } catch {}
}
$rate = 1
[void][int]::TryParse($env:VICTOR_TTS_RATE, [ref]$rate)
$synth.Rate = [Math]::Max(-10, [Math]::Min(10, $rate))
$vol = 100
[void][int]::TryParse($env:VICTOR_TTS_VOLUME, [ref]$vol)
$synth.Volume = [Math]::Max(0, [Math]::Min(100, $vol))
[Console]::Out.WriteLine("READY")
[Console]::Out.Flush()
while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ($line -eq "QUIT") { break }
    if ($line.StartsWith("SPEAK ")) {
        try {
            $b64 = $line.Substring(6)
            $text = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b64))
            if ($text.Trim().Length -gt 0) {
                $synth.Speak($text)
            }
            [Console]::Out.WriteLine("DONE")
        } catch {
            [Console]::Out.WriteLine("ERR " + $_.Exception.Message)
        }
        [Console]::Out.Flush()
    }
}
$synth.Dispose()
""".strip()


class BaseTTS(ABC):
    """Abstract interface for Text-to-Speech synthesis backends."""

    @property
    @abstractmethod
    def is_speaking(self) -> bool:
        """Return True while audio playback is actively occurring."""
        raise NotImplementedError

    @abstractmethod
    def speak(self, text: str) -> float:
        """Speak text and return playback duration in milliseconds."""
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        """Interrupt active speech playback immediately."""
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """Release underlying TTS engine resources."""
        raise NotImplementedError


class WindowsSapiTTS(BaseTTS):
    """Windows System.Speech TTS backend using a persistent PowerShell worker."""

    def __init__(
        self,
        config: TTSConfig | None = None,
        popen_factory: Callable[..., Any] | None = None,
    ) -> None:
        if sys.platform != "win32" and popen_factory is None:
            raise RuntimeError("WindowsSapiTTS is only supported on Windows.")
        self.config = config or TTSConfig()
        self._popen_factory = popen_factory or subprocess.Popen
        self._proc: Any = None
        self._proc_lock = threading.Lock()
        self._speak_lock = threading.Lock()
        self._speaking = False
        self._closed = False
        self._stop_requested = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def _ensure_worker(self) -> Any:
        with self._proc_lock:
            if self._closed:
                raise RuntimeError("WindowsSapiTTS has been closed.")
            if self._proc is not None and self._proc.poll() is None:
                return self._proc

            import os

            env = os.environ.copy()
            env["VICTOR_TTS_VOICE"] = self.config.voice_name
            env["VICTOR_TTS_RATE"] = str(int(self.config.rate))
            env["VICTOR_TTS_VOLUME"] = str(int(self.config.volume))

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = self._popen_factory(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", _SAPI_WORKER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=env,
                creationflags=creationflags,
            )
            ready = proc.stdout.readline().strip() if proc.stdout is not None else ""
            if ready != "READY":
                err_txt = proc.stderr.read().strip() if proc.stderr is not None else ""
                self._terminate_proc(proc)
                raise RuntimeError(f"Failed to initialize WindowsSapiTTS worker: '{ready}' {err_txt}")

            self._proc = proc
            return proc

    @staticmethod
    def _terminate_proc(proc: Any) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    proc.kill()
        except Exception:
            pass

    def speak(self, text: str) -> float:
        """Synthesize and play text via System.Speech synchronously (interruptible via stop())."""
        cleaned = (text or "").strip()
        if not cleaned:
            return 0.0

        with self._speak_lock:
            if self._closed:
                raise RuntimeError("WindowsSapiTTS has been closed.")
            self._stop_requested = False
            proc = self._ensure_worker()
            payload = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")

            t0 = time.perf_counter()
            self._speaking = True
            try:
                proc.stdin.write(f"SPEAK {payload}\n")
                proc.stdin.flush()

                result_box: list[str] = []
                err_box: list[BaseException] = []

                def _read_ack() -> None:
                    try:
                        line = proc.stdout.readline() if proc.stdout is not None else ""
                        result_box.append(line.strip())
                    except BaseException as exc:
                        err_box.append(exc)

                reader = threading.Thread(target=_read_ack, name="VictorTTSAckReader", daemon=True)
                reader.start()
                reader.join(timeout=self.config.speak_timeout_s)

                if reader.is_alive():
                    logger.warning("[WindowsSapiTTS] Speak timed out after %.1fs; resetting worker.", self.config.speak_timeout_s)
                    self._reset_worker()
                    raise TimeoutError("WindowsSapiTTS speech timed out.")

                if self._stop_requested:
                    return (time.perf_counter() - t0) * 1000.0

                if err_box:
                    self._reset_worker()
                    raise RuntimeError(f"WindowsSapiTTS read failed: {err_box[0]}") from err_box[0]

                ack = result_box[0] if result_box else ""
                if ack.startswith("ERR "):
                    raise RuntimeError(f"WindowsSapiTTS synthesis error: {ack[4:]}")
                if ack != "DONE":
                    self._reset_worker()
                    if not self._stop_requested:
                        raise RuntimeError(f"Unexpected WindowsSapiTTS worker response: '{ack}'")

                return (time.perf_counter() - t0) * 1000.0
            finally:
                self._speaking = False

    def _reset_worker(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        self._terminate_proc(proc)

    def stop(self) -> None:
        """Abort any active TTS playback immediately by terminating the worker process."""
        self._stop_requested = True
        self._speaking = False
        self._reset_worker()

    def close(self) -> None:
        """Stop TTS and permanently close the worker."""
        self._closed = True
        self.stop()


class MockTTS(BaseTTS):
    """Deterministic mock TTS backend for offline unit and echo-guard tests."""

    def __init__(
        self,
        speak_delay_s: float = 0.0,
        on_speak_start: Callable[[str], None] | None = None,
    ) -> None:
        self.speak_delay_s = speak_delay_s
        self.on_speak_start = on_speak_start
        self.spoken_texts: list[str] = []
        self.stop_calls = 0
        self.closed = False
        self._speaking = False
        self._abort_event = threading.Event()

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def speak(self, text: str) -> float:
        if self.closed:
            raise RuntimeError("MockTTS has been closed.")
        cleaned = (text or "").strip()
        if not cleaned:
            return 0.0
        t0 = time.perf_counter()
        self._abort_event.clear()
        self._speaking = True
        try:
            self.spoken_texts.append(cleaned)
            if self.on_speak_start is not None:
                self.on_speak_start(cleaned)
            if self.speak_delay_s > 0.0:
                self._abort_event.wait(timeout=self.speak_delay_s)
            return (time.perf_counter() - t0) * 1000.0
        finally:
            self._speaking = False

    def stop(self) -> None:
        self.stop_calls += 1
        self._abort_event.set()
        self._speaking = False

    def close(self) -> None:
        self.stop()
        self.closed = True


def create_tts_engine(
    engine: str | None = None,
    *,
    config: TTSConfig | None = None,
    voice: str | None = None,
    speed: float | None = None,
    model_path: str | Path = "",
    voices_path: str | Path = "",
    models_dir: str | Path = "models/kokoro",
    kokoro_cls: Any | None = None,
    sapi_cls: Any | None = None,
) -> BaseTTS:
    """Create the active BaseTTS backend ('auto', 'kokoro', or 'sapi') with safe SAPI fallback."""
    cfg = config or TTSConfig()
    selected = (engine or os.getenv("VICTOR_TTS_ENGINE", "auto") or "auto").strip().lower()
    if selected not in {"auto", "kokoro", "sapi"}:
        logger.warning("[TTS] Unknown engine '%s'; defaulting to 'auto'.", selected)
        selected = "auto"

    sapi_factory = sapi_cls or WindowsSapiTTS
    if selected == "sapi":
        logger.info("[TTS] Using WindowsSapiTTS backend.")
        return sapi_factory(config=cfg)

    try:
        if kokoro_cls is None:
            from core.audio.tts_kokoro import KokoroOnnxTTS

            kokoro_factory = KokoroOnnxTTS
        else:
            kokoro_factory = kokoro_cls

        backend = kokoro_factory(
            config=cfg,
            model_path=model_path,
            voices_path=voices_path,
            models_dir=models_dir,
            voice=voice,
            speed=speed,
        )
        logger.info(
            "[TTS] Using KokoroOnnxTTS backend (voice=%s, speed=%.2f).",
            getattr(backend, "voice", voice or "default"),
            getattr(backend, "speed", speed or 1.05),
        )
        return backend
    except Exception as exc:
        logger.warning(
            "[TTS] KokoroOnnxTTS unavailable (%s); falling back to WindowsSapiTTS.",
            exc,
        )
        return sapi_factory(config=cfg)
