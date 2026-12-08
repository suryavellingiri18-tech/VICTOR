"""Deterministic FFmpeg/FFprobe & CPU Whisper Video Tools (Stage 7B-3, shell=False only)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable

from core.media._io import (
    atomic_write_bytes,
    ensure_safe_existing_input,
    ensure_safe_output_target,
    resolve_safe_executable,
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
ALLOWED_VIDEO_OUTPUT_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS
ALLOWED_AUDIO_OUTPUT_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".aac", ".flac", ".ogg", ".m4a"})
ALLOWED_SUBTITLE_OUTPUT_EXTENSIONS: frozenset[str] = frozenset({".srt"})
_BLOCKED_PLAYLIST_EXTENSIONS: frozenset[str] = frozenset(
    {".m3u", ".m3u8", ".pls", ".ffconcat", ".concat", ".mpd"}
)


def _validate_non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Parameter '{name}' must be a number, not boolean.")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"Parameter '{name}' must be a non-negative finite number.")
    return num


def _validate_positive_int(value: Any, name: str, *, min_val: int = 1, max_val: int = 7680) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Parameter '{name}' must be an integer.")
    num = int(value)
    if not (min_val <= num <= max_val):
        raise ValueError(f"Parameter '{name}' must be between {min_val} and {max_val}.")
    return num


def _resolve_ffmpeg(override: str | Path | None = None) -> str | None:
    return resolve_safe_executable("ffmpeg", override=override)


def _resolve_ffprobe(override: str | Path | None = None) -> str | None:
    return resolve_safe_executable("ffprobe", override=override)


def _validate_safe_video_input(input_path: str | Path) -> Path:
    src = ensure_safe_existing_input(input_path)
    if src.suffix.lower() in _BLOCKED_PLAYLIST_EXTENSIONS:
        raise ValueError(f"Playlist/concat input extension '{src.suffix}' is blocked by policy.")
    with src.open("rb") as fh:
        head = fh.read(64)
    head_text = head.decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n").upper()
    if head_text.startswith("#EXTM3U") or head_text.startswith("FFCONCAT"):
        raise ValueError("Playlist/concat inputs (#EXTM3U / ffconcat) are blocked by policy.")
    return src


def _validate_safe_output_extension(output_path: str | Path, allowed_exts: frozenset[str]) -> Path:
    out = Path(output_path)
    if "%" in out.name:
        raise ValueError("Format/pattern output filenames are blocked by policy.")
    ext = out.suffix.lower()
    if ext not in allowed_exts:
        raise ValueError(
            f"Unsupported or blocked media output extension '{ext or '<none>'}'."
        )
    return out


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, round(float(seconds) * 1000))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _run_ffmpeg_to_output(
    output_path: str | Path,
    cmd_builder: Callable[[Path], list[str]],
    *,
    run_fn: Callable[..., Any] | None = None,
    timeout_s: float = 120.0,
) -> tuple[bool, Path | None, str]:
    target = ensure_safe_output_target(output_path)
    runner = run_fn or subprocess.run
    suffix = target.suffix or ".mp4"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=".victor_video_",
            suffix=suffix,
            delete=False,
        ) as fh:
            tmp_path = fh.name

        cmd = cmd_builder(Path(tmp_path))
        proc = runner(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
        if getattr(proc, "returncode", 1) != 0:
            err = (getattr(proc, "stderr", "") or "ffmpeg failed").strip()
            return False, None, err
        if target.exists() and target.is_symlink():
            raise PermissionError(f"Refusing to replace symlink target: {target}")
        os.replace(tmp_path, str(target))
        tmp_path = None
        return True, target, ""
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def inspect_video(
    input_path: str | Path,
    *,
    ffprobe_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Read-only inspection of video dimensions, codec, and duration via ffprobe (shell=False)."""
    src = _validate_safe_video_input(input_path)
    size_bytes = src.stat().st_size
    ffprobe_bin = _resolve_ffprobe(ffprobe_path)
    if not ffprobe_bin:
        return {
            "ok": False,
            "media_type": "video",
            "available": False,
            "path": str(src),
            "size_bytes": size_bytes,
            "error": "ffprobe is not installed on PATH; unable to inspect video streams.",
            "message": f"{src.name} ({size_bytes} B); ffprobe unavailable on PATH.",
        }

    runner = run_fn or subprocess.run
    proc = runner(
        [
            ffprobe_bin,
            "-v",
            "quiet",
            "-protocol_whitelist",
            "file",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(src),
        ],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    if getattr(proc, "returncode", 1) != 0:
        err = (getattr(proc, "stderr", "") or "ffprobe failed").strip()
        return {"ok": False, "media_type": "video", "available": True, "path": str(src), "error": err}

    try:
        meta = json.loads(getattr(proc, "stdout", "{}") or "{}")
    except Exception as exc:
        return {"ok": False, "media_type": "video", "available": True, "path": str(src), "error": str(exc)}

    streams = meta.get("streams") if isinstance(meta.get("streams"), list) else []
    vstream = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), {})
    fmt = meta.get("format") if isinstance(meta.get("format"), dict) else {}
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    duration_s = round(float(fmt.get("duration") or vstream.get("duration") or 0.0), 3)
    codec = str(vstream.get("codec_name") or "unknown")
    return {
        "ok": True,
        "media_type": "video",
        "available": True,
        "path": str(src),
        "width": width,
        "height": height,
        "duration_s": duration_s,
        "codec": codec,
        "size_bytes": size_bytes,
        "message": f"{src.name}: {width}x{height} {codec}, {duration_s}s ({size_bytes} B).",
    }


def trim_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    start_s: float,
    end_s: float,
    ffmpeg_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Trim video to [start_s, end_s] cleanly via ffmpeg (shell=False)."""
    src = _validate_safe_video_input(input_path)
    _validate_safe_output_extension(output_path, ALLOWED_VIDEO_OUTPUT_EXTENSIONS)
    start_val = _validate_non_negative_float(start_s, "start_s")
    end_val = _validate_non_negative_float(end_s, "end_s")
    if end_val <= start_val:
        raise ValueError("Parameter 'end_s' must be strictly greater than 'start_s'.")

    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    if not ffmpeg_bin:
        return {
            "ok": False,
            "operation": "trim",
            "available": False,
            "error": "ffmpeg is not installed on PATH.",
            "message": "Video trim unavailable because ffmpeg is not installed on PATH.",
        }

    ok, saved, err = _run_ffmpeg_to_output(
        output_path,
        lambda tmp_out: [
            ffmpeg_bin,
            "-y",
            "-protocol_whitelist",
            "file",
            "-ss",
            f"{start_val:.3f}",
            "-to",
            f"{end_val:.3f}",
            "-i",
            str(src),
            "-c",
            "copy",
            str(tmp_out),
        ],
        run_fn=run_fn,
    )
    if not ok or saved is None:
        return {"ok": False, "operation": "trim", "available": True, "error": err or "ffmpeg trim failed"}
    return {
        "ok": True,
        "operation": "trim",
        "input_path": str(src),
        "output_path": str(saved),
        "start_s": start_val,
        "end_s": end_val,
        "message": f"Trimmed {src.name} ({start_val:.2f}s-{end_val:.2f}s) -> {saved.name}.",
    }


def extract_audio(
    input_path: str | Path,
    output_path: str | Path,
    *,
    sample_rate: int = 16000,
    mono: bool = True,
    ffmpeg_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Extract audio track from video via ffmpeg (shell=False)."""
    src = _validate_safe_video_input(input_path)
    _validate_safe_output_extension(output_path, ALLOWED_AUDIO_OUTPUT_EXTENSIONS)
    sr = _validate_positive_int(sample_rate, "sample_rate", min_val=8000, max_val=96000)
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    if not ffmpeg_bin:
        return {
            "ok": False,
            "operation": "extract_audio",
            "available": False,
            "error": "ffmpeg is not installed on PATH.",
            "message": "Audio extraction unavailable because ffmpeg is not installed on PATH.",
        }

    ok, saved, err = _run_ffmpeg_to_output(
        output_path,
        lambda tmp_out: [
            ffmpeg_bin,
            "-y",
            "-protocol_whitelist",
            "file",
            "-i",
            str(src),
            "-vn",
            "-ac",
            "1" if mono else "2",
            "-ar",
            str(sr),
            str(tmp_out),
        ],
        run_fn=run_fn,
    )
    if not ok or saved is None:
        return {"ok": False, "operation": "extract_audio", "available": True, "error": err or "ffmpeg extract failed"}
    return {
        "ok": True,
        "operation": "extract_audio",
        "input_path": str(src),
        "output_path": str(saved),
        "sample_rate": sr,
        "mono": bool(mono),
        "message": f"Extracted audio from {src.name} -> {saved.name}.",
    }


def reframe_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    width: int,
    height: int,
    ffmpeg_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Reframe a video to exact width x height via deterministic scale+crop (shell=False)."""
    src = _validate_safe_video_input(input_path)
    _validate_safe_output_extension(output_path, ALLOWED_VIDEO_OUTPUT_EXTENSIONS)
    w = _validate_positive_int(width, "width", min_val=16, max_val=7680)
    h = _validate_positive_int(height, "height", min_val=16, max_val=7680)
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    if not ffmpeg_bin:
        return {
            "ok": False,
            "operation": "reframe",
            "available": False,
            "error": "ffmpeg is not installed on PATH.",
            "message": "Video reframe unavailable because ffmpeg is not installed on PATH.",
        }

    vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    ok, saved, err = _run_ffmpeg_to_output(
        output_path,
        lambda tmp_out: [
            ffmpeg_bin,
            "-y",
            "-protocol_whitelist",
            "file",
            "-i",
            str(src),
            "-vf",
            vf,
            "-c:a",
            "copy",
            str(tmp_out),
        ],
        run_fn=run_fn,
    )
    if not ok or saved is None:
        return {"ok": False, "operation": "reframe", "available": True, "error": err or "ffmpeg reframe failed"}
    return {
        "ok": True,
        "operation": "reframe",
        "input_path": str(src),
        "output_path": str(saved),
        "width": w,
        "height": h,
        "message": f"Reframed {src.name} to {w}x{h} -> {saved.name}.",
    }


def transcribe_video_to_srt(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model_size: str = "tiny",
    ffmpeg_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
    whisper_model_cls: Any | None = None,
) -> dict[str, Any]:
    """Extract WAV via ffmpeg (shell=False) and transcribe on CPU INT8 with faster-whisper into atomic .srt."""
    src = _validate_safe_video_input(input_path)
    _validate_safe_output_extension(output_path, ALLOWED_SUBTITLE_OUTPUT_EXTENSIONS)
    clean_model = (model_size or "tiny").strip()
    if clean_model not in {"tiny", "tiny.en", "base", "base.en", "small", "small.en"}:
        raise ValueError("Unsupported local whisper model size.")

    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    if not ffmpeg_bin:
        return {
            "ok": False,
            "operation": "transcribe",
            "available": False,
            "error": "ffmpeg is not installed on PATH.",
            "message": "Video transcription unavailable because ffmpeg is not installed on PATH.",
        }

    cls = whisper_model_cls
    if cls is None:
        try:
            from faster_whisper import WhisperModel  # type: ignore

            cls = WhisperModel
        except Exception:
            return {
                "ok": False,
                "operation": "transcribe",
                "available": False,
                "error": "faster-whisper is not installed.",
                "message": "Video transcription unavailable because faster-whisper is not installed.",
            }

    runner = run_fn or subprocess.run
    with tempfile.TemporaryDirectory(prefix="victor_vtx_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "audio.wav"
        proc = runner(
            [
                ffmpeg_bin,
                "-y",
                "-protocol_whitelist",
                "file",
                "-i",
                str(src),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(tmp_wav),
            ],
            shell=False,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if getattr(proc, "returncode", 1) != 0:
            err = (getattr(proc, "stderr", "") or "ffmpeg wav extract failed").strip()
            return {"ok": False, "operation": "transcribe", "available": True, "error": err}

        model = cls(clean_model, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(str(tmp_wav), beam_size=1)
        srt_blocks: list[str] = []
        for idx, seg in enumerate(segments, start=1):
            start_ts = _format_srt_timestamp(getattr(seg, "start", 0.0))
            end_ts = _format_srt_timestamp(getattr(seg, "end", 0.0))
            text = " ".join(str(getattr(seg, "text", "") or "").split())
            if text:
                srt_blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{text}")

    srt_payload = ("\n\n".join(srt_blocks) + ("\n" if srt_blocks else "")).encode("utf-8")
    saved = atomic_write_bytes(output_path, srt_payload)
    return {
        "ok": True,
        "operation": "transcribe",
        "input_path": str(src),
        "output_path": str(saved),
        "segments": len(srt_blocks),
        "message": f"Transcribed {len(srt_blocks)} segment(s) from {src.name} -> {saved.name}.",
    }
