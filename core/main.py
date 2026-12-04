"""VICTOR - Core Entry Point, System Health Check, Text CLI, and Voice CLI Mode.

Phase 0 -> Stage 2B:
- Default (`python -m core.main`): prints system health status JSON and exits 0.
- `--text` (`python -m core.main --text`): interactive terminal REPL without audio.
- `--voice` (`python -m core.main --voice [--wake|--no-wake]`): live VoicePipeline
  -> IntentRouter -> ReflexDispatcher -> WindowsSapiTTS loop with Ctrl+C cleanup.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
import sys
import time
from typing import Any, Callable, Sequence

from core import __app_name__, __phase__, __version__


def get_system_status() -> dict[str, Any]:
    """Retrieve the core system health and environment status.

    Returns:
        dict[str, Any]: A structured status report containing runtime details,
        app metadata, and foundation health state.
    """
    return {
        "app_name": __app_name__,
        "version": __version__,
        "phase": __phase__,
        "status": "healthy",
        "system": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "os_name": platform.system(),
            "architecture": platform.machine(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }


def run_text_cli(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    dispatcher: Any | None = None,
) -> int:
    """Run an interactive terminal loop over IntentRouter and ReflexDispatcher."""
    from core.llm import HybridLLMBrain
    from core.reflex import (
        ReflexDispatcher,
        SystemReflexHandler,
        create_default_system_backend,
    )
    from core.router import IntentRouter

    router = IntentRouter()
    if dispatcher is None:
        brain = HybridLLMBrain.from_env()
        system_handler = SystemReflexHandler(action_backend=create_default_system_backend())
        active_dispatcher = ReflexDispatcher(
            system_handler=system_handler,
            llm=brain,
            voice_mode=False,
        )
    else:
        active_dispatcher = dispatcher

    output_fn(f"{__app_name__} v{__version__} Interactive Text Mode (type 'exit' or 'quit' to stop)")
    while True:
        try:
            line = input_fn("victor> ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nExiting text mode.")
            break

        if line.strip().lower() in {"exit", "quit", ":q"}:
            output_fn("Exiting text mode.")
            break

        route_res = router.classify(line)
        reflex_res = active_dispatcher.dispatch(route_res)
        output_fn(
            f"[{route_res.route.value} | {reflex_res.intent} | conf={route_res.confidence:.2f} | "
            f"{reflex_res.latency_ms:.2f} ms] {reflex_res.response_text}"
        )

    return 0


def _default_esc_pressed() -> bool:
    """Non-blocking Windows console poll returning True when Esc is pressed."""
    if sys.platform != "win32":
        return False
    try:
        import msvcrt
    except ImportError:
        return False

    pressed = False
    while msvcrt.kbhit():
        ch = msvcrt.getch()
        if ch in (b"\x00", b"\xe0") and msvcrt.kbhit():
            _ = msvcrt.getch()
        elif ch == b"\x1b":
            pressed = True
    return pressed


def run_voice_cli(
    wake_enabled: bool = True,
    threshold: float = 0.50,
    voice_name: str = "",
    output_fn: Callable[[str], None] = print,
    assistant: Any | None = None,
    stop_key_checker: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> int:
    """Run the live voice assistant loop until Ctrl+C with clean shutdown."""
    from core.assistant import TurnMetrics, VictorAssistant
    from core.audio import TTSConfig, VoicePipeline, VoicePipelineConfig, WakeWordConfig
    from core.reflex import ReflexResult
    from core.router import RouteResult

    def _on_turn(metrics: TurnMetrics, route_res: RouteResult, _reflex_res: ReflexResult) -> None:
        output_fn(f"[STT] {metrics.transcript}")
        output_fn(
            f"[{metrics.route} | {metrics.intent} | conf={route_res.confidence:.2f} | "
            f"stt={metrics.stt_ms:.1f}ms router={metrics.router_ms:.2f}ms "
            f"reflex={metrics.reflex_ms:.2f}ms tts={metrics.tts_ms:.1f}ms] {metrics.response_text}"
        )

    if assistant is None:
        from core.llm import HybridLLMBrain
        from core.reflex import (
            ReflexDispatcher,
            SystemReflexHandler,
            create_default_system_backend,
        )

        brain = HybridLLMBrain.from_env()
        live_dispatcher = ReflexDispatcher(
            system_handler=SystemReflexHandler(action_backend=create_default_system_backend()),
            llm=brain,
            voice_mode=True,
        )
        pipeline_cfg = VoicePipelineConfig(
            wake=WakeWordConfig(
                enabled=wake_enabled,
                model_path="models/hey_victor.onnx",
                melspec_model_path="models/melspectrogram.onnx",
                embedding_model_path="models/embedding_model.onnx",
                threshold=threshold,
            ),
            tts=TTSConfig(voice_name=voice_name),
        )
        pipeline = VoicePipeline(
            config=pipeline_cfg,
            on_wake=lambda ev: output_fn(f"[WAKE] 'Hey Victor' detected (score={ev.score:.3f})"),
            on_error=lambda err: output_fn(f"[ERROR] {err}"),
        )
        active_assistant = VictorAssistant(
            pipeline=pipeline,
            dispatcher=live_dispatcher,
            llm=brain,
            pipeline_config=pipeline_cfg,
            tts_config=pipeline_cfg.tts,
            on_turn=_on_turn,
        )
    else:
        active_assistant = assistant
        if active_assistant.on_turn is None:
            active_assistant.on_turn = _on_turn

    mode_label = "WAKE-WORD ('Hey Victor')" if wake_enabled else "DIRECT VAD (--no-wake)"
    output_fn(
        f"{__app_name__} v{__version__} Voice Mode [{mode_label}] — "
        "Press Esc to stop TTS, Ctrl+C to exit."
    )
    key_poll = stop_key_checker or _default_esc_pressed

    try:
        active_assistant.start()
        while True:
            if key_poll():
                try:
                    active_assistant.tts.stop()
                    output_fn("[TTS] Playback stopped (Esc).")
                except Exception as stop_err:
                    output_fn(f"[ERROR] Could not stop TTS playback: {stop_err}")
            (sleep_fn or time.sleep)(0.05)
    except KeyboardInterrupt:
        output_fn("\nStopping VICTOR voice assistant...")
    finally:
        active_assistant.close()

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for health check, --text, and --voice modes."""
    parser = argparse.ArgumentParser(description="VICTOR Core CLI")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--text",
        action="store_true",
        help="Start interactive text CLI for testing Stage 2A router and reflexes.",
    )
    mode_group.add_argument(
        "--voice",
        action="store_true",
        help="Start live voice assistant (VoicePipeline -> Router -> Reflex -> TTS).",
    )
    wake_group = parser.add_mutually_exclusive_group()
    wake_group.add_argument(
        "--wake",
        dest="wake_enabled",
        action="store_true",
        default=True,
        help="Require 'Hey Victor' wake word in --voice mode (default).",
    )
    wake_group.add_argument(
        "--no-wake",
        dest="wake_enabled",
        action="store_false",
        help="Use direct VAD listening without wake word in --voice mode.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Wake-word activation threshold in --voice --wake mode (default: 0.50).",
    )
    parser.add_argument(
        "--voice-name",
        type=str,
        default="",
        help="Optional Windows SAPI voice name for TTS output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for running core health check, `--text`, or `--voice` CLI."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.text:
        return run_text_cli()

    if args.voice:
        return run_voice_cli(
            wake_enabled=args.wake_enabled,
            threshold=args.threshold,
            voice_name=args.voice_name,
        )

    status_report = get_system_status()
    print("=" * 50)
    print(f" {status_report['app_name']} System Status Check ")
    print("=" * 50)
    print(json.dumps(status_report, indent=2))
    print("=" * 50)
    print(f"Core health: {status_report['status'].upper()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
