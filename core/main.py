"""VICTOR - Core Entry Point, System Health Check, and Text CLI Mode.

Phase 0 -> Stage 2A:
- Default (`python -m core.main`): prints system health status JSON and exits 0.
- `--text` (`python -m core.main --text`): interactive terminal REPL for testing
  the 4-route intent router, AST math evaluator, system reflexes, and window control
  without starting microphone capture.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
import sys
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
    from core.reflex import ReflexDispatcher
    from core.router import IntentRouter

    router = IntentRouter()
    active_dispatcher = dispatcher or ReflexDispatcher()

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


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for running the core health check or interactive `--text` CLI."""
    parser = argparse.ArgumentParser(description="VICTOR Core CLI")
    parser.add_argument(
        "--text",
        action="store_true",
        help="Start interactive text CLI for testing Stage 2A router and reflexes.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.text:
        return run_text_cli()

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
