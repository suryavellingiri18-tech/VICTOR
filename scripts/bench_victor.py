"""Standalone read-only warmup & latency benchmark for VICTOR's full pipeline.

Wires an isolated in-memory MemoryStore (:memory: so data/victor_memory.db stays
untouched), IntentRouter, ReflexDispatcher, and HybridLLMBrain, then runs the
12-prompt reflex / live-lookup / follow-up / coding / math suite in sequence.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
import sys
import time
from typing import Any, Callable, Sequence

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.llm import HybridLLMBrain, LLMConfig, MockLLM, load_dotenv_file
from core.memory import MemoryStore
from core.reflex import (
    MockSystemActionBackend,
    MockWindowBackend,
    ReflexDispatcher,
    SystemReflexHandler,
    WindowControlHandler,
    create_default_system_backend,
)
from core.router import IntentRouter, RouteType


@dataclass(frozen=True)
class BenchmarkCase:
    category: str
    prompt: str


BENCHMARK_SUITE: tuple[BenchmarkCase, ...] = (
    # Reflexes (< 30 ms)
    BenchmarkCase("Reflex", "what time is it"),
    BenchmarkCase("Reflex", "what's playing"),
    BenchmarkCase("Reflex", "continue what we were doing"),
    # Live Facts + Follow-Ups
    BenchmarkCase("Live Facts", "who is the cm of tn?"),
    BenchmarkCase("Follow-Up", "about his party"),
    BenchmarkCase("Follow-Up", "vijay films"),
    BenchmarkCase("Live Facts", "ok whats csk"),
    BenchmarkCase("Follow-Up", "who is their captain?"),
    # Coding & Logic (cloud_first when configured)
    BenchmarkCase("Coding", "write a Python recursive factorial and fibonacci function"),
    BenchmarkCase("Logic", "compare CSK and MI IPL titles"),
    BenchmarkCase("Coding", "explain Python async event loop briefly"),
    # Local / Math
    BenchmarkCase("Local/Math", "calculate 15% of 2400"),
)


@dataclass(frozen=True)
class BenchmarkRow:
    category: str
    prompt: str
    route_provider: str
    latency_ms: float
    status: str
    response: str
    is_reflex: bool


def _build_dry_run_brain() -> HybridLLMBrain:
    responses = [
        "C. Joseph Vijay is the Chief Minister of Tamil Nadu.",
        "Tamilaga Vettri Kazhagam (TVK) is his political party.",
        "C. Joseph Vijay starred in Tamil films including Leo and The Greatest of All Time.",
        "CSK (Chennai Super Kings) is an IPL cricket franchise based in Chennai.",
        "Ruturaj Gaikwad is the captain of Chennai Super Kings.",
        "Python's asyncio event loop schedules coroutines and I/O callbacks on a single thread.",
    ]
    ollama_mock = MockLLM(provider_name="ollama", model="llama3.2:3b", responses=responses)
    cloud_mock = MockLLM(
        provider_name="cloud",
        model="llama-3.3-70b-versatile",
        responses=[
            "def factorial(n): return 1 if n <= 1 else n * factorial(n - 1)\n\ndef fibonacci(n): return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
            "Both CSK and Mumbai Indians have won five IPL titles each.",
        ],
    )
    cfg = LLMConfig(
        provider_order=("ollama", "cloud"),
        cloud_api_key="dry_run_key",
        cloud_base_url="https://api.groq.com/openai/v1",
        cloud_model="llama-3.3-70b-versatile",
        live_lookup_enabled=True,
    )
    return HybridLLMBrain(
        config=cfg,
        providers={"ollama": ollama_mock, "cloud": cloud_mock},
        live_lookup_fn=lambda q: f"Mocked live summary for {q}.",
    )


def run_benchmark(
    *,
    dry_run: bool = False,
    voice_mode: bool = False,
    prewarm: bool = True,
    export_jsonl: str | None = None,
    brain: HybridLLMBrain | None = None,
    cases: Sequence[BenchmarkCase] = BENCHMARK_SUITE,
    clock_fn: Callable[[], float] = time.perf_counter,
) -> list[BenchmarkRow]:
    """Execute the sequential benchmark against an isolated in-memory MemoryStore."""
    store = MemoryStore(":memory:")
    try:
        # Seed one synthetic prior turn so session-resume reflex resolves cleanly
        store.log_turn("what's playing", "Playing 'Anul Maelae' in Chrome.", route="REFLEX")

        if brain is None:
            if dry_run:
                active_brain = _build_dry_run_brain()
            else:
                load_dotenv_file(".env", override=False)
                active_brain = HybridLLMBrain.from_env()
                if prewarm:
                    active_brain.prewarm()
        else:
            active_brain = brain

        if dry_run:
            system_handler = SystemReflexHandler(action_backend=MockSystemActionBackend())
            window_handler = WindowControlHandler(backend=MockWindowBackend())
            media_reader = lambda: {
                "active": True,
                "title": "Annul Maelae",
                "artist": "Harris Jayaraj",
                "playback_status": "playing",
                "source_app": "chrome.exe",
            }
        else:
            system_handler = SystemReflexHandler(action_backend=create_default_system_backend())
            window_handler = WindowControlHandler()
            media_reader = None

        router = IntentRouter()
        dispatcher = ReflexDispatcher(
            system_handler=system_handler,
            window_handler=window_handler,
            llm=active_brain,
            voice_mode=voice_mode,
            memory_store=store,
            media_reader=media_reader,
        )

        rows: list[BenchmarkRow] = []
        for case in cases:
            t0 = clock_fn()
            route_res = router.classify(case.prompt)
            reflex_res = dispatcher.dispatch(route_res)
            elapsed_ms = (clock_fn() - t0) * 1000.0

            is_conv = route_res.route == RouteType.CONVERSATION
            if is_conv:
                provider = str(reflex_res.data.get("provider") or "none")
                route_label = f"{route_res.route.value}/{provider}"
                if not reflex_res.handled or reflex_res.error:
                    status = "ERR"
                elif reflex_res.data.get("used_fallback"):
                    status = "OK (fallback)"
                else:
                    status = "OK"
            else:
                route_label = f"{route_res.route.value}/{reflex_res.intent}"
                if not reflex_res.handled:
                    status = "ERR"
                elif elapsed_ms < 30.0:
                    status = "OK (<30ms)"
                else:
                    status = "SLOW (>=30ms)"

            rows.append(
                BenchmarkRow(
                    category=case.category,
                    prompt=case.prompt,
                    route_provider=route_label,
                    latency_ms=round(elapsed_ms, 2),
                    status=status,
                    response=reflex_res.response_text,
                    is_reflex=not is_conv,
                )
            )

        if export_jsonl:
            export_dir = os.path.dirname(os.path.abspath(export_jsonl))
            if export_dir:
                os.makedirs(export_dir, exist_ok=True)
            with open(export_jsonl, "w", encoding="utf-8") as fh:
                for row in rows:
                    record = {
                        "prompt": row.prompt,
                        "response": row.response,
                        "route": row.route_provider,
                        "category": row.category,
                        "latency_ms": row.latency_ms,
                        "status": row.status,
                    }
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        return rows
    finally:
        store.close()


def format_report(rows: Sequence[BenchmarkRow]) -> str:
    """Format benchmark rows into an aligned ASCII summary table with reflex vs LLM averages."""
    headers = ("Category", "Prompt", "Route/Provider", "Latency ms", "Status")
    cat_w = max(len(headers[0]), *(len(r.category) for r in rows)) if rows else len(headers[0])
    prompt_w = max(len(headers[1]), *(min(44, len(r.prompt)) for r in rows)) if rows else len(headers[1])
    route_w = max(len(headers[2]), *(len(r.route_provider) for r in rows)) if rows else len(headers[2])
    lat_w = max(len(headers[3]), 10)
    stat_w = max(len(headers[4]), *(len(r.status) for r in rows)) if rows else len(headers[4])

    def _clip(text: str, width: int) -> str:
        return text if len(text) <= width else f"{text[: width - 3]}..."

    sep = f"+-{'-' * cat_w}-+-{'-' * prompt_w}-+-{'-' * route_w}-+-{'-' * lat_w}-+-{'-' * stat_w}-+"
    lines = [
        sep,
        f"| {headers[0]:<{cat_w}} | {headers[1]:<{prompt_w}} | {headers[2]:<{route_w}} | {headers[3]:>{lat_w}} | {headers[4]:<{stat_w}} |",
        sep,
    ]
    for r in rows:
        lines.append(
            f"| {r.category:<{cat_w}} | {_clip(r.prompt, prompt_w):<{prompt_w}} | "
            f"{r.route_provider:<{route_w}} | {r.latency_ms:>{lat_w}.2f} | {r.status:<{stat_w}} |"
        )
    lines.append(sep)

    reflex_lat = [r.latency_ms for r in rows if r.is_reflex]
    llm_lat = [r.latency_ms for r in rows if not r.is_reflex]
    avg_reflex = sum(reflex_lat) / len(reflex_lat) if reflex_lat else 0.0
    avg_llm = sum(llm_lat) / len(llm_lat) if llm_lat else 0.0
    lines.append(
        f"Average Reflex latency ({len(reflex_lat)} turns): {avg_reflex:.2f} ms | "
        f"Average LLM latency ({len(llm_lat)} turns): {avg_llm:.2f} ms"
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run VICTOR read-only warmup and 12-prompt latency benchmark."
    )
    parser.add_argument(
        "--export-jsonl",
        default=None,
        help="Optional path to write (prompt, response, route) JSONL pairs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with offline MockLLM/mocked lookup instead of live Ollama/Groq/web.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Benchmark conversation turns with voice_mode=True.",
    )
    parser.add_argument(
        "--no-prewarm",
        action="store_true",
        help="Skip initial Ollama prewarm step in live mode.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    rows = run_benchmark(
        dry_run=bool(args.dry_run),
        voice_mode=bool(args.voice),
        prewarm=not bool(args.no_prewarm),
        export_jsonl=args.export_jsonl,
    )
    print(format_report(rows))
    if args.export_jsonl:
        print(f"Exported {len(rows)} JSONL pairs to {args.export_jsonl}")
    return 0 if all(r.status != "ERR" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
