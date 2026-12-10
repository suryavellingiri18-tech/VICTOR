"""VICTOR — Hardware-Aware Local LLM VRAM Cookbook.

Stage 8C: Inspects local GPU VRAM + host RAM against configured Ollama models
to flag VRAM spill risk (into slow system RAM) and recommend fast Q4 models.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ModelCookbookEntry:
    """Recommended quantized local model entry with approximate VRAM requirement."""

    name: str
    params_b: float
    est_vram_gb: float
    tier: str
    note: str


RECOMMENDED_Q4_MODELS: tuple[ModelCookbookEntry, ...] = (
    ModelCookbookEntry("qwen2.5:1.5b", 1.5, 1.5, "ultra-fast", "Instant reflex & light Q&A (<=2 GB VRAM)"),
    ModelCookbookEntry("llama3.2:3b", 3.2, 2.5, "balanced", "Fast daily voice + RAG assistant (~2.5 GB VRAM)"),
    ModelCookbookEntry("qwen2.5-coder:3b", 3.0, 2.4, "coding", "Fast local coding helper (~2.4 GB VRAM)"),
    ModelCookbookEntry("qwen2.5:7b", 7.0, 5.0, "quality", "Higher reasoning on >=6 GB VRAM (~5.0 GB VRAM)"),
    ModelCookbookEntry("qwen2.5-coder:7b", 7.0, 5.0, "coding-pro", "Strong local coding on >=6 GB VRAM (~5.0 GB VRAM)"),
    ModelCookbookEntry("llama3.1:8b", 8.0, 5.4, "quality", "8B Q4 assistant (~5.4 GB VRAM)"),
)

_PARAMS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", re.IGNORECASE)
_QUANT_RE = re.compile(r"\b(?:q([2-8])|f16|fp16|bf16)\b", re.IGNORECASE)


def estimate_model_vram_gb(
    model_name: str,
    *,
    model_size_bytes: int | None = None,
    num_ctx: int = 2048,
) -> float | None:
    """Estimate total GPU memory footprint (weights + runtime KV cache) in GB."""
    kv_overhead_gb = 0.45 + max(0.0, (int(num_ctx or 2048) - 2048) / 4096.0) * 0.45
    if isinstance(model_size_bytes, int) and model_size_bytes > 0:
        weights_gb = model_size_bytes / (1024.0**3)
        return round(weights_gb * 1.12 + kv_overhead_gb, 2)

    cleaned = (model_name or "").strip().lower()
    if not cleaned:
        return None
    m_params = _PARAMS_RE.search(cleaned)
    if not m_params:
        return None
    try:
        params_b = float(m_params.group(1))
    except ValueError:
        return None
    if params_b <= 0:
        return None

    gb_per_b = 0.62  # Q4_K_M default assumption
    m_quant = _QUANT_RE.search(cleaned.replace(":", " ").replace("-", " "))
    if m_quant:
        tok = m_quant.group(0).lower()
        if tok in {"f16", "fp16", "bf16"}:
            gb_per_b = 2.05
        elif m_quant.group(1):
            bits = int(m_quant.group(1))
            gb_per_b = {2: 0.34, 3: 0.48, 4: 0.62, 5: 0.74, 6: 0.86, 8: 1.08}.get(bits, 0.62)

    return round(params_b * gb_per_b + kv_overhead_gb, 2)


def recommend_models_for_vram(vram_total_gb: float | None) -> list[dict[str, Any]]:
    """Return ordered Q4 models that fit cleanly within 90% of available VRAM."""
    if vram_total_gb is None or vram_total_gb <= 0:
        subset = [m for m in RECOMMENDED_Q4_MODELS if m.est_vram_gb <= 2.6]
    else:
        budget = max(1.6, float(vram_total_gb) * 0.90)
        subset = [m for m in RECOMMENDED_Q4_MODELS if m.est_vram_gb <= budget]
        if not subset:
            subset = [RECOMMENDED_Q4_MODELS[0]]
    return [
        {
            "name": m.name,
            "params_b": m.params_b,
            "est_vram_gb": m.est_vram_gb,
            "tier": m.tier,
            "note": m.note,
        }
        for m in subset
    ]


def evaluate_vram_fit(
    configured_model: str,
    *,
    vram_total_mb: float | None = None,
    ram_total_gb: float | None = None,
    installed_model_sizes: Mapping[str, int] | None = None,
    num_ctx: int = 2048,
    keep_alive: str = "30m",
) -> dict[str, Any]:
    """Assess whether the configured Ollama model fits in VRAM without CPU/RAM spill."""
    model_key = (configured_model or "").strip()
    size_bytes = None
    if installed_model_sizes and model_key:
        size_bytes = installed_model_sizes.get(model_key)
        if size_bytes is None:
            base = model_key.split(":", 1)[0]
            for name, sz in installed_model_sizes.items():
                if name.split(":", 1)[0] == base:
                    size_bytes = sz
                    break

    est_vram_gb = estimate_model_vram_gb(model_key, model_size_bytes=size_bytes, num_ctx=num_ctx)
    vram_gb = round(float(vram_total_mb) / 1024.0, 2) if isinstance(vram_total_mb, (int, float)) and vram_total_mb > 0 else None
    ram_gb = round(float(ram_total_gb), 2) if isinstance(ram_total_gb, (int, float)) and ram_total_gb > 0 else None

    recommendations = recommend_models_for_vram(vram_gb)
    if vram_gb is None:
        if est_vram_gb is None:
            fit_status = "unknown"
            spill_risk = False
            reason = f"GPU VRAM undetected; model '{model_key or 'none'}' size unknown."
        elif ram_gb is not None and est_vram_gb > ram_gb * 0.50:
            fit_status = "spill_risk"
            spill_risk = True
            reason = f"No discrete VRAM detected and ~{est_vram_gb:.1f} GB exceeds 50% of {ram_gb:.1f} GB RAM."
        else:
            fit_status = "cpu_only"
            spill_risk = True
            reason = f"No NVIDIA VRAM detected; ~{est_vram_gb:.1f} GB will run on system RAM/CPU."
    elif est_vram_gb is None:
        fit_status = "unknown"
        spill_risk = False
        reason = f"{vram_gb:.1f} GB VRAM available; estimate unavailable for '{model_key}'."
    elif est_vram_gb <= vram_gb * 0.85:
        fit_status = "fit"
        spill_risk = False
        reason = f"Fits cleanly in VRAM ({est_vram_gb:.1f} GB est / {vram_gb:.1f} GB GPU)."
    elif est_vram_gb <= vram_gb:
        fit_status = "tight"
        spill_risk = False
        reason = f"Tight VRAM fit ({est_vram_gb:.1f} GB est / {vram_gb:.1f} GB GPU); keep keep_alive={keep_alive}."
    else:
        fit_status = "spill_risk"
        spill_risk = True
        rec_names = ", ".join(r["name"] for r in recommendations[:3])
        reason = (
            f"VRAM spill risk: {model_key} needs ~{est_vram_gb:.1f} GB vs {vram_gb:.1f} GB VRAM "
            f"(recommend Q4: {rec_names})."
        )

    return {
        "configured_model": model_key,
        "keep_alive": keep_alive,
        "vram_total_gb": vram_gb,
        "ram_total_gb": ram_gb,
        "est_model_vram_gb": est_vram_gb,
        "fit_status": fit_status,
        "spill_risk": spill_risk,
        "reason": reason,
        "recommended_models": recommendations,
    }


def detect_host_cookbook(
    configured_model: str,
    *,
    installed_model_sizes: Mapping[str, int] | None = None,
    num_ctx: int = 2048,
    keep_alive: str = "30m",
) -> dict[str, Any]:
    """Read local GPU VRAM and host RAM cleanly (read-only) and return evaluate_vram_fit()."""
    import ctypes
    import subprocess
    import sys

    from core.events.telemetry import _read_nvidia_gpu, _read_win32_memory

    gpu = _read_nvidia_gpu(subprocess.run)
    vram_total_mb = gpu.get("vram_total_mb") if isinstance(gpu, dict) else None

    mem: dict[str, float] | None = None
    if sys.platform == "win32":
        try:
            mem = _read_win32_memory(ctypes.windll.kernel32)
        except Exception:
            mem = None
    ram_total_gb = mem.get("ram_total_gb") if isinstance(mem, dict) else None

    return evaluate_vram_fit(
        configured_model,
        vram_total_mb=vram_total_mb,
        ram_total_gb=ram_total_gb,
        installed_model_sizes=installed_model_sizes,
        num_ctx=num_ctx,
        keep_alive=keep_alive,
    )
