# VICTOR — Personal AI Assistant

> **Status**: Stage 3 Complete (Hybrid LLM Brain, Allowlisted Tool Calling & Real Windows Controls; Stage 4 Tauri/React HUD + MediaPipe Hand Gestures Next)

VICTOR is an open-source, modular personal AI assistant inspired by JARVIS. Designed to run on personal hardware with seamless cloud capability, VICTOR coordinates real-time voice, deterministic low-latency commands, hybrid AI reasoning, desktop automation, and a futuristic visual interface.

---

## Current Capabilities & Next Up

- **Completed (Phase 0, Phase 1.5D Voice Input, Stage 2 Reflex/Voice Loop & Stage 3 Hybrid LLM/Controls):**
  - Core package foundation, system health check (`core/main.py`), and `unittest` suite.
  - Real-time PortAudio capture (`MicrophoneCapture`), CPU `SileroVAD` v5 ONNX, `AudioSegmenter`, `FasterWhisperSTT` (`base.en` with VICTOR command `initial_prompt`), and debounced offline ONNX `"Hey Victor"` wake detection (`OnnxWakeWord`, `consecutive_hits=2`).
  - **Stage 2:** Deterministic 4-route `IntentRouter` (`REFLEX`, `CONVERSATION`, `AMBIGUOUS`, `ERROR`), strict AST math evaluator (`SafeMathEvaluator` with spoken math, `% of`, and double-percent STT cleanup), Win32 window takeover/control (`window.list` with `DWMWA_CLOAKED`/overlay filtering, `focus`, `minimize`, `maximize`, `restore`, `snap`, confirmation-gated `close`, concise spoken confirmations), local `WindowsSapiTTS` (`System.Speech` Base64 worker), and half-duplex echo suppression (`--text` and `--voice [--wake|--no-wake]`).
  - **Stage 3:** Zero-dependency `HybridLLMBrain` (`core/llm/`) with ordered Ollama + OpenAI-compatible Cloud failover, bounded history, BOM-safe `.env` loader (see `.env.example`), allowlisted LLM tool calling (`max_tool_rounds=2`, `window.close` excluded), allowlisted Win32 app launcher (`shell=False`), media-key volume steps, and pure-`ctypes` Core Audio `IAudioEndpointVolume` exact `0–100%` volume & mute (`Win32SystemActionBackend`).
- **Next Up (Stage 4 — Tauri/React HUD + MediaPipe Hand Gestures):**
  - Desktop visual HUD shell (React + TypeScript + Tauri) with real-time telemetry and MediaPipe webcam hand gesture controls.
  - **Known Limitations:** `models/hey_victor.onnx` remains sensitive to conversational speech (v3 retrain pending), `FasterWhisperSTT` falls back to CPU `int8` when `cublas64_12.dll` is absent, and `WindowsSapiTTS` uses built-in robotic SAPI voices until Piper/Kokoro TTS upgrade.

---

## Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Backend Core** | Python 3.11 | Core orchestration, routing, automation, and engine logic |
| **Voice Input & Wake Word** | PortAudio (`sounddevice`), Silero VAD, Faster-Whisper, ONNX Runtime | 16 kHz capture, VAD segmentation, prompted local STT, and debounced offline `hey_victor.onnx` wake word |
| **Voice Output (TTS)** | Windows SAPI (`System.Speech`) | Zero-dependency spoken responses with half-duplex echo suppression |
| **Router, Reflexes & OS Control** | Pure Python (`ast`, `ctypes`, `subprocess`) | 4-route classifier, AST math, Win32 window takeover, Core Audio exact volume, allowlisted app launch |
| **LLM & Tool Calling** | Pure Python (`urllib.request`) | Hybrid Ollama / OpenAI-compatible Cloud failover, BOM-safe `.env`, allowlisted tool execution |
| **Voice Transport (Multi-Device)** | LiveKit Agents *(Deferred)* | Multi-device / remote WebRTC streaming (deferred to Stage 8) |
| **Frontend HUD** | React + TypeScript *(Planned)* | Futuristic visual dashboard and telemetry interface |
| **Desktop Shell** | Tauri *(Planned)* | Lightweight, secure desktop container |
| **Storage & Memory**| SQLite *(Planned)* | Local-first relational and vector context storage |
| **Version Control** | Git & GitHub | Distributed version control and modular collaboration |

---

## Development Setup

### Prerequisites
- **Python**: Version 3.11.x installed and accessible via `python` or `.venv\Scripts\python.exe`.
- **Git**: Initialized in the workspace repository.

### Voice Engine Dependencies & Preflight
Install verified local voice dependencies into `.venv` and run the non-intrusive preflight check:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-voice.txt
.venv\Scripts\python.exe scripts\voice_preflight.py
```

A template configuration matching `VoicePipelineConfig` and `WakeWordConfig` is provided at [config/config.example.json](file:///C:/Users/SURYA/Documents/VICTOR/config/config.example.json).

---

## Running the Core Check & Tests

1. Execute the core health check from the project root:

```powershell
.venv\Scripts\python.exe -m core.main
```

Expected output:
```text
==================================================
 VICTOR System Status Check 
==================================================
{
  "app_name": "VICTOR",
  "version": "0.4.0-alpha",
  "phase": "3 - Hybrid LLM Brain, Tool Calling & Windows Controls",
  "status": "healthy",
  "system": {
    "python_version": "3.11.9",
    "platform": "Windows-...",
    "os_name": "Windows",
    "architecture": "AMD64",
    "timestamp_utc": "..."
  }
}
==================================================
Core health: HEALTHY
```

2. Run interactive text mode or live voice mode:

```powershell
.venv\Scripts\python.exe -m core.main --text
.venv\Scripts\python.exe -m core.main --voice --no-wake
.venv\Scripts\python.exe -m core.main --voice --wake
```

3. Run the full offline test suite:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Documentation

- [docs/ARCHITECTURE.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/ARCHITECTURE.md) — System architecture, pipeline design, and component breakdown.
- [docs/ROADMAP.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/ROADMAP.md) — Phase-by-phase implementation plan from foundation to full ecosystem.
- [docs/DECISIONS.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/DECISIONS.md) — Architectural Decision Records (ADRs) explaining core technology choices.
- [docs/architecture/WAKE_WORD_INTEGRATION.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/architecture/WAKE_WORD_INTEGRATION.md) — Phase 1.5D wake-word config, required ONNX files, preflight, and manual live-microphone test guide.
- [docs/architecture/STAGE_2_ROUTER_REFLEX_VOICE_LOOP.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/architecture/STAGE_2_ROUTER_REFLEX_VOICE_LOOP.md) — Stage 2 4-route classifier, AST math boundaries, Win32 window control, SAPI TTS, and voiced CLI guide.
- [docs/architecture/STAGE_3_LLM_TOOLS_AND_CONTROLS.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/architecture/STAGE_3_LLM_TOOLS_AND_CONTROLS.md) — Stage 3 hybrid Ollama/Cloud failover, allowlisted LLM tool calling, Win32 Core Audio volume & app launching, live results, and known demerits.
