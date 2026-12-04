# VICTOR — Personal AI Assistant

> **Status**: Phase 1.5D Complete (Local Voice Input & Offline Wake Word Integrated; Stage 2 Reflexes & Router Next)

VICTOR is an open-source, modular personal AI assistant inspired by JARVIS. Designed to run on personal hardware with seamless cloud capability, VICTOR coordinates real-time voice, deterministic low-latency commands, hybrid AI reasoning, desktop automation, and a futuristic visual interface.

---

## Current Capabilities & Next Up

- **Completed (Phase 0 & Phase 1.5D Voice Input Engine):**
  - Core package foundation, status health check (`core/main.py`), and `unittest` suite.
  - Real-time PortAudio capture (`MicrophoneCapture`, 16 kHz mono PCM16, 512-sample chunks).
  - Silero VAD v5 CPU ONNX engine and streaming `AudioSegmenter` with pre-speech ring buffer & hangover trimming.
  - Local `FasterWhisperSTT` (`base.en`, CUDA FP16 with automatic CPU INT8 fallback).
  - Offline ONNX `"Hey Victor"` wake-word detection (`OnnxWakeWord` using `hey_victor.onnx`, `melspectrogram.onnx`, `embedding_model.onnx`) integrated into `VoicePipeline` with single-reader frame routing and overlap-aware gating.
  - Non-intrusive runtime preflight check (`scripts/voice_preflight.py`) and **51 passing unit tests** across `tests/`.
- **Next Up:**
  - Offline Text-to-Speech (TTS) output subsystem.
  - **Stage 2:** Fast Reflexes, Safe AST Math evaluator, Windows Window Control, and the 4-Route Intent Router.

---

## Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Backend Core** | Python 3.11 | Core orchestration, routing, automation, and engine logic |
| **Voice Input & Wake Word** | PortAudio (`sounddevice`), Silero VAD, Faster-Whisper, ONNX Runtime | 16 kHz capture, VAD segmentation, local STT, and offline `hey_victor.onnx` wake word |
| **Voice Transport (Multi-Device)** | LiveKit Agents *(Deferred)* | Multi-device / remote WebRTC streaming (deferred past local Stage 1) |
| **Voice Output (TTS)** | Piper / local TTS *(Next)* | Low-latency spoken responses |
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
  "version": "0.2.0-alpha",
  "phase": "1.5D - Local Voice Engine & Offline Wake Word",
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

2. Run the full offline test suite (51 tests):

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Documentation

- [docs/ARCHITECTURE.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/ARCHITECTURE.md) — System architecture, pipeline design, and component breakdown.
- [docs/ROADMAP.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/ROADMAP.md) — Phase-by-phase implementation plan from foundation to full ecosystem.
- [docs/DECISIONS.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/DECISIONS.md) — Architectural Decision Records (ADRs) explaining core technology choices.
- [docs/architecture/WAKE_WORD_INTEGRATION.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/architecture/WAKE_WORD_INTEGRATION.md) — Phase 1.5D wake-word config, required ONNX files, preflight, and manual live-microphone test guide.
