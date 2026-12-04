# VICTOR — Personal AI Assistant

> **Status**: Stage 2 Complete (4-Route Intent Router, Deterministic Reflex Engine & Voiced Loop; Stage 3 Resident LLM Brain Next)

VICTOR is an open-source, modular personal AI assistant inspired by JARVIS. Designed to run on personal hardware with seamless cloud capability, VICTOR coordinates real-time voice, deterministic low-latency commands, hybrid AI reasoning, desktop automation, and a futuristic visual interface.

---

## Current Capabilities & Next Up

- **Completed (Phase 0, Phase 1.5D Voice Input & Stage 2 Router/Reflex/TTS Loop):**
  - Core package foundation, system health check (`core/main.py`), and `unittest` suite.
  - Real-time PortAudio capture (`MicrophoneCapture`), CPU `SileroVAD` v5 ONNX, `AudioSegmenter`, `FasterWhisperSTT` (`base.en` with VICTOR command `initial_prompt`), and debounced offline ONNX `"Hey Victor"` wake detection (`OnnxWakeWord`, `consecutive_hits=2`).
  - **Stage 2A:** Deterministic 4-route `IntentRouter` (`REFLEX`, `CONVERSATION`, `AMBIGUOUS`, `ERROR`), strict AST math evaluator (`SafeMathEvaluator` supporting symbolic + spoken math + `% of`), system reflexes, and Win32 window takeover/control (`window.list`, `focus`, `minimize`, `maximize`, `restore`, `snap`, confirmation-gated `close`).
  - **Stage 2B:** Local `WindowsSapiTTS` (`System.Speech` Base64 worker), `VictorAssistant` turn coordinator, and half-duplex echo guard (`set_input_suppressed` + `250 ms` post-TTS cooldown) supporting `--text` and `--voice [--wake|--no-wake]` CLI modes.
- **Next Up (Stage 3 — Resident LLM Brain):**
  - Hybrid local/cloud LLM reasoning backend replacing the `CONVERSATION` stub in `ReflexDispatcher`.
  - **Known Limitation:** `models/hey_victor.onnx` is sensitive to non-target conversational speech; a v3 retrain with harder negative phrases is deferred until after Stage 3.

---

## Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Backend Core** | Python 3.11 | Core orchestration, routing, automation, and engine logic |
| **Voice Input & Wake Word** | PortAudio (`sounddevice`), Silero VAD, Faster-Whisper, ONNX Runtime | 16 kHz capture, VAD segmentation, prompted local STT, and debounced offline `hey_victor.onnx` wake word |
| **Voice Output (TTS)** | Windows SAPI (`System.Speech`) | Zero-dependency spoken responses with half-duplex echo suppression |
| **Router & Reflexes** | Pure Python (`ast`, `ctypes.windll.user32`) | 4-route classifier, safe AST math, system reflexes, and Win32 window control |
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
  "version": "0.3.0-alpha",
  "phase": "2 - Router, Reflex Engine & Voiced Loop",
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
