# VICTOR — Personal AI Assistant

> **Status**: Early Development (Phase 0: Foundation Scaffolding)

VICTOR is an open-source, modular personal AI assistant inspired by JARVIS. Designed to run on personal hardware with seamless cloud capability, VICTOR coordinates real-time voice, deterministic low-latency commands, hybrid AI reasoning, desktop automation, and a futuristic visual interface.

---

## Vision

VICTOR aims to be an everyday autonomous intelligence companion that bridges low-latency operating system control with high-level cognitive reasoning:
- **Instant Local Control**: Fast-path deterministic commands execute with sub-millisecond latency without calling external APIs.
- **Cognitive Depth**: Multi-model reasoning leverages local privacy-focused LLMs and high-capacity cloud models dynamically.
- **Realtime Interaction**: Low-latency voice interaction and an expressive, customizable futuristic Heads-Up Display (HUD).
- **Personalization & Context**: Local-first memory across sessions for coding, academic studies, mathematical workflows, and daily productivity.

---

## Planned Features

- **Fast Voice Interaction**: LiveKit-based realtime audio pipeline with accurate speech-to-text (STT) and expressive text-to-speech (TTS).
- **Intelligent Intent Routing**: Deterministic regex/pattern matching for instant actions, falling back to LLM-driven intent classification.
- **Hybrid AI Model Routing**: Seamless multi-model routing between local models (Ollama/vLLM) and cloud LLMs (Gemini, Claude, GPT) with automated fallbacks.
- **Memory & Personalization**: SQLite-backed local relational and vector memory for long-term recall and personalized preferences.
- **Windows System Automation**: Automated window management, application launching, volume/media controls, and keyboard/mouse automation.
- **Developer & Academic Assistant**: Dedicated capabilities for programming assistance, semester exam preparation, study schedules, and mathematical problem solving.
- **Web Research & Execution**: Structured browsing, web scraping, and multi-step research synthesis.
- **Futuristic HUD**: Custom desktop UI featuring animated audio visualizers, status telemetries, and dark cybernetic aesthetics.
- **Hand Gesture & Vision Recognition**: MediaPipe gesture tracking and desktop screenshot comprehension.
- **Multi-Platform Desktop Shell**: Tauri container powered by React and TypeScript for lightweight, secure native performance.
- **Ecosystem Integration**: Future extensibility into mobile companions, local network nodes, and IoT devices.

---

## Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Backend Core** | Python 3.11 | Core orchestration, routing, automation, and engine logic |
| **Voice Agents** | LiveKit Agents *(Planned)* | Real-time WebRTC audio streaming, STT/TTS pipeline |
| **Frontend HUD** | React + TypeScript *(Planned)* | Futuristic visual dashboard and telemetry interface |
| **Desktop Shell** | Tauri *(Planned)* | Lightweight, secure desktop container |
| **Storage & Memory**| SQLite *(Planned)* | Local-first relational and vector context storage |
| **Version Control** | Git & GitHub | Distributed version control and modular collaboration |

---

## Development Setup

### Prerequisites
- **Python**: Version 3.11.x installed and accessible via `python` or `py -3.11`.
- **Git**: Initialized in the workspace repository.

### Initial Verification
VICTOR currently requires **no external Python dependencies** in Phase 0. You can run the foundation checks using standard library tools.

1. Verify Python version:
   ```powershell
   python --version
   # Expected: Python 3.11.x
   ```

2. Inspect sample configuration:
   A template configuration is provided at [config/config.example.json](file:///C:/Users/SURYA/Documents/VICTOR/config/config.example.json).

---

## Running the Initial Core

Execute the core health check directly from the project root:

```powershell
python -m core.main
```

Expected output:
```text
==================================================
 VICTOR System Status Check 
==================================================
{
  "app_name": "VICTOR",
  "version": "0.1.0-alpha",
  "phase": "0 - Foundation",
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

---

## Running Tests

Run the test suite using Python's built-in `unittest` framework:

```powershell
python -m unittest discover -s tests
```

---

## Documentation

- [docs/ARCHITECTURE.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/ARCHITECTURE.md) — System architecture, pipeline design, and component breakdown.
- [docs/ROADMAP.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/ROADMAP.md) — Phase-by-phase implementation plan from foundation to full ecosystem.
- [docs/DECISIONS.md](file:///C:/Users/SURYA/Documents/VICTOR/docs/DECISIONS.md) — Architectural Decision Records (ADRs) explaining core technology choices.
