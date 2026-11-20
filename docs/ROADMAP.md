# VICTOR — Development Roadmap

This roadmap outlines the phased development trajectory for **VICTOR**, progressing incrementally from the initial baseline foundation to a full-featured, multimodal AI desktop assistant.

---

## Phase Overview

```
Phase 0: Foundation (Current)
   │
Phase 1: Voice Pipeline
   │
Phase 2: Fast Commands & Deterministic Router
   │
Phase 3: AI Model Routing & Reasoning
   │
Phase 4: Tool System & Automation
   │
Phase 5: Memory & Context
   │
Phase 6: Futuristic HUD (React + Tauri)
   │
Phase 7: Gestures & Vision
   │
Phase 8: Device & Mobile Ecosystem
```

---

## Phase 0: Foundation Setup (Current)
- [x] Clean directory layout and project scaffolding.
- [x] Comprehensive repository documentation (`README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `DECISIONS.md`).
- [x] Cross-platform, zero-dependency core health check module (`core/main.py`).
- [x] Standard library automated unit test suite (`tests/test_core.py`).
- [x] Safe configuration template without secrets (`config/config.example.json`).
- [x] Exhaustive `.gitignore` for Python, models, caches, and future frontend builds.

---

## Phase 1: Voice Pipeline
- [ ] Research and establish LiveKit Agents WebRTC pipeline.
- [ ] Integrate local Speech-to-Text (STT) engine (e.g., Whisper / Faster-Whisper).
- [ ] Integrate low-latency Text-to-Speech (TTS) engine (e.g., Edge-TTS or Piper).
- [ ] Wake-word detection mechanism for hands-free activation.
- [ ] Audio stream lifecycle management with barge-in / interruption handling.

---

## Phase 2: Fast Commands & Deterministic Router
- [ ] Develop deterministic pattern matching engine (Regex & rule-based).
- [ ] Sub-millisecond fast-path execution routing that bypasses LLMs.
- [ ] Windows audio & media control integration (mute, volume up/down, play/pause).
- [ ] Quick application launcher (browser, terminal, editor, calculator).
- [ ] System status queries (battery, CPU, memory, current time).

---

## Phase 3: AI Model Routing & Reasoning
- [ ] Design unified LLM abstraction interface.
- [ ] Local model integration (Ollama / vLLM / llama.cpp).
- [ ] Cloud model integration (Google Gemini / Anthropic Claude / OpenAI GPT).
- [ ] Dynamic fallback routing (Local -> Cloud -> Cached error response).
- [ ] Contextual prompt engineering for academic study, math problem solving, and coding.

---

## Phase 4: Tool System & Automation
- [ ] Tool registry and execution sandbox.
- [ ] Windows desktop automation (PowerShell wrappers, window positioning, keystroke generation).
- [ ] Automated web research worker (search queries, content extraction, citation summarization).
- [ ] Python code execution sandbox for mathematical problem solving and scripting.
- [ ] Study assistant workflows (flashcard generator, concept explainer, semester exam planner).

---

## Phase 5: Memory & Personalization
- [ ] SQLite database schema initialization and migrations.
- [ ] Short-term rolling conversation buffer.
- [ ] Long-term relational memory (user preferences, project details, academic syllabi).
- [ ] Local vector embedding pipeline for semantic search across stored notes and documents.
- [ ] Privacy safeguards and memory pruning utilities.

---

## Phase 6: Futuristic HUD
- [ ] Initialize TypeScript + React frontend application.
- [ ] Package desktop client with Tauri shell for low-overhead performance.
- [ ] Real-time audio waveform and visualizer components.
- [ ] Cybernetic telemetry HUD widgets (CPU/RAM metrics, active model status, response latency).
- [ ] WebSocket / IPC communication bridge connecting Tauri UI with Python core.

---

## Phase 7: Gestures & Vision
- [ ] MediaPipe integration for real-time webcam hand tracking and gesture recognition.
- [ ] Gesture-based command mapping (e.g., swipe for volume, fist to pause/mute).
- [ ] Desktop screen capture and OCR utility.
- [ ] Vision-language model integration for troubleshooting on-screen errors and diagrams.

---

## Phase 8: Device & Mobile Ecosystem
- [ ] Lightweight authenticated REST/WebSocket API for local network discovery.
- [ ] Mobile companion interface (React Native or Progressive Web App).
- [ ] Smart home and local IoT integration hooks.
- [ ] Cross-device notification sync and distributed voice node support.
