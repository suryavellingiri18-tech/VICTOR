# VICTOR — Development Roadmap

This roadmap outlines the phased development trajectory for **VICTOR**, progressing incrementally from the initial baseline foundation to a full-featured, multimodal AI desktop assistant.

---

## Phase Overview

```
Phase 0: Foundation (Complete)
   │
Phase 1: Local Voice Engine & Wake Word (1.5D Input Complete; TTS Output Next)
   │
Stage 2: Reflexes, Safe AST Math, Window Control & 4-Route Router (Next)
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
Phase 8: Device & Mobile Ecosystem (Includes Multi-Device LiveKit Transport)
```

---

## Phase 0: Foundation Setup (Complete)
- [x] Clean directory layout and project scaffolding.
- [x] Comprehensive repository documentation (`README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `DECISIONS.md`).
- [x] Cross-platform, zero-dependency core health check module (`core/main.py`).
- [x] Standard library automated unit test suite (`tests/test_core.py`).
- [x] Safe configuration template without secrets (`config/config.example.json`).
- [x] Exhaustive `.gitignore` for Python, models, caches, and future frontend builds.

---

## Phase 1: Voice Pipeline (1.5D Input Complete; TTS Output Next)
- [x] Real-time 16 kHz mono PCM16 PortAudio capture (`core/audio/capture.py`).
- [x] Silero VAD v5 CPU ONNX engine and streaming `AudioSegmenter` with pre-speech ring buffer and hangover trimming (`core/audio/vad.py`, `segmenter.py`).
- [x] Integrate local Speech-to-Text (STT) engine (`FasterWhisperSTT` `base.en` CUDA FP16 / CPU INT8 fallback in `core/audio/stt.py`).
- [x] Asynchronous voice pipeline orchestrator (`VoicePipeline` in `core/audio/pipeline.py`).
- [x] Offline custom `"Hey Victor"` ONNX wake-word detection (`OnnxWakeWord` using `models/hey_victor.onnx`, single-reader frame router, and overlap-aware gating in `core/audio/wake.py`).
- [x] Runtime preflight verification (`scripts/voice_preflight.py`) and 51 passing unit tests across `tests/`.
- [ ] Integrate low-latency offline Text-to-Speech (TTS) output engine with barge-in / interruption handling.
- *(Note: Multi-device LiveKit Agents WebRTC transport is deferred to Phase 8.)*

---

## Stage 2: Reflexes, Safe AST Math, Window Control & 4-Route Router (Next)
- [ ] Build 4-Route Intent Router separating instant deterministic reflexes, safe math, OS/window control, and LLM reasoning.
- [ ] Safe AST-based mathematical expression evaluator (no raw `eval()`).
- [ ] Deterministic fast reflexes (time/date, battery/system status, audio/media keys).
- [ ] Windows window management & application control (launch, focus, minimize/maximize, close).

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
