# VICTOR — Development Roadmap

This roadmap outlines the phased development trajectory for **VICTOR**, progressing incrementally from the initial baseline foundation to a full-featured, multimodal AI desktop assistant.

---

## Phase Overview

```
Phase 0: Foundation (Complete)
   │
Phase 1: Local Voice Engine & Wake Word (Complete)
   │
Stage 2: Router, Reflex Engine & Voiced Loop (Complete)
   │
Stage 3: Resident LLM Brain & Conversational Routing (Next)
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
- [x] Runtime preflight verification (`scripts/voice_preflight.py`) and offline regression suite.
- [x] Local Windows SAPI Text-to-Speech (`WindowsSapiTTS`) with half-duplex echo suppression (`core/audio/tts.py`, `pipeline.py`, `segmenter.py`).
- *(Note: Multi-device LiveKit Agents WebRTC transport is deferred to Phase 8.)*

---

## Stage 2: Router, Reflex Engine & Voiced Loop (Complete)
- [x] 4-Route Intent Classifier (`IntentRouter` -> `REFLEX`, `CONVERSATION`, `AMBIGUOUS`, `ERROR` in `core/router/`).
- [x] Strict AST-based mathematical evaluator (`SafeMathEvaluator`) supporting symbolic & spoken math + `% of` (`core/reflex/math_eval.py`).
- [x] Deterministic system reflexes (time, date, system status) and clean app/audio backend interfaces (`core/reflex/system_reflex.py`).
- [x] Windows window takeover & control (`window.list`, `focus`, `minimize`, `maximize`, `restore`, `snap`, confirmation-gated `close` in `core/reflex/window_control.py`).
- [x] Interactive `--text` and live `--voice [--wake|--no-wake]` assistant loops (`core/assistant.py`, `core/main.py`).

---

## Stage 3: Resident LLM Brain & Conversational Routing (Next)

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
