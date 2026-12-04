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
Stage 3: Hybrid LLM Brain, Tool Calling & Windows Controls (Complete)
   │
Stage 4: Tauri/React HUD + MediaPipe Hand Gestures (Next)
   │
Phase 5: Memory & Context
   │
Phase 6: Expanded Automation & Research Workers
   │
Phase 7: Vision-Language Screen Intelligence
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

## Stage 3: Hybrid LLM Brain, Tool Calling & Windows Controls (Complete)
- [x] Zero-dependency `HybridLLMBrain` (`OllamaLLM` local `/api/chat` + `CloudOpenAILLM` `/chat/completions`) with ordered failover, secret masking, and bounded rolling history (`core/llm/`).
- [x] BOM-safe stdlib `.env` loader (`utf-8-sig`) and Cloudflare-friendly HTTP headers (`User-Agent`, `Accept`).
- [x] Allowlisted LLM function/tool calling (`ALLOWLISTED_TOOL_SCHEMAS`, `AllowlistedToolExecutor`, `max_tool_rounds=2`, destructive `window.close` excluded).
- [x] Real Windows desktop controls (`Win32SystemActionBackend`): allowlisted `open_app` (`shell=False`), media-key relative volume, and `ctypes` COM `IAudioEndpointVolume` exact `0–100%` volume & mute.
- [x] Live-test polish: `DWMWA_CLOAKED` & overlay window filtering, concise spoken window confirmations, and STT double-percent math handling (`"20% of 150%"`).

---

## Stage 4: Tauri/React HUD & MediaPipe Hand Gestures (Next)
- [ ] Initialize TypeScript + React frontend application inside a lightweight Tauri desktop shell.
- [ ] Cybernetic telemetry HUD widgets (CPU/RAM metrics, pipeline state, active LLM provider/latency, live transcript/response stream).
- [ ] WebSocket / local IPC bridge connecting the Tauri HUD with Python VICTOR core.
- [ ] MediaPipe real-time webcam hand tracking and gesture-to-reflex mapping (volume swipe, mute/pause fist, confirm/cancel).
- [ ] Optional wake-word `hey_victor.onnx` v3 retrain and upgraded local neural TTS (Piper/Kokoro) alongside CUDA cuBLAS setup.

---

## Phase 5: Memory & Personalization
- [ ] SQLite database schema initialization and migrations.
- [ ] Short-term rolling conversation buffer.
- [ ] Long-term relational memory (user preferences, project details, academic syllabi).
- [ ] Local vector embedding pipeline for semantic search across stored notes and documents.
- [ ] Privacy safeguards and memory pruning utilities.

---

## Phase 6: Expanded Automation & Research Workers
- [ ] Automated web research worker (search queries, content extraction, citation summarization).
- [ ] Python code execution sandbox for mathematical problem solving and scripting.
- [ ] Study assistant workflows (flashcard generator, concept explainer, semester exam planner).

---

## Phase 7: Vision-Language Screen Intelligence
- [ ] Desktop screen capture and OCR utility.
- [ ] Vision-language model integration for troubleshooting on-screen errors and diagrams.

---

## Phase 8: Device & Mobile Ecosystem
- [ ] Lightweight authenticated REST/WebSocket API for local network discovery.
- [ ] Mobile companion interface (React Native or Progressive Web App).
- [ ] Smart home and local IoT integration hooks.
- [ ] Cross-device notification sync and distributed voice node support.
