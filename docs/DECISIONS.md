# VICTOR — Architectural Decisions Records (ADRs)

This document records the foundational technology decisions, evaluation criteria, and trade-offs made for the **VICTOR** project.

---

## ADR-001: Backend Language — Python 3.11

- **Decision**: Adopt Python 3.11 as the primary backend language for VICTOR.
- **Context**: VICTOR requires tight integration with AI reasoning frameworks, speech processing pipelines, OS automation, and mathematical/scientific computing libraries.
- **Rationale**:
  - Python is the undisputed industry standard for AI, machine learning, and natural language tooling.
  - Python 3.11 introduces significant runtime speed improvements (10–60% faster execution via the Faster CPython initiative) compared to earlier versions.
  - Excellent asynchronous programming support (`asyncio`) essential for handling concurrent audio streams and network calls.
- **Trade-offs**: Higher memory consumption compared to compiled systems languages like Rust or C++, which is mitigated by offloading performance-critical shell tasks to Tauri.

---

## ADR-002: Realtime Voice Engine — LiveKit Agents (Planned)

- **Decision**: Standardize future voice interactions on the LiveKit Agents WebRTC framework.
- **Context**: Realtime conversational AI requires ultra-low latency, robust streaming, bidirectional audio, and voice interruption capabilities.
- **Rationale**:
  - LiveKit Agents provides an open-source, production-grade WebRTC infrastructure specifically engineered for voice AI agents.
  - Native support for streaming speech-to-text (STT), turn detection, and low-latency text-to-speech (TTS).
  - WebRTC handles packet loss and jitter significantly better than raw WebSockets or polling.
- **Trade-offs**: Introduces WebRTC configuration complexity, which will be isolated within a dedicated voice pipeline module.

---

## ADR-003: Frontend Interface — React & TypeScript (Planned)

- **Decision**: Use React with TypeScript for building the futuristic HUD and interactive desktop components.
- **Context**: VICTOR needs a responsive, animated, telemetry-rich HUD interface with customizable widgets.
- **Rationale**:
  - React's declarative component architecture and rich animation ecosystem (e.g., Framer Motion, Three.js/Canvas) make it ideal for rendering futuristic HUD visualizers.
  - TypeScript provides compile-time type safety, structured contracts between frontend and backend, and enhanced developer ergonomics.
- **Trade-offs**: Requires a Node-based compilation pipeline, deferred until Phase 6.

---

## ADR-004: Desktop Shell — Tauri (Planned)

- **Decision**: Adopt Tauri as the desktop container shell rather than Electron.
- **Context**: VICTOR requires a desktop window with system tray integration, transparency, global hotkey support, and minimal resource usage.
- **Rationale**:
  - Tauri utilizes native OS webview engines (WebView2 on Windows), resulting in bundle sizes of < 15MB versus Electron's > 100MB.
  - Extremely low idle RAM and CPU usage, preserving host resources for local AI inference and system responsiveness.
  - Secure-by-default architecture with fine-grained IPC permissions.
- **Trade-offs**: Requires the Rust toolchain for desktop packaging, isolated strictly to the frontend build phase.

---

## ADR-005: Local Data & Memory — SQLite

- **Decision**: Use SQLite for local storage, user configuration, session context, and long-term memory.
- **Context**: VICTOR needs a lightweight, local-first database to maintain user personalization, past interactions, and task history.
- **Rationale**:
  - Zero-configuration, serverless, and self-contained single-file storage.
  - Embedded natively in Python's standard library (`sqlite3`) with zero initial setup overhead.
  - Capable of handling relational data, full-text search (FTS5), and vector embeddings via extensions (e.g., `sqlite-vec`).
- **Trade-offs**: Not intended for high-concurrency multi-client distributed systems, which aligns perfectly with a personal, local-first assistant.

---

## ADR-006: Version Control — Git & GitHub

- **Decision**: Manage source code via Git with standard feature-branch conventions.
- **Context**: A structured, modular codebase requires robust revision control, issue tracking, and collaborative open-source workflows.
- **Rationale**:
  - Distributed version control allows experimental branch testing (e.g., trying different voice or vision engines) without risking the core runtime.
  - Seamless tracking of architectural evolution and documentation history.

---

## ADR-007: AI Orchestration — Local & Cloud Hybrid Routing

- **Decision**: Implement a hybrid, fallback-driven AI architecture combining on-device models with cloud providers.
- **Context**: Relying exclusively on cloud models incurs latency, API costs, and privacy exposure. Conversely, relying solely on local models limits reasoning capability on resource-constrained consumer hardware.
- **Rationale**:
  - **Local First**: Lightweight tasks, private queries, and deterministic automation run locally (e.g., via Ollama/vLLM) with zero data egress.
  - **Cloud Escalation**: Complex reasoning, coding challenges, and semester exam study synthesis escalate dynamically to high-parameter cloud models (e.g., Gemini).
  - **Graceful Degradation**: Offline connectivity automatically routes to local models without crashing the assistant.
- **Trade-offs**: Requires maintaining dual prompt adapters and dynamic schema validation across multiple model providers.
