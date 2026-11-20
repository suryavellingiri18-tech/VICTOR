# VICTOR — System Architecture

This document describes the architectural vision, modular data flows, and subsystem boundaries for **VICTOR**.

---

## 1. Architectural Philosophy

VICTOR is structured around three core principles:
1. **Modularity**: Components communicate through clean, decoupled interfaces to allow swapping voice engines, AI models, or UI shells without breaking business logic.
2. **Speed-First Hybrid Routing**: Queries are evaluated via a **fast deterministic path** before falling back to heavier AI inference. Deterministic system commands (e.g., volume adjustments, application launches) execute in milliseconds.
3. **Local-First & Privacy**: Sensitive data, memory, and baseline automations live locally in SQLite and on-device logic, querying cloud LLMs only when deep cognitive processing is explicitly required.

---

## 2. Architecture Overview Diagram

The following diagram illustrates the flow of input signals, routing mechanisms, execution layers, and output subsystems:

```mermaid
flowchart TD
    subgraph Inputs["1. Input Layer"]
        A1["Voice Audio (Microphone)"]
        A2["Text / Hotkeys"]
        A3["Visual / Camera / Screenshot"]
    end

    subgraph Routing["2. Intent Routing & Dispatch"]
        B1["Input Preprocessor & STT"]
        B2{"Intent Router"}
        B3["Deterministic Fast Path\n(Regex / Keyword / Rule-Based)"]
        B4["AI Reasoning Router\n(Fallback & Semantic Classification)"]
    end

    subgraph Execution["3. Core Execution Engine"]
        C1["Fast Actions Engine\n(Media, Volume, App Launch)"]
        C2["Multi-Model LLM Orchestrator\n(Local Ollama / Cloud Gemini)"]
        C3["Tool Dispatcher\n(OS Automation, Web Research, Math/Code)"]
    end

    subgraph StateAndMemory["4. Memory & Context"]
        D1[("SQLite Database\n(User Preferences, Short/Long Memory)")]
    end

    subgraph Outputs["5. Output & Feedback Layer"]
        E1["Voice Output & TTS Engine"]
        E2["Futuristic HUD (React / TypeScript / Tauri)"]
        E3["System / OS Actions"]
    end

    %% Input to routing
    A1 --> B1
    A2 --> B2
    A3 --> B4
    B1 --> B2

    %% Routing branches
    B2 -- "Deterministic Match" --> B3
    B2 -- "Complex / Ambiguous Query" --> B4

    %% Fast path execution
    B3 --> C1
    C1 --> E3
    C1 --> E2

    %% AI reasoning path
    B4 <--> D1
    B4 --> C2
    C2 <--> C3
    C3 --> E3

    %% Output delivery
    C2 --> E1
    C2 --> E2
    D1 -. Context Injection .-> C2
```

---

## 3. Subsystem Breakdown

### 3.1 Input Layer
- **Voice Audio**: Microphones stream audio to the speech recognition pipeline via LiveKit / WebRTC.
- **Text & Hotkeys**: Direct typed input from HUD or system-wide keyboard shortcuts for rapid task dispatch.
- **Vision & Gesture**: Desktop screen capture or camera feeds for visual comprehension and gesture-based interaction.
- *Status*: **Planned**

### 3.2 Intent Router & Fast Path
- **Deterministic Fast Path**: Scans input for exact syntax, hotword phrases, and regex matches (e.g., `"mute volume"`, `"open code"`, `"pause music"`). These bypass LLMs entirely, guaranteeing sub-millisecond execution.
- **AI Intent Router**: Ambiguous, conversational, or analytical requests are converted into structured intent schemas and routed to the reasoning engine.
- *Status*: **Planned**

### 3.3 AI Reasoning & Model Orchestrator
- **Multi-Model Fallback Routing**: Queries are first matched against lightweight local models (e.g., Llama/Mistral via Ollama). If computational capacity, reasoning complexity, or internet access demands it, the orchestrator escalates to high-tier cloud models (e.g., Gemini).
- **Task-Specific Prompts**: Handlers tailored for coding analysis, mathematical problem solving, and semester exam preparation.
- *Status*: **Planned**

### 3.4 Tool Dispatcher & Automation
- **Windows System Automation**: Interacts with the Windows OS via PowerShell, PyAutoGUI, and Windows API for window management, keystroke automation, and process management.
- **Web Research**: Headless browsing and API-based research pipelines for real-time information retrieval.
- *Status*: **Planned**

### 3.5 Memory & Context Store
- **SQLite Local Database**: Stores user profile configurations, past conversation context, study notes, and persistent entity memory.
- **Vector Embeddings (Future)**: Embedded vector store for semantic retrieval of technical documentation and notes.
- *Status*: **Planned**

### 3.6 Voice Output & HUD (Heads-Up Display)
- **Voice Synthesis**: Edge-TTS or Piper for low-latency neural speech generation.
- **Futuristic HUD**: Built with React, TypeScript, and packaged with Tauri. Provides real-time audio visualizers, telemetry dashboards, interactive task cards, and gesture overlays.
- *Status*: **Planned**

---

## 4. Current Implementation Status

| Component | Status | Details |
| :--- | :--- | :--- |
| **Project Foundation & Scaffolding** | **Implemented (Phase 0)** | Standard repo layout, configuration templates, baseline gitignore |
| **Core Status & Health Module** | **Implemented (Phase 0)** | Zero-dependency health check (`core.main:get_system_status`) |
| **Automated Test Harness** | **Implemented (Phase 0)** | Zero-dependency unit tests (`tests/test_core.py`) |
| **Voice Audio Pipeline** | *Planned (Phase 1)* | Realtime LiveKit Agents integration |
| **Deterministic Router & Fast Path** | *Planned (Phase 2)* | Pattern matching engine and local OS fast actions |
| **AI Model Routing** | *Planned (Phase 3)* | Local and cloud multi-LLM dispatcher |
| **Tool Dispatcher** | *Planned (Phase 4)* | OS control, automation scripts, and study tools |
| **Memory System** | *Planned (Phase 5)* | SQLite database and conversation context management |
| **HUD & Frontend Shell** | *Planned (Phase 6)* | React, TypeScript, and Tauri visual shell |
| **Gestures & Vision** | *Planned (Phase 7)* | MediaPipe and computer vision models |
| **Mobile & Network Ecosystem** | *Planned (Phase 8)* | Companion mobile app and IoT integrations |
