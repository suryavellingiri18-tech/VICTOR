# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary user:** Daily personal desktop operator running VICTOR on a Windows laptop (RTX 3050 6GB GPU running local Ollama `llama3.2:3b`).
- **Secondary audience:** Open-source engineering reviewers and collaborators evaluating an honest, modular personal AI portfolio project on GitHub.

## Product Purpose

VICTOR is a modular, voice-first Windows personal AI assistant uniting low-latency deterministic desktop control, hybrid local/cloud AI reasoning, and a locked `100vh` Desktop HUD (`ui/hud/`, React + Vite + TypeScript backed by a localhost WebSocket bridge on `127.0.0.1:8765`).

For daily use, success means functioning primarily as an **ambient desktop companion**: keeping live host telemetry, assistant pipeline state, notifications, media deck controls, and a quick voice/text command capsule glanceable at zero scroll, while keeping workspace automation one utterance or click away.

## Positioning

Unlike cloud-only chat wrappers that incur round-trip latency for trivial system actions or fabricate dashboard stats, VICTOR routes deterministic commands (time, strict AST math, Core Audio volume/mute, media keys, window takeover, allowlisted app launches) locally in under 50 ms before falling back to local Ollama (`llama3.2:3b`) and optional OpenAI-compatible cloud failover, and renders strictly real host state and telemetry.

## Operating Context

- **Runtime topology:** Python 3.11 core (`core/main.py` in `--hud`, `--text --bridge`, or `--voice --bridge` modes) communicates bidirectionally over localhost WebSocket (`127.0.0.1:8765`) with the React + Vite HUD (`ui/hud/`).
- **Daily workflows:** Continuous passive monitoring of CPU, RAM, GPU/VRAM, battery/AC state, network status, volume, and assistant state (`IDLE`, `LISTENING`, `THINKING`, `SPEAKING`, `ERROR`, `OFFLINE`); ad-hoc spoken (`"Hey Victor"`) or typed (`Ask VICTOR...`) queries; host media transport; allowlisted app launching; and session audit via History/Logs/Tasks.
- **Hardware & model environment:** Local Windows host with Win32 Core Audio (`IAudioEndpointVolume`), `iphlpapi` network routing, `GlobalMemoryStatusEx` / `GetSystemTimes` / `GetSystemPowerStatus`, optional `nvidia-smi` telemetry, Faster-Whisper STT (`base.en`), Silero VAD v5 ONNX, Windows SAPI TTS, and local Ollama (`llama3.2:3b`).

## Capabilities and Constraints

- **Deterministic reflex engine & allowlisted tools:** Sub-50 ms routing for math, clock, system status, exact `0–100%` volume & mute, media transport (`prev`, `play_pause`, `next`), Win32 window control, and allowlisted app launching (`chrome`, `vscode`, `notepad`, `calculator`, `explorer`, `terminal`).
- **Safety & confirmation gates:** Destructive or security-sensitive actions (`window.close`, `Lock` workstation, future Power controls) must remain explicitly confirmation-gated; `Lock` requires UI confirmation plus `confirmed: true` on the backend.
- **Strict data integrity:** Display real host telemetry and live assistant state only—never fake, seeded, or demo numbers. Unavailable sensors (e.g., GPU without NVIDIA driver, desktop without battery, unconfigured weather city, or unbridged SQLite persistent memory) must surface honest `unavailable`/`unconfigured` states.
- **Rendering & dependency budget:** Keep total WebGL2 contexts at `<= 4` across the HUD and avoid adding heavy new npm dependencies. Python backend modules remain pure Python stdlib unless explicitly approved.
- **Future planned subsystems (not yet live):** Tauri native shell wrapper, MediaPipe webcam hand-gesture controls, SQLite long-term memory viewer, and wake-word/neural TTS upgrades remain on the roadmap and must not be misrepresented as already active in the UI.

## Brand Commitments

- **Two themes with zero layout shift:**
  - `OBSIDIAN` (master dark theme: `#08090B` canvas, `#111317` / `#16191F` graphite surfaces, `1px` subtle borders, silver/white ink)
  - `PORCELAIN` (derived light theme: `#F2F3F5` canvas, `#FFFFFF` tiles, `#16181D` ink)
- **Signal restraint:** Crimson (`#E11D48`) is reserved strictly for meaningful live states (active listening/recording, speaking, alert/error, confirmation danger state, active indicator) — never decorative neon clutter.
- **Locked brand mark:** The exact faceted VICTOR V emblem at `ui/hud/public/victor-logo.svg` must remain untouched.

## Evidence on Hand

- `ui/hud/public/victor-logo.svg`: Faceted metallic + crimson-bevel VICTOR V brand mark.
- `core/events/telemetry.py`, `core/events/ws_bridge.py`, `core/reflex/`: Working localhost WebSocket bridge (`127.0.0.1:8765`), real Win32 CPU/RAM/Battery/Network/Core Audio samplers, allowlisted app launcher, media keys, and confirmation-gated workstation lock.
- `ui/hud/src/`: Locked `100vh` 3-column bento React + TypeScript HUD (`DualClock`, `BatteryTile`, `ConnectivityTile`, `MediaTile`, `ParticleOrb`, `VolumeCapsule`, `CommandCapsule`, `NotificationsTile`, `WeatherTile`, `SystemTelemetryTile`, `QuickActionsDock`, `ArchiveStrip`) with `OBSIDIAN` / `PORCELAIN` switching.
- **Absences not to fabricate:** Live weather readings (until the user opts into a city), GPU telemetry when `nvidia-smi` is absent, battery charge on AC-only desktops, and persistent SQLite long-term memory records.

## Product Principles

1. **Ambient first, action when needed:** Keep the single-screen `100vh` viewport calm, scannable, and clutter-free during passive work, revealing tool details, transcripts, and drawers only on demand.
2. **Honesty over theater:** Every percentage, chart, connection badge, and status indicator reflects real OS/backend truth or explicitly states unavailability—zero synthetic demo filler.
3. **Deterministic speed before LLM latency:** Local reflexes handle direct machine commands in milliseconds without waiting on language model inference.
4. **Constrained safety & footprint:** High-impact OS controls always require explicit user confirmation, and the HUD stays lean in GPU contexts and dependencies on personal laptop hardware.

## Accessibility & Inclusion

- **Target baseline:** WCAG AA text/control contrast across both `OBSIDIAN` and `PORCELAIN` themes, full keyboard & `Escape` navigation (focusing command input, dismissing drawers/popovers, interrupting active TTS), and strict adherence to `prefers-reduced-motion`.
