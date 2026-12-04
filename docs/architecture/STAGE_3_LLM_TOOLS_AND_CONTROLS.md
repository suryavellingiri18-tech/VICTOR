# VICTOR — Stage 3: Hybrid LLM Brain, Tool Calling & Windows Controls

**Document ID:** ARCH-STAGE-3  
**Version:** `0.4.0-alpha`  
**Status:** Complete & Offline Verified (`core/llm/`, `core/reflex/system_reflex.py`, `core/reflex/window_control.py`, `core/reflex/math_eval.py`, `core/reflex/dispatcher.py`)

---

## 1. Overview & Architecture

Stage 3 replaces the Stage 2 `CONVERSATION` stub with a zero-dependency hybrid LLM reasoning engine, connects allowlisted LLM tool calling directly to VICTOR's deterministic reflexes, and upgrades Windows app launching, audio volume control, and window listing from placeholders to live Win32 execution — using **100% Python standard library** (`urllib.request`, `ctypes`, `subprocess`).

```text
Voice / Text Input
   └─► IntentRouter (REFLEX | CONVERSATION | AMBIGUOUS | ERROR)
          ├─► REFLEX ──────────► ReflexDispatcher (AST Math / Win32 Windows / CoreAudio + Apps)
          └─► CONVERSATION ────► HybridLLMBrain (Ollama /api/chat ─► Cloud /chat/completions)
                                       │
                                       ▼ (optional, max_tool_rounds=2)
                                 AllowlistedToolExecutor (excludes window.close)
```

---

## 2. Hybrid Resident LLM Brain (`core/llm/`)

### Zero-Dependency Provider Failover (`contracts.py`, `providers.py`, `brain.py`)
* **`OllamaLLM`:** Probes local host reachability (`socket.create_connection`, `ollama_connect_timeout_s = 0.8` s) before posting to `POST /api/chat`, failing over cleanly in `< 1 s` when local Ollama is offline.
* **`CloudOpenAILLM`:** Posts to any OpenAI-compatible `/chat/completions` endpoint configured via `.env` / environment variables (`VICTOR_CLOUD_API_KEY`, `VICTOR_CLOUD_BASE_URL`, `VICTOR_CLOUD_MODEL`). Works across Groq, OpenRouter, Gemini OpenAI-compat, and OmniRoute with zero extra SDKs. `LLMConfig.cloud_api_key` uses `field(repr=False)` and HTTP error messages never echo bearer secrets.
* **Bounded Rolling History:** `HybridLLMBrain` maintains an explicit `collections.deque(maxlen=max_history_turns * 2)` (`max_history_turns = 8` by default) and switches automatically between crisp 1–3 sentence voice system prompting (`voice_mode=True`) and fuller text prompting (`voice_mode=False`).

### Hardening From Live Stage 3A Testing
1. **UTF-8 BOM `.env` Loading:** Windows PowerShell `Set-Content` / `Out-File` UTF-8 encodings prepend `\ufeff` to the first line, corrupting the first environment variable key. `load_dotenv_file()` opens `.env` with `encoding="utf-8-sig"` and defaults `override=False` so existing shell variables take precedence.
2. **Cloudflare `User-Agent` Compliance:** Cloud providers fronted by Cloudflare (such as `api.groq.com`) reject Python's default `Python-urllib` `User-Agent` with HTTP `403`. `CloudOpenAILLM` explicitly sends `"User-Agent": "VICTOR/0.3.0"` and `"Accept": "application/json"`.

---

## 3. Allowlisted LLM Tool Calling (`core/llm/tools.py`, `core/reflex/dispatcher.py`)

When `ReflexDispatcher` handles a `CONVERSATION` turn with an active LLM, it supplies OpenAI/Ollama-compatible function schemas (`ALLOWLISTED_TOOL_SCHEMAS`) and delegates returned `tool_calls` to `AllowlistedToolExecutor`:

* **Allowlisted Tools (`ALLOWLISTED_TOOL_NAMES`):**
  * Read-only / compute: `get_time`, `get_date`, `get_system_status`, `evaluate_math`, `list_windows`
  * Safe desktop actions: `focus_window`, `minimize_window`, `maximize_window`, `restore_window`, `snap_window`, `open_app`, `adjust_volume` (`up`, `down`, or `set` `0–100`), `mute_audio`
* **Safety Boundaries:**
  * **Destructive Action Exclusion:** `window.close` / `close_window` is **strictly excluded** from autonomous LLM tool calling; unknown or unlisted tool names return structured rejection payloads (`"Tool '<name>' is not allowlisted."`).
  * **Bounded Loop:** `HybridLLMBrain.ask(..., max_tool_rounds=2)` caps tool-execution rounds at `2`, strips `tools` on the final synthesis turn, synthesizes fallback text from tool results if empty, and commits only clean `(user, assistant)` prose turns to rolling history.

---

## 4. Real Windows Controls & Live-Test UX Polish

### Real Windows System Actions (`core/reflex/system_reflex.py`)
* **Exact Core Audio Volume & Mute (`Win32CoreAudioEndpoint`):** Uses pure `ctypes` COM (`ole32` `CoCreateInstance` for `MMDeviceEnumerator` → `GetDefaultAudioEndpoint` → `IAudioEndpointVolume`) to call `SetMasterVolumeLevelScalar(level / 100.0)` and `SetMute` with zero `pycaw` or `comtypes` installs.
  * Routed phrases include `"set volume to 55%"`, `"turn up the volume to 55"`, `"volume up to 55"`, `"turn down the volume to 30"`, and `"volume 55"` (`0 <= level <= 100` clamped).
* **Relative Media-Key Volume:** `"volume up"` / `"volume down"` dispatch `ctypes.windll.user32.keybd_event` with `VK_VOLUME_UP` (`0xAF`) and `VK_VOLUME_DOWN` (`0xAE`); mute falls back to `VK_VOLUME_MUTE` (`0xAD`) if Core Audio endpoint activation fails.
* **Allowlisted App Launcher (`open_app`):** Strictly maps known names (`chrome`, `brave`, `vscode`, `notepad`, `calculator`, `terminal`, `powershell`, `explorer`, `settings`) via resolved executable paths + `subprocess.Popen(..., shell=False)` (using `["explorer.exe", "ms-settings:"]` for Settings) and rejects arbitrary application strings cleanly.
* **Test Isolation vs. Live Default:** `core/main.py` (`--text` and `--voice`) wires `Win32SystemActionBackend` via `create_default_system_backend()`, while unit tests run safely offline using `MockSystemActionBackend` and mocked `audio_endpoint`/`user32`/`Popen`.

### Window Control & Math Polish (`window_control.py`, `math_eval.py`)
* **Cloaked & Overlay Window Filtering:** `Win32WindowBackend.list_windows()` checks `DwmGetWindowAttribute` (`DWMWA_CLOAKED = 14`) via `dwmapi` and filters known system/overlay helpers (`Program Manager`, `Windows Input Experience`, `NVIDIA GeForce Overlay`, `Microsoft Text Input Application`).
* **Concise Spoken Confirmations:** `WindowControlHandler._short_title()` condenses long multi-segment titles (e.g., `"Snapped Google Chrome to the left."`) for crisp TTS output while preserving full titles in `ReflexResult.data["title"]` and `window.list`.
* **STT Double-Percent Math Fix:** `SafeMathEvaluator` / `normalize_math_expression()` treats trailing STT duplicate-percent artifacts (e.g., `"20% of 150%"` → `30`) safely without breaking modulo arithmetic (`"10 % 3"` → `1`).

---

## 5. Observed Verification & Honest Remaining Demerits

### Verified Behavior
* **Offline Unit & Integration Suite:** `.venv\Scripts\python.exe -m unittest discover -s tests -v` verifies all routing, AST math, Win32/Mock system & window backends (mocked OS APIs), voice pipeline echo suppression, SAPI Base64 IPC, BOM `.env` parsing, HTTP header formatting, and bounded allowlisted LLM tool-calling turns.
* **Pure-`ctypes` Core Audio COM Probe:** Verified live read access against Windows `MMDeviceEnumerator` / `IAudioEndpointVolume` returning `HRESULT=0` (`S_OK`) with zero external COM packages installed.
* **Live Stage 3 Fixes:** Confirmed root causes and fixes for PowerShell UTF-8 BOM `.env` keys (`utf-8-sig`), Cloudflare HTTP 403 rejection against Python default `User-Agent`, STT `"20% of 150%"` double-percent artifacts, and cloaked Windows UWP/overlay clutter in `window.list`.

### Known Limitations & Deferred Work (Honest Demerits)
1. **Wake-Word v3 Retrain Pending:** `models/hey_victor.onnx` still exhibits sensitivity to non-target conversational speech (`WakeWordConfig.consecutive_hits = 2` mitigates single-frame spikes, while full negative-sample retraining waits).
2. **STT GPU `cublas64_12.dll` Fallback:** Missing CUDA 12 `cublas64_12.dll` causes `FasterWhisperSTT` to fall back to CPU `int8` execution on affected machines instead of GPU `float16`.
3. **Robotic Windows SAPI TTS:** `WindowsSapiTTS` provides zero-dependency local speech today, but sounds mechanical compared to neural local TTS backends (Piper/Kokoro planned for later upgrade).

---

## 6. Stage 3C Hardening & Resilience Upgrades

1. **TTS Markdown & Code Sanitizer (`core/assistant.py`):** `sanitize_for_tts()` strips markdown headings, bullets, links, emphasis markers, and inline backticks, replacing fenced code blocks with `"I've printed the code in the terminal."` while preserving full formatted text in console output and `TurnMetrics`.
2. **Relative Numeric Volume & Volume Query (`system_reflex.py`, `classifier.py`, `tools.py`):** Added Core Audio `get_volume()` (`GetMasterVolumeLevelScalar`), routed `"what is my volume"` (`get`) and `"increase volume by 20"` / `"lower volume by 15%"` (`up`/`down` with clamped `delta`), and exposed both in `adjust_volume`.
3. **Spoken Number-Word Normalization (`classifier.py`):** Pure-Python `normalize_number_words()` converts English number words (`zero`–`thousand` scale, including hyphenated forms like `"fifty-five"`) in `normalize_utterance()` while guarding ambiguous pronouns/phrases (`"which one"`, `"the first one"`, `"someone"`).
4. **Pending Window Disambiguation (`dispatcher.py`, `window_control.py`, `classifier.py`):** Multi-match window commands emit numbered choices and arm a 30s TTL disambiguation state; replying `"1"`–`"9"` or `"first"`..`"ninth"` executes the pending action while preserving the confirmation gate on `window.close`.
5. **Reliable `AttachThreadInput` Window Focus (`window_control.py`):** `Win32WindowBackend.focus_window()` restores minimized windows and falls back to `AttachThreadInput` + `BringWindowToTop` + `SetFocus` (always detaching in `finally`) when Windows blocks `SetForegroundWindow`.
6. **Launch-Then-Snap Window Wait (`core/llm/tools.py`):** Multi-tool LLM turns that execute `open_app` followed by a window command poll briefly (`app_launch_wait_s=1.5` in `0.15s` steps) until the newly spawned window appears.
7. **Non-Fatal `Esc` TTS Stop Key & Concise Voice `max_tokens` (`main.py`, `llm/contracts.py`, `llm/brain.py`):** Pressing `Esc` in `--voice` mode stops active TTS playback without exiting VICTOR, and `voice_mode=True` uses `voice_max_tokens = 140` (`VICTOR_VOICE_MAX_TOKENS`).
8. **Audio Device Disconnect Recovery (`capture.py`, `segmenter.py`, `pipeline.py`):** Detects unexpected PortAudio stream termination/callback errors and runs a bounded asynchronous `VictorReconnectWorker` restart (`reconnect_backoff_s = 1.0`, `max_reconnect_attempts = 3`) off the audio threads with cancellation on `stop()`.
