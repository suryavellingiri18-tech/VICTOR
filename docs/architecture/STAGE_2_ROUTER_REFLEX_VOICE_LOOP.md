# VICTOR — Stage 2: 4-Route Intent Router, Reflex Engine & Voiced Loop

**Document ID:** ARCH-STAGE-2  
**Status:** Complete & Offline Verified (`core/router/`, `core/reflex/`, `core/assistant.py`, `core/audio/tts.py`)

---

## 1. Overview & Data Flow

Stage 2 connects VICTOR's local audio input pipeline to deterministic command execution and spoken feedback in a zero-dependency local loop:

```text
MicrophoneCapture (16 kHz PCM16)
   └─► VoicePipeline (Half-Duplex Echo Guard + Optional OnnxWakeWord + SileroVAD + FasterWhisperSTT)
          └─► IntentRouter (REFLEX / CONVERSATION / AMBIGUOUS / ERROR)
                 └─► ReflexDispatcher (AST Math / System / Win32 Window Control)
                        └─► WindowsSapiTTS (System.Speech Base64 Worker + 250ms Cooldown)
```

---

## 2. 4-Route Classifier (`core/router/`)

`IntentRouter.classify(raw_text)` emits an immutable `RouteResult`:
* **`route: RouteType`** (`REFLEX`, `CONVERSATION`, `AMBIGUOUS`, `ERROR`)
* **`intent: str`**, **`args: dict`**, **`confidence: float`**, **`normalized_text: str`**, **`raw_text: str`**, **`error: str | None`**

### Normalization & Routing Priority
1. **Sanitization:** Strips optional wake prefix (`"hey victor"`, `"victor"`), leading/trailing conversational fillers (`"uh"`, `"um"`, `"please"`, `"can you"`), and trailing punctuation while preserving math operators/parentheses.
2. **`ERROR`:** Empty/punctuation-only text (`error.empty_input`) or code-injection tokens (`__import__`, `eval(`, `exec(`, `lambda`, `.__`) (`error.unsafe_expression`).
3. **Confirmations (`REFLEX`):** `"yes"`, `"confirm"`, `"do it"` (`confirm.yes`) and `"no"`, `"cancel"`, `"abort"` (`confirm.no`).
4. **Ambiguous (`AMBIGUOUS`):** Bare commands missing required targets (`"focus"`, `"snap left"`, `"minimize"`, `"calculate"`).
5. **Window Control & System Reflexes (`REFLEX`):** `window.list`, `window.focus`, `window.minimize`, `window.maximize`, `window.restore`, `window.snap`, `window.close`, `system.{time,date,status}`, `audio.{mute,volume}`, `app.open`.
6. **Math (`REFLEX`):** Symbolic arithmetic + spoken STT math (`plus`, `minus`, `times`, `multiplied by`, `divided by`, `square root of <x>`, `<x> percent of <y>`, `<x>% of <y>`).
7. **`CONVERSATION`:** Unmatched queries return the Stage 3 stub (`"AI conversation isn't connected yet. That arrives in Stage 3."`).

---

## 3. Safety Boundaries

### Strict AST Math (`core/reflex/math_eval.py`)
* Evaluates strictly via `ast.parse(expr, mode="eval")` — **never** `eval()`, `exec()`, or `compile()`.
* Whitelisted AST nodes only: `Expression`, `BinOp` (`+`, `-`, `*`, `/`, `//`, `%`, `**`), `UnaryOp` (`+`, `-`), `Constant` (`int`/`float` only; rejects `bool`/`str`/`None`), and direct-name `Call` (`sqrt`, `abs`, `round`, `floor`, `ceil`, `min`, `max`, `pow`; constants `pi`, `e`).
* **Resource Bounds:** `MAX_EXPR_LENGTH = 256`, `MAX_AST_NODES = 64`, `MAX_AST_DEPTH = 16`, `MAX_EXPONENT = 100`, `MAX_POWER_BASE = 1e6`, `MAX_RESULT_MAGNITUDE = 1e100`, `MAX_ROUND_DIGITS = 12`.

### Win32 Window Control (`core/reflex/window_control.py`)
* Abstracts OS calls behind `WindowBackend` (`Win32WindowBackend` via `ctypes.windll.user32`, `MockWindowBackend` for deterministic tests).
* Enumerates visible top-level titled windows (`window.list`), resolves unique matches (returning clarification on ambiguous multiple matches), and snaps using active monitor `rcWork` bounds (`MonitorFromWindow` + `GetMonitorInfoW`).
* **Destructive Close Gate:** `window.close` never terminates immediately. `ReflexDispatcher` holds a `30.0s` TTL pending confirmation (`requires_confirmation=True`) and sends `WM_CLOSE` (`PostMessageW`, never `TerminateProcess`) only after explicit `confirm.yes`. Any `"no"`, timeout, or unrelated command clears pending state.

---

## 4. Local TTS & Half-Duplex Echo Guard (`core/audio/tts.py`, `pipeline.py`, `segmenter.py`, `assistant.py`)

* **`WindowsSapiTTS`:** Runs a persistent PowerShell `System.Speech.Synthesis.SpeechSynthesizer` worker communicating via Base64-encoded UTF-8 `stdin` lines (`SPEAK <b64>` -> `DONE`), preventing shell quoting bugs, loading `System.Speech` once, and terminating cleanly on `stop()`/`close()`.
* **Half-Duplex Echo Guard:** Before `tts.speak()`, `VictorAssistant` sets `pipeline.set_input_suppressed(True)`, draining `MicrophoneCapture.queue` while discarding incoming frames (updating `telemetry.frames_suppressed_tts`) across both `--wake` (`VictorWakeFrameRouter`) and `--no-wake` (`AudioSegmenter._run_loop`) paths, then maintains suppression for `post_tts_cooldown_s = 0.25` s after speech finishes.
* **Deadlock-Free Shutdown:** `VictorAssistant.stop()` invokes `tts.stop()` *before* `pipeline.stop()` so active playback never blocks `VictorSTTWorker` teardown.

---

## 5. CLI Modes & Verification

```powershell
# Default health check
.venv\Scripts\python.exe -m core.main

# Interactive text mode (no microphone)
.venv\Scripts\python.exe -m core.main --text

# Live voiced assistant (direct VAD, no wake word)
.venv\Scripts\python.exe -m core.main --voice --no-wake

# Live voiced assistant (requires "Hey Victor" wake word, 2-hit debounce @ 0.50)
.venv\Scripts\python.exe -m core.main --voice --wake

# Run full offline test suite
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

* **Test Coverage:** `tests/test_router_and_reflex.py` (48 routing/math/window/CLI cases via `tests/routing_cases.json`) + `tests/test_voice_assistant.py` (SAPI Base64 IPC, end-to-end voiced reflex flow, `--wake`/`--no-wake` echo suppression, `--voice` CLI shutdown) + all existing Phase 0 / 1.5D tests (`test_core.py`, `test_audio_segmenter.py`, `test_audio_stt.py`, `test_audio_pipeline.py`, `test_wake_word.py`).
* **Known Limitations:**
  * `models/hey_victor.onnx` still exhibits occasional false triggers on conversational speech; `WakeWordConfig.consecutive_hits = 2` mitigates single-frame spikes, and a full v3 model retrain with harder negatives is deferred until after Stage 3.
  * `app.open`, `audio.mute`, and `audio.volume` use `PlaceholderSystemActionBackend` stubs until OS mixer/launcher integration.
