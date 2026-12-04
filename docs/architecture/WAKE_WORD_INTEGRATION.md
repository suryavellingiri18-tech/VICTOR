# VICTOR — Offline "Hey Victor" Wake-Word Integration

**Document ID:** ARCH-VOICE-1.5D  
**Status:** Implemented in `core/audio/` (Offline Verified; Live Microphone Pending User Run)

---

## 1. Overview & Architecture

`core/audio/wake.py` implements an offline, CPU-only ONNX Runtime wake-word detector (`OnnxWakeWord`) matching openWakeWord's acoustic preprocessing pipeline:

1. **Frame Assembly (`AudioFrameAssembler`):** Converts incoming `512`-sample (`32 ms`) mono `16 kHz` `int16` capture chunks into contiguous `1280`-sample (`80 ms`) blocks with zero sample loss, duplication, or reordering.
2. **Mel-Spectrogram (`melspectrogram.onnx`):** Casts `int16` audio (plus `480`-sample lookback context) directly to `float32` without `/ 32768.0` normalization, runs `melspectrogram.onnx`, and applies `spec / 10.0 + 2.0`.
3. **Speech Embeddings (`embedding_model.onnx`):** Extracts trailing `76`-frame mel windows shaped `[1, 76, 32, 1]` (`float32`) and produces `96`-dim speech embeddings.
4. **Wake Classifier (`hey_victor.onnx`):** Feeds the rolling `16`-frame embedding buffer shaped `[1, 16, 96]` (`float32`) to `hey_victor.onnx` (`onnx::Flatten_0` -> `39`). The first `5` scored `1280`-sample blocks are suppressed (`0.0`) to eliminate startup buffer transients.

### Single-Reader Frame Routing (`VoicePipeline`)
When `WakeWordConfig.enabled=True`, `VoicePipeline` does **not** spawn `AudioSegmenter._worker_thread`. Instead, a single dedicated `VictorWakeFrameRouter` thread reads `MicrophoneCapture.queue` in FIFO order and delivers every `512`-sample frame to both `wake_detector.process_chunk(frame)` and `segmenter.process_frame(frame)`:
- **No competing readers** on `capture.queue`.
- **Same-utterance command preservation:** Because `AudioSegmenter` receives every frame continuously, saying *"Hey Victor, open browser"* in one utterance preserves both the pre-trigger and post-trigger command audio.
- **Single-command activation & cooldown:** Upon trigger (`score >= threshold`), `VoicePipeline` opens an activation window (`activation_timeout_s = 5.0` s) for one finalized `AudioSegment`, then returns to wake listening with `cooldown_s = 1.5` s.
- **Lag telemetry:** If `capture.queue` reaches `>= 80%` capacity, `VictorWakeFrameRouter` logs a warning and increments `telemetry.frame_dispatcher_lag_warnings`.
- **Clean resets:** `stop()` and `restart()` reset rolling audio, mel, embedding, activation, timeout, and cooldown state.

---

## 2. Configuration (`WakeWordConfig`)

Defined in `core/audio/contracts.py` and attached to `VoicePipelineConfig.wake` (**disabled by default**):

| Field | Default | Description |
| :--- | :--- | :--- |
| `enabled` | `False` | Enables wake-word gating on `VoicePipeline`. |
| `model_path` | `""` | Path to `hey_victor.onnx` (auto-checks `models/hey_victor.onnx`). |
| `melspec_model_path` | `""` | Path to `melspectrogram.onnx` (auto-checks `models/` and `scratch/wake_prototype/models/`). |
| `embedding_model_path` | `""` | Path to `embedding_model.onnx` (auto-checks `models/` and `scratch/wake_prototype/models/`). |
| `threshold` | `0.50` | Activation confidence threshold `[0.0, 1.0]`. |
| `cooldown_s` | `1.50` | Post-command cooldown before re-triggering. |
| `activation_timeout_s` | `5.00` | Seconds before an unused wake activation expires. |
| `warmup_frames` | `5` | Number of initial `1280`-sample blocks suppressed at startup/reset. |

---

## 3. Required Model Assets (`models/`)

| File | Size | SHA-256 |
| :--- | :--- | :--- |
| `models/hey_victor.onnx` | 859,394 B | `2acb4403afb785dc5cddd30ddb48fedd987847918dba0224d793ff8e6958998d` |
| `models/melspectrogram.onnx` | 1,087,958 B | `ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f` |
| `models/embedding_model.onnx` | 1,326,578 B | `70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f` |

---

## 4. Running Offline Verification

```powershell
# Run full unit & integration test suite (wake, segmenter, pipeline, core)
scratch\wake_prototype\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Run wake + STT tests in the Faster-Whisper environment
scratch\stt_benchmark\.venv\Scripts\python.exe -m unittest tests/test_wake_word.py tests/test_audio_stt.py -v
```

---

## 5. Runtime Environment Setup, Preflight & Manual Live-Microphone Test

No single existing virtual environment in the repository contains all four runtime packages (`numpy`, `onnxruntime`, `sounddevice`, `faster-whisper`). Verified versions are pinned in `requirements-voice.txt`.

### Step 1: Install Verified Runtime Dependencies (User Action)
```powershell
.venv\Scripts\python.exe -m pip install -r requirements-voice.txt
```

### Step 2: Run Non-Intrusive Preflight Check
Verifies all package imports and required ONNX / Faster-Whisper model assets without opening the microphone:
```powershell
.venv\Scripts\python.exe scripts\voice_preflight.py
```

### Step 3: Manual Live-Microphone Test (After Preflight Passes)
```powershell
@'
import time
from core.audio import VoicePipeline, VoicePipelineConfig, WakeWordConfig

config = VoicePipelineConfig(
    wake=WakeWordConfig(
        enabled=True,
        model_path="models/hey_victor.onnx",
        melspec_model_path="models/melspectrogram.onnx",
        embedding_model_path="models/embedding_model.onnx",
        threshold=0.50,
    )
)

pipeline = VoicePipeline(
    config=config,
    on_wake=lambda ev: print(f"[WAKE] score={ev.score:.3f}"),
    on_transcript=lambda res: print(f"[STT] {res.cleaned_text}"),
)

try:
    pipeline.start()
    print("Listening for 'Hey Victor'. Press Ctrl+C to stop.")
    while True:
        time.sleep(0.2)
except KeyboardInterrupt:
    print("Stopping microphone test...")
finally:
    pipeline.close()
'@ | .venv\Scripts\python.exe -
```
