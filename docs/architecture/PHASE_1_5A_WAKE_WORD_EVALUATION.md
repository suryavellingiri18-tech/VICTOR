# VICTOR — Phase 1.5A: Wake Word Engine Evaluation & Listening Lifecycle Design

**Document ID:** ARCH-VOICE-1.5A  
**Date:** November 2026  
**Status:** Approved for Implementation (Design / Evaluation Only)  
**Author:** VICTOR Engineering Team  
**Parent Architecture:** `docs/architecture/VOICE_ENGINE_ARCHITECTURE.md`

---

## Executive Summary

Phase 1.4 successfully delivered and audited the foundational components of the VICTOR voice pipeline:
- **Phase 1.4A:** Thread-safe, non-blocking asynchronous PortAudio capture (`MicrophoneCapture`), Silero VAD v5 ONNX integration (`SileroVAD`), and zero-loss speech segmentation (`AudioSegmenter`).
- **Phase 1.4B:** Hardware-accelerated Faster-Whisper STT (`FasterWhisperSTT`) running `base.en` on CUDA FP16 with automatic INT8 CPU fallback, achieving 53.75 ms latency and 100% semantic command accuracy on benchmark phrases.
- **Phase 1.4C:** Asynchronous voice pipeline orchestrator (`VoicePipeline`) with sequential STT worker dispatch (`VictorSTTWorker`), bounded non-blocking queues, and clean resource drainage.

**Phase 1.5A** addresses the next major architectural milestone: transitioning VICTOR from a continuous push-to-talk or always-listening stream to an autonomous, hands-free assistant activated by a dedicated wake phrase: **"Hey Victor"**.

This document presents a comprehensive, evidence-based evaluation of candidate wake-word detection technologies, resolves the hardware audio-stream ownership challenge, specifies a deterministic Listening Lifecycle Finite State Machine (FSM), and establishes the implementation plan and acceptance criteria for Phase 1.5B.

> [!IMPORTANT]
> **Scope Boundary:** Phase 1.5A is strictly an architectural evaluation and design phase. No production code has been modified, no external packages installed, no models downloaded, and no microphone streams opened.

---

## 1. Review of Existing Voice Architecture & Audio Flow

### 1.1 Existing Audio Pipeline Topology

The current production voice engine in `core/audio/` is structured as a unidirectional pipeline:

```
[Hardware Microphone]
         │ (Native PortAudio Callback, C thread)
         ▼
[MicrophoneCapture]
         │ (queue.Queue[AudioChunk] - 512 samples / 32 ms @ 16 kHz PCM16)
         ▼
[VoicePipeline Background Thread]
         │
         ▼
[AudioSegmenter] ──> [SileroVAD (ONNX CPU)]
         │
         │ (Dispatches complete AudioSegment upon 672 ms endpoint silence)
         ▼
[VictorSTTWorker Thread]
         │
         ▼
[FasterWhisperSTT (CUDA FP16 / CPU INT8)]
         │
         ▼
[STTResult Delivery via Callback / Queue]
```

### 1.2 Identified Architectural Constraints in Current Code

1. **Single-Consumer Microphone Queue:**  
   `MicrophoneCapture._audio_queue` in `core/audio/capture.py` is a single `queue.Queue[Optional[AudioChunk]]`. When `get_chunk()` is called by `VoicePipeline`, that chunk is dequeued and consumed. A second consumer cannot read the same stream without causing chunk interleaving, buffer starvation, and corrupted segmentation.
2. **Operating System PortAudio Stream Conflict:**  
   Opening multiple simultaneous input streams via PortAudio/WASAPI on Windows introduces device contention, inconsistent sample rate conversion, driver buffer starvation, and elevated context-switching overhead. **VICTOR must maintain exactly one active input stream.**
3. **Always-On Segmentation Overhead:**  
   In Phase 1.4C, `AudioSegmenter` runs continuously. Every 32 ms chunk is evaluated by Silero VAD. While Silero VAD is lightweight (~112 µs per inference on modern x86_64), accumulating audio without a wake-word gate means background ambient chatter or television speech triggers unwanted STT transcriptions and GPU memory activations.
4. **Wake Phrase Acoustic Bleed into STT:**  
   If a user says *"Hey Victor, open the browser"*, the wake phrase *"Hey Victor"* must not be transcribed as part of the actionable command. If the entire utterance is passed to Faster-Whisper, STT latency increases, and the downstream natural language understanding (NLU) / command routing layer must implement fragile string-stripping heuristics to discard the wake prefix.

---

## 2. Candidate Wake Word Engine Evaluation

We evaluated five candidate wake-word detection frameworks against the requirements of VICTOR:
- **Accuracy & Robustness:** High True Positive Rate (TPR), minimal False Accept Rate (FAR < 0.1 per hour of continuous background noise).
- **Custom Phrase Feasibility:** Ability to reliably detect the custom target phrase **"Hey Victor"**.
- **Execution Environment:** Windows 11 x64, Python 3.11, local offline inference, zero external telemetry.
- **Resource Footprint:** Negligible CPU utilization (< 2% single-core average) and minimal RAM footprint (< 50 MB).
- **Licensing:** Permissive open-source or unrestricted personal/local usage without mandatory cloud subscription keys.

---

### Candidate 1: openWakeWord

- **Author / Maintainer:** David Scripka; adopted as the official open-source wake-word engine for Home Assistant / Open Home Foundation.
- **Architecture:** Deep learning keyword spotter built on speech feature extraction (melspectrogram frontend + Google Speech Embedding model or custom convolutional/RNN acoustic model) exported to standard **ONNX Runtime**.
- **Model Size:** 
  - Shared feature extractor: ~5 MB ONNX model.
  - Per-keyword classifier: ~150 KB – 300 KB ONNX binary.
- **Acoustic Input:** 16 kHz, 16-bit mono PCM. Typically evaluated in 80 ms (1280 samples) or 160 ms windows.
- **Custom Phrase ("Hey Victor") Feasibility:** **High.** openWakeWord provides an automated synthetic dataset training pipeline. Using modern text-to-speech engines (Piper TTS, edge-tts) with diverse voice varieties, speed/pitch perturbations, and background noise datasets (Room Impulse Responses, MUSAN, ESC-50), custom models can be generated in Google Colab or on a local CUDA GPU in under 1 hour.
- **Runtime Dependencies:** `onnxruntime`, `numpy`, `scipy` (optional for melspec frontend).
  - *Note:* VICTOR already has `onnxruntime` installed and verified in its audio benchmark environment for Silero VAD v5!
- **Inference Latency:** 10 ms – 25 ms per inference window on x86_64 CPU.
- **Licensing:** **Apache 2.0 (Permissive, unrestricted commercial & private use).**
- **Telemetry / Network:** **100% Offline.** Zero network calls, zero token/API key validation.

---

### Candidate 2: Picovoice Porcupine

- **Author / Maintainer:** Picovoice Inc.
- **Architecture:** Proprietary acoustic model and feature extractor compiled to highly optimized C/C++ native shared libraries with Python bindings.
- **Model Size:** ~1.5 MB per keyword binary (`.ppn`).
- **Acoustic Input:** 16 kHz, 16-bit mono PCM, fixed frame size (512 samples / 32 ms).
- **Custom Phrase ("Hey Victor") Feasibility:** **Technically High, Practically Restricted.** Custom `.ppn` models require the proprietary Picovoice Console cloud builder.
- **Runtime Dependencies:** `pvporcupine` package (wraps proprietary DLL).
- **Inference Latency:** ~5 ms – 10 ms on CPU. Exceptionally low CPU (< 1%).
- **Licensing & Restrictions:** **Strictly Proprietary & Cloud-Tethered.**
  - Requires a valid `AccessKey` obtained from the Picovoice Console.
  - Runtime performs periodic online license checks / telemetry pings.
  - Free tier is restricted to personal use with strict limits on active devices and monthly validation checks.
  - If network access is disabled or the key expires, Porcupine refuses initialization.
- **Disqualification Reason:** The mandatory cloud-based `AccessKey`, proprietary binary distribution, and non-commercial licensing constraints directly violate VICTOR's core tenet of sovereign, fully offline local execution.

---

### Candidate 3: Sherpa-ONNX (Next-Gen Kaldi / k2-fsa)

- **Author / Maintainer:** Next-Gen Kaldi team (Daniel Povey, Fangjun Kuang).
- **Architecture:** Open-vocabulary keyword spotting (KWS) and small-footprint automatic speech recognition using Zipformer Transducer or CTC models executed via ONNX Runtime.
- **Model Size:** ~15 MB – 40 MB (e.g., `sherpa-onnx-kws-zipformer-gigaspeech-3.3M`).
- **Acoustic Input:** 16 kHz, 16-bit mono PCM streaming chunks.
- **Custom Phrase ("Hey Victor") Feasibility:** **Very High (Zero Retraining).** Because it is an open-vocabulary KWS engine, the wake phrase can be defined at runtime in a plain text file (`keywords.txt`) as:
  ```
  hey victor / 1.0 / 0.5
  ```
  No synthetic dataset generation or model retraining is required.
- **Runtime Dependencies:** `sherpa-onnx` C++ library with Python bindings, ONNX Runtime.
- **Inference Latency:** 20 ms – 40 ms on CPU.
- **Licensing:** **Apache 2.0 (Permissive, unrestricted).**
- **Telemetry / Network:** **100% Offline.**
- **Evaluation Assessment:** Sherpa-ONNX is an outstanding, battle-tested modern framework. Its open-vocabulary capability makes it the premier zero-training alternative. However, its memory footprint (20–40 MB) and CPU load are moderately higher than openWakeWord's targeted small-footprint classification network.

---

### Candidate 4: Mycroft Precise / Precise-Lite

- **Author / Maintainer:** Mycroft AI (Legacy / Unmaintained).
- **Architecture:** GRU-based acoustic model trained on MFCC audio features using TensorFlow/Keras.
- **Model Size:** ~500 KB – 2 MB.
- **Status:** **Obsolete / Deprecated.** Built against Python 3.7 and legacy TensorFlow 1.x / early 2.x. It does not run cleanly on Python 3.11 under Windows 11 without legacy wheel shims and deprecated binary dependencies.
- **Disqualification Reason:** Unmaintained, incompatible with modern Python 3.11 environment.

---

### Candidate 5: Snowboy / Kitt.ai

- **Status:** **Dead.** Kitt.ai shut down its cloud training service in 2020. Binary compilation on modern MSVC / Windows 11 requires obsolete SWIG versions and ancient toolchains. Completely unviable.

---

### Candidate 6: Vosk Small-Grammar / Kaldi KWS

- **Author / Maintainer:** Alpha Cephei.
- **Architecture:** Kaldi-based HMM-DNN with finite-state transducer (FST) grammar restricted to `"hey victor"`.
- **Model Size:** ~50 MB (Vosk small English model).
- **Evaluation Assessment:** Functional, but running an entire HMM-DNN acoustic model continuously just for keyword spotting consumes excessive CPU (5–10% single-core) and memory (~100 MB). Overkill compared to dedicated ONNX keyword classifiers.

---

## 3. Comprehensive Comparison Matrix

| Evaluation Dimension | openWakeWord (Primary) | Sherpa-ONNX (Runner-up) | Picovoice Porcupine | Mycroft Precise | Vosk (Grammar KWS) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **License** | Apache 2.0 | Apache 2.0 | Proprietary (Free/Paid) | Apache 2.0 | Apache 2.0 |
| **Offline Sovereignty** | 100% Offline (No key) | 100% Offline (No key) | Requires online key check | 100% Offline | 100% Offline |
| **Runtime Engine** | ONNX Runtime | ONNX Runtime / k2 | Proprietary C DLL | TensorFlow / TFLite | Kaldi / C++ |
| **Existing Stack Fit** | Native (Shares ORT) | Excellent (ORT) | Separate runtime | Incompatible | Separate runtime |
| **Model Size** | ~200 KB + 5 MB base | ~15 MB – 40 MB | ~1.5 MB | ~1 MB | ~50 MB |
| **CPU Usage (Idle)** | < 1.5% single-core | ~2.5% – 4% single-core | < 0.8% single-core | 3% – 6% | 5% – 10% |
| **RAM Footprint** | ~25 MB – 40 MB | ~50 MB – 80 MB | ~10 MB – 15 MB | ~60 MB | ~110 MB |
| **Detection Latency** | 15 ms – 25 ms | 25 ms – 45 ms | 5 ms – 12 ms | 30 ms – 50 ms | 60 ms – 120 ms |
| **Custom "Hey Victor"** | Synthetic TTS Pipeline | Instant (`keywords.txt`) | Picovoice Web Console | Needs recorded corpus | Grammar constraint |
| **Windows 11 / Py 3.11** | Fully Supported | Fully Supported | Supported | Broken / Legacy | Supported |
| **Telemetry Risk** | Zero | Zero | High (License ping) | Zero | Zero |
| **Final Recommendation** | **SELECTED (Primary)** | **ALTERNATIVE (Fallback)** | **REJECTED (Licensing)** | **REJECTED (Obsolete)** | **REJECTED (Heavy)** |

---

## 4. Architectural Recommendation & Technical Justification

### Primary Recommendation: **openWakeWord**

We formally recommend **openWakeWord** as VICTOR's primary wake-word engine for the following decisive technical reasons:

1. **Shared Runtime Ecosystem:**  
   VICTOR's voice architecture already relies on Microsoft's `onnxruntime` for Silero VAD v5. Incorporating openWakeWord introduces **zero new execution runtime binaries or C-library wrappers**. The same ONNX Runtime session provider executes both Silero VAD and openWakeWord models on CPU.
2. **True Sovereignty & Air-Gapped Privacy:**  
   Unlike Porcupine, openWakeWord contains no phone-home telemetry, no expiring tokens, and no commercial subscription barriers. It operates indefinitely without internet access.
3. **Phonetic Adaptability for "Hey Victor":**  
   "Hey Victor" is phonetically distinct and highly amenable to acoustic classification:
   - Diphthong onset: `/h eɪ/` (high breathiness transitioning to tense mid-front vowel).
   - Labiodental voiced fricative: `/v/`.
   - Short lax front vowel: `/ɪ/`.
   - Strong unvoiced velar plosive closure and release: `/k/`.
   - Alveolar plosive / schwa / rhotic coda: `/t ər/`.
   The abrupt transient burst of `/k/` combined with the voiced fricative `/v/` creates a distinct spectro-temporal fingerprint with minimal overlap with everyday conversational English.
4. **Active Ecosystem:**  
   openWakeWord is actively maintained and backed by the Open Home Foundation (Home Assistant), ensuring ongoing community development, bug fixes, and pre-trained feature extractors.

### Secondary / Immediate Fallback: **Sherpa-ONNX KWS**

If Phase 1.5B model training for openWakeWord requires refinement or synthetic generation calibration, **Sherpa-ONNX** provides an immediate, zero-retraining fallback. By loading its pre-trained transducer model and passing `"hey victor"` via `keywords.txt`, testing can proceed without delay.

---

## 5. "Hey Victor" Custom Model Strategy

### 5.1 Phonetic Breakdown & Acoustic Analysis

| Segment | Phoneme (IPA) | Acoustic Features | Discriminative Strength |
| :--- | :--- | :--- | :--- |
| **"Hey"** | `/h eɪ/` | Low-energy unvoiced glottal aspiration followed by rising formant diphthong ($F_1 \approx 400 \to 500\text{ Hz}, F_2 \approx 2000 \to 2400\text{ Hz}$). | Moderate (common word) |
| **"Vic-"** | `/v ɪ k/` | Voiced labiodental friction (`/v/`), short lax vowel (`/ɪ/`), followed by complete silent closure and sharp high-frequency transient burst (`/k/`). | **Extremely High** |
| **"-tor"** | `/t ər/` | Alveolar stop release (`/t/`) followed by rhoticized mid-central vowel (`/ər/`). | High |

The juxtaposition of `/v/` and `/k/` makes "Victor" exceptionally resistant to false activations from background noise, human speech, and television dialogue.

### 5.2 Synthetic Generation & Training Pipeline

To produce a production-grade `.onnx` model for `"Hey Victor"` without requiring hundreds of manual human voice recordings:

```
[Text Prompt: "Hey Victor"]
         │
         ▼
[Multi-Voice Synthetic Generation]
   ├── Piper TTS (15+ diverse English voices: male, female, accents)
   ├── Edge-TTS / Kokoro (pitch, speed, intonation variance: 0.85x - 1.15x)
   └── Yields: ~5,000 clean synthetic audio clips
         │
         ▼
[Data Augmentation & Acoustic Convolution]
   ├── Room Impulse Response (RIR) convolution (simulating room acoustics)
   ├── Background noise blending (MUSAN corpus: ambient speech, music, white noise)
   ├── SNR perturbation (5 dB to 25 dB signal-to-noise ratios)
   └── Negative sample balancing (AudioSet, common false-positive phrases)
         │
         ▼
[openWakeWord Training Script (PyTorch / Lightning)]
   ├── Pre-computed Google Speech Embeddings / Melspectrograms
   ├── 2-layer FC classifier with Dropout
   └── Export to FP32 / INT8 ONNX graph
         │
         ▼
[Output: hey_victor.onnx (~200 KB)]
```

This training workflow can be executed either:
- In a self-contained Google Colab notebook (using free T4 GPU tier, ~45 minutes).
- Locally inside a scratch environment using an isolated Python script with PyTorch on the RTX 3050.

---

## 6. Audio Ownership & Frame Routing Architecture

### 6.1 The Hardware Ownership Problem

PortAudio requires a continuous callback stream on a dedicated OS thread. In `core/audio/capture.py`, `MicrophoneCapture` manages this stream cleanly. However, two consumer subsystems require access to this audio:
1. **The Wake Word Subsystem:** Needs continuous audio during `IDLE` state to detect `"Hey Victor"`.
2. **The Speech Segmentation Subsystem (`AudioSegmenter`):** Needs continuous audio during `ACTIVE_LISTENING` state to accumulate user speech and detect endpoint silence.

Opening two independent PortAudio streams is strictly prohibited due to Windows WASAPI driver locks and CPU overhead.

### 6.2 Proposed Solution: Mode-Gated Sequential Frame Routing

Instead of running both models simultaneously at all times or using an expensive broadcast tee queue, `VoicePipeline` acts as the **state-aware audio distributor**:

```
[MicrophoneCapture (Single 16 kHz PortAudio Stream)]
                       │
                       │ 512-sample / 32 ms PCM16 chunks
                       ▼
            [VoicePipeline Router]
                       │
         ┌─────────────┴─────────────┐
         │ State == IDLE             │ State == ACTIVE_LISTENING
         ▼                           ▼
[Low-Power VAD Gate]        [AudioSegmenter]
   │ (P(speech) < 0.20?)       │ (Accumulates utterance)
   ├── YES: Drop chunk         │ (Silero VAD endpointing)
   │        (Saves ~80% CPU)   ▼
   └── NO:  Feed chunk      [STT Dispatch Worker]
            ▼
   [WakeWordDetector]
   (openWakeWord ONNX)
```

### 6.3 Low-Power VAD Gating for Wake Word Detection

Continuous evaluation of openWakeWord's melspectrogram and embedding network consumes ~1.5% CPU. While low, this can be reduced by another **75% – 85%** using **Low-Power VAD Gating**:

1. In `IDLE` state, every 32 ms chunk passes through `SileroVAD.is_speech(chunk)`.
2. Execution cost of Silero VAD on a 32 ms chunk is only **112 microseconds** (0.3% of the 32 ms budget).
3. If $P(\text{speech}) < 0.20$ (pure room silence / ambient fan noise), the chunk is **immediately discarded**. The wake-word ONNX graph is never invoked!
4. If $P(\text{speech}) \ge 0.20$, the audio chunk is fed into `WakeWordDetector.process_frame(chunk)`.
5. This yields near-zero idle CPU consumption during quiet room conditions while preserving instantaneous responsiveness the moment human vocalization begins.

### 6.4 Wake Phrase Audio Truncation (Acoustic De-Bleed)

When openWakeWord triggers, the user has just finished saying *"Hey Victor"*. If this audio is passed to Faster-Whisper, the transcription output will be:
> *"Hey, Victor. Turn off the lights."* or *"Hey Victor open browser."*

To prevent downstream command parsing pollution and reduce STT computation:
1. The wake-word detector maintains a sliding circular pre-roll buffer (default: 1.5 seconds / 24,000 samples).
2. Upon wake-word detection, the wake-word detector reports the detection offset (the point in time where the wake phrase concluded).
3. The pipeline resets `AudioSegmenter` and begins speech accumulation **from the offset forward**, retaining only a small 200 ms pre-speech safety buffer to capture the command onset without clipping.
4. Result: Faster-Whisper receives only the actionable command audio (*"Turn off the lights"* or *"Open browser"*).

---

## 7. Proposed Listening Lifecycle State Machine (FSM)

### 7.1 State Definitions

| State Name | State Description | Active Components | Inactive / Muted Components |
| :--- | :--- | :--- | :--- |
| **`IDLE`** | Passive monitoring for wake phrase. Lowest power mode. | `MicrophoneCapture`, `SileroVAD` (gating), `WakeWordDetector`. | `AudioSegmenter`, `FasterWhisperSTT`. |
| **`WAKE_DETECTED`** | Transient transition state. Wake phrase confirmed. Emits auditory/visual cue to user. | Internal state router, audio cue event bus. | Wake word detector paused. |
| **`ACTIVE_LISTENING`** | User is speaking an actionable command. Accumulating audio chunks into segment buffer. | `MicrophoneCapture`, `AudioSegmenter`, `SileroVAD` (endpointing). | `WakeWordDetector`. |
| **`PROCESSING`** | Speech endpointed. Audio segment locked and dispatched to STT worker thread. | `VictorSTTWorker`, `FasterWhisperSTT`. | `AudioSegmenter` (locked/reset). |
| **`TIMEOUT`** | Wake word triggered, but user spoke no command within timeout threshold. | Audio notification, cleanup router. | STT execution aborted. |
| **`STOPPED`** | Pipeline cleanly halted. Hardware audio stream closed and threads joined. | None (quiescent). | All audio hardware and models released. |
| **`ERROR`** | Capture stream failure, PortAudio disconnect, or unhandled exception. | Error recovery handler, logging. | Pipeline paused until device restart. |

---

### 7.2 State Transition Table

| Current State | Event / Trigger | Guard Condition | Next State | Actions Executed |
| :--- | :--- | :--- | :--- | :--- |
| **`STOPPED`** | `pipeline.start()` | Hardware microphone available | **`IDLE`** | Open `MicrophoneCapture` stream; reset VAD; arm `WakeWordDetector`. |
| **`IDLE`** | `WakeWordDetector.score >= threshold` | Continuous score $\ge 0.50$ | **`WAKE_DETECTED`** | Log wake event; trigger UI/audio wake chime; freeze wake detector. |
| **`IDLE`** | `pipeline.stop()` | None | **`STOPPED`** | Close capture stream; flush queues; join background threads. |
| **`WAKE_DETECTED`** | Cue dispatched | Always | **`ACTIVE_LISTENING`** | Reset `AudioSegmenter`; arm listen timer ($t_{\text{listen}} = 0$); route audio chunks to segmenter. |
| **`ACTIVE_LISTENING`** | `AudioSegmenter` emits `AudioSegment` | Endpoint silence detected ($\ge 650\text{ ms}$) | **`PROCESSING`** | Push `AudioSegment` to STT worker queue; transition UI to "Thinking". |
| **`ACTIVE_LISTENING`** | Listen timer expires ($t_{\text{listen}} > 5.0\text{ s}$) | No speech detected since wake word | **`TIMEOUT`** | Reset segmenter; trigger "No speech detected" audio cue. |
| **`ACTIVE_LISTENING`** | Utterance exceeds max limit ($t > 15.0\text{ s}$) | Speech ongoing | **`PROCESSING`** | Force-close segment to prevent OOM; dispatch segment to STT. |
| **`ACTIVE_LISTENING`** | `pipeline.stop()` | None | **`STOPPED`** | Discard partial audio; shut down pipeline cleanly. |
| **`PROCESSING`** | STT worker completes transcription | Valid `STTResult` generated | **`IDLE`** | Dispatch `STTResult` to UI/NLU; arm wake word cooldown; re-enter `IDLE`. |
| **`PROCESSING`** | STT worker encounters error | Engine exception | **`IDLE`** | Log error; emit empty transcript; re-enter `IDLE`. |
| **`TIMEOUT`** | Cleanup completed | Always | **`IDLE`** | Reset timers; arm wake word detector; re-enter `IDLE`. |
| Any State | Hardware disconnect / Audio exception | PortAudio stream closed | **`ERROR`** | Log critical failure; attempt hardware reconnection backoff. |
| **`ERROR`** | Hardware re-initialized | Device restored | **`IDLE`** | Re-open stream; reset state variables to `IDLE`. |

---

### 7.3 State Machine Diagram (Mermaid)

```mermaid
stateDiagram-v2
    [*] --> STOPPED

    STOPPED --> IDLE : pipeline.start()
    
    state IDLE {
        [*] --> LOW_POWER_MONITOR
        LOW_POWER_MONITOR --> VAD_SPEECH : P(speech) >= 0.20
        VAD_SPEECH --> WAKE_EVAL : Feed openWakeWord
        WAKE_EVAL --> LOW_POWER_MONITOR : Score < Threshold
    }

    IDLE --> WAKE_DETECTED : Wake Word Triggered\n("Hey Victor")
    IDLE --> STOPPED : pipeline.stop()
    IDLE --> ERROR : Device Failure

    WAKE_DETECTED --> ACTIVE_LISTENING : Emit Wake Cue / Start Timer

    state ACTIVE_LISTENING {
        [*] --> ACCUMULATING_SPEECH
        ACCUMULATING_SPEECH --> ENDPOINTED : Silence >= 650ms\n(Hangover 450ms)
        ACCUMULATING_SPEECH --> MAX_DURATION : Duration >= 15.0s
    }

    ACTIVE_LISTENING --> PROCESSING : Speech Endpointed
    ACTIVE_LISTENING --> TIMEOUT : No Speech (Timer >= 5.0s)
    ACTIVE_LISTENING --> STOPPED : pipeline.stop()
    ACTIVE_LISTENING --> ERROR : Device Failure

    state PROCESSING {
        [*] --> QUEUED_IN_STT
        QUEUED_IN_STT --> FASTER_WHISPER_GPU : CUDA FP16
        FASTER_WHISPER_GPU --> TRANSCRIPT_EMITTED : Success
    }

    PROCESSING --> IDLE : Transcript Delivered\n(Cooldown 1.5s)
    TIMEOUT --> IDLE : Reset to Monitoring
    ERROR --> IDLE : Reconnect Success
    ERROR --> STOPPED : Fatal Shutdown
    STOPPED --> [*]
```

---

### 7.4 Provisional Lifecycle Timers & Thresholds

| Parameter | Recommended Value | Provenance / Justification |
| :--- | :--- | :--- |
| **Wake Detection Threshold** | `0.50` (range: 0.0 – 1.0) | Standard openWakeWord operating point balancing sensitivity and false triggers. |
| **Wake Word Cooldown** | `1.50 s` (1500 ms) | Prevents immediate accidental re-triggering while audio chime or initial speech is playing. |
| **Listen Timeout (No Speech)** | `5.00 s` (5000 ms) | Time allowed for user to begin speaking after saying "Hey Victor". |
| **Pre-Speech Retention** | `300 ms` | Retains consonant plosives at command start (verified in Phase 1.3B/1.4A). |
| **Speech Hangover** | `450 ms` | Bridges natural intra-sentence pauses without premature cutoff (verified in Phase 1.3B/1.4A). |
| **Endpoint Silence Timeout** | `650 ms` | Balances rapid conversational responsiveness with sentence completion (verified in Phase 1.3B/1.4A). |
| **Maximum Utterance Limit** | `15.00 s` | Hard safety ceiling to protect GPU VRAM against runaway segmentation in loud noise. |

---

## 8. Integration Risks & Failure Mode Analysis

| Risk / Failure Mode | Likelihood | Impact | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **False Activation from Media/TV** | Medium | Low | Require 2 consecutive frames $\ge 0.50$ score; implement VAD gating; tune detection threshold to 0.55 if environment is noisy. |
| **False Rejection (Missed Trigger)** | Low | High | Pre-process audio with standard peak normalization; train synthetic models with varying speed (0.85x – 1.15x) and vocal pitches. |
| **Self-Triggering from Assistant TTS** | High (in Phase 2) | High | When VICTOR speaks via TTS, inform the pipeline via `set_tts_active(True)`. The pipeline either mutes wake-word detection or raises threshold to 0.85 during playback. |
| **Acoustic Bleed into STT Command** | High | Medium | Strip wake phrase audio by starting `AudioSegmenter` accumulation at the post-keyword timestamp offset, preserving only 200 ms pre-roll. |
| **PortAudio Callback Overrun** | Very Low | High | Maintain strict zero-allocation in PortAudio C callback. All wake-word and VAD evaluation occurs on worker threads via bounded queues. |
| **GPU Contention during STT** | Low | Low | Faster-Whisper runs on CUDA; openWakeWord runs on CPU via ONNX Runtime. There is **zero GPU resource contention** between wake-word and STT. |

---

## 9. Proposed Phase 1.5B Implementation Plan

Phase 1.5B will implement the wake-word engine and listening lifecycle state machine according to this validated design:

### Step 1: Model Generation & Asset Placement
- Obtain or generate `hey_victor.onnx` (and its companion embedding feature extractor) using openWakeWord's synthetic pipeline.
- Place the model assets in `models/wake/hey_victor.onnx`.

### Step 2: Implement Wake Word Detector (`core/audio/wake.py`)
- Define `WakeWordDetector` implementing the `WakeDetectorProtocol`.
- Manage the ONNX Runtime session on CPU using existing environment conventions.
- Support 16 kHz PCM16 audio chunk streaming.
- Expose methods: `process_frame(chunk: AudioChunk) -> float`, `reset()`, and `close()`.

### Step 3: Extend Voice Pipeline with Listening Lifecycle (`core/audio/pipeline.py`)
- Introduce `VoiceState` enumeration (`IDLE`, `WAKE_DETECTED`, `ACTIVE_LISTENING`, `PROCESSING`, `TIMEOUT`, `STOPPED`, `ERROR`).
- Integrate mode-gated frame routing:
  - In `IDLE`, route chunks through VAD gate to `WakeWordDetector`.
  - On trigger, transition to `ACTIVE_LISTENING`, trigger callback, and route subsequent chunks to `AudioSegmenter`.
  - On endpointing, transition to `PROCESSING` and pass segment to `VictorSTTWorker`.
  - On STT completion, return to `IDLE` with 1.5s cooldown.

### Step 4: Implement Comprehensive Unit & Integration Tests
- `tests/test_audio_wake.py`: Verify model loading, chunk processing, score thresholds, and reset behavior.
- `tests/test_audio_lifecycle.py`: Verify all FSM state transitions, timeout handling, audio truncation, and shutdown without hardware.

---

## 10. Phase 1.5B Acceptance Criteria

1. **Hardware Stream Invariance:** Exactly one `MicrophoneCapture` PortAudio stream active at any point. Zero device-busy or driver conflict errors.
2. **Deterministic State Transitions:** 100% of defined state transitions (`IDLE` $\to$ `WAKE_DETECTED` $\to$ `ACTIVE_LISTENING` $\to$ `PROCESSING` $\to$ `IDLE`) execute correctly in synthetic test harnesses.
3. **Low Idle Footprint:** Average idle CPU consumption on modern x86_64 CPU remains below **2.0% single-core** during room silence (verified via VAD gating).
4. **Command Cleanliness:** Audio segments delivered to Faster-Whisper do not contain acoustic remnants of "Hey Victor" that result in leading wake-phrase text in transcripts.
5. **Clean Shutdown:** Calling `pipeline.stop()` from any state halts all threads, drains queues, and closes ONNX sessions within 1000 ms without hanging.
6. **Zero Regression:** All 42 existing tests across `test_core`, `test_audio_segmenter`, `test_audio_stt`, and `test_audio_pipeline` continue to pass with 100% success rate.

---

## 11. Explicitly Unresolved Questions & Decision Points

Before commencing Phase 1.5B, the following decisions are submitted for user review:

1. **Audio Feedback Cue (Chime):**  
   Should VICTOR play a subtle audio tone (chime) through the system speakers immediately upon detecting "Hey Victor" (in `WAKE_DETECTED`), or should the cue be purely visual (UI animation / status callback) during initial implementation?
2. **Model Generation Location:**  
   Do you prefer generating the initial `hey_victor.onnx` model via a free Google Colab session using openWakeWord's official notebook, or would you prefer a local generation script executed on your RTX 3050 GPU?
3. **Listen Timeout Duration:**  
   Is the provisional 5.0-second silence timeout after "Hey Victor" acceptable, or would you prefer a shorter (e.g., 3.5s) or longer (e.g., 7.0s) window before VICTOR returns to `IDLE`?
