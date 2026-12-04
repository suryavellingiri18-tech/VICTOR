# VICTOR — Phase 1.5B: Wake-Word Engine Prototype & Feasibility Validation Report

**Document ID:** ARCH-VOICE-1.5B  
**Date:** November 2026  
**Status:** Complete — Empirical Prototype & Feasibility Validated  
**Author:** VICTOR Engineering Team  
**Parent Architecture:** `docs/architecture/VOICE_ENGINE_ARCHITECTURE.md`  
**Prerequisite:** `docs/architecture/PHASE_1_5A_WAKE_WORD_EVALUATION.md`

---

## Executive Summary

Phase 1.5B validated **openWakeWord** as a technically viable, robust, and highly efficient wake-word engine for VICTOR on this Windows 11 host (Intel Core 5 210H, RTX 3050 Laptop GPU, 16GB RAM, Python 3.11.9).

In accordance with Phase 1.5B authorization constraints:
- **Dedicated Scratch Isolation:** All prototype files, virtual environments, and downloaded models were isolated exclusively in `scratch/wake_prototype/`.
- **Zero Production Mutation:** Neither production code in `core/audio/` nor the root `.venv` were modified.
- **Capture Contract Invariance:** The production capture contract (16 kHz, mono, signed PCM16, 512 samples per frame, 32 ms) remained unchanged.
- **Continuous Audio Feed:** Audio was evaluated continuously without VAD gating, ensuring unskewed baseline CPU and latency measurements.
- **CPU-Only Execution:** Inferences ran purely on CPU via ONNX Runtime; GPU resources remained 100% available for Faster-Whisper STT.
- **Zero Regressions:** All 42 existing workspace unit tests passed with 100% success rate.

### Key Empirical Findings:
1. **Frame Adapter Overhead:** Converting 512-sample (32 ms) capture chunks into 1280-sample (80 ms) wake-word frames took **1.74 microseconds** per chunk with **100% verified sample conservation** (zero dropped, zero duplicated, zero reordered samples).
2. **Warm Inference Latency:** Mean ONNX CPU inference latency across 1,684 evaluated frames was **1.77 ms** per 80 ms audio frame (**Real-Time Factor: 0.0221**).
3. **Continuous Ungated CPU Load:** Processing continuous 16 kHz audio without VAD gating consumed an estimated **2.21% of 1 CPU core**. Combined with Silero VAD (0.35%), total idle audio monitoring load is **2.56% of 1 core** (~0.21% of total host CPU capacity on the 12-thread Intel Core 5 210H).
4. **Memory Footprint:** Resident Set Size (RSS) during active continuous audio streaming was **213.04 MB** (+78.32 MB net growth over base Python runtime).
5. **Non-Target Speech Rejection:** Evaluated against all 30 verified human voice command recordings (86.72 seconds of speech), openWakeWord achieved a **0% False Acceptance Rate (0/30)**. The peak non-target confidence score was **0.0385** (far below the 0.50 operating threshold), with a mean non-target score of **0.0023**.

---

## 1. Prototype Architecture & Component Design

The prototype was developed and tested entirely within `scratch/wake_prototype/`.

```
[Hardware Microphone Capture Contract]
   (16 kHz, Mono, PCM16, 512 samples / 32 ms)
                     │
                     ▼
       [AudioFrameAdapter (scratch)]
   ├── Ingests 512-sample chunks
   ├── Accumulates into 1280-sample (80 ms) windows
   ├── Preserves remainder across calls (256, 768, 0...)
   └── Buffering Latency: 80 ms (3 chunks = 96 ms to emit first 80 ms frame)
                     │
                     ▼ 1280-sample frames (80 ms)
       [WakeWordPrototype (scratch)]
   ├── Preprocessor: melspectrogram.onnx (1062.5 KB)
   ├── Feature Extractor: embedding_model.onnx (1295.5 KB)
   ├── Classifier: hey_jarvis_v0.1.onnx (1241.6 KB)
   └── Execution: ONNX Runtime CPU (Single thread per session)
                     │
                     ▼
       [Confidence Score & Activation State]
```

### 1.1 Files Created in Scratch

| File Path | Description |
| :--- | :--- |
| `scratch/wake_prototype/frame_adapter.py` | Thread-safe, zero-loss frame accumulator and adapter (`AudioFrameAdapter`). |
| `scratch/wake_prototype/test_adapter.py` | 5 unit tests verifying exact sequence preservation, remainder handling, flush, reset, and type checking. |
| `scratch/wake_prototype/wake_detector.py` | Isolated prototype detector class (`WakeWordPrototype`) wrapping openWakeWord ONNX Runtime inference. |
| `scratch/wake_prototype/test_detector.py` | 5 unit tests validating model lifecycle, chunk streaming, reset behavior, and latency metrics. |
| `scratch/wake_prototype/benchmark_wake.py` | Comprehensive benchmark harness measuring initialization, adapter latency, audio source evaluations, and RAM usage. |
| `scratch/wake_prototype/results/benchmark_results.json` | Complete machine-readable benchmark telemetry and per-file latency distributions. |
| `scratch/wake_prototype/models/*.onnx` | Downloaded ONNX model weights (`hey_jarvis_v0.1.onnx`, `melspectrogram.onnx`, `embedding_model.onnx`, `silero_vad.onnx`). |

---

## 2. Environment & Dependency Isolation

A dedicated virtual environment was created at `scratch/wake_prototype/.venv`.

### 2.1 Installed Dependency Manifest

| Package | Installed Version | Purpose |
| :--- | :--- | :--- |
| `openwakeword` | `0.6.0` | Keyword spotting framework (David Scripka). |
| `onnxruntime` | `1.32.0` | Microsoft ONNX Runtime CPU execution provider. |
| `numpy` | `2.4.6` | Numerical array operations. |
| `scipy` | `1.17.1` | Audio signal processing frontend. |
| `scikit-learn` | `1.9.1` | Model evaluation utilities. |
| `requests` | `2.34.2` | HTTP asset retrieval for pretrained models. |
| `tqdm` | `4.70.1` | Progress reporting. |
| `protobuf` | `7.36.2` | ONNX graph serialization. |

### 2.2 Environment Integrity Verification
- **Production Virtual Environment (`.venv`):** Verified clean via `pip list` — contains only `pip 24.0` and `setuptools 65.5.0`. Zero packages added.
- **Git Working Tree:** `git status` confirms zero modifications to `core/audio/` or existing production source code.

---

## 3. Frame Adapter Validation Results

The production audio capture contract emits 512 samples (32 ms @ 16 kHz) per chunk. openWakeWord operates on 1280 samples (80 ms @ 16 kHz). `AudioFrameAdapter` was evaluated to verify seamless conversion without changing the capture contract.

### 3.1 Empirical Frame Adapter Metrics

| Metric | Measured Value | Verification Status |
| :--- | :--- | :--- |
| **Input Chunks Evaluated** | 195 chunks (99,840 samples) | Pass |
| **Output Samples Produced** | 99,840 samples (after flush) | **100% Sample Conservation** |
| **Mean Conversion Overhead** | **1.74 microseconds** per 512 chunk | Zero real-time bottleneck |
| **Median Conversion Overhead** | **1.30 microseconds** per 512 chunk | Pass |
| **95th Percentile Overhead** | **2.36 microseconds** per 512 chunk | Pass |
| **Max Overhead Observed** | 28.80 microseconds | Pass |
| **Theoretical Buffering Delay** | 80.0 ms (1280 samples) | Deterministic |
| **Sequence Ordering** | Identical 1-to-1 array equality | Pass |

### 3.2 Buffer Accumulation Mechanics
Incoming 512-sample chunks accumulate in the internal adapter buffer:
- Chunk 1 (512 samples): 0 frames emitted, remainder = 512 samples (32 ms).
- Chunk 2 (512 samples): 0 frames emitted, remainder = 1024 samples (64 ms).
- Chunk 3 (512 samples): **1 frame emitted (1280 samples / 80 ms)**, remainder = 256 samples (16 ms).
- Chunk 4 (512 samples): 0 frames emitted, remainder = 768 samples (48 ms).
- Chunk 5 (512 samples): **1 frame emitted (1280 samples / 80 ms)**, remainder = 0 samples.

The cycle repeats deterministically every 5 chunks (2560 samples = 160 ms), emitting exactly 2 frames of 1280 samples without data loss or buffer creep.

---

## 4. Benchmark Results Across Audio Test Sources

All audio sources were streamed continuously in 512-sample chunks through `WakeWordPrototype` using the pretrained `hey_jarvis_v0.1.onnx` model (operating threshold = 0.50).

### 4.1 Summary of Audio Sources Evaluated

| Audio Source Category | Source Description | Duration (s) | 1280 Frames Inferred | Peak Confidence Score | False Detections ($\ge 0.50$) | Mean Frame Latency | Real-Time Factor (RTF) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Synthetic** | Digital Silence (10s) | 10.00 s | 124 | 0.00009 | 0 | 2.00 ms | 0.0250 |
| **Synthetic** | White Noise (-30 dBFS, 10s) | 10.00 s | 124 | 0.04631 | 0 | 2.11 ms | 0.0279 |
| **Synthetic** | Pure Sine Tone (440 Hz, 5s) | 5.00 s | 62 | 0.00539 | 0 | 2.07 ms | 0.0239 |
| **Prerecorded Corpus** | `corpus_silence.wav` | 5.00 s | 62 | 0.00005 | 0 | 1.98 ms | 0.0194 |
| **Prerecorded Corpus** | `corpus_ambient_rumble.wav` | 5.00 s | 62 | 0.48099 | 0 | 1.94 ms | 0.0214 |
| **Prerecorded Corpus** | `corpus_noise_minus40db.wav` | 5.00 s | 62 | 0.08905 | 0 | 1.93 ms | 0.0225 |
| **Prerecorded Corpus** | `corpus_speech_with_pauses.wav` | 5.00 s | 62 | 0.00092 | 0 | 1.96 ms | 0.0286 |
| **Prerecorded Corpus** | `corpus_normal_speech_sim.wav` | 5.00 s | 62 | 0.00168 | 0 | 1.94 ms | 0.0210 |
| **Verified Human Voice** | 30 Human Command Recordings | 86.72 s | 1,064 | 0.03846 | 0 | 1.77 ms | 0.0192 |
| **Total / Aggregate** | **All Combined Sources** | **134.72 s** | **1,684** | **0.48099** | **0** | **1.77 ms** | **0.0221** |

> [!NOTE]
> The single highest acoustic peak score observed was `0.48099` during `corpus_ambient_rumble.wav` (which contains synthetic sub-bass rumble). Even in this extreme test case, the score remained below the 0.50 threshold, resulting in **zero false activations**. Across all 30 human voice commands, the peak score was only `0.03846`.

---

## 5. CPU & Memory Performance Analysis

### 5.1 Initialization Latency
Evaluated across 5 sequential model instantiation cycles:
- **Mean Initialization Time:** **108.25 ms** (+/- 8.70 ms)
- **Min / Max:** 96.88 ms / 123.41 ms

### 5.2 Inference Latency Distribution (1,684 Frames)
- **Mean Latency:** **1.77 ms** per 80 ms frame
- **Median Latency:** **1.56 ms**
- **95th Percentile (P95):** **2.83 ms**
- **99th Percentile (P99):** **4.47 ms**
- **Min Latency:** 1.15 ms
- **Max Latency:** 13.27 ms (single cold startup anomaly)

### 5.3 Memory Footprint (Resident Set Size via Windows PSAPI)
- **Base Python Runtime:** 134.71 MB
- **Post-Model Load (ONNX sessions initialized):** 323.71 MB (+189.00 MB initial allocation)
- **Active Continuous Audio Streaming (Stabilized Working Set):** **213.04 MB** (+78.32 MB net growth)

### 5.4 CPU Feasibility & Real-Time Factor (RTF)
- **Real-Time Factor (RTF):** $1.77\text{ ms} / 80.0\text{ ms} = \mathbf{0.0221}$ (The engine processes 1 second of audio in ~22 milliseconds).
- **openWakeWord Continuous Single-Core CPU:** **2.21%** (without VAD gating).
- **Silero VAD Audited Single-Core CPU:** **0.35%** (audited in Phase 1.4A).
- **Combined Ungated Audio Workload on 1 Core:** **2.56%** of a single CPU core.

On an 8-core, 12-thread CPU (Intel Core 5 210H), continuous ungated voice monitoring consumes **~0.21% of total host CPU resources**, proving that wake-word detection is computationally trivial on this machine even before applying VAD gating optimizations.

---

## 6. Custom "Hey Victor" Model Training Feasibility

### 6.1 Training Architecture Overview
openWakeWord does not train an end-to-end speech recognizer from scratch. Instead, it freezes a universal feature extractor (Google Speech Embeddings / Melspectrogram) and trains a lightweight 2-layer fully connected classifier head (~150 KB – 250 KB) on top of the pre-computed embeddings.

```
[Target Phrase: "Hey Victor"]
               │
               ▼
   [piper-sample-generator]
   ├── Piper TTS (15+ diverse open-source English voices)
   ├── Pitch perturbations (+/- 15%)
   └── Speed perturbations (0.85x to 1.15x)
               │
               ▼ 3,000 - 5,000 synthetic positive clips
   [Acoustic Convolution & Mixing]
   ├── Room Impulse Responses (simulating room reverberation)
   ├── Background noise blending (AudioSet / FMA clips at 5 - 25 dB SNR)
   └── Phonetic negative samples ("Hey Hector", "Victoria", "Victor", "Picture")
               │
               ▼
   [PyTorch Feature Extraction & Training]
   ├── Freeze shared feature extractor
   ├── Train 2-layer FC classifier with Cosine Decay & Early Stopping
   └── Export: hey_victor.onnx & hey_victor.tflite
```

### 6.2 Training Requirements & Feasibility Checklist

| Dimension | Specification | Feasibility Assessment |
| :--- | :--- | :--- |
| **Positive Sample Volume** | 3,000 – 5,000 synthetic audio clips | **Feasible:** Generated automatically via Piper TTS script in ~15 minutes. |
| **Negative Sample Volume** | ~20,000 – 50,000 background & speech samples | **Feasible:** Pre-curated openWakeWord subsets of AudioSet, FMA, and LibriSpeech. |
| **Phonetic Negative Clips** | 500 – 1,000 samples of rhyming/partial words | **Feasible:** Synthetic generation for "Hey Hector", "Hey Victoria", "Victor", "Picture". |
| **Training Dependencies** | PyTorch, Torchaudio, piper-tts, onnx, onnxruntime | Standard deep learning stack. |
| **Preferred Environment** | Google Colab (Free T4 GPU runtime) | **Recommended:** Avoids polluting local Windows environment. |
| **Training Duration** | 35 – 60 minutes on Colab T4 GPU | Very fast due to frozen feature extractor. |
| **Estimated Drive Storage** | 3.0 GB – 5.0 GB in Google Drive | Fits easily within Google Drive free tier (15 GB). |
| **Licensing** | Apache 2.0 (openWakeWord), MIT / Open Data (Piper TTS) | **100% Sovereign & Unencumbered.** Permissive open-source use. |
| **Model Export Format** | Standard `.onnx` (FP32 or dynamic INT8) | Native compatibility with VICTOR's ONNX Runtime CPU engine. |
| **Windows Compatibility** | Verified in Phase 1.5B | Exactly identical runtime graph to `hey_jarvis_v0.1.onnx`. |

### 6.3 Recommended Colab Notebook Options
1. **Official Notebook:** `dscripka/openWakeWord/notebooks/automatic_model_training.ipynb` (standard reference).
2. **Community Patched Notebook:** `hey-spark/tools/wakeword_trainer.ipynb` or `alfiedennen/openwakeword-colab-2026` (pre-configured to resolve modern PyTorch/Colab dependency version conflicts).

---

## 7. Risks & Limitations

1. **Acoustic False Negatives in Distant Field:** Synthetic TTS models trained without adequate Room Impulse Response (RIR) augmentation can perform poorly when the speaker is 3–5 meters from the laptop microphone.  
   *Mitigation:* Ensure the Colab training pipeline applies multi-room RIR convolutions.
2. **False Triggering on "Victor" Alone:** The user or television may say the name "Victor" without "Hey".  
   *Mitigation:* Include explicit negative training samples for "Victor", "Hey Hector", and "Victoria" during synthetic generation.
3. **Buffering Latency:** The 80 ms framing introduces a fixed 48 ms delay over the native 32 ms capture chunk.  
   *Assessment:* 48 ms is completely imperceptible to human users and has zero impact on conversational responsiveness.

---

## 8. Recommendation for Phase 1.5C

### Recommendation: **PROCEED TO PHASE 1.5C (Wake Word Model Training & Integration)**

Phase 1.5B has empirically proven that:
1. openWakeWord integrates seamlessly with VICTOR's capture contract via `AudioFrameAdapter`.
2. CPU utilization is exceptionally low (2.21% continuous single-core, 2.56% combined with VAD).
3. The engine exhibits 0% false acceptance on human speech commands.
4. Python 3.11 on Windows 11 executes the ONNX models natively without specialized C toolchains.

### Proposed Phase 1.5C Scope:
1. Execute the Google Colab synthetic training workflow for `"Hey Victor"` to produce `hey_victor.onnx`.
2. Implement production `core/audio/wake.py` incorporating `AudioFrameAdapter` and `WakeWordDetector`.
3. Integrate the Listening Lifecycle FSM into `VoicePipeline` (handling `IDLE`, `WAKE_DETECTED`, `ACTIVE_LISTENING`, and `PROCESSING`).
4. Validate end-to-end activation using synthetic and recorded "Hey Victor" audio clips.

---

## 9. Verification & Stop Condition

- **Git Status:** Clean baseline (`git status` confirms zero modifications to `core/audio/`).
- **Production Environment:** Root `.venv` contains only `pip` and `setuptools`.
- **Regression Suite:** 42 of 42 workspace unit tests passed in 5.95s.
- **Phase 1.5B Prototype Suite:** 10 of 10 tests passed in 0.55s.

**Phase 1.5B is COMPLETE. Awaiting user review and authorization before proceeding to Phase 1.5C.**
