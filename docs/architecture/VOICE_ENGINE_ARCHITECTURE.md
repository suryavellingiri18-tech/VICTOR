# VICTOR — Voice Engine Architectural Specification & Synthesis

**Document Version**: 1.0.0  
**Phase**: 1.2 — Voice Engine Architecture Synthesis & Design  
**Date**: November 2026  
**Status**: APPROVED ARCHITECTURE DRAFT (Pre-Implementation)  
**Target Hardware**: Intel Core 5 210H (8C/12T) | 16 GB DDR5 RAM | NVIDIA GeForce RTX 3050 Laptop GPU (6.0 GB VRAM) | Windows 11  
**Runtime**: Python 3.11.9 (Backend Core) | CTranslate2 / CUDA 12 / ONNX Runtime  

---

## 1. Executive Synthesis & Empirical Grounding

This document formalizes the complete architecture for VICTOR's voice input, voice activity detection, speech recognition, intent normalization, and audio session management. 

Every design decision in this specification is directly grounded in empirical data established across **Phases 0 through 1.1B.2D**:

```mermaid
flowchart LR
    P0["Phase 0<br/>Foundation & Scaffolding"] --> P10["Phase 1.0<br/>Hardware Audit"]
    P10 --> P11A["Phase 1.1A / 1.1A.2<br/>Capture & VAD Benchmark"]
    P11A --> P11B1["Phase 1.1B.1<br/>CPU Baseline STT"]
    P11B1 --> P11B11["Phase 1.1B.1.1<br/>Human Corpus Setup"]
    P11B11 --> P11B12["Phase 1.1B.1.2<br/>Human Voice STT"]
    P11B12 --> P11B2["Phase 1.1B.2<br/>GPU Acceleration"]
    P11B2 --> P11B2D["Phase 1.1B.2D<br/>Independent Audit"]
    P11B2D --> P12["Phase 1.2<br/>Voice Engine Synthesis"]
```

### 1.1 Grounding Classification Matrix

To maintain scientific integrity and prevent architectural drift, all components, parameters, and assertions are strictly classified into four evidential categories:

| Evidential Category | Definition | Included Items |
| :--- | :--- | :--- |
| **Empirically Measured Results** | Formally measured, audited, and verified on host hardware. | - Microphone baseline: 16 kHz, Mono, 16-bit PCM.<br/>- Silero VAD CPU latency: 112 µs/chunk, 18.1 MB RAM delta.<br/>- Faster-Whisper `base.en` CPU INT8: 765 ms latency, 14.4% WER, 213 MB RAM.<br/>- Faster-Whisper `base.en` GPU FP16: 115.9 ms latency (6.60x speedup), 15.2% WER, 747 MB peak VRAM.<br/>- Silence hallucination failure mode: un-gated Whisper generates phantom loops on silence/noise. |
| **Architectural Decisions** | Locked architectural contracts grounded in empirical findings. | - Decoupled asynchronous producer-consumer queue architecture.<br/>- Dual-engine VAD: Silero VAD (Primary) + WebRTC VAD (Fallback).<br/>- Primary STT: Faster-Whisper `base.en` GPU FP16 with automatic fallback to CPU INT8.<br/>- Mandatory pre-speech circular ring buffer (300 ms) and hangover padding (450 ms).<br/>- 7-layer intent interpretation pipeline with strict action severity tiers. |
| **Hypotheses for Future Validation** | Technically sound proposals requiring dedicated empirical benchmarks. | - Concurrent VRAM stability when running a local 4-bit 7B/8B LLM alongside Faster-Whisper.<br/>- Turnaround latency of local neural TTS (Piper vs Edge-TTS).<br/>- LiveKit Agents WebRTC jitter buffer behavior under high Windows desktop load. |
| **Unimplemented Features** | Roadmapped capabilities not yet constructed in code. | - Multi-speaker diarization.<br/>- Streaming speculative STT decoding.<br/>- On-device acoustic model fine-tuning. |

---

## 2. Voice Engine Architecture Overview

### 2.1 Linear Pipeline vs. Asynchronous State-Driven Architecture

A naive voice assistant pipeline operates linearly:
$$\text{Capture} \longrightarrow \text{VAD} \longrightarrow \text{STT} \longrightarrow \text{Router} \longrightarrow \text{LLM} \longrightarrow \text{TTS} \longrightarrow \text{Play}$$

> [!CAUTION]
> **Why a Strictly Linear Pipeline Fails in Production:**
> 1. **Sample Loss During Inference**: While STT executes (~116 ms), a synchronous capture loop blocks, dropping incoming microphone frames and destroying conversational flow.
> 2. **Inability to Handle User Barge-In**: If the user speaks while the assistant is speaking, a linear pipeline cannot interrupt TTS playback without crashing or stalling.
> 3. **Brittle Error Propagation**: A failure in one stage (e.g., CUDA OOM or network glitch) terminates the entire process rather than gracefully degrading.

### 2.2 Recommendation: Asynchronous Queue-Decoupled State Architecture

VICTOR adopts an **asynchronous, event-driven architecture** coordinated by a central **Voice Interaction Supervisor Finite State Machine (FSM)**. Components communicate over non-blocking, thread-safe asynchronous queues (`asyncio.Queue` and lock-free ring buffers).

```mermaid
flowchart TD
    subgraph Audio_Capture_Subsystem["Audio Capture Subsystem (Thread 1: Native OS Audio)"]
        MIC["Physical Microphone (Realtek 16kHz)"] -->|PortAudio Stream Callback| REC_BUF["Lock-Free Ring Buffer (Host Memory)"]
        REC_BUF -->|Continuous PCM Chunks| STREAM_DISPATCH["Audio Dispatcher"]
    end

    subgraph VAD_Endpointing_Subsystem["VAD & Endpointing Subsystem (Thread 2: Realtime Worker)"]
        STREAM_DISPATCH -->|512 Samples / 32 ms| VAD_ENGINE["Silero VAD v5 (ONNX CPU)"]
        STREAM_DISPATCH -->|Circular FIFO| PRE_BUF["Pre-Speech Ring Buffer (300 ms)"]
        VAD_ENGINE -->|Speech Probabilities| VAD_FSM["Endpointing State Machine"]
        VAD_FSM -->|Trigger Speech Start| SEG_BUILDER["Segment Assembler"]
        PRE_BUF -.->|Inject Lead-in Context| SEG_BUILDER
        VAD_FSM -->|Trigger Speech End (+450ms Hangover)| SEG_FINAL["Audio Segment Finalizer"]
        SEG_BUILDER --> SEG_FINAL
    end

    subgraph STT_Inference_Subsystem["STT Inference Subsystem (Thread 3 / GPU Worker)"]
        SEG_FINAL -->|Finalized Segment Queue| STT_SUPERVISOR["STT Worker Supervisor"]
        STT_SUPERVISOR -->|Primary Path| GPU_WHISPER["Faster-Whisper base.en (CUDA FP16)"]
        STT_SUPERVISOR -.->|Fallback Path (On CUDA Error)| CPU_WHISPER["Faster-Whisper base.en (CPU INT8)"]
        GPU_WHISPER -->|Raw Hypothesis| STT_RESULT_Q["STT Result Queue"]
        CPU_WHISPER -->|Raw Hypothesis| STT_RESULT_Q
    end

    subgraph NLU_Routing_Subsystem["NLU, Safety & Routing Subsystem (Async Core)"]
        STT_RESULT_Q --> NORMALIZER["Text Normalizer & Lexical Cleaner"]
        NORMALIZER --> ALIAS_RESOLVER["Context-Aware Phonetic Resolver"]
        ALIAS_RESOLVER --> INTENT_ROUTER{"Deterministic Fast Path Match?"}
        INTENT_ROUTER -- "Yes (Volume, Media, Apps)" --> FAST_EXEC["Deterministic Action Dispatcher"]
        INTENT_ROUTER -- "No (Complex / Knowledge)" --> LLM_ROUTER["AI Model Orchestrator (Ollama / Gemini)"]
        FAST_EXEC --> SAFETY_GATE["Action Safety Validator"]
        LLM_ROUTER --> SAFETY_GATE
    end

    subgraph Output_Subsystem["Output & Execution Subsystem"]
        SAFETY_GATE --> OS_ACTION["Windows Automation Engine"]
        SAFETY_GATE --> TTS_ENGINE["Neural TTS Engine"]
        TTS_ENGINE --> AUDIO_OUT["Speaker Playback (Non-blocking)"]
        AUDIO_OUT -.->|User Barge-in Event| VAD_FSM
    end
```

---

## 3. Microphone Capture & Audio Buffer Contract

### 3.1 Audio Contract Specification

All voice pipeline components adhere to an immutable audio contract:

| Property | Value | Rationale |
| :--- | :--- | :--- |
| **Sampling Rate** | **16,000 Hz (16 kHz)** | Native sample rate for Silero VAD and Whisper mel-spectrogram generation; avoids runtime resampling artifacts and CPU overhead. |
| **Channel Configuration** | **1 Channel (Mono)** | Voice recognition requires spatial invariant mono signal; eliminates inter-channel phasing. |
| **Bit Depth & Format** | **16-bit Signed Linear PCM (`int16`)** | Native audio hardware format; exactly 2 bytes per sample (32,000 bytes/sec). |
| **Capture Chunk Size** | **512 samples (32.0 ms / 1,024 bytes)** | Exactly aligns with Silero VAD v5 native evaluation window ($512\text{ samples} + 64\text{ context samples} = 576\text{ samples}$). |
| **Endianness** | **Little-Endian (x86_64 standard)** | Native Windows Intel architecture. |
| **Preprocessing & Filtering** | **Zero Digital Alteration** | Raw acoustic dynamics are preserved. No software AGC, dynamic range compression, or benchmark-time noise gates. |

### 3.2 Buffer Ownership, Ring Buffers, and Concurrency Architecture

To guarantee zero dropped samples while running STT inference, audio capture operates via a **thread-isolated producer-consumer circular ring buffer**:

```mermaid
sequenceDiagram
    autonumber
    participant HW as Realtek Microphone
    participant CapThread as Audio Producer (PortAudio Callback)
    participant RingBuf as Lock-Free Ring Buffer (32000 samples)
    participant VADThread as VAD Consumer Thread
    participant STTThread as STT Worker Thread (GPU)

    HW->>CapThread: Continuous Hardware Audio Stream
    loop Every 32 ms (512 samples)
        CapThread->>RingBuf: Write 512 samples (atomic write pointer)
    end
    loop Continuous Polling
        RingBuf->>VADThread: Read 512 samples (atomic read pointer)
        VADThread->>VADThread: Silero VAD Evaluation (112 µs)
    end
    Note over VADThread: Speech Detected! Buffering segment...
    Note over VADThread: Silence Timeout + Hangover -> Speech Ended
    VADThread->>STTThread: Enqueue Finalized Utterance (Immutable Memory Block)
    par Concurrent Processing
        STTThread->>STTThread: Faster-Whisper GPU FP16 Inference (~116 ms)
    and Continuous Audio Capture
        CapThread->>RingBuf: Microphone continues streaming uninterrupted
        RingBuf->>VADThread: VAD continues evaluating background/new speech
    end
```

#### Memory Management Guarantees:
1. **Producer Isolation**: The audio capture callback runs in a dedicated native OS thread. It performs zero memory allocations, only writing into pre-allocated memory pools.
2. **Atomic Pointers**: The circular buffer maintains atomic read and write head pointers, preventing locking contention between producer and consumer.
3. **Immutable Handover**: When a speech segment is finalized, the VAD thread creates a single contiguous copy (`np.ndarray` of type `np.float32` scaled to $[-1.0, 1.0]$ or `np.int16`) wrapped in an `AudioSegment` dataclass. The STT worker takes sole ownership of this dataclass, guaranteeing zero race conditions.

---

## 4. VAD & Speech Endpointing Design

### 4.1 Empirical Problem: The Truncation Failure Mode
In Phase 1.1B.1.2, recording `cmd_03_close_current_window.wav` failed across all models (outputting empty string or hallucinated dots) because the audio was only **0.88 seconds long** with a peak level of **-21.8 dBFS**. The speaker stopped recording immediately after the final consonant, truncating the trailing energy of the word *"window"*. 

Whisper requires acoustic context before and after speech. Un-padded, sharp audio cutoffs trigger attention-decoder failure.

### 4.2 Endpointing Architecture & State Machine

To solve truncation and prevent silence hallucinations, VICTOR implements a dual-buffer endpointing engine:

```mermaid
stateDiagram-v2
    [*] --> SILENCE_TRACKING

    state SILENCE_TRACKING {
        [*] --> RingBuffering
        RingBuffering --> RingBuffering : Update Pre-Speech Circular Buffer (300 ms)
    }

    SILENCE_TRACKING --> SPEECH_ONSET : P(speech) > 0.50 for >= 3 frames (96 ms)
    
    state SPEECH_ONSET {
        [*] --> ClaimPreBuffer
        ClaimPreBuffer --> OpenUtteranceStream : Prepend 300 ms Audio Context
    }

    SPEECH_ONSET --> ACCUMULATING_SPEECH : P(speech) >= 0.35 (Hysteresis Active)

    state ACCUMULATING_SPEECH {
        [*] --> AppendingFrames
        AppendingFrames --> AppendingFrames : Append Incoming Audio Frames
    }

    ACCUMULATING_SPEECH --> SPEECH_PAUSE : P(speech) < 0.35 (Silence Frame Detected)

    state SPEECH_PAUSE {
        [*] --> HangoverTimer
        HangoverTimer --> AppendingFrames : P(speech) > 0.50 (User Resumed Speaking)
    }

    SPEECH_PAUSE --> FINALIZING_SEGMENT : Silence Duration >= 600 ms OR Total Speech >= 15.0 s

    state FINALIZING_SEGMENT {
        [*] --> AppendHangover
        AppendHangover --> ValidateLength : Retain 450 ms Trailing Context
        ValidateLength --> EmitUtterance : Total Active Speech >= 200 ms
        ValidateLength --> DropTransient : Total Active Speech < 200 ms (Click/Noise)
    }

    EmitUtterance --> [*] : Enqueue to STT Worker
    DropTransient --> SILENCE_TRACKING : Discard & Reset
```

### 4.3 Endpointing Parameter Specifications

| Parameter | Provisional Value | Evidential Justification | Target Test Phase |
| :--- | :--- | :--- | :--- |
| **VAD Onset Threshold** | **$P(\text{speech}) \ge 0.50$** | Recommended by Silero team; proven 0.0% false positive on room mic hum in Phase 1.1A.2. | Phase 1.3 |
| **VAD Drop Threshold (Hysteresis)** | **$P(\text{speech}) < 0.35$** | Acoustic hysteresis prevents vocal trailing syllables and soft fricatives from fragmenting. | Phase 1.3 |
| **Onset Confirmation Window** | **3 consecutive frames (96 ms)** | Rejects single-frame acoustic spikes, mouse clicks, and keyboard taps. | Phase 1.3 |
| **Pre-Speech Lead-in Buffer** | **300 ms (10 frames / 4,800 samples)** | Captures initial unvoiced plosives (e.g., /p/, /t/, /k/) prior to VAD probability trigger. | Phase 1.3 |
| **Post-Speech Hangover Padding** | **450 ms (14 frames / 7,200 samples)** | **Direct fix for `cmd_03` truncation**. Guarantees full sentence acoustic closure. | Phase 1.3 |
| **Silence Timeout (Endpoint)** | **650 ms continuous silence** | Balances conversational turn-taking speed with natural human mid-sentence pausing. | Phase 1.3 |
| **Minimum Utterance Duration** | **200 ms active speech** | Suppresses coughs, throat clearings, and desk taps from reaching Whisper. | Phase 1.3 |
| **Maximum Utterance Duration** | **15.0 seconds** | Hard timeout preventing memory exhaustion from continuous background speech (e.g. TV). | Phase 1.3 |

---

## 5. GPU Speech-to-Text Engine Design

### 5.1 Engine Selection & Measured Metrics

Following the audited benchmarks of Phase 1.1B.2, the primary STT engine is **Faster-Whisper `base.en` running under CTranslate2 with CUDA 12 on GPU in `float16` precision**.

$$\text{Latency Speedup} = \frac{\text{CPU INT8 Latency (765.0 ms)}}{\text{GPU FP16 Latency (115.9 ms)}} = \mathbf{6.60\times}$$

| Engine Profile | Execution Target | Model Parameters | Measured Latency | Measured WER | VRAM / RAM Footprint |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary Engine** | **GPU `base.en` FP16** | 74 Million | **115.9 ms mean (107 ms median)** | **15.20%** | **747 MB peak VRAM** / 226 MB RAM |
| **Fallback Engine** | **CPU `base.en` INT8** | 74 Million | **765.0 ms mean (740 ms median)** | **14.40%** | **0 MB VRAM** / 213 MB RAM |

### 5.2 Model Lifecycle & Residency Architecture

1. **Persistent GPU Residency**: The `base.en` model remains loaded in GPU VRAM across the entire VICTOR application session. Because it consumes only **747 MB (12.2% of the 6.0 GB VRAM)**, unloading between queries is completely unnecessary and would incur a **670 ms cold-start penalty** on every command.
2. **Application Startup Warm-Up**: During VICTOR core initialization, the STT supervisor loads `base.en` and dispatches a synthetic 0.5s zero-tensor inference. This pre-compiles CUDA execution graphs and warms up cuBLAS kernels, ensuring the user's very first voice command achieves full sub-120 ms performance.
3. **Sequential Worker Queue**: Whisper model inference is strictly non-reentrant on a single GPU stream. All incoming finalized audio segments enter a FIFO `stt_request_queue`. A dedicated STT worker thread processes segments sequentially, preventing CUDA kernel collisions and VRAM thrashing.

### 5.3 Interface Contracts

```python
from dataclasses import dataclass, field
import datetime
import numpy as np

@dataclass(frozen=True)
class AudioSegment:
    """Immutable audio payload passed from VAD to STT."""
    segment_id: str
    audio_pcm: np.ndarray          # 1D float32 normalized [-1.0, 1.0] or int16
    sample_rate: int = 16000
    duration_seconds: float = 0.0
    start_timestamp: float = 0.0    # Monotonic perf_counter
    end_timestamp: float = 0.0
    vad_confidence_avg: float = 0.0

@dataclass(frozen=True)
class STTResult:
    """Structured transcription output passed from STT to Intent Layer."""
    segment_id: str
    raw_text: str
    cleaned_text: str
    language: str
    language_probability: float
    inference_duration_ms: float
    device_used: str               # "cuda:0" or "cpu"
    compute_type_used: str         # "float16" or "int8"
    vram_used_mb: float
    created_at: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
```

### 5.4 Automatic Fallback State Machine

If a CUDA runtime anomaly occurs (e.g., VRAM exhaustion by a secondary app, driver recovery, or DLL failure), the STT subsystem automatically degrades to CPU inference without dropping the user's utterance:

```mermaid
flowchart TD
    REQ["Incoming AudioSegment Request"] --> TRY_GPU["Attempt GPU FP16 Inference"]
    TRY_GPU -->|Success (< 200 ms)| RET["Emit STTResult (device='cuda:0')"]
    TRY_GPU -->|Catch CUDA OOM / RuntimeError / Timeout > 2000ms| FALLBACK_HANDLER["GPU Failure Interceptor"]
    
    FALLBACK_HANDLER --> LOG_WARN["Log Warning & Elevate Telemetry Alarm"]
    FALLBACK_HANDLER --> LOAD_CPU["Load / Switch to CPU base.en INT8 Engine"]
    LOAD_CPU --> RETRY_CPU["Re-run AudioSegment on CPU (4 Threads)"]
    RETRY_CPU -->|Success (~765 ms)| RET_CPU["Emit STTResult (device='cpu', fallback=True)"]
    RETRY_CPU -->|CPU Failure| ERR["Emit Pipeline Error & Prompt User"]
```

---

## 6. Transcript Normalization, Phonetic Aliasing & Intent Layer

### 6.1 The Acoustic Misrecognition Problem
The audited benchmarks across both CPU and GPU proved that certain phonetic sequences consistently confuse Whisper's acoustic tokenizer:

- `"Pause the music."` $\longrightarrow$ `"Pass the music."` / `"past the music"`
- `"Mute the system."` $\longrightarrow$ `"You're the system"`
- `"Close the browser."` $\longrightarrow$ `"Close Timbros then."`
- `"Help me understand this error."` $\longrightarrow$ `"Help me understand this story."`

### 6.2 The 7-Layer Intent Resolution Pipeline

VICTOR addresses these errors through a disciplined 7-layer intent resolution hierarchy that preserves system safety:

```mermaid
flowchart TD
    L1["Layer 1: Raw Whisper Hypothesis"] --> L2["Layer 2: Lexical Normalization\n(Lowercasing, punctuation stripping, contraction expansion)"]
    L2 --> L3["Layer 3: Controlled Phonetic Alias Resolution\n(Strict co-occurrence rules, NO unconstrained matching)"]
    L3 --> L4{"Layer 4: Deterministic Fast-Path Router\n(Exact regex & command intent schemas)"}
    
    L4 -- Match --> L5["Layer 5: Context-Aware Disambiguation\n(Active window, media player state, recent history)"]
    L4 -- No Match --> LLM_PATH["Escalate to Cognitive AI / Multi-Model LLM Orchestrator"]
    
    L5 --> L6{"Layer 6: Action Safety & Confidence Gate"}
    L6 -- "Tier 1: Harmless (Mute, Volume, Play)" --> L7["Layer 7: Immediate Execution (< 10 ms)"]
    L6 -- "Tier 2: Sensitive (Close App, Kill Process)" --> CONFIRM["Require Verbal Confirmation / Focus Verification"]
    L6 -- "Tier 3: Destructive (Delete File, Wipe Memory)" --> BLOCK["Block Execution Unless Explicit Dual-Confirmation"]
```

### 6.3 Controlled Phonetic Aliasing Rules

> [!IMPORTANT]
> **Anti-Overmatching Rule:** A phonetic alias must **never** operate globally. An acoustic substitute is valid **only if and only if** it co-occurs with an unambiguous domain entity token.

1. **Playback State Aliases**:
   - `{"pass", "past", "pause"}` + `{"music", "track", "song", "audio"}` $\Longrightarrow$ Intent: `MEDIA_PAUSE`.
   - `{"play"}` + `{"music", "track", "song"}` $\Longrightarrow$ Intent: `MEDIA_PLAY`.
   - *Safety Guard*: `"Pass the salt"` or `"This will pass"` contains zero media entities and is never matched to `MEDIA_PAUSE`.
2. **Audio System State Aliases**:
   - `{"mute", "you're the"}` + `{"system", "volume", "sound", "audio"}` $\Longrightarrow$ Intent: `AUDIO_MUTE`.
   - *Safety Guard*: Confirmed against current audio state. If system is already muted, intent toggles or clarifies.
3. **Window & Application Management**:
   - `{"close", "exit", "quit"}` + `{"browser", "chrome", "edge", "firefox"}` $\Longrightarrow$ Intent: `APP_CLOSE(target="browser")`.
   - *Safety Guard*: Action requires window title verification before dispatch.

### 6.4 Action Severity Classification

| Action Tier | Classification | Example Commands | Execution Policy |
| :--- | :--- | :--- | :--- |
| **Tier 1: Harmless** | Idempotent, reversible desktop state adjustments. | *"Mute system"*, *"Turn volume up"*, *"Pause music"*, *"What time is it?"* | **Execute immediately** with zero friction; provide audio/HUD visual feedback. |
| **Tier 2: Sensitive** | Closes applications, modifies workspace layout, or sends keystrokes. | *"Close current window"*, *"Close browser"*, *"Lock computer"*, *"Switch branch"* | **Verify active context**. If ambiguity score $> 0.20$, ask: *"Close the active browser window?"* |
| **Tier 3: Destructive** | Data deletion, process termination, disk writes, configuration changes. | *"Delete file"*, *"Terminate process"*, *"Reset database"* | **Mandatory confirmation required**. Assistant prompts: *"This will permanently delete [X]. Say confirm to proceed."* |

---

## 7. Voice Interaction Finite State Machine (FSM)

The lifecycle of every voice interaction is governed by the central Voice FSM. 

### 7.1 Complete State Transition Table

| Current State | Event / Trigger Condition | Next State | Action / Side Effect |
| :--- | :--- | :--- | :--- |
| **`IDLE`** | Hotkey pressed OR Wake-word confirmed | **`LISTENING`** | Open VAD buffer; activate HUD visualizer. |
| **`LISTENING`** | VAD speech onset ($P \ge 0.50$ for 3 frames) | **`SPEECH_DETECTED`** | Mark speech start timestamp; claim pre-speech buffer. |
| **`LISTENING`** | Inactivity timeout (e.g. 10 s with zero speech) | **`IDLE`** | Close buffer; transition HUD to ambient sleep. |
| **`SPEECH_DETECTED`** | Frame accumulator initialized | **`CAPTURING`** | Stream audio into segment buffer. |
| **`CAPTURING`** | VAD drop ($P < 0.35$) | **`ENDPOINTING`** | Start silence countdown timer (650 ms). |
| **`CAPTURING`** | Utterance duration exceeds 15.0 s | **`ENDPOINTING`** | Force segment cutoff; prevent buffer overflow. |
| **`ENDPOINTING`** | VAD rises ($P \ge 0.50$) before 650 ms | **`CAPTURING`** | Cancel silence timer; continue accumulating speech. |
| **`ENDPOINTING`** | Silence timer reaches 650 ms | **`TRANSCRIBING`** | Append 450 ms hangover; enqueue `AudioSegment` to STT. |
| **`TRANSCRIBING`** | STT worker returns `STTResult` | **`INTERPRETING`** | Dispatch text to Normalization & Router. |
| **`TRANSCRIBING`** | STT worker timeout (> 2.0 s) / CUDA Error | **`RECOVERING`** | Fallback to CPU STT or report error. |
| **`INTERPRETING`** | Fast-path match verified & safe | **`EXECUTING`** | Dispatch OS action / automation tool. |
| **`INTERPRETING`** | Ambiguous query or cognitive task | **`ROUTING_LLM`** | Dispatch prompt to Ollama / Gemini orchestrator. |
| **`EXECUTING`** | Action completed successfully | **`RESPONDING`** | Generate verbal/visual confirmation payload. |
| **`RESPONDING`** | TTS audio chunks ready | **`SPEAKING`** | Begin speaker playback; activate HUD speaking aura. |
| **`SPEAKING`** | Audio playback finishes cleanly | **`IDLE`** | Return to passive listening or idle state. |
| **`SPEAKING`** | VAD speech onset detected (**User Barge-In**) | **`INTERRUPTED`** | **Instantly cancel TTS audio stream**; clear buffer. |
| **`INTERRUPTED`** | Barge-in confirmed | **`SPEECH_DETECTED`** | Transition immediately to capture new user command. |
| **Any State** | Unrecoverable hardware/driver exception | **`ERROR`** | Emit diagnostic log; render HUD error card; reset to IDLE. |

### 7.2 Mermaid State Diagram

```mermaid
stateDiagram-v2
    [*] --> IDLE

    IDLE --> LISTENING : Wake-word / Hotkey
    LISTENING --> IDLE : Silence Timeout (10s)
    
    LISTENING --> SPEECH_DETECTED : VAD Onset (P >= 0.50)
    SPEECH_DETECTED --> CAPTURING : Open Buffer + Pre-speech
    
    CAPTURING --> ENDPOINTING : VAD Drop (P < 0.35)
    CAPTURING --> ENDPOINTING : Max Duration Limit (15s)
    
    ENDPOINTING --> CAPTURING : Speech Resumed (P >= 0.50)
    ENDPOINTING --> TRANSCRIBING : Silence Timeout (650ms)
    
    TRANSCRIBING --> INTERPRETING : STT Finished (< 120ms)
    TRANSCRIBING --> RECOVERING : STT Timeout / CUDA Error
    
    INTERPRETING --> EXECUTING : Deterministic Fast-Path
    INTERPRETING --> ROUTING_LLM : Complex Query
    
    ROUTING_LLM --> RESPONDING : LLM Stream Ready
    EXECUTING --> RESPONDING : Action Executed
    
    RESPONDING --> SPEAKING : TTS Stream Initialized
    
    SPEAKING --> IDLE : Playback Complete
    SPEAKING --> INTERRUPTED : VAD Trigger (User Barge-In)
    
    INTERRUPTED --> SPEECH_DETECTED : Abort Audio & Capture New Command
    
    RECOVERING --> IDLE : Fallback Resolved / Warned
    RECOVERING --> ERROR : Fatal Driver / Engine Failure
    ERROR --> IDLE : Reset Pipeline
```

---

## 8. Latency Budget Analysis

Conversational responsiveness depends on total turnaround time from the moment the user stops speaking to the first acoustic response.

### 8.1 Fast-Path Command Latency Budget (e.g. "Mute System", "Open Browser")

| Pipeline Stage | Empirical Status | Target Budget | Description & Bottleneck Analysis |
| :--- | :---: | :---: | :--- |
| **1. Audio Chunk Accumulation** | **Measured** | **32.0 ms** | Real-time audio frame duration (512 samples at 16 kHz). |
| **2. Silero VAD Evaluation** | **Measured** | **0.11 ms** | Evaluated on CPU in Phase 1.1A.2 (112 µs per 32 ms frame). |
| **3. Speech Endpointing Delay** | **Proposed** | **650.0 ms** | **Primary Latency Bottleneck**: Required silence duration to confirm user finished speaking. |
| **4. Segment Finalization & Memory Prep** | **Proposed** | **3.0 ms** | Array slice copy and normalization to float32. |
| **5. Faster-Whisper GPU FP16 STT** | **Measured** | **115.9 ms** | Audited empirical latency on RTX 3050 across 30 spoken commands. |
| **6. Normalization & Intent Routing** | **Proposed** | **1.5 ms** | Regex compilation, string normalization, and dictionary matching. |
| **7. Deterministic OS Action Execution** | **Proposed** | **8.0 ms** | Windows Core Audio API call (mute/volume) or process spawn. |
| **8. Immediate Audio/HUD Feedback** | **Proposed** | **15.0 ms** | Short UI confirmation chime / visual telemetry update. |
| **Total Fast-Path Turnaround** | **Synthesized** | **~825 ms** | **Perceived user turnaround from last spoken syllable: ~175 ms** (after 650 ms endpointing confirmation). |

### 8.2 Cognitive AI Query Latency Budget (e.g. "Explain Recursion")

| Pipeline Stage | Empirical Status | Target Budget | Description |
| :--- | :---: | :---: | :--- |
| **1–6. Audio Capture through STT** | **Synthesized** | **802.5 ms** | Identical speech ingest and transcription pipeline. |
| **7. Multi-Model LLM Prompt Prep** | **Proposed** | **5.0 ms** | System prompt assembly and SQLite context injection. |
| **8. LLM Time-to-First-Token (TTFT)** | **To be benchmarked** | **450.0 ms** | Local quantized model (Ollama) or Cloud Gemini API stream. |
| **9. Streaming TTS First-Chunk Synthesis**| **To be benchmarked** | **120.0 ms** | Piper / Edge-TTS synthesizing first sentence chunk. |
| **10. Audio Playback Startup** | **Proposed** | **20.0 ms** | DirectSound / WASAPI output stream initialization. |
| **Total Cognitive Turnaround** | **Target** | **~1.40 s** | Total time to assistant voice onset for deep reasoning tasks. |

---

## 9. LiveKit Agents & Streaming Compatibility

VICTOR's roadmap establishes future voice integration via **LiveKit Agents** (ADR-002).

### 9.1 Architectural Compatibility Assessment

```mermaid
flowchart LR
    subgraph Current_Phase_1_Architecture["Current Phase 1.2 Architecture"]
        MIC_LOCAL["Local Microphone"] --> VAD_LOCAL["Local Silero VAD"]
        VAD_LOCAL --> FW_LOCAL["Faster-Whisper GPU FP16\n(Finalized Utterance)"]
        FW_LOCAL --> NLU_LOCAL["Deterministic / AI Router"]
    end

    subgraph Future_LiveKit_Architecture["Future Phase 1.9+ LiveKit Architecture"]
        RTC_IN["WebRTC Audio Stream (LiveKit Client)"] --> LK_AGENT["LiveKit Agent Session"]
        LK_AGENT --> VAD_PLUGIN["LiveKit VAD Plugin (Silero)"]
        VAD_PLUGIN --> STT_ADAPTER["Whisper STT Adapter\n(Reusing our GPU Engine)"]
        STT_ADAPTER --> LK_ROUTER["LiveKit Event Dispatcher"]
    end

    Current_Phase_1_Architecture -.->|Direct Module Portability| Future_LiveKit_Architecture
```

1. **Decoupled Audio Interfaces**: Our `AudioSegment` and `STTResult` contracts map directly to LiveKit's `AudioFrame` and `SpeechEvent` abstractions. The GPU inference worker developed in Phase 1.1B.2 will plug into LiveKit as a custom local STT provider without modification.
2. **Finalized-Utterance STT vs. Streaming STT Trade-off**:
   - **Streaming STT** (e.g., Conformer, Whisper streaming chunks): Continuously emits partial hypothesis words while the user speaks. However, streaming STT exhibits higher word error rates, lacks global attention across sentence boundaries, and frequently mutates prior words.
   - **Finalized-Utterance STT** (Our Evaluated Engine): Evaluates the complete utterance once endpointed. Because our GPU FP16 latency is only **115.9 ms**, transcribing the complete utterance after speech ends is practically instantaneous to human perception, while delivering vastly superior punctuation, capitalization, and semantic fidelity.
3. **Barge-In and Stream Interruption**: LiveKit Agents natively manages audio track cancellation. When Silero VAD detects user speech during assistant playback, LiveKit broadcasts an interruption packet, truncating the active TTS stream within $< 30\text{ ms}$.

---

## 10. Resource Management & Hardware Constraints

### 10.1 System Resource Budget (6.0 GB VRAM / 16 GB RAM)

The voice engine must coexist stably with the Windows desktop shell, the Tauri HUD, and future local LLMs:

| Subsystem | Allocation Target | Actual Measured / Budgeted | Headroom & Conflict Assessment |
| :--- | :--- | :--- | :--- |
| **Windows Desktop & Display** | GPU VRAM | ~600–800 MB VRAM | Windows WDDM, DWM, and external displays (baseline active load). |
| **VICTOR HUD (Tauri / WebView2)**| GPU VRAM / RAM | ~200 MB VRAM / 150 MB RAM | Lightweight native webview rendering cybernetic visualizers. |
| **Voice Engine (VAD + Whisper)** | GPU VRAM / RAM | **747 MB VRAM / 226 MB RAM** | **Empirically verified in Phase 1.1B.2**. Uses < 13% of total VRAM. |
| **Future Local LLM (Target)** | GPU VRAM | **~3,800–4,200 MB VRAM** | Sufficient for 4-bit quantized 7B/8B models (e.g., Llama-3-8B-Instruct Q4_K_M). |
| **Total System VRAM Consumption**| GPU VRAM | **~5,500 MB / 6,144 MB (89%)** | **Tight Operating Window**: Requires strict memory boundaries. |

### 10.2 Concurrency Safeguards & Future Test Obligations

> [!WARNING]
> **Simultaneous LLM + STT Execution is NOT Yet Proven:**
> While arithmetic subtraction ($6,144\text{ MB} - 747\text{ MB} = 5,397\text{ MB}$) indicates sufficient physical VRAM, running Faster-Whisper and a quantized local LLM simultaneously in GPU memory introduces:
> 1. CUDA context switching overhead and memory fragmentation.
> 2. Dynamic KV-cache expansion during long conversational responses.
> 3. Potential VRAM allocation spikes triggering out-of-memory driver crashes.

**Future Test Requirement (Phase 1.8)**: A formal GPU concurrency benchmark must be executed, simultaneously running continuous Whisper STT while generating tokens on a 4-bit local LLM, verifying that peak VRAM never exceeds 5.5 GB.

---

## 11. Comprehensive Failure Handling Matrix

| Failure ID | Failure Mode | Detection Mechanism | System Recovery Behavior | User-Facing Feedback | Fallback Action |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **F-01** | **Microphone Unavailable** | PortAudio fails to open input stream; `sd.InputStream` raises `DeviceUnavailable`. | Log error; retry device query across alternative audio APIs (MME $\rightarrow$ DirectSound $\rightarrow$ WASAPI). | Display HUD alert: *"Microphone unavailable. Check Windows audio settings."* | Retry device enumeration 3 times; if unrecovered, disable voice input. |
| **F-02** | **Microphone Disconnect** | Stream callback reports `input_overflow` or stream stream inactive flag. | Catch exception; terminate audio thread cleanly; listen for Windows device arrival events. | Audio chime; HUD displays *"Microphone disconnected."* | Prompt user to reconnect microphone. |
| **F-03** | **Audio Buffer Overflow** | Circular ring buffer write head catches read head ($> 32,000$ unread samples). | Atomic pointer reset; drop oldest un-evaluated audio frames; log buffer overflow event. | Transparent recovery (silent unless continuous). | Degrade VAD evaluation resolution temporarily. |
| **F-04** | **VAD False Positive** | Silero VAD triggers on brief ambient sound ($< 200$ ms active duration). | Minimum duration validator drops segment before it reaches the STT worker queue. | None (transparent suppression). | Discard segment; return immediately to `SILENCE_TRACKING`. |
| **F-05** | **VAD False Negative** | Extremely quiet speech ($< -35$ dBFS) drops below $0.50$ trigger threshold. | Hysteresis maintains capture if ongoing; pre-speech buffer preserves initial low energy syllables. | If completely un-triggered, HUD remains in ambient listening state. | Speaker natural re-prompting. |
| **F-06** | **Speech Too Short** | Speech finalized with $< 200$ ms duration (clicks, coughs). | Segment validator intercepts segment; drops payload before dispatching inference. | None (transparent suppression). | Zero GPU inference cycles wasted. |
| **F-07** | **Speech Too Long** | Continuous speech exceeds 15.0 s limit (background conversation/TV). | Forced endpointing cut at 15.0 s; emit current segment; open fresh subsequent segment. | HUD flashes *"Processing segment..."* | Chunked evaluation prevents memory exhaustion. |
| **F-08** | **Empty STT Transcript** | Faster-Whisper returns 0 segments or empty string `""`. | STT supervisor checks `len(raw_text.strip()) == 0`; intercepts empty hypothesis. | None (suppresses false intent triggers). | Return to `IDLE` state. |
| **F-09** | **Silence/Noise Hallucination** | Whisper outputs loop tokens (`". . . ."`, `"You"`) despite VAD gating. | Regex pattern detector checks for repeating single characters or known hallucination tokens. | None (transparently dropped). | Reject transcription; do not route to intent engine. |
| **F-10** | **GPU Unavailable / Driver Crash** | CTranslate2 throws `RuntimeError: CUDA failed` or driver reset `0xc0000005`. | Intercept exception; isolate GPU worker; dynamically load CPU `base.en` INT8 model. | Subtle HUD notice: *"STT operating on CPU fallback."* | **Automatic Fallback to CPU INT8 (4 threads)**. |
| **F-11** | **STT Inference Timeout** | STT worker fails to return within 2.0 s ($> 15\times$ normal latency). | Worker thread watchdog triggers timeout; cancel CUDA stream; restart STT worker. | HUD notice: *"Transcription timed out. Retrying on CPU..."* | Re-queue audio segment to CPU fallback worker. |
| **F-12** | **Intent Ambiguity / Low Confidence** | Intent router confidence $< 0.60$ or contradictory keywords matched. | Do not execute action; formulate verbal clarification query. | Assistant asks: *"Did you want to [Action A] or [Action B]?"* | Wait for user verbal disambiguation. |
| **F-13** | **Fast-Path Action Execution Failure** | Windows API / App launch fails (e.g. process not found). | Catch OS exception; format structured error response. | Assistant speaks: *"Unable to close the browser. No active browser window found."* | Log OS error; return to `IDLE`. |
| **F-14** | **LLM Service Unavailable** | Ollama local server down or Cloud Gemini API unreachable. | Fallback router checks local backup model; if all offline, format cached offline response. | Assistant speaks: *"I am having trouble connecting to my reasoning engine right now."* | Graceful offline response. |
| **F-15** | **TTS Generation Failure** | Neural TTS engine fails to synthesize audio stream. | Fallback to Windows SAPI (System.Speech) native synthesized voice. | Voice response delivered via robotic backup voice. | Seamless verbal continuity. |
| **F-16** | **User Barge-in Event** | VAD detects user vocal onset while assistant is actively speaking. | Immediate audio interrupt event; cancel TTS stream; flush output buffer; switch to `SPEECH_DETECTED`. | Assistant stops speaking instantly (< 30 ms). | Seamless conversational interruption. |
| **F-17** | **Host RAM / VRAM Pressure Alert** | Available RAM $< 1.5$ GB or Free VRAM $< 400$ MB. | Trigger emergency cache flush; run `gc.collect()`; temporarily suspend speculative decoding. | HUD displays amber system resource alert. | Maintain core stability without crashing. |

---

## 12. Observability, Telemetry & Privacy-Conscious Diagnostics

### 12.1 Structured Telemetry Record

Every voice interaction generates an ephemeral, structured diagnostic telemetry payload:

```json
{
  "utterance_id": "utt_20261121_180422_a8f1",
  "session_id": "sess_default_desktop",
  "timestamps": {
    "vad_onset_mono_ns": 142058291000000,
    "vad_endpoint_mono_ns": 142059891000000,
    "stt_dispatched_mono_ns": 142059894000000,
    "stt_completed_mono_ns": 142060002000000,
    "action_executed_mono_ns": 142060010000000
  },
  "acoustic_metrics": {
    "duration_seconds": 1.60,
    "peak_dbfs": -8.4,
    "rms_dbfs": -24.2,
    "clipping_detected": false,
    "pre_speech_padding_ms": 300,
    "hangover_padding_ms": 450
  },
  "stt_metrics": {
    "engine": "faster-whisper-base.en",
    "device": "cuda:0",
    "compute_type": "float16",
    "inference_latency_ms": 108.0,
    "real_time_factor": 0.0675,
    "vram_allocated_mb": 747.0,
    "raw_hypothesis": "Turn the volume up."
  },
  "intent_metrics": {
    "normalized_text": "turn the volume up",
    "phonetic_alias_applied": null,
    "matched_intent": "AUDIO_VOLUME_CHANGE",
    "intent_confidence": 1.0,
    "action_severity": "TIER_1_HARMLESS",
    "execution_status": "SUCCESS"
  }
}
```

### 12.2 Strict Privacy & Audio Retention Policy

1. **Zero Permanent Audio Persistence by Default**: Raw user microphone audio resides **exclusively in volatile RAM** (ring buffers). As soon as transcription and intent routing conclude, the audio segment memory is freed and zeroed. No audio `.wav` files are written to disk during production runtime.
2. **Opt-In Debug Audio Logging**: Audio recording to disk (for diagnostic analysis) is strictly disabled by default. It can be activated only by explicit user toggle in `config.json` (`"diagnostics": {"persist_audio": false}`). When enabled, debug audio is written to an ephemeral scratch folder with a 24-hour automatic retention purger.
3. **PII Masking**: Telemetry logs mask potential Personally Identifiable Information (PII) before emitting logs to disk or terminal.

---

## 13. Sequenced Future Validation Roadmap

Following the approval of this architecture document, implementation and validation proceed in strictly ordered, dependency-gated phases:

```mermaid
flowchart TD
    P12["Phase 1.2: Architecture Synthesis\n(CURRENT — Complete)"] --> P13["Phase 1.3: VAD & Endpointing Parameter Tuning\n(Verify hangover padding & solve short-utterance truncation)"]
    P13 --> P14["Phase 1.4: Pre-Speech Ring Buffer & Capture Harness\n(Thread-safe circular buffer & AudioSegment builder)"]
    P14 --> P15["Phase 1.5: Production STT Engine Integration\n(Isolated GPU FP16 worker with CPU fallback)"]
    P15 --> P16["Phase 1.6: Intent Normalizer & Safety Routing Prototype\n(Phonetic aliases & deterministic fast path)"]
    P16 --> P17["Phase 1.7: Local Neural TTS Evaluation\n(Piper vs Edge-TTS latency & barge-in benchmark)"]
    P17 --> P18["Phase 1.8: GPU Concurrency & Local LLM Headroom Benchmark\n(Simultaneous Whisper STT + quantized local LLM)"]
    P18 --> P19["Phase 1.9: LiveKit WebRTC Transport Integration\n(Connect modular pipeline to LiveKit Agents)"]
```

---

## 14. Architectural Decisions Log (Current vs. Provisional)

### 14.1 Locked Architectural Decisions

- **ADR-V01: Asynchronous Queue-Decoupled Pipeline**: Rejects linear execution; adopts thread-safe producer-consumer circular buffers and non-blocking worker queues.
- **ADR-V02: Primary STT Engine Selection**: Standardizes on **Faster-Whisper `base.en` GPU FP16** via CUDA 12 on the NVIDIA RTX 3050 Laptop GPU (delivering 115.9 ms mean latency and sub-13% VRAM usage).
- **ADR-V03: Automatic CPU Fallback**: Retains **Faster-Whisper `base.en` CPU INT8** as the verified, zero-dependency failover engine if CUDA runtime errors occur.
- **ADR-V04: Audio Format Uniformity**: Strictly mandates 16 kHz, Mono, 16-bit Signed Linear PCM across all internal interfaces.
- **ADR-V05: Privacy-First Audio Volatility**: Mandates zero audio disk writes during production runtime.

### 14.2 Provisional Decisions (Awaiting Dedicated Tuning/Validation)

- **PRV-V01: Endpointing Silence Timeout (650 ms)**: Provisional baseline. Requires empirical testing in Phase 1.3 to balance natural pauses against responsiveness.
- **PRV-V02: Pre-Speech / Hangover Padding (300 ms / 450 ms)**: Proposed to resolve the `cmd_03` truncation issue; must be tested on the 30-phrase corpus in Phase 1.3.
- **PRV-V03: Concurrent LLM Operating Headroom**: The hypothesis that ~3.8–4.0 GB VRAM is sufficient for simultaneous local LLM execution remains provisional until Phase 1.8 testing.

### 14.3 Unresolved Architectural Questions

1. **Neural TTS Latency Under Heavy GPU Load**: If local TTS (Piper) runs on the GPU, will it contend with Whisper or the LLM for CUDA execution streams? Or should TTS run exclusively on CPU?
2. **Dynamic Noise Floor Adaptation**: While Silero VAD rejected synthetic fan hum in Phase 1.1A.2, how will it behave under dynamic background environmental shifts (e.g. opened window, laptop fan throttling to 100%)?
3. **Multi-Model LLM Token Streaming to TTS**: Can the intent router begin synthesizing speech on the first emitted sentence clause of an LLM response while subsequent tokens are still generating? (To be evaluated in Phase 1.7).

---

*This concludes the complete Voice Engine Architecture Specification for VICTOR Phase 1.2.*
