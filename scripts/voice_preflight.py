"""Non-intrusive runtime preflight check for VICTOR's wake-word + voice pipeline.

Verifies Python package imports and required offline model assets without
opening the microphone, instantiating PortAudio streams, or starting VoicePipeline.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

EXPECTED_HEY_VICTOR_SHA256 = "2acb4403afb785dc5cddd30ddb48fedd987847918dba0224d793ff8e6958998d"

SILERO_VAD_CANDIDATES = [
    os.path.join("scratch", "audio_benchmark", "silero_vad.onnx"),
    os.path.join("models", "silero_vad.onnx"),
    "silero_vad.onnx",
]

STT_DIR_CANDIDATES = [
    os.path.join("scratch", "stt_benchmark", "models"),
    os.path.join("models"),
]


def _check_imports() -> bool:
    """Verify required runtime packages and core.audio symbols can be imported."""
    required_modules = [
        ("numpy", "numpy"),
        ("onnxruntime", "onnxruntime"),
        ("sounddevice", "sounddevice"),
        ("faster_whisper", "faster-whisper"),
        ("core.audio", "core.audio"),
    ]
    all_ok = True
    print("=== 1. PACKAGE & MODULE IMPORTS ===")
    for mod_name, label in required_modules:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "loaded")
            print(f"  [PASS] {label} ({ver})")
        except Exception as exc:
            print(f"  [FAIL] {label}: {exc}")
            all_ok = False
    return all_ok


def _check_models() -> bool:
    """Verify required wake-word, Silero VAD, and Faster-Whisper model assets exist."""
    all_ok = True
    print("\n=== 2. MODEL ASSETS ===")

    wake_assets = [
        ("models/hey_victor.onnx", EXPECTED_HEY_VICTOR_SHA256),
        ("models/melspectrogram.onnx", None),
        ("models/embedding_model.onnx", None),
    ]
    for rel_path, expected_sha in wake_assets:
        abs_path = os.path.join(PROJECT_ROOT, rel_path)
        if not os.path.isfile(abs_path):
            print(f"  [FAIL] Missing: {rel_path}")
            all_ok = False
            continue
        size = os.path.getsize(abs_path)
        if expected_sha is not None:
            with open(abs_path, "rb") as f:
                actual_sha = hashlib.sha256(f.read()).hexdigest()
            if actual_sha != expected_sha:
                print(f"  [FAIL] SHA-256 mismatch for {rel_path}: {actual_sha}")
                all_ok = False
                continue
            print(f"  [PASS] {rel_path} ({size:,} bytes, SHA-256 verified)")
        else:
            print(f"  [PASS] {rel_path} ({size:,} bytes)")

    vad_found = next(
        (
            os.path.join(PROJECT_ROOT, p)
            for p in SILERO_VAD_CANDIDATES
            if os.path.isfile(os.path.join(PROJECT_ROOT, p))
        ),
        None,
    )
    if vad_found:
        print(f"  [PASS] Silero VAD: {vad_found} ({os.path.getsize(vad_found):,} bytes)")
    else:
        print(f"  [FAIL] Silero VAD missing (checked {SILERO_VAD_CANDIDATES})")
        all_ok = False

    stt_dir = next(
        (
            os.path.join(PROJECT_ROOT, d)
            for d in STT_DIR_CANDIDATES
            if os.path.isdir(os.path.join(PROJECT_ROOT, d))
            and any("base.en" in entry for entry in os.listdir(os.path.join(PROJECT_ROOT, d)))
        ),
        None,
    )
    if stt_dir:
        print(f"  [PASS] Faster-Whisper base.en dir: {stt_dir}")
    else:
        print(f"  [FAIL] Faster-Whisper base.en missing (checked {STT_DIR_CANDIDATES})")
        all_ok = False

    return all_ok


def main() -> int:
    """Run non-intrusive preflight checks and return 0 on success, 1 on failure."""
    print(f"Python executable: {sys.executable}")
    imports_ok = _check_imports()
    models_ok = _check_models()
    print("\n=== PREFLIGHT SUMMARY ===")
    if imports_ok and models_ok:
        print("PREFLIGHT PASSED: Ready for manual live-microphone test.")
        return 0
    print("PREFLIGHT FAILED: Resolve missing packages or model assets above before live testing.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
