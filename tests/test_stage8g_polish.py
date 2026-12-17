"""Stage 8G (v0.8.1 Polish) stdlib unit tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from core.audio.contracts import TTSConfig
from core.audio.tts_kokoro import KokoroOnnxTTS, normalize_tts_phonetics
from core.llm.brain import HybridLLMBrain
from core.llm.contracts import LLMConfig, LLMMessage, LLMResponse
from core.llm.providers import OllamaLLM
from core.vision.gesture_engine import GestureClassifier
from tests.test_vision_gestures import _base_hand


class _DummyHTTPResp:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _DummyHTTPResp:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


class _DummySock:
    def close(self) -> None:
        pass


class Stage8GPolishTests(unittest.TestCase):
    def test_anatomical_fist_vs_pinch_guard_and_genuine_pinch(self) -> None:
        clf = GestureClassifier(fist_hold_s=0.40, pinch_engage_s=0.10)

        # Tight clenched fist: all four fingers curled down AND thumb tip resting
        # very close to the curled index tip (so raw pinch_dist < engage threshold).
        fist = _base_hand(
            index_ext=False,
            mid_ext=False,
            ring_ext=False,
            pinky_ext=False,
            thumb_out=False,
        )
        # Force thumb tip right beside curled index tip [0.46, 0.56]
        fist[4] = [fist[8][0] + 0.005, fist[8][1] + 0.005]

        res_start = clf.update(fist, now=1.0, handedness="Right")
        self.assertNotIn(res_start.gesture, ("pinch", "pinch_hold"))
        self.assertEqual(res_start.gesture, "closed_fist")
        self.assertIsNone(res_start.action)

        res_hold = clf.update(fist, now=1.5, handedness="Right")
        self.assertEqual(res_hold.gesture, "fist_hold")
        self.assertEqual(res_hold.action, ("audio.mute", {"mute": True}))

        # Genuine pinch (thumb + index pinched while middle/ring/pinky stay extended)
        clf_pinch = GestureClassifier(pinch_engage_s=0.10, pinch_throttle_s=0.05)
        pinch_hand = _base_hand(pinch=True, palm_y=0.35)
        r0 = clf_pinch.update(pinch_hand, now=2.0, handedness="Right")
        self.assertEqual(r0.gesture, "pinch_hold")
        r1 = clf_pinch.update(pinch_hand, now=2.2, handedness="Right")
        self.assertEqual(r1.gesture, "pinch")
        self.assertIsNotNone(r1.action)
        self.assertEqual(r1.action[0], "audio.volume")

    def test_kokoro_phonetic_normalization_and_word_boundaries(self) -> None:
        raw = "Check HUD, RAG, VRAM, SQLite, Wi-Fi, WiFi, GPU, CPU, API, and TTS status."
        spoken = normalize_tts_phonetics(raw)
        self.assertEqual(
            spoken,
            "Check hud, rag, V-ram, sequel-lite, why-fi, why-fi, G P U, C P U, A P I, and T T S status.",
        )

        # Whole-word boundaries must leave ordinary prose intact
        prose = "The ragged thud in Hudson's apiary captured his capybara softly."
        self.assertEqual(normalize_tts_phonetics(prose), prose)

        # KokoroOnnxTTS._synth_chunk normalizes right before Kokoro synthesis
        seen_inputs: list[str] = []

        class _FakeKokoro:
            def create(self, text: str, *, voice: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
                seen_inputs.append(text)
                return np.zeros(160, dtype=np.float32), 24000

        tts = KokoroOnnxTTS(config=TTSConfig(), synthesizer=_FakeKokoro())
        tts._synth_chunk("SQLite RAG VRAM telemetry on GPU.")
        self.assertEqual(seen_inputs, ["sequel-lite rag V-ram telemetry on G P U."])

    def test_voice_and_short_turn_num_predict_cap_vs_long_form_and_code(self) -> None:
        with patch.dict(os.environ, {"VICTOR_OLLAMA_VOICE_NUM_PREDICT": "240"}, clear=False):
            env_cfg = LLMConfig.from_env()
        self.assertEqual(env_cfg.ollama_voice_num_predict, 240)
        self.assertEqual(LLMConfig().ollama_voice_num_predict, 250)

        captured: list[dict[str, Any]] = []

        def _fake_urlopen(req: Any, timeout: float = 5.0) -> _DummyHTTPResp:
            body = json.loads(req.data.decode("utf-8"))
            captured.append(body)
            return _DummyHTTPResp({"message": {"role": "assistant", "content": "Concise reply."}})

        cfg = LLMConfig(
            provider_order=("ollama",),
            ollama_num_predict=600,
            ollama_voice_num_predict=250,
            max_tokens=500,
            voice_max_tokens=400,
            live_lookup_enabled=False,
        )
        ollama = OllamaLLM(
            cfg,
            urlopen_fn=_fake_urlopen,
            connect_probe_fn=lambda _addr, timeout=0.8: _DummySock(),
        )

        # Direct OllamaLLM.generate (max_tokens=None) caps short chat at 250, leaves long-form at 600, code at 768
        ollama.generate([LLMMessage(role="user", content="Hi, how are you?")])
        ollama.generate([LLMMessage(role="user", content="Explain SQLite WAL internals step by step in detail.")])
        ollama.generate([LLMMessage(role="user", content="Write a Python rate limiter class.")])
        self.assertEqual(captured[0]["options"]["num_predict"], 250)
        self.assertEqual(captured[1]["options"]["num_predict"], 600)
        self.assertEqual(captured[2]["options"]["num_predict"], 768)

        # Through HybridLLMBrain.ask
        captured.clear()
        brain = HybridLLMBrain(config=cfg, providers={"ollama": ollama}, cloud_only=False)
        brain.ask("Quick hello!", voice_mode=True)
        brain.ask("Explain microservices vs monolith architecture in detail.", voice_mode=False)
        brain.ask("Write a Python binary search function.", voice_mode=False)
        self.assertEqual(captured[0]["options"]["num_predict"], 250)
        self.assertEqual(captured[1]["options"]["num_predict"], 600)
        self.assertEqual(captured[2]["options"]["num_predict"], 768)

    def test_tauri_l16_shortcut_logging_and_l17_multimonitor_strip(self) -> None:
        lib_rs = (
            Path(__file__).resolve().parents[1] / "ui" / "hud" / "src-tauri" / "src" / "lib.rs"
        ).read_text(encoding="utf-8")
        self.assertIn("append_app_warning_log", lib_rs)
        self.assertIn("if let Err(err) = handle.global_shortcut().register(shortcut)", lib_rs)
        self.assertIn('app\n        .get_webview_window("main")\n        .and_then(|main_win| main_win.current_monitor().ok().flatten())', lib_rs)


if __name__ == "__main__":
    unittest.main()
