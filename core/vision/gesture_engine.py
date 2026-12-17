"""VICTOR — Privacy-Locked Opt-In 21-Landmark Hand Gesture Engine (Stage 4B).

Captures low-resolution (320x240) webcam frames ONLY after explicit opt-in via
HUD WebSocket command (`set_vision`) or `--vision` CLI flag. Releases all capture
handles immediately when toggled off or closed so the camera LED turns off.

Supports MediaPipe Tasks (`HandLandmarker`) in mediapipe >= 1.x as well as
legacy `mp.solutions.hands` when present. Never binds destructive actions
(workstation lock, power, window.close) to hand gestures.
"""

from __future__ import annotations

import base64
import collections
from dataclasses import dataclass
import logging
import math
import os
import sys
import threading
import time
from typing import Any, Callable, Sequence

from core.events.bus import EventBus
from core.events.contracts import AssistantState, EventType

logger = logging.getLogger("victor.vision.gesture_engine")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_PATH = os.path.join(_REPO_ROOT, "models", "hand_landmarker.task")
ALLOWED_GESTURE_INTENTS = frozenset(
    {"audio.volume", "audio.mute", "audio.media", "tts.stop", "listen.cancel", "action.cancel"}
)

_TS_LOCK = threading.Lock()
_GLOBAL_LAST_TS_MS = 0


def _next_monotonic_ts_ms() -> int:
    """Return a strictly monotonically increasing millisecond timestamp across calls and restarts."""
    global _GLOBAL_LAST_TS_MS
    now_ms = int(time.monotonic_ns() // 1_000_000)
    with _TS_LOCK:
        if now_ms <= _GLOBAL_LAST_TS_MS:
            now_ms = _GLOBAL_LAST_TS_MS + 1
        _GLOBAL_LAST_TS_MS = now_ms
        return now_ms


def _ensure_contiguous_rgb(rgb_frame: Any) -> Any:
    """Coerce ndarray image buffers to contiguous uint8 RGB without breaking pure-Python mocks."""
    if not hasattr(rgb_frame, "shape"):
        return rgb_frame
    try:
        import numpy as np  # type: ignore

        return np.ascontiguousarray(rgb_frame, dtype=np.uint8)
    except Exception:
        return rgb_frame


def _prepare_rgb_frame(frame: Any, cv2_mod: Any, *, max_width: int = 640) -> tuple[Any, Any]:
    """Mirror webcam frame, cap excessive capture width, and convert to contiguous RGB."""
    frame_mirrored = frame
    rgb = frame
    if cv2_mod is not None:
        try:
            frame_mirrored = cv2_mod.flip(frame, 1)
        except Exception:
            frame_mirrored = frame

        working = frame_mirrored
        shape = getattr(working, "shape", None)
        if isinstance(shape, tuple) and len(shape) >= 2:
            h, w = int(shape[0]), int(shape[1])
            if w > max_width > 0 and h > 0:
                target_h = max(1, int(round((h * max_width) / float(w))))
                resize_fn = getattr(cv2_mod, "resize", None)
                if resize_fn is not None:
                    try:
                        interp = int(getattr(cv2_mod, "INTER_AREA", 3))
                        working = resize_fn(working, (max_width, target_h), interpolation=interp)
                        frame_mirrored = working
                    except TypeError:
                        try:
                            working = resize_fn(working, (max_width, target_h))
                            frame_mirrored = working
                        except Exception:
                            pass
                    except Exception:
                        pass

        channels = int(shape[2]) if isinstance(shape, tuple) and len(shape) >= 3 else 3
        try:
            if isinstance(shape, tuple) and len(shape) == 2:
                gray_flag = getattr(cv2_mod, "COLOR_GRAY2RGB", None)
                rgb = cv2_mod.cvtColor(working, gray_flag) if gray_flag is not None else working
            elif channels == 4:
                bgra_flag = getattr(cv2_mod, "COLOR_BGRA2RGB", None)
                rgb = cv2_mod.cvtColor(working, bgra_flag) if bgra_flag is not None else working
            else:
                rgb = cv2_mod.cvtColor(working, cv2_mod.COLOR_BGR2RGB)
        except Exception:
            rgb = working
            if isinstance(shape, tuple) and len(shape) >= 3 and channels >= 3:
                try:
                    rgb = working[:, :, :3][:, :, ::-1]
                except Exception:
                    rgb = working

    rgb = _ensure_contiguous_rgb(rgb)
    return frame_mirrored, rgb

# Normalized Euclidean helpers on MediaPipe 21-point hand topology:
# 0: WRIST, 4: THUMB_TIP, 5: INDEX_MCP, 6: INDEX_PIP, 8: INDEX_TIP,
# 9: MIDDLE_MCP, 10: MIDDLE_PIP, 12: MIDDLE_TIP,
# 14: RING_PIP, 16: RING_TIP, 17: PINKY_MCP, 18: PINKY_PIP, 20: PINKY_TIP


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass(frozen=True)
class GestureClassification:
    """Single-frame classification and optional debounced reflex command."""

    gesture: str
    confidence: float
    pinch_pct: int | None = None
    action: tuple[str, dict[str, Any]] | None = None
    pinch_distance: float | None = None
    handedness: str = "Unknown"


class GestureClassifier:
    """Deterministic stateful 21-landmark classifier with debounces, hysteresis, and cooldowns."""

    def __init__(
        self,
        *,
        pinch_engage_threshold: float = 0.36,
        pinch_release_threshold: float = 0.54,
        pinch_engage_s: float = 0.18,
        pinch_throttle_s: float = 0.10,
        pinch_deadzone_pct: int = 2,
        pinch_smoothing_alpha: float = 0.45,
        media_cooldown_s: float = 0.95,
        palm_hold_s: float = 0.60,
        palm_cooldown_s: float = 1.50,
        fist_hold_s: float = 0.70,
        fist_cooldown_s: float = 1.50,
        swipe_window_s: float = 0.35,
        swipe_min_dx: float = 0.16,
        swipe_cooldown_s: float = 1.20,
        initial_muted: bool = False,
    ) -> None:
        self.pinch_engage_threshold = max(0.10, float(pinch_engage_threshold))
        self.pinch_release_threshold = max(
            self.pinch_engage_threshold + 0.08,
            float(pinch_release_threshold),
        )
        self.pinch_engage_s = max(0.05, float(pinch_engage_s))
        self.pinch_throttle_s = max(0.02, float(pinch_throttle_s))
        self.pinch_deadzone_pct = max(1, int(pinch_deadzone_pct))
        self.pinch_smoothing_alpha = max(0.1, min(1.0, float(pinch_smoothing_alpha)))
        self.media_cooldown_s = max(0.90, float(media_cooldown_s))
        self.palm_hold_s = max(0.2, float(palm_hold_s))
        self.palm_cooldown_s = max(0.2, float(palm_cooldown_s))
        self.fist_hold_s = max(0.2, float(fist_hold_s))
        self.fist_cooldown_s = max(0.2, float(fist_cooldown_s))
        self.swipe_window_s = max(0.1, float(swipe_window_s))
        self.swipe_min_dx = max(0.05, float(swipe_min_dx))
        self.swipe_cooldown_s = max(0.2, float(swipe_cooldown_s))

        self._pinch_start_ts: float | None = None
        self._pinch_engaged: bool = False
        self._last_pinch_sent_ts: float = 0.0
        self._last_pinch_pct: int | None = None
        self._smoothed_pinch_y: float | None = None
        self._media_cooldown_until: float = 0.0

        self._palm_start_ts: float | None = None
        self._palm_cooldown_until: float = 0.0

        self._fist_start_ts: float | None = None
        self._fist_cooldown_until: float = 0.0
        self._muted: bool = bool(initial_muted)

        self._index_trail: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=16)
        self._swipe_cooldown_until: float = 0.0

    def reset(self) -> None:
        """Clear transient holds when hand disappears or vision stops."""
        self._pinch_start_ts = None
        self._pinch_engaged = False
        self._smoothed_pinch_y = None
        self._palm_start_ts = None
        self._fist_start_ts = None
        self._index_trail.clear()

    def sync_muted(self, muted: bool) -> None:
        """Synchronize local mute toggle state with telemetry if known."""
        self._muted = bool(muted)

    @staticmethod
    def _palm_axis(pts: Sequence[tuple[float, float]], palm_len: float) -> tuple[float, float]:
        """Unit vector pointing from wrist (#0) toward middle MCP (#9)."""
        vx = pts[9][0] - pts[0][0]
        vy = pts[9][1] - pts[0][1]
        norm = math.hypot(vx, vy)
        if norm <= 1e-6:
            return (0.0, -1.0)
        return (vx / norm, vy / norm)

    @classmethod
    def _finger_extended(
        cls,
        pts: Sequence[tuple[float, float]],
        pip_idx: int,
        tip_idx: int,
        palm_len: float,
    ) -> bool:
        wrist = pts[0]
        tip_d = _dist(pts[tip_idx], wrist)
        pip_d = _dist(pts[pip_idx], wrist)
        if tip_d <= max(pip_d * 1.10, palm_len * 1.25):
            return False
        ux, uy = cls._palm_axis(pts, palm_len)
        tip_proj = (pts[tip_idx][0] - wrist[0]) * ux + (pts[tip_idx][1] - wrist[1]) * uy
        pip_proj = (pts[pip_idx][0] - wrist[0]) * ux + (pts[pip_idx][1] - wrist[1]) * uy
        return tip_proj > pip_proj - (0.05 * palm_len)

    @classmethod
    def _finger_curled(
        cls,
        pts: Sequence[tuple[float, float]],
        pip_idx: int,
        tip_idx: int,
        palm_len: float,
    ) -> bool:
        wrist = pts[0]
        tip_d = _dist(pts[tip_idx], wrist)
        pip_d = _dist(pts[pip_idx], wrist)
        if tip_d < max(pip_d * 1.02, palm_len * 1.15):
            return True
        ux, uy = cls._palm_axis(pts, palm_len)
        tip_proj = (pts[tip_idx][0] - wrist[0]) * ux + (pts[tip_idx][1] - wrist[1]) * uy
        pip_proj = (pts[pip_idx][0] - wrist[0]) * ux + (pts[pip_idx][1] - wrist[1]) * uy
        return tip_proj <= pip_proj + (0.05 * palm_len)

    @staticmethod
    def _map_vertical_to_pct(y_norm: float) -> int:
        # Higher hand in frame (smaller y) -> 100%, lower hand (larger y) -> 0%
        lo, hi = 0.22, 0.78
        ratio = (hi - y_norm) / (hi - lo)
        return max(0, min(100, int(round(max(0.0, min(1.0, ratio)) * 100))))

    def _classify_closed_fist(
        self,
        *,
        now: float,
        confidence: float,
        pinch_dist: float,
        handedness: str,
    ) -> GestureClassification:
        self._palm_start_ts = None
        self._index_trail.clear()
        was_pinch_engaged = self._pinch_engaged
        self._pinch_start_ts = None
        self._pinch_engaged = False
        self._smoothed_pinch_y = None
        if was_pinch_engaged:
            self._media_cooldown_until = max(
                self._media_cooldown_until,
                now + self.media_cooldown_s,
            )

        if now < self._fist_cooldown_until:
            return GestureClassification(
                gesture="closed_fist",
                confidence=float(confidence),
                pinch_distance=pinch_dist,
                handedness=handedness,
            )
        if self._fist_start_ts is None:
            self._fist_start_ts = now
        held_for = now - self._fist_start_ts
        if held_for >= self.fist_hold_s:
            self._fist_start_ts = None
            self._fist_cooldown_until = now + self.fist_cooldown_s
            self._muted = not self._muted
            return GestureClassification(
                gesture="fist_hold",
                confidence=float(confidence),
                action=("audio.mute", {"mute": self._muted}),
                pinch_distance=pinch_dist,
                handedness=handedness,
            )
        return GestureClassification(
            gesture="closed_fist",
            confidence=float(confidence),
            pinch_distance=pinch_dist,
            handedness=handedness,
        )

    def update(
        self,
        landmarks: Sequence[Sequence[float]] | None,
        *,
        now: float,
        is_speaking: bool = False,
        is_listening: bool = False,
        has_pending_confirm: bool = False,
        confidence: float = 0.9,
        handedness: str = "Unknown",
    ) -> GestureClassification:
        """Inspect 21 normalized [x, y] landmarks and return gesture + debounced action."""
        if not landmarks or len(landmarks) < 21:
            self.reset()
            return GestureClassification(gesture="none", confidence=0.0, handedness=handedness)

        pts: list[tuple[float, float]] = [
            (float(p[0]), float(p[1])) for p in landmarks[:21]
        ]
        palm_len = max(0.05, _dist(pts[0], pts[9]))

        idx_ext = self._finger_extended(pts, 6, 8, palm_len)
        mid_ext = self._finger_extended(pts, 10, 12, palm_len)
        ring_ext = self._finger_extended(pts, 14, 16, palm_len)
        pinky_ext = self._finger_extended(pts, 18, 20, palm_len)

        idx_curled = self._finger_curled(pts, 6, 8, palm_len)
        mid_curled = self._finger_curled(pts, 10, 12, palm_len)
        ring_curled = self._finger_curled(pts, 14, 16, palm_len)
        pinky_curled = self._finger_curled(pts, 18, 20, palm_len)

        pinch_dist = round(_dist(pts[4], pts[8]) / palm_len, 4)
        thumb_spread = _dist(pts[4], pts[17]) / palm_len
        thumb_tucked = _dist(pts[4], pts[5]) <= palm_len * 0.85 or thumb_spread <= 0.78
        four_fingers_down = idx_curled and mid_curled and ring_curled and pinky_curled
        is_closed_fist = four_fingers_down and (
            thumb_tucked or _dist(pts[4], pts[9]) <= palm_len * 0.95
        )

        # Evaluate anatomical clenched fist BEFORE pinch so a fist with thumb resting
        # near the curled index tip can never false-trigger a pinch or volume change.
        if four_fingers_down:
            if is_closed_fist:
                return self._classify_closed_fist(
                    now=now,
                    confidence=confidence,
                    pinch_dist=pinch_dist,
                    handedness=handedness,
                )
            self._fist_start_ts = None
            was_pinch_engaged = self._pinch_engaged
            self._pinch_start_ts = None
            self._pinch_engaged = False
            self._smoothed_pinch_y = None
            if was_pinch_engaged:
                self._media_cooldown_until = max(
                    self._media_cooldown_until,
                    now + self.media_cooldown_s,
                )
            return GestureClassification(
                gesture="hand",
                confidence=float(confidence),
                pinch_distance=pinch_dist,
                handedness=handedness,
            )

        # 1. Dual-threshold pinch hysteresis (engage < release) -> Smooth continuous volume control
        pinch_threshold = (
            self.pinch_release_threshold if self._pinch_engaged else self.pinch_engage_threshold
        )
        if pinch_dist <= pinch_threshold:
            self._palm_start_ts = None
            self._fist_start_ts = None
            self._index_trail.clear()
            if self._pinch_start_ts is None:
                self._pinch_start_ts = now
            raw_mid_y = (pts[4][1] + pts[8][1]) * 0.5
            if self._smoothed_pinch_y is None:
                self._smoothed_pinch_y = raw_mid_y
            else:
                self._smoothed_pinch_y += self.pinch_smoothing_alpha * (
                    raw_mid_y - self._smoothed_pinch_y
                )
            pct = self._map_vertical_to_pct(self._smoothed_pinch_y)
            action: tuple[str, dict[str, Any]] | None = None
            if (now - self._pinch_start_ts) >= self.pinch_engage_s:
                self._pinch_engaged = True
                pct_delta_ok = (
                    self._last_pinch_pct is None
                    or abs(pct - self._last_pinch_pct) >= self.pinch_deadzone_pct
                )
                if pct_delta_ok and (now - self._last_pinch_sent_ts) >= self.pinch_throttle_s:
                    self._last_pinch_pct = pct
                    self._last_pinch_sent_ts = now
                    action = ("audio.volume", {"action": "set", "level": pct})
            return GestureClassification(
                gesture="pinch" if self._pinch_engaged else "pinch_hold",
                confidence=float(confidence),
                pinch_pct=pct,
                action=action,
                pinch_distance=pinch_dist,
                handedness=handedness,
            )

        was_pinch_engaged = self._pinch_engaged
        self._pinch_start_ts = None
        self._pinch_engaged = False
        self._smoothed_pinch_y = None
        if was_pinch_engaged:
            self._media_cooldown_until = max(
                self._media_cooldown_until,
                now + self.media_cooldown_s,
            )

        # 2. Quick Index Swipe Left / Right -> Media prev/next (>= 900ms shared cooldown)
        index_pointing_only = idx_ext and mid_curled and ring_curled and pinky_curled
        if index_pointing_only and now >= self._swipe_cooldown_until and now >= self._media_cooldown_until:
            self._palm_start_ts = None
            self._fist_start_ts = None
            tip_x, tip_y = pts[8]
            self._index_trail.append((now, tip_x, tip_y))
            while self._index_trail and (now - self._index_trail[0][0]) > self.swipe_window_s:
                self._index_trail.popleft()
            if len(self._index_trail) >= 2:
                _t0, x0, y0 = self._index_trail[0]
                dx = tip_x - x0
                dy = tip_y - y0
                if abs(dx) >= self.swipe_min_dx and abs(dx) > 2.0 * abs(dy):
                    self._swipe_cooldown_until = now + self.swipe_cooldown_s
                    self._media_cooldown_until = max(
                        self._media_cooldown_until,
                        now + self.media_cooldown_s,
                    )
                    self._index_trail.clear()
                    media_act = "next" if dx > 0 else "prev"
                    return GestureClassification(
                        gesture=f"swipe_{media_act}",
                        confidence=float(confidence),
                        action=("audio.media", {"action": media_act}),
                        pinch_distance=pinch_dist,
                        handedness=handedness,
                    )
            return GestureClassification(
                gesture="point",
                confidence=float(confidence),
                pinch_distance=pinch_dist,
                handedness=handedness,
            )
        self._index_trail.clear()

        # 3. Open Palm Hold (~600ms) -> Stop TTS / Abort Listening / Cancel Confirmation / Play-Pause
        if idx_ext and mid_ext and ring_ext and pinky_ext and thumb_spread > 0.68:
            self._fist_start_ts = None
            if now < self._palm_cooldown_until:
                return GestureClassification(
                    gesture="open_palm",
                    confidence=float(confidence),
                    pinch_distance=pinch_dist,
                    handedness=handedness,
                )
            if self._palm_start_ts is None:
                self._palm_start_ts = now
            held_for = now - self._palm_start_ts
            if held_for >= self.palm_hold_s:
                self._palm_start_ts = None
                self._palm_cooldown_until = now + self.palm_cooldown_s
                if is_speaking:
                    act: tuple[str, dict[str, Any]] | None = ("tts.stop", {})
                elif is_listening:
                    act = ("listen.cancel", {})
                elif has_pending_confirm:
                    act = ("action.cancel", {})
                elif now >= self._media_cooldown_until:
                    self._media_cooldown_until = now + self.media_cooldown_s
                    act = ("audio.media", {"action": "play_pause"})
                else:
                    return GestureClassification(
                        gesture="open_palm",
                        confidence=float(confidence),
                        pinch_distance=pinch_dist,
                        handedness=handedness,
                    )
                return GestureClassification(
                    gesture="palm_hold",
                    confidence=float(confidence),
                    action=act,
                    pinch_distance=pinch_dist,
                    handedness=handedness,
                )
            return GestureClassification(
                gesture="open_palm",
                confidence=float(confidence),
                pinch_distance=pinch_dist,
                handedness=handedness,
            )
        self._palm_start_ts = None
        self._fist_start_ts = None

        return GestureClassification(
            gesture="hand",
            confidence=float(confidence),
            pinch_distance=pinch_dist,
            handedness=handedness,
        )


class _MediaPipeHandDetector:
    """Thin adapter supporting MediaPipe Tasks HandLandmarker (>=1.x) or mp.solutions.hands."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        *,
        min_detection_confidence: float = 0.40,
        min_presence_confidence: float = 0.40,
        min_tracking_confidence: float = 0.40,
    ) -> None:
        import mediapipe as mp  # lazy import so startup/tests require zero camera deps

        self._mp = mp
        self._mode = ""
        self._detector: Any = None
        self._last_ts_ms = 0
        det_conf = max(0.1, min(0.95, float(min_detection_confidence)))
        pres_conf = max(0.1, min(0.95, float(min_presence_confidence)))
        trk_conf = max(0.1, min(0.95, float(min_tracking_confidence)))

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._mode = "solutions"
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=det_conf,
                min_tracking_confidence=trk_conf,
            )
            return

        if hasattr(mp, "tasks"):
            from mediapipe.tasks.python import core as mp_core
            from mediapipe.tasks.python import vision as mp_vision

            resolved = os.path.abspath(model_path)
            if not os.path.isfile(resolved):
                raise FileNotFoundError(
                    f"MediaPipe hand model missing at '{model_path}'. "
                    "Download hand_landmarker.task into models/."
                )
            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_core.base_options.BaseOptions(model_asset_path=resolved),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=det_conf,
                min_hand_presence_confidence=pres_conf,
                min_tracking_confidence=trk_conf,
            )
            self._mode = "tasks"
            self._detector = mp_vision.HandLandmarker.create_from_options(opts)
            return

        raise RuntimeError("Installed mediapipe package provides neither solutions.hands nor tasks.HandLandmarker.")

    def detect_rgb(
        self, rgb_frame: Any, timestamp_ms: int
    ) -> tuple[list[list[float]] | None, float, str]:
        rgb_ready = _ensure_contiguous_rgb(rgb_frame)
        if self._mode == "solutions":
            res = self._detector.process(rgb_ready)
            multi = getattr(res, "multi_hand_landmarks", None)
            if not multi or len(multi) < 1:
                return None, 0.0, "Unknown"
            raw_lms = getattr(multi[0], "landmark", None) or []
            if len(raw_lms) < 21:
                return None, 0.0, "Unknown"
            pts = [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in raw_lms[:21]]
            conf = 0.9
            handed_label = "Unknown"
            try:
                handed = getattr(res, "multi_handedness", None)
                if handed and len(handed) > 0:
                    cls_list = getattr(handed[0], "classification", None)
                    if cls_list and len(cls_list) > 0:
                        cls0 = cls_list[0]
                        score_val = getattr(cls0, "score", 0.9)
                        conf = float(score_val) if score_val is not None else 0.9
                        raw_lbl = str(getattr(cls0, "label", "") or "").strip()
                        if raw_lbl:
                            handed_label = raw_lbl
            except (AttributeError, IndexError, TypeError, ValueError):
                pass
            return pts, round(conf, 3), handed_label

        ts_ms = max(self._last_ts_ms + 1, int(timestamp_ms))
        self._last_ts_ms = ts_ms
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_ready)
        res = self._detector.detect_for_video(mp_img, ts_ms)
        hands = getattr(res, "hand_landmarks", None)
        if not hands or len(hands) < 1 or len(hands[0]) < 21:
            return None, 0.0, "Unknown"
        pts = [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in hands[0][:21]]
        conf = 0.9
        handed_label = "Unknown"
        try:
            handed = getattr(res, "handedness", None)
            if handed and len(handed) > 0 and handed[0]:
                cat0 = handed[0][0]
                score_val = getattr(cat0, "score", 0.9)
                conf = float(score_val) if score_val is not None else 0.9
                raw_lbl = str(
                    getattr(cat0, "category_name", "")
                    or getattr(cat0, "display_name", "")
                    or ""
                ).strip()
                if raw_lbl:
                    handed_label = raw_lbl
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        return pts, round(conf, 3), handed_label

    def close(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None


class VisionGestureEngine:
    """Opt-in webcam capture + 21-landmark detector streaming to EventBus."""

    def __init__(
        self,
        bus: EventBus,
        *,
        on_action: Callable[[str, dict[str, Any]], None] | None = None,
        on_has_pending_confirm: Callable[[], bool] | None = None,
        classifier: GestureClassifier | None = None,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        target_fps: float = 20.0,
        emit_hz: float = 20.0,
        model_path: str = DEFAULT_MODEL_PATH,
        show_feed: bool = False,
        capture_factory: Callable[[int], Any] | None = None,
        detector_factory: Callable[[], Any] | None = None,
        cv2_module: Any | None = None,
    ) -> None:
        self.bus = bus
        self._on_action = on_action
        self._on_has_pending_confirm = on_has_pending_confirm
        self.classifier = classifier or GestureClassifier()
        self.camera_index = int(camera_index)
        self.frame_width = max(160, int(frame_width))
        self.frame_height = max(120, int(frame_height))
        self.target_fps = max(5.0, min(30.0, float(target_fps)))
        self.emit_interval_s = 1.0 / max(5.0, min(20.0, float(emit_hz)))
        self.model_path = model_path
        self._capture_factory = capture_factory
        self._detector_factory = detector_factory
        self._cv2_override = cv2_module

        self._lock = threading.Lock()
        self._session_stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False
        self._camera_ok = False
        self._show_feed = bool(show_feed)
        self._fps = 0.0
        self._last_error: str | None = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def get_state_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "camera_ok": self._camera_ok,
                "fps": round(self._fps, 1),
                "show_feed": self._show_feed,
                "error": self._last_error,
            }

    def set_show_feed(self, enabled: bool) -> dict[str, Any]:
        """Toggle lightweight JPEG preview encoding while Vision is active."""
        with self._lock:
            self._show_feed = bool(enabled)
        self._emit_vision_state()
        return self.get_state_payload()

    def set_enabled(self, enabled: bool, *, show_feed: bool | None = None) -> dict[str, Any]:
        """Enable or disable webcam tracking strictly on explicit opt-in."""
        if show_feed is not None:
            with self._lock:
                self._show_feed = bool(show_feed)
        if enabled:
            return self.start()
        return self.stop()

    def start(self) -> dict[str, Any]:
        """Open camera & start worker daemon; degrades cleanly if deps/webcam absent."""
        with self._lock:
            if self._active and self._thread is not None and self._thread.is_alive():
                return self.get_state_payload()
            old_thread = self._thread

        if old_thread is not None and old_thread.is_alive() and threading.current_thread() is not old_thread:
            old_thread.join(timeout=1.5)

        session_stop = threading.Event()
        self.classifier.reset()

        cv2_mod = self._cv2_override
        if cv2_mod is None and (self._capture_factory is None or self._detector_factory is None):
            try:
                import cv2 as real_cv2  # type: ignore

                cv2_mod = real_cv2
            except ImportError:
                err = "opencv-python is not installed in this environment."
                return self._fail_inactive(err)

        try:
            detector = (
                self._detector_factory()
                if self._detector_factory is not None
                else _MediaPipeHandDetector(model_path=self.model_path)
            )
        except Exception as exc:
            return self._fail_inactive(f"Hand landmark model unavailable: {exc}")

        try:
            cap = (
                self._capture_factory(self.camera_index)
                if self._capture_factory is not None
                else self._open_default_capture(cv2_mod, self.camera_index)
            )
        except Exception as exc:
            self._close_detector(detector)
            return self._fail_inactive(f"Webcam could not be opened: {exc}")

        if cap is None or not cap.isOpened():
            self._release_capture(cap)
            self._close_detector(detector)
            return self._fail_inactive("No webcam device available.")

        if hasattr(cap, "set"):
            try:
                fourcc_fn = getattr(cv2_mod, "VideoWriter_fourcc", None) if cv2_mod else None
                fourcc_prop = getattr(cv2_mod, "CAP_PROP_FOURCC", None) if cv2_mod else None
                if fourcc_fn is not None and fourcc_prop is not None:
                    cap.set(fourcc_prop, fourcc_fn(*"MJPG"))
                buf_prop = getattr(cv2_mod, "CAP_PROP_BUFFERSIZE", None) if cv2_mod else None
                if buf_prop is not None:
                    cap.set(buf_prop, 1)
                fps_prop = getattr(cv2_mod, "CAP_PROP_FPS", None) if cv2_mod else None
                if fps_prop is not None:
                    cap.set(fps_prop, 30)
                width_prop = getattr(cv2_mod, "CAP_PROP_FRAME_WIDTH", 3) if cv2_mod else 3
                height_prop = getattr(cv2_mod, "CAP_PROP_FRAME_HEIGHT", 4) if cv2_mod else 4
                cap.set(width_prop, self.frame_width)
                cap.set(height_prop, self.frame_height)
            except Exception:
                pass

        with self._lock:
            self._session_stop_event = session_stop
            self._active = True
            self._camera_ok = True
            self._fps = 0.0
            self._last_error = None
            th = threading.Thread(
                target=self._worker_loop,
                args=(cap, detector, cv2_mod, session_stop),
                name="VictorVision",
                daemon=True,
            )
            self._thread = th

        self._emit_vision_state()
        th.start()
        return self.get_state_payload()

    def stop(self, *, wait: bool = True, join_timeout_s: float = 0.5) -> dict[str, Any]:
        """Signal stop and emit VISION_STATE immediately; release webcam inside worker thread."""
        with self._lock:
            stop_ev = self._session_stop_event
            stop_ev.set()
            th = self._thread
            self._thread = None
            self._active = False
            self._camera_ok = False
            self._fps = 0.0
            self._last_error = None

        self.classifier.reset()
        self._emit_vision_state()
        self.bus.emit(
            EventType.HAND_LANDMARKS,
            {
                "detected": False,
                "landmarks": [],
                "handedness": "Unknown",
                "pinch_distance": None,
                "gesture": "none",
                "confidence": 0.0,
                "pinch_pct": None,
                "frame_b64": None,
            },
            record_history=False,
        )

        if wait and th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=max(0.05, float(join_timeout_s)))

        return self.get_state_payload()

    @staticmethod
    def _encode_jpeg_b64(cv2_mod: Any, bgr_frame: Any) -> str | None:
        if cv2_mod is None or bgr_frame is None:
            return None
        try:
            resize_fn = getattr(cv2_mod, "resize", None)
            imencode_fn = getattr(cv2_mod, "imencode", None)
            if resize_fn is None or imencode_fn is None:
                return None
            small = resize_fn(bgr_frame, (320, 180))
            qual_flag = int(getattr(cv2_mod, "IMWRITE_JPEG_QUALITY", 1))
            ok, encoded = imencode_fn(".jpg", small, [qual_flag, 55])
            if not ok or encoded is None:
                return None
            raw_bytes = encoded.tobytes() if hasattr(encoded, "tobytes") else bytes(encoded)
            return base64.b64encode(raw_bytes).decode("ascii")
        except Exception:
            return None

    def _fail_inactive(self, error_msg: str) -> dict[str, Any]:
        with self._lock:
            self._active = False
            self._camera_ok = False
            self._fps = 0.0
            self._last_error = error_msg
        self._emit_vision_state()
        self.bus.emit(EventType.ERROR, {"source": "vision", "message": error_msg})
        return self.get_state_payload()

    def _emit_vision_state(self) -> None:
        self.bus.emit(EventType.VISION_STATE, self.get_state_payload())

    @staticmethod
    def _open_default_capture(cv2_mod: Any, index: int) -> Any:
        if sys.platform == "win32" and hasattr(cv2_mod, "CAP_DSHOW"):
            cap = cv2_mod.VideoCapture(index, cv2_mod.CAP_DSHOW)
            if cap is not None and cap.isOpened():
                return cap
            VisionGestureEngine._release_capture(cap)
        return cv2_mod.VideoCapture(index)

    @staticmethod
    def _release_capture(cap: Any) -> None:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    @staticmethod
    def _close_detector(detector: Any) -> None:
        if detector is not None and hasattr(detector, "close"):
            try:
                detector.close()
            except Exception:
                pass

    def _worker_loop(
        self, cap: Any, detector: Any, cv2_mod: Any, stop_event: threading.Event
    ) -> None:
        frame_period = 1.0 / self.target_fps
        last_emit = 0.0
        last_fps_emit = time.monotonic()
        last_emitted_fps = -1.0
        last_warn_ts = 0.0
        fps_timestamps: collections.deque[float] = collections.deque(maxlen=20)
        consecutive_read_failures = 0
        consecutive_detect_failures = 0

        try:
            while not stop_event.is_set():
                loop_start = time.monotonic()
                try:
                    ok, frame = cap.read()
                except Exception as exc:
                    now_err = time.monotonic()
                    if (now_err - last_warn_ts) >= 5.0:
                        logger.warning("[VisionGestureEngine] Camera read exception: %s", exc)
                        last_warn_ts = now_err
                    ok, frame = False, None

                if stop_event.is_set():
                    break
                if not ok or frame is None:
                    consecutive_read_failures += 1
                    if consecutive_read_failures < 12:
                        stop_event.wait(0.03)
                        continue
                    err_msg = "Camera stream ended unexpectedly."
                    with self._lock:
                        self._active = False
                        self._camera_ok = False
                        self._fps = 0.0
                        self._last_error = err_msg
                    self._emit_vision_state()
                    self.bus.emit(
                        EventType.ERROR,
                        {"source": "vision", "message": err_msg},
                    )
                    break
                consecutive_read_failures = 0

                try:
                    frame_mirrored, rgb = _prepare_rgb_frame(frame, cv2_mod, max_width=640)
                    ts_ms = _next_monotonic_ts_ms()
                    raw_det = detector.detect_rgb(rgb, ts_ms)
                    if not isinstance(raw_det, (tuple, list)):
                        raise TypeError(f"Unexpected detector return type: {type(raw_det).__name__}")
                    if len(raw_det) >= 3:
                        landmarks, confidence, handedness = raw_det[0], raw_det[1], str(raw_det[2])
                    elif len(raw_det) >= 2:
                        landmarks, confidence = raw_det[0], raw_det[1]
                        handedness = "Unknown"
                    else:
                        raise ValueError("Detector returned fewer than 2 items.")
                    consecutive_detect_failures = 0
                except Exception as exc:
                    consecutive_detect_failures += 1
                    now_err = time.monotonic()
                    if (now_err - last_warn_ts) >= 5.0:
                        logger.warning("[VisionGestureEngine] Hand detection error: %s", exc)
                        last_warn_ts = now_err
                    if consecutive_detect_failures >= 5:
                        err_msg = f"Hand detector failed: {exc}"
                        with self._lock:
                            self._active = False
                            self._camera_ok = False
                            self._fps = 0.0
                            self._last_error = err_msg
                        self._emit_vision_state()
                        self.bus.emit(EventType.ERROR, {"source": "vision", "message": err_msg})
                        break
                    stop_event.wait(0.02)
                    continue

                now = time.monotonic()
                cur_state = self.bus.current_state
                speaking = cur_state == AssistantState.SPEAKING
                listening = cur_state == AssistantState.LISTENING
                pending_confirm = (
                    bool(self._on_has_pending_confirm())
                    if self._on_has_pending_confirm is not None
                    else False
                )
                result = self.classifier.update(
                    landmarks,
                    now=now,
                    is_speaking=speaking,
                    is_listening=listening,
                    has_pending_confirm=pending_confirm,
                    confidence=confidence,
                    handedness=handedness,
                )

                if result.action is not None and not stop_event.is_set():
                    intent, args = result.action
                    if intent in ALLOWED_GESTURE_INTENTS:
                        self.bus.emit(
                            EventType.GESTURE_DETECTED,
                            {
                                "gesture": result.gesture,
                                "confidence": result.confidence,
                                "intent": intent,
                                "pinch_pct": result.pinch_pct,
                                "pinch_distance": result.pinch_distance,
                                "handedness": result.handedness,
                            },
                        )
                        if self._on_action is not None:
                            try:
                                self._on_action(intent, args)
                            except Exception as exc:
                                logger.warning("[VisionGestureEngine] Gesture action failed: %s", exc)

                fps_timestamps.append(now)
                cur_fps = 0.0
                if len(fps_timestamps) >= 2:
                    span = max(1e-3, fps_timestamps[-1] - fps_timestamps[0])
                    cur_fps = min(60.0, (len(fps_timestamps) - 1) / span)
                if cur_fps > 0.0:
                    with self._lock:
                        self._fps = cur_fps

                if (
                    len(fps_timestamps) >= 2
                    and not stop_event.is_set()
                    and (now - last_fps_emit >= 0.50 or abs(cur_fps - last_emitted_fps) >= 2.0)
                ):
                    last_fps_emit = now
                    last_emitted_fps = cur_fps
                    self._emit_vision_state()

                if (now - last_emit) >= self.emit_interval_s and not stop_event.is_set():
                    last_emit = now
                    with self._lock:
                        send_feed = self._show_feed
                    frame_b64 = (
                        self._encode_jpeg_b64(cv2_mod, frame_mirrored) if send_feed else None
                    )
                    self.bus.emit(
                        EventType.HAND_LANDMARKS,
                        {
                            "detected": bool(landmarks),
                            "landmarks": landmarks or [],
                            "handedness": result.handedness,
                            "pinch_distance": result.pinch_distance,
                            "gesture": result.gesture,
                            "confidence": result.confidence,
                            "pinch_pct": result.pinch_pct,
                            "fps": round(cur_fps, 1),
                            "frame_b64": frame_b64,
                        },
                        record_history=False,
                    )

                spent = time.monotonic() - loop_start
                sleep_for = frame_period - spent
                if sleep_for > 0:
                    stop_event.wait(sleep_for)
        finally:
            self._release_capture(cap)
            self._close_detector(detector)
            with self._lock:
                if self._session_stop_event is stop_event:
                    self._active = False
                    self._camera_ok = False
                    if self._thread is threading.current_thread():
                        self._thread = None
