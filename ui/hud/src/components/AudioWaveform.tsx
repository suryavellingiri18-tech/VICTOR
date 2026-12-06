import { useEffect, useMemo, useState } from "react";
import { AssistantState } from "../types/events";

interface AudioWaveformProps {
  state: AssistantState;
  connected: boolean;
  micLevel?: number;
  hidden?: boolean;
}

const BAR_COUNT = 32;

// Deterministic asymmetric envelope weights so bars form an organic vocal/compute silhouette
const BAR_WEIGHTS = Array.from({ length: BAR_COUNT }, (_, idx) => {
  const norm = (idx / (BAR_COUNT - 1)) * 2 - 1;
  const bell = Math.exp(-norm * norm * 2.15);
  const asym = 0.72 + 0.28 * Math.sin(idx * 1.45 + 0.6);
  return Math.max(0.22, Math.min(1, bell * asym + 0.14));
});

export function AudioWaveform({ state, connected, micLevel = 0, hidden = false }: AudioWaveformProps) {
  const active =
    !hidden &&
    connected &&
    (state === "LISTENING" || state === "THINKING" || state === "SPEAKING");
  const [phase, setPhase] = useState(0);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    if (!active || reducedMotion) return undefined;
    let rafId = 0;
    const step = (ts: number) => {
      setPhase(ts / 1000);
      rafId = window.requestAnimationFrame(step);
    };
    rafId = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(rafId);
  }, [active, reducedMotion]);

  const amplitudes = useMemo(() => {
    if (!active) return [];
    const safeMic = Math.max(0, Math.min(1, micLevel));
    return BAR_WEIGHTS.map((weight, idx) => {
      if (reducedMotion) {
        return state === "THINKING" ? 0.38 * weight : (0.45 + safeMic * 0.4) * weight;
      }
      if (state === "THINKING") {
        const ripple = 0.5 + 0.5 * Math.sin(phase * 4.4 - idx * 0.36);
        return Math.max(0.16, Math.min(0.86, (0.24 + ripple * 0.42) * weight));
      }
      if (state === "LISTENING") {
        const wave = 0.5 + 0.5 * Math.sin(phase * 6.8 + idx * 0.52);
        const energy = 0.28 + safeMic * 0.68;
        return Math.max(0.16, Math.min(1.0, (0.2 + wave * energy) * weight));
      }
      // SPEAKING cadence
      const cadence =
        0.52 +
        0.28 * Math.sin(phase * 9.2 + idx * 0.61) +
        0.2 * Math.cos(phase * 14.1 - idx * 0.42);
      return Math.max(0.18, Math.min(1.0, (0.24 + cadence * 0.68) * weight));
    });
  }, [active, micLevel, phase, reducedMotion, state]);

  if (!active) {
    return null;
  }

  const modeClass =
    state === "THINKING" ? "mode-thinking" : state === "SPEAKING" ? "mode-speaking" : "mode-listening";

  return (
    <div
      className={`audio-waveform ${modeClass}`}
      role="status"
      aria-label={`Audio waveform: ${state.toLowerCase()}`}
    >
      {amplitudes.map((amp, idx) => (
        <span
          key={idx}
          className="waveform-bar"
          style={{ height: `${Math.round(6 + amp * 22)}px` }}
        />
      ))}
    </div>
  );
}
