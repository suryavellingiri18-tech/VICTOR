import { memo, useEffect, useRef, useState } from "react";
import { AssistantState } from "../types/events";

export type WaveformMode = "matrix" | "needle";

interface VoiceWaveformProps {
  state: AssistantState;
  connected: boolean;
  micLevel?: number;
  mode: WaveformMode;
  onToggleMode: () => void;
  hidden?: boolean;
  paused?: boolean;
}

const MATRIX_COLS = 32;
const MATRIX_ROWS = 7;
const NEEDLE_BARS = 36;

const WEIGHTS_32 = Array.from({ length: MATRIX_COLS }, (_, idx) => {
  const norm = (idx / (MATRIX_COLS - 1)) * 2 - 1;
  const bell = Math.exp(-norm * norm * 2.1);
  return Math.max(0.24, Math.min(1, bell * (0.76 + 0.24 * Math.sin(idx * 1.4)) + 0.14));
});

const WEIGHTS_36 = Array.from({ length: NEEDLE_BARS }, (_, idx) => {
  const norm = (idx / (NEEDLE_BARS - 1)) * 2 - 1;
  const bell = Math.exp(-norm * norm * 2.4);
  return Math.max(0.18, Math.min(1, bell * (0.78 + 0.22 * Math.cos(idx * 1.3)) + 0.12));
});

export const VoiceWaveform = memo(function VoiceWaveform({
  state,
  connected,
  micLevel = 0,
  mode,
  onToggleMode,
  hidden = false,
  paused = false,
}: VoiceWaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [reducedMotion, setReducedMotion] = useState(false);

  const liveRef = useRef({ state, connected, micLevel, mode, reducedMotion, paused });
  liveRef.current = { state, connected, micLevel, mode, reducedMotion, paused };

  // Smooth amplitude buffers + 2-frame matrix peak decay trails kept outside React state
  const curLevelsRef = useRef<Float32Array>(new Float32Array(NEEDLE_BARS));
  const trail1Ref = useRef<Float32Array>(new Float32Array(MATRIX_COLS));
  const trail2Ref = useRef<Float32Array>(new Float32Array(MATRIX_COLS));

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    if (hidden) return undefined;
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const W = 288;
    const H = 34;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    let rafId = 0;
    let lastDrawTs = 0;

    const drawFrame = (ts: number) => {
      const { state: st, connected: isConn, micLevel: rmsRaw, mode: curMode, reducedMotion: rm, paused: isPaused } =
        liveRef.current;

      const isActive = isConn && (st === "LISTENING" || st === "THINKING" || st === "SPEAKING");
      const frameMinIntervalMs = isActive ? 28 : isPaused ? 120 : 48;

      if (!rm && !document.hidden && ts - lastDrawTs < frameMinIntervalMs) {
        rafId = window.requestAnimationFrame(drawFrame);
        return;
      }
      lastDrawTs = ts;

      const t = ts * 0.001;
      const rms = Math.max(0, Math.min(1, rmsRaw));
      ctx.clearRect(0, 0, W, H);

      const curLevels = curLevelsRef.current;
      const trail1 = trail1Ref.current;
      const trail2 = trail2Ref.current;

      if (curMode === "matrix") {
        // Shift 2-frame decay trails cleanly
        for (let i = 0; i < MATRIX_COLS; i += 1) {
          trail2[i] = trail1[i];
          trail1[i] = Math.max(curLevels[i], trail1[i] * 0.86);
        }

        const cellSize = 3;
        const gapX = 5;
        const gapY = 1.6;
        const stepX = cellSize + gapX;
        const totalW = MATRIX_COLS * stepX - gapX;
        const startX = (W - totalW) * 0.5;
        const totalH = MATRIX_ROWS * (cellSize + gapY) - gapY;
        const startY = (H - totalH) * 0.5;

        for (let col = 0; col < MATRIX_COLS; col += 1) {
          const weight = WEIGHTS_32[col];
          let target = 0.08;
          if (!isConn || st === "IDLE" || st === "ERROR") {
            const breathe = rm ? 0.14 : 0.12 + 0.08 * Math.sin(t * 1.8 + col * 0.25);
            target = breathe * weight;
          } else if (st === "THINKING") {
            const wave = rm ? 0.45 : 0.4 + 0.42 * Math.sin(t * 5.2 - col * 0.34);
            target = wave * weight;
          } else if (st === "LISTENING") {
            const mod = rm ? 0.5 : 0.5 + 0.5 * Math.sin(t * 7.6 + col * 0.48);
            target = (0.18 + (0.28 + rms * 0.72) * mod) * weight;
          } else {
            // SPEAKING
            const cad = rm
              ? 0.55
              : 0.46 + 0.32 * Math.sin(t * 9.8 + col * 0.55) + 0.22 * Math.cos(t * 14.2 - col * 0.38);
            target = (0.2 + (0.36 + rms * 0.64) * cad) * weight;
          }

          curLevels[col] += (target - curLevels[col]) * 0.45;
          const activeRows = Math.max(1, Math.min(MATRIX_ROWS, Math.round(curLevels[col] * MATRIX_ROWS)));
          const trailRows = Math.max(
            activeRows,
            Math.min(MATRIX_ROWS, Math.round(Math.max(trail1[col], trail2[col]) * MATRIX_ROWS)),
          );
          const centerRow = (MATRIX_ROWS - 1) / 2;
          const halfSpan = (activeRows - 1) / 2;
          const trailHalf = (trailRows - 1) / 2;

          for (let r = 0; r < MATRIX_ROWS; r += 1) {
            const distFromCenter = Math.abs(r - centerRow);
            const lit = distFromCenter <= halfSpan + 0.15;
            const trailing = !lit && distFromCenter <= trailHalf + 0.15;
            if (!lit && !trailing) {
              continue;
            }
            const x = startX + col * stepX;
            const y = startY + r * (cellSize + gapY);

            if (!isConn || st === "IDLE" || st === "ERROR") {
              ctx.fillStyle = lit ? "rgba(63, 63, 70, 0.78)" : "rgba(39, 39, 42, 0.35)";
            } else if (st === "SPEAKING") {
              const peakRatio = distFromCenter / Math.max(1, centerRow);
              ctx.fillStyle = trailing
                ? "rgba(148, 163, 184, 0.36)"
                : peakRatio < 0.45
                  ? "#F8FAFC"
                  : "#94A3B8";
            } else {
              // Crimson LED dot matrix (#FF2A2A core -> #5A0A0A outer peak / trail)
              const peakRatio = distFromCenter / Math.max(1, centerRow);
              ctx.fillStyle = trailing
                ? "rgba(90, 10, 10, 0.55)"
                : peakRatio < 0.45
                  ? "#FF2A2A"
                  : peakRatio < 0.75
                    ? "#B91C1C"
                    : "#5A0A0A";
            }
            ctx.fillRect(x, y, cellSize, cellSize);
          }
        }
      } else {
        // Precision Needle mode: razor-thin 2px symmetric bars
        const barW = 2;
        const gap = 5.5;
        const step = barW + gap;
        const totalW = NEEDLE_BARS * step - gap;
        const startX = (W - totalW) * 0.5;
        const centerY = H * 0.5;
        const maxHalfH = H * 0.42;

        for (let i = 0; i < NEEDLE_BARS; i += 1) {
          const weight = WEIGHTS_36[i];
          let target = 0.1;
          if (!isConn || st === "IDLE" || st === "ERROR") {
            const breathe = rm ? 0.16 : 0.14 + 0.08 * Math.sin(t * 1.9 + i * 0.28);
            target = breathe * weight;
          } else if (st === "THINKING") {
            const wave = rm ? 0.44 : 0.38 + 0.38 * Math.sin(t * 5.0 - i * 0.3);
            target = wave * weight;
          } else if (st === "LISTENING") {
            const wave = rm ? 0.55 : 0.5 + 0.5 * Math.sin(t * 8.1 + i * 0.45);
            target = (0.16 + (0.28 + rms * 0.72) * wave) * weight;
          } else {
            const wave = rm
              ? 0.62
              : 0.48 + 0.32 * Math.sin(t * 10.4 + i * 0.52) + 0.2 * Math.cos(t * 15.0 - i * 0.36);
            target = (0.22 + (0.34 + rms * 0.66) * wave) * weight;
          }

          curLevels[i] += (target - curLevels[i]) * 0.52;
          const halfBar = Math.max(2, curLevels[i] * maxHalfH);
          const x = Math.round(startX + i * step);

          if (!isConn || st === "IDLE" || st === "ERROR") {
            ctx.fillStyle = "rgba(82, 82, 91, 0.68)";
          } else if (st === "SPEAKING") {
            ctx.fillStyle = "rgba(241, 245, 249, 0.92)";
          } else {
            ctx.fillStyle = "#FF2A2A";
          }
          ctx.fillRect(x, centerY - halfBar, barW, halfBar * 2);
        }
      }

      if (!rm && !document.hidden) {
        rafId = window.requestAnimationFrame(drawFrame);
      } else {
        rafId = 0;
      }
    };

    const onVisibility = () => {
      window.cancelAnimationFrame(rafId);
      if (!liveRef.current.reducedMotion && !document.hidden) {
        rafId = window.requestAnimationFrame(drawFrame);
      } else {
        drawFrame(performance.now());
      }
    };

    document.addEventListener("visibilitychange", onVisibility);
    if (liveRef.current.reducedMotion) {
      drawFrame(performance.now());
    } else {
      rafId = window.requestAnimationFrame(drawFrame);
    }

    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.cancelAnimationFrame(rafId);
    };
  }, [hidden, mode, state, connected, reducedMotion]);

  if (hidden) {
    return null;
  }

  return (
    <div
      className="voice-waveform-shell"
      role="status"
      aria-label={`Voice visualizer (${mode}): ${connected ? state.toLowerCase() : "offline"}`}
    >
      <canvas ref={canvasRef} className="voice-waveform-canvas" />
      <button
        type="button"
        className="waveform-mode-toggle mono"
        onClick={onToggleMode}
        aria-pressed={mode === "matrix"}
        title={`Switch waveform mode (current: ${mode === "matrix" ? "Matrix LED" : "Precision Needle"})`}
      >
        <span className={mode === "matrix" ? "is-active" : ""}>Matrix</span>
        <span aria-hidden="true">|</span>
        <span className={mode === "needle" ? "is-active" : ""}>Needle</span>
      </button>
    </div>
  );
});
