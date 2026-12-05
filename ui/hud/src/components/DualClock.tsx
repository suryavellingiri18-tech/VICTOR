import { useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

interface DualClockProps {
  use24h: boolean;
  theme: ThemeMode;
  onToggleFormat: () => void;
}

const TICKS = Array.from({ length: 60 }, (_, i) => i);

// 5x7 dot-matrix glyphs for 0-9 and ':'
const FONT_5X7: Record<string, readonly number[]> = {
  "0": [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
  "1": [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
  "2": [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
  "3": [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
  "4": [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
  "5": [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
  "6": [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
  "7": [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
  "8": [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
  "9": [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
  ":": [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
};

function DotMatrixClockCanvas({
  text,
  colonVisible,
  theme,
  revealSeq,
}: {
  text: string;
  colonVisible: boolean;
  theme: ThemeMode;
  revealSeq: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const revealStartRef = useRef<number | null>(null);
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
    revealStartRef.current = reducedMotion ? null : performance.now();
  }, [revealSeq, reducedMotion]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    // 4 digits (5 cols each) + 1 colon (3 cols centered) + 4x 1-col spacing = 27 cols x 7 rows
    const totalCols = 27;
    const totalRows = 7;
    const dpr = Math.max(1, Math.round(window.devicePixelRatio || 1));

    // Lock grid step to exact integer device pixels (zero shimmer)
    const stepDev = Math.max(4, Math.round(5.2 * dpr));
    const cssW = (totalCols * stepDev) / dpr;
    const cssH = (totalRows * stepDev) / dpr;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = totalCols * stepDev;
    canvas.height = totalRows * stepDev;

    const dotSize = Math.max(2, Math.floor(stepDev * 0.68));
    const offsetDev = Math.floor((stepDev - dotSize) / 2);

    const activeFill = theme === "obsidian" ? "#f3f4f6" : "#16181d";
    const ghostFill =
      theme === "obsidian" ? "rgba(255, 255, 255, 0.06)" : "rgba(22, 24, 29, 0.07)";

    let rafId = 0;

    const renderDots = (ts: number) => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      let revealProgress = 1;
      if (!reducedMotion && revealStartRef.current !== null) {
        revealProgress = Math.min(1, (ts - revealStartRef.current) / 450);
      }

      const chars = text.split("");
      const charOffsets = [0, 6, 11, 16, 22];

      for (let r = 0; r < totalRows; r += 1) {
        for (let c = 0; c < totalCols; c += 1) {
          ctx.fillStyle = ghostFill;
          ctx.fillRect(c * stepDev + offsetDev, r * stepDev + offsetDev, dotSize, dotSize);
        }
      }

      for (let ci = 0; ci < chars.length && ci < charOffsets.length; ci += 1) {
        const ch = chars[ci];
        if (ch === ":" && !colonVisible) continue;
        const bitmap = FONT_5X7[ch];
        if (!bitmap) continue;
        const colBase = charOffsets[ci];
        const widthCols = ch === ":" ? 3 : 5;
        const shift = ch === ":" ? 1 : 0;

        for (let r = 0; r < totalRows; r += 1) {
          const rowBits = bitmap[r];
          for (let col = 0; col < widthCols; col += 1) {
            const bitIndex = 4 - (col + shift);
            if (((rowBits >> bitIndex) & 1) === 0) continue;

            const absCol = colBase + col;
            const threshold = (absCol / totalCols) * 0.72 + (r / totalRows) * 0.18;
            if (revealProgress < threshold) continue;

            ctx.fillStyle = activeFill;
            ctx.fillRect(
              absCol * stepDev + offsetDev,
              r * stepDev + offsetDev,
              dotSize,
              dotSize,
            );
          }
        }
      }

      if (!reducedMotion && revealStartRef.current !== null && revealProgress < 1) {
        rafId = window.requestAnimationFrame(renderDots);
      } else {
        revealStartRef.current = null;
        rafId = 0;
      }
    };

    renderDots(performance.now());
    return () => window.cancelAnimationFrame(rafId);
  }, [text, colonVisible, theme, revealSeq, reducedMotion]);

  return (
    <canvas
      ref={canvasRef}
      className="dot-matrix-canvas"
      aria-label={`Digital time ${text}`}
    />
  );
}

export function DualClock({ use24h, theme, onToggleFormat }: DualClockProps) {
  const [now, setNow] = useState(() => new Date());
  const [dotMatrix, setDotMatrix] = useState(false);
  const [revealSeq, setRevealSeq] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => setNow(new Date()), 250);
    return () => window.clearInterval(id);
  }, []);

  const hours24 = now.getHours();
  const minutes = now.getMinutes();
  const seconds = now.getSeconds();
  const ms = now.getMilliseconds();

  const displayHours = use24h ? hours24 : hours24 % 12 || 12;
  const hh = String(displayHours).padStart(2, "0");
  const mm = String(minutes).padStart(2, "0");
  const ampm = hours24 >= 12 ? "PM" : "AM";
  const colonVisible = seconds % 2 === 0;

  const dateLabel = now.toLocaleDateString("en-US", {
    weekday: "short",
    month: "short",
    day: "2-digit",
  });

  const secAngle = (seconds + ms / 1000) * 6;
  const minAngle = (minutes + seconds / 60) * 6;
  const hrAngle = ((hours24 % 12) + minutes / 60) * 30;

  const toggleDotMode = () => {
    setDotMatrix((prev) => {
      const next = !prev;
      if (next) setRevealSeq((s) => s + 1);
      return next;
    });
  };

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="tile clock-card"
      ariaLabel="Precision clock"
    >
      <div className="digital-stack">
        <div className="clock-meta-row">
          <button
            type="button"
            className="micro-toggle specular-rim"
            onClick={onToggleFormat}
            title="Toggle 12h / 24h"
          >
            {use24h ? "24h" : "12h"}
          </button>
          <button
            type="button"
            className={`micro-toggle specular-rim ${dotMatrix ? "active" : ""}`}
            onClick={toggleDotMode}
            title="Toggle clean / DPR dot-matrix digits"
          >
            {dotMatrix ? "Dot" : "Std"}
          </button>
        </div>

        <div className="digital-time-slot">
          {dotMatrix ? (
            <DotMatrixClockCanvas
              text={`${hh}:${mm}`}
              colonVisible={colonVisible}
              theme={theme}
              revealSeq={revealSeq}
            />
          ) : (
            <div className="digital-time">
              {hh}:{mm}
            </div>
          )}
        </div>

        <div className="digital-sub">
          <span>{dateLabel}</span>
          {!use24h && <span className="digital-ampm">{ampm}</span>}
        </div>
      </div>

      <div className="clock-hairline" aria-hidden="true" />

      <div className="analog-slot">
        <svg className="analog-svg" viewBox="0 0 100 100" aria-hidden="true">
        <circle
          cx="50"
          cy="50"
          r="46"
          fill="none"
          stroke="currentColor"
          strokeOpacity="0.14"
          strokeWidth="1"
        />
        {TICKS.map((idx) => {
          const major = idx % 5 === 0;
          const r1 = major ? 39.5 : 42.5;
          const r2 = 45.2;
          const rad = ((idx * 6 - 90) * Math.PI) / 180;
          return (
            <line
              key={idx}
              x1={50 + r1 * Math.cos(rad)}
              y1={50 + r1 * Math.sin(rad)}
              x2={50 + r2 * Math.cos(rad)}
              y2={50 + r2 * Math.sin(rad)}
              stroke="currentColor"
              strokeOpacity={major ? 0.56 : 0.2}
              strokeWidth={major ? 1.35 : 0.85}
            />
          );
        })}
        <line
          x1="50"
          y1="50"
          x2={50 + 21 * Math.sin((hrAngle * Math.PI) / 180)}
          y2={50 - 21 * Math.cos((hrAngle * Math.PI) / 180)}
          stroke="currentColor"
          strokeWidth="2.1"
          strokeLinecap="round"
        />
        <line
          x1="50"
          y1="50"
          x2={50 + 32 * Math.sin((minAngle * Math.PI) / 180)}
          y2={50 - 32 * Math.cos((minAngle * Math.PI) / 180)}
          stroke="currentColor"
          strokeWidth="1.45"
          strokeLinecap="round"
        />
        <line
          x1="50"
          y1="50"
          x2={50 + 38 * Math.sin((secAngle * Math.PI) / 180)}
          y2={50 - 38 * Math.cos((secAngle * Math.PI) / 180)}
          stroke="#E11D48"
          strokeWidth="1.05"
          strokeLinecap="round"
        />
        <circle cx="50" cy="50" r="2.1" fill="#E11D48" />
      </svg>
      </div>
    </VictorGlass>
  );
}
