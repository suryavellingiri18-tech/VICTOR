import { useEffect, useMemo, useRef, useState } from "react";
import { ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

export type ClockDisplayMode = "digital" | "analog";

interface DualClockProps {
  use24h: boolean;
  theme: ThemeMode;
  onToggleFormat: () => void;
}

const CLOCK_MODE_KEY = "victor.hud.clock_mode";
const TICKS = Array.from({ length: 60 }, (_, i) => i);
const DIAL_NUMBERS = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] as const;
const WEEKDAYS_SHORT = ["S", "M", "T", "W", "T", "F", "S"] as const;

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

function getGreeting(hours24: number): string {
  if (hours24 >= 5 && hours24 < 12) return "GOOD MORNING";
  if (hours24 >= 12 && hours24 < 17) return "GOOD AFTERNOON";
  if (hours24 >= 17 && hours24 < 22) return "GOOD EVENING";
  return "GOOD NIGHT";
}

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
  const prevCharsRef = useRef<string[]>(text.split(""));
  const prevRevealSeqRef = useRef<number>(revealSeq);
  const slotRevealStartRef = useRef<Array<number | null>>([null, null, null, null, null]);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  // Trigger crisp per-digit reveal ONLY on changed numeric slots (or all slots on revealSeq bump)
  useEffect(() => {
    const nowTs = performance.now();
    const nextChars = text.split("");
    const prevChars = prevCharsRef.current;
    const fullReset = revealSeq !== prevRevealSeqRef.current;
    prevRevealSeqRef.current = revealSeq;

    for (let ci = 0; ci < 5; ci += 1) {
      if (ci === 2) continue; // colon never triggers digit-reveal sweep
      if (reducedMotion) {
        slotRevealStartRef.current[ci] = null;
      } else if (fullReset || nextChars[ci] !== prevChars[ci]) {
        slotRevealStartRef.current[ci] = nowTs;
      }
    }
    prevCharsRef.current = nextChars;
  }, [text, revealSeq, reducedMotion]);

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
    const stepDev = Math.max(5, Math.round(6.2 * dpr));
    const cssW = (totalCols * stepDev) / dpr;
    const cssH = (totalRows * stepDev) / dpr;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = totalCols * stepDev;
    canvas.height = totalRows * stepDev;

    const dotSize = Math.max(3, Math.floor(stepDev * 0.68));
    const offsetDev = Math.floor((stepDev - dotSize) / 2);

    const activeFill = theme === "obsidian" ? "#f3f4f6" : "#16181d";
    const ghostFill =
      theme === "obsidian" ? "rgba(255, 255, 255, 0.065)" : "rgba(22, 24, 29, 0.075)";

    let rafId = 0;
    const sweepMs = 340;

    const renderDots = (ts: number) => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const chars = text.split("");
      const charOffsets = [0, 6, 11, 16, 22];

      for (let r = 0; r < totalRows; r += 1) {
        for (let c = 0; c < totalCols; c += 1) {
          ctx.fillStyle = ghostFill;
          ctx.fillRect(c * stepDev + offsetDev, r * stepDev + offsetDev, dotSize, dotSize);
        }
      }

      let anyAnimating = false;

      for (let ci = 0; ci < chars.length && ci < charOffsets.length; ci += 1) {
        const ch = chars[ci];
        if (ch === ":" && !colonVisible) continue;
        const bitmap = FONT_5X7[ch];
        if (!bitmap) continue;
        const colBase = charOffsets[ci];
        const widthCols = ch === ":" ? 3 : 5;
        const shift = ch === ":" ? 1 : 0;

        let slotProgress = 1;
        const slotStart = slotRevealStartRef.current[ci];
        if (!reducedMotion && slotStart !== null) {
          slotProgress = Math.min(1, (ts - slotStart) / sweepMs);
          if (slotProgress < 1) {
            anyAnimating = true;
          } else {
            slotRevealStartRef.current[ci] = null;
          }
        }

        for (let r = 0; r < totalRows; r += 1) {
          const rowBits = bitmap[r];
          for (let col = 0; col < widthCols; col += 1) {
            const bitIndex = 4 - (col + shift);
            if (((rowBits >> bitIndex) & 1) === 0) continue;

            const threshold = (col / Math.max(1, widthCols)) * 0.68 + (r / totalRows) * 0.22;
            if (slotProgress < threshold) continue;

            const absCol = colBase + col;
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

      if (anyAnimating) {
        rafId = window.requestAnimationFrame(renderDots);
      } else {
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
  const [mode, setMode] = useState<ClockDisplayMode>(() => {
    try {
      return window.localStorage.getItem(CLOCK_MODE_KEY) === "analog" ? "analog" : "digital";
    } catch {
      return "digital";
    }
  });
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

  const weekdayUpper = now.toLocaleDateString("en-US", { weekday: "long" }).toUpperCase();
  const dayNum = String(now.getDate()).padStart(2, "0");
  const monthShort = now.toLocaleDateString("en-US", { month: "short" }).toUpperCase();
  const yearNum = now.getFullYear();
  const dateCompact = `${dayNum} ${monthShort} ${yearNum}`;
  const monthFullUpper = now.toLocaleDateString("en-US", { month: "long" }).toUpperCase();
  const greeting = getGreeting(hours24);

  const calendarCells = useMemo(() => {
    const y = now.getFullYear();
    const m = now.getMonth();
    const firstDow = new Date(y, m, 1).getDay();
    const daysInMonth = new Date(y, m + 1, 0).getDate();
    const cells: Array<number | null> = [];
    for (let i = 0; i < firstDow; i += 1) cells.push(null);
    for (let d = 1; d <= daysInMonth; d += 1) cells.push(d);
    while (cells.length % 7 !== 0) cells.push(null);
    return cells;
  }, [now.getFullYear(), now.getMonth()]);

  const todayDate = now.getDate();
  const secAngle = (seconds + ms / 1000) * 6;
  const minAngle = (minutes + seconds / 60) * 6;
  const hrAngle = ((hours24 % 12) + minutes / 60) * 30;

  const selectMode = (nextMode: ClockDisplayMode) => {
    setMode(nextMode);
    if (nextMode === "digital") {
      setRevealSeq((s) => s + 1);
    }
    try {
      window.localStorage.setItem(CLOCK_MODE_KEY, nextMode);
    } catch {
      // ignore storage errors
    }
  };

  const clockControls = (
    <div className="clock-controls-row">
      <div className="clock-mode-pill" role="group" aria-label="Clock display mode">
        <button
          type="button"
          className={`clock-pill-btn ${mode === "digital" ? "active" : ""}`}
          aria-pressed={mode === "digital"}
          onClick={() => selectMode("digital")}
        >
          Digital
        </button>
        <button
          type="button"
          className={`clock-pill-btn ${mode === "analog" ? "active" : ""}`}
          aria-pressed={mode === "analog"}
          onClick={() => selectMode("analog")}
        >
          Analog
        </button>
      </div>
      <button
        type="button"
        className="micro-toggle specular-rim"
        onClick={onToggleFormat}
        title="Toggle 12h / 24h"
      >
        {use24h ? "24h" : "12h"}
      </button>
    </div>
  );

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className={`tile clock-card mode-${mode}`}
      ariaLabel="Precision clock"
    >
      {mode === "digital" ? (
        <>
          <div className="clock-top-bar">
            <div className="clock-date-stack mono">
              <span className="clock-weekday">{weekdayUpper}</span>
              <span className="clock-date-line">{dateCompact}</span>
            </div>
            {clockControls}
          </div>

          <div className="nothing-digital-body">
            <div className="nothing-time-row">
              <DotMatrixClockCanvas
                text={`${hh}:${mm}`}
                colonVisible={colonVisible}
                theme={theme}
                revealSeq={revealSeq}
              />
              {!use24h && <span className="digital-ampm mono">{ampm}</span>}
            </div>

            <div className="nothing-greeting-row">
              <span className="nothing-greeting mono">{greeting}</span>
              <span className="nothing-crimson-dot" aria-hidden="true" />
            </div>
          </div>
        </>
      ) : (
        <div className="standby-layout">
          <div className="standby-dial-wrap">
            <svg className="standby-svg" viewBox="0 0 116 116" aria-hidden="true">
              <circle
                cx="58"
                cy="58"
                r="54"
                fill="none"
                stroke="currentColor"
                strokeOpacity="0.16"
                strokeWidth="1.15"
              />
              {TICKS.map((idx) => {
                const major = idx % 5 === 0;
                const r1 = major ? 46.2 : 49.4;
                const r2 = 53;
                const rad = ((idx * 6 - 90) * Math.PI) / 180;
                return (
                  <line
                    key={idx}
                    x1={58 + r1 * Math.cos(rad)}
                    y1={58 + r1 * Math.sin(rad)}
                    x2={58 + r2 * Math.cos(rad)}
                    y2={58 + r2 * Math.sin(rad)}
                    stroke="currentColor"
                    strokeOpacity={major ? 0.82 : 0.24}
                    strokeWidth={major ? 1.6 : 0.85}
                  />
                );
              })}
              {DIAL_NUMBERS.map((num, idx) => {
                const rad = ((idx * 30 - 90) * Math.PI) / 180;
                const rx = 58 + 36.6 * Math.cos(rad);
                const ry = 58 + 36.6 * Math.sin(rad);
                return (
                  <text
                    key={num}
                    x={rx}
                    y={ry}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill="currentColor"
                    fillOpacity="0.92"
                    fontSize="9.6"
                    fontWeight="700"
                    className="mono"
                  >
                    {num}
                  </text>
                );
              })}
              <line
                x1="58"
                y1="58"
                x2={58 + 24 * Math.sin((hrAngle * Math.PI) / 180)}
                y2={58 - 24 * Math.cos((hrAngle * Math.PI) / 180)}
                stroke="currentColor"
                strokeWidth="3.6"
                strokeLinecap="round"
              />
              <line
                x1="58"
                y1="58"
                x2={58 + 35 * Math.sin((minAngle * Math.PI) / 180)}
                y2={58 - 35 * Math.cos((minAngle * Math.PI) / 180)}
                stroke="currentColor"
                strokeWidth="2.5"
                strokeLinecap="round"
              />
              <line
                x1={58 - 8 * Math.sin((secAngle * Math.PI) / 180)}
                y1={58 + 8 * Math.cos((secAngle * Math.PI) / 180)}
                x2={58 + 44 * Math.sin((secAngle * Math.PI) / 180)}
                y2={58 - 44 * Math.cos((secAngle * Math.PI) / 180)}
                stroke="var(--accent-crimson)"
                strokeWidth="1.25"
                strokeLinecap="round"
              />
              <circle cx="58" cy="58" r="2.9" fill="var(--accent-crimson)" />
            </svg>
          </div>

          <div className="standby-right-col">
            <div className="standby-controls-bar">{clockControls}</div>
            <div className="standby-calendar" aria-label={`${monthFullUpper} calendar`}>
              <div className="standby-cal-month mono">{monthFullUpper}</div>
              <div className="standby-cal-grid standby-cal-head mono">
                {WEEKDAYS_SHORT.map((d, idx) => (
                  <span key={idx}>{d}</span>
                ))}
              </div>
              <div className="standby-cal-grid mono">
                {calendarCells.map((day, idx) => (
                  <span
                    key={idx}
                    className={`standby-cal-cell ${day === todayDate ? "today" : ""}`}
                  >
                    {day ?? ""}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </VictorGlass>
  );
}
