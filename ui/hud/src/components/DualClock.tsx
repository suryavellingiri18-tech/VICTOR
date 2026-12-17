import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { CalendarMeeting, ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

export type ClockDisplayMode = "clock" | "calendar";

interface DualClockProps {
  use24h: boolean;
  theme: ThemeMode;
  paused?: boolean;
  initialMode?: ClockDisplayMode;
  meetings?: CalendarMeeting[];
  connected?: boolean;
  onToggleFormat: () => void;
  onAddMeeting?: (dateIso: string, title: string, timeStr?: string) => boolean;
  onDeleteMeeting?: (target: { id?: number; title?: string }) => boolean;
}

const CLOCK_MODE_KEY = "victor.hud.clock_mode";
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

function toIsoDate(year: number, monthZeroIdx: number, day: number): string {
  return `${year}-${String(monthZeroIdx + 1).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function DotMatrixClockCanvas({
  text,
  colonVisible,
  theme,
  revealSeq,
  paused = false,
}: {
  text: string;
  colonVisible: boolean;
  theme: ThemeMode;
  revealSeq: number;
  paused?: boolean;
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

  useEffect(() => {
    const nowTs = performance.now();
    const nextChars = text.split("");
    const prevChars = prevCharsRef.current;
    const fullReset = revealSeq !== prevRevealSeqRef.current;
    prevRevealSeqRef.current = revealSeq;

    for (let ci = 0; ci < 5; ci += 1) {
      if (ci === 2) continue;
      if (reducedMotion || paused) {
        slotRevealStartRef.current[ci] = null;
      } else if (fullReset || nextChars[ci] !== prevChars[ci]) {
        slotRevealStartRef.current[ci] = nowTs;
      }
    }
    prevCharsRef.current = nextChars;
  }, [text, revealSeq, reducedMotion, paused]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const totalCols = 27;
    const totalRows = 7;
    const dpr = Math.max(1, Math.round(window.devicePixelRatio || 1));

    const stepDev = Math.max(6, Math.round(8.2 * dpr));
    const cssW = (totalCols * stepDev) / dpr;
    const cssH = (totalRows * stepDev) / dpr;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = totalCols * stepDev;
    canvas.height = totalRows * stepDev;

    const dotSize = Math.max(4, Math.floor(stepDev * 0.68));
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
        if (!reducedMotion && !paused && slotStart !== null) {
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
  }, [text, colonVisible, theme, revealSeq, reducedMotion, paused]);

  return (
    <canvas
      ref={canvasRef}
      className="dot-matrix-canvas"
      aria-label={`Digital time ${text}`}
    />
  );
}

export function DualClock({
  use24h,
  theme,
  paused = false,
  initialMode,
  meetings = [],
  connected = true,
  onToggleFormat,
  onAddMeeting,
  onDeleteMeeting,
}: DualClockProps) {
  const [now, setNow] = useState(() => new Date());
  const [mode, setMode] = useState<ClockDisplayMode>(() => {
    if (initialMode === "clock" || initialMode === "calendar") return initialMode;
    try {
      return window.localStorage.getItem(CLOCK_MODE_KEY) === "calendar" ? "calendar" : "clock";
    } catch {
      return "clock";
    }
  });
  const [revealSeq, setRevealSeq] = useState(0);
  const [viewYear, setViewYear] = useState(() => now.getFullYear());
  const [viewMonth, setViewMonth] = useState(() => now.getMonth());
  const [selectedDateIso, setSelectedDateIso] = useState(() =>
    toIsoDate(now.getFullYear(), now.getMonth(), now.getDate()),
  );
  const [addingMeeting, setAddingMeeting] = useState(false);
  const [draftTitle, setDraftTitle] = useState("");
  const [draftTime, setDraftTime] = useState("");

  useEffect(() => {
    if (paused) return undefined;
    const id = window.setInterval(() => setNow(new Date()), 500);
    return () => window.clearInterval(id);
  }, [paused]);

  const hours24 = now.getHours();
  const minutes = now.getMinutes();
  const seconds = now.getSeconds();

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
  const greeting = getGreeting(hours24);
  const todayIso = toIsoDate(now.getFullYear(), now.getMonth(), now.getDate());

  const meetingsByDate = useMemo(() => {
    const map = new Map<string, CalendarMeeting[]>();
    for (const item of meetings) {
      const list = map.get(item.date_iso) ?? [];
      list.push(item);
      map.set(item.date_iso, list);
    }
    return map;
  }, [meetings]);

  const calendarCells = useMemo(() => {
    const firstDow = new Date(viewYear, viewMonth, 1).getDay();
    const daysInMonth = new Date(viewYear, viewMonth + 1, 0).getDate();
    const cells: Array<{ day: number; iso: string } | null> = [];
    for (let i = 0; i < firstDow; i += 1) cells.push(null);
    for (let d = 1; d <= daysInMonth; d += 1) {
      cells.push({ day: d, iso: toIsoDate(viewYear, viewMonth, d) });
    }
    while (cells.length % 7 !== 0) cells.push(null);
    return cells;
  }, [viewYear, viewMonth]);

  const viewMonthLabel = useMemo(
    () =>
      new Date(viewYear, viewMonth, 1)
        .toLocaleDateString("en-US", { month: "short", year: "numeric" })
        .toUpperCase(),
    [viewYear, viewMonth],
  );

  const selectedMeetings = meetingsByDate.get(selectedDateIso) ?? [];
  const selectedDayShort = useMemo(() => {
    const parts = selectedDateIso.split("-");
    if (parts.length !== 3) return selectedDateIso;
    const dt = new Date(Number(parts[0]), Number(parts[1]) - 1, Number(parts[2]));
    return dt.toLocaleDateString("en-US", { day: "2-digit", month: "short" }).toUpperCase();
  }, [selectedDateIso]);

  const selectMode = (nextMode: ClockDisplayMode) => {
    setMode(nextMode);
    if (nextMode === "clock") {
      setRevealSeq((s) => s + 1);
      setAddingMeeting(false);
    }
    try {
      window.localStorage.setItem(CLOCK_MODE_KEY, nextMode);
    } catch {
      // ignore storage errors
    }
  };

  const shiftMonth = (delta: number) => {
    const dt = new Date(viewYear, viewMonth + delta, 1);
    setViewYear(dt.getFullYear());
    setViewMonth(dt.getMonth());
  };

  const handleCreateMeeting = (e: FormEvent) => {
    e.preventDefault();
    const cleanTitle = draftTitle.trim();
    if (!cleanTitle || !onAddMeeting) return;
    const ok = onAddMeeting(selectedDateIso, cleanTitle, draftTime.trim());
    if (ok) {
      setDraftTitle("");
      setDraftTime("");
      setAddingMeeting(false);
    }
  };

  const modePill = (
    <div className="clock-mode-pill" role="group" aria-label="Clock and calendar views">
      <button
        type="button"
        className={`clock-pill-btn ${mode === "clock" ? "active" : ""}`}
        aria-pressed={mode === "clock"}
        onClick={() => selectMode("clock")}
      >
        Clock
      </button>
      <button
        type="button"
        className={`clock-pill-btn ${mode === "calendar" ? "active" : ""}`}
        aria-pressed={mode === "calendar"}
        onClick={() => selectMode("calendar")}
      >
        Calendar
      </button>
    </div>
  );

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className={`tile clock-card mode-${mode}`}
      ariaLabel={mode === "clock" ? "Digital clock" : "Calendar and meetings"}
    >
      <div className="clock-stage-fixed">
        {mode === "clock" ? (
          <div className="nothing-digital-shell">
            <div className="clock-top-bar">
              <div className="clock-date-stack mono">
                <span className="clock-weekday">{weekdayUpper}</span>
                <span className="clock-date-line">{dateCompact}</span>
              </div>
              <div className="clock-controls-row">
                {modePill}
                <button
                  type="button"
                  className="micro-toggle specular-rim"
                  onClick={onToggleFormat}
                  title="Toggle 12h / 24h"
                >
                  {use24h ? "24h" : "12h"}
                </button>
              </div>
            </div>

            <div className="nothing-digital-body">
              <div className="nothing-time-row">
                <DotMatrixClockCanvas
                  text={`${hh}:${mm}`}
                  colonVisible={colonVisible}
                  theme={theme}
                  revealSeq={revealSeq}
                  paused={paused}
                />
                {!use24h && <span className="nothing-meridiem-pill mono">{ampm}</span>}
              </div>

              <div className="nothing-greeting-row">
                <span className="nothing-greeting mono">{greeting}</span>
                <span className="nothing-crimson-dot" aria-hidden="true" />
              </div>
            </div>
          </div>
        ) : (
          <div className="nothing-cal-shell">
            <div className="clock-top-bar">
              <div className="nothing-cal-nav">
                <button
                  type="button"
                  className="cal-nav-btn"
                  onClick={() => shiftMonth(-1)}
                  aria-label="Previous month"
                  title="Previous month"
                >
                  ‹
                </button>
                <span className="nothing-cal-month mono">{viewMonthLabel}</span>
                <button
                  type="button"
                  className="cal-nav-btn"
                  onClick={() => shiftMonth(1)}
                  aria-label="Next month"
                  title="Next month"
                >
                  ›
                </button>
              </div>
              {modePill}
            </div>

            <div className="nothing-cal-grid-wrap" aria-label={`${viewMonthLabel} calendar`}>
              <div className="nothing-cal-grid nothing-cal-head mono">
                {WEEKDAYS_SHORT.map((d, idx) => (
                  <span key={idx}>{d}</span>
                ))}
              </div>
              <div className="nothing-cal-grid mono">
                {calendarCells.map((cell, idx) => {
                  if (!cell) {
                    return <span key={idx} className="nothing-cal-cell empty" aria-hidden="true" />;
                  }
                  const hasMeetings = (meetingsByDate.get(cell.iso)?.length ?? 0) > 0;
                  const isToday = cell.iso === todayIso;
                  const isSelected = cell.iso === selectedDateIso;
                  return (
                    <button
                      key={cell.iso}
                      type="button"
                      className={`nothing-cal-cell ${isToday ? "today" : ""} ${isSelected ? "selected" : ""}`}
                      onClick={() => {
                        setSelectedDateIso(cell.iso);
                        setAddingMeeting(false);
                      }}
                      aria-label={`${cell.iso}${hasMeetings ? " has meetings" : ""}`}
                      aria-pressed={isSelected}
                    >
                      <span>{cell.day}</span>
                      {hasMeetings && <span className="nothing-cal-dot" aria-hidden="true" />}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="nothing-cal-drawer">
              {addingMeeting ? (
                <form className="cal-inline-form" onSubmit={handleCreateMeeting}>
                  <input
                    type="text"
                    className="cal-inline-time mono"
                    placeholder="10:30 AM"
                    value={draftTime}
                    onChange={(e) => setDraftTime(e.target.value)}
                    aria-label="Meeting time (optional)"
                    maxLength={20}
                  />
                  <input
                    type="text"
                    className="cal-inline-title"
                    placeholder={`Meeting on ${selectedDayShort}...`}
                    value={draftTitle}
                    onChange={(e) => setDraftTitle(e.target.value)}
                    aria-label="Meeting title"
                    maxLength={120}
                    autoFocus
                  />
                  <button
                    type="submit"
                    className="cal-mini-btn accent"
                    disabled={!connected || !draftTitle.trim()}
                  >
                    Add
                  </button>
                  <button
                    type="button"
                    className="cal-mini-btn"
                    onClick={() => setAddingMeeting(false)}
                    aria-label="Cancel add meeting"
                  >
                    ×
                  </button>
                </form>
              ) : (
                <>
                  <div className="cal-drawer-strip">
                    <span className="cal-drawer-date mono">
                      {selectedDayShort} · {selectedMeetings.length}
                    </span>
                    <div className="cal-drawer-list">
                      {selectedMeetings.length === 0 ? (
                        <span className="cal-drawer-empty">No meetings</span>
                      ) : (
                        selectedMeetings.slice(0, 2).map((m) => (
                          <span key={m.id} className="cal-meeting-chip" title={`${m.time_str ? `${m.time_str} ` : ""}${m.title}`}>
                            {m.time_str && <strong className="mono">{m.time_str}</strong>}
                            <span className="cal-meeting-title">{m.title}</span>
                            {onDeleteMeeting && (
                              <button
                                type="button"
                                className="cal-chip-del"
                                disabled={!connected}
                                onClick={() => onDeleteMeeting({ id: m.id })}
                                aria-label={`Delete meeting ${m.title}`}
                                title="Delete meeting"
                              >
                                ×
                              </button>
                            )}
                          </span>
                        ))
                      )}
                    </div>
                    {onAddMeeting && (
                      <button
                        type="button"
                        className="cal-mini-btn"
                        disabled={!connected}
                        onClick={() => setAddingMeeting(true)}
                        title={`Add meeting on ${selectedDateIso}`}
                      >
                        +
                      </button>
                    )}
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </VictorGlass>
  );
}
