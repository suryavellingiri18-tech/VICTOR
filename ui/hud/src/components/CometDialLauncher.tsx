import { KeyboardEvent, PointerEvent, WheelEvent, useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

export interface DialAppItem {
  id: string;
  label: string;
  short: string;
}

export const DIAL_APPS: ReadonlyArray<DialAppItem> = [
  { id: "chrome", label: "Chrome", short: "CHR" },
  { id: "vscode", label: "VS Code", short: "CODE" },
  { id: "notepad", label: "Notepad", short: "NOTE" },
  { id: "calculator", label: "Calculator", short: "CALC" },
  { id: "explorer", label: "Explorer", short: "FILE" },
  { id: "terminal", label: "Terminal", short: "TERM" },
];

interface CometDialLauncherProps {
  connected: boolean;
  theme: ThemeMode;
  onLaunch: (appId: string) => void;
  onClose: (restoreFocus?: boolean) => void;
  onSfx?: (kind?: "tap" | "detent" | "submit") => void;
}

const DIAL_SIZE = 224;
const CENTER = DIAL_SIZE / 2;
const ORBIT_RADIUS = 78;
const STEP_DEG = 360 / DIAL_APPS.length;

function wrapIdx(i: number): number {
  const n = DIAL_APPS.length;
  return ((i % n) + n) % n;
}

function shortestAngleDiff(fromDeg: number, toDeg: number): number {
  let d = ((toDeg - fromDeg + 180) % 360 + 360) % 360 - 180;
  if (d < -180) d += 360;
  return d;
}

export function CometDialLauncher({
  connected,
  theme,
  onLaunch,
  onClose,
  onSfx,
}: CometDialLauncherProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [focusedIdx, setFocusedIdx] = useState(0);
  const [reducedMotion, setReducedMotion] = useState(false);

  const draggingRef = useRef(false);
  const movedDuringDragRef = useRef(false);
  const lastDragAngleRef = useRef(0);

  const animRef = useRef({
    angleDeg: -90,
    targetDeg: -90,
    velDeg: 0,
    trailDeg: 0,
  });

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  // Focus container on mount so Arrow / Enter / Escape work immediately
  useEffect(() => {
    rootRef.current?.focus();
  }, []);

  const snapToIndex = (nextIdx: number) => {
    const idx = wrapIdx(nextIdx);
    if (idx !== focusedIdx) {
      onSfx?.("detent");
    }
    setFocusedIdx(idx);
    const desired = -90 + idx * STEP_DEG;
    const diff = shortestAngleDiff(animRef.current.angleDeg, desired);
    animRef.current.targetDeg = animRef.current.angleDeg + diff;
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = DIAL_SIZE * dpr;
    canvas.height = DIAL_SIZE * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    let rafId = 0;
    let lastTs = performance.now();

    const drawDial = (ts: number) => {
      const dt = Math.min(0.04, Math.max(0.004, (ts - lastTs) / 1000));
      lastTs = ts;
      const st = animRef.current;

      if (!draggingRef.current) {
        if (reducedMotion) {
          st.angleDeg = st.targetDeg;
          st.velDeg = 0;
          st.trailDeg = 0;
        } else {
          // Underdamped spring snap for subtle crisp bounce
          const force = (st.targetDeg - st.angleDeg) * 165;
          st.velDeg = (st.velDeg + force * dt) * Math.exp(-dt * 12);
          st.angleDeg += st.velDeg * dt;
          const targetTrail = Math.max(-72, Math.min(72, -st.velDeg * 0.14));
          st.trailDeg += (targetTrail - st.trailDeg) * (1 - Math.exp(-dt * 10));
        }
      }

      ctx.clearRect(0, 0, DIAL_SIZE, DIAL_SIZE);

      // Subtle circular orbital track
      ctx.beginPath();
      ctx.arc(CENTER, CENTER, ORBIT_RADIUS, 0, Math.PI * 2);
      ctx.strokeStyle =
        theme === "obsidian" ? "rgba(255, 255, 255, 0.10)" : "rgba(22, 24, 29, 0.12)";
      ctx.lineWidth = 1;
      ctx.stroke();

      // Trailing comet arc behind active marker (Obsidian #f4f4f6 -> #E11D48; Porcelain #181A1F -> #E11D48)
      const headRad = (st.angleDeg * Math.PI) / 180;
      const baseSweepDeg = Math.abs(st.trailDeg) > 6 ? st.trailDeg : -38;
      const tailRad = ((st.angleDeg + baseSweepDeg) * Math.PI) / 180;

      const xTail = CENTER + Math.cos(tailRad) * ORBIT_RADIUS;
      const yTail = CENTER + Math.sin(tailRad) * ORBIT_RADIUS;
      const xHead = CENTER + Math.cos(headRad) * ORBIT_RADIUS;
      const yHead = CENTER + Math.sin(headRad) * ORBIT_RADIUS;

      const grad = ctx.createLinearGradient(xTail, yTail, xHead, yHead);
      const tailRgb = theme === "obsidian" ? "244, 244, 246" : "24, 26, 31";
      grad.addColorStop(0, `rgba(${tailRgb}, 0.0)`);
      grad.addColorStop(0.5, `rgba(${tailRgb}, 0.45)`);
      grad.addColorStop(1, "#E11D48");

      ctx.beginPath();
      ctx.arc(CENTER, CENTER, ORBIT_RADIUS, tailRad, headRad, baseSweepDeg > 0);
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.6;
      ctx.lineCap = "round";
      ctx.stroke();

      // Active orbital marker dot
      ctx.beginPath();
      ctx.arc(xHead, yHead, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = "#E11D48";
      ctx.fill();

      const settled =
        !draggingRef.current &&
        (reducedMotion ||
          (Math.abs(st.targetDeg - st.angleDeg) < 0.2 &&
            Math.abs(st.velDeg) < 0.5 &&
            Math.abs(st.trailDeg) < 0.4));

      if (!settled && !document.hidden) {
        rafId = window.requestAnimationFrame(drawDial);
      } else {
        rafId = 0;
      }
    };

    const kick = () => {
      if (rafId === 0) {
        lastTs = performance.now();
        rafId = window.requestAnimationFrame(drawDial);
      }
    };

    drawDial(performance.now());
    const id = window.setInterval(() => {
      const st = animRef.current;
      if (
        draggingRef.current ||
        Math.abs(st.targetDeg - st.angleDeg) >= 0.2 ||
        Math.abs(st.velDeg) >= 0.5
      ) {
        kick();
      }
    }, 40);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.clearInterval(id);
    };
  }, [theme, focusedIdx, reducedMotion]);

  const computePointerDeg = (clientX: number, clientY: number): number | null => {
    const el = rootRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    const dx = clientX - (rect.left + rect.width / 2);
    const dy = clientY - (rect.top + rect.height / 2);
    if (Math.hypot(dx, dy) < 26) return null;
    return (Math.atan2(dy, dx) * 180) / Math.PI;
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    const deg = computePointerDeg(e.clientX, e.clientY);
    if (deg === null) return;
    draggingRef.current = true;
    movedDuringDragRef.current = false;
    lastDragAngleRef.current = deg;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    const deg = computePointerDeg(e.clientX, e.clientY);
    if (deg === null) return;
    const delta = shortestAngleDiff(lastDragAngleRef.current, deg);
    if (Math.abs(delta) > 1.5) movedDuringDragRef.current = true;
    lastDragAngleRef.current = deg;
    animRef.current.angleDeg += delta;
    animRef.current.targetDeg = animRef.current.angleDeg;
    animRef.current.trailDeg = Math.max(-72, Math.min(72, -delta * 2.5));

    const norm = (((animRef.current.angleDeg + 90) % 360) + 360) % 360;
    setFocusedIdx(wrapIdx(Math.round(norm / STEP_DEG)));
  };

  const handlePointerUp = () => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    const norm = (((animRef.current.angleDeg + 90) % 360) + 360) % 360;
    snapToIndex(Math.round(norm / STEP_DEG));
  };

  const handleWheel = (e: WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const step = e.deltaY > 0 ? 1 : -1;
    snapToIndex(focusedIdx + step);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      snapToIndex(focusedIdx + 1);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      snapToIndex(focusedIdx - 1);
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (connected) {
        onSfx?.("submit");
        onLaunch(DIAL_APPS[focusedIdx].id);
        onClose();
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onClose(true);
    }
  };

  const focusedApp = DIAL_APPS[focusedIdx];

  return (
    <div
      ref={rootRef}
      tabIndex={-1}
      className="comet-dial-popover"
      role="menu"
      aria-label="CometDial allowlisted app launcher"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={() => {
        draggingRef.current = false;
      }}
      onWheel={handleWheel}
      onKeyDown={handleKeyDown}
    >
      <VictorGlass theme={theme} variant="elevated" cornerRadius={112} className="comet-dial-glass">
        <canvas ref={canvasRef} className="comet-dial-canvas" aria-hidden="true" />

      <button
        type="button"
        disabled={!connected}
        className="comet-dial-hub specular-rim"
        onClick={() => {
          onSfx?.("submit");
          onLaunch(focusedApp.id);
          onClose();
        }}
        title={`Open ${focusedApp.label} (Enter)`}
      >
        <span className="comet-hub-app">{focusedApp.label}</span>
        <span className="comet-hub-hint">
          {connected ? (
            <>
              <span>Open</span>
              <kbd className="keycap mono">↵</kbd>
            </>
          ) : (
            "Offline"
          )}
        </span>
      </button>

      {DIAL_APPS.map((app, idx) => {
        const angleDeg = -90 + idx * STEP_DEG;
        const rad = (angleDeg * Math.PI) / 180;
        const x = Math.round(Math.cos(rad) * ORBIT_RADIUS);
        const y = Math.round(Math.sin(rad) * ORBIT_RADIUS);
        const isFocused = idx === focusedIdx;
        return (
          <button
            key={app.id}
            type="button"
            role="menuitem"
            disabled={!connected}
            className={`comet-dial-node specular-rim ${isFocused ? "focused" : ""}`}
            style={{
              transform: `translate(calc(-50% + ${x}px), calc(-50% + ${y}px))`,
            }}
            onMouseEnter={() => snapToIndex(idx)}
            onFocus={() => snapToIndex(idx)}
            onClick={() => {
              if (movedDuringDragRef.current) return;
              onSfx?.("submit");
              onLaunch(app.id);
              onClose();
            }}
            title={`Open ${app.label}`}
          >
            <span className="radial-node-short">{app.short}</span>
            <span className="radial-node-name">{app.label}</span>
          </button>
        );
      })}
      </VictorGlass>
    </div>
  );
}
