import { KeyboardEvent, PointerEvent, WheelEvent, useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";

interface SloshGaugeProps {
  volumePct: number | null;
  connected: boolean;
  theme: ThemeMode;
  onSetVolume: (level: number) => void;
}

const SCALE_TICKS = [100, 66, 33, 0] as const;

export function SloshGauge({
  volumePct,
  connected,
  theme,
  onSetVolume,
}: SloshGaugeProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const trackRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);
  const [draftVal, setDraftVal] = useState<number>(volumePct ?? 50);
  const [reducedMotion, setReducedMotion] = useState(false);

  const lastSendAtRef = useRef<number>(0);
  const trailingTimerRef = useRef<number | null>(null);
  const pendingSendValRef = useRef<number | null>(null);

  const themeRef = useRef(theme);
  themeRef.current = theme;

  const physRef = useRef({
    level: (volumePct ?? 50) / 100,
    targetLevel: (volumePct ?? 50) / 100,
    velocity: 0,
    tilt: 0,
    splash: 0,
    lastInputTs: 0,
    dirty: true,
  });

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    physRef.current.dirty = true;
  }, [theme]);

  useEffect(() => {
    if (!dragging && volumePct !== null) {
      setDraftVal(volumePct);
      const next = Math.max(0, Math.min(100, volumePct)) / 100;
      const delta = next - physRef.current.targetLevel;
      physRef.current.targetLevel = next;
      physRef.current.splash = Math.min(0.22, physRef.current.splash + Math.abs(delta) * 0.45);
      physRef.current.lastInputTs = performance.now();
      physRef.current.dirty = true;
    }
  }, [dragging, volumePct]);

  useEffect(() => {
    return () => {
      if (trailingTimerRef.current !== null) {
        window.clearTimeout(trailingTimerRef.current);
      }
    };
  }, []);

  const throttledSend = (level: number, force = false) => {
    const clamped = Math.max(0, Math.min(100, Math.round(level)));
    const now = performance.now();
    if (force || now - lastSendAtRef.current >= 80) {
      if (trailingTimerRef.current !== null) {
        window.clearTimeout(trailingTimerRef.current);
        trailingTimerRef.current = null;
      }
      pendingSendValRef.current = null;
      lastSendAtRef.current = now;
      onSetVolume(clamped);
      return;
    }

    pendingSendValRef.current = clamped;
    if (trailingTimerRef.current === null) {
      const wait = Math.max(10, 80 - (now - lastSendAtRef.current));
      trailingTimerRef.current = window.setTimeout(() => {
        trailingTimerRef.current = null;
        if (pendingSendValRef.current !== null) {
          const v = pendingSendValRef.current;
          pendingSendValRef.current = null;
          lastSendAtRef.current = performance.now();
          onSetVolume(v);
        }
      }, wait);
    }
  };

  // Stable canvas loop without draftVal/volumePct deps (avoids interval teardown during drag)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = 24;
    const h = 72;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    let rafId = 0;
    let lastTs = performance.now();

    const drawLiquid = (ts: number) => {
      const dt = Math.min(0.05, Math.max(0.004, (ts - lastTs) / 1000));
      lastTs = ts;
      const phys = physRef.current;
      phys.dirty = false;

      const diff = phys.targetLevel - phys.level;
      phys.velocity = (phys.velocity + diff * 18 * dt) * Math.exp(-dt / 0.22);
      phys.level += phys.velocity;
      phys.tilt *= Math.exp(-dt * 5.2);
      phys.splash *= Math.exp(-dt * 4.5);

      ctx.clearRect(0, 0, w, h);

      const r = 11;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(r, 0);
      ctx.lineTo(w - r, 0);
      ctx.quadraticCurveTo(w, 0, w, r);
      ctx.lineTo(w, h - r);
      ctx.quadraticCurveTo(w, h, w - r, h);
      ctx.lineTo(r, h);
      ctx.quadraticCurveTo(0, h, 0, h - r);
      ctx.lineTo(0, r);
      ctx.quadraticCurveTo(0, 0, r, 0);
      ctx.closePath();
      ctx.clip();

      const fillTop = h * (1 - Math.max(0, Math.min(1, phys.level)));
      const t = ts / 1000;
      const waveAmp = reducedMotion ? 0 : (0.9 + phys.splash * 14) * (phys.level > 0.01 ? 1 : 0);
      const tiltSlope = reducedMotion ? 0 : phys.tilt * 6;
      const curTheme = themeRef.current;

      const isZero = Math.round(phys.targetLevel * 100) === 0;
      const bodyFill = isZero
        ? "rgba(225, 29, 72, 0.36)"
        : curTheme === "obsidian"
          ? "rgba(229, 231, 235, 0.78)"
          : "rgba(31, 41, 55, 0.82)";
      const crestStroke = isZero
        ? "#E11D48"
        : curTheme === "obsidian"
          ? "#f4f4f6"
          : "#181A1F";

      ctx.beginPath();
      ctx.moveTo(0, h);
      for (let x = 0; x <= w; x += 2) {
        const nx = (x / w) * 2 - 1;
        const wave = Math.sin(x * 0.28 + t * 5.4) * waveAmp;
        const y = fillTop + nx * tiltSlope + wave;
        ctx.lineTo(x, y);
      }
      ctx.lineTo(w, h);
      ctx.closePath();
      ctx.fillStyle = bodyFill;
      ctx.fill();

      if (phys.level > 0.01) {
        ctx.beginPath();
        for (let x = 0; x <= w; x += 2) {
          const nx = (x / w) * 2 - 1;
          const wave = Math.sin(x * 0.28 + t * 5.4) * waveAmp;
          const y = fillTop + nx * tiltSlope + wave;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = crestStroke;
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }

      ctx.restore();

      const activeMotion =
        !reducedMotion &&
        !document.hidden &&
        (Math.abs(diff) > 0.002 ||
          Math.abs(phys.velocity) > 0.001 ||
          phys.splash > 0.005 ||
          phys.tilt > 0.01);

      if (activeMotion) {
        rafId = window.requestAnimationFrame(drawLiquid);
      } else {
        rafId = 0;
      }
    };

    const kick = () => {
      if (rafId === 0) {
        lastTs = performance.now();
        rafId = window.requestAnimationFrame(drawLiquid);
      }
    };

    drawLiquid(performance.now());
    const id = window.setInterval(() => {
      if (physRef.current.dirty || performance.now() - physRef.current.lastInputTs < 900) {
        kick();
      }
    }, 60);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.clearInterval(id);
    };
  }, [reducedMotion]);

  const applyFromClientY = (clientY: number, forceSend = false) => {
    const el = trackRef.current;
    if (!el || !connected) return;
    const rect = el.getBoundingClientRect();
    const ratio = 1 - (clientY - rect.top) / Math.max(1, rect.height);
    const pct = Math.max(0, Math.min(100, Math.round(ratio * 100)));
    const prev = physRef.current.targetLevel;
    const next = pct / 100;
    const delta = next - prev;
    physRef.current.targetLevel = next;
    physRef.current.tilt = Math.max(-0.25, Math.min(0.25, delta * 3.5));
    physRef.current.splash = Math.min(0.22, physRef.current.splash + Math.abs(delta) * 0.65);
    physRef.current.lastInputTs = performance.now();
    physRef.current.dirty = true;
    setDraftVal(pct);
    throttledSend(pct, forceSend);
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (!connected) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    applyFromClientY(e.clientY);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    applyFromClientY(e.clientY);
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    setDragging(false);
    applyFromClientY(e.clientY, true);
  };

  const handleWheel = (e: WheelEvent<HTMLDivElement>) => {
    if (!connected) return;
    const step = e.deltaY < 0 ? 4 : -4;
    const base = dragging ? draftVal : (volumePct ?? draftVal);
    const pct = Math.max(0, Math.min(100, base + step));
    setDraftVal(pct);
    physRef.current.targetLevel = pct / 100;
    physRef.current.splash = 0.14;
    physRef.current.lastInputTs = performance.now();
    physRef.current.dirty = true;
    throttledSend(pct, false);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!connected) return;
    const base = dragging ? draftVal : (volumePct ?? draftVal);
    let next: number | null = null;
    if (e.key === "ArrowUp" || e.key === "ArrowRight") next = Math.min(100, base + 5);
    else if (e.key === "ArrowDown" || e.key === "ArrowLeft") next = Math.max(0, base - 5);
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 100;
    if (next === null) return;
    e.preventDefault();
    setDraftVal(next);
    physRef.current.targetLevel = next / 100;
    physRef.current.splash = 0.16;
    physRef.current.lastInputTs = performance.now();
    physRef.current.dirty = true;
    throttledSend(next, true);
  };

  const displayed = dragging ? draftVal : volumePct;

  return (
    <div
      className={`slosh-docked ${!connected ? "disabled" : ""}`}
      aria-label="Master Volume"
    >
      <div className="slosh-body">
        <div
          ref={trackRef}
          role="slider"
          tabIndex={connected ? 0 : -1}
          aria-label="Master Volume"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={displayed ?? 0}
          className="slosh-vessel"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={() => setDragging(false)}
          onWheel={handleWheel}
          onKeyDown={handleKeyDown}
        >
          <canvas ref={canvasRef} className="slosh-canvas" aria-hidden="true" />
        </div>

        <div className="slosh-ticks mono" aria-hidden="true">
          {SCALE_TICKS.map((tick) => (
            <span key={tick}>{tick}</span>
          ))}
        </div>
      </div>

      <div
        className={`slosh-readout mono ${displayed === 0 ? "muted" : ""}`}
        title="Master Volume"
      >
        {displayed === null ? "--" : `${displayed}%`}
      </div>
    </div>
  );
}
