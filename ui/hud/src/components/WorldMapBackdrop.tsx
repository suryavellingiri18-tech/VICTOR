import { memo, useEffect, useRef, useState } from "react";
import { BackdropMode, OrbVisualState, ThemeMode } from "../types/events";

interface WorldMapBackdropProps {
  theme: ThemeMode;
  mode: BackdropMode;
  assistantState: OrbVisualState;
  lastSignalPulseAt: number | null;
  paused?: boolean;
}

export const WorldMapBackdrop = memo(function WorldMapBackdrop({
  theme,
  mode,
  assistantState,
  lastSignalPulseAt,
  paused = false,
}: WorldMapBackdropProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [reducedMotion, setReducedMotion] = useState(false);

  const pulseStartRef = useRef<number | null>(null);
  const lastSeenPulsePropRef = useRef<number | null>(null);
  const warpRef = useRef<number>(0);
  const resumeRef = useRef<(() => void) | null>(null);
  const stateRef = useRef({ theme, mode, assistantState, paused });
  stateRef.current = { theme, mode, assistantState, paused };

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    if (lastSignalPulseAt && lastSignalPulseAt !== lastSeenPulsePropRef.current) {
      lastSeenPulsePropRef.current = lastSignalPulseAt;
      pulseStartRef.current = performance.now();
    }
  }, [lastSignalPulseAt]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    let vw = window.innerWidth;
    let vh = window.innerHeight;
    let rafId = 0;
    let lastTs = performance.now();

    const syncViewportSize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      vw = Math.max(320, window.innerWidth);
      vh = Math.max(240, window.innerHeight);
      canvas.width = Math.round(vw * dpr);
      canvas.height = Math.round(vh * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    syncViewportSize();

    const drawAmbientContours = (tSec: number, isObsidian: boolean) => {
      // Soft slow-drifting architectural specular light ribbons behind left/center/right glass edges
      const drift = reducedMotion ? 0 : tSec * 0.24;

      const ribbons = [
        {
          x: vw * (0.17 + 0.045 * Math.sin(drift * 0.8)),
          y: vh * (0.24 + 0.055 * Math.cos(drift * 0.62)),
          rx: vw * 0.27,
          ry: vh * 0.34,
          rot: -0.35 + 0.05 * Math.sin(drift * 0.5),
          peak: isObsidian ? "rgba(216, 224, 240, 0.13)" : "rgba(255, 255, 255, 0.88)",
          mid: isObsidian ? "rgba(130, 142, 168, 0.055)" : "rgba(148, 163, 184, 0.17)",
        },
        {
          x: vw * (0.83 + 0.04 * Math.cos(drift * 0.7)),
          y: vh * (0.38 + 0.06 * Math.sin(drift * 0.55)),
          rx: vw * 0.29,
          ry: vh * 0.38,
          rot: 0.42 + 0.04 * Math.cos(drift * 0.48),
          peak: isObsidian ? "rgba(205, 214, 232, 0.11)" : "rgba(255, 255, 255, 0.82)",
          mid: isObsidian ? "rgba(116, 128, 152, 0.05)" : "rgba(156, 168, 188, 0.15)",
        },
        {
          x: vw * (0.48 + 0.06 * Math.sin(drift * 0.45 + 1.4)),
          y: vh * (0.78 + 0.04 * Math.cos(drift * 0.52)),
          rx: vw * 0.36,
          ry: vh * 0.24,
          rot: 0.08 * Math.sin(drift * 0.35),
          peak: isObsidian ? "rgba(195, 205, 224, 0.095)" : "rgba(255, 255, 255, 0.78)",
          mid: isObsidian ? "rgba(105, 118, 142, 0.04)" : "rgba(148, 163, 184, 0.13)",
        },
      ];

      for (const rb of ribbons) {
        ctx.save();
        ctx.translate(rb.x, rb.y);
        ctx.rotate(rb.rot);
        ctx.scale(1, rb.ry / Math.max(1, rb.rx));
        const g = ctx.createRadialGradient(0, 0, rb.rx * 0.06, 0, 0, rb.rx);
        g.addColorStop(0, rb.peak);
        g.addColorStop(0.45, rb.mid);
        g.addColorStop(1, "rgba(0, 0, 0, 0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(0, 0, rb.rx, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Subtle curved specular horizon arc passing behind all columns so bevel rims catch refraction
      ctx.save();
      ctx.beginPath();
      const arcOffset = Math.sin(drift * 0.4) * 14;
      ctx.moveTo(0, vh * 0.29 + arcOffset);
      ctx.bezierCurveTo(
        vw * 0.32,
        vh * 0.19 - arcOffset,
        vw * 0.68,
        vh * 0.72 + arcOffset,
        vw,
        vh * 0.58 - arcOffset,
      );
      ctx.strokeStyle = isObsidian ? "rgba(226, 232, 245, 0.075)" : "rgba(22, 24, 29, 0.055)";
      ctx.lineWidth = 1.25;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(0, vh * 0.76 - arcOffset * 0.7);
      ctx.bezierCurveTo(
        vw * 0.36,
        vh * 0.84 + arcOffset * 0.6,
        vw * 0.66,
        vh * 0.24 - arcOffset * 0.6,
        vw,
        vh * 0.34 + arcOffset * 0.7,
      );
      ctx.strokeStyle = isObsidian ? "rgba(205, 214, 232, 0.055)" : "rgba(22, 24, 29, 0.045)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();
    };

    const drawBackdrop = (ts: number) => {
      const dt = Math.min(0.05, Math.max(0.004, (ts - lastTs) / 1000));
      lastTs = ts;
      const cur = stateRef.current;
      const isObsidian = cur.theme === "obsidian";
      const inkRgb = isObsidian ? "236, 240, 246" : "22, 24, 29";

      ctx.clearRect(0, 0, vw, vh);

      const cx = vw * 0.5;
      const cy = vh * 0.45;

      drawAmbientContours(ts / 1000, isObsidian);

      if (cur.mode === "clean") {
        // Architectural meridian hairlines passing behind left/right glass rails & center stage
        const meridianAlpha = isObsidian ? 0.052 : 0.045;
        ctx.strokeStyle = `rgba(${inkRgb}, ${meridianAlpha})`;
        ctx.lineWidth = 1;

        const leftRailX = Math.round(vw * 0.24) + 0.5;
        const rightRailX = Math.round(vw * 0.76) + 0.5;
        const horizonY = Math.round(cy) + 0.5;

        ctx.beginPath();
        ctx.moveTo(leftRailX, 0);
        ctx.lineTo(leftRailX, vh);
        ctx.moveTo(rightRailX, 0);
        ctx.lineTo(rightRailX, vh);
        ctx.moveTo(0, horizonY);
        ctx.lineTo(vw, horizonY);
        ctx.stroke();

        // Concentric circular reticle rings centered on orb
        const radii = [168, 232, 308, 396];
        for (let i = 0; i < radii.length; i += 1) {
          const alpha = i % 2 === 0 ? 0.052 : 0.036;
          ctx.beginPath();
          ctx.arc(cx, cy, radii[i], 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(${inkRgb}, ${alpha})`;
          ctx.stroke();
        }

        // Precision outer degree ticks every 30deg on the 232px ring
        ctx.strokeStyle = `rgba(${inkRgb}, 0.058)`;
        for (let deg = 0; deg < 360; deg += 30) {
          const rad = (deg * Math.PI) / 180;
          const r1 = 228;
          const r2 = deg % 90 === 0 ? 242 : 235;
          ctx.beginPath();
          ctx.moveTo(cx + Math.cos(rad) * r1, cy + Math.sin(rad) * r1);
          ctx.lineTo(cx + Math.cos(rad) * r2, cy + Math.sin(rad) * r2);
          ctx.stroke();
        }

        // Restrained crimson harmonic ripple along reticle strictly on live TOOL/cloud event
        if (!reducedMotion && pulseStartRef.current !== null) {
          const elapsed = ts - pulseStartRef.current;
          const duration = 900;
          if (elapsed < duration) {
            const p = elapsed / duration;
            const rippleR = 168 + p * 145;
            ctx.beginPath();
            ctx.arc(cx, cy, rippleR, 0, Math.PI * 2);
            ctx.strokeStyle = `rgba(225, 29, 72, ${(0.28 * (1 - p)).toFixed(3)})`;
            ctx.lineWidth = 1.25;
            ctx.stroke();
          } else {
            pulseStartRef.current = null;
          }
        }
      } else {
        // Precision hairline warped grid (5-6% opacity)
        const activeGravity =
          !reducedMotion && (cur.assistantState === "THINKING" || cur.assistantState === "SPEAKING");
        const targetWarp = activeGravity ? 1 : 0;
        warpRef.current += (targetWarp - warpRef.current) * (1 - Math.exp(-dt * 4.5));
        const warp = reducedMotion ? 0 : warpRef.current;

        const cols = 30;
        const rows = 18;
        const stepX = vw / cols;
        const stepY = vh / rows;
        const phase = ts * 0.002;

        const projectGrid = (gx: number, gy: number): [number, number] => {
          const baseX = gx * stepX;
          const baseY = gy * stepY;
          if (warp <= 0.002) return [baseX, baseY];
          const dx = cx - baseX;
          const dy = cy - baseY;
          const dist = Math.hypot(dx, dy);
          const pull = warp * 22 * Math.exp(-(dist * dist) / (250 * 250)) * (0.92 + 0.08 * Math.sin(phase));
          const invDist = dist > 1 ? 1 / dist : 0;
          return [baseX + dx * invDist * pull, baseY + dy * invDist * pull];
        };

        ctx.strokeStyle = isObsidian
          ? "rgba(236, 240, 246, 0.062)"
          : "rgba(22, 24, 29, 0.055)";
        ctx.lineWidth = 1;

        for (let r = 0; r <= rows; r += 1) {
          ctx.beginPath();
          for (let c = 0; c <= cols; c += 1) {
            const [px, py] = projectGrid(c, r);
            if (c === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }

        for (let c = 0; c <= cols; c += 1) {
          ctx.beginPath();
          for (let r = 0; r <= rows; r += 1) {
            const [px, py] = projectGrid(c, r);
            if (r === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }
      }

      if (!reducedMotion && !document.hidden && !stateRef.current.paused) {
        rafId = window.requestAnimationFrame(drawBackdrop);
      } else {
        rafId = 0;
      }
    };

    const onResize = () => {
      syncViewportSize();
      window.cancelAnimationFrame(rafId);
      drawBackdrop(performance.now());
    };

    const onVisibility = () => {
      if (!document.hidden && !reducedMotion && !stateRef.current.paused && rafId === 0) {
        lastTs = performance.now();
        drawBackdrop(lastTs);
      }
    };

    resumeRef.current = () => {
      if (!stateRef.current.paused && !document.hidden && !reducedMotion && rafId === 0) {
        lastTs = performance.now();
        drawBackdrop(lastTs);
      }
    };

    window.addEventListener("resize", onResize);
    document.addEventListener("visibilitychange", onVisibility);
    drawBackdrop(performance.now());
    return () => {
      resumeRef.current = null;
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", onVisibility);
      window.cancelAnimationFrame(rafId);
    };
  }, [theme, mode, assistantState, lastSignalPulseAt, reducedMotion]);

  useEffect(() => {
    if (!paused) {
      resumeRef.current?.();
    }
  }, [paused]);

  return (
    <div className="world-map-backdrop" aria-hidden="true">
      <canvas ref={canvasRef} className="world-map-canvas" />
    </div>
  );
});
