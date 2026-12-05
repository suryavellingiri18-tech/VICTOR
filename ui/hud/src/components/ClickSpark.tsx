import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { ThemeMode } from "../types/events";

export interface ClickSparkHandle {
  spark: (x: number, y: number, accent?: boolean) => void;
}

interface ClickSparkProps {
  theme: ThemeMode;
  sparkSize?: number;
  sparkRadius?: number;
  duration?: number;
  sparkCount?: number;
  children: React.ReactNode;
}

interface ActiveSpark {
  x: number;
  y: number;
  start: number;
  color: string;
}

export const ClickSpark = forwardRef<ClickSparkHandle, ClickSparkProps>(
  function ClickSpark(
    {
      theme,
      sparkSize = 10,
      sparkRadius = 22,
      duration = 340,
      sparkCount = 8,
      children,
    },
    ref,
  ) {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const sparksRef = useRef<ActiveSpark[]>([]);
    const rafRef = useRef<number>(0);
    const [reducedMotion, setReducedMotion] = useState(false);

    useEffect(() => {
      const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
      if (!mq) return undefined;
      setReducedMotion(mq.matches);
      const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }, []);

    const drawLoop = () => {
      const canvas = canvasRef.current;
      if (!canvas) {
        rafRef.current = 0;
        return;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        rafRef.current = 0;
        return;
      }

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = window.innerWidth;
      const h = window.innerHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const now = performance.now();
      const alive: ActiveSpark[] = [];

      for (const s of sparksRef.current) {
        const elapsed = now - s.start;
        if (elapsed >= duration) continue;
        alive.push(s);

        const p = elapsed / duration;
        const ease = 1 - Math.pow(1 - p, 3);
        const dist = ease * sparkRadius;
        const len = sparkSize * (1 - p);

        ctx.strokeStyle = s.color;
        ctx.globalAlpha = Math.max(0, 1 - p);
        ctx.lineWidth = 1.5;
        ctx.lineCap = "round";

        for (let i = 0; i < sparkCount; i += 1) {
          const angle = (i / sparkCount) * Math.PI * 2;
          const x1 = s.x + Math.cos(angle) * dist;
          const y1 = s.y + Math.sin(angle) * dist;
          const x2 = s.x + Math.cos(angle) * (dist + len);
          const y2 = s.y + Math.sin(angle) * (dist + len);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
      }

      ctx.globalAlpha = 1;
      sparksRef.current = alive;

      if (alive.length > 0) {
        rafRef.current = window.requestAnimationFrame(drawLoop);
      } else {
        rafRef.current = 0;
      }
    };

    const spawn = (x: number, y: number, accent = false) => {
      if (reducedMotion || document.hidden) return;
      const palette =
        theme === "obsidian" ? ["#f4f4f6", "#E11D48"] : ["#181A1F", "#E11D48"];
      const color = accent ? palette[1] : palette[0];
      sparksRef.current.push({ x, y, start: performance.now(), color });
      if (rafRef.current === 0) {
        rafRef.current = window.requestAnimationFrame(drawLoop);
      }
    };

    useImperativeHandle(
      ref,
      () => ({
        spark: (x: number, y: number, accent = true) => spawn(x, y, accent),
      }),
      // eslint-disable-next-line react-hooks/exhaustive-deps
      [theme, reducedMotion],
    );

    useEffect(() => {
      const onPointerDown = (e: PointerEvent) => {
        if (e.button !== 0) return;
        const target = e.target as HTMLElement | null;
        const interactive = target?.closest(
          "button, [role='menuitem'], [role='tab'], input, [role='slider']",
        );
        if (!interactive) return;
        spawn(e.clientX, e.clientY, Boolean(interactive.closest(".danger, .accent-spark")));
      };
      window.addEventListener("pointerdown", onPointerDown, { passive: true });
      return () => {
        window.removeEventListener("pointerdown", onPointerDown);
        if (rafRef.current !== 0) {
          window.cancelAnimationFrame(rafRef.current);
          rafRef.current = 0;
        }
      };
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [theme, reducedMotion]);

    return (
      <>
        {children}
        <canvas ref={canvasRef} className="click-spark-layer" aria-hidden="true" />
      </>
    );
  },
);
