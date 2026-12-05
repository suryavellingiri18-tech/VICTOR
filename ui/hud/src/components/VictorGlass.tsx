import {
  CSSProperties,
  FormEventHandler,
  MouseEventHandler,
  PointerEventHandler,
  ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import LiquidGlass from "liquid-glass-react";
import { ThemeMode } from "../types/events";

export type VictorGlassVariant = "bento" | "chrome" | "elevated";

interface GlassPreset {
  displacementScale: number;
  blurAmount: number;
  saturation: number;
  aberrationIntensity: number;
  elasticity: number;
  cornerRadius: number;
}

const PRESETS: Record<VictorGlassVariant, GlassPreset> = {
  bento: {
    displacementScale: 44,
    blurAmount: 0.075,
    saturation: 125,
    aberrationIntensity: 1.2,
    elasticity: 0.04,
    cornerRadius: 16,
  },
  chrome: {
    displacementScale: 56,
    blurAmount: 0.08,
    saturation: 130,
    aberrationIntensity: 1.6,
    elasticity: 0.1,
    cornerRadius: 999,
  },
  elevated: {
    displacementScale: 44,
    blurAmount: 0.08,
    saturation: 130,
    aberrationIntensity: 1.2,
    elasticity: 0.02,
    cornerRadius: 16,
  },
};

let pendingResizeRaf = 0;

function scheduleLiquidGlassSync() {
  if (typeof window === "undefined" || pendingResizeRaf !== 0) return;
  pendingResizeRaf = window.requestAnimationFrame(() => {
    pendingResizeRaf = 0;
    window.dispatchEvent(new Event("resize"));
  });
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReduced(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReduced(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return reduced;
}

export interface VictorGlassProps {
  theme: ThemeMode;
  variant?: VictorGlassVariant;
  cornerRadius?: number;
  displacementScale?: number;
  blurAmount?: number;
  saturation?: number;
  aberrationIntensity?: number;
  elasticity?: number;
  as?: "div" | "section" | "nav" | "form";
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
  ariaLabel?: string;
  role?: string;
  tabIndex?: number;
  onSubmit?: FormEventHandler<HTMLFormElement>;
  onMouseLeave?: MouseEventHandler<HTMLElement>;
  onPointerDown?: PointerEventHandler<HTMLElement>;
  onPointerMove?: PointerEventHandler<HTMLElement>;
  onPointerUp?: PointerEventHandler<HTMLElement>;
  onPointerCancel?: PointerEventHandler<HTMLElement>;
}

export function VictorGlass({
  theme,
  variant = "bento",
  cornerRadius,
  displacementScale,
  blurAmount,
  saturation,
  aberrationIntensity,
  elasticity,
  as = "div",
  className = "",
  style,
  children,
  ariaLabel,
  role,
  tabIndex,
  onSubmit,
  onMouseLeave,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  onPointerCancel,
}: VictorGlassProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const lastSizeRef = useRef<{ w: number; h: number } | null>(null);
  const reducedMotion = usePrefersReducedMotion();

  const preset = PRESETS[variant];
  const resolvedRadius = cornerRadius ?? preset.cornerRadius;
  const resolvedScale = displacementScale ?? preset.displacementScale;
  const resolvedBlur = blurAmount ?? preset.blurAmount;
  const resolvedSaturation = saturation ?? preset.saturation;
  const resolvedAberration = aberrationIntensity ?? preset.aberrationIntensity;
  const resolvedElasticity = reducedMotion ? 0 : (elasticity ?? preset.elasticity);

  useEffect(() => {
    const el = hostRef.current;
    if (!el || typeof ResizeObserver === "undefined") return undefined;

    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      const w = Math.round(rect.width);
      const h = Math.round(rect.height);
      const prev = lastSizeRef.current;
      lastSizeRef.current = { w, h };
      if (prev && (Math.abs(w - prev.w) >= 2 || Math.abs(h - prev.h) >= 2)) {
        scheduleLiquidGlassSync();
      }
    });

    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const opticLayer = (
    <div className={`victor-glass-optic variant-${variant}`} data-glass-theme={theme} aria-hidden="true">
      <LiquidGlass
        mode="standard"
        overLight={false}
        cornerRadius={resolvedRadius}
        displacementScale={resolvedScale}
        blurAmount={resolvedBlur}
        saturation={resolvedSaturation}
        aberrationIntensity={resolvedAberration}
        elasticity={resolvedElasticity}
        padding="0"
        mouseContainer={hostRef}
        style={{
          position: "absolute",
          top: "50%",
          left: "50%",
          width: "100%",
          height: "100%",
        }}
      >
        <span className="victor-glass-spacer" />
      </LiquidGlass>
    </div>
  );

  const mergedClass = `victor-glass victor-glass-${variant} ${className}`.trim();

  if (as === "form") {
    return (
      <form
        ref={hostRef as unknown as React.RefObject<HTMLFormElement>}
        className={mergedClass}
        style={style}
        aria-label={ariaLabel}
        role={role}
        onSubmit={onSubmit}
        onMouseLeave={onMouseLeave as MouseEventHandler<HTMLFormElement> | undefined}
      >
        {opticLayer}
        <div className="victor-glass-content">{children}</div>
      </form>
    );
  }

  if (as === "section") {
    return (
      <section
        ref={hostRef as unknown as React.RefObject<HTMLElement>}
        className={mergedClass}
        style={style}
        aria-label={ariaLabel}
        role={role}
        tabIndex={tabIndex}
        onMouseLeave={onMouseLeave as MouseEventHandler<HTMLElement> | undefined}
      >
        {opticLayer}
        <div className="victor-glass-content">{children}</div>
      </section>
    );
  }

  if (as === "nav") {
    return (
      <nav
        ref={hostRef as unknown as React.RefObject<HTMLElement>}
        className={mergedClass}
        style={style}
        aria-label={ariaLabel}
        role={role}
        onMouseLeave={onMouseLeave as MouseEventHandler<HTMLElement> | undefined}
      >
        {opticLayer}
        <div className="victor-glass-content">{children}</div>
      </nav>
    );
  }

  return (
    <div
      ref={hostRef}
      className={mergedClass}
      style={style}
      aria-label={ariaLabel}
      role={role}
      tabIndex={tabIndex}
      onMouseLeave={onMouseLeave as MouseEventHandler<HTMLDivElement> | undefined}
      onPointerDown={onPointerDown as PointerEventHandler<HTMLDivElement> | undefined}
      onPointerMove={onPointerMove as PointerEventHandler<HTMLDivElement> | undefined}
      onPointerUp={onPointerUp as PointerEventHandler<HTMLDivElement> | undefined}
      onPointerCancel={onPointerCancel as PointerEventHandler<HTMLDivElement> | undefined}
    >
      {opticLayer}
      <div className="victor-glass-content">{children}</div>
    </div>
  );
}
