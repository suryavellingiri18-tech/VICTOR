import {
  CSSProperties,
  FormEventHandler,
  memo,
  MouseEventHandler,
  PointerEventHandler,
  ReactNode,
} from "react";
import { ThemeMode } from "../types/events";

export type VictorGlassVariant = "bento" | "chrome" | "elevated";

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

export const VictorGlass = memo(function VictorGlass({
  theme,
  variant = "bento",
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
  const opticLayer = (
    <div
      className={`victor-glass-optic variant-${variant}`}
      data-glass-theme={theme}
      aria-hidden="true"
    />
  );

  const mergedClass = `victor-glass victor-glass-${variant} ${className}`.trim();

  if (as === "form") {
    return (
      <form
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
});
