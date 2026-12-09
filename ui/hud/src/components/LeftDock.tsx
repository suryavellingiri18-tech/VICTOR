import { memo, MouseEvent, useEffect, useRef, useState } from "react";
import { BackdropMode, ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

export type DockSection =
  | "home"
  | "search"
  | "media"
  | "vision"
  | "system"
  | "archive"
  | "palette"
  | "settings";

interface LeftDockProps {
  active: DockSection;
  theme: ThemeMode;
  backdropMode: BackdropMode;
  visionActive?: boolean;
  uiSoundEnabled?: boolean;
  onSelect: (section: DockSection) => void;
  onContextAction?: (action: string) => void;
  onSfx?: () => void;
}

const BASE_SCALE = 1.0;
const MAX_SCALE = 1.32;
const INFLUENCE_PX = 96;

const ITEMS: Array<{
  id: DockSection;
  label: string;
  contextLabel: string;
  contextAction: string;
  icon: JSX.Element;
}> = [
  {
    id: "home",
    label: "Home",
    contextLabel: "Reset drawers",
    contextAction: "home",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <path d="M3 10.5L12 3l9 7.5V20a1 1 0 0 1-1 1h-5.5v-6.5h-5V21H4a1 1 0 0 1-1-1v-9.5z" />
      </svg>
    ),
  },
  {
    id: "search",
    label: "Search",
    contextLabel: "Focus command bar",
    contextAction: "search",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <circle cx="11" cy="11" r="7" />
        <path d="M20 20l-3.5-3.5" />
      </svg>
    ),
  },
  {
    id: "media",
    label: "Media",
    contextLabel: "Toggle play / pause",
    contextAction: "media_toggle",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <polygon points="8,6 19,12 8,18" />
      </svg>
    ),
  },
  {
    id: "vision",
    label: "Vision",
    contextLabel: "Toggle hand gestures",
    contextAction: "toggle_vision",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <path d="M2 12s3.8-6 10-6 10 6 10 6-3.8 6-10 6-10-6-10-6Z" />
        <circle cx="12" cy="12" r="2.8" />
      </svg>
    ),
  },
  {
    id: "system",
    label: "System",
    contextLabel: "Open bridge logs",
    contextAction: "system",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <rect x="4" y="4" width="16" height="16" rx="2" />
        <rect x="9" y="9" width="6" height="6" />
      </svg>
    ),
  },
  {
    id: "archive",
    label: "Archive",
    contextLabel: "Open session history",
    contextAction: "archive",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <rect x="3" y="4" width="18" height="4" rx="1" />
        <path d="M5 8v11a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8" />
        <path d="M10 12h4" />
      </svg>
    ),
  },
  {
    id: "palette",
    label: "Commands (Ctrl+K)",
    contextLabel: "Open Command Palette",
    contextAction: "palette",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <rect x="3" y="5" width="18" height="14" rx="2" />
        <path d="M7.5 10.5l2.5 2-2.5 2M12.5 14.5h4" />
      </svg>
    ),
  },
  {
    id: "settings",
    label: "Settings",
    contextLabel: "Switch Obsidian / Porcelain",
    contextAction: "settings",
    icon: (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
        <circle cx="12" cy="12" r="3" />
        <path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1" />
      </svg>
    ),
  },
];

export const LeftDock = memo(function LeftDock({
  active,
  theme,
  backdropMode,
  visionActive = false,
  uiSoundEnabled = true,
  onSelect,
  onContextAction,
  onSfx,
}: LeftDockProps) {
  const navRef = useRef<HTMLDivElement>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const pointerYRef = useRef<number | null>(null);
  const sizesRef = useRef<number[]>(ITEMS.map(() => BASE_SCALE));
  const [scales, setScales] = useState<number[]>(() => ITEMS.map(() => BASE_SCALE));
  const [reducedMotion, setReducedMotion] = useState(false);
  const [ctxMenu, setCtxMenu] = useState<{
    x: number;
    y: number;
    item: (typeof ITEMS)[number];
  } | null>(null);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  // Damped spring icon magnification inside fixed-width rail (prevents rail width jitter)
  useEffect(() => {
    if (reducedMotion) {
      sizesRef.current = ITEMS.map(() => BASE_SCALE);
      setScales(ITEMS.map(() => BASE_SCALE));
      return undefined;
    }

    let rafId = 0;
    let running = false;

    const step = () => {
      const py = pointerYRef.current;
      let maxDelta = 0;
      const next = sizesRef.current.map((cur, idx) => {
        let target = BASE_SCALE;
        if (py !== null) {
          const btn = itemRefs.current[idx];
          if (btn) {
            const rect = btn.getBoundingClientRect();
            const center = rect.top + rect.height / 2;
            const dist = Math.abs(py - center);
            if (dist < INFLUENCE_PX) {
              const weight = Math.cos(((dist / INFLUENCE_PX) * Math.PI) / 2);
              target = BASE_SCALE + (MAX_SCALE - BASE_SCALE) * weight * weight;
            }
          }
        }
        const updated = cur + (target - cur) * 0.24;
        maxDelta = Math.max(maxDelta, Math.abs(target - updated));
        return Math.abs(target - updated) < 0.006 ? target : updated;
      });

      sizesRef.current = next;
      setScales(next);

      if (pointerYRef.current !== null || maxDelta > 0.006) {
        rafId = window.requestAnimationFrame(step);
      } else {
        running = false;
      }
    };

    const kick = () => {
      if (!running) {
        running = true;
        rafId = window.requestAnimationFrame(step);
      }
    };

    const nav = navRef.current;
    if (!nav) return undefined;

    const onMove = (e: globalThis.MouseEvent) => {
      pointerYRef.current = e.clientY;
      kick();
    };
    const onLeave = () => {
      pointerYRef.current = null;
      kick();
    };

    nav.addEventListener("mousemove", onMove);
    nav.addEventListener("mouseleave", onLeave);
    return () => {
      window.cancelAnimationFrame(rafId);
      nav.removeEventListener("mousemove", onMove);
      nav.removeEventListener("mouseleave", onLeave);
    };
  }, [reducedMotion]);

  useEffect(() => {
    if (!ctxMenu) return undefined;
    const onDown = () => setCtxMenu(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setCtxMenu(null);
    };
    document.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [ctxMenu]);

  const handleContextMenu = (e: MouseEvent<HTMLButtonElement>, item: (typeof ITEMS)[number]) => {
    e.preventDefault();
    setCtxMenu({ x: e.clientX + 8, y: e.clientY - 12, item });
  };

  return (
    <div className="left-dock-anchor">
      {/* Top concave inverted-radius fillet joining left viewport edge */}
      <svg className="dock-fillet" viewBox="0 0 18 18" aria-hidden="true">
        <path d="M0 0 L0 18 L18 18 A18 18 0 0 1 0 0 Z" fill="currentColor" />
      </svg>

      <VictorGlass
        as="nav"
        theme={theme}
        variant="chrome"
        cornerRadius={20}
        className="left-dock"
        ariaLabel="HUD navigation"
      >
        <div ref={navRef} className="left-dock-items">
          {ITEMS.map((item, idx) => {
            const isActive = item.id === active;
            const scale = scales[idx] ?? BASE_SCALE;
            const isVisionLive = item.id === "vision" && visionActive;
            return (
              <button
                key={item.id}
                ref={(el) => {
                  itemRefs.current[idx] = el;
                }}
                type="button"
                className={`dock-item ${isActive || isVisionLive ? "active" : ""}`}
                onClick={() => {
                  onSfx?.();
                  setCtxMenu(null);
                  onSelect(item.id);
                }}
                onContextMenu={(e) => handleContextMenu(e, item)}
                title={`${item.label} (right-click for options)`}
                aria-label={item.label}
                aria-pressed={item.id === "vision" ? visionActive : undefined}
              >
                {isActive && <span className="dock-active-dot" />}
                {isVisionLive && <span className="dock-live-dot" aria-hidden="true" />}
                <span
                  className="dock-icon-wrap"
                  style={{ transform: `scale(${scale.toFixed(3)})` }}
                >
                  {item.icon}
                </span>
                <span className="dock-tooltip">{item.label}</span>
              </button>
            );
          })}
        </div>
      </VictorGlass>

      {/* Bottom concave inverted-radius fillet joining left viewport edge */}
      <svg className="dock-fillet" viewBox="0 0 18 18" aria-hidden="true">
        <path d="M0 18 L0 0 L18 0 A18 18 0 0 0 0 18 Z" fill="currentColor" />
      </svg>

      {ctxMenu && (
        <div
          className="dock-context-anchor"
          style={{ left: `${ctxMenu.x}px`, top: `${ctxMenu.y}px` }}
          onMouseDown={(e) => e.stopPropagation()}
        >
          <VictorGlass
            theme={theme}
            variant="elevated"
            cornerRadius={16}
            className="dock-context-menu"
            role="menu"
          >
            <div className="dock-ctx-head">{ctxMenu.item.label}</div>
            <button
              type="button"
              role="menuitem"
              className="dock-ctx-btn specular-rim"
              onClick={() => {
                onSfx?.();
                onContextAction?.(ctxMenu.item.contextAction);
                setCtxMenu(null);
              }}
            >
              {ctxMenu.item.contextLabel}
            </button>
            <button
              type="button"
              role="menuitem"
              className="dock-ctx-btn specular-rim"
              onClick={() => {
                onSfx?.();
                onContextAction?.("cycle_backdrop");
                setCtxMenu(null);
              }}
            >
              Backdrop: {backdropMode === "grid" ? "Grid" : "Clean"}
            </button>
            <button
              type="button"
              role="menuitem"
              className="dock-ctx-btn specular-rim"
              onClick={() => {
                onContextAction?.("toggle_sound");
                setCtxMenu(null);
              }}
            >
              UI Sound: {uiSoundEnabled ? "On" : "Off"}
            </button>
            <button
              type="button"
              role="menuitem"
              className="dock-ctx-btn specular-rim"
              onClick={() => {
                onSfx?.();
                onContextAction?.("toggle_mute");
                setCtxMenu(null);
              }}
            >
              Mute / Unmute audio
            </button>
            <div className="dock-ctx-status">
              Vision: {visionActive ? "Active" : "Standby"}
            </div>
          </VictorGlass>
        </div>
      )}
    </div>
  );
});
