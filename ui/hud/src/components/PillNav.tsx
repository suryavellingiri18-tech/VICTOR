import { useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

export interface PillNavItem<T extends string = string> {
  id: T;
  label: string;
}

interface PillNavProps<T extends string = string> {
  items: ReadonlyArray<PillNavItem<T>>;
  activeId: T | null;
  theme: ThemeMode;
  onSelect: (id: T) => void;
  onSfx?: () => void;
  ariaLabel?: string;
}

export function PillNav<T extends string = string>({
  items,
  activeId,
  theme,
  onSelect,
  onSfx,
  ariaLabel = "Navigation tabs",
}: PillNavProps<T>) {
  const navRef = useRef<HTMLElement>(null);
  const btnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [hoverId, setHoverId] = useState<T | null>(null);
  const [pillGeom, setPillGeom] = useState<{ left: number; width: number; visible: boolean }>({
    left: 0,
    width: 0,
    visible: false,
  });

  const targetId = hoverId ?? activeId;

  useEffect(() => {
    const updateGeom = () => {
      const nav = navRef.current;
      const btn = targetId ? btnRefs.current[targetId] : null;
      if (!nav || !btn) {
        setPillGeom((prev) => (prev.visible ? { ...prev, visible: false } : prev));
        return;
      }
      setPillGeom({
        left: btn.offsetLeft,
        width: btn.offsetWidth,
        visible: true,
      });
    };

    updateGeom();
    window.addEventListener("resize", updateGeom);
    return () => window.removeEventListener("resize", updateGeom);
  }, [targetId, items]);

  return (
    <VictorGlass
      as="nav"
      theme={theme}
      variant="chrome"
      cornerRadius={999}
      className="pill-nav sm"
      ariaLabel={ariaLabel}
      onMouseLeave={() => setHoverId(null)}
    >
      <div ref={navRef as unknown as React.RefObject<HTMLDivElement>} className="pill-nav-inner">
        <span
          className="pill-nav-glide"
          style={{
            transform: `translateX(${pillGeom.left}px)`,
            width: `${pillGeom.width}px`,
            opacity: pillGeom.visible ? 1 : 0,
          }}
          aria-hidden="true"
        />

        {items.map((item) => {
          const isActive = activeId === item.id;
          return (
            <button
              key={item.id}
              ref={(el) => {
                btnRefs.current[item.id] = el;
              }}
              type="button"
              className={`pill-nav-btn ${isActive ? "active" : ""}`}
              onMouseEnter={() => setHoverId(item.id)}
              onClick={() => {
                onSfx?.();
                onSelect(item.id);
              }}
              aria-pressed={isActive}
            >
              <span>{item.label}</span>
              {isActive && <span className="pill-nav-dot" aria-hidden="true" />}
            </button>
          );
        })}
      </div>
    </VictorGlass>
  );
}
