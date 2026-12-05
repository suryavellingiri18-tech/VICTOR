import { useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";
import { CometDialLauncher } from "./CometDialLauncher";
import { GlassIconItem, GlassIcons } from "./GlassIcons";
import { SpecularButton } from "./SpecularButton";
import { VictorGlass } from "./VictorGlass";

interface QuickActionsDockProps {
  connected: boolean;
  theme: ThemeMode;
  isMuted: boolean;
  radialOpen: boolean;
  onToggleRadial: () => void;
  onCloseRadial: () => void;
  onToggleTheme: () => void;
  onToggleMute: () => void;
  onFocusCommand: () => void;
  onOpenApp: (app: string) => boolean;
  onQuickLock: () => boolean;
  onSfx?: (kind?: "tap" | "detent" | "submit") => void;
}

export function QuickActionsDock({
  connected,
  theme,
  isMuted,
  radialOpen,
  onToggleRadial,
  onCloseRadial,
  onToggleTheme,
  onToggleMute,
  onFocusCommand,
  onOpenApp,
  onQuickLock,
  onSfx,
}: QuickActionsDockProps) {
  const [confirmLock, setConfirmLock] = useState(false);
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!radialOpen && !confirmLock) return;

    const onPointerDown = (e: MouseEvent) => {
      if (!wrapRef.current) return;
      if (!wrapRef.current.contains(e.target as Node)) {
        onCloseRadial();
        setConfirmLock(false);
      }
    };

    document.addEventListener("mousedown", onPointerDown);
    return () => document.removeEventListener("mousedown", onPointerDown);
  }, [radialOpen, confirmLock, onCloseRadial]);

  const handleCloseDial = (restoreFocus = false) => {
    onCloseRadial();
    if (restoreFocus) {
      window.requestAnimationFrame(() => {
        wrapRef.current?.querySelector<HTMLButtonElement>(".radial-trigger-btn")?.focus();
      });
    }
  };

  const handleAppClick = (appId: string) => {
    onOpenApp(appId);
    onCloseRadial();
  };

  const glassItems: GlassIconItem[] = [
    {
      id: "lock",
      label: "Lock",
      title: "Lock workstation (requires confirmation)",
      disabled: !connected,
      crimson: confirmLock,
      onClick: () => {
        onSfx?.("tap");
        setConfirmLock(true);
      },
      icon: (
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <rect x="5" y="11" width="14" height="10" rx="2" />
          <path d="M8 11V7a4 4 0 0 1 8 0v4" />
        </svg>
      ),
    },
    {
      id: "mute",
      label: isMuted ? "Unmute" : "Mute",
      title: isMuted ? "Unmute audio" : "Mute audio",
      disabled: !connected,
      active: isMuted,
      crimson: isMuted,
      onClick: () => {
        onSfx?.("tap");
        onToggleMute();
      },
      icon: isMuted ? (
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <polygon points="11,5 6,9 2,9 2,15 6,15 11,19" />
          <path d="M22 9l-6 6M16 9l6 6" strokeLinecap="round" />
        </svg>
      ) : (
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <polygon points="11,5 6,9 2,9 2,15 6,15 11,19" />
          <path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13" strokeLinecap="round" />
        </svg>
      ),
    },
    {
      id: "theme",
      label: theme === "obsidian" ? "Light" : "Dark",
      title: "Toggle Obsidian / Porcelain theme",
      onClick: () => {
        onSfx?.("tap");
        onToggleTheme();
      },
      icon: (
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M6.3 17.7l-1.4 1.4M19.1 4.9l-1.4 1.4" strokeLinecap="round" />
        </svg>
      ),
    },
    {
      id: "ask",
      label: "Ask",
      title: "Focus Ask VICTOR command input",
      onClick: () => {
        onSfx?.("tap");
        onFocusCommand();
      },
      icon: (
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
        </svg>
      ),
    },
  ];

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="bento-card quick-actions-tile"
      ariaLabel="Quick Actions and App Launcher"
    >
      <div ref={wrapRef} className="quick-actions-inner">
        <div className="tile-head-row">
          <span className="tile-kicker">Quick actions</span>
        </div>

      {confirmLock ? (
        <div className="lock-confirm-bar">
          <span className="lock-confirm-text">Lock Windows workstation?</span>
          <div className="lock-confirm-actions">
            <button
              type="button"
              className="quick-pill danger specular-rim accent-spark"
              disabled={!connected}
              onClick={() => {
                onSfx?.("submit");
                onQuickLock();
                setConfirmLock(false);
              }}
            >
              Confirm lock
            </button>
            <button
              type="button"
              className="quick-pill specular-rim"
              onClick={() => setConfirmLock(false)}
            >
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="quick-actions-row">
          {/* 1 shared WebGL2 context across the 4 GlassIcons plates */}
          <GlassIcons items={glassItems} theme={theme} />

          <div className="radial-launcher-anchor">
            {/* WebGL2 SpecularButton #3 */}
            <SpecularButton
              type="button"
              theme={theme}
              variant={radialOpen ? "crimson" : "default"}
              className={`radial-trigger-btn ${radialOpen ? "active" : ""}`}
              onClick={() => {
                onSfx?.("tap");
                onToggleRadial();
              }}
              aria-expanded={radialOpen}
              aria-label="Toggle app radial launcher"
              title="App Launcher"
            >
              <svg width="16" height="16" viewBox="0 0 18 18" fill="currentColor">
                <circle cx="3" cy="3" r="1.4" />
                <circle cx="9" cy="3" r="1.4" />
                <circle cx="15" cy="3" r="1.4" />
                <circle cx="3" cy="9" r="1.4" />
                <circle cx="9" cy="9" r="1.4" />
                <circle cx="15" cy="9" r="1.4" />
                <circle cx="3" cy="15" r="1.4" />
                <circle cx="9" cy="15" r="1.4" />
                <circle cx="15" cy="15" r="1.4" />
              </svg>
            </SpecularButton>

            {radialOpen && (
              <CometDialLauncher
                connected={connected}
                theme={theme}
                onLaunch={handleAppClick}
                onClose={handleCloseDial}
                onSfx={onSfx}
              />
            )}
          </div>
        </div>
      )}
      </div>
    </VictorGlass>
  );
}
