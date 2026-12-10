import { memo, useState } from "react";
import { BridgeConnectionMode } from "../hooks/useVictorBridge";
import { HudPreset } from "../types/events";

interface TopHeaderProps {
  connected: boolean;
  connectionMode?: BridgeConnectionMode;
  preset: HudPreset;
  onChangePreset: (preset: HudPreset) => void;
  archiveOpen: boolean;
  onToggleArchive: () => void;
  isDemoMode?: boolean;
  onToggleDemoMode?: () => void;
  onOpenPalette?: () => void;
  onOpenSetup?: () => void;
  standbyMode?: boolean;
  onEnterStandby?: () => void;
}

const PRESET_OPTIONS: ReadonlyArray<{ id: HudPreset; label: string; title: string }> = [
  { id: "stealth", label: "Stealth", title: "Stealth: Obsidian + Compact" },
  { id: "focus", label: "Focus", title: "Focus: Obsidian + Focus workspace" },
  { id: "minimal", label: "Minimal", title: "Minimal: Porcelain + Compact" },
  { id: "studio", label: "Studio", title: "Studio: Porcelain + Standard bento" },
];

export const TopHeader = memo(function TopHeader({
  connected,
  connectionMode,
  preset,
  onChangePreset,
  archiveOpen,
  onToggleArchive,
  isDemoMode = false,
  onToggleDemoMode,
  onOpenPalette,
  onOpenSetup,
  standbyMode = false,
  onEnterStandby,
}: TopHeaderProps) {
  const [logoFallback, setLogoFallback] = useState(false);
  const resolvedMode: BridgeConnectionMode =
    connectionMode ?? (isDemoMode ? "demo" : connected ? "ws" : "offline");
  const statusDotClass =
    resolvedMode === "demo" ? "demo" : resolvedMode === "ws" ? "online" : "offline";
  const statusLabel =
    resolvedMode === "demo"
      ? "Demo // 616"
      : resolvedMode === "ws"
        ? "Online"
        : "Reconnecting";

  return (
    <header className="top-header">
      <div className="header-left">
        {!logoFallback ? (
          <span className="logo-mark-wrap">
            <img
              src="/victor-logo.svg"
              alt="VICTOR"
              width={27}
              height={30}
              className="logo-img"
              onError={() => setLogoFallback(true)}
            />
          </span>
        ) : (
          <span className="logo-fallback">VICTOR</span>
        )}

        <span className="brand-name">VICTOR</span>
        <span className="header-divider" aria-hidden="true" />
        <span className="status-pill">
          <span className={`status-dot ${statusDotClass}`} />
          <span>{statusLabel}</span>
        </span>
      </div>

      <div className="header-right">
        <div className="mode-switcher specular-rim" role="group" aria-label="HUD preset modes">
          {PRESET_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`mode-switch-btn ${preset === opt.id ? "active" : ""}`}
              aria-pressed={preset === opt.id}
              title={opt.title}
              onClick={() => onChangePreset(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>

        {isDemoMode && onToggleDemoMode && (
          <button
            type="button"
            className="icon-pill specular-rim active demo-active"
            onClick={onToggleDemoMode}
            title="Exit zero-install Demo Mode"
            aria-pressed="true"
          >
            Exit Demo
          </button>
        )}

        {onOpenSetup && (
          <button
            type="button"
            className="icon-pill specular-rim"
            onClick={onOpenSetup}
            title="Open VICTOR Setup & VRAM Cookbook"
          >
            Setup
          </button>
        )}

        {onEnterStandby && (
          <button
            type="button"
            className={`icon-pill specular-rim ${standbyMode ? "active" : ""}`}
            onClick={onEnterStandby}
            title="Hide HUD to grey Standby tray (~0% GPU) · Ctrl+Space to summon"
          >
            Standby
          </button>
        )}

        {onOpenPalette && (
          <button
            type="button"
            className="icon-pill specular-rim"
            onClick={onOpenPalette}
            title="Open Command Palette (Ctrl+K)"
            aria-label="Open Command Palette"
          >
            Ctrl+K
          </button>
        )}

        <button
          type="button"
          className={`icon-btn specular-rim ${archiveOpen ? "active" : ""}`}
          onClick={onToggleArchive}
          title="Toggle session archive (Esc)"
          aria-expanded={archiveOpen}
          aria-label="Toggle session archive"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
            <rect x="4" y="4" width="6.5" height="6.5" rx="1.5" />
            <rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5" />
            <rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5" />
            <rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5" />
          </svg>
        </button>
      </div>
    </header>
  );
});
