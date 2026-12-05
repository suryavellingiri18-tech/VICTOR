import { useState } from "react";
import { ThemeMode } from "../types/events";
import { SpecularButton } from "./SpecularButton";

interface TopHeaderProps {
  connected: boolean;
  theme: ThemeMode;
  onToggleTheme: () => void;
  archiveOpen: boolean;
  onToggleArchive: () => void;
}

export function TopHeader({
  connected,
  theme,
  onToggleTheme,
  archiveOpen,
  onToggleArchive,
}: TopHeaderProps) {
  const [logoFallback, setLogoFallback] = useState(false);

  return (
    <header className="top-header">
      <div className="header-left">
        {!logoFallback ? (
          <img
            src="/victor-logo.svg"
            alt="VICTOR"
            width={24}
            height={24}
            className="logo-img"
            onError={() => setLogoFallback(true)}
          />
        ) : (
          <span className="logo-fallback">VICTOR</span>
        )}

        <span className="brand-name">VICTOR</span>
        <span className="header-divider" aria-hidden="true" />
        <span className="status-pill">
          <span className={`status-dot ${connected ? "online" : "offline"}`} />
          <span>{connected ? "Online" : "Reconnecting"}</span>
        </span>
      </div>

      <div className="header-right">
        {/* WebGL2 SpecularButton #1 */}
        <SpecularButton
          type="button"
          theme={theme}
          className="icon-btn theme-pill"
          onClick={onToggleTheme}
          title="Switch Obsidian / Porcelain theme"
        >
          <span>{theme === "obsidian" ? "Obsidian" : "Porcelain"}</span>
        </SpecularButton>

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
}
