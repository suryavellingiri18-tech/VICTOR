import { memo, useEffect, useMemo, useRef, useState } from "react";
import { HudPreset, ThemeMode } from "../types/events";
import { ArchiveTab } from "./ArchiveStrip";
import { WaveformMode } from "./VoiceWaveform";

export interface CommandPaletteAction {
  id: string;
  label: string;
  category: string;
  hint?: string;
  keywords: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  theme: ThemeMode;
  preset: HudPreset;
  waveformMode: WaveformMode;
  isDemoMode: boolean;
  onClose: () => void;
  onRunPrompt: (prompt: string) => void;
  onQuickLock: () => void;
  onChangePreset: (preset: HudPreset) => void;
  onToggleTheme: () => void;
  onToggleWaveformMode: () => void;
  onToggleDemoMode: () => void;
  onClearMemory: () => void;
  onOpenArchiveTab: (tab: ArchiveTab) => void;
  onOpenSetup: () => void;
  onEnterStandby: () => void;
  onIndexRag: () => void;
}

function fuzzyScore(text: string, query: string): number {
  const q = query.trim().toLowerCase();
  if (!q) return 1;
  const target = text.toLowerCase();
  const idx = target.indexOf(q);
  if (idx !== -1) {
    return 100 - idx;
  }
  let qi = 0;
  let score = 0;
  let consecutive = 0;
  for (let ti = 0; ti < target.length && qi < q.length; ti += 1) {
    if (target[ti] === q[qi]) {
      qi += 1;
      consecutive += 1;
      score += 2 + consecutive;
    } else {
      consecutive = 0;
    }
  }
  return qi === q.length ? score : -1;
}

export const CommandPalette = memo(function CommandPalette({
  open,
  theme,
  preset,
  waveformMode,
  isDemoMode,
  onClose,
  onRunPrompt,
  onQuickLock,
  onChangePreset,
  onToggleTheme,
  onToggleWaveformMode,
  onToggleDemoMode,
  onClearMemory,
  onOpenArchiveTab,
  onOpenSetup,
  onEnterStandby,
  onIndexRag,
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) {
      setQuery("");
      setSelectedIdx(0);
      return;
    }
    const raf = window.requestAnimationFrame(() => inputRef.current?.focus());
    return () => window.cancelAnimationFrame(raf);
  }, [open]);

  const actions = useMemo<CommandPaletteAction[]>(
    () => [
      {
        id: "rag-search",
        label: "Search Local Docs (RAG)",
        category: "Privacy · Local",
        hint: "local_only",
        keywords: "rag documents local search fts5 files notes",
        run: () => onRunPrompt("search my documents for architecture notes"),
      },
      {
        id: "mail-summary",
        label: "Check Recent Mail",
        category: "Privacy · Read-Only",
        hint: "gmail.readonly",
        keywords: "mail email inbox gmail readonly recent check",
        run: () => onRunPrompt("check my recent emails"),
      },
      {
        id: "vectorize-svg",
        label: "Vectorize Image to SVG",
        category: "Media Craft",
        hint: "0 MB VRAM",
        keywords: "vectorize image svg png logo craft allowlist",
        run: () => onRunPrompt("vectorize image logo.png to logo.svg"),
      },
      {
        id: "open-powershell",
        label: "Open PowerShell (Confirm Gate)",
        category: "Security",
        hint: "args_digest",
        keywords: "powershell terminal shell confirm policy gate",
        run: () => onRunPrompt("open powershell"),
      },
      {
        id: "lock-workstation",
        label: "Lock Workstation",
        category: "Security",
        hint: "confirm",
        keywords: "lock workstation screen security confirm",
        run: () => onQuickLock(),
      },
      {
        id: "toggle-waveform",
        label: `Switch Waveform (${waveformMode === "matrix" ? "Matrix -> Needle" : "Needle -> Matrix"})`,
        category: "HUD 2.0",
        hint: waveformMode,
        keywords: "waveform matrix led needle audio visualizer",
        run: () => onToggleWaveformMode(),
      },
      ...(isDemoMode
        ? [
            {
              id: "exit-demo",
              label: "Exit Demo Mode (Reconnect Live Bridge)",
              category: "Bridge",
              hint: "ON",
              keywords: "demo exit mock live bridge reconnect",
              run: () => onToggleDemoMode(),
            },
          ]
        : []),
      {
        id: "toggle-theme",
        label: `Switch Theme (${theme === "obsidian" ? "Obsidian -> Porcelain" : "Porcelain -> Obsidian"})`,
        category: "Appearance",
        hint: theme,
        keywords: "theme dark light obsidian porcelain switch",
        run: () => onToggleTheme(),
      },
      {
        id: "preset-stealth",
        label: "Preset: Stealth (Obsidian Compact)",
        category: "Preset",
        hint: preset === "stealth" ? "Active" : undefined,
        keywords: "preset stealth compact dark",
        run: () => onChangePreset("stealth"),
      },
      {
        id: "preset-focus",
        label: "Preset: Focus (Obsidian Bento)",
        category: "Preset",
        hint: preset === "focus" ? "Active" : undefined,
        keywords: "preset focus obsidian workspace",
        run: () => onChangePreset("focus"),
      },
      {
        id: "preset-studio",
        label: "Preset: Studio (Porcelain Bento)",
        category: "Preset",
        hint: preset === "studio" ? "Active" : undefined,
        keywords: "preset studio porcelain workspace",
        run: () => onChangePreset("studio"),
      },
      {
        id: "archive-logs",
        label: "Inspect Audit Logs & Bridge State",
        category: "Diagnostics",
        keywords: "audit logs history telemetry status",
        run: () => onOpenArchiveTab("logs"),
      },
      {
        id: "open-setup",
        label: "Open Workstation Setup & VRAM Cookbook",
        category: "Diagnostics",
        hint: "Stage 8C",
        keywords: "setup wizard cookbook vram ollama city oauth rag",
        run: () => onOpenSetup(),
      },
      {
        id: "index-rag",
        label: "Index Local Documents (--index-rag)",
        category: "Privacy · Local",
        hint: "FTS5",
        keywords: "index rag rebuild documents fts5 scan",
        run: () => onIndexRag(),
      },
      {
        id: "standby-mode",
        label: "Enter Standby Tray (~0% GPU)",
        category: "Power · Tauri",
        hint: "Ctrl+Space",
        keywords: "standby hide tray minimize zero gpu power",
        run: () => onEnterStandby(),
      },
      {
        id: "clear-memory",
        label: "Clear Saved Memory Facts",
        category: "Memory",
        hint: "confirm",
        keywords: "clear memory forget facts delete",
        run: () => onClearMemory(),
      },
    ],
    [
      isDemoMode,
      onChangePreset,
      onClearMemory,
      onEnterStandby,
      onIndexRag,
      onOpenArchiveTab,
      onOpenSetup,
      onQuickLock,
      onRunPrompt,
      onToggleDemoMode,
      onToggleTheme,
      onToggleWaveformMode,
      preset,
      theme,
      waveformMode,
    ],
  );

  const filtered = useMemo(() => {
    const clean = query.trim();
    const scored = actions
      .map((item) => ({
        item,
        score: fuzzyScore(`${item.label} ${item.category} ${item.keywords}`, clean),
      }))
      .filter((entry) => entry.score >= 0)
      .sort((a, b) => b.score - a.score)
      .map((entry) => entry.item);

    if (clean) {
      scored.push({
        id: "direct-prompt",
        label: `Ask VICTOR: "${clean}"`,
        category: "Direct Prompt",
        hint: "Enter",
        keywords: clean,
        run: () => onRunPrompt(clean),
      });
    }
    return scored;
  }, [actions, onRunPrompt, query]);

  useEffect(() => {
    setSelectedIdx((idx) => Math.max(0, Math.min(filtered.length - 1, idx)));
  }, [filtered.length]);

  if (!open) return null;

  const executeItem = (action: CommandPaletteAction | undefined) => {
    if (!action) return;
    onClose();
    action.run();
  };

  return (
    <div
      className="command-palette-backdrop"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="command-palette-panel"
        data-theme={theme}
        role="dialog"
        aria-modal="true"
        aria-label="VICTOR Spotlight Command Palette"
      >
        <div className="command-palette-search-row">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7">
            <circle cx="11" cy="11" r="7" />
            <path d="M20 20l-3.5-3.5" strokeLinecap="round" />
          </svg>
          <input
            ref={inputRef}
            type="text"
            className="command-palette-input"
            placeholder="Search VICTOR commands or type a prompt..."
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setSelectedIdx((i) => (filtered.length ? (i + 1) % filtered.length : 0));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setSelectedIdx((i) =>
                  filtered.length ? (i - 1 + filtered.length) % filtered.length : 0,
                );
              } else if (e.key === "Enter") {
                e.preventDefault();
                executeItem(filtered[selectedIdx] ?? filtered[0]);
              } else if (e.key === "Escape") {
                e.preventDefault();
                onClose();
              }
            }}
          />
          <kbd className="keycap mono">Esc</kbd>
        </div>

        <div className="command-palette-list" role="listbox">
          {filtered.map((item, idx) => (
            <button
              key={item.id}
              type="button"
              role="option"
              aria-selected={idx === selectedIdx}
              className={`command-palette-item ${idx === selectedIdx ? "is-selected" : ""}`}
              onMouseEnter={() => setSelectedIdx(idx)}
              onClick={() => executeItem(item)}
            >
              <div className="command-palette-item-main">
                <span className="command-palette-item-label">{item.label}</span>
                <span className="command-palette-item-cat">{item.category}</span>
              </div>
              {item.hint && <span className="command-palette-item-hint mono">{item.hint}</span>}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
});
