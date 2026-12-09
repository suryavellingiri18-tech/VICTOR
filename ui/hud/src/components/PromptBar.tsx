import { FormEvent, memo, RefObject, useEffect, useRef, useState } from "react";
import { AssistantState, ThemeMode } from "../types/events";
import { SpecularButton } from "./SpecularButton";

interface PromptBarProps {
  connected: boolean;
  isDemoMode?: boolean;
  state: AssistantState;
  theme: ThemeMode;
  voiceOutputEnabled: boolean;
  inputRef: RefObject<HTMLInputElement>;
  onSubmitAsk: (text: string, anchorRect?: DOMRect) => boolean;
  onOfflineSubmit?: (offline: boolean) => void;
  onFocusChange?: (focused: boolean) => void;
  onOpenPalette?: () => void;
  onEnableDemo?: () => void;
  onStopTts: () => void;
  onListenOnce: () => boolean;
  onCancelListen: () => boolean;
  onToggleVoiceOutput: () => boolean;
  onSfx?: (kind?: "tap" | "detent" | "submit") => void;
}

export const PromptBar = memo(function PromptBar({
  connected,
  isDemoMode = false,
  state,
  theme,
  voiceOutputEnabled,
  inputRef,
  onSubmitAsk,
  onOfflineSubmit,
  onFocusChange,
  onOpenPalette,
  onEnableDemo,
  onStopTts,
  onListenOnce,
  onCancelListen,
  onToggleVoiceOutput,
  onSfx,
}: PromptBarProps) {
  const [draft, setDraft] = useState("");
  const [offlineError, setOfflineError] = useState(false);
  const submitWrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (connected) {
      setOfflineError(false);
      onOfflineSubmit?.(false);
    }
  }, [connected, onOfflineSubmit]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed) return;
    onSfx?.("submit");
    const rect = submitWrapRef.current?.getBoundingClientRect();
    const sent = onSubmitAsk(trimmed, rect);
    if (sent) {
      setOfflineError(false);
      onOfflineSubmit?.(false);
      setDraft("");
    } else {
      setOfflineError(true);
      onOfflineSubmit?.(true);
    }
  };

  return (
    <form
      className={`prompt-bar-form command-capsule ${state === "THINKING" ? "thinking" : ""}`}
      data-theme={theme}
      onSubmit={handleSubmit}
    >
      <span className="waveform-icon" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M2 8v0M5 5v6M8 3v10M11 5.5v5M14 7v2" strokeLinecap="round" />
        </svg>
      </span>

      <label htmlFor="victor-command-input" className="sr-only">
        Ask VICTOR
      </label>
      <input
        id="victor-command-input"
        ref={inputRef}
        type="text"
        className="command-input"
        placeholder={
          !connected
            ? "Bridge offline · Try Demo Mode or start --hud"
            : isDemoMode
              ? "Ask VICTOR (Demo Mode · Ctrl+K for commands)"
              : state === "LISTENING"
                ? "Listening... speak now"
                : "Ask VICTOR (Ctrl+K for commands)"
        }
        value={draft}
        onFocus={() => onFocusChange?.(true)}
        onBlur={() => onFocusChange?.(false)}
        onChange={(e) => {
          setDraft(e.target.value);
          if (offlineError) {
            setOfflineError(false);
            onOfflineSubmit?.(false);
          }
        }}
      />

      {!connected && !isDemoMode && onEnableDemo && (
        <button
          type="button"
          className="demo-launch-pill specular-rim"
          onClick={() => {
            onSfx?.("tap");
            onEnableDemo();
          }}
          title="Launch zero-install interactive Demo Mode (?demo=1)"
        >
          Try Demo Mode
        </button>
      )}

      {state === "LISTENING" && (
        <button
          type="button"
          className="stop-tts-pill specular-rim accent-spark"
          onClick={() => {
            onSfx?.("tap");
            onCancelListen();
          }}
          title="Cancel listening (Esc)"
        >
          <span className="pending-dot" aria-hidden="true" />
          <span>Listening</span>
          <kbd className="keycap mono">Esc</kbd>
        </button>
      )}

      {state === "THINKING" && (
        <span className="capsule-pending" aria-live="polite" aria-busy="true">
          <span className="pending-dot" aria-hidden="true" />
          <span>Thinking</span>
        </span>
      )}

      {state === "SPEAKING" && (
        <button
          type="button"
          className="stop-tts-pill specular-rim accent-spark"
          onClick={onStopTts}
          title="Stop speaking (Esc)"
        >
          <span>Stop</span>
          <kbd className="keycap mono">Esc</kbd>
        </button>
      )}

      {!draft && state !== "SPEAKING" && state !== "THINKING" && state !== "LISTENING" && (
        <button
          type="button"
          className="keycap mono capsule-shortcut palette-key-btn"
          onClick={() => {
            onSfx?.("tap");
            onOpenPalette?.();
          }}
          title="Open Spotlight Command Palette (Ctrl+K)"
        >
          Ctrl+K
        </button>
      )}

      <button
        type="button"
        className={`capsule-icon-btn specular-rim ${!voiceOutputEnabled ? "is-muted" : ""}`}
        disabled={!connected}
        aria-pressed={!voiceOutputEnabled}
        aria-label={voiceOutputEnabled ? "Mute voice replies" : "Enable voice replies"}
        title={
          !connected
            ? "Bridge offline"
            : voiceOutputEnabled
              ? "Voice replies: On (click to mute)"
              : "Voice replies: Muted (click to unmute)"
        }
        onClick={() => {
          onSfx?.("detent");
          onToggleVoiceOutput();
        }}
      >
        {voiceOutputEnabled ? (
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
            <path d="M11 5L6 9H3v6h3l5 4V5z" strokeLinejoin="round" />
            <path d="M15.5 8.5a5 5 0 0 1 0 7" strokeLinecap="round" />
            <path d="M18.5 6a8.5 8.5 0 0 1 0 12" strokeLinecap="round" />
          </svg>
        ) : (
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
            <path d="M11 5L6 9H3v6h3l5 4V5z" strokeLinejoin="round" />
            <path d="M22 9l-6 6M16 9l6 6" strokeLinecap="round" />
          </svg>
        )}
      </button>

      <button
        type="button"
        className={`capsule-icon-btn capsule-mic-btn specular-rim accent-spark ${state === "LISTENING" ? "is-listening" : ""}`}
        disabled={!connected || state === "THINKING"}
        aria-pressed={state === "LISTENING"}
        aria-label={state === "LISTENING" ? "Cancel listening" : "Click to talk"}
        title={
          !connected
            ? "Bridge offline"
            : state === "LISTENING"
              ? "Cancel listening (Esc)"
              : "Click to talk (single utterance)"
        }
        onClick={() => {
          onSfx?.("tap");
          if (state === "LISTENING") {
            onCancelListen();
          } else {
            onListenOnce();
          }
        }}
      >
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75">
          <rect x="9" y="3" width="6" height="11" rx="3" />
          <path d="M5 11a7 7 0 0 0 14 0M12 18v3M8.5 21h7" strokeLinecap="round" />
        </svg>
      </button>

      <div ref={submitWrapRef} className="capsule-submit-wrap">
        <SpecularButton
          type="submit"
          theme={theme}
          cta
          variant={state === "SPEAKING" || offlineError ? "crimson" : "default"}
          className="capsule-submit accent-spark"
          title={connected ? "Send command (Enter)" : "Bridge offline — click Try Demo Mode or start bridge"}
          aria-label="Send command"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.7">
            <path d="M6 3.5L10.5 8 6 12.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </SpecularButton>
      </div>
    </form>
  );
});
