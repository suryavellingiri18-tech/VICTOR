import { FormEvent, RefObject, useEffect, useRef, useState } from "react";
import { AssistantState, TaskFlowState, ThemeMode, TurnEntry } from "../types/events";
import { Carousel } from "./Carousel";
import { SpecularButton } from "./SpecularButton";
import { TaskStageBar } from "./TaskStageBar";
import { VictorGlass } from "./VictorGlass";

interface CommandCapsuleProps {
  connected: boolean;
  state: AssistantState;
  theme: ThemeMode;
  turns: TurnEntry[];
  responseOpen: boolean;
  onCloseResponse: () => void;
  onSubmitAsk: (text: string, anchorRect?: DOMRect) => boolean;
  onStopTts: () => void;
  voiceOutputEnabled: boolean;
  onListenOnce: () => boolean;
  onCancelListen: () => boolean;
  onToggleVoiceOutput: () => boolean;
  onSfx?: (kind?: "tap" | "detent" | "submit") => void;
  inputRef: RefObject<HTMLInputElement>;
  taskFlow?: TaskFlowState | null;
  onDismissTaskFlow?: () => void;
  onDrawerOpenChange?: (open: boolean) => void;
}

export function CommandCapsule({
  connected,
  state,
  theme,
  turns,
  responseOpen,
  onCloseResponse,
  onSubmitAsk,
  onStopTts,
  voiceOutputEnabled,
  onListenOnce,
  onCancelListen,
  onToggleVoiceOutput,
  onSfx,
  inputRef,
  taskFlow = null,
  onDismissTaskFlow,
  onDrawerOpenChange,
}: CommandCapsuleProps) {
  const [draft, setDraft] = useState("");
  const [offlineError, setOfflineError] = useState(false);
  const submitWrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (connected) {
      setOfflineError(false);
    }
  }, [connected]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed) return;
    onSfx?.("submit");
    const rect = submitWrapRef.current?.getBoundingClientRect();
    const sent = onSubmitAsk(trimmed, rect);
    if (sent) {
      setOfflineError(false);
      setDraft("");
    } else {
      setOfflineError(true);
    }
  };

  const showDrawer =
    responseOpen &&
    (offlineError || turns.length > 0 || state === "THINKING" || state === "SPEAKING");

  useEffect(() => {
    onDrawerOpenChange?.(showDrawer);
  }, [showDrawer, onDrawerOpenChange]);

  return (
    <div className="capsule-wrap">
      <VictorGlass
        as="form"
        theme={theme}
        variant="chrome"
        cornerRadius={999}
        className={`command-capsule ${state === "THINKING" ? "thinking" : ""}`}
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
              ? "Bridge offline. Start core/main.py --hud"
              : state === "LISTENING"
                ? "Listening... speak now"
                : "Ask VICTOR"
          }
          value={draft}
          onChange={(e) => {
            setDraft(e.target.value);
            if (offlineError) setOfflineError(false);
          }}
        />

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
          <kbd className="keycap mono capsule-shortcut" title="Focus command input (/ or Ctrl+K)">
            /
          </kbd>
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

        {/* WebGL2 SpecularButton #2 */}
        <div ref={submitWrapRef} className="capsule-submit-wrap">
          <SpecularButton
            type="submit"
            theme={theme}
            cta
            variant={state === "SPEAKING" || offlineError ? "crimson" : "default"}
            className="capsule-submit accent-spark"
            title={connected ? "Send command (Enter)" : "Bridge offline — cannot send"}
            aria-label="Send command"
          >
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.7">
              <path d="M6 3.5L10.5 8 6 12.5" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </SpecularButton>
        </div>
      </VictorGlass>

      {showDrawer && (
        <VictorGlass theme={theme} variant="elevated" cornerRadius={16} className="response-drawer">
          <div className="response-header">
            <span className="response-title">
              {state === "THINKING" && !offlineError && <span className="pending-dot" aria-hidden="true" />}
              <span>
                {offlineError
                  ? "Bridge offline"
                  : state === "THINKING"
                    ? "Thinking"
                    : "Conversation"}
              </span>
            </span>
            <button
              type="button"
              className="micro-toggle specular-rim"
              onClick={() => {
                setOfflineError(false);
                onCloseResponse();
              }}
              title="Dismiss (Esc)"
              aria-label="Dismiss response drawer"
            >
              <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.5">
                <path d="M2.5 2.5l7 7M9.5 2.5l-7 7" strokeLinecap="round" />
              </svg>
            </button>
          </div>

          {!offlineError && (
            <TaskStageBar flow={taskFlow} onDismiss={onDismissTaskFlow} compact />
          )}

          {offlineError ? (
            <div className="response-text error-text" role="alert">
              Bridge disconnected (ws://127.0.0.1:8765). Start VICTOR with --hud or --bridge. Your
              input stays here.
            </div>
          ) : (
            <Carousel turns={turns} pendingThinking={state === "THINKING"} />
          )}
        </VictorGlass>
      )}
    </div>
  );
}
