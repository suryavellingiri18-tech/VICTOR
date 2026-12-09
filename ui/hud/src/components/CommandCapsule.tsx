import { memo, RefObject, useEffect, useState } from "react";
import { AssistantState, TaskFlowState, ThemeMode, TurnEntry } from "../types/events";
import { Carousel } from "./Carousel";
import { PromptBar } from "./PromptBar";
import { TaskStageBar } from "./TaskStageBar";
import { VictorGlass } from "./VictorGlass";

interface CommandCapsuleProps {
  connected: boolean;
  isDemoMode?: boolean;
  state: AssistantState;
  theme: ThemeMode;
  turns: TurnEntry[];
  responseOpen: boolean;
  onCloseResponse: () => void;
  onSubmitAsk: (text: string, anchorRect?: DOMRect) => boolean;
  onFocusChange?: (focused: boolean) => void;
  onOpenPalette?: () => void;
  onEnableDemo?: () => void;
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

export const CommandCapsule = memo(function CommandCapsule({
  connected,
  isDemoMode = false,
  state,
  theme,
  turns,
  responseOpen,
  onCloseResponse,
  onSubmitAsk,
  onFocusChange,
  onOpenPalette,
  onEnableDemo,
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
  const [offlineError, setOfflineError] = useState(false);

  useEffect(() => {
    if (connected) {
      setOfflineError(false);
    }
  }, [connected]);

  const showDrawer =
    responseOpen &&
    (offlineError || turns.length > 0 || state === "THINKING" || state === "SPEAKING");

  useEffect(() => {
    onDrawerOpenChange?.(showDrawer);
  }, [showDrawer, onDrawerOpenChange]);

  return (
    <div className="capsule-wrap">
      <PromptBar
        connected={connected}
        isDemoMode={isDemoMode}
        state={state}
        theme={theme}
        voiceOutputEnabled={voiceOutputEnabled}
        inputRef={inputRef}
        onSubmitAsk={onSubmitAsk}
        onOfflineSubmit={setOfflineError}
        onFocusChange={onFocusChange}
        onOpenPalette={onOpenPalette}
        onEnableDemo={onEnableDemo}
        onStopTts={onStopTts}
        onListenOnce={onListenOnce}
        onCancelListen={onCancelListen}
        onToggleVoiceOutput={onToggleVoiceOutput}
        onSfx={onSfx}
      />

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
              <span>
                Bridge disconnected ({connected ? "" : "ws://127.0.0.1:8765"}). Start VICTOR with --hud or launch Demo Mode.
              </span>
              {!isDemoMode && onEnableDemo && (
                <button
                  type="button"
                  className="micro-action-btn specular-rim"
                  style={{ marginLeft: "8px" }}
                  onClick={onEnableDemo}
                >
                  Try Demo Mode
                </button>
              )}
            </div>
          ) : (
            <Carousel turns={turns} pendingThinking={state === "THINKING"} />
          )}
        </VictorGlass>
      )}
    </div>
  );
});
