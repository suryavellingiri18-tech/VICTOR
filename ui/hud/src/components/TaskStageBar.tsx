import { useEffect, useState } from "react";
import { TaskFlowState, TaskStageId } from "../types/events";

interface TaskStageBarProps {
  flow: TaskFlowState | null;
  onDismiss?: () => void;
  compact?: boolean;
}

const STAGES: ReadonlyArray<{ id: TaskStageId; label: string }> = [
  { id: "REQUEST", label: "Request" },
  { id: "ANALYSIS", label: "Analysis" },
  { id: "PROCESSING", label: "Processing" },
  { id: "VALIDATION", label: "Validation" },
  { id: "COMPLETE", label: "Complete" },
];

export function TaskStageBar({ flow, onDismiss, compact = false }: TaskStageBarProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (!flow || flow.endedAtMs !== null) {
      setNowMs(Date.now());
      return undefined;
    }
    const id = window.setInterval(() => setNowMs(Date.now()), 100);
    return () => window.clearInterval(id);
  }, [flow]);

  if (!flow) {
    return null;
  }

  const endRef = flow.endedAtMs ?? nowMs;
  const elapsedSec = Math.max(0, (endRef - flow.startedAtMs) / 1000);
  const currentIdx = STAGES.findIndex((s) => s.id === flow.currentStage);

  return (
    <div
      className={`task-stage-bar ${compact ? "compact" : ""} ${flow.hasError ? "has-error" : ""}`.trim()}
      role="status"
      aria-label="Execution pipeline stages"
    >
      <div className="task-stage-track">
        {STAGES.map((stage, idx) => {
          let cls = "pending";
          if (flow.hasError && idx === currentIdx) {
            cls = "error";
          } else if (flow.currentStage === "COMPLETE" && !flow.hasError) {
            cls = "done";
          } else if (idx < currentIdx) {
            cls = "done";
          } else if (idx === currentIdx) {
            cls = "current";
          }
          return (
            <div key={stage.id} className={`task-stage-step ${cls}`}>
              <span className="task-stage-dot" aria-hidden="true" />
              <span className="task-stage-label">{stage.label}</span>
              {idx < STAGES.length - 1 && <span className="task-stage-link" aria-hidden="true" />}
            </div>
          );
        })}
      </div>

      <div className="task-stage-meta mono">
        {flow.activeLabel && <span className="task-stage-detail">{flow.activeLabel}</span>}
        <span className="task-stage-elapsed">{elapsedSec.toFixed(1)}s</span>
        {flow.hasError && onDismiss && (
          <button
            type="button"
            className="micro-action-btn"
            onClick={onDismiss}
            aria-label="Dismiss pipeline error"
          >
            Dismiss
          </button>
        )}
      </div>
    </div>
  );
}
