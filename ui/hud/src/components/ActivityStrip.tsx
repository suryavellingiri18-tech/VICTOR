import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  ActivityUpdatePayload,
  listenTauriEvent,
  setActivityStripCancelRect,
  triggerActivityCancel,
} from "../tauri/bridge";

const STATE_LABELS: Record<string, string> = {
  LISTENING: "Listening",
  THINKING: "Thinking",
  SPEAKING: "Speaking",
};

export function ActivityStrip() {
  const [activity, setActivity] = useState<ActivityUpdatePayload>({
    state: "THINKING",
    reason: "Active",
  });
  const [cancelling, setCancelling] = useState(false);
  const cancelBtnRef = useRef<HTMLButtonElement>(null);
  const cancelResetTimerRef = useRef<number | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", "obsidian");
    document.documentElement.classList.add("activity-strip-doc");
    let mounted = true;
    let unlisten: () => void = () => {};
    void listenTauriEvent<ActivityUpdatePayload>("victor://activity-update", (payload) => {
      if (!mounted) return;
      if (payload && typeof payload.state === "string") {
        setActivity({
          state: payload.state.toUpperCase(),
          reason: typeof payload.reason === "string" ? payload.reason : "",
        });
        if (cancelResetTimerRef.current !== null) {
          window.clearTimeout(cancelResetTimerRef.current);
          cancelResetTimerRef.current = null;
        }
        setCancelling(false);
      }
    }).then((fn) => {
      if (!mounted) {
        fn();
        return;
      }
      unlisten = fn;
    });
    return () => {
      mounted = false;
      if (cancelResetTimerRef.current !== null) {
        window.clearTimeout(cancelResetTimerRef.current);
        cancelResetTimerRef.current = null;
      }
      document.documentElement.classList.remove("activity-strip-doc");
      unlisten();
    };
  }, []);

  useLayoutEffect(() => {
    const syncRect = () => {
      const btn = cancelBtnRef.current;
      if (!btn) return;
      const r = btn.getBoundingClientRect();
      void setActivityStripCancelRect({
        x: r.left,
        y: r.top,
        width: r.width,
        height: r.height,
      });
    };
    syncRect();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(syncRect) : null;
    if (ro && cancelBtnRef.current) {
      ro.observe(cancelBtnRef.current);
    }
    window.addEventListener("resize", syncRect);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", syncRect);
    };
  }, [activity.state, activity.reason]);

  const stateTitle = STATE_LABELS[activity.state] ?? activity.state;

  const handleCancel = () => {
    setCancelling(true);
    if (cancelResetTimerRef.current !== null) {
      window.clearTimeout(cancelResetTimerRef.current);
    }
    cancelResetTimerRef.current = window.setTimeout(() => {
      cancelResetTimerRef.current = null;
      setCancelling(false);
    }, 2000);
    void triggerActivityCancel();
  };

  return (
    <div className="activity-strip-root">
      <div className="activity-strip-pill" role="status" aria-live="polite">
        <span className={`activity-strip-dot state-${activity.state.toLowerCase()}`} />
        <div className="activity-strip-text">
          <span className="activity-strip-title">VICTOR · {stateTitle}</span>
          {activity.reason && (
            <span className="activity-strip-sub">{activity.reason}</span>
          )}
        </div>
        <button
          ref={cancelBtnRef}
          type="button"
          className="activity-strip-cancel"
          onClick={handleCancel}
          disabled={cancelling}
          title="Cancel current listening / speech / action"
        >
          {cancelling ? "..." : "Cancel"}
        </button>
      </div>
    </div>
  );
}
