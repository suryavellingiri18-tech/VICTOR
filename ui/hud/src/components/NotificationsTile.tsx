import { FeedEntry, ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

interface NotificationsTileProps {
  connected: boolean;
  theme: ThemeMode;
  notices: FeedEntry[];
  onDismiss: (id: string) => void;
  onClearAll: () => void;
}

export function NotificationsTile({
  connected,
  theme,
  notices,
  onDismiss,
  onClearAll,
}: NotificationsTileProps) {
  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="bento-card notifications-tile"
      ariaLabel="Notifications"
    >
      <div className="tile-head-row">
        <span className="tile-kicker">Notifications</span>
        <div className="tile-head-actions">
          <span className="notice-count-meta">
            <span className="mono">{notices.length}</span>{" "}
            {notices.length === 1 ? "notice" : "notices"}
          </span>
          {notices.length > 0 && (
            <button
              type="button"
              className="micro-action-btn specular-rim"
              onClick={onClearAll}
              title="Clear all notices"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {notices.length === 0 ? (
        <div className="notice-empty">
          <span className="compact-sub">
            {connected
              ? "No notices"
              : "Bridge offline. Start VICTOR with --hud or --bridge."}
          </span>
        </div>
      ) : (
        <div className="notice-list">
          {notices.slice(0, 6).map((item) => (
            <div key={item.id} className="notice-row">
              <span
                className={`notice-bullet ${item.kind === "error" ? "error" : "info"}`}
                aria-hidden="true"
              />
              <div className="notice-body">
                <div className="notice-text">{item.text}</div>
                <div className="notice-meta">
                  {item.title} · {item.meta}
                </div>
              </div>
              <button
                type="button"
                className="notice-dismiss-btn"
                onClick={() => onDismiss(item.id)}
                aria-label={`Dismiss ${item.title}`}
                title="Dismiss"
              >
                <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5">
                  <path d="M4 4l8 8M12 4l-8 8" strokeLinecap="round" />
                </svg>
              </button>
            </div>
          ))}
        </div>
      )}
    </VictorGlass>
  );
}
