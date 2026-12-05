import { useState } from "react";
import { ThemeMode } from "../types/events";
import { SloshGauge } from "./SloshGauge";
import { VictorGlass } from "./VictorGlass";

interface MediaTileProps {
  connected: boolean;
  theme: ThemeMode;
  volumePct: number | null;
  onMediaControl: (action: "play_pause" | "next" | "prev") => boolean;
  onSetVolume: (level: number) => void;
}

export function MediaTile({
  connected,
  theme,
  volumePct,
  onMediaControl,
  onSetVolume,
}: MediaTileProps) {
  const [lastAction, setLastAction] = useState<string>("Ready");

  const handleAction = (
    action: "play_pause" | "next" | "prev",
    label: string,
  ) => {
    const sent = onMediaControl(action);
    setLastAction(sent ? label : "Bridge offline");
  };

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="bento-card media-tile"
      ariaLabel="Media and audio controls"
    >
      <div className="media-left-stack">
        <div className="media-meta">
          <div className="tile-kicker">Media deck</div>
          <div className="compact-sub">
            {connected ? lastAction : "Bridge offline"}
          </div>
        </div>

        <div className="media-controls">
          <button
            type="button"
            className="media-btn specular-rim"
            disabled={!connected}
            onClick={() => handleAction("prev", "Previous track")}
            aria-label="Previous track"
            title="Previous track"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M7 6v12" />
              <polygon points="18 6 10 12 18 18 18 6" />
            </svg>
          </button>

          <button
            type="button"
            className="media-btn primary specular-rim"
            disabled={!connected}
            onClick={() => handleAction("play_pause", "Toggled playback")}
            aria-label="Play or pause media"
            title="Play or pause"
          >
            {/* Optically nudged +1px right inside circular frame */}
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              style={{ transform: "translateX(1px)" }}
            >
              <polygon points="7 5 19 12 7 19 7 5" />
            </svg>
          </button>

          <button
            type="button"
            className="media-btn specular-rim"
            disabled={!connected}
            onClick={() => handleAction("next", "Next track")}
            aria-label="Next track"
            title="Next track"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M17 6v12" />
              <polygon points="6 6 14 12 6 18 6 6" />
            </svg>
          </button>
        </div>
      </div>

      <div className="media-hairline" aria-hidden="true" />

      <div className="media-gauge-dock">
        <SloshGauge
          volumePct={volumePct}
          connected={connected}
          theme={theme}
          onSetVolume={onSetVolume}
        />
      </div>
    </VictorGlass>
  );
}
