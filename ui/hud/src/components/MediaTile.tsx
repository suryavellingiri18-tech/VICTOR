import { useState } from "react";
import { MediaSessionSnapshot, ThemeMode } from "../types/events";
import { SegmentedVolumeBar } from "./SegmentedVolumeBar";
import { VictorGlass } from "./VictorGlass";

interface MediaTileProps {
  connected: boolean;
  theme: ThemeMode;
  volumePct: number | null;
  media?: MediaSessionSnapshot | null;
  onMediaControl: (action: "play_pause" | "next" | "prev") => boolean;
  onSetVolume: (level: number) => void;
  onSfx?: () => void;
}

function formatSourceApp(raw: string): string {
  const clean = (raw || "").trim();
  if (!clean) return "";
  const seg = clean.split("!").pop()?.split("\\").pop() ?? clean;
  const noExe = seg.replace(/\.exe$/i, "");
  if (!noExe) return "";
  return noExe.charAt(0).toUpperCase() + noExe.slice(1);
}

export function MediaTile({
  connected,
  theme,
  volumePct,
  media = null,
  onMediaControl,
  onSetVolume,
  onSfx,
}: MediaTileProps) {
  const [lastAction, setLastAction] = useState<string>("Ready");

  const hasTrack = Boolean(media && media.active && media.title);
  const isPlaying = Boolean(hasTrack && media?.playback_status === "playing");
  const titleText = hasTrack ? media!.title : "Media deck";
  const artistParts = hasTrack
    ? [media!.artist || formatSourceApp(media!.source_app)].filter(Boolean)
    : [];
  const subtitleText = !connected
    ? "Bridge offline"
    : hasTrack
      ? artistParts.join(" · ") || (isPlaying ? "Playing" : "Paused")
      : lastAction;

  const handleAction = (
    action: "play_pause" | "next" | "prev",
    label: string,
  ) => {
    onSfx?.();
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
      <div className="media-art-box" aria-hidden="true">
        {hasTrack && media?.thumbnail_b64 ? (
          <img
            src={`data:image/jpeg;base64,${media.thumbnail_b64}`}
            alt=""
            className="media-art-img"
          />
        ) : (
          <svg
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M9 18V5l12-2v13" />
            <circle cx="6" cy="18" r="3" />
            <circle cx="18" cy="16" r="3" />
          </svg>
        )}
      </div>

      <div className="media-mid-stack">
        <div className="media-meta">
          <div className="media-track-title" title={titleText}>
            {titleText}
          </div>
          <div className="compact-sub media-track-artist" title={subtitleText}>
            {subtitleText}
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
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M7 6v12" />
              <polygon points="18 6 10 12 18 18 18 6" />
            </svg>
          </button>

          <button
            type="button"
            className={`media-btn primary specular-rim ${isPlaying ? "playing" : ""}`}
            disabled={!connected}
            onClick={() => handleAction("play_pause", isPlaying ? "Paused" : "Playing")}
            aria-label={isPlaying ? "Pause media" : "Play media"}
            title={isPlaying ? "Pause" : "Play"}
          >
            {isPlaying ? (
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
                <path d="M9 6v12M15 6v12" />
              </svg>
            ) : (
              <svg
                width="15"
                height="15"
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
            )}
          </button>

          <button
            type="button"
            className="media-btn specular-rim"
            disabled={!connected}
            onClick={() => handleAction("next", "Next track")}
            aria-label="Next track"
            title="Next track"
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M17 6v12" />
              <polygon points="6 6 14 12 6 18 6 6" />
            </svg>
          </button>
        </div>
      </div>

      <div className="media-hairline" aria-hidden="true" />

      <div className="media-gauge-dock">
        <SegmentedVolumeBar
          volumePct={volumePct}
          connected={connected}
          theme={theme}
          onSetVolume={onSetVolume}
        />
      </div>
    </VictorGlass>
  );
}
