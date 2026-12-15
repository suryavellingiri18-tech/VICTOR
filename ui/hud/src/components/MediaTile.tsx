import { useEffect, useRef, useState } from "react";
import { MediaSessionSnapshot, ThemeMode } from "../types/events";
import { SloshGauge } from "./SloshGauge";
import { VictorGlass } from "./VictorGlass";

interface MediaTileProps {
  connected: boolean;
  theme: ThemeMode;
  volumePct: number | null;
  media?: MediaSessionSnapshot | null;
  paused?: boolean;
  onMediaControl: (action: "play_pause" | "next" | "prev") => boolean;
  onSetVolume: (level: number) => void;
  onSfx?: () => void;
}

const PROGRESS_RADIUS = 29;
const PROGRESS_CIRCUMFERENCE = 2 * Math.PI * PROGRESS_RADIUS;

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
  paused = false,
  onMediaControl,
  onSetVolume,
  onSfx,
}: MediaTileProps) {
  const [lastAction, setLastAction] = useState<string>("Ready");
  const [estimatedElapsedSec, setEstimatedElapsedSec] = useState<number>(0);
  const trackKeyRef = useRef<string>("");
  const lastTelemetryAtRef = useRef<number>(0);

  const hasTrack = Boolean(media && media.active && media.title);
  const isPlaying = Boolean(hasTrack && media?.playback_status === "playing");
  const spinFrozen = !isPlaying || paused;

  // Advance fallback track progress strictly on incoming telemetry updates (zero 60Hz timers)
  useEffect(() => {
    const nextKey = hasTrack ? `${media?.title ?? ""}::${media?.artist ?? ""}` : "";
    const now = Date.now();

    if (!hasTrack) {
      trackKeyRef.current = "";
      lastTelemetryAtRef.current = now;
      setEstimatedElapsedSec(0);
      return;
    }

    if (nextKey !== trackKeyRef.current) {
      trackKeyRef.current = nextKey;
      lastTelemetryAtRef.current = now;
      setEstimatedElapsedSec(
        typeof media?.position_sec === "number" && media.position_sec >= 0
          ? media.position_sec
          : 0,
      );
      return;
    }

    if (typeof media?.position_sec === "number" && media.position_sec >= 0) {
      lastTelemetryAtRef.current = now;
      setEstimatedElapsedSec(media.position_sec);
      return;
    }

    if (isPlaying && lastTelemetryAtRef.current > 0) {
      const deltaSec = Math.min(5, Math.max(0, (now - lastTelemetryAtRef.current) / 1000));
      if (deltaSec > 0) {
        const dur = media?.duration_sec ?? 0;
        setEstimatedElapsedSec((prev) =>
          dur > 0 ? (prev + deltaSec) % dur : prev + deltaSec,
        );
      }
    }
    lastTelemetryAtRef.current = now;
  }, [media, hasTrack, isPlaying]);

  const durationSec = typeof media?.duration_sec === "number" ? media.duration_sec : 0;
  const rawProgress = !hasTrack
    ? 0
    : typeof media?.position_sec === "number" && durationSec > 0
      ? media.position_sec / durationSec
      : durationSec > 0
        ? estimatedElapsedSec / durationSec
        : isPlaying
          ? 0.35
          : 0.12;
  const clampedProgress = Math.max(0, Math.min(1, rawProgress));
  const strokeDashoffset = PROGRESS_CIRCUMFERENCE * (1 - clampedProgress);

  const sourceLabel = !connected
    ? "OFFLINE"
    : hasTrack
      ? (formatSourceApp(media?.source_app || "") || "AUDIO").toUpperCase()
      : "IDLE";
  const statusLabel = !connected
    ? "OFFLINE"
    : isPlaying
      ? "LIVE"
      : hasTrack
        ? "PAUSED"
        : "IDLE";
  const statusKind = !connected
    ? "offline"
    : isPlaying
      ? "live"
      : hasTrack
        ? "paused"
        : "idle";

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
      <div className="media-folder-bar">
        <span className="media-folder-tab" data-active={hasTrack ? "true" : "false"}>
          {sourceLabel}
        </span>
        <span className={`media-status-notch status-${statusKind}`}>
          <span className="media-status-dot" aria-hidden="true" />
          <span>{statusLabel}</span>
        </span>
      </div>

      <div className="media-deck-row">
        <div
          className="media-vinyl-stage"
          data-playing={isPlaying ? "true" : "false"}
          data-frozen={spinFrozen ? "true" : "false"}
          aria-hidden="true"
        >
          <svg
            className="media-progress-svg"
            width="64"
            height="64"
            viewBox="0 0 64 64"
          >
            <circle
              className="media-progress-track"
              cx="32"
              cy="32"
              r={PROGRESS_RADIUS}
            />
            <circle
              className="media-progress-arc"
              cx="32"
              cy="32"
              r={PROGRESS_RADIUS}
              strokeDasharray={PROGRESS_CIRCUMFERENCE}
              strokeDashoffset={strokeDashoffset}
            />
          </svg>

          <div className="media-vinyl-disc">
            <div className="media-vinyl-grooves" />
            {hasTrack && media?.thumbnail_b64 ? (
              <img
                src={`data:image/jpeg;base64,${media.thumbnail_b64}`}
                alt=""
                className="media-vinyl-art"
              />
            ) : (
              <div className="media-vinyl-label">
                <svg
                  width="14"
                  height="14"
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
              </div>
            )}
            <span className="media-vinyl-spindle" />
          </div>

          <span className="media-tonearm" />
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
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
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
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round">
                  <path d="M9 6v12M15 6v12" />
                </svg>
              ) : (
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.6"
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
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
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
      </div>
    </VictorGlass>
  );
}
