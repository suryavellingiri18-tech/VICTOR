import { KeyboardEvent, PointerEvent, WheelEvent, useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";

interface SegmentedVolumeBarProps {
  volumePct: number | null;
  connected: boolean;
  theme: ThemeMode;
  onSetVolume: (level: number) => void;
}

const SEGMENT_COUNT = 12;
const SEGMENT_INDICES = Array.from({ length: SEGMENT_COUNT }, (_, i) => SEGMENT_COUNT - 1 - i);

export function SegmentedVolumeBar({
  volumePct,
  connected,
  theme,
  onSetVolume,
}: SegmentedVolumeBarProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [dragging, setDragging] = useState(false);
  const [draftVal, setDraftVal] = useState<number>(volumePct ?? 50);

  const lastSendAtRef = useRef<number>(0);
  const trailingTimerRef = useRef<number | null>(null);
  const pendingSendValRef = useRef<number | null>(null);

  useEffect(() => {
    if (!dragging && volumePct !== null) {
      setDraftVal(Math.max(0, Math.min(100, volumePct)));
    }
  }, [dragging, volumePct]);

  useEffect(() => {
    return () => {
      if (trailingTimerRef.current !== null) {
        window.clearTimeout(trailingTimerRef.current);
      }
    };
  }, []);

  const throttledSend = (level: number, force = false) => {
    const clamped = Math.max(0, Math.min(100, Math.round(level)));
    const now = performance.now();
    if (force || now - lastSendAtRef.current >= 80) {
      if (trailingTimerRef.current !== null) {
        window.clearTimeout(trailingTimerRef.current);
        trailingTimerRef.current = null;
      }
      pendingSendValRef.current = null;
      lastSendAtRef.current = now;
      onSetVolume(clamped);
      return;
    }

    pendingSendValRef.current = clamped;
    if (trailingTimerRef.current === null) {
      const wait = Math.max(10, 80 - (now - lastSendAtRef.current));
      trailingTimerRef.current = window.setTimeout(() => {
        trailingTimerRef.current = null;
        if (pendingSendValRef.current !== null) {
          const val = pendingSendValRef.current;
          pendingSendValRef.current = null;
          lastSendAtRef.current = performance.now();
          onSetVolume(val);
        }
      }, wait);
    }
  };

  const levelFromPointerY = (clientY: number): number => {
    const el = trackRef.current;
    if (!el) return draftVal;
    const rect = el.getBoundingClientRect();
    const ratio = 1 - (clientY - rect.top) / Math.max(1, rect.height);
    const clamped = Math.max(0, Math.min(1, ratio));
    return Math.round(clamped * 100);
  };

  const commitLevel = (next: number, force = false) => {
    const clamped = Math.max(0, Math.min(100, Math.round(next)));
    setDraftVal(clamped);
    throttledSend(clamped, force);
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (!connected) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    commitLevel(levelFromPointerY(e.clientY), true);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!connected || !dragging) return;
    commitLevel(levelFromPointerY(e.clientY), false);
  };

  const handlePointerUp = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragging(false);
    commitLevel(levelFromPointerY(e.clientY), true);
  };

  const handleWheel = (e: WheelEvent<HTMLDivElement>) => {
    if (!connected) return;
    e.preventDefault();
    const step = e.deltaY < 0 ? 5 : -5;
    commitLevel(draftVal + step, false);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!connected) return;
    let delta: number | null = null;
    if (e.key === "ArrowUp" || e.key === "ArrowRight") delta = 5;
    else if (e.key === "ArrowDown" || e.key === "ArrowLeft") delta = -5;
    else if (e.key === "PageUp") delta = 10;
    else if (e.key === "PageDown") delta = -10;
    else if (e.key === "Home") {
      e.preventDefault();
      commitLevel(0, true);
      return;
    } else if (e.key === "End") {
      e.preventDefault();
      commitLevel(100, true);
      return;
    }
    if (delta !== null) {
      e.preventDefault();
      commitLevel(draftVal + delta, true);
    }
  };

  const shownVal = dragging ? draftVal : (volumePct ?? draftVal);
  const clampedPct = Math.max(0, Math.min(100, Math.round(shownVal)));
  const activeSegments =
    clampedPct === 0 ? 0 : Math.min(SEGMENT_COUNT, Math.max(1, Math.ceil((clampedPct / 100) * SEGMENT_COUNT)));
  const isMuted = clampedPct === 0;
  const readout = volumePct === null && !dragging ? "--%" : `${clampedPct}%`;

  return (
    <div
      className={`led-vol-dock ${!connected ? "disabled" : ""}`}
      data-theme={theme}
    >
      <div
        ref={trackRef}
        role="slider"
        tabIndex={connected ? 0 : -1}
        aria-label="Master volume"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={clampedPct}
        aria-disabled={!connected}
        className="led-vol-track"
        title="Click, drag, scroll, or use arrow keys to adjust volume"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onWheel={handleWheel}
        onKeyDown={handleKeyDown}
      >
        {SEGMENT_INDICES.map((segIdx) => {
          const lit = segIdx < activeSegments;
          return (
            <span
              key={segIdx}
              className={`led-vol-seg ${lit ? "lit" : ""}`}
              data-lit={lit ? "true" : "false"}
              aria-hidden="true"
            />
          );
        })}
      </div>
      <span className={`led-vol-readout mono ${isMuted ? "muted" : ""}`}>
        {readout}
      </span>
    </div>
  );
}
