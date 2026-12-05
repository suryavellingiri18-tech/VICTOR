import { useCallback, useEffect, useRef } from "react";
import { HandLandmarksState, ThemeMode, VisionState } from "../types/events";
import { VictorGlass } from "./VictorGlass";

interface GestureWindowProps {
  theme: ThemeMode;
  visionState: VisionState;
  handLandmarks: HandLandmarksState;
  onToggleFeed: () => void;
  onTurnOff: () => void;
}

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const GESTURE_LABELS: Record<string, string> = {
  none: "No hand",
  hand: "Hand ready",
  point: "Index pointing",
  pinch_hold: "Pinch engaging",
  pinch: "Pinch volume",
  open_palm: "Open palm",
  palm_hold: "Palm hold trigger",
  closed_fist: "Closed fist",
  fist_hold: "Fist mute toggle",
  swipe_prev: "Swipe previous",
  swipe_next: "Swipe next",
};

export function GestureWindow({
  theme,
  visionState,
  handLandmarks,
  onToggleFeed,
  onTurnOff,
}: GestureWindowProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const feedImgRef = useRef<HTMLImageElement | null>(null);
  const hasDecodedFrameRef = useRef(false);
  const latestRef = useRef({ theme, visionState, handLandmarks });
  latestRef.current = { theme, visionState, handLandmarks };

  const drawFrame = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { theme: curTheme, visionState: curVis, handLandmarks: curHand } = latestRef.current;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(160, Math.round(rect.width));
    const h = Math.max(76, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const isObsidian = curTheme === "obsidian";
    const ink = isObsidian ? "243, 244, 246" : "22, 24, 29";
    const showVideo = curVis.show_feed && Boolean(curHand.frame_b64) && hasDecodedFrameRef.current;
    const img = feedImgRef.current;

    if (showVideo && img && img.complete && img.naturalWidth > 0) {
      // Aspect-fit cover crop onto rounded viewport + subtle contrast veil for landmarks
      const imgAspect = img.naturalWidth / img.naturalHeight;
      const boxAspect = w / h;
      let drawW = w;
      let drawH = h;
      let dx = 0;
      let dy = 0;
      if (imgAspect > boxAspect) {
        drawH = h;
        drawW = h * imgAspect;
        dx = (w - drawW) / 2;
      } else {
        drawW = w;
        drawH = w / imgAspect;
        dy = (h - drawH) / 2;
      }
      ctx.save();
      ctx.globalAlpha = isObsidian ? 0.88 : 0.94;
      ctx.drawImage(img, dx, dy, drawW, drawH);
      ctx.fillStyle = isObsidian ? "rgba(7, 8, 12, 0.28)" : "rgba(255, 255, 255, 0.12)";
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
    } else {
      // Calibration dot-matrix backdrop in skeleton-only ("Dots") mode
      const cols = 14;
      const rows = 7;
      ctx.fillStyle = `rgba(${ink}, ${isObsidian ? 0.14 : 0.11})`;
      for (let r = 0; r <= rows; r += 1) {
        for (let c = 0; c <= cols; c += 1) {
          const gx = 10 + (c / cols) * (w - 20);
          const gy = 8 + (r / rows) * (h - 16);
          ctx.beginPath();
          ctx.arc(gx, gy, 0.9, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    if (!curHand.detected || curHand.landmarks.length < 21) {
      return;
    }

    const padX = showVideo ? 0 : 12;
    const padY = showVideo ? 0 : 8;
    const spanW = w - padX * 2;
    const spanH = h - padY * 2;

    const pts = curHand.landmarks.map(([nx, ny]) => [
      padX + Math.max(0, Math.min(1, nx)) * spanW,
      padY + Math.max(0, Math.min(1, ny)) * spanH,
    ]);

    const activeTrigger =
      curHand.gesture === "pinch" ||
      curHand.gesture === "palm_hold" ||
      curHand.gesture === "fist_hold" ||
      curHand.gesture === "swipe_prev" ||
      curHand.gesture === "swipe_next";

    // Skeletal connections
    ctx.strokeStyle = activeTrigger
      ? "rgba(225, 29, 72, 0.85)"
      : showVideo
        ? "rgba(255, 255, 255, 0.72)"
        : `rgba(${ink}, ${isObsidian ? 0.36 : 0.3})`;
    ctx.lineWidth = showVideo ? 1.5 : 1.25;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }

    // 21 landmark dots (crimson reserved for active pinch tips or triggered gesture)
    for (let i = 0; i < 21; i += 1) {
      const isPinchTip =
        (curHand.gesture === "pinch" || curHand.gesture === "pinch_hold") &&
        (i === 4 || i === 8);
      const isCrimson = activeTrigger || isPinchTip;
      const radius = isPinchTip ? 3.4 : i % 4 === 0 && i > 0 ? 2.5 : 2.0;
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], radius, 0, Math.PI * 2);
      ctx.fillStyle = isCrimson ? "#E11D48" : showVideo ? "#F8FAFC" : `rgb(${ink})`;
      ctx.fill();
    }
  }, []);

  // Decode incoming base64 JPEG frames smoothly without flicker
  useEffect(() => {
    if (!visionState.show_feed || !handLandmarks.frame_b64) {
      hasDecodedFrameRef.current = false;
      drawFrame();
      return;
    }
    if (!feedImgRef.current) {
      feedImgRef.current = new Image();
    }
    const img = feedImgRef.current;
    img.onload = () => {
      hasDecodedFrameRef.current = true;
      drawFrame();
    };
    img.src = `data:image/jpeg;base64,${handLandmarks.frame_b64}`;
  }, [visionState.show_feed, handLandmarks.frame_b64, drawFrame]);

  useEffect(() => {
    drawFrame();
  }, [theme, visionState.show_feed, handLandmarks, drawFrame]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || typeof ResizeObserver === "undefined") return undefined;
    const ro = new ResizeObserver(() => drawFrame());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [drawFrame]);

  const gestureLabel = GESTURE_LABELS[handLandmarks.gesture] || handLandmarks.gesture;

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="bento-card gesture-window-tile"
      ariaLabel="Vision hand gesture tracker"
    >
      <div className="tile-head-row">
        <span className="tile-kicker">Vision</span>
        <div className="tile-head-actions">
          <span className="notice-count-meta">
            {visionState.camera_ok ? (
              <>
                <span className="mono">{Math.round(visionState.fps)}</span> fps
              </>
            ) : visionState.error ? (
              "Unavailable"
            ) : (
              "Starting"
            )}
          </span>
          {visionState.camera_ok && (
            <button
              type="button"
              className={`micro-action-btn specular-rim ${visionState.show_feed ? "active" : ""}`}
              onClick={onToggleFeed}
              aria-pressed={visionState.show_feed}
              title={
                visionState.show_feed
                  ? "Switch to landmark dots only"
                  : "Show live camera feed"
              }
            >
              {visionState.show_feed ? "Feed" : "Dots"}
            </button>
          )}
          <button
            type="button"
            className="micro-action-btn specular-rim"
            onClick={onTurnOff}
            title="Turn off camera vision"
          >
            Off
          </button>
        </div>
      </div>

      {visionState.error && !visionState.camera_ok ? (
        <div className="gesture-error" role="alert">
          {visionState.error}
        </div>
      ) : (
        <>
          <div className="gesture-canvas-wrap">
            <canvas ref={canvasRef} className="gesture-canvas" aria-hidden="true" />
          </div>
          <div className="gesture-status-row">
            <span className="compact-sub">
              {handLandmarks.detected ? gestureLabel : "No hand detected"}
            </span>
            {handLandmarks.pinch_pct !== null ? (
              <span className="compact-sub mono">{handLandmarks.pinch_pct}%</span>
            ) : handLandmarks.detected ? (
              <span className="compact-sub mono">
                {Math.round(handLandmarks.confidence * 100)}%
              </span>
            ) : null}
          </div>
        </>
      )}
    </VictorGlass>
  );
}
