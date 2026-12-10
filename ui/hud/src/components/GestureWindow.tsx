import { memo, RefObject, useCallback, useEffect, useRef } from "react";
import { HandLandmarksState, ThemeMode, VisionState } from "../types/events";
import { VictorGlass } from "./VictorGlass";

interface GestureWindowProps {
  theme: ThemeMode;
  visionState: VisionState;
  handLandmarks: HandLandmarksState;
  handLandmarksRef?: RefObject<HandLandmarksState>;
  paused?: boolean;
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

export const GestureWindow = memo(function GestureWindow({
  theme,
  visionState,
  handLandmarks,
  handLandmarksRef,
  paused = false,
  onToggleFeed,
  onTurnOff,
}: GestureWindowProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const feedImgRef = useRef<HTMLImageElement | null>(null);
  const lastFrameB64Ref = useRef<string | null>(null);
  const hasDecodedFrameRef = useRef(false);
  const needsDrawRef = useRef(true);
  const lastDrawnHandRef = useRef<HandLandmarksState | null>(null);
  const lastDrawnVisRef = useRef<VisionState | null>(null);
  const lastDrawnThemeRef = useRef<ThemeMode | null>(null);
  const latestRef = useRef({ theme, visionState, handLandmarks, handLandmarksRef });
  latestRef.current = { theme, visionState, handLandmarks, handLandmarksRef };

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
    lastFrameB64Ref.current = null;
    hasDecodedFrameRef.current = false;
  }, []);

  const drawFrame = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { theme: curTheme, visionState: curVis, handLandmarks: discreteHand, handLandmarksRef: liveRef } =
      latestRef.current;
    const curHand = liveRef?.current ?? discreteHand;

    const rect = canvas.getBoundingClientRect();
    const w = Math.max(160, Math.round(rect.width));
    const h = Math.max(76, Math.round(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    const sizeChanged = canvas.width !== pw || canvas.height !== ph;
    if (sizeChanged) {
      canvas.width = pw;
      canvas.height = ph;
    }

    if (
      !sizeChanged &&
      !needsDrawRef.current &&
      curHand === lastDrawnHandRef.current &&
      curVis === lastDrawnVisRef.current &&
      curTheme === lastDrawnThemeRef.current
    ) {
      return;
    }
    needsDrawRef.current = false;
    lastDrawnHandRef.current = curHand;
    lastDrawnVisRef.current = curVis;
    lastDrawnThemeRef.current = curTheme;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const nextB64 = curVis.show_feed ? curHand.frame_b64 : null;
    if (!nextB64) {
      lastFrameB64Ref.current = null;
      hasDecodedFrameRef.current = false;
    } else if (nextB64 !== lastFrameB64Ref.current) {
      lastFrameB64Ref.current = nextB64;
      if (!feedImgRef.current) {
        feedImgRef.current = new Image();
      }
      const img = feedImgRef.current;
      img.onload = () => {
        hasDecodedFrameRef.current = true;
        needsDrawRef.current = true;
      };
      img.src = `data:image/jpeg;base64,${nextB64}`;
    }

    const isObsidian = curTheme === "obsidian";
    const ink = isObsidian ? "243, 244, 246" : "15, 23, 42";
    const showVideo = Boolean(curVis.show_feed && nextB64 && hasDecodedFrameRef.current);
    const img = feedImgRef.current;

    if (showVideo && img && img.complete && img.naturalWidth > 0) {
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
      ctx.fillStyle = isObsidian ? "rgba(7, 8, 12, 0.32)" : "rgba(255, 255, 255, 0.14)";
      ctx.fillRect(0, 0, w, h);
      ctx.restore();
    } else {
      // Monochrome calibration dot-matrix backdrop (default lightweight 2D mode)
      const cols = 14;
      const rows = 7;
      ctx.fillStyle = `rgba(${ink}, ${isObsidian ? 0.14 : 0.12})`;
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

    // Monochrome skeletal connections, shifting to crimson on active trigger
    ctx.strokeStyle = activeTrigger
      ? "rgba(255, 42, 42, 0.88)"
      : showVideo
        ? "rgba(255, 255, 255, 0.72)"
        : `rgba(${ink}, ${isObsidian ? 0.42 : 0.34})`;
    ctx.lineWidth = showVideo ? 1.5 : 1.35;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }

    // Pinch tether line between thumb #4 and index #8
    const isPinching = curHand.gesture === "pinch" || curHand.gesture === "pinch_hold";
    if (isPinching) {
      ctx.save();
      ctx.strokeStyle = "rgba(255, 42, 42, 0.92)";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(pts[4][0], pts[4][1]);
      ctx.lineTo(pts[8][0], pts[8][1]);
      ctx.stroke();
      ctx.restore();
    }

    // 21 landmark dots (crimson reserved for fingertips/pinch or triggered gesture)
    for (let i = 0; i < 21; i += 1) {
      const isPinchTip = isPinching && (i === 4 || i === 8);
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      const isCrimson = activeTrigger || isPinchTip || (isTip && curHand.gesture !== "none");
      const radius = isPinchTip ? 3.5 : isTip ? 2.6 : 1.9;
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], radius, 0, Math.PI * 2);
      ctx.fillStyle = isCrimson ? "#FF2A2A" : showVideo ? "#F8FAFC" : `rgb(${ink})`;
      ctx.fill();
    }

    // Live canvas-drawn pinch/handedness HUD readout (zero React re-render)
    ctx.save();
    ctx.font = "500 10px monospace";
    ctx.fillStyle = `rgba(${ink}, 0.72)`;
    const handedTag =
      curHand.handedness && curHand.handedness !== "Unknown" ? curHand.handedness.toUpperCase() : "";
    if (handedTag) {
      ctx.fillText(handedTag, 8, 14);
    }
    if (curHand.pinch_pct !== null) {
      const volText = `VOL ${curHand.pinch_pct}%`;
      const tw = ctx.measureText(volText).width;
      ctx.fillStyle = "#FF2A2A";
      ctx.fillText(volText, w - tw - 8, 14);
    }
    ctx.restore();
  }, []);

  // Continuous ref-driven requestAnimationFrame loop (zero 20Hz React re-renders, paused in Standby)
  useEffect(() => {
    if (paused) {
      return undefined;
    }
    let rafId = 0;
    const tick = () => {
      if (!document.hidden) {
        drawFrame();
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      clearCanvas();
    };
  }, [drawFrame, clearCanvas, paused]);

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
        <span className="tile-kicker">Vision · 2D</span>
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
                  ? "Switch to lightweight 21-point canvas only"
                  : "Enable camera video underlay"
              }
            >
              {visionState.show_feed ? "Feed" : "2D"}
            </button>
          )}
          <button
            type="button"
            className="micro-action-btn specular-rim"
            onClick={() => {
              clearCanvas();
              onTurnOff();
            }}
            title="Turn off hand vision (G)"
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
            <span className="compact-sub mono">
              {handLandmarks.detected ? `${Math.round(handLandmarks.confidence * 100)}%` : "G"}
            </span>
          </div>
        </>
      )}
    </VictorGlass>
  );
});
