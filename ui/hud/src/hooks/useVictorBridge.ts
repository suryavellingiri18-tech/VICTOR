import { useCallback, useEffect, useRef, useState } from "react";
import {
  AssistantState,
  FeedEntry,
  HandLandmarksState,
  TelemetrySnapshot,
  ToolCallChip,
  TurnEntry,
  VictorEvent,
  VisionState,
} from "../types/events";

const INITIAL_VISION_STATE: VisionState = {
  active: false,
  camera_ok: false,
  fps: 0,
  show_feed: true,
  error: null,
};

const INITIAL_HAND_LANDMARKS: HandLandmarksState = {
  detected: false,
  landmarks: [],
  gesture: "none",
  confidence: 0,
  pinch_pct: null,
  frame_b64: null,
};

function isTransientAckText(text: string): boolean {
  const norm = text.trim().toLowerCase().replace(/\.+$/, "");
  return norm === "" || norm === "acknowledged" || norm === "command acknowledged";
}

const INITIAL_TELEMETRY: TelemetrySnapshot = {
  cpu_pct: null,
  ram_pct: null,
  ram_used_gb: null,
  ram_total_gb: null,
  gpu_pct: null,
  vram_used_mb: null,
  vram_total_mb: null,
  has_battery: null,
  battery_pct: null,
  battery_charging: null,
  battery_plugged_in: null,
  battery_seconds_remaining: null,
  volume_pct: null,
  network_connected: null,
  network_type: null,
};

function asNullableNumber(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function asNullableBool(v: unknown): boolean | null {
  return typeof v === "boolean" ? v : null;
}

function asNullableString(v: unknown): string | null {
  return typeof v === "string" && v.trim() ? v : null;
}

export interface VictorBridgeHook {
  connected: boolean;
  assistantState: AssistantState;
  stateReason: string;
  telemetry: TelemetrySnapshot;
  cpuHistory: number[];
  ramHistory: number[];
  gpuHistory: number[];
  feed: FeedEntry[];
  notices: FeedEntry[];
  turns: TurnEntry[];
  latestResponse: FeedEntry | null;
  recentTools: ToolCallChip[];
  lastSignalPulseAt: number | null;
  lastSignalKind: "tool" | "cloud" | null;
  visionState: VisionState;
  handLandmarks: HandLandmarksState;
  seq: number;
  wsUrl: string;
  dismissNotice: (id: string) => void;
  clearNotices: () => void;
  sendAsk: (text: string) => boolean;
  sendSetVolume: (level: number) => boolean;
  sendSetMute: (mute: boolean) => boolean;
  sendStopTts: () => boolean;
  sendOpenApp: (app: string) => boolean;
  sendMediaControl: (action: "play_pause" | "next" | "prev") => boolean;
  sendQuickLock: () => boolean;
  sendSetVision: (enabled: boolean, showFeed?: boolean) => boolean;
  sendSetVisionFeed: (enabled: boolean) => boolean;
}

export function useVictorBridge(): VictorBridgeHook {
  const params = new URLSearchParams(window.location.search);
  const port = params.get("port") || "8765";
  const wsUrl = `ws://127.0.0.1:${port}`;

  const [connected, setConnected] = useState(false);
  const [assistantState, setAssistantState] = useState<AssistantState>("IDLE");
  const [stateReason, setStateReason] = useState("Connecting...");
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>(INITIAL_TELEMETRY);
  const [cpuHistory, setCpuHistory] = useState<number[]>([]);
  const [ramHistory, setRamHistory] = useState<number[]>([]);
  const [gpuHistory, setGpuHistory] = useState<number[]>([]);
  const [feed, setFeed] = useState<FeedEntry[]>([]);
  const [notices, setNotices] = useState<FeedEntry[]>([]);
  const [turns, setTurns] = useState<TurnEntry[]>([]);
  const [recentTools, setRecentTools] = useState<ToolCallChip[]>([]);
  const [lastSignalPulseAt, setLastSignalPulseAt] = useState<number | null>(null);
  const [lastSignalKind, setLastSignalKind] = useState<"tool" | "cloud" | null>(null);
  const [visionState, setVisionState] = useState<VisionState>(INITIAL_VISION_STATE);
  const [handLandmarks, setHandLandmarks] = useState<HandLandmarksState>(INITIAL_HAND_LANDMARKS);
  const [seq, setSeq] = useState(0);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);

  const applyEvent = useCallback((ev: VictorEvent, fromSnapshot = false) => {
    if (!ev || !ev.type) return;
    if (typeof ev.seq === "number") {
      setSeq(ev.seq);
    }
    const p = ev.payload || {};

    if (ev.type === "SNAPSHOT") {
      const snapState = (p.state as AssistantState) || "IDLE";
      setAssistantState(snapState);
      setStateReason("Synchronized");
      const buffered = Array.isArray(p.events) ? (p.events as VictorEvent[]) : [];
      setFeed([]);
      setNotices([]);
      setTurns([]);
      setRecentTools([]);
      setLastSignalPulseAt(null);
      setLastSignalKind(null);
      setVisionState(INITIAL_VISION_STATE);
      setHandLandmarks(INITIAL_HAND_LANDMARKS);
      for (const item of buffered) {
        applyEvent(item, true);
      }
      return;
    }

    if (ev.type === "STATE_CHANGED") {
      const nextState = (p.state as AssistantState) || "IDLE";
      setAssistantState(nextState);
      setStateReason(typeof p.reason === "string" ? p.reason : "");
      return;
    }

    if (ev.type === "telemetry_updated") {
      const snap: TelemetrySnapshot = {
        cpu_pct: asNullableNumber(p.cpu_pct),
        ram_pct: asNullableNumber(p.ram_pct),
        ram_used_gb: asNullableNumber(p.ram_used_gb),
        ram_total_gb: asNullableNumber(p.ram_total_gb),
        gpu_pct: asNullableNumber(p.gpu_pct),
        vram_used_mb: asNullableNumber(p.vram_used_mb),
        vram_total_mb: asNullableNumber(p.vram_total_mb),
        has_battery: asNullableBool(p.has_battery),
        battery_pct: asNullableNumber(p.battery_pct),
        battery_charging: asNullableBool(p.battery_charging),
        battery_plugged_in: asNullableBool(p.battery_plugged_in),
        battery_seconds_remaining: asNullableNumber(p.battery_seconds_remaining),
        volume_pct: asNullableNumber(p.volume_pct),
        network_connected: asNullableBool(p.network_connected),
        network_type: asNullableString(p.network_type),
      };
      setTelemetry(snap);
      if (snap.cpu_pct !== null) {
        setCpuHistory((prev) => [...prev.slice(-27), snap.cpu_pct!]);
      }
      if (snap.ram_pct !== null) {
        setRamHistory((prev) => [...prev.slice(-27), snap.ram_pct!]);
      }
      if (snap.gpu_pct !== null) {
        setGpuHistory((prev) => [...prev.slice(-27), snap.gpu_pct!]);
      }
      return;
    }

    if (ev.type === "USER_TRANSCRIPT") {
      const text = typeof p.text === "string" ? p.text : "";
      if (!text) return;
      const entry: FeedEntry = {
        id: `u-${ev.seq}-${ev.timestamp}`,
        kind: "user",
        title: "YOU",
        text,
        meta: typeof p.source === "string" ? p.source : "voice",
        timestamp: ev.timestamp,
      };
      setFeed((prev) => [...prev.slice(-49), entry]);
      setTurns((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.userText === text && isTransientAckText(last.replyText) && !last.isError) {
          return prev;
        }
        return [
          ...prev.slice(-15),
          {
            id: `turn-${ev.seq}-${ev.timestamp}`,
            userText: text,
            userSource: entry.meta,
            replyText: "",
            replyTitle: "VICTOR",
            meta: "",
            isError: false,
            tools: [],
            timestamp: ev.timestamp,
          },
        ];
      });
      return;
    }

    if (ev.type === "ASSISTANT_RESPONSE") {
      const text = typeof p.text === "string" ? p.text : "";
      if (isTransientAckText(text)) {
        return;
      }
      const providerName = typeof p.provider === "string" ? p.provider.trim() : "";
      if (
        !fromSnapshot &&
        providerName !== "" &&
        !["reflex", "ollama"].includes(providerName.toLowerCase())
      ) {
        setLastSignalPulseAt(Date.now());
        setLastSignalKind("cloud");
      }
      const meta = [
        typeof p.route === "string" ? p.route : "",
        typeof p.intent === "string" ? p.intent : "",
        providerName,
        typeof p.latency_ms === "number" ? `${p.latency_ms.toFixed(1)} ms` : "",
      ]
        .filter(Boolean)
        .join(" · ");
      const entry: FeedEntry = {
        id: `a-${ev.seq}-${ev.timestamp}`,
        kind: "assistant",
        title: "VICTOR",
        text,
        meta,
        timestamp: ev.timestamp,
      };
      setFeed((prev) => [...prev.slice(-49), entry]);
      setTurns((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.replyText === text && !last.isError) {
          return prev;
        }
        if (last && (isTransientAckText(last.replyText) || (!last.replyText && !last.isError))) {
          const updated = [...prev];
          updated[updated.length - 1] = {
            ...last,
            replyText: text,
            replyTitle: "VICTOR",
            meta,
            isError: false,
            timestamp: ev.timestamp,
          };
          return updated;
        }
        return [
          ...prev.slice(-15),
          {
            id: `turn-${ev.seq}-${ev.timestamp}`,
            userText: "",
            userSource: "",
            replyText: text,
            replyTitle: "VICTOR",
            meta,
            isError: false,
            tools: [],
            timestamp: ev.timestamp,
          },
        ];
      });
      return;
    }

    if (ev.type === "TOOL_CALLED") {
      const chip: ToolCallChip = {
        id: `t-${ev.seq}-${ev.timestamp}`,
        tool_name: typeof p.tool_name === "string" ? p.tool_name : "tool",
        ok: Boolean(p.ok),
        summary: typeof p.summary === "string" ? p.summary : "",
        intent: typeof p.intent === "string" ? p.intent : "",
        timestamp: ev.timestamp,
      };
      setRecentTools((prev) => [chip, ...prev.slice(0, 15)]);
      if (!fromSnapshot) {
        setLastSignalPulseAt(Date.now());
        setLastSignalKind("tool");
      }
      setTurns((prev) => {
        const last = prev[prev.length - 1];
        const ageMs = last ? Math.abs(Date.parse(ev.timestamp) - Date.parse(last.timestamp)) : Infinity;
        const belongsToCurrentTurn =
          Boolean(last) &&
          (isTransientAckText(last.replyText) || (Boolean(last.userText) && ageMs < 5000));
        if (last && belongsToCurrentTurn) {
          const dupTool = last.tools.some(
            (t) => t.tool_name === chip.tool_name && t.summary === chip.summary,
          );
          if (dupTool) return prev;
          const updated = [...prev];
          updated[updated.length - 1] = {
            ...last,
            tools: [...last.tools.slice(-5), chip],
          };
          return updated;
        }
        if (last && last.userText === "" && last.replyText === chip.summary && !chip.summary) {
          return prev;
        }
        return [
          ...prev.slice(-15),
          {
            id: `turn-tool-${ev.seq}-${ev.timestamp}`,
            userText: "",
            userSource: "hud",
            replyText: chip.summary,
            replyTitle: chip.tool_name,
            meta: chip.intent || "TOOL",
            isError: !chip.ok,
            tools: [chip],
            timestamp: ev.timestamp,
          },
        ];
      });
      return;
    }

    if (ev.type === "VISION_STATE") {
      const active = Boolean(p.active);
      const showFeed = typeof p.show_feed === "boolean" ? p.show_feed : true;
      setVisionState({
        active,
        camera_ok: Boolean(p.camera_ok),
        fps: asNullableNumber(p.fps) ?? 0,
        show_feed: showFeed,
        error: asNullableString(p.error),
      });
      if (!active) {
        setHandLandmarks(INITIAL_HAND_LANDMARKS);
      } else if (!showFeed) {
        setHandLandmarks((prev) => ({ ...prev, frame_b64: null }));
      }
      return;
    }

    if (ev.type === "HAND_LANDMARKS") {
      const rawPts = Array.isArray(p.landmarks) ? p.landmarks : [];
      const landmarks: Array<[number, number]> = [];
      for (const pt of rawPts) {
        if (
          Array.isArray(pt) &&
          pt.length >= 2 &&
          typeof pt[0] === "number" &&
          typeof pt[1] === "number"
        ) {
          landmarks.push([pt[0], pt[1]]);
        }
      }
      setHandLandmarks({
        detected: Boolean(p.detected) && landmarks.length >= 21,
        landmarks,
        gesture: typeof p.gesture === "string" ? p.gesture : "none",
        confidence: asNullableNumber(p.confidence) ?? 0,
        pinch_pct: asNullableNumber(p.pinch_pct),
        frame_b64: asNullableString(p.frame_b64),
      });
      return;
    }

    if (ev.type === "SYSTEM_NOTICE" && !fromSnapshot) {
      const msg = typeof p.message === "string" ? p.message : "";
      if (!msg) return;
      const entry: FeedEntry = {
        id: `n-${ev.seq}-${ev.timestamp}`,
        kind: "notice",
        title: "SYSTEM",
        text: msg,
        meta: typeof p.source === "string" ? p.source : "",
        timestamp: ev.timestamp,
      };
      setFeed((prev) => [...prev.slice(-49), entry]);
      setNotices((prev) => [entry, ...prev.slice(0, 19)]);
      return;
    }

    if (ev.type === "ERROR") {
      const msg = typeof p.message === "string" ? p.message : "Unknown error";
      const entry: FeedEntry = {
        id: `e-${ev.seq}-${ev.timestamp}`,
        kind: "error",
        title: "ERROR",
        text: msg,
        meta: typeof p.source === "string" ? p.source : "",
        timestamp: ev.timestamp,
      };
      setFeed((prev) => [...prev.slice(-49), entry]);
      setNotices((prev) => [entry, ...prev.slice(0, 19)]);
      setTurns((prev) => {
        if (prev.length > 0 && !prev[prev.length - 1].replyText) {
          const updated = [...prev];
          updated[updated.length - 1] = {
            ...updated[updated.length - 1],
            replyText: msg,
            replyTitle: "ERROR",
            meta: entry.meta,
            isError: true,
          };
          return updated;
        }
        return prev;
      });
    }
  }, []);

  useEffect(() => {
    unmountedRef.current = false;

    const connect = () => {
      if (unmountedRef.current) return;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.addEventListener("open", () => {
        if (unmountedRef.current) return;
        setConnected(true);
        setStateReason("Bridge online");
      });

      ws.addEventListener("message", (msg) => {
        try {
          const parsed = JSON.parse(String(msg.data)) as VictorEvent;
          applyEvent(parsed, false);
        } catch {
          // Ignore malformed frame JSON
        }
      });

      ws.addEventListener("close", () => {
        if (unmountedRef.current) return;
        setConnected(false);
        setAssistantState("IDLE");
        setStateReason("Reconnecting...");
        setVisionState(INITIAL_VISION_STATE);
        setHandLandmarks(INITIAL_HAND_LANDMARKS);
        reconnectTimerRef.current = window.setTimeout(connect, 1500);
      });

      ws.addEventListener("error", () => {
        try {
          ws.close();
        } catch {
          // Ignore close error
        }
      });
    };

    connect();
    return () => {
      unmountedRef.current = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      if (wsRef.current) {
        try {
          wsRef.current.close();
        } catch {
          // Ignore close error
        }
      }
    };
  }, [applyEvent, wsUrl]);

  const sendPayload = useCallback((payload: Record<string, unknown>): boolean => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    ws.send(JSON.stringify(payload));
    return true;
  }, []);

  const dismissNotice = useCallback((id: string) => {
    setNotices((prev) => prev.filter((n) => n.id !== id));
  }, []);

  const clearNotices = useCallback(() => {
    setNotices([]);
  }, []);

  const sendAsk = useCallback(
    (text: string): boolean => {
      const clean = text.trim();
      if (!clean) return false;
      return sendPayload({ cmd: "ask", text: clean });
    },
    [sendPayload]
  );

  const sendSetVolume = useCallback(
    (level: number): boolean => {
      const clamped = Math.max(0, Math.min(100, Math.round(level)));
      return sendPayload({ cmd: "set_volume", level: clamped });
    },
    [sendPayload]
  );

  const sendSetMute = useCallback(
    (mute: boolean): boolean => {
      return sendPayload({ cmd: "set_mute", mute });
    },
    [sendPayload]
  );

  const sendStopTts = useCallback((): boolean => {
    return sendPayload({ cmd: "stop_tts" });
  }, [sendPayload]);

  const sendOpenApp = useCallback(
    (app: string): boolean => {
      return sendPayload({ cmd: "open_app", app });
    },
    [sendPayload]
  );

  const sendMediaControl = useCallback(
    (action: "play_pause" | "next" | "prev"): boolean => {
      return sendPayload({ cmd: "media_control", action });
    },
    [sendPayload]
  );

  const sendQuickLock = useCallback((): boolean => {
    return sendPayload({ cmd: "quick_action", action: "lock", confirmed: true });
  }, [sendPayload]);

  const sendSetVision = useCallback(
    (enabled: boolean, showFeed?: boolean): boolean => {
      const payload: Record<string, unknown> = { cmd: "set_vision", enabled: Boolean(enabled) };
      if (typeof showFeed === "boolean") {
        payload.show_feed = showFeed;
      }
      return sendPayload(payload);
    },
    [sendPayload],
  );

  const sendSetVisionFeed = useCallback(
    (enabled: boolean): boolean => {
      return sendPayload({ cmd: "set_vision_feed", enabled: Boolean(enabled) });
    },
    [sendPayload],
  );

  const latestResponse =
    [...feed].reverse().find((item) => item.kind === "assistant" || item.kind === "error") ?? null;

  return {
    connected,
    assistantState,
    stateReason,
    telemetry,
    cpuHistory,
    ramHistory,
    gpuHistory,
    feed,
    notices,
    turns,
    latestResponse,
    recentTools,
    lastSignalPulseAt,
    lastSignalKind,
    visionState,
    handLandmarks,
    seq,
    wsUrl,
    dismissNotice,
    clearNotices,
    sendAsk,
    sendSetVolume,
    sendSetMute,
    sendStopTts,
    sendOpenApp,
    sendMediaControl,
    sendQuickLock,
    sendSetVision,
    sendSetVisionFeed,
  };
}
