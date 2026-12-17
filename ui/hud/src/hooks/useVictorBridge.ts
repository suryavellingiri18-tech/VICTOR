import { RefObject, useCallback, useEffect, useRef, useState } from "react";
import { isDemoQueryParamEnabled, VictorMockBridge } from "../demo/mockBridge";
import { getWsBootstrap, isTauriRuntime } from "../tauri/bridge";
import {
  AssistantState,
  CalendarMeeting,
  FeedEntry,
  HandLandmarksState,
  MediaSessionSnapshot,
  MemoryFact,
  PendingConfirmationState,
  PersistedTurn,
  SetupStatusSnapshot,
  TaskFlowState,
  TaskItem,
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
  show_feed: false,
  error: null,
};

const INITIAL_HAND_LANDMARKS: HandLandmarksState = {
  detected: false,
  landmarks: [],
  handedness: "Unknown",
  pinch_distance: null,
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

export type BridgeConnectionMode = "demo" | "ws" | "offline";

export interface VictorBridgeHook {
  connected: boolean;
  wsConnected: boolean;
  isInteractive: boolean;
  connectionMode: BridgeConnectionMode;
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
  handLandmarksRef: RefObject<HandLandmarksState>;
  micLevel: number;
  voiceOutputEnabled: boolean;
  memoryFacts: MemoryFact[];
  tasks: TaskItem[];
  meetings: CalendarMeeting[];
  persistedTurns: PersistedTurn[];
  taskFlow: TaskFlowState | null;
  pendingConfirmation: PendingConfirmationState | null;
  setupStatus: SetupStatusSnapshot | null;
  seq: number;
  wsUrl: string;
  isDemoMode: boolean;
  setDemoMode: (enabled: boolean) => void;
  toggleDemoMode: () => void;
  dismissNotice: (id: string) => void;
  clearNotices: () => void;
  dismissTaskFlow: () => void;
  sendAsk: (text: string) => boolean;
  sendSetVolume: (level: number) => boolean;
  sendSetMute: (mute: boolean) => boolean;
  sendStopTts: () => boolean;
  sendListenOnce: () => boolean;
  sendCancelListen: () => boolean;
  sendSetVoiceOutput: (enabled: boolean) => boolean;
  sendOpenApp: (app: string) => boolean;
  sendMediaControl: (action: "play_pause" | "next" | "prev") => boolean;
  sendQuickLock: () => boolean;
  sendConfirmAction: (actionId: string) => boolean;
  sendCancelAction: (actionId?: string) => boolean;
  sendSetVision: (enabled: boolean, showFeed?: boolean) => boolean;
  sendSetVisionFeed: (enabled: boolean) => boolean;
  sendSyncArchive: () => boolean;
  sendGetSetupStatus: () => boolean;
  sendIndexRag: () => boolean;
  sendMemoryDelete: (target: { id?: number; query?: string }) => boolean;
  sendMemoryClear: () => boolean;
  sendTaskAdd: (title: string, dueHint?: string) => boolean;
  sendTaskToggle: (id: number) => boolean;
  sendTaskDelete: (id: number) => boolean;
  sendListMeetings: (dateIso?: string) => boolean;
  sendAddMeeting: (dateIso: string, title: string, timeStr?: string) => boolean;
  sendDeleteMeeting: (target: { id?: number; title?: string }) => boolean;
}

let cachedBridgeToken = "";

function extractAndStripHashToken(): string {
  if (typeof window === "undefined") return cachedBridgeToken;
  const rawHash = window.location.hash || "";
  if (rawHash) {
    const cleaned = rawHash.startsWith("#") ? rawHash.slice(1) : rawHash;
    const hashParams = new URLSearchParams(cleaned);
    const tok = hashParams.get("token");
    if (tok && tok.trim()) {
      cachedBridgeToken = tok.trim();
      hashParams.delete("token");
      const remaining = hashParams.toString();
      const nextUrl =
        window.location.pathname +
        window.location.search +
        (remaining ? `#${remaining}` : "");
      try {
        window.history.replaceState(null, "", nextUrl);
      } catch {
        // Ignore history API errors in restricted contexts
      }
      return cachedBridgeToken;
    }
  }
  const queryParams = new URLSearchParams(window.location.search);
  const queryTok = queryParams.get("token");
  if (queryTok && queryTok.trim()) {
    cachedBridgeToken = queryTok.trim();
  }
  return cachedBridgeToken;
}

export interface VictorBridgeOptions {
  standby?: boolean;
}

export function useVictorBridge(options: VictorBridgeOptions = {}): VictorBridgeHook {
  const standbyPausedRef = useRef<boolean>(Boolean(options.standby));
  standbyPausedRef.current = Boolean(options.standby);
  const params = new URLSearchParams(window.location.search);
  const initialPort = params.get("port") || "8765";
  const [wsPort, setWsPort] = useState<string>(initialPort);
  const [bootstrapReady, setBootstrapReady] = useState<boolean>(
    () => !isTauriRuntime() || Boolean(extractAndStripHashToken()),
  );
  const wsUrl = `ws://127.0.0.1:${wsPort}`;
  const tokenRef = useRef<string>(extractAndStripHashToken());

  const [isDemoMode, setIsDemoMode] = useState<boolean>(isDemoQueryParamEnabled);
  const [wsConnected, setWsConnected] = useState(false);
  const [assistantState, setAssistantState] = useState<AssistantState>("IDLE");
  const [stateReason, setStateReason] = useState(() =>
    isDemoQueryParamEnabled() ? "Demo Bridge (?demo=1)" : "Connecting...",
  );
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
  const handLandmarksRef = useRef<HandLandmarksState>(INITIAL_HAND_LANDMARKS);
  const lastHandDiscreteRef = useRef<{ detected: boolean; gesture: string; handedness: string }>({
    detected: false,
    gesture: "none",
    handedness: "Unknown",
  });
  const [micLevel, setMicLevel] = useState(0);
  const [voiceOutputEnabled, setVoiceOutputEnabled] = useState(true);
  const [memoryFacts, setMemoryFacts] = useState<MemoryFact[]>([]);
  const [tasks, setTasks] = useState<TaskItem[]>([]);
  const [meetings, setMeetings] = useState<CalendarMeeting[]>([]);
  const [persistedTurns, setPersistedTurns] = useState<PersistedTurn[]>([]);
  const [taskFlow, setTaskFlow] = useState<TaskFlowState | null>(null);
  const [pendingConfirmation, setPendingConfirmation] = useState<PendingConfirmationState | null>(null);
  const [setupStatus, setSetupStatus] = useState<SetupStatusSnapshot | null>(null);
  const [seq, setSeq] = useState(0);

  const wsRef = useRef<WebSocket | null>(null);
  const mockBridgeRef = useRef<VictorMockBridge | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const reconnectAttemptRef = useRef<number>(0);
  const bootstrapFailedRef = useRef<boolean>(false);
  const taskClearTimerRef = useRef<number | null>(null);
  const confirmTimerRef = useRef<number | null>(null);
  const demoModeRef = useRef<boolean>(isDemoMode);
  const wsGenRef = useRef<number>(0);
  demoModeRef.current = isDemoMode;

  const clearTaskTimer = useCallback(() => {
    if (taskClearTimerRef.current !== null) {
      window.clearTimeout(taskClearTimerRef.current);
      taskClearTimerRef.current = null;
    }
  }, []);

  const scheduleTaskHide = useCallback(
    (delayMs = 3000) => {
      clearTaskTimer();
      taskClearTimerRef.current = window.setTimeout(() => {
        setTaskFlow((prev) => (prev && !prev.hasError ? null : prev));
        taskClearTimerRef.current = null;
      }, delayMs);
    },
    [clearTaskTimer],
  );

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
      handLandmarksRef.current = INITIAL_HAND_LANDMARKS;
      lastHandDiscreteRef.current = { detected: false, gesture: "none", handedness: "Unknown" };
      setHandLandmarks(INITIAL_HAND_LANDMARKS);
      setMicLevel(0);
      for (const item of buffered) {
        applyEvent(item, true);
      }
      return;
    }

    if (ev.type === "STATE_CHANGED") {
      const nextState = (p.state as AssistantState) || "IDLE";
      const reasonStr = typeof p.reason === "string" ? p.reason : "";
      setAssistantState(nextState);
      setStateReason(reasonStr);
      if (nextState === "IDLE" || nextState === "ERROR") {
        setMicLevel(0);
      }
      if (!fromSnapshot) {
        if (nextState === "THINKING") {
          clearTaskTimer();
          setTaskFlow((prev) => ({
            currentStage: "ANALYSIS",
            activeLabel: prev?.activeLabel || reasonStr || "Routing",
            startedAtMs: prev?.endedAtMs === null ? prev.startedAtMs : Date.now(),
            endedAtMs: null,
            hasError: false,
          }));
        } else if (nextState === "SPEAKING") {
          clearTaskTimer();
          setTaskFlow((prev) =>
            prev
              ? {
                  ...prev,
                  currentStage: "VALIDATION",
                  activeLabel: reasonStr || prev.activeLabel || "Responding",
                }
              : null,
          );
        } else if (nextState === "IDLE" && reasonStr === "turn_complete") {
          setTaskFlow((prev) =>
            prev
              ? {
                  ...prev,
                  currentStage: prev.hasError ? prev.currentStage : "COMPLETE",
                  endedAtMs: prev.endedAtMs ?? Date.now(),
                }
              : null,
          );
          scheduleTaskHide(3200);
        }
      }
      return;
    }

    if (ev.type === "audio_level") {
      const rms = typeof p.rms === "number" && Number.isFinite(p.rms) ? p.rms : 0;
      setMicLevel(Math.max(0, Math.min(1, rms)));
      return;
    }

    if (ev.type === "VOICE_STATE") {
      if (typeof p.voice_output === "boolean") {
        setVoiceOutputEnabled(p.voice_output);
      }
      return;
    }

    if (ev.type === "telemetry_updated") {
      if (standbyPausedRef.current && !fromSnapshot) {
        return;
      }
      const rawMedia = p.media;
      let parsedMedia: MediaSessionSnapshot | null = null;
      if (rawMedia && typeof rawMedia === "object" && !Array.isArray(rawMedia)) {
        const m = rawMedia as Record<string, unknown>;
        const rawStatus = m.playback_status;
        const playbackStatus: MediaSessionSnapshot["playback_status"] =
          rawStatus === "playing" || rawStatus === "paused" ? rawStatus : "stopped";
        parsedMedia = {
          active: Boolean(m.active),
          title: typeof m.title === "string" ? m.title : "",
          artist: typeof m.artist === "string" ? m.artist : "",
          playback_status: playbackStatus,
          duration_sec: asNullableNumber(m.duration_sec),
          source_app: typeof m.source_app === "string" ? m.source_app : "",
          thumbnail_b64: asNullableString(m.thumbnail_b64),
        };
      }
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
        media: parsedMedia,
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
      const sourceStr = typeof p.source === "string" ? p.source : "voice";
      if (!fromSnapshot) {
        clearTaskTimer();
        setTaskFlow({
          currentStage: "REQUEST",
          activeLabel: sourceStr,
          startedAtMs: Date.now(),
          endedAtMs: null,
          hasError: false,
        });
      }
      const entry: FeedEntry = {
        id: `u-${ev.seq}-${ev.timestamp}`,
        kind: "user",
        title: "YOU",
        text,
        meta: sourceStr,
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
      const routeLabel = [
        typeof p.route === "string" ? p.route : "",
        typeof p.intent === "string" ? p.intent : "",
      ]
        .filter(Boolean)
        .join(" · ");
      if (!fromSnapshot) {
        clearTaskTimer();
        setTaskFlow((prev) => ({
          currentStage: "VALIDATION",
          activeLabel: routeLabel || prev?.activeLabel || "Reply",
          startedAtMs: prev?.endedAtMs === null ? prev.startedAtMs : Date.now(),
          endedAtMs: null,
          hasError: false,
        }));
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
        clearTaskTimer();
        setTaskFlow((prev) => ({
          currentStage: "PROCESSING",
          activeLabel: chip.tool_name,
          startedAtMs: prev?.endedAtMs === null ? prev.startedAtMs : Date.now(),
          endedAtMs: chip.ok ? null : Date.now(),
          hasError: !chip.ok,
        }));
        if (!chip.ok) {
          scheduleTaskHide(4500);
        }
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
      const showFeed = typeof p.show_feed === "boolean" ? p.show_feed : false;
      setVisionState({
        active,
        camera_ok: Boolean(p.camera_ok),
        fps: asNullableNumber(p.fps) ?? 0,
        show_feed: showFeed,
        error: asNullableString(p.error),
      });
      if (!active) {
        handLandmarksRef.current = INITIAL_HAND_LANDMARKS;
        lastHandDiscreteRef.current = { detected: false, gesture: "none", handedness: "Unknown" };
        setHandLandmarks(INITIAL_HAND_LANDMARKS);
      } else if (!showFeed && handLandmarksRef.current.frame_b64 !== null) {
        handLandmarksRef.current = { ...handLandmarksRef.current, frame_b64: null };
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
      const nextHand: HandLandmarksState = {
        detected: Boolean(p.detected) && landmarks.length >= 21,
        landmarks,
        handedness: asNullableString(p.handedness) ?? "Unknown",
        pinch_distance: asNullableNumber(p.pinch_distance),
        gesture: typeof p.gesture === "string" ? p.gesture : "none",
        confidence: asNullableNumber(p.confidence) ?? 0,
        pinch_pct: asNullableNumber(p.pinch_pct),
        frame_b64: asNullableString(p.frame_b64),
      };
      // Store high-frequency coordinates strictly in ref so 15-20Hz packets cause zero React re-renders
      handLandmarksRef.current = nextHand;
      const prev = lastHandDiscreteRef.current;
      const nextHandedness = nextHand.handedness ?? "Unknown";
      if (
        prev.detected !== nextHand.detected ||
        prev.gesture !== nextHand.gesture ||
        prev.handedness !== nextHandedness
      ) {
        lastHandDiscreteRef.current = {
          detected: nextHand.detected,
          gesture: nextHand.gesture,
          handedness: nextHandedness,
        };
        setHandLandmarks(nextHand);
      }
      return;
    }

    if (ev.type === "MEMORY_UPDATED") {
      const rawFacts = Array.isArray(p.facts) ? p.facts : [];
      const nextFacts: MemoryFact[] = rawFacts
        .filter((f): f is Record<string, unknown> => Boolean(f) && typeof f === "object")
        .map((f) => ({
          id: typeof f.id === "number" ? f.id : 0,
          key: typeof f.key === "string" ? f.key : "",
          value: typeof f.value === "string" ? f.value : "",
          category: typeof f.category === "string" ? f.category : "general",
          created_at: typeof f.created_at === "string" ? f.created_at : "",
          updated_at: typeof f.updated_at === "string" ? f.updated_at : "",
        }))
        .filter((f) => f.id > 0 && (f.key !== "" || f.value !== ""));
      setMemoryFacts(nextFacts);
      return;
    }

    if (ev.type === "TASKS_UPDATED") {
      const rawTasks = Array.isArray(p.tasks) ? p.tasks : [];
      const nextTasks: TaskItem[] = rawTasks
        .filter((t): t is Record<string, unknown> => Boolean(t) && typeof t === "object")
        .map((t) => ({
          id: typeof t.id === "number" ? t.id : 0,
          title: typeof t.title === "string" ? t.title : "",
          status: (t.status === "done" ? "done" : "open") as "open" | "done",
          due_hint: typeof t.due_hint === "string" ? t.due_hint : "",
          created_at: typeof t.created_at === "string" ? t.created_at : "",
          completed_at: typeof t.completed_at === "string" ? t.completed_at : null,
        }))
        .filter((t) => t.id > 0 && t.title !== "");
      setTasks(nextTasks);
      return;
    }

    if (ev.type === "CALENDAR_UPDATED") {
      const rawMeetings = Array.isArray(p.meetings) ? p.meetings : [];
      const nextMeetings: CalendarMeeting[] = rawMeetings
        .filter((m): m is Record<string, unknown> => Boolean(m) && typeof m === "object")
        .map((m) => ({
          id: typeof m.id === "number" ? m.id : 0,
          date_iso: typeof m.date_iso === "string" ? m.date_iso : "",
          time_str: typeof m.time_str === "string" ? m.time_str : "",
          title: typeof m.title === "string" ? m.title : "",
          created_by: typeof m.created_by === "string" ? m.created_by : "user",
          created_at: typeof m.created_at === "string" ? m.created_at : "",
        }))
        .filter((m) => m.id > 0 && m.date_iso !== "" && m.title !== "");
      setMeetings(nextMeetings);
      return;
    }

    if (ev.type === "HISTORY_UPDATED") {
      const rawTurns = Array.isArray(p.turns) ? p.turns : [];
      const nextTurns: PersistedTurn[] = rawTurns
        .filter((t): t is Record<string, unknown> => Boolean(t) && typeof t === "object")
        .map((t) => ({
          id: typeof t.id === "number" ? t.id : 0,
          user_text: typeof t.user_text === "string" ? t.user_text : "",
          assistant_text: typeof t.assistant_text === "string" ? t.assistant_text : "",
          route: typeof t.route === "string" ? t.route : "CONVERSATION",
          latency_ms: typeof t.latency_ms === "number" ? t.latency_ms : 0,
          tools_json: typeof t.tools_json === "string" ? t.tools_json : "[]",
          created_at: typeof t.created_at === "string" ? t.created_at : "",
        }))
        .filter((t) => t.id > 0);
      setPersistedTurns(nextTurns);
      return;
    }

    if (ev.type === "confirm_required" && !fromSnapshot) {
      const actionId = typeof p.action_id === "string" ? p.action_id.trim() : "";
      const action = typeof p.action === "string" ? p.action.trim() : "";
      const summary = typeof p.summary === "string" ? p.summary.trim() : `Confirm ${action}`;
      const expiresInS = asNullableNumber(p.expires_in_s) ?? 30;
      if (actionId) {
        if (confirmTimerRef.current !== null) {
          window.clearTimeout(confirmTimerRef.current);
        }
        setPendingConfirmation({
          action_id: actionId,
          action,
          summary,
          expires_in_s: expiresInS,
        });
        confirmTimerRef.current = window.setTimeout(() => {
          setPendingConfirmation((prev) => (prev?.action_id === actionId ? null : prev));
          confirmTimerRef.current = null;
        }, Math.max(1000, expiresInS * 1000));
      }
      return;
    }

    if (ev.type === "SETUP_STATUS") {
      setSetupStatus(p as unknown as SetupStatusSnapshot);
      return;
    }

    if (ev.type === "SYSTEM_NOTICE" && !fromSnapshot) {
      if (p.cancelled === true) {
        setPendingConfirmation(null);
      }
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
      if (!fromSnapshot) {
        clearTaskTimer();
        setTaskFlow((prev) => ({
          currentStage: prev?.currentStage || "PROCESSING",
          activeLabel: msg,
          startedAtMs: prev?.startedAtMs ?? Date.now(),
          endedAtMs: Date.now(),
          hasError: true,
        }));
      }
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
  }, [clearTaskTimer, scheduleTaskHide]);

  useEffect(() => {
    return () => clearTaskTimer();
  }, [clearTaskTimer]);

  const closeActiveWebSocket = useCallback(() => {
    wsGenRef.current += 1;
    if (reconnectTimerRef.current !== null) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws) {
      try {
        ws.close();
      } catch {
        // Ignore close error
      }
    }
  }, []);

  const stopMockBridge = useCallback(() => {
    const existing = mockBridgeRef.current;
    mockBridgeRef.current = null;
    if (existing) {
      existing.stop();
    }
  }, []);

  const ensureMockBridgeRunning = useCallback((): VictorMockBridge => {
    if (mockBridgeRef.current && mockBridgeRef.current.active) {
      return mockBridgeRef.current;
    }
    if (mockBridgeRef.current) {
      mockBridgeRef.current.stop();
    }
    const mock = new VictorMockBridge((ev) => {
      if (demoModeRef.current) {
        applyEvent(ev, false);
      }
    });
    mockBridgeRef.current = mock;
    mock.start();
    return mock;
  }, [applyEvent]);

  useEffect(() => {
    if (bootstrapReady || isDemoMode) return;
    let active = true;
    void getWsBootstrap().then((boot) => {
      if (!active) return;
      if (boot?.wsToken) {
        tokenRef.current = boot.wsToken;
        cachedBridgeToken = boot.wsToken;
        bootstrapFailedRef.current = false;
      } else if (isTauriRuntime() && !tokenRef.current) {
        bootstrapFailedRef.current = true;
        setStateReason("Bridge bootstrap unavailable");
      }
      if (boot?.wsPort) {
        setWsPort(String(boot.wsPort));
      }
      setBootstrapReady(true);
    });
    return () => {
      active = false;
    };
  }, [bootstrapReady, isDemoMode]);

  useEffect(() => {
    let disposed = false;

    if (isDemoMode) {
      demoModeRef.current = true;
      closeActiveWebSocket();
      setWsConnected(false);
      ensureMockBridgeRunning();
      setStateReason("Demo Bridge (?demo=1)");
      return () => {
        disposed = true;
        stopMockBridge();
      };
    }

    if (!bootstrapReady) {
      return undefined;
    }

    if (bootstrapFailedRef.current && !tokenRef.current) {
      setWsConnected(false);
      setAssistantState("IDLE");
      setStateReason("Bridge bootstrap unavailable");
      return undefined;
    }

    demoModeRef.current = false;
    stopMockBridge();
    reconnectAttemptRef.current = 0;

    const connect = () => {
      if (disposed || demoModeRef.current || (bootstrapFailedRef.current && !tokenRef.current)) return;
      closeActiveWebSocket();
      const gen = wsGenRef.current;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      const isCurrentSocket = () =>
        !disposed &&
        !demoModeRef.current &&
        gen === wsGenRef.current &&
        wsRef.current === ws;

      ws.addEventListener("open", () => {
        if (!isCurrentSocket()) return;
        const authToken = tokenRef.current || extractAndStripHashToken();
        if (authToken) {
          try {
            ws.send(JSON.stringify({ cmd: "auth", token: authToken }));
          } catch {
            // Ignore auth send failure if socket closed immediately
          }
        }
        reconnectAttemptRef.current = 0;
        setWsConnected(true);
        setStateReason("Bridge online");
        try {
          ws.send(JSON.stringify({ cmd: "sync_archive" }));
          ws.send(JSON.stringify({ cmd: "get_setup_status" }));
        } catch {
          // Ignore sync failure if socket closed immediately
        }
      });

      ws.addEventListener("message", (msg) => {
        if (!isCurrentSocket()) return;
        try {
          const parsed = JSON.parse(String(msg.data)) as VictorEvent;
          applyEvent(parsed, false);
        } catch {
          // Ignore malformed frame JSON
        }
      });

      ws.addEventListener("close", () => {
        if (!isCurrentSocket()) return;
        wsRef.current = null;
        setWsConnected(false);
        setAssistantState("IDLE");
        setStateReason("Reconnecting...");
        setVisionState(INITIAL_VISION_STATE);
        setHandLandmarks(INITIAL_HAND_LANDMARKS);
        setMicLevel(0);
        setPendingConfirmation(null);
        const attempt = reconnectAttemptRef.current;
        reconnectAttemptRef.current = Math.min(attempt + 1, 6);
        const delayMs = Math.min(15000, 1000 * Math.pow(2, attempt));
        reconnectTimerRef.current = window.setTimeout(connect, delayMs);
      });

      ws.addEventListener("error", () => {
        if (!isCurrentSocket()) return;
        try {
          ws.close();
        } catch {
          // Ignore close error
        }
      });
    };

    connect();
    return () => {
      disposed = true;
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
        confirmTimerRef.current = null;
      }
      closeActiveWebSocket();
    };
  }, [
    applyEvent,
    bootstrapReady,
    closeActiveWebSocket,
    ensureMockBridgeRunning,
    isDemoMode,
    stopMockBridge,
    wsUrl,
  ]);

  const enterDemoMode = useCallback(() => {
    demoModeRef.current = true;
    closeActiveWebSocket();
    setWsConnected(false);
    setAssistantState("IDLE");
    setStateReason("Demo Bridge (?demo=1)");
    setPendingConfirmation(null);
    setMicLevel(0);
    setIsDemoMode(true);
  }, [closeActiveWebSocket]);

  const exitDemoMode = useCallback(() => {
    stopMockBridge();
    demoModeRef.current = false;
    if (confirmTimerRef.current !== null) {
      window.clearTimeout(confirmTimerRef.current);
      confirmTimerRef.current = null;
    }
    setWsConnected(false);
    setAssistantState("IDLE");
    setStateReason("Connecting...");
    setVisionState(INITIAL_VISION_STATE);
    setHandLandmarks(INITIAL_HAND_LANDMARKS);
    setPendingConfirmation(null);
    setMicLevel(0);
    setIsDemoMode(false);
  }, [stopMockBridge]);

  const setDemoMode = useCallback(
    (enabled: boolean) => {
      if (enabled) {
        enterDemoMode();
      } else {
        exitDemoMode();
      }
    },
    [enterDemoMode, exitDemoMode],
  );

  const toggleDemoMode = useCallback(() => {
    if (demoModeRef.current) {
      exitDemoMode();
    } else {
      enterDemoMode();
    }
  }, [enterDemoMode, exitDemoMode]);

  const sendPayload = useCallback(
    (payload: Record<string, unknown>): boolean => {
      if (demoModeRef.current || isDemoMode) {
        return ensureMockBridgeRunning().handleCommand(payload);
      }
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        return false;
      }
      ws.send(JSON.stringify(payload));
      return true;
    },
    [ensureMockBridgeRunning, isDemoMode],
  );

  const dismissNotice = useCallback((id: string) => {
    setNotices((prev) => prev.filter((n) => n.id !== id));
  }, []);

  const clearNotices = useCallback(() => {
    // Preserve critical/error notices until individually acknowledged and dismissed
    setNotices((prev) => prev.filter((n) => n.kind === "error"));
  }, []);

  const dismissTaskFlow = useCallback(() => {
    clearTaskTimer();
    setTaskFlow(null);
  }, [clearTaskTimer]);

  const sendAsk = useCallback(
    (text: string): boolean => {
      const clean = text.trim();
      if (!clean) return false;
      const sent = sendPayload({ cmd: "ask", text: clean });
      if (sent) {
        clearTaskTimer();
        setTaskFlow({
          currentStage: "REQUEST",
          activeLabel: "hud",
          startedAtMs: Date.now(),
          endedAtMs: null,
          hasError: false,
        });
      }
      return sent;
    },
    [clearTaskTimer, sendPayload]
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

  const sendListenOnce = useCallback((): boolean => {
    return sendPayload({ cmd: "listen_once" });
  }, [sendPayload]);

  const sendCancelListen = useCallback((): boolean => {
    return sendPayload({ cmd: "cancel_listen" });
  }, [sendPayload]);

  const sendSetVoiceOutput = useCallback(
    (enabled: boolean): boolean => {
      const target = Boolean(enabled);
      setVoiceOutputEnabled(target);
      return sendPayload({ cmd: "set_voice_output", enabled: target });
    },
    [sendPayload],
  );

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
    return sendPayload({ cmd: "quick_action", action: "lock" });
  }, [sendPayload]);

  const sendConfirmAction = useCallback(
    (actionId: string): boolean => {
      const cleanId = actionId.trim();
      if (!cleanId) return false;
      setPendingConfirmation((prev) => (prev?.action_id === cleanId ? null : prev));
      return sendPayload({ cmd: "confirm_action", action_id: cleanId });
    },
    [sendPayload],
  );

  const sendCancelAction = useCallback(
    (actionId?: string): boolean => {
      const targetId = (actionId ?? pendingConfirmation?.action_id ?? "").trim();
      setPendingConfirmation(null);
      return sendPayload(
        targetId ? { cmd: "cancel_action", action_id: targetId } : { cmd: "cancel_action" },
      );
    },
    [sendPayload, pendingConfirmation],
  );

  const sendSetVision = useCallback(
    (enabled: boolean, showFeed = false): boolean => {
      const target = Boolean(enabled);
      if (!target) {
        // Optimistic instant close so Vision tile & camera canvas vanish cleanly before worker releases hardware
        setVisionState({
          active: false,
          camera_ok: false,
          fps: 0,
          show_feed: false,
          error: null,
        });
        handLandmarksRef.current = INITIAL_HAND_LANDMARKS;
        lastHandDiscreteRef.current = { detected: false, gesture: "none", handedness: "Unknown" };
        setHandLandmarks(INITIAL_HAND_LANDMARKS);
      }
      const payload: Record<string, unknown> = {
        cmd: "set_vision",
        enabled: target,
        show_feed: Boolean(showFeed),
      };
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

  const sendSyncArchive = useCallback((): boolean => {
    return sendPayload({ cmd: "sync_archive" });
  }, [sendPayload]);

  const sendMemoryDelete = useCallback(
    (target: { id?: number; query?: string }): boolean => {
      return sendPayload({ cmd: "memory_delete", ...target });
    },
    [sendPayload],
  );

  const sendMemoryClear = useCallback((): boolean => {
    return sendPayload({ cmd: "memory_clear" });
  }, [sendPayload]);

  const sendTaskAdd = useCallback(
    (title: string, dueHint?: string): boolean => {
      const clean = title.trim();
      if (!clean) return false;
      const payload: Record<string, unknown> = { cmd: "task_add", title: clean };
      if (dueHint && dueHint.trim()) {
        payload.due_hint = dueHint.trim();
      }
      return sendPayload(payload);
    },
    [sendPayload],
  );

  const sendTaskToggle = useCallback(
    (id: number): boolean => {
      return sendPayload({ cmd: "task_toggle", id });
    },
    [sendPayload],
  );

  const sendTaskDelete = useCallback(
    (id: number): boolean => {
      return sendPayload({ cmd: "task_delete", id });
    },
    [sendPayload],
  );

  const sendListMeetings = useCallback(
    (dateIso?: string): boolean => {
      if (dateIso && dateIso.trim()) {
        return sendPayload({ cmd: "list_meetings", date_iso: dateIso.trim() });
      }
      return sendPayload({ cmd: "list_meetings" });
    },
    [sendPayload],
  );

  const sendAddMeeting = useCallback(
    (dateIso: string, title: string, timeStr = ""): boolean => {
      const cleanDate = dateIso.trim();
      const cleanTitle = title.trim();
      if (!cleanDate || !cleanTitle) return false;
      const payload: Record<string, unknown> = {
        cmd: "add_meeting",
        date_iso: cleanDate,
        title: cleanTitle,
      };
      if (timeStr.trim()) {
        payload.time_str = timeStr.trim();
      }
      return sendPayload(payload);
    },
    [sendPayload],
  );

  const sendDeleteMeeting = useCallback(
    (target: { id?: number; title?: string }): boolean => {
      if (typeof target.id === "number") {
        return sendPayload({ cmd: "delete_meeting", id: target.id });
      }
      if (target.title && target.title.trim()) {
        return sendPayload({ cmd: "delete_meeting", title: target.title.trim() });
      }
      return false;
    },
    [sendPayload],
  );

  const sendGetSetupStatus = useCallback((): boolean => {
    return sendPayload({ cmd: "get_setup_status" });
  }, [sendPayload]);

  const sendIndexRag = useCallback((): boolean => {
    return sendPayload({ cmd: "index_rag" });
  }, [sendPayload]);

  const latestResponse =
    [...feed].reverse().find((item) => item.kind === "assistant" || item.kind === "error") ?? null;

  const isInteractive = wsConnected || isDemoMode;
  const connectionMode: BridgeConnectionMode = isDemoMode
    ? "demo"
    : wsConnected
      ? "ws"
      : "offline";

  return {
    connected: isInteractive,
    wsConnected,
    isInteractive,
    connectionMode,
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
    handLandmarksRef,
    micLevel,
    voiceOutputEnabled,
    memoryFacts,
    tasks,
    meetings,
    persistedTurns,
    taskFlow,
    pendingConfirmation,
    setupStatus,
    seq,
    wsUrl,
    isDemoMode,
    setDemoMode,
    toggleDemoMode,
    dismissNotice,
    clearNotices,
    dismissTaskFlow,
    sendAsk,
    sendSetVolume,
    sendSetMute,
    sendStopTts,
    sendListenOnce,
    sendCancelListen,
    sendSetVoiceOutput,
    sendOpenApp,
    sendMediaControl,
    sendQuickLock,
    sendConfirmAction,
    sendCancelAction,
    sendSetVision,
    sendSetVisionFeed,
    sendSyncArchive,
    sendGetSetupStatus,
    sendIndexRag,
    sendMemoryDelete,
    sendMemoryClear,
    sendTaskAdd,
    sendTaskToggle,
    sendTaskDelete,
    sendListMeetings,
    sendAddMeeting,
    sendDeleteMeeting,
  };
}
