export type AssistantState =
  | "IDLE"
  | "LISTENING"
  | "THINKING"
  | "SPEAKING"
  | "ERROR";

export type OrbVisualState = AssistantState | "OFFLINE";
export type OrbState = OrbVisualState;

export type ThemeMode = "obsidian" | "porcelain";
export type BackdropMode = "clean" | "grid";
export type HudPreset = "stealth" | "focus" | "minimal" | "studio";

export type TaskStageId =
  | "REQUEST"
  | "ANALYSIS"
  | "PROCESSING"
  | "VALIDATION"
  | "COMPLETE";

export interface TaskFlowState {
  currentStage: TaskStageId;
  activeLabel: string;
  startedAtMs: number;
  endedAtMs: number | null;
  hasError: boolean;
}

export type EventType =
  | "SNAPSHOT"
  | "STATE_CHANGED"
  | "USER_TRANSCRIPT"
  | "ASSISTANT_RESPONSE"
  | "TOOL_CALLED"
  | "GESTURE_DETECTED"
  | "VISION_STATE"
  | "HAND_LANDMARKS"
  | "SYSTEM_NOTICE"
  | "MEMORY_UPDATED"
  | "TASKS_UPDATED"
  | "CALENDAR_UPDATED"
  | "HISTORY_UPDATED"
  | "VOICE_STATE"
  | "confirm_required"
  | "audio_level"
  | "SETUP_STATUS"
  | "ERROR"
  | "telemetry_updated";

export interface PendingConfirmationState {
  action_id: string;
  action: string;
  summary: string;
  expires_in_s: number;
}

export interface VictorEvent {
  type: EventType;
  timestamp: string;
  seq: number;
  payload: Record<string, unknown>;
  version?: string;
}

export interface MediaSessionSnapshot {
  active: boolean;
  title: string;
  artist: string;
  playback_status: "playing" | "paused" | "stopped";
  duration_sec: number | null;
  position_sec?: number | null;
  source_app: string;
  thumbnail_b64: string | null;
}

export interface TelemetrySnapshot {
  cpu_pct: number | null;
  ram_pct: number | null;
  ram_used_gb: number | null;
  ram_total_gb: number | null;
  gpu_pct: number | null;
  vram_used_mb: number | null;
  vram_total_mb: number | null;
  has_battery: boolean | null;
  battery_pct: number | null;
  battery_charging: boolean | null;
  battery_plugged_in: boolean | null;
  battery_seconds_remaining: number | null;
  volume_pct: number | null;
  network_connected: boolean | null;
  network_type: string | null;
  media?: MediaSessionSnapshot | null;
}

export interface ToolCallChip {
  id: string;
  tool_name: string;
  ok: boolean;
  summary: string;
  intent?: string;
  timestamp: string;
}

export interface FeedEntry {
  id: string;
  kind: "user" | "assistant" | "notice" | "error";
  title: string;
  text: string;
  meta: string;
  timestamp: string;
}

export interface TurnEntry {
  id: string;
  userText: string;
  userSource: string;
  replyText: string;
  replyTitle: string;
  meta: string;
  isError: boolean;
  tools: ToolCallChip[];
  timestamp: string;
}

export interface VisionState {
  active: boolean;
  camera_ok: boolean;
  fps: number;
  show_feed: boolean;
  error: string | null;
}

export interface HandLandmarksState {
  detected: boolean;
  landmarks: Array<[number, number]>;
  handedness?: string;
  pinch_distance?: number | null;
  gesture: string;
  confidence: number;
  pinch_pct: number | null;
  frame_b64: string | null;
}

export interface MemoryFact {
  id: number;
  key: string;
  value: string;
  category: string;
  created_at: string;
  updated_at: string;
}

export interface TaskItem {
  id: number;
  title: string;
  status: "open" | "done";
  due_hint: string;
  created_at: string;
  completed_at: string | null;
}

export interface CalendarMeeting {
  id: number;
  date_iso: string;
  time_str: string;
  title: string;
  created_by: string;
  created_at: string;
}

export interface PersistedTurn {
  id: number;
  user_text: string;
  assistant_text: string;
  route: string;
  latency_ms: number;
  tools_json: string;
  created_at: string;
}

export interface CookbookModelEntry {
  name: string;
  params_b: number;
  est_vram_gb: number;
  tier: string;
  note: string;
}

export interface SetupStatusSnapshot {
  app_name?: string;
  version?: string;
  cloud_only?: boolean;
  local_only?: boolean;
  private_boundaries_local_only?: boolean;
  ollama?: {
    base_url?: string;
    configured_model?: string;
    reachable?: boolean;
    model_present?: boolean;
    keep_alive?: string;
  };
  cookbook?: {
    configured_model?: string;
    keep_alive?: string;
    vram_total_gb?: number | null;
    ram_total_gb?: number | null;
    est_model_vram_gb?: number | null;
    fit_status?: "fit" | "tight" | "spill_risk" | "cpu_only" | "unknown";
    spill_risk?: boolean;
    reason?: string;
    recommended_models?: CookbookModelEntry[];
  };
  mail?: {
    exists?: boolean;
    messages?: number;
    oauth_configured?: boolean;
  };
  rag?: {
    exists?: boolean;
    documents?: number;
  };
  cloud_keys?: {
    groq?: boolean;
    nim?: boolean;
    gemini?: boolean;
  };
}
