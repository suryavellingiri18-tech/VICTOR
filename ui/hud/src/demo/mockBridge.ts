import {
  AssistantState,
  CalendarMeeting,
  MemoryFact,
  PersistedTurn,
  TaskItem,
  VictorEvent,
} from "../types/events";

function parseDemoFlag(raw: string | null): boolean {
  if (!raw) return false;
  const normalized = raw.trim().replace(/\/+$/, "").toLowerCase();
  return normalized === "1" || normalized === "true";
}

export function isDemoQueryParamEnabled(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const searchParams = new URLSearchParams(window.location.search);
    if (parseDemoFlag(searchParams.get("demo"))) {
      return true;
    }
    const rawHash = (window.location.hash || "").replace(/^#/, "");
    if (!rawHash) return false;
    const hashQuery = rawHash.includes("?") ? rawHash.slice(rawHash.indexOf("?") + 1) : rawHash;
    const hashParams = new URLSearchParams(hashQuery);
    return parseDemoFlag(hashParams.get("demo"));
  } catch {
    return false;
  }
}

function nowIso(): string {
  return new Date().toISOString();
}

export class VictorMockBridge {
  private readonly emit: (ev: VictorEvent) => void;
  private seq = 100;
  private timers = new Set<number>();
  private telemetryInterval: number | null = null;
  private waveInterval: number | null = null;
  private running = false;

  private cpu = 22;
  private ram = 39;
  private gpu = 15;
  private volume = 64;
  private muted = false;
  private voiceOutput = true;
  private mediaPlaying = true;
  private mediaIdx = 0;

  private pendingConfirm: {
    action_id: string;
    action: string;
    summary: string;
    digest: string;
    targetLabel: string;
  } | null = null;

  private facts: MemoryFact[] = [
    {
      id: 1,
      key: "owner_profile",
      value: "Surya · Coimbatore / TN · Privacy-first AI Workstation",
      category: "identity",
      created_at: nowIso(),
      updated_at: nowIso(),
    },
    {
      id: 2,
      key: "rag_privacy_boundary",
      value: "local_rag & mail turns lock to local Ollama with tools=[]",
      category: "security",
      created_at: nowIso(),
      updated_at: nowIso(),
    },
    {
      id: 3,
      key: "policy_floor",
      value: "powershell, terminal, file_write, self_dev_run_tests require args_digest confirm",
      category: "policy",
      created_at: nowIso(),
      updated_at: nowIso(),
    },
  ];

  private tasks: TaskItem[] = [
    {
      id: 1,
      title: "Review Stage 7C self-dev isolation guardrails",
      status: "done",
      due_hint: "completed",
      created_at: nowIso(),
      completed_at: nowIso(),
    },
    {
      id: 2,
      title: "Deploy VICTOR HUD Demo Mode to GitHub Pages",
      status: "open",
      due_hint: "today",
      created_at: nowIso(),
      completed_at: null,
    },
  ];

  private turns: PersistedTurn[] = [
    {
      id: 1,
      user_text: "verify security posture",
      assistant_text:
        "All Gate 2 invariants active: 239 tests passing, local_rag/mail locked to Ollama, SHA-256 args_digest confirmation armed.",
      route: "REFLEX",
      latency_ms: 4.2,
      tools_json: '["self_dev_status"]',
      created_at: nowIso(),
    },
  ];

  private meetings: CalendarMeeting[] = (() => {
    const today = new Date();
    const y = today.getFullYear();
    const m = String(today.getMonth() + 1).padStart(2, "0");
    const d1 = String(today.getDate()).padStart(2, "0");
    const d2 = String(Math.min(28, today.getDate() + 2)).padStart(2, "0");
    return [
      {
        id: 1,
        date_iso: `${y}-${m}-${d1}`,
        time_str: "10:30 AM",
        title: "Architecture Sync",
        created_by: "demo",
        created_at: nowIso(),
      },
      {
        id: 2,
        date_iso: `${y}-${m}-${d2}`,
        time_str: "4:00 PM",
        title: "Stage 8E Demo Review",
        created_by: "demo",
        created_at: nowIso(),
      },
    ];
  })();

  private readonly tracks = [
    { title: "Midnight City", artist: "M83", source_app: "Spotify" },
    { title: "Resonance", artist: "HOME", source_app: "Spotify" },
    { title: "Nightcall", artist: "Kavinsky", source_app: "Spotify" },
  ];

  constructor(emit: (ev: VictorEvent) => void) {
    this.emit = emit;
  }

  private nextEvent(type: VictorEvent["type"], payload: Record<string, unknown>): VictorEvent {
    this.seq += 1;
    return {
      type,
      timestamp: nowIso(),
      seq: this.seq,
      payload,
      version: "demo-8A",
    };
  }

  private schedule(delayMs: number, fn: () => void): void {
    if (!this.running) return;
    const id = window.setTimeout(() => {
      this.timers.delete(id);
      if (this.running) fn();
    }, delayMs);
    this.timers.add(id);
  }

  private startAudioWave(mode: "LISTENING" | "SPEAKING"): void {
    this.stopAudioWave();
    let tick = 0;
    this.waveInterval = window.setInterval(() => {
      if (!this.running) return;
      tick += 1;
      const base = mode === "SPEAKING" ? 0.48 : 0.34;
      const mod = 0.28 * Math.sin(tick * 0.65) + 0.14 * Math.cos(tick * 1.45);
      const rms = Math.max(0.08, Math.min(0.95, base + mod));
      this.emit(this.nextEvent("audio_level", { rms }));
    }, 60);
  }

  private stopAudioWave(): void {
    if (this.waveInterval !== null) {
      window.clearInterval(this.waveInterval);
      this.waveInterval = null;
    }
    if (this.running) {
      this.emit(this.nextEvent("audio_level", { rms: 0 }));
    }
  }

  private emitTelemetry(): void {
    this.cpu = Math.max(12, Math.min(44, Math.round(this.cpu + (Math.random() - 0.48) * 6)));
    this.gpu = Math.max(8, Math.min(34, Math.round(this.gpu + (Math.random() - 0.5) * 4)));
    this.ram = 39;
    const track = this.tracks[this.mediaIdx % this.tracks.length];
    this.emit(
      this.nextEvent("telemetry_updated", {
        cpu_pct: this.cpu,
        ram_pct: this.ram,
        ram_used_gb: 12.5,
        ram_total_gb: 32.0,
        gpu_pct: this.gpu,
        vram_used_mb: 1840,
        vram_total_mb: 8192,
        has_battery: true,
        battery_pct: 92,
        battery_charging: true,
        battery_plugged_in: true,
        battery_seconds_remaining: null,
        volume_pct: this.muted ? 0 : this.volume,
        network_connected: true,
        network_type: "Wi-Fi 6 · Offline Demo Bridge",
        media: {
          active: true,
          title: track.title,
          artist: track.artist,
          playback_status: this.mediaPlaying ? "playing" : "paused",
          duration_sec: 243,
          source_app: track.source_app,
          thumbnail_b64: null,
        },
      }),
    );
  }

  private emitState(state: AssistantState, reason = ""): void {
    this.emit(this.nextEvent("STATE_CHANGED", { state, reason }));
  }

  private emitAuditNotice(message: string): void {
    this.emit(
      this.nextEvent("SYSTEM_NOTICE", {
        source: "logs/audit.log",
        message,
      }),
    );
  }

  get active(): boolean {
    return this.running;
  }

  start(): void {
    if (this.running) return;
    this.pendingConfirm = null;
    this.running = true;
    this.emit(
      this.nextEvent("SNAPSHOT", {
        state: "IDLE",
        events: [],
      }),
    );
    this.emit(this.nextEvent("VOICE_STATE", { voice_output: this.voiceOutput }));
    this.emit(this.nextEvent("MEMORY_UPDATED", { facts: this.facts }));
    this.emit(this.nextEvent("TASKS_UPDATED", { tasks: this.tasks }));
    this.emit(this.nextEvent("CALENDAR_UPDATED", { meetings: this.meetings }));
    this.emit(this.nextEvent("HISTORY_UPDATED", { turns: this.turns }));
    this.emitAuditNotice(
      "[audit.log] #706 tool=file_list tier=read_only decision=allow path=Documents latency=1.8ms",
    );
    this.emitAuditNotice(
      "[audit.log] #707 tool=open_app tier=confirm decision=confirmed target=app:vscode action_id=act-89f2",
    );
    this.emitAuditNotice(
      "[audit.log] #708 tool=self_dev_apply_patch tier=blocked target=core/policy/policy.py reason=immutable_guardrail",
    );
    this.emitTelemetry();
    this.telemetryInterval = window.setInterval(() => this.emitTelemetry(), 2400);
  }

  stop(): void {
    this.running = false;
    this.pendingConfirm = null;
    this.stopAudioWave();
    for (const id of this.timers) {
      window.clearTimeout(id);
    }
    this.timers.clear();
    if (this.telemetryInterval !== null) {
      window.clearInterval(this.telemetryInterval);
      this.telemetryInterval = null;
    }
  }

  handleCommand(payload: Record<string, unknown>): boolean {
    if (!this.running) return false;
    const cmd = String(payload.cmd || "");

    if (cmd === "sync_archive") {
      this.emit(this.nextEvent("MEMORY_UPDATED", { facts: this.facts }));
      this.emit(this.nextEvent("TASKS_UPDATED", { tasks: this.tasks }));
      this.emit(this.nextEvent("CALENDAR_UPDATED", { meetings: this.meetings }));
      this.emit(this.nextEvent("HISTORY_UPDATED", { turns: this.turns }));
      return true;
    }

    if (cmd === "set_volume") {
      const level = Number(payload.level ?? this.volume);
      this.volume = Math.max(0, Math.min(100, Math.round(level)));
      this.muted = this.volume === 0;
      this.emitTelemetry();
      return true;
    }

    if (cmd === "set_mute") {
      this.muted = Boolean(payload.mute);
      this.emitTelemetry();
      return true;
    }

    if (cmd === "set_voice_output") {
      this.voiceOutput = Boolean(payload.enabled);
      this.emit(this.nextEvent("VOICE_STATE", { voice_output: this.voiceOutput }));
      return true;
    }

    if (cmd === "media_control") {
      const act = String(payload.action || "");
      if (act === "play_pause") this.mediaPlaying = !this.mediaPlaying;
      else if (act === "next") this.mediaIdx += 1;
      else if (act === "prev") this.mediaIdx = Math.max(0, this.mediaIdx - 1);
      this.emitTelemetry();
      return true;
    }

    if (cmd === "stop_tts") {
      this.stopAudioWave();
      this.emitState("IDLE", "tts_stopped");
      return true;
    }

    if (cmd === "cancel_listen") {
      this.stopAudioWave();
      this.emitState("IDLE", "listen_cancelled");
      return true;
    }

    if (cmd === "listen_once") {
      this.emitState("LISTENING", "demo_mic");
      this.startAudioWave("LISTENING");
      this.schedule(1400, () => {
        this.stopAudioWave();
        this.runPrompt("search my documents for privacy boundary", "voice");
      });
      return true;
    }

    if (cmd === "open_app") {
      const app = String(payload.app || "").trim().toLowerCase();
      if (app === "powershell" || app === "terminal") {
        return this.triggerConfirm(
          "tool:open_app",
          `Launch elevated/shell app '${app}' (args_sha256=a4c9..8e21)`,
          app,
        );
      }
      this.emit(
        this.nextEvent("TOOL_CALLED", {
          tool_name: "open_app",
          ok: true,
          summary: `Opened safe app '${app}' (tier=read_only)`,
          intent: "app.open",
        }),
      );
      this.emitAuditNotice(
        `[audit.log] tool=open_app tier=read_only decision=allow target=app:${app}`,
      );
      return true;
    }

    if (cmd === "quick_action" && payload.action === "lock") {
      return this.triggerConfirm("lock", "Lock Windows workstation (tier=confirm)", "system:lock");
    }

    if (cmd === "confirm_action") {
      const target = this.pendingConfirm;
      this.pendingConfirm = null;
      if (!target) return false;
      this.emit(
        this.nextEvent("TOOL_CALLED", {
          tool_name: target.action.replace(/^tool:/, ""),
          ok: true,
          summary: `Confirmed & executed ${target.targetLabel} (${target.digest})`,
          intent: target.action,
        }),
      );
      this.emitAuditNotice(
        `[audit.log] tool=${target.action} tier=confirm decision=confirmed action_id=${target.action_id} digest=${target.digest}`,
      );
      this.emit(
        this.nextEvent("ASSISTANT_RESPONSE", {
          text: `Confirmed (${target.digest}). Executed **${target.targetLabel}** safely and appended a scrubbed entry to \`logs/audit.log\`.`,
          route: "REFLEX",
          intent: "confirm.yes",
          provider: "policy_gate",
          latency_ms: 3.4,
        }),
      );
      this.emitState("IDLE", "turn_complete");
      return true;
    }

    if (cmd === "cancel_action") {
      const target = this.pendingConfirm;
      this.pendingConfirm = null;
      this.emitAuditNotice(
        `[audit.log] tool=${target?.action || "confirm"} tier=confirm decision=cancelled`,
      );
      this.emit(
        this.nextEvent("SYSTEM_NOTICE", {
          source: "policy_gate",
          cancelled: true,
          message: "Pending confirm-tier action cancelled; fail-closed gate held.",
        }),
      );
      return true;
    }

    if (cmd === "set_vision" || cmd === "set_vision_feed") {
      this.emit(
        this.nextEvent("VISION_STATE", {
          active: false,
          camera_ok: false,
          fps: 0,
          show_feed: false,
          error: "Hand vision camera requires live local bridge (unavailable in Demo Mode).",
        }),
      );
      return true;
    }

    if (cmd === "memory_delete") {
      const id = typeof payload.id === "number" ? payload.id : -1;
      this.facts = this.facts.filter((f) => f.id !== id);
      this.emit(this.nextEvent("MEMORY_UPDATED", { facts: this.facts }));
      return true;
    }

    if (cmd === "memory_clear") {
      return this.triggerConfirm(
        "tool:memory_clear",
        `Clear ${this.facts.length} saved memory fact(s) (args_sha256=31f4..901b)`,
        "memory:clear",
      );
    }

    if (cmd === "task_add") {
      const title = String(payload.title || "").trim();
      if (!title) return false;
      const nextId = Math.max(0, ...this.tasks.map((t) => t.id)) + 1;
      this.tasks = [
        ...this.tasks,
        {
          id: nextId,
          title,
          status: "open",
          due_hint: String(payload.due_hint || "demo"),
          created_at: nowIso(),
          completed_at: null,
        },
      ];
      this.emit(this.nextEvent("TASKS_UPDATED", { tasks: this.tasks }));
      return true;
    }

    if (cmd === "task_toggle") {
      const id = Number(payload.id || 0);
      this.tasks = this.tasks.map((t) =>
        t.id === id
          ? {
              ...t,
              status: t.status === "done" ? "open" : "done",
              completed_at: t.status === "done" ? null : nowIso(),
            }
          : t,
      );
      this.emit(this.nextEvent("TASKS_UPDATED", { tasks: this.tasks }));
      return true;
    }

    if (cmd === "task_delete") {
      const id = Number(payload.id || 0);
      this.tasks = this.tasks.filter((t) => t.id !== id);
      this.emit(this.nextEvent("TASKS_UPDATED", { tasks: this.tasks }));
      return true;
    }

    if (cmd === "list_meetings") {
      this.emit(this.nextEvent("CALENDAR_UPDATED", { meetings: this.meetings }));
      return true;
    }

    if (cmd === "add_meeting") {
      const dateIso = String(payload.date_iso || "").trim();
      const title = String(payload.title || "").trim();
      const timeStr = String(payload.time_str || "").trim();
      if (!dateIso || !title) return false;
      const nextId = Math.max(0, ...this.meetings.map((m) => m.id)) + 1;
      this.meetings = [
        ...this.meetings,
        {
          id: nextId,
          date_iso: dateIso,
          time_str: timeStr,
          title,
          created_by: "demo",
          created_at: nowIso(),
        },
      ];
      this.emit(this.nextEvent("CALENDAR_UPDATED", { meetings: this.meetings }));
      return true;
    }

    if (cmd === "delete_meeting") {
      const id = typeof payload.id === "number" ? payload.id : -1;
      const rawTitle = typeof payload.title === "string" ? payload.title.trim().toLowerCase() : "";
      if (id > 0) {
        this.meetings = this.meetings.filter((m) => m.id !== id);
      } else if (rawTitle) {
        this.meetings = this.meetings.filter((m) => !m.title.toLowerCase().includes(rawTitle));
      }
      this.emit(this.nextEvent("CALENDAR_UPDATED", { meetings: this.meetings }));
      return true;
    }

    if (cmd === "get_setup_status") {
      this.emit(
        this.nextEvent("SETUP_STATUS", {
          app_name: "VICTOR",
          version: "0.8.0-alpha",
          cloud_only: false,
          local_only: true,
          private_boundaries_local_only: true,
          ollama: {
            base_url: "http://localhost:11434",
            configured_model: "llama3.2:3b",
            reachable: true,
            model_present: true,
            keep_alive: "30m",
          },
          cookbook: {
            configured_model: "llama3.2:3b",
            keep_alive: "30m",
            vram_total_gb: 6.0,
            ram_total_gb: 16.0,
            est_model_vram_gb: 2.43,
            fit_status: "fit",
            spill_risk: false,
            reason: "Fits cleanly in VRAM (2.4 GB est / 6.0 GB GPU).",
            recommended_models: [
              { name: "qwen2.5:1.5b", params_b: 1.5, est_vram_gb: 1.5, tier: "ultra-fast", note: "Instant reflex & light Q&A" },
              { name: "llama3.2:3b", params_b: 3.2, est_vram_gb: 2.5, tier: "balanced", note: "Fast daily voice + RAG assistant" },
              { name: "qwen2.5-coder:3b", params_b: 3.0, est_vram_gb: 2.4, tier: "coding", note: "Fast local coding helper" },
            ],
          },
          mail: { exists: true, messages: 2, oauth_configured: false },
          rag: { exists: true, documents: 14 },
          cloud_keys: { groq: true, nim: false, gemini: true },
        }),
      );
      return true;
    }

    if (cmd === "index_rag") {
      this.emit(
        this.nextEvent("TOOL_CALLED", {
          tool_name: "index_rag",
          ok: true,
          summary: "Indexed 14 local documents into victor_rag.db (demo).",
          intent: "rag.index",
        }),
      );
      return true;
    }

    if (cmd === "ask") {
      const text = String(payload.text || "").trim();
      if (!text) return false;
      this.runPrompt(text, "hud_demo");
      return true;
    }

    return true;
  }

  private triggerConfirm(action: string, summary: string, targetLabel: string): boolean {
    const actionId = `demo-act-${Date.now().toString(36)}`;
    const digest = "sha256:9f8a4b21c3d1";
    this.pendingConfirm = { action_id: actionId, action, summary, digest, targetLabel };
    this.emitAuditNotice(
      `[audit.log] tool=${action} tier=confirm decision=confirm_required target=${targetLabel} ${digest}`,
    );
    this.emit(
      this.nextEvent("confirm_required", {
        action_id: actionId,
        action,
        summary,
        expires_in_s: 30,
      }),
    );
    return true;
  }

  private runPrompt(text: string, source: string): void {
    const low = text.toLowerCase();
    this.emit(this.nextEvent("USER_TRANSCRIPT", { text, source }));
    this.emitState("THINKING", "demo_routing");

    this.schedule(240, () => {
      if (/\b(?:powershell|terminal)\b/.test(low)) {
        this.emit(
          this.nextEvent("TOOL_CALLED", {
            tool_name: "open_app",
            ok: false,
            summary: "Requires explicit confirmation (IMMUTABLE_CONFIRM_APPS)",
            intent: "app.open",
          }),
        );
        this.triggerConfirm(
          "tool:open_app",
          "Launch elevated/shell app 'powershell' (target=app:powershell)",
          "powershell",
        );
        this.emit(
          this.nextEvent("ASSISTANT_RESPONSE", {
            text: "Policy blocked immediate shell launch: **powershell** sits behind `IMMUTABLE_CONFIRM_APPS` with `args_digest` binding. Use the confirmation bar below to approve or cancel.",
            route: "REFLEX",
            intent: "app.open",
            provider: "policy_gate",
            latency_ms: 2.8,
          }),
        );
        this.emitState("IDLE", "turn_complete");
        return;
      }

      if (/\block\b/.test(low) && /\bworkstation|screen|pc\b/.test(low)) {
        this.triggerConfirm("lock", "Lock Windows workstation (tier=confirm)", "system:lock");
        this.emit(
          this.nextEvent("ASSISTANT_RESPONSE", {
            text: "Workstation lock requires server-side confirmation. Approve in the confirmation bar below when ready.",
            route: "REFLEX",
            intent: "system.lock",
            provider: "policy_gate",
            latency_ms: 2.1,
          }),
        );
        this.emitState("IDLE", "turn_complete");
        return;
      }

      const isRag = /\b(?:doc|docs|document|documents|rag|search\s+my\s+files|privacy)\b/.test(low);
      const isMail = /\b(?:email|emails|mail|inbox)\b/.test(low);
      const isVector = /\b(?:vector|svg|vectorize)\b/.test(low);

      let toolName = "evaluate_math";
      let toolSummary = "Evaluated deterministic workspace query (demo simulation)";
      let intent = "conversation.general";
      let route = "CONVERSATION";
      let provider = "cloud";
      let reply =
        "VICTOR Demo Bridge active (`?demo=1`). Try `search my documents`, `check my recent emails`, `open powershell`, or `Ctrl+K` to trigger local-only RAG, read-only mail isolation, `args_digest` confirmation, and live `audit.log` telemetry.";

      if (isRag) {
        toolName = "rag.search";
        toolSummary = "FTS5 matched 2 chunks (source=local_rag, local_only=True, active_tools=[])";
        intent = "rag.search";
        route = "REFLEX";
        provider = "ollama";
        reply =
          "Searched local SQLite FTS5 index (`data/victor_rag.db`, `local_only=True`, `active_tools=[]`):\n" +
          "- **architecture_notes.md**: Untrusted doc chunks wrap in `<<<UNTRUSTED_LOCAL_DOC_START/END>>>` inside the `user` role and never escalate to cloud providers or `live_lookup`.\n" +
          "- **policy_guardrails.md**: Credential filenames (`*secret*`, `*token*`, `*.pem`, `client_secret*`) are denied before indexing.";
      } else if (isMail) {
        toolName = "mail.summary";
        toolSummary = "Queried local cache (scope=gmail.readonly, local_only=True, active_tools=[])";
        intent = "mail.summary";
        route = "REFLEX";
        provider = "ollama";
        reply =
          "Checked local read-only mail cache (`data/victor_mail.db`, `scope=gmail.readonly`, `local_only=True`):\n" +
          "- **GitHub Security**: `[VICTOR] Gate 2 privacy audit checks passed (239/239)`\n" +
          "- **BuildBot**: `Nightly Stage 8A HUD bundle zero-error build ready`";
      } else if (isVector) {
        toolName = "image_vectorize";
        toolSummary = "Sanitized SVG via element/attr allowlist (0 MB VRAM, confirm-bound)";
        intent = "image_vectorize";
        route = "REFLEX";
        provider = "ollama";
        reply =
          "Vectorized logo safely with `sanitize_svg_text` strict element/attribute allowlist (0 MB VRAM, confirm-bound): saved clean `<svg>` artifact to `Documents/victor_logo.svg`.";
      }

      this.emit(
        this.nextEvent("TOOL_CALLED", {
          tool_name: toolName,
          ok: true,
          summary: toolSummary,
          intent,
        }),
      );
      this.emitAuditNotice(
        `[audit.log] tool=${toolName} route=${route} provider=${provider} local_only=${provider === "ollama"} decision=allow`,
      );

      this.schedule(260, () => {
        const turnId = Math.max(0, ...this.turns.map((t) => t.id)) + 1;
        this.turns = [
          {
            id: turnId,
            user_text: text,
            assistant_text: reply,
            route,
            latency_ms: 14.2,
            tools_json: JSON.stringify([toolName]),
            created_at: nowIso(),
          },
          ...this.turns,
        ].slice(0, 20);
        this.emit(this.nextEvent("HISTORY_UPDATED", { turns: this.turns }));
        this.emit(
          this.nextEvent("ASSISTANT_RESPONSE", {
            text: reply,
            route,
            intent,
            provider,
            latency_ms: 14.2,
          }),
        );
        if (this.voiceOutput) {
          this.emitState("SPEAKING", "demo_tts");
          this.startAudioWave("SPEAKING");
          this.schedule(1350, () => {
            this.stopAudioWave();
            this.emitState("IDLE", "turn_complete");
          });
        } else {
          this.emitState("IDLE", "turn_complete");
        }
      });
    });
  }
}
