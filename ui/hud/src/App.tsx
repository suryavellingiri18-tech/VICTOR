import { useCallback, useEffect, useRef, useState } from "react";
import { ArchiveDrawer, ArchiveStrip, ArchiveTab } from "./components/ArchiveStrip";
import { ClickSpark, ClickSparkHandle } from "./components/ClickSpark";
import { CommandCapsule } from "./components/CommandCapsule";
import { CommandPalette } from "./components/CommandPalette";
import { DualClock } from "./components/DualClock";
import { GestureWindow } from "./components/GestureWindow";
import { HudBarcodeBadge } from "./components/HudBarcodeBadge";
import { DockSection, LeftDock } from "./components/LeftDock";
import { MediaTile } from "./components/MediaTile";
import { NotificationsTile } from "./components/NotificationsTile";
import { Orb } from "./components/Orb";
import { QuickActionsDock } from "./components/QuickActionsDock";
import { SETUP_STORAGE_KEY, SetupWizard } from "./components/SetupWizard";
import { TaskStageBar } from "./components/TaskStageBar";
import {
  BatteryTile,
  ConnectivityTile,
  SystemTelemetryTile,
} from "./components/TelemetryTiles";
import { TopHeader } from "./components/TopHeader";
import { VoiceWaveform, WaveformMode } from "./components/VoiceWaveform";
import { WeatherTile } from "./components/WeatherTile";
import { WorldMapBackdrop } from "./components/WorldMapBackdrop";
import { useVictorBridge } from "./hooks/useVictorBridge";
import { isTauriRuntime, listenTauriEvent, setStandbyMode as invokeStandbyMode, syncActivityStrip } from "./tauri/bridge";
import { BackdropMode, HudPreset, OrbVisualState, ThemeMode } from "./types/events";
import { FeltSfxKind, playFeltSfx } from "./utils/feltSfx";

const PRESET_STORAGE_KEY = "victor.hudPreset";
const LEGACY_THEME_KEY = "victor.hud.theme";
const LEGACY_LAYOUT_KEY = "victor.hud.layout_mode";
const BACKDROP_STORAGE_KEY = "victor.hud.backdrop";
const UI_SOUND_STORAGE_KEY = "victor.hud.ui_sound";
const WAVEFORM_STORAGE_KEY = "victor.hud.waveform_mode";

function loadInitialPreset(): HudPreset {
  try {
    const urlPreset = new URLSearchParams(window.location.search).get("preset");
    if (
      urlPreset === "stealth" ||
      urlPreset === "focus" ||
      urlPreset === "minimal" ||
      urlPreset === "studio"
    ) {
      return urlPreset;
    }
    const saved = window.localStorage.getItem(PRESET_STORAGE_KEY);
    if (saved === "stealth" || saved === "focus" || saved === "minimal" || saved === "studio") {
      return saved;
    }
    const oldTheme = window.localStorage.getItem(LEGACY_THEME_KEY);
    const oldLayout = window.localStorage.getItem(LEGACY_LAYOUT_KEY);
    if (oldTheme === "porcelain") {
      return oldLayout === "compact" ? "minimal" : "studio";
    }
    if (oldTheme === "obsidian") {
      return oldLayout === "focus" ? "focus" : "stealth";
    }
  } catch {
    // ignore storage errors
  }
  return "stealth";
}

export function App() {
  const [standbyMode, setStandbyMode] = useState(false);
  const bridge = useVictorBridge({ standby: standbyMode });
  const [hudPreset, setHudPreset] = useState<HudPreset>(loadInitialPreset);
  const theme: ThemeMode =
    hudPreset === "minimal" || hudPreset === "studio" ? "porcelain" : "obsidian";
  const isCompactPreset = hudPreset === "stealth" || hudPreset === "minimal";
  const [use24h, setUse24h] = useState(false);
  const [dockSection, setDockSection] = useState<DockSection>("home");
  const [responseOpen, setResponseOpen] = useState(false);
  const [drawerActive, setDrawerActive] = useState(false);
  const [isCompactViewport, setIsCompactViewport] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.matchMedia("(max-width: 1139px)").matches : false,
  );
  const [archiveTab, setArchiveTab] = useState<ArchiveTab | null>(null);
  const [radialOpen, setRadialOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [setupOpen, setSetupOpen] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    try {
      const sp = new URLSearchParams(window.location.search);
      if (sp.get("demo") === "1" || sp.get("demo") === "true") return false;
      return window.localStorage.getItem(SETUP_STORAGE_KEY) !== "1";
    } catch {
      return false;
    }
  });
  const [promptFocused, setPromptFocused] = useState(false);
  const [waveformModeOverride, setWaveformModeOverride] = useState<WaveformMode | null>(() => {
    try {
      const saved = window.localStorage.getItem(WAVEFORM_STORAGE_KEY);
      if (saved === "matrix" || saved === "needle") return saved;
    } catch {
      // ignore storage errors
    }
    return null;
  });
  const [visionRequested, setVisionRequested] = useState(false);
  const [orbImpulseSeq, setOrbImpulseSeq] = useState(0);
  const [uiSoundEnabled, setUiSoundEnabled] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem(UI_SOUND_STORAGE_KEY) !== "false";
    } catch {
      return true;
    }
  });
  const [backdropMode, setBackdropMode] = useState<BackdropMode>(() => {
    try {
      const saved = window.localStorage.getItem(BACKDROP_STORAGE_KEY);
      if (saved === "grid" || saved === "clean") return saved;
    } catch {
      // ignore storage errors
    }
    return "clean";
  });

  const commandInputRef = useRef<HTMLInputElement>(null);
  const capsuleAnchorRef = useRef<HTMLDivElement>(null);
  const sparkRef = useRef<ClickSparkHandle>(null);
  const lastSeenResponseIdRef = useRef<string | null>(null);
  const lastSeenToolIdRef = useRef<string | null>(null);

  useEffect(() => {
    const mq = window.matchMedia?.("(max-width: 1139px)");
    if (!mq) return undefined;
    setIsCompactViewport(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setIsCompactViewport(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem(PRESET_STORAGE_KEY, hudPreset);
    } catch {
      // ignore storage errors
    }
  }, [theme, hudPreset]);

  // Auto-open the compact response drawer when a new assistant reply arrives
  useEffect(() => {
    const id = bridge.latestResponse?.id ?? null;
    if (id && id !== lastSeenResponseIdRef.current) {
      lastSeenResponseIdRef.current = id;
      setResponseOpen(true);
    }
  }, [bridge.latestResponse]);

  // Emit subtle completion micro-sparks near the command bar when tool execution finishes
  useEffect(() => {
    const latestTool = bridge.recentTools[0];
    if (!latestTool) return;
    if (latestTool.id === lastSeenToolIdRef.current) return;
    const isInitialLoad = lastSeenToolIdRef.current === null;
    lastSeenToolIdRef.current = latestTool.id;
    if (isInitialLoad) return;

    const rect = capsuleAnchorRef.current?.getBoundingClientRect();
    if (rect) {
      sparkRef.current?.spark(rect.left + rect.width / 2, rect.top + 8, !latestTool.ok);
    }
  }, [bridge.recentTools]);

  const showGestureWindow =
    bridge.visionState.active || (visionRequested && Boolean(bridge.visionState.error));

  const handleToggleVision = useCallback(
    (nextEnabled?: boolean) => {
      const target = typeof nextEnabled === "boolean" ? nextEnabled : !showGestureWindow;
      setVisionRequested(target);
      bridge.sendSetVision(target, false);
    },
    [bridge.sendSetVision, showGestureWindow],
  );

  // Global keyboard shortcuts: '/' opens PromptBar, 'Ctrl+K' Palette, 'G' toggles Vision, 'Esc' closes/stops
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inEditable = Boolean(
        target?.closest("input, textarea, [contenteditable='true']"),
      );

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }

      if (e.key === "/" && !inEditable && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        commandInputRef.current?.focus();
        return;
      }

      if (
        e.key.toLowerCase() === "g" &&
        !inEditable &&
        !paletteOpen &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey
      ) {
        e.preventDefault();
        handleToggleVision();
        return;
      }

      if (e.key !== "Escape") return;
      if (paletteOpen) {
        setPaletteOpen(false);
        return;
      }
      if (radialOpen) {
        setRadialOpen(false);
        return;
      }
      if (responseOpen) {
        setResponseOpen(false);
        return;
      }
      if (archiveTab !== null) {
        setArchiveTab(null);
        return;
      }
      if (bridge.assistantState === "LISTENING") {
        setOrbImpulseSeq((s) => s + 1);
        bridge.sendCancelListen();
        return;
      }
      if (bridge.assistantState === "SPEAKING") {
        setOrbImpulseSeq((s) => s + 1);
        bridge.sendStopTts();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [paletteOpen, radialOpen, responseOpen, archiveTab, bridge, handleToggleVision]);

  // Tauri native events: Standby toggle, Ctrl+Space summon focus, Activity Strip cancel
  useEffect(() => {
    if (!isTauriRuntime()) return undefined;
    const unlisteners: Array<() => void> = [];
    void Promise.all([
      listenTauriEvent<boolean>("victor://standby-changed", (nextStandby) => {
        setStandbyMode(Boolean(nextStandby));
      }),
      listenTauriEvent<void>("victor://focus-prompt", () => {
        setStandbyMode(false);
        window.requestAnimationFrame(() => commandInputRef.current?.focus());
      }),
      listenTauriEvent<void>("victor://activity-cancel", () => {
        if (bridge.pendingConfirmation) {
          bridge.sendCancelAction(bridge.pendingConfirmation.action_id);
        } else if (bridge.assistantState === "LISTENING") {
          bridge.sendCancelListen();
        } else if (bridge.assistantState === "SPEAKING") {
          bridge.sendStopTts();
        } else {
          bridge.sendCancelAction();
        }
      }),
    ]).then((fns) => {
      unlisteners.push(...fns);
    });
    return () => {
      unlisteners.forEach((fn) => fn());
    };
  }, [bridge]);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    void syncActivityStrip(bridge.assistantState, bridge.stateReason, standbyMode);
  }, [bridge.assistantState, bridge.stateReason, standbyMode]);

  useEffect(() => {
    if (!bridge.isInteractive) {
      setVisionRequested(false);
    }
  }, [bridge.isInteractive]);

  const isInteractive = bridge.isInteractive;
  const orbState: OrbVisualState = isInteractive
    ? bridge.assistantState
    : "OFFLINE";

  const isMuted = bridge.telemetry.volume_pct === 0;

  const effectiveWaveformMode: WaveformMode =
    waveformModeOverride ?? (isCompactPreset || paletteOpen ? "needle" : "matrix");

  const handleToggleWaveformMode = useCallback(() => {
    setWaveformModeOverride((prev) => {
      const baseline: WaveformMode =
        hudPreset === "stealth" || hudPreset === "minimal" ? "needle" : "matrix";
      const current = prev ?? baseline;
      const next: WaveformMode = current === "matrix" ? "needle" : "matrix";
      try {
        window.localStorage.setItem(WAVEFORM_STORAGE_KEY, next);
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }, [hudPreset]);

  const toggleThemePair = useCallback(() => {
    setHudPreset((prev) => {
      if (prev === "stealth") return "minimal";
      if (prev === "minimal") return "stealth";
      if (prev === "focus") return "studio";
      return "focus";
    });
  }, []);

  const cycleBackdropMode = () => {
    setBackdropMode((prev) => {
      const next: BackdropMode = prev === "clean" ? "grid" : "clean";
      try {
        window.localStorage.setItem(BACKDROP_STORAGE_KEY, next);
      } catch {
        // ignore storage errors
      }
      return next;
    });
  };

  const triggerSfx = useCallback(
    (kind: FeltSfxKind = "tap") => {
      if (!uiSoundEnabled) return;
      // Echo-guard safe: stay completely silent while microphone is listening or TTS is speaking
      if (bridge.assistantState === "LISTENING" || bridge.assistantState === "SPEAKING") return;
      playFeltSfx(kind);
    },
    [uiSoundEnabled, bridge.assistantState],
  );

  const toggleUiSound = () => {
    setUiSoundEnabled((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(UI_SOUND_STORAGE_KEY, next ? "true" : "false");
      } catch {
        // ignore storage errors
      }
      if (next && bridge.assistantState !== "LISTENING" && bridge.assistantState !== "SPEAKING") {
        playFeltSfx("tap");
      }
      return next;
    });
  };

  const handleChangePreset = useCallback(
    (nextPreset: HudPreset) => {
      triggerSfx("tap");
      setHudPreset(nextPreset);
    },
    [triggerSfx],
  );

  const handleToggleMute = () => {
    bridge.sendSetMute(!isMuted);
  };

  const handleStopTts = useCallback(() => {
    setOrbImpulseSeq((s) => s + 1);
    bridge.sendStopTts();
  }, [bridge.sendStopTts]);

  const handleToggleVoiceOutput = useCallback(
    () => bridge.sendSetVoiceOutput(!bridge.voiceOutputEnabled),
    [bridge.sendSetVoiceOutput, bridge.voiceOutputEnabled],
  );

  const handleCloseResponse = useCallback(() => setResponseOpen(false), []);
  const handleFocusChange = useCallback((focused: boolean) => setPromptFocused(focused), []);
  const handleOpenPalette = useCallback(() => setPaletteOpen(true), []);
  const handleClosePalette = useCallback(() => setPaletteOpen(false), []);
  const handleOpenSetup = useCallback(() => setSetupOpen(true), []);
  const handleCloseSetup = useCallback((markComplete: boolean) => {
    if (markComplete) {
      try {
        window.localStorage.setItem(SETUP_STORAGE_KEY, "1");
      } catch {
        // ignore storage errors
      }
    }
    setSetupOpen(false);
  }, []);
  const handleEnterStandby = useCallback(() => {
    setStandbyMode(true);
    if (isTauriRuntime()) {
      void invokeStandbyMode(true, false);
    }
  }, []);
  const handleExitStandby = useCallback(() => {
    setStandbyMode(false);
    if (isTauriRuntime()) {
      void invokeStandbyMode(false, true);
    }
  }, []);

  const handleSubmitAsk = useCallback(
    (text: string, anchorRect?: DOMRect) => {
      const sent = bridge.sendAsk(text);
      if (anchorRect) {
        sparkRef.current?.spark(
          anchorRect.left + anchorRect.width / 2,
          anchorRect.top + anchorRect.height / 2,
          true,
        );
      }
      setResponseOpen(true);
      return sent;
    },
    [bridge.sendAsk],
  );

  const handlePaletteRunPrompt = useCallback(
    (promptText: string) => {
      const sent = bridge.sendAsk(promptText);
      setResponseOpen(true);
      if (sent) triggerSfx("submit");
    },
    [bridge.sendAsk, triggerSfx],
  );

  const handleOpenArchiveTab = useCallback((tab: ArchiveTab) => {
    setHudPreset((p) => (p === "stealth" ? "focus" : p === "minimal" ? "studio" : p));
    setArchiveTab(tab);
  }, []);

  const handleDockSelect = (section: DockSection) => {
    setDockSection(section);
    if (section === "home") {
      setArchiveTab(null);
      setRadialOpen(false);
      setResponseOpen(false);
    } else if (section === "search") {
      commandInputRef.current?.focus();
    } else if (section === "media") {
      bridge.sendMediaControl("play_pause");
    } else if (section === "vision") {
      handleToggleVision();
    } else if (section === "system") {
      setHudPreset((p) => (p === "stealth" ? "focus" : p === "minimal" ? "studio" : p));
      setArchiveTab((prev) => (prev === "logs" ? null : "logs"));
    } else if (section === "archive") {
      setHudPreset((p) => (p === "stealth" ? "focus" : p === "minimal" ? "studio" : p));
      setArchiveTab((prev) => (prev ? null : "history"));
    } else if (section === "palette") {
      setPaletteOpen((v) => !v);
    } else if (section === "settings") {
      cycleBackdropMode();
    }
  };

  const handleDockContextAction = (action: string) => {
    if (action === "home") handleDockSelect("home");
    else if (action === "search") handleDockSelect("search");
    else if (action === "media_toggle") bridge.sendMediaControl("play_pause");
    else if (action === "toggle_vision") handleToggleVision();
    else if (action === "system") {
      setHudPreset((p) => (p === "stealth" ? "focus" : p === "minimal" ? "studio" : p));
      setArchiveTab("logs");
    } else if (action === "archive") {
      setHudPreset((p) => (p === "stealth" ? "focus" : p === "minimal" ? "studio" : p));
      setArchiveTab("history");
    } else if (action === "palette") setPaletteOpen(true);
    else if (action === "settings") toggleThemePair();
    else if (action === "cycle_backdrop") cycleBackdropMode();
    else if (action === "toggle_sound") toggleUiSound();
    else if (action === "toggle_mute") handleToggleMute();
  };

  const backdropActive =
    orbState === "LISTENING" || orbState === "THINKING" || orbState === "SPEAKING";

  const handleToggleArchiveFromHeader = () => {
    setArchiveTab((prev) => {
      const next = prev ? null : "history";
      if (next !== null) {
        setHudPreset((p) => (p === "stealth" ? "focus" : p === "minimal" ? "studio" : p));
      }
      return next;
    });
  };

  const handleOrbClick = () => {
    setOrbImpulseSeq((s) => s + 1);
    if (!isInteractive) return;
    if (bridge.assistantState === "LISTENING") {
      triggerSfx("tap");
      bridge.sendCancelListen();
      return;
    }
    if (bridge.assistantState === "SPEAKING") {
      triggerSfx("tap");
      bridge.sendStopTts();
      return;
    }
    if (bridge.assistantState === "IDLE") {
      triggerSfx("tap");
      bridge.sendListenOnce();
    }
  };

  return (
    <ClickSpark ref={sparkRef} theme={theme}>
      <div
        className={`hud-image-backdrop ${backdropActive ? "is-active" : ""}`}
        aria-hidden="true"
      />
      <div
        className="hud-shell"
        data-hud-preset={hudPreset}
        data-prompt-focused={promptFocused ? "true" : "false"}
        data-demo-mode={bridge.isDemoMode ? "true" : "false"}
      >
        <WorldMapBackdrop
          theme={theme}
          mode={backdropMode}
          assistantState={orbState}
          lastSignalPulseAt={bridge.lastSignalPulseAt}
          paused={promptFocused}
        />

        <TopHeader
          connected={isInteractive}
          connectionMode={bridge.connectionMode}
          preset={hudPreset}
          onChangePreset={handleChangePreset}
          archiveOpen={archiveTab !== null}
          onToggleArchive={handleToggleArchiveFromHeader}
          isDemoMode={bridge.isDemoMode}
          onToggleDemoMode={bridge.toggleDemoMode}
          onOpenPalette={handleOpenPalette}
          onOpenSetup={handleOpenSetup}
          standbyMode={standbyMode}
          onEnterStandby={standbyMode ? handleExitStandby : handleEnterStandby}
        />

        <LeftDock
          active={dockSection}
          theme={theme}
          backdropMode={backdropMode}
          visionActive={bridge.visionState.active}
          uiSoundEnabled={uiSoundEnabled}
          onSelect={handleDockSelect}
          onContextAction={handleDockContextAction}
          onSfx={() => triggerSfx("tap")}
        />

        <main className="hud-main">
          <div className="hud-bento-grid">
            {/* LEFT COLUMN: Top telemetry group + smooth Vision slot + Bottom Media/Barcode dock */}
            <div
              className="bento-col col-left"
              data-vision-open={showGestureWindow ? "true" : "false"}
            >
              <div className="bento-group">
                <DualClock
                  use24h={use24h}
                  theme={theme}
                  paused={standbyMode}
                  meetings={bridge.meetings}
                  connected={isInteractive}
                  onToggleFormat={() => setUse24h((v) => !v)}
                  onAddMeeting={bridge.sendAddMeeting}
                  onDeleteMeeting={bridge.sendDeleteMeeting}
                />

                {!isCompactPreset && (
                  <div className="dual-compact-row">
                    <BatteryTile telemetry={bridge.telemetry} theme={theme} />
                    <ConnectivityTile telemetry={bridge.telemetry} theme={theme} />
                  </div>
                )}
              </div>

              {showGestureWindow && (
                <div className="gesture-slot">
                  <GestureWindow
                    theme={theme}
                    visionState={bridge.visionState}
                    handLandmarks={bridge.handLandmarks}
                    handLandmarksRef={bridge.handLandmarksRef}
                    paused={standbyMode}
                    onToggleFeed={() => bridge.sendSetVisionFeed(!bridge.visionState.show_feed)}
                    onTurnOff={() => handleToggleVision(false)}
                  />
                </div>
              )}

              {!isCompactPreset && (
                <div className="left-bottom-dock">
                  <MediaTile
                    connected={isInteractive}
                    theme={theme}
                    volumePct={bridge.telemetry.volume_pct}
                    media={bridge.telemetry.media}
                    onMediaControl={bridge.sendMediaControl}
                    onSetVolume={bridge.sendSetVolume}
                    onSfx={() => triggerSfx("tap")}
                  />

                  {!isCompactViewport && (
                    <div
                      className="barcode-slot"
                      data-collapsed={showGestureWindow ? "true" : "false"}
                    >
                      <HudBarcodeBadge
                        theme={theme}
                        isDemoMode={bridge.isDemoMode}
                        collapsed={showGestureWindow}
                      />
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* CENTER COLUMN: Monumental Orb + Persistent VoiceWaveform + Stacked Command Capsule */}
            <div
              className="bento-col col-center"
              data-center-compact={drawerActive ? "true" : "false"}
            >
              <div className="center-hero-stage">
                <Orb
                  state={orbState}
                  connected={isInteractive}
                  theme={theme}
                  impulseSeq={orbImpulseSeq}
                  throttled={promptFocused || drawerActive || standbyMode}
                  onClickOrb={handleOrbClick}
                />
                <VoiceWaveform
                  state={bridge.assistantState}
                  connected={isInteractive}
                  micLevel={bridge.micLevel}
                  mode={effectiveWaveformMode}
                  onToggleMode={handleToggleWaveformMode}
                  paused={promptFocused || standbyMode}
                />
              </div>

              <div ref={capsuleAnchorRef} className="center-controls-stack">
                {!drawerActive && (
                  <TaskStageBar
                    flow={bridge.taskFlow}
                    onDismiss={bridge.dismissTaskFlow}
                  />
                )}
                <CommandCapsule
                  connected={isInteractive}
                  isDemoMode={bridge.isDemoMode}
                  state={bridge.assistantState}
                  theme={theme}
                  turns={bridge.turns}
                  responseOpen={responseOpen}
                  onCloseResponse={handleCloseResponse}
                  onSubmitAsk={handleSubmitAsk}
                  onFocusChange={handleFocusChange}
                  onOpenPalette={handleOpenPalette}
                  onStopTts={handleStopTts}
                  voiceOutputEnabled={bridge.voiceOutputEnabled}
                  onListenOnce={bridge.sendListenOnce}
                  onCancelListen={bridge.sendCancelListen}
                  onToggleVoiceOutput={handleToggleVoiceOutput}
                  onSfx={triggerSfx}
                  inputRef={commandInputRef}
                  taskFlow={bridge.taskFlow}
                  onDismissTaskFlow={bridge.dismissTaskFlow}
                  onDrawerOpenChange={setDrawerActive}
                />
                {bridge.pendingConfirmation && (
                  <div
                    className="victor-glass lock-confirm-bar"
                    role="alertdialog"
                    aria-label="Action confirmation required"
                    style={{ padding: "8px 12px", borderRadius: "12px", width: "100%", maxWidth: "460px" }}
                  >
                    <span className="lock-confirm-text">{bridge.pendingConfirmation.summary}?</span>
                    <div className="lock-confirm-actions">
                      <button
                        type="button"
                        className="quick-pill danger specular-rim accent-spark"
                        disabled={!isInteractive}
                        onClick={() => {
                          triggerSfx("submit");
                          bridge.sendConfirmAction(bridge.pendingConfirmation!.action_id);
                        }}
                      >
                        Confirm
                      </button>
                      <button
                        type="button"
                        className="quick-pill specular-rim"
                        onClick={() => {
                          triggerSfx("tap");
                          bridge.sendCancelAction(bridge.pendingConfirmation?.action_id);
                        }}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
                {!isCompactPreset && isCompactViewport && (
                  <div className="center-archive-inline">
                    <ArchiveStrip
                      activeTab={archiveTab}
                      onSelectTab={setArchiveTab}
                      onSfx={() => triggerSfx("tap")}
                      theme={theme}
                    />
                  </div>
                )}
              </div>
            </div>

            {/* RIGHT COLUMN: Compact top stack + On-Demand Archive + Quick Actions anchored at bottom */}
            {!isCompactPreset ? (
              <div
                className="bento-col col-right"
                data-archive-open={archiveTab !== null ? "true" : "false"}
              >
                <div className="bento-group">
                  <NotificationsTile
                    connected={isInteractive}
                    theme={theme}
                    notices={bridge.notices}
                    onDismiss={bridge.dismissNotice}
                    onClearAll={bridge.clearNotices}
                  />

                  <WeatherTile theme={theme} />

                  <SystemTelemetryTile
                    telemetry={bridge.telemetry}
                    theme={theme}
                    cpuHistory={bridge.cpuHistory}
                    ramHistory={bridge.ramHistory}
                    gpuHistory={bridge.gpuHistory}
                  />
                </div>

                {archiveTab !== null && (
                  <ArchiveDrawer
                    activeTab={archiveTab}
                    onClose={() => setArchiveTab(null)}
                    connected={isInteractive}
                    theme={theme}
                    assistantState={bridge.assistantState}
                    stateReason={bridge.stateReason}
                    wsUrl={bridge.wsUrl}
                    seq={bridge.seq}
                    telemetry={bridge.telemetry}
                    feed={bridge.feed}
                    notices={bridge.notices}
                    recentTools={bridge.recentTools}
                    persistedTurns={bridge.persistedTurns}
                    memoryFacts={bridge.memoryFacts}
                    tasks={bridge.tasks}
                    onMemoryDelete={bridge.sendMemoryDelete}
                    onMemoryClear={bridge.sendMemoryClear}
                    onTaskAdd={bridge.sendTaskAdd}
                    onTaskToggle={bridge.sendTaskToggle}
                    onTaskDelete={bridge.sendTaskDelete}
                  />
                )}

                <QuickActionsDock
                  connected={isInteractive}
                  theme={theme}
                  isMuted={isMuted}
                  radialOpen={radialOpen}
                  onToggleRadial={() => setRadialOpen((v) => !v)}
                  onCloseRadial={() => setRadialOpen(false)}
                  onToggleTheme={toggleThemePair}
                  onToggleMute={handleToggleMute}
                  onFocusCommand={() => commandInputRef.current?.focus()}
                  onOpenApp={bridge.sendOpenApp}
                  onQuickLock={bridge.sendQuickLock}
                  onSfx={triggerSfx}
                />
              </div>
            ) : (
              <div className="bento-col col-right" aria-hidden="true" />
            )}
          </div>
        </main>

        {!isCompactPreset && !isCompactViewport && (
          <footer className="hud-footer">
            <ArchiveStrip
              activeTab={archiveTab}
              onSelectTab={setArchiveTab}
              onSfx={() => triggerSfx("tap")}
              theme={theme}
            />
          </footer>
        )}

        <CommandPalette
          open={paletteOpen}
          theme={theme}
          preset={hudPreset}
          waveformMode={effectiveWaveformMode}
          isDemoMode={bridge.isDemoMode}
          onClose={handleClosePalette}
          onRunPrompt={handlePaletteRunPrompt}
          onQuickLock={bridge.sendQuickLock}
          onChangePreset={handleChangePreset}
          onToggleTheme={toggleThemePair}
          onToggleWaveformMode={handleToggleWaveformMode}
          onToggleDemoMode={bridge.toggleDemoMode}
          onClearMemory={bridge.sendMemoryClear}
          onOpenArchiveTab={handleOpenArchiveTab}
          onOpenSetup={handleOpenSetup}
          onEnterStandby={handleEnterStandby}
          onIndexRag={bridge.sendIndexRag}
        />
        <SetupWizard
          open={setupOpen}
          theme={theme}
          connected={isInteractive}
          isDemoMode={bridge.isDemoMode}
          setupStatus={bridge.setupStatus}
          onRefreshStatus={bridge.sendGetSetupStatus}
          onIndexRag={bridge.sendIndexRag}
          onClose={handleCloseSetup}
        />
      </div>
    </ClickSpark>
  );
}

export default App;
