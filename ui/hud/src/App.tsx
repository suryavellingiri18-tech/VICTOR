import { useEffect, useRef, useState } from "react";
import { ArchiveStrip, ArchiveTab } from "./components/ArchiveStrip";
import { ClickSpark, ClickSparkHandle } from "./components/ClickSpark";
import { CommandCapsule } from "./components/CommandCapsule";
import { DualClock } from "./components/DualClock";
import { GestureWindow } from "./components/GestureWindow";
import { DockSection, LeftDock } from "./components/LeftDock";
import { MediaTile } from "./components/MediaTile";
import { NotificationsTile } from "./components/NotificationsTile";
import { ParticlesOrb } from "./components/ParticlesOrb";
import { QuickActionsDock } from "./components/QuickActionsDock";
import {
  BatteryTile,
  ConnectivityTile,
  SystemTelemetryTile,
} from "./components/TelemetryTiles";
import { TopHeader } from "./components/TopHeader";
import { WeatherTile } from "./components/WeatherTile";
import { WorldMapBackdrop } from "./components/WorldMapBackdrop";
import { useVictorBridge } from "./hooks/useVictorBridge";
import { BackdropMode, OrbVisualState, ThemeMode } from "./types/events";

const THEME_STORAGE_KEY = "victor.hud.theme";
const BACKDROP_STORAGE_KEY = "victor.hud.backdrop";

export function App() {
  const bridge = useVictorBridge();
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      return saved === "porcelain" ? "porcelain" : "obsidian";
    } catch {
      return "obsidian";
    }
  });
  const [use24h, setUse24h] = useState(false);
  const [dockSection, setDockSection] = useState<DockSection>("home");
  const [responseOpen, setResponseOpen] = useState(false);
  const [archiveTab, setArchiveTab] = useState<ArchiveTab | null>(null);
  const [radialOpen, setRadialOpen] = useState(false);
  const [mutedToggle, setMutedToggle] = useState(false);
  const [visionRequested, setVisionRequested] = useState(false);
  const [orbImpulseSeq, setOrbImpulseSeq] = useState(0);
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
    document.documentElement.setAttribute("data-theme", theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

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

  // Global keyboard shortcuts: '/' or Ctrl/Cmd+K focuses CommandCapsule; Esc closes drawers/stops TTS
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inEditable = Boolean(
        target?.closest("input, textarea, [contenteditable='true']"),
      );

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        commandInputRef.current?.focus();
        return;
      }

      if (e.key === "/" && !inEditable && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        commandInputRef.current?.focus();
        return;
      }

      if (e.key !== "Escape") return;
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
      if (bridge.assistantState === "SPEAKING") {
        setOrbImpulseSeq((s) => s + 1);
        bridge.sendStopTts();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [radialOpen, responseOpen, archiveTab, bridge]);

  useEffect(() => {
    if (!bridge.connected) {
      setVisionRequested(false);
    }
  }, [bridge.connected]);

  const orbState: OrbVisualState = bridge.connected
    ? bridge.assistantState
    : "OFFLINE";

  const isMuted = bridge.telemetry.volume_pct === 0 || mutedToggle;

  const toggleTheme = () => {
    setTheme((prev) => (prev === "obsidian" ? "porcelain" : "obsidian"));
  };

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

  const handleToggleMute = () => {
    const nextMuted = bridge.telemetry.volume_pct === 0 ? false : !mutedToggle;
    setMutedToggle(nextMuted);
    bridge.sendSetMute(nextMuted);
  };

  const handleStopTts = () => {
    setOrbImpulseSeq((s) => s + 1);
    bridge.sendStopTts();
  };

  const handleToggleVision = (nextEnabled?: boolean) => {
    const target = typeof nextEnabled === "boolean" ? nextEnabled : !bridge.visionState.active;
    setVisionRequested(target);
    bridge.sendSetVision(target);
  };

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
      setArchiveTab((prev) => (prev === "logs" ? null : "logs"));
    } else if (section === "archive") {
      setArchiveTab((prev) => (prev ? null : "history"));
    } else if (section === "settings") {
      cycleBackdropMode();
    }
  };

  const handleDockContextAction = (action: string) => {
    if (action === "home") handleDockSelect("home");
    else if (action === "search") handleDockSelect("search");
    else if (action === "media_toggle") bridge.sendMediaControl("play_pause");
    else if (action === "toggle_vision") handleToggleVision();
    else if (action === "system") setArchiveTab("logs");
    else if (action === "archive") setArchiveTab("history");
    else if (action === "settings") toggleTheme();
    else if (action === "cycle_backdrop") cycleBackdropMode();
    else if (action === "toggle_mute") handleToggleMute();
  };

  const showGestureWindow =
    bridge.visionState.active || (visionRequested && Boolean(bridge.visionState.error));

  const handleToggleArchiveFromHeader = () => {
    setArchiveTab((prev) => (prev ? null : "history"));
  };

  return (
    <ClickSpark ref={sparkRef} theme={theme}>
      <div className="hud-shell">
        <WorldMapBackdrop
          theme={theme}
          mode={backdropMode}
          assistantState={orbState}
          lastSignalPulseAt={bridge.lastSignalPulseAt}
        />

        <TopHeader
          connected={bridge.connected}
          theme={theme}
          onToggleTheme={toggleTheme}
          archiveOpen={archiveTab !== null}
          onToggleArchive={handleToggleArchiveFromHeader}
        />

        <LeftDock
          active={dockSection}
          theme={theme}
          backdropMode={backdropMode}
          visionActive={bridge.visionState.active}
          onSelect={handleDockSelect}
          onContextAction={handleDockContextAction}
        />

        <main className="hud-main">
          <div className="hud-bento-grid">
            {/* LEFT COLUMN: Top telemetry group + optional Gesture Window + Bottom Media Deck */}
            <div className="bento-col col-left">
              <div className="bento-group">
                <DualClock
                  use24h={use24h}
                  theme={theme}
                  onToggleFormat={() => setUse24h((v) => !v)}
                />

                <div className="dual-compact-row">
                  <BatteryTile telemetry={bridge.telemetry} theme={theme} />
                  <ConnectivityTile telemetry={bridge.telemetry} theme={theme} />
                </div>
              </div>

              {showGestureWindow && (
                <GestureWindow
                  theme={theme}
                  visionState={bridge.visionState}
                  handLandmarks={bridge.handLandmarks}
                  onToggleFeed={() => bridge.sendSetVisionFeed(!bridge.visionState.show_feed)}
                  onTurnOff={() => handleToggleVision(false)}
                />
              )}

              <MediaTile
                connected={bridge.connected}
                theme={theme}
                volumePct={bridge.telemetry.volume_pct}
                onMediaControl={bridge.sendMediaControl}
                onSetVolume={bridge.sendSetVolume}
              />
            </div>

            {/* CENTER COLUMN: Monumental Dead-Center ParticlesOrb + Command Capsule */}
            <div className="bento-col col-center">
              <div className="center-hero-stage">
                <ParticlesOrb
                  state={orbState}
                  connected={bridge.connected}
                  theme={theme}
                  impulseSeq={orbImpulseSeq}
                />
              </div>

              <div ref={capsuleAnchorRef} className="center-controls-stack">
                <CommandCapsule
                  connected={bridge.connected}
                  state={bridge.assistantState}
                  theme={theme}
                  turns={bridge.turns}
                  responseOpen={responseOpen}
                  onCloseResponse={() => setResponseOpen(false)}
                  onSubmitAsk={(text, anchorRect) => {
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
                  }}
                  onStopTts={handleStopTts}
                  inputRef={commandInputRef}
                />
              </div>
            </div>

            {/* RIGHT COLUMN: Compact top stack + Quick Actions anchored at bottom */}
            <div className="bento-col col-right">
              <div className="bento-group">
                <NotificationsTile
                  connected={bridge.connected}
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

              <QuickActionsDock
                connected={bridge.connected}
                theme={theme}
                isMuted={isMuted}
                radialOpen={radialOpen}
                onToggleRadial={() => setRadialOpen((v) => !v)}
                onCloseRadial={() => setRadialOpen(false)}
                onToggleTheme={toggleTheme}
                onToggleMute={handleToggleMute}
                onFocusCommand={() => commandInputRef.current?.focus()}
                onOpenApp={bridge.sendOpenApp}
                onQuickLock={bridge.sendQuickLock}
              />
            </div>
          </div>
        </main>

        <footer className="hud-footer">
          <ArchiveStrip
            activeTab={archiveTab}
            onSelectTab={setArchiveTab}
            connected={bridge.connected}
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
        </footer>
      </div>
    </ClickSpark>
  );
}

export default App;
