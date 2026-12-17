import test, { after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const hudRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);
const esbuild = require(path.resolve(hudRoot, "node_modules/esbuild"));

const tmpOutDir = fs.mkdtempSync(path.join(os.tmpdir(), "victor-hud-test-"));
after(() => {
  fs.rmSync(tmpOutDir, { recursive: true, force: true });
});

function bundleModule(entryRelPath, globalName) {
  const outFile = path.join(tmpOutDir, `${globalName}.mjs`);
  esbuild.buildSync({
    entryPoints: [path.resolve(hudRoot, entryRelPath)],
    bundle: true,
    format: "esm",
    platform: "browser",
    jsx: "automatic",
    external: ["react", "react-dom", "react-dom/client", "react-dom/server"],
    outfile: outFile,
  });
  return outFile;
}

// Provide minimal browser globals for bundled UI modules in Node
class FakeElement {
  constructor(tag) {
    this.tagName = String(tag || "div").toUpperCase();
    this.nodeType = 1;
    this.children = [];
    this.style = {};
    this.attributes = new Map();
    this.ownerDocument = null;
  }
  appendChild(child) {
    this.children.push(child);
    return child;
  }
  removeChild(child) {
    this.children = this.children.filter((c) => c !== child);
    return child;
  }
  insertBefore(child) {
    this.children.push(child);
    return child;
  }
  setAttribute(k, v) {
    this.attributes.set(k, String(v));
  }
  removeAttribute(k) {
    this.attributes.delete(k);
  }
  addEventListener() {}
  removeEventListener() {}
}

function setupBrowserEnv({ search = "", hash = "" } = {}) {
  const createdSockets = [];
  let timerSeq = 1;
  const scheduledTimeouts = new Map();
  const scheduledIntervals = new Map();

  class FakeWebSocket {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSING = 2;
    static CLOSED = 3;

    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.CONNECTING;
      this.listeners = new Map();
      this.closeCalls = 0;
      this.sent = [];
      createdSockets.push(this);
    }
    addEventListener(type, fn) {
      const list = this.listeners.get(type) || [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    removeEventListener(type, fn) {
      const list = this.listeners.get(type) || [];
      this.listeners.set(type, list.filter((x) => x !== fn));
    }
    emit(type, ev = {}) {
      for (const fn of [...(this.listeners.get(type) || [])]) {
        fn(ev);
      }
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.closeCalls += 1;
      this.readyState = FakeWebSocket.CLOSING;
    }
    emitAsyncClose() {
      this.readyState = FakeWebSocket.CLOSED;
      this.emit("close", {});
    }
  }

  const fakeDocument = {
    nodeType: 9,
    createElement(tag) {
      const el = new FakeElement(tag);
      el.ownerDocument = fakeDocument;
      return el;
    },
    createElementNS(_ns, tag) {
      const el = new FakeElement(tag);
      el.ownerDocument = fakeDocument;
      return el;
    },
    createTextNode(text) {
      return { nodeType: 3, nodeValue: String(text), ownerDocument: fakeDocument };
    },
    createComment(text) {
      return { nodeType: 8, nodeValue: String(text), ownerDocument: fakeDocument };
    },
    addEventListener() {},
    removeEventListener() {},
    documentElement: new FakeElement("html"),
    activeElement: null,
  };

  const fakeWindow = {
    location: {
      pathname: "/",
      search,
      hash,
    },
    history: {
      replaceState() {},
    },
    localStorage: {
      getItem() {
        return null;
      },
      setItem() {},
    },
    matchMedia() {
      return { matches: false, addEventListener() {}, removeEventListener() {} };
    },
    setTimeout(fn, delay) {
      const id = timerSeq++;
      scheduledTimeouts.set(id, { fn, delay });
      return id;
    },
    clearTimeout(id) {
      scheduledTimeouts.delete(id);
    },
    setInterval(fn, delay) {
      const id = timerSeq++;
      scheduledIntervals.set(id, { fn, delay });
      return id;
    },
    clearInterval(id) {
      scheduledIntervals.delete(id);
    },
    requestAnimationFrame() {
      return 0;
    },
    cancelAnimationFrame() {},
    addEventListener() {},
    removeEventListener() {},
    document: fakeDocument,
    Element: FakeElement,
    HTMLElement: FakeElement,
    HTMLIFrameElement: class FakeIframe extends FakeElement {},
    Node: FakeElement,
  };

  fakeDocument.defaultView = fakeWindow;
  globalThis.window = fakeWindow;
  globalThis.document = fakeDocument;
  globalThis.Element = FakeElement;
  globalThis.HTMLElement = FakeElement;
  globalThis.HTMLIFrameElement = fakeWindow.HTMLIFrameElement;
  globalThis.Node = FakeElement;
  globalThis.WebSocket = FakeWebSocket;
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;

  return {
    createdSockets,
    scheduledTimeouts,
    scheduledIntervals,
    fakeDocument,
    setLocation(nextSearch, nextHash = "") {
      fakeWindow.location.search = nextSearch;
      fakeWindow.location.hash = nextHash;
    },
    flushNextTimeout() {
      const entry = scheduledTimeouts.entries().next();
      if (entry.done) return false;
      const [id, { fn }] = entry.value;
      scheduledTimeouts.delete(id);
      fn();
      return true;
    },
  };
}

// Resolve react packages cleanly inside ui/hud/node_modules for bundled test imports
function patchReactImports(filePath) {
  const reactPath = pathToFileURL(path.resolve(hudRoot, "node_modules/react/index.js")).href;
  const reactJsxPath = pathToFileURL(
    path.resolve(hudRoot, "node_modules/react/jsx-runtime.js"),
  ).href;
  const reactDomClientPath = pathToFileURL(
    path.resolve(hudRoot, "node_modules/react-dom/client.js"),
  ).href;
  const reactDomServerPath = pathToFileURL(
    path.resolve(hudRoot, "node_modules/react-dom/server.node.js"),
  ).href;

  let code = fs.readFileSync(filePath, "utf8");
  code = code
    .replaceAll('"react/jsx-runtime"', JSON.stringify(reactJsxPath))
    .replaceAll('"react-dom/client"', JSON.stringify(reactDomClientPath))
    .replaceAll('"react-dom/server"', JSON.stringify(reactDomServerPath))
    .replaceAll('"react"', JSON.stringify(reactPath));
  fs.writeFileSync(filePath, code, "utf8");
  return pathToFileURL(filePath).href;
}

const mockBridgeUrl = patchReactImports(bundleModule("src/demo/mockBridge.ts", "mockBridge"));
const bridgeHookUrl = patchReactImports(bundleModule("src/hooks/useVictorBridge.ts", "bridgeHook"));
const promptBarUrl = patchReactImports(bundleModule("src/components/PromptBar.tsx", "promptBar"));
const mediaTileUrl = patchReactImports(bundleModule("src/components/MediaTile.tsx", "mediaTile"));
const dualClockUrl = patchReactImports(bundleModule("src/components/DualClock.tsx", "dualClock"));
const quickDockUrl = patchReactImports(
  bundleModule("src/components/QuickActionsDock.tsx", "quickDock"),
);
const topHeaderUrl = patchReactImports(bundleModule("src/components/TopHeader.tsx", "topHeader"));
const paletteUrl = patchReactImports(bundleModule("src/components/CommandPalette.tsx", "palette"));
const barcodeUrl = patchReactImports(
  bundleModule("src/components/HudBarcodeBadge.tsx", "barcode"),
);
const formattedMessageUrl = patchReactImports(
  bundleModule("src/components/FormattedMessage.tsx", "formattedMessage"),
);
const setupWizardUrl = patchReactImports(
  bundleModule("src/components/SetupWizard.tsx", "setupWizard"),
);

const { isDemoQueryParamEnabled, VictorMockBridge } = await import(mockBridgeUrl);
const { useVictorBridge } = await import(bridgeHookUrl);
const { PromptBar } = await import(promptBarUrl);
const { MediaTile } = await import(mediaTileUrl);
const { DualClock } = await import(dualClockUrl);
const { QuickActionsDock } = await import(quickDockUrl);
const { TopHeader } = await import(topHeaderUrl);
const { CommandPalette } = await import(paletteUrl);
const { HudBarcodeBadge } = await import(barcodeUrl);
const { FormattedMessage } = await import(formattedMessageUrl);
const { SetupWizard } = await import(setupWizardUrl);

const React = require(path.resolve(hudRoot, "node_modules/react/index.js"));
const { createRoot } = require(path.resolve(hudRoot, "node_modules/react-dom/client.js"));
const { renderToStaticMarkup } = require(
  path.resolve(hudRoot, "node_modules/react-dom/server.node.js"),
);

test("isDemoQueryParamEnabled accepts ?demo=1, ?demo=true, and #demo=1", () => {
  setupBrowserEnv({ search: "?demo=1" });
  assert.equal(isDemoQueryParamEnabled(), true);

  setupBrowserEnv({ search: "?preset=focus&demo=true/" });
  assert.equal(isDemoQueryParamEnabled(), true);

  setupBrowserEnv({ search: "", hash: "#demo=1" });
  assert.equal(isDemoQueryParamEnabled(), true);

  setupBrowserEnv({ search: "?preset=focus", hash: "" });
  assert.equal(isDemoQueryParamEnabled(), false);
});

test("VictorMockBridge handles media, mute, lock confirm, prompts, and stops silently", () => {
  const env = setupBrowserEnv({ search: "?demo=1" });
  const events = [];
  const mock = new VictorMockBridge((ev) => events.push(ev));

  mock.start();
  assert.equal(mock.active, true);
  assert.equal(events[0].type, "SNAPSHOT");
  assert.ok(events.some((e) => e.type === "telemetry_updated" && e.payload.network_connected === true));

  // Media + mute + lock confirm against mockBridge
  events.length = 0;
  assert.equal(mock.handleCommand({ cmd: "media_control", action: "next" }), true);
  const nextTrackTelem = events.find((e) => e.type === "telemetry_updated");
  assert.equal(nextTrackTelem.payload.media.title, "Resonance");

  events.length = 0;
  assert.equal(mock.handleCommand({ cmd: "set_mute", mute: true }), true);
  const muteTelem = events.find((e) => e.type === "telemetry_updated");
  assert.equal(muteTelem.payload.volume_pct, 0);

  events.length = 0;
  assert.equal(mock.handleCommand({ cmd: "quick_action", action: "lock" }), true);
  const confirmEv = events.find((e) => e.type === "confirm_required");
  assert.ok(confirmEv);
  assert.equal(confirmEv.payload.action, "lock");

  // Confirm executes and appends notice
  events.length = 0;
  assert.equal(
    mock.handleCommand({ cmd: "confirm_action", action_id: confirmEv.payload.action_id }),
    true,
  );
  assert.ok(events.some((e) => e.type === "ASSISTANT_RESPONSE"));

  // Stopping must clear timers and emit ZERO post-stop events (including audio_level: 0)
  events.length = 0;
  mock.stop();
  assert.equal(mock.active, false);
  assert.equal(events.length, 0);
  assert.equal(env.scheduledTimeouts.size, 0);
  assert.equal(env.scheduledIntervals.size, 0);
});

test("useVictorBridge boots connected on ?demo=1 and ignores stale WS close race on toggle", async () => {
  const env = setupBrowserEnv({ search: "?demo=1" });
  let latestBridge = null;

  function Harness() {
    latestBridge = useVictorBridge();
    return null;
  }

  const container = env.fakeDocument.createElement("div");
  const root = createRoot(container);

  await React.act(async () => {
    root.render(React.createElement(Harness));
  });

  // 1) ?demo=1 immediately connected with zero WebSocket connections
  assert.equal(latestBridge.isDemoMode, true);
  assert.equal(latestBridge.isInteractive, true);
  assert.equal(latestBridge.connected, true);
  assert.equal(latestBridge.connectionMode, "demo");
  assert.equal(latestBridge.telemetry.network_connected, true);
  assert.equal(latestBridge.telemetry.media.title, "Midnight City");
  assert.equal(env.createdSockets.length, 0);

  // Lock & Mute work in Demo Mode on initial mount
  await React.act(async () => {
    assert.equal(latestBridge.sendQuickLock(), true);
  });
  assert.ok(latestBridge.pendingConfirmation);
  assert.equal(latestBridge.pendingConfirmation.action, "lock");

  await React.act(async () => {
    assert.equal(latestBridge.sendSetMute(true), true);
  });
  assert.equal(latestBridge.telemetry.volume_pct, 0);

  await React.act(async () => {
    root.unmount();
  });

  // 2) Mount offline without ?demo=1, enter Demo Mode, fire stale WS close, then exit cleanly
  const env2 = setupBrowserEnv({ search: "" });
  latestBridge = null;
  const container2 = env2.fakeDocument.createElement("div");
  const root2 = createRoot(container2);

  await React.act(async () => {
    root2.render(React.createElement(Harness));
  });

  assert.equal(latestBridge.isDemoMode, false);
  assert.equal(latestBridge.connected, false);
  assert.equal(latestBridge.connectionMode, "offline");
  assert.equal(env2.createdSockets.length, 1);
  const oldSocket = env2.createdSockets[0];

  await React.act(async () => {
    latestBridge.setDemoMode(true);
  });

  assert.equal(oldSocket.closeCalls, 1);
  assert.equal(latestBridge.isDemoMode, true);
  assert.equal(latestBridge.isInteractive, true);
  assert.equal(latestBridge.connected, true);
  assert.equal(latestBridge.connectionMode, "demo");

  // Simulate async WebSocket close firing AFTER switching to Demo Mode
  await React.act(async () => {
    oldSocket.emitAsyncClose();
  });

  // Demo Mode stays connected & interactive with zero reconnect timers scheduled!
  assert.equal(latestBridge.isDemoMode, true);
  assert.equal(latestBridge.isInteractive, true);
  assert.equal(latestBridge.connected, true);
  assert.equal(latestBridge.connectionMode, "demo");
  assert.equal(latestBridge.stateReason, "Demo Bridge (?demo=1)");
  assert.equal(env2.createdSockets.length, 1);

  // Quick Actions Lock still works after stale WS close
  await React.act(async () => {
    assert.equal(latestBridge.sendQuickLock(), true);
  });
  assert.ok(latestBridge.pendingConfirmation);

  // Exiting Demo Mode stops mockBridge cleanly and opens a fresh WebSocket
  await React.act(async () => {
    latestBridge.setDemoMode(false);
  });
  assert.equal(latestBridge.isDemoMode, false);
  assert.equal(latestBridge.isInteractive, false);
  assert.equal(latestBridge.connectionMode, "offline");
  assert.equal(latestBridge.pendingConfirmation, null);
  assert.equal(env2.createdSockets.length, 2);

  await React.act(async () => {
    root2.unmount();
  });
});

test("HUD components render active Demo Mode controls without Bridge offline states", () => {
  setupBrowserEnv({ search: "?demo=1" });
  const inputRef = React.createRef();

  const headerHtml = renderToStaticMarkup(
    React.createElement(TopHeader, {
      connected: true,
      connectionMode: "demo",
      preset: "studio",
      onChangePreset: () => {},
      archiveOpen: false,
      onToggleArchive: () => {},
      isDemoMode: true,
      onToggleDemoMode: () => {},
      onOpenPalette: () => {},
    }),
  );
  assert.match(headerHtml, /Demo \/\/ 616/);
  assert.match(headerHtml, /Exit Demo/);

  const promptHtml = renderToStaticMarkup(
    React.createElement(PromptBar, {
      connected: true,
      isDemoMode: true,
      state: "IDLE",
      theme: "obsidian",
      voiceOutputEnabled: true,
      inputRef,
      onSubmitAsk: () => true,
      onStopTts: () => {},
      onListenOnce: () => true,
      onCancelListen: () => true,
      onToggleVoiceOutput: () => true,
    }),
  );
  assert.match(promptHtml, /placeholder="Ask VICTOR\.\.\."/);
  assert.doesNotMatch(promptHtml, /Try Demo Mode/);
  assert.doesNotMatch(promptHtml, /Bridge offline/);
  assert.doesNotMatch(promptHtml, /\sdisabled(?:=|\s|>)/);

  const normalHeaderHtml = renderToStaticMarkup(
    React.createElement(TopHeader, {
      connected: false,
      connectionMode: "offline",
      preset: "focus",
      onChangePreset: () => {},
      archiveOpen: false,
      onToggleArchive: () => {},
      isDemoMode: false,
      onToggleDemoMode: () => {},
      onOpenPalette: () => {},
    }),
  );
  assert.match(normalHeaderHtml, /Reconnecting/);
  assert.doesNotMatch(normalHeaderHtml, /Exit Demo/);
  assert.doesNotMatch(normalHeaderHtml, />Demo</);

  const normalOfflinePromptHtml = renderToStaticMarkup(
    React.createElement(PromptBar, {
      connected: false,
      isDemoMode: false,
      state: "IDLE",
      theme: "obsidian",
      voiceOutputEnabled: true,
      inputRef,
      onSubmitAsk: () => false,
      onStopTts: () => {},
      onListenOnce: () => false,
      onCancelListen: () => false,
      onToggleVoiceOutput: () => false,
    }),
  );
  assert.match(normalOfflinePromptHtml, /placeholder="Bridge offline\.\.\."/);
  assert.doesNotMatch(normalOfflinePromptHtml, /Try Demo Mode/);

  const normalPaletteHtml = renderToStaticMarkup(
    React.createElement(CommandPalette, {
      open: true,
      theme: "obsidian",
      preset: "focus",
      waveformMode: "matrix",
      isDemoMode: false,
      onClose: () => {},
      onRunPrompt: () => {},
      onQuickLock: () => {},
      onChangePreset: () => {},
      onToggleTheme: () => {},
      onToggleWaveformMode: () => {},
      onToggleDemoMode: () => {},
      onClearMemory: () => {},
      onOpenArchiveTab: () => {},
    }),
  );
  assert.doesNotMatch(normalPaletteHtml, /Demo Mode/);

  const collapsedBarcodeHtml = renderToStaticMarkup(
    React.createElement(HudBarcodeBadge, {
      theme: "obsidian",
      isDemoMode: false,
      collapsed: true,
    }),
  );
  assert.match(collapsedBarcodeHtml, /data-collapsed="true"/);
  assert.match(collapsedBarcodeHtml, /tabindex="-1"/);

  const mediaHtml = renderToStaticMarkup(
    React.createElement(MediaTile, {
      connected: true,
      theme: "obsidian",
      volumePct: 64,
      media: {
        active: true,
        title: "Midnight City",
        artist: "M83",
        playback_status: "playing",
        duration_sec: 243,
        source_app: "Spotify",
        thumbnail_b64: null,
      },
      onMediaControl: () => true,
      onSetVolume: () => {},
    }),
  );
  assert.match(mediaHtml, /Midnight City/);
  assert.match(mediaHtml, /role="slider"/);
  assert.match(mediaHtml, /led-vol-seg lit/);
  assert.match(mediaHtml, /64%/);
  assert.doesNotMatch(mediaHtml, /media-vinyl-disc/);
  assert.doesNotMatch(mediaHtml, /Bridge offline/);
  assert.doesNotMatch(mediaHtml, /<button[^>]*\sdisabled/);

  const digitalClockHtml = renderToStaticMarkup(
    React.createElement(DualClock, {
      use24h: true,
      theme: "obsidian",
      paused: false,
      onToggleFormat: () => {},
    }),
  );
  assert.match(digitalClockHtml, /clock-stage-fixed/);
  assert.match(digitalClockHtml, /dot-matrix-canvas/);
  assert.match(digitalClockHtml, /Clock/);
  assert.match(digitalClockHtml, /Calendar/);
  assert.doesNotMatch(digitalClockHtml, /nothing-dial-face/);
  assert.doesNotMatch(digitalClockHtml, /nothing-sec-cluster/);

  const calendarHtml = renderToStaticMarkup(
    React.createElement(DualClock, {
      use24h: false,
      theme: "obsidian",
      paused: true,
      initialMode: "calendar",
      connected: true,
      meetings: [
        {
          id: 7,
          date_iso: new Date().toISOString().slice(0, 10),
          time_str: "2:00 PM",
          title: "Stage 8E Sync",
          created_by: "user",
          created_at: new Date().toISOString(),
        },
      ],
      onToggleFormat: () => {},
      onAddMeeting: () => true,
      onDeleteMeeting: () => true,
    }),
  );
  assert.match(calendarHtml, /nothing-cal-grid/);
  assert.match(calendarHtml, /nothing-cal-dot/);
  assert.match(calendarHtml, /Stage 8E Sync/);

  const quickDockHtml = renderToStaticMarkup(
    React.createElement(QuickActionsDock, {
      connected: true,
      theme: "obsidian",
      isMuted: false,
      radialOpen: false,
      onToggleRadial: () => {},
      onCloseRadial: () => {},
      onToggleTheme: () => {},
      onToggleMute: () => {},
      onFocusCommand: () => {},
      onOpenApp: () => true,
      onQuickLock: () => true,
    }),
  );
  assert.match(quickDockHtml, /Lock/);
  assert.match(quickDockHtml, /Mute/);
  assert.doesNotMatch(quickDockHtml, /<button[^>]*\sdisabled/);
});

test("Stage 8F: FormattedMessage rejects svg+xml data URIs, allows raster data URIs, and SetupWizard reflects backend local_only", () => {
  setupBrowserEnv();

  // L12: SVG data URIs must NOT render <img> tags; PNG base64 raster data URIs DO render <img>
  const svgBlockedHtml = renderToStaticMarkup(
    React.createElement(FormattedMessage, {
      text: "![svg:Logo](data:image/svg+xml;utf8,%3Csvg%3E%3C/svg%3E)",
    }),
  );
  assert.doesNotMatch(svgBlockedHtml, /<img\b/i);

  const pngAllowedHtml = renderToStaticMarkup(
    React.createElement(FormattedMessage, {
      text: "![raster:Dot](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=)",
    }),
  );
  assert.match(pngAllowedHtml, /<img\b[^>]*src="data:image\/png;base64,/i);

  // H4: SetupWizard Section 3 badge renders live backend local_only state instead of hardcoded TRUE
  const cloudOnlyWizardHtml = renderToStaticMarkup(
    React.createElement(SetupWizard, {
      open: true,
      theme: "obsidian",
      connected: true,
      isDemoMode: false,
      setupStatus: {
        cloud_only: true,
        local_only: false,
        private_boundaries_local_only: true,
        ollama: { reachable: false, model_present: false, configured_model: "llama3.2:3b" },
        mail: { oauth_configured: false, messages: 0 },
        rag: { documents: 0 },
      },
      onRefreshStatus: () => {},
      onIndexRag: () => {},
      onClose: () => {},
    }),
  );
  assert.match(cloudOnlyWizardHtml, /LOCAL_ONLY=FALSE/);
  assert.doesNotMatch(cloudOnlyWizardHtml, /LOCAL_ONLY=TRUE/);

  const localOnlyWizardHtml = renderToStaticMarkup(
    React.createElement(SetupWizard, {
      open: true,
      theme: "obsidian",
      connected: true,
      isDemoMode: false,
      setupStatus: {
        cloud_only: false,
        local_only: true,
        private_boundaries_local_only: true,
        ollama: { reachable: true, model_present: true, configured_model: "llama3.2:3b" },
        mail: { oauth_configured: false, messages: 0 },
        rag: { documents: 5 },
      },
      onRefreshStatus: () => {},
      onIndexRag: () => {},
      onClose: () => {},
    }),
  );
  assert.match(localOnlyWizardHtml, /LOCAL_ONLY=TRUE/);
});

test("Stage 8G L14: useVictorBridge skips telemetry state updates while in standby", async () => {
  const env = setupBrowserEnv({ search: "" });
  let latestBridge = null;

  function Harness({ standby }) {
    latestBridge = useVictorBridge({ standby });
    return null;
  }

  const container = env.fakeDocument.createElement("div");
  const root = createRoot(container);

  await React.act(async () => {
    root.render(React.createElement(Harness, { standby: false }));
  });

  const sock = env.createdSockets[0];
  assert.ok(sock);

  const emitTelemetry = async (seq, cpuPct) => {
    await React.act(async () => {
      sock.emit("message", {
        data: JSON.stringify({
          type: "telemetry_updated",
          seq,
          timestamp: "2026-12-17T00:00:00Z",
          payload: { cpu_pct: cpuPct, ram_pct: 42 },
        }),
      });
    });
  };

  // While active (standby=false), telemetry updates flow into React state
  await emitTelemetry(1, 31.5);
  assert.equal(latestBridge.telemetry.cpu_pct, 31.5);
  assert.deepEqual(latestBridge.cpuHistory, [31.5]);

  // Enter standby: subsequent telemetry_updated events are skipped
  await React.act(async () => {
    root.render(React.createElement(Harness, { standby: true }));
  });
  await emitTelemetry(2, 88.2);
  assert.equal(latestBridge.telemetry.cpu_pct, 31.5);
  assert.deepEqual(latestBridge.cpuHistory, [31.5]);

  // Exit standby: telemetry updates apply again
  await React.act(async () => {
    root.render(React.createElement(Harness, { standby: false }));
  });
  await emitTelemetry(3, 24.0);
  assert.equal(latestBridge.telemetry.cpu_pct, 24.0);
  assert.deepEqual(latestBridge.cpuHistory, [31.5, 24.0]);

  await React.act(async () => {
    root.unmount();
  });
});
