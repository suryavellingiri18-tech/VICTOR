export interface TauriWsBootstrap {
  wsPort: number;
  wsToken: string;
  cloudOnly: boolean;
}

export interface ActivityUpdatePayload {
  state: string;
  reason: string;
}

interface TauriGlobalApi {
  core?: {
    invoke: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
  };
  event?: {
    listen: <T = unknown>(
      eventName: string,
      handler: (event: { payload: T }) => void,
    ) => Promise<() => void>;
  };
}

interface TauriInternalsApi {
  invoke?: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
}

function getWindowAny(): Record<string, unknown> | undefined {
  return typeof window !== "undefined" ? (window as unknown as Record<string, unknown>) : undefined;
}

export function isTauriRuntime(): boolean {
  const w = getWindowAny();
  if (!w) return false;
  return Boolean(w.__TAURI_INTERNALS__ || w.__TAURI__);
}

async function invokeTauri<T = unknown>(
  cmd: string,
  args?: Record<string, unknown>,
): Promise<T | null> {
  const w = getWindowAny();
  if (!w) return null;
  const globalApi = w.__TAURI__ as TauriGlobalApi | undefined;
  const internals = w.__TAURI_INTERNALS__ as TauriInternalsApi | undefined;
  const fn = globalApi?.core?.invoke ?? internals?.invoke;
  if (typeof fn !== "function") return null;
  try {
    return await fn<T>(cmd, args);
  } catch {
    return null;
  }
}

export async function getWsBootstrap(): Promise<TauriWsBootstrap | null> {
  return invokeTauri<TauriWsBootstrap>("get_ws_bootstrap");
}

export async function setStandbyMode(standby: boolean, focusPrompt = false): Promise<void> {
  await invokeTauri("set_standby_mode", { standby, focusPrompt });
}

export async function syncActivityStrip(
  state: string,
  reason: string,
  standby: boolean,
): Promise<void> {
  await invokeTauri("sync_activity_strip", { state, reason, standby });
}

export async function setActivityStripCancelRect(rect: {
  x: number;
  y: number;
  width: number;
  height: number;
}): Promise<void> {
  await invokeTauri("set_activity_strip_cancel_rect", rect);
}

export async function triggerActivityCancel(): Promise<void> {
  await invokeTauri("trigger_activity_cancel");
}

export async function listenTauriEvent<T = unknown>(
  eventName: string,
  handler: (payload: T) => void,
): Promise<() => void> {
  const w = getWindowAny();
  if (!w) return () => {};
  const globalApi = w.__TAURI__ as TauriGlobalApi | undefined;
  const listenFn = globalApi?.event?.listen;
  if (typeof listenFn !== "function") {
    return () => {};
  }
  try {
    return await listenFn<T>(eventName, (ev) => {
      handler(ev.payload);
    });
  } catch {
    return () => {};
  }
}
