import { TelemetrySnapshot, ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

function formatRemaining(seconds: number | null): string | null {
  if (seconds === null || seconds < 0) return null;
  const hrs = Math.floor(seconds / 3600);
  const mins = Math.floor((seconds % 3600) / 60);
  if (hrs > 0) return `${hrs}h ${mins}m`;
  return `${mins}m`;
}

export function BatteryTile({
  telemetry,
  theme,
}: {
  telemetry: TelemetrySnapshot;
  theme: ThemeMode;
}) {
  const hasBattery = telemetry.has_battery === true && telemetry.battery_pct !== null;
  const pct = hasBattery ? Math.max(0, Math.min(100, telemetry.battery_pct!)) : null;
  const critical = pct !== null && pct <= 15 && telemetry.battery_charging !== true;

  let statusText = "Pending";
  if (telemetry.has_battery === false) {
    statusText = "AC · No battery";
  } else if (hasBattery) {
    const parts: string[] = [];
    if (telemetry.battery_charging) parts.push("Charging");
    else if (telemetry.battery_plugged_in) parts.push("Plugged");
    else parts.push("Battery");
    const rem = formatRemaining(telemetry.battery_seconds_remaining);
    if (rem) parts.push(rem);
    statusText = parts.join(" · ");
  }

  return (
    <VictorGlass theme={theme} variant="bento" as="section" className="tile compact-tile" ariaLabel="Battery status">
      <div className="battery-split">
        <div className="battery-info">
          <div className="battery-headline mono" style={critical ? { color: "#E11D48" } : undefined}>
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
            </svg>
            <span>{pct === null ? "--" : `${pct}%`}</span>
          </div>
          <div className="compact-sub">{statusText}</div>
        </div>

        <div className="micro-gauge-wrap">
          <div className="micro-gauge-track">
            <div
              className={`micro-gauge-fill ${critical ? "critical" : ""}`}
              style={{ width: `${pct ?? 0}%` }}
            />
          </div>
          <div className="micro-gauge-ticks mono">
            <span>0</span>
            <span>50</span>
            <span>100</span>
          </div>
        </div>
      </div>
    </VictorGlass>
  );
}

export function ConnectivityTile({
  telemetry,
  theme,
}: {
  telemetry: TelemetrySnapshot;
  theme: ThemeMode;
}) {
  const netType = telemetry.network_type || "--";
  const online = telemetry.network_connected;
  const dotClass = online === null ? "offline" : online ? "online" : "error";

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="tile compact-tile connectivity-tile"
      ariaLabel="Network connectivity"
    >
      <div className="conn-left">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
          {netType === "Ethernet" ? (
            <>
              <rect x="4" y="4" width="16" height="12" rx="2" />
              <path d="M9 16v4M15 16v4M7 20h10" />
            </>
          ) : (
            <>
              <path d="M2 8.82a15 15 0 0 1 20 0" strokeOpacity={online ? 1 : 0.35} />
              <path d="M5.5 12.5a10 10 0 0 1 13 0" strokeOpacity={online ? 1 : 0.35} />
              <path d="M9 16.2a5 5 0 0 1 6 0" strokeOpacity={online ? 1 : 0.35} />
              <circle cx="12" cy="19.5" r="1.1" fill="currentColor" />
            </>
          )}
        </svg>
        <div>
          <div className="conn-title">{netType === "Offline" ? "Offline" : netType}</div>
          <div className="compact-sub">
            {online === null ? "Checking" : online ? "Connected" : "No network"}
          </div>
        </div>
      </div>
      <span className={`status-dot ${dotClass}`} />
    </VictorGlass>
  );
}

function Sparkline({
  values,
  stroke,
}: {
  values: number[];
  stroke: string;
}) {
  if (values.length < 2) {
    return (
      <svg className="sparkline-svg" viewBox="0 0 88 28" aria-hidden="true">
        <line x1="0" y1="24" x2="88" y2="24" stroke="currentColor" strokeOpacity="0.14" strokeWidth="1" />
      </svg>
    );
  }
  const pts = values
    .map((v, idx) => {
      const x = (idx / Math.max(1, values.length - 1)) * 88;
      const y = 26 - (Math.max(0, Math.min(100, v)) / 100) * 22;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg className="sparkline-svg" viewBox="0 0 88 28" aria-hidden="true">
      <polyline fill="none" stroke={stroke} strokeOpacity="0.9" strokeWidth="1.25" points={pts} />
    </svg>
  );
}

interface SystemTelemetryTileProps {
  telemetry: TelemetrySnapshot;
  theme: ThemeMode;
  cpuHistory: number[];
  ramHistory: number[];
  gpuHistory: number[];
}

export function SystemTelemetryTile({
  telemetry,
  theme,
  cpuHistory,
  ramHistory,
  gpuHistory,
}: SystemTelemetryTileProps) {
  const ramSub =
    telemetry.ram_used_gb !== null && telemetry.ram_total_gb !== null
      ? `${telemetry.ram_used_gb.toFixed(1)}/${telemetry.ram_total_gb.toFixed(0)} GB`
      : "System";

  const gpuSub =
    telemetry.vram_used_mb !== null && telemetry.vram_total_mb !== null
      ? `${Math.round(telemetry.vram_used_mb)}/${Math.round(telemetry.vram_total_mb)} MB`
      : telemetry.gpu_pct === null
        ? "Unavailable"
        : "";

  const cpuHigh = telemetry.cpu_pct !== null && telemetry.cpu_pct >= 85;
  const ramHigh = telemetry.ram_pct !== null && telemetry.ram_pct >= 85;
  const gpuHigh = telemetry.gpu_pct !== null && telemetry.gpu_pct >= 85;

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="tile unified-telemetry"
      ariaLabel="System telemetry"
    >
      <div className="telemetry-col">
        <div>
          <div className="tel-head">CPU</div>
          <div className="tel-val mono" style={cpuHigh ? { color: "#E11D48" } : undefined}>
            {telemetry.cpu_pct === null ? "--" : `${telemetry.cpu_pct.toFixed(0)}%`}
          </div>
          <div className="tel-sub">{cpuHigh ? "High load" : ""}</div>
        </div>
        <Sparkline values={cpuHistory} stroke={cpuHigh ? "#E11D48" : "var(--spark-cpu)"} />
      </div>

      <div className="telemetry-col bordered">
        <div>
          <div className="tel-head">RAM</div>
          <div className="tel-val mono" style={ramHigh ? { color: "#E11D48" } : undefined}>
            {telemetry.ram_pct === null ? "--" : `${telemetry.ram_pct.toFixed(0)}%`}
          </div>
          <div className="tel-sub mono">{ramSub}</div>
        </div>
        <Sparkline values={ramHistory} stroke={ramHigh ? "#E11D48" : "var(--text-secondary)"} />
      </div>

      <div className="telemetry-col bordered">
        <div>
          <div className="tel-head">GPU</div>
          <div className="tel-val mono" style={gpuHigh ? { color: "#E11D48" } : undefined}>
            {telemetry.gpu_pct === null ? "--" : `${telemetry.gpu_pct.toFixed(0)}%`}
          </div>
          <div className="tel-sub mono">{gpuSub}</div>
        </div>
        <Sparkline values={gpuHistory} stroke={gpuHigh ? "#E11D48" : "var(--text-muted)"} />
      </div>
    </VictorGlass>
  );
}
