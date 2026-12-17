import { FormEvent, memo, useEffect, useState } from "react";
import { SetupStatusSnapshot, ThemeMode } from "../types/events";

export const SETUP_STORAGE_KEY = "victor.hud.setup_complete";
const WEATHER_CITY_STORAGE_KEY = "victor.hud.weather_city";

interface SetupWizardProps {
  open: boolean;
  theme: ThemeMode;
  connected: boolean;
  isDemoMode: boolean;
  setupStatus: SetupStatusSnapshot | null;
  onRefreshStatus: () => void;
  onIndexRag: () => void;
  onClose: (markComplete: boolean) => void;
}

export const SetupWizard = memo(function SetupWizard({
  open,
  theme,
  connected,
  isDemoMode,
  setupStatus,
  onRefreshStatus,
  onIndexRag,
  onClose,
}: SetupWizardProps) {
  const [cityInput, setCityInput] = useState("");
  const [indexingTriggered, setIndexingTriggered] = useState(false);

  useEffect(() => {
    if (!open) {
      setIndexingTriggered(false);
      return;
    }
    try {
      setCityInput(window.localStorage.getItem(WEATHER_CITY_STORAGE_KEY) || "");
    } catch {
      setCityInput("");
    }
    if (connected) {
      onRefreshStatus();
    }
  }, [open, connected, onRefreshStatus]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const saveWeatherCity = (rawCity: string) => {
    const clean = rawCity.trim();
    try {
      if (clean) {
        window.localStorage.setItem(WEATHER_CITY_STORAGE_KEY, clean);
      } else {
        window.localStorage.removeItem(WEATHER_CITY_STORAGE_KEY);
      }
    } catch {
      // ignore storage errors
    }
    window.dispatchEvent(new CustomEvent("victor:weather-city-updated", { detail: { city: clean } }));
  };

  const handleFinish = (e: FormEvent) => {
    e.preventDefault();
    saveWeatherCity(cityInput);
    onClose(true);
  };

  const handleTriggerIndex = () => {
    setIndexingTriggered(true);
    onIndexRag();
  };

  const cookbook = setupStatus?.cookbook;
  const ollama = setupStatus?.ollama;
  const fitStatus = cookbook?.fit_status ?? "unknown";
  const fitTone =
    fitStatus === "fit" ? "good" : fitStatus === "tight" ? "warn" : fitStatus === "spill_risk" ? "danger" : "neutral";

  return (
    <div
      className="command-palette-backdrop"
      data-theme={theme}
      role="dialog"
      aria-modal="true"
      aria-label="VICTOR First-Run Setup Wizard"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose(false);
      }}
    >
      <form className="setup-wizard-modal" onSubmit={handleFinish}>
        <div className="setup-wizard-head">
          <div>
            <div className="tile-kicker">STAGE 8C · WORKSTATION SETUP</div>
            <h2 className="setup-wizard-title">VICTOR Quick Calibration</h2>
          </div>
          <button
            type="button"
            className="micro-action-btn specular-rim"
            onClick={() => onClose(true)}
            title="Skip setup for now"
          >
            Skip
          </button>
        </div>

        <div className="setup-wizard-sections">
          <section className="setup-section">
            <div className="setup-section-row">
              <span className="setup-section-title">1. Local Inference &amp; VRAM Cookbook</span>
              <span className={`setup-badge tone-${fitTone}`}>
                {setupStatus?.cloud_only
                  ? "CLOUD-ONLY TRYOUT"
                  : ollama?.reachable
                    ? `OLLAMA ONLINE · ${fitStatus.toUpperCase()}`
                    : isDemoMode
                      ? "DEMO BRIDGE"
                      : connected
                        ? "OLLAMA OFFLINE"
                        : "BRIDGE OFFLINE"}
              </span>
            </div>
            <p className="setup-section-copy">
              {cookbook?.reason ||
                "Start Ollama locally (keep_alive pinned at 30m) or pass --cloud-only / -CloudOnly for zero-GPU mode."}
            </p>
            <div className="setup-meta-row">
              <span>Model: <strong className="mono">{ollama?.configured_model || "llama3.2:3b"}</strong></span>
              <span>keep_alive: <strong className="mono">{ollama?.keep_alive || "30m"}</strong></span>
              {typeof cookbook?.vram_total_gb === "number" && (
                <span>GPU VRAM: <strong className="mono">{cookbook.vram_total_gb} GB</strong></span>
              )}
            </div>
            {cookbook?.recommended_models && cookbook.recommended_models.length > 0 && (
              <div className="setup-chip-row">
                {cookbook.recommended_models.slice(0, 4).map((m) => (
                  <span key={m.name} className="setup-chip" title={m.note}>
                    {m.name} ({m.est_vram_gb} GB)
                  </span>
                ))}
              </div>
            )}
          </section>

          <section className="setup-section">
            <div className="setup-section-row">
              <label htmlFor="setup-weather-city" className="setup-section-title">
                2. Weather Telemetry City (Optional)
              </label>
              <span className="setup-badge tone-neutral">OPEN-METEO</span>
            </div>
            <input
              id="setup-weather-city"
              type="text"
              className="setup-input"
              placeholder="e.g. Coimbatore, Chennai, London (leave blank to skip)"
              value={cityInput}
              onChange={(e) => setCityInput(e.target.value)}
            />
          </section>

          <section className="setup-section">
            <div className="setup-section-row">
              <span className="setup-section-title">3. Privacy Boundaries (Mail &amp; Local RAG)</span>
              <span
                className={`setup-badge ${
                  setupStatus?.local_only === true
                    ? "tone-good"
                    : setupStatus?.local_only === false
                      ? "tone-warn"
                      : "tone-neutral"
                }`}
              >
                {setupStatus?.local_only === true
                  ? "LOCAL_ONLY=TRUE"
                  : setupStatus?.local_only === false
                    ? "LOCAL_ONLY=FALSE"
                    : "LOCAL_ONLY=PENDING"}
              </span>
            </div>
            <div className="setup-meta-row">
              <span>
                Gmail Read-Only OAuth:{" "}
                <strong className="mono">
                  {setupStatus?.mail?.oauth_configured ? "CONFIGURED" : "UNCONFIGURED"}
                </strong>
              </span>
              <span>
                RAG Docs: <strong className="mono">{setupStatus?.rag?.documents ?? 0}</strong>
              </span>
            </div>
            <div className="setup-actions-inline">
              <button
                type="button"
                className="quick-pill specular-rim"
                disabled={!connected || indexingTriggered}
                onClick={handleTriggerIndex}
              >
                {indexingTriggered ? "Indexing requested..." : "Index Local Docs (--index-rag)"}
              </button>
              <button
                type="button"
                className="quick-pill specular-rim"
                disabled={!connected}
                onClick={onRefreshStatus}
              >
                Refresh Checks
              </button>
            </div>
          </section>
        </div>

        <div className="setup-wizard-footer">
          <span className="setup-footnote">Press Ctrl+Space anytime to summon or standby (~0% GPU).</span>
          <div className="setup-footer-btns">
            <button
              type="button"
              className="quick-pill specular-rim"
              onClick={() => onClose(false)}
            >
              Later
            </button>
            <button type="submit" className="quick-pill danger specular-rim accent-spark">
              Save &amp; Enter HUD
            </button>
          </div>
        </div>
      </form>
    </div>
  );
});
