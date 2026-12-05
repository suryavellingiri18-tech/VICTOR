import { FormEvent, useEffect, useState } from "react";
import { ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

const CITY_STORAGE_KEY = "victor.hud.weather_city";

interface WeatherReading {
  city: string;
  tempC: number;
  condition: string;
  windKmh: number;
}

function describeWmoCode(code: number): string {
  if (code === 0) return "Clear";
  if (code === 1 || code === 2) return "Partly Cloudy";
  if (code === 3) return "Overcast";
  if (code === 45 || code === 48) return "Fog";
  if (code >= 51 && code <= 57) return "Drizzle";
  if (code >= 61 && code <= 67) return "Rain";
  if (code >= 71 && code <= 77) return "Snow";
  if (code >= 80 && code <= 82) return "Showers";
  if (code >= 95) return "Thunderstorm";
  return "Unavailable";
}

export function WeatherTile({ theme }: { theme: ThemeMode }) {
  const [city, setCity] = useState<string>(() => {
    try {
      return window.localStorage.getItem(CITY_STORAGE_KEY) || "";
    } catch {
      return "";
    }
  });
  const [editing, setEditing] = useState(false);
  const [draftCity, setDraftCity] = useState(city);
  const [loading, setLoading] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [reading, setReading] = useState<WeatherReading | null>(null);

  useEffect(() => {
    if (!city.trim()) {
      setReading(null);
      setErrorText(null);
      setLoading(false);
      return;
    }

    const controller = new AbortController();
    let active = true;

    async function loadWeather() {
      setLoading(true);
      setErrorText(null);
      try {
        const geoRes = await fetch(
          `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(
            city.trim(),
          )}&count=1&language=en&format=json`,
          { signal: controller.signal },
        );
        if (!geoRes.ok) {
          throw new Error("Geocoding unavailable");
        }
        const geoData = (await geoRes.json()) as {
          results?: Array<{
            name: string;
            latitude: number;
            longitude: number;
          }>;
        };
        const match = geoData.results?.[0];
        if (!match) {
          throw new Error("City not found");
        }

        const wxRes = await fetch(
          `https://api.open-meteo.com/v1/forecast?latitude=${match.latitude}&longitude=${match.longitude}&current=temperature_2m,weather_code,wind_speed_10m`,
          { signal: controller.signal },
        );
        if (!wxRes.ok) {
          throw new Error("Weather unavailable");
        }
        const wxData = (await wxRes.json()) as {
          current?: {
            temperature_2m?: number;
            weather_code?: number;
            wind_speed_10m?: number;
          };
        };
        const cur = wxData.current;
        if (
          !cur ||
          typeof cur.temperature_2m !== "number" ||
          typeof cur.weather_code !== "number"
        ) {
          throw new Error("Weather unavailable");
        }
        if (!active) return;
        setReading({
          city: match.name,
          tempC: Math.round(cur.temperature_2m),
          condition: describeWmoCode(cur.weather_code),
          windKmh: Math.round(
            typeof cur.wind_speed_10m === "number" ? cur.wind_speed_10m : 0,
          ),
        });
      } catch (err) {
        if (!active || (err instanceof DOMException && err.name === "AbortError")) {
          return;
        }
        setReading(null);
        setErrorText(
          err instanceof Error && err.message === "City not found"
            ? "City not found"
            : "Weather unavailable",
        );
      } finally {
        if (active) setLoading(false);
      }
    }

    void loadWeather();
    const timer = window.setInterval(() => {
      void loadWeather();
    }, 15 * 60 * 1000);

    return () => {
      active = false;
      controller.abort();
      window.clearInterval(timer);
    };
  }, [city]);

  const handleSave = (e: FormEvent) => {
    e.preventDefault();
    const cleaned = draftCity.trim();
    if (!cleaned) return;
    try {
      window.localStorage.setItem(CITY_STORAGE_KEY, cleaned);
    } catch {
      // ignore storage errors
    }
    setCity(cleaned);
    setEditing(false);
  };

  const handleClear = () => {
    try {
      window.localStorage.removeItem(CITY_STORAGE_KEY);
    } catch {
      // ignore
    }
    setDraftCity("");
    setCity("");
    setReading(null);
    setErrorText(null);
    setEditing(false);
  };

  return (
    <VictorGlass
      theme={theme}
      variant="bento"
      as="section"
      className="bento-card weather-tile"
      ariaLabel="Weather"
    >
      <div className="tile-head-row">
        <span className="tile-kicker">Weather</span>
        <button
          type="button"
          className="micro-action-btn specular-rim"
          onClick={() => {
            setDraftCity(city);
            setEditing((v) => !v);
          }}
        >
          {editing ? "Cancel" : city ? "Edit" : "Set city"}
        </button>
      </div>

      <div className="weather-body">
        {editing ? (
          <form className="weather-config-form" onSubmit={handleSave}>
            <input
              type="text"
              className="weather-city-input"
              value={draftCity}
              onChange={(e) => setDraftCity(e.target.value)}
              placeholder="City name"
              aria-label="Weather city"
              autoFocus
            />
            <div className="weather-form-actions">
              <button
                type="submit"
                className="micro-action-btn primary specular-rim"
                disabled={draftCity.trim() === ""}
              >
                Save
              </button>
              {city && (
                <button
                  type="button"
                  className="micro-action-btn specular-rim"
                  onClick={handleClear}
                >
                  Clear
                </button>
              )}
            </div>
          </form>
        ) : !city ? (
          <div className="weather-unconfigured">
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              aria-hidden="true"
            >
              <path d="M6.5 18h10a4.5 4.5 0 0 0 .5-8.97A5.5 5.5 0 0 0 6.3 7.7 4 4 0 0 0 6.5 18Z" />
            </svg>
            <div>
              <div className="weather-primary-label">Unconfigured</div>
            </div>
          </div>
        ) : loading && !reading ? (
          <div className="weather-unconfigured" aria-busy="true">
            <span className="pending-dot" aria-hidden="true" />
            <div>
              <div className="weather-primary-label">{city}</div>
              <div className="compact-sub">Checking weather</div>
            </div>
          </div>
        ) : errorText || !reading ? (
          <div className="weather-unconfigured">
            <div>
              <div className="weather-primary-label">Weather unavailable</div>
              <div className="compact-sub">
                {city} · {errorText || "Unavailable"}
              </div>
            </div>
          </div>
        ) : (
          <div className="weather-live-row">
            <div className="weather-temp mono">{reading.tempC}°</div>
            <div className="compact-sub weather-meta-line">
              {reading.city} · {reading.condition} ·{" "}
              <span className="mono">{reading.windKmh}</span> km/h
            </div>
          </div>
        )}
      </div>
    </VictorGlass>
  );
}
