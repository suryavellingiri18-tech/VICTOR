import { FormEvent, useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";
import { VictorGlass } from "./VictorGlass";

const CITY_STORAGE_KEY = "victor.hud.weather_city";

interface HourlyPoint {
  timeLabel: string;
  tempC: number;
}

interface WeatherReading {
  city: string;
  tempC: number;
  condition: string;
  weatherCode: number;
  isDay: boolean;
  windKmh: number;
  hourly: HourlyPoint[];
}

type WeatherGlyphKind =
  | "clear_day"
  | "clear_night"
  | "partly_day"
  | "partly_night"
  | "cloudy"
  | "fog"
  | "rain"
  | "snow"
  | "thunder"
  | "wind";

type DotTone = "primary" | "accent";

const TEMP_FONT_5X7: Record<string, readonly number[]> = {
  "0": [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
  "1": [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
  "2": [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
  "3": [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
  "4": [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
  "5": [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
  "6": [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
  "7": [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
  "8": [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
  "9": [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
  "-": [0b00000, 0b00000, 0b00000, 0b11110, 0b00000, 0b00000, 0b00000],
  "°": [0b01100, 0b10010, 0b10010, 0b01100, 0b00000, 0b00000, 0b00000],
};

function classifyWeather(code: number, isDay: boolean, windKmh: number): WeatherGlyphKind {
  if (code >= 95) return "thunder";
  if ((code >= 71 && code <= 77) || code === 85 || code === 86) return "snow";
  if ((code >= 51 && code <= 67) || (code >= 80 && code <= 82)) return "rain";
  if (code === 45 || code === 48) return "fog";
  if (windKmh >= 25 && code <= 3) return "wind";
  if (code === 2) return isDay ? "partly_day" : "partly_night";
  if (code === 0 || code === 1) return isDay ? "clear_day" : "clear_night";
  return "cloudy";
}

function describeWmoCode(code: number): string {
  if (code === 0 || code === 1) return "Clear";
  if (code === 2) return "Partly Cloudy";
  if (code === 3) return "Overcast";
  if (code === 45 || code === 48) return "Fog";
  if (code >= 51 && code <= 57) return "Drizzle";
  if (code >= 61 && code <= 67) return "Rain";
  if (code >= 71 && code <= 77) return "Snow";
  if (code >= 80 && code <= 82) return "Showers";
  if (code === 85 || code === 86) return "Snow Showers";
  if (code >= 95) return "Thunderstorm";
  return "Unavailable";
}

const CLOUD_OUTLINE_ROWS = [
  "......####......",
  ".....#....#.....",
  "....#......##...",
  "..##.........#..",
  ".#............#.",
  ".#............#.",
  "..############..",
] as const;

function insideCloudBounds(gx: number, gy: number, xOff: number, yOff: number): boolean {
  const rowIdx = gy - yOff;
  if (rowIdx < 0 || rowIdx >= CLOUD_OUTLINE_ROWS.length) return false;
  const row = CLOUD_OUTLINE_ROWS[rowIdx];
  const first = row.indexOf("#");
  const last = row.lastIndexOf("#");
  if (first < 0 || last < 0) return false;
  const col = gx - xOff;
  return col >= first && col <= last;
}

function buildWeatherDotMap(kind: WeatherGlyphKind): Map<string, DotTone> {
  const cols = 20;
  const rows = 18;
  const dots = new Map<string, DotTone>();
  const put = (x: number, y: number, tone: DotTone = "primary") => {
    const ix = Math.round(x);
    const iy = Math.round(y);
    if (ix < 0 || ix >= cols || iy < 0 || iy >= rows) return;
    dots.set(`${ix},${iy}`, tone);
  };

  const drawCloud = (xOff: number, yOff: number) => {
    for (let r = 0; r < CLOUD_OUTLINE_ROWS.length; r += 1) {
      const line = CLOUD_OUTLINE_ROWS[r];
      for (let c = 0; c < line.length; c += 1) {
        if (line[c] === "#") put(xOff + c, yOff + r);
      }
    }
  };

  if (kind === "clear_day") {
    const sunRing: ReadonlyArray<readonly [number, number]> = [
      [9, 5], [10, 5], [11, 5],
      [7, 6], [8, 6], [12, 6], [13, 6],
      [6, 7], [14, 7],
      [6, 8], [14, 8],
      [6, 9], [14, 9],
      [6, 10], [14, 10],
      [7, 11], [8, 11], [12, 11], [13, 11],
      [9, 12], [10, 12], [11, 12],
    ];
    sunRing.forEach(([x, y]) => put(x, y));
    // 8 crisp 3-dot radial rays
    for (const d of [6, 7, 8]) {
      put(10, 9 - d);
      put(10, 9 + d);
      put(10 - d, 9);
      put(10 + d, 9);
    }
    for (const d of [4, 5, 6]) {
      put(10 - d, 9 - d);
      put(10 + d, 9 - d);
      put(10 - d, 9 + d);
      put(10 + d, 9 + d);
    }
  } else if (kind === "clear_night") {
    for (let y = 2; y <= 15; y += 1) {
      for (let x = 2; x <= 14; x += 1) {
        const dOuter = Math.hypot(x - 9, y - 9);
        const dCut = Math.hypot(x - 12.1, y - 7.1);
        if (dOuter <= 5.5 && dCut >= 4.4) {
          put(x, y);
        }
      }
    }
    put(15, 4, "accent");
    put(17, 9);
    put(14, 14);
  } else if (kind === "partly_day") {
    const cloudX = 1;
    const cloudY = 7;
    const sunSpots: ReadonlyArray<readonly [number, number]> = [
      [13, 3], [14, 3], [15, 3],
      [12, 4], [16, 4],
      [11, 5], [17, 5],
      [11, 6], [17, 6],
      [12, 7], [16, 7],
      [14, 1], [14, 0],
      [18, 5], [19, 5],
      [17, 2], [18, 1],
      [11, 2], [10, 1],
    ];
    for (const [sx, sy] of sunSpots) {
      if (!insideCloudBounds(sx, sy, cloudX, cloudY)) {
        put(sx, sy);
      }
    }
    drawCloud(cloudX, cloudY);
  } else if (kind === "partly_night") {
    const cloudX = 1;
    const cloudY = 7;
    for (let y = 1; y <= 10; y += 1) {
      for (let x = 10; x <= 18; x += 1) {
        const dOuter = Math.hypot(x - 14.2, y - 5.2);
        const dCut = Math.hypot(x - 16.5, y - 4.1);
        if (dOuter <= 3.9 && dCut >= 3.0 && !insideCloudBounds(x, y, cloudX, cloudY)) {
          put(x, y);
        }
      }
    }
    put(18, 2, "accent");
    drawCloud(cloudX, cloudY);
  } else if (kind === "cloudy") {
    drawCloud(2, 5);
  } else if (kind === "fog") {
    const wave1 = [2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16];
    wave1.forEach((x) => put(x, x % 5 < 2 ? 3 : 4));
    [3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17].forEach((x) => put(x, 7));
    [2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15].forEach((x) => put(x, x % 6 < 3 ? 10 : 11));
    [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16].forEach((x) => put(x, 14));
  } else if (kind === "rain") {
    drawCloud(2, 2);
    const drops: ReadonlyArray<readonly [number, number]> = [
      [6, 10], [5, 11], [4, 12],
      [10, 10], [9, 11], [8, 12],
      [14, 10], [13, 11], [12, 12],
      [7, 14], [6, 15],
      [12, 14], [11, 15],
    ];
    drops.forEach(([x, y]) => put(x, y));
  } else if (kind === "snow") {
    drawCloud(2, 2);
    const centers: ReadonlyArray<readonly [number, number]> = [
      [6, 12],
      [14, 12],
      [10, 15],
    ];
    for (const [cx, cy] of centers) {
      put(cx, cy);
      put(cx - 1, cy);
      put(cx + 1, cy);
      put(cx, cy - 1);
      put(cx, cy + 1);
    }
  } else if (kind === "thunder") {
    drawCloud(2, 2);
    const bolt: ReadonlyArray<readonly [number, number]> = [
      [11, 9],
      [10, 10],
      [9, 11], [10, 11], [11, 11], [12, 11],
      [11, 12],
      [10, 13],
      [9, 14],
    ];
    bolt.forEach(([x, y]) => put(x, y, "accent"));
    const stormDrops: ReadonlyArray<readonly [number, number]> = [
      [5, 11], [4, 12],
      [15, 11], [14, 12],
    ];
    stormDrops.forEach(([x, y]) => put(x, y));
  } else if (kind === "wind") {
    for (let x = 2; x <= 10; x += 1) put(x, 5);
    [
      [11, 4], [11, 3], [10, 2], [9, 2], [9, 3],
    ].forEach(([x, y]) => put(x, y));

    for (let x = 3; x <= 15; x += 1) put(x, 9);
    [
      [16, 8], [16, 7], [15, 6], [14, 6], [14, 7],
    ].forEach(([x, y]) => put(x, y));

    for (let x = 4; x <= 12; x += 1) put(x, 13);
    [
      [13, 14], [13, 15], [12, 16], [11, 16], [11, 15],
    ].forEach(([x, y]) => put(x, y));
  }

  return dots;
}

function DotMatrixWeatherIcon({
  weatherCode,
  isDay,
  windKmh,
  theme,
}: {
  weatherCode: number;
  isDay: boolean;
  windKmh: number;
  theme: ThemeMode;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const kind = classifyWeather(weatherCode, isDay, windKmh);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cols = 20;
    const rows = 18;
    const dpr = Math.max(1, Math.round(window.devicePixelRatio || 1));
    const stepDev = Math.max(3, Math.round(3.0 * dpr));
    const cssW = (cols * stepDev) / dpr;
    const cssH = (rows * stepDev) / dpr;

    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = cols * stepDev;
    canvas.height = rows * stepDev;

    const dotR = Math.max(1, (stepDev * 0.36));
    const primaryInk = theme === "obsidian" ? "#F4F4F6" : "#111215";
    const accentInk = "#E3293F";
    const dots = buildWeatherDotMap(kind);

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (const [key, tone] of dots.entries()) {
      const [xs, ys] = key.split(",");
      const x = Number(xs);
      const y = Number(ys);
      ctx.beginPath();
      ctx.arc(x * stepDev + stepDev * 0.5, y * stepDev + stepDev * 0.5, dotR, 0, Math.PI * 2);
      ctx.fillStyle = tone === "accent" ? accentInk : primaryInk;
      ctx.fill();
    }
  }, [kind, theme]);

  return (
    <canvas
      ref={canvasRef}
      className="weather-dot-icon-canvas"
      aria-label={describeWmoCode(weatherCode)}
    />
  );
}

function DotMatrixTempCanvas({
  tempText,
  theme,
}: {
  tempText: string;
  theme: ThemeMode;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const chars = tempText.split("");
    const charWidths = chars.map((ch) => (ch === "°" ? 4 : 5));
    const totalCols = Math.max(
      10,
      charWidths.reduce((acc, w) => acc + w, 0) + Math.max(0, chars.length - 1),
    );
    const totalRows = 7;

    const dpr = Math.max(1, Math.round(window.devicePixelRatio || 1));
    const stepDev = Math.max(3, Math.round(3.6 * dpr));
    const cssW = (totalCols * stepDev) / dpr;
    const cssH = (totalRows * stepDev) / dpr;
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = totalCols * stepDev;
    canvas.height = totalRows * stepDev;

    const dotSize = Math.max(2, Math.floor(stepDev * 0.7));
    const offsetDev = Math.floor((stepDev - dotSize) / 2);
    const fillCol = theme === "obsidian" ? "#F4F4F6" : "#111215";

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = fillCol;

    let cursorCol = 0;
    for (let ci = 0; ci < chars.length; ci += 1) {
      const ch = chars[ci];
      const bitmap = TEMP_FONT_5X7[ch];
      const wCols = charWidths[ci];
      if (bitmap) {
        for (let r = 0; r < totalRows; r += 1) {
          const rowBits = bitmap[r];
          for (let col = 0; col < wCols; col += 1) {
            const bitIndex = 4 - col;
            if (((rowBits >> bitIndex) & 1) === 0) continue;
            ctx.fillRect(
              (cursorCol + col) * stepDev + offsetDev,
              r * stepDev + offsetDev,
              dotSize,
              dotSize,
            );
          }
        }
      }
      cursorCol += wCols + 1;
    }
  }, [tempText, theme]);

  return (
    <canvas
      ref={canvasRef}
      className="weather-dot-temp-canvas"
      aria-label={`Temperature ${tempText}`}
    />
  );
}

function DottedHourlyTrendCanvas({
  points,
  theme,
}: {
  points: HourlyPoint[];
  theme: ThemeMode;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || points.length < 2) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rect = canvas.getBoundingClientRect();
    const w = Math.max(180, Math.round(rect.width) || 240);
    const h = 24;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const temps = points.map((p) => p.tempC);
    const minT = Math.min(...temps);
    const maxT = Math.max(...temps);
    const span = Math.max(2, maxT - minT);

    const padX = 16;
    const coords = points.map((p, idx) => {
      const x = padX + (idx / Math.max(1, points.length - 1)) * (w - padX * 2);
      const norm = (p.tempC - minT) / span;
      const y = 18 - norm * 12;
      return { x, y };
    });

    const dotInk = theme === "obsidian" ? "243, 244, 246" : "22, 24, 29";

    // Draw crisp dotted curve interpolating adjacent real points
    for (let i = 0; i < coords.length - 1; i += 1) {
      const p0 = coords[i];
      const p1 = coords[i + 1];
      const steps = 9;
      for (let s = 1; s < steps; s += 1) {
        const t = s / steps;
        const smoothT = t * t * (3 - 2 * t);
        const x = p0.x + (p1.x - p0.x) * t;
        const y = p0.y + (p1.y - p0.y) * smoothT;
        ctx.beginPath();
        ctx.arc(x, y, 1.0, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${dotInk}, 0.42)`;
        ctx.fill();
      }
    }

    // Draw crisp key data markers (current start node accented in Signal Crimson)
    for (let i = 0; i < coords.length; i += 1) {
      const pt = coords[i];
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, i === 0 ? 2.6 : 2.1, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? "#E3293F" : `rgba(${dotInk}, 0.9)`;
      ctx.fill();
    }
  }, [points, theme]);

  return <canvas ref={canvasRef} className="weather-trend-canvas" aria-hidden="true" />;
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
    const onCityUpdated = (ev: Event) => {
      const detail = (ev as CustomEvent<{ city?: string }>).detail;
      const nextCity = typeof detail?.city === "string" ? detail.city : "";
      setCity(nextCity);
      setDraftCity(nextCity);
    };
    window.addEventListener("victor:weather-city-updated", onCityUpdated);
    return () => window.removeEventListener("victor:weather-city-updated", onCityUpdated);
  }, []);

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
          `https://api.open-meteo.com/v1/forecast?latitude=${match.latitude}&longitude=${match.longitude}&current=temperature_2m,weather_code,wind_speed_10m,is_day&hourly=temperature_2m&forecast_days=2&timezone=auto`,
          { signal: controller.signal },
        );
        if (!wxRes.ok) {
          throw new Error("Weather unavailable");
        }
        const wxData = (await wxRes.json()) as {
          current?: {
            time?: string;
            temperature_2m?: number;
            weather_code?: number;
            wind_speed_10m?: number;
            is_day?: number;
          };
          hourly?: {
            time?: string[];
            temperature_2m?: number[];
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

        // Extract 5 real future hourly points spaced every ~3 hours
        const hourly: HourlyPoint[] = [];
        const hTimes = wxData.hourly?.time;
        const hTemps = wxData.hourly?.temperature_2m;
        if (Array.isArray(hTimes) && Array.isArray(hTemps)) {
          const curTimeStr = typeof cur.time === "string" ? cur.time : "";
          const futureCandidates: HourlyPoint[] = [];
          for (let i = 0; i < Math.min(hTimes.length, hTemps.length); i += 1) {
            const tStr = hTimes[i];
            const tVal = hTemps[i];
            if (typeof tStr !== "string" || typeof tVal !== "number") continue;
            const isFuture = curTimeStr ? tStr > curTimeStr : Date.parse(tStr) > Date.now();
            if (!isFuture) continue;
            futureCandidates.push({
              timeLabel: tStr.length >= 16 ? tStr.slice(11, 16) : tStr,
              tempC: Math.round(tVal),
            });
          }
          for (let idx = 0; idx < futureCandidates.length && hourly.length < 5; idx += 3) {
            hourly.push(futureCandidates[idx]);
          }
          if (hourly.length < 2) {
            hourly.length = 0;
            for (let idx = 0; idx < Math.min(5, futureCandidates.length); idx += 1) {
              hourly.push(futureCandidates[idx]);
            }
          }
        }

        if (!active) return;
        setReading({
          city: match.name,
          tempC: Math.round(cur.temperature_2m),
          condition: describeWmoCode(cur.weather_code),
          weatherCode: cur.weather_code,
          isDay: cur.is_day !== 0,
          windKmh: Math.round(
            typeof cur.wind_speed_10m === "number" ? cur.wind_speed_10m : 0,
          ),
          hourly,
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
          <div className="weather-nothing-stack">
            <div className="weather-nothing-top">
              <DotMatrixWeatherIcon
                weatherCode={reading.weatherCode}
                isDay={reading.isDay}
                windKmh={reading.windKmh}
                theme={theme}
              />
              <div className="weather-nothing-right">
                <DotMatrixTempCanvas tempText={`${reading.tempC}°`} theme={theme} />
                <div className="weather-nothing-meta mono">
                  <span>{reading.condition.toUpperCase()}</span>
                  <span className="weather-city-tracked">
                    {reading.city.toUpperCase()} · {reading.windKmh} KM/H
                  </span>
                </div>
              </div>
            </div>

            {reading.hourly.length >= 2 && (
              <div className="weather-curve-wrap" aria-label="Hourly temperature trend">
                <DottedHourlyTrendCanvas points={reading.hourly} theme={theme} />
                <div className="weather-curve-labels mono">
                  {reading.hourly.map((pt) => (
                    <div key={pt.timeLabel} className="weather-curve-tick">
                      <span className="weather-hour-temp">{pt.tempC}°</span>
                      <span className="weather-hour-time">{pt.timeLabel}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </VictorGlass>
  );
}
