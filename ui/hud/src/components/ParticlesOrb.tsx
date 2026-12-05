import { PointerEvent, useEffect, useRef, useState } from "react";
import { OrbVisualState, ThemeMode } from "../types/events";

interface ParticlesOrbProps {
  state: OrbVisualState;
  connected: boolean;
  theme: ThemeMode;
  micLevel?: number;
  impulseSeq?: number;
  soundEnabled?: boolean;
}

interface OrbPoint {
  x: number;
  y: number;
  z: number;
  phase: number;
  crimsonBand: boolean;
  disperseX: number;
  disperseY: number;
  disperseZ: number;
}

const PARTICLE_COUNT = 1200;

// Normalized upper-front-right directional key light vector
const LIGHT_X = 0.46;
const LIGHT_Y = -0.52;
const LIGHT_Z = 0.72;
const LIGHT_LEN = Math.hypot(LIGHT_X, LIGHT_Y, LIGHT_Z);
const LX = LIGHT_X / LIGHT_LEN;
const LY = LIGHT_Y / LIGHT_LEN;
const LZ = LIGHT_Z / LIGHT_LEN;

function buildGoldenSphere(count: number): OrbPoint[] {
  const pts: OrbPoint[] = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i += 1) {
    const t = (i + 0.5) / count;
    const y = 1 - 2 * t;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    const x = Math.cos(theta) * r;
    const z = Math.sin(theta) * r;
    const crimsonBand = x > 0.34 && Math.abs(y) < 0.54;

    // Deterministic outward curl vector used during OFFLINE peel & dust dispersion
    const curlAngle = (i * 1.6180339) % (Math.PI * 2);
    const curlRadial = 0.52 + ((i * 73) % 100) / 160;
    const disperseX = x * curlRadial + Math.cos(curlAngle) * 0.28;
    const disperseY = y * curlRadial + Math.sin(curlAngle) * 0.24 - 0.08;
    const disperseZ = z * curlRadial + Math.sin(curlAngle * 2) * 0.22;

    pts.push({
      x,
      y,
      z,
      phase: (i * 0.37) % (Math.PI * 2),
      crimsonBand,
      disperseX,
      disperseY,
      disperseZ,
    });
  }
  return pts;
}

const ORB_POINTS = buildGoldenSphere(PARTICLE_COUNT);

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReduced(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReduced(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return reduced;
}

export function ParticlesOrb({
  state,
  connected,
  theme,
  micLevel = 0,
  impulseSeq = 0,
  soundEnabled = false,
}: ParticlesOrbProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const reducedMotion = usePrefersReducedMotion();

  const stateRef = useRef<{
    state: OrbVisualState;
    connected: boolean;
    micLevel: number;
    theme: ThemeMode;
  }>({
    state,
    connected,
    micLevel,
    theme,
  });
  stateRef.current = { state, connected, micLevel, theme };
  void soundEnabled;

  // Per-particle Float32Array spring offsets & velocities (0 GC churn in rAF loop)
  const dispRef = useRef(new Float32Array(PARTICLE_COUNT * 3));
  const velRef = useRef(new Float32Array(PARTICLE_COUNT * 3));
  const hoverRef = useRef<{ active: boolean; nx: number; ny: number }>({
    active: false,
    nx: 0,
    ny: 0,
  });
  const rotRef = useRef<{ y: number; x: number }>({ y: 0.34, x: 0.22 });
  const burstUntilRef = useRef<number>(0);
  const prevStateRef = useRef<{ state: OrbVisualState; connected: boolean }>({
    state,
    connected,
  });

  const triggerFractureBurst = (strength = 0.42) => {
    if (reducedMotion) return;
    const vel = velRef.current;
    const cosY = Math.cos(rotRef.current.y);
    const sinY = Math.sin(rotRef.current.y);
    const cosX = Math.cos(rotRef.current.x);
    const sinX = Math.sin(rotRef.current.x);

    for (let i = 0; i < PARTICLE_COUNT; i += 1) {
      const pt = ORB_POINTS[i];
      const nx1 = pt.x * cosY - pt.z * sinY;
      const nz1 = pt.z * cosY + pt.x * sinY;
      const ny2 = pt.y * cosX - nz1 * sinX;
      const nz2 = nz1 * cosX + pt.y * sinX;
      const jitter = 0.72 + ((i * 29) % 100) / 140;
      const idx = i * 3;
      vel[idx] += nx1 * jitter * strength * 4.4;
      vel[idx + 1] += ny2 * jitter * strength * 4.4;
      vel[idx + 2] += nz2 * jitter * strength * 4.4;
    }
    burstUntilRef.current = performance.now() + 400;
  };

  // Trigger micro-fracture impulse on external events (Stop-TTS / THINKING / click)
  const lastImpulseRef = useRef(impulseSeq);
  useEffect(() => {
    if (impulseSeq !== lastImpulseRef.current) {
      lastImpulseRef.current = impulseSeq;
      triggerFractureBurst(0.45);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [impulseSeq]);

  useEffect(() => {
    const prev = prevStateRef.current;
    const wasOffline = !prev.connected || prev.state === "OFFLINE";
    const isOffline = !connected || state === "OFFLINE";

    if (!reducedMotion) {
      if (wasOffline && !isOffline) {
        // Coalesce inward from dispersed dust cloud into the tight 3D sphere
        const disp = dispRef.current;
        const vel = velRef.current;
        const cosY = Math.cos(rotRef.current.y);
        const sinY = Math.sin(rotRef.current.y);
        const cosX = Math.cos(rotRef.current.x);
        const sinX = Math.sin(rotRef.current.x);
        for (let i = 0; i < PARTICLE_COUNT; i += 1) {
          const pt = ORB_POINTS[i];
          const nx1 = pt.x * cosY - pt.z * sinY;
          const nz1 = pt.z * cosY + pt.x * sinY;
          const ny2 = pt.y * cosX - nz1 * sinX;
          const nz2 = nz1 * cosX + pt.y * sinX;
          const idx = i * 3;
          // Preserve existing peel offset or seed dispersed cloud if near zero
          const mag = Math.hypot(disp[idx], disp[idx + 1], disp[idx + 2]);
          if (mag < 0.2) {
            disp[idx] = nx1 * 0.48 + pt.disperseX * 0.25;
            disp[idx + 1] = ny2 * 0.48 + pt.disperseY * 0.25;
            disp[idx + 2] = nz2 * 0.48 + pt.disperseZ * 0.25;
          }
          vel[idx] -= nx1 * 1.4;
          vel[idx + 1] -= ny2 * 1.4;
          vel[idx + 2] -= nz2 * 1.4;
        }
      } else if (prev.state !== "THINKING" && state === "THINKING") {
        triggerFractureBurst(0.36);
      }
    }
    prevStateRef.current = { state, connected };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state, connected, reducedMotion]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const size = 320;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Preallocate projection buffers outside rAF to eliminate allocation overhead
    const projX = new Float32Array(PARTICLE_COUNT);
    const projY = new Float32Array(PARTICLE_COUNT);
    const projDepth = new Float32Array(PARTICLE_COUNT);
    const projRad = new Float32Array(PARTICLE_COUNT);
    const projLit = new Float32Array(PARTICLE_COUNT);
    const projCrimson = new Uint8Array(PARTICLE_COUNT);

    let rafId = 0;
    let isVisible = true;
    let rotY = 0.34;
    let rotX = 0.22;
    let offlineMix = !connected || state === "OFFLINE" ? 1 : 0;
    let lastTs = performance.now();

    const mix = {
      idle: connected && state === "IDLE" ? 1 : 0,
      offline: offlineMix,
      listening: connected && state === "LISTENING" ? 1 : 0,
      thinking: connected && state === "THINKING" ? 1 : 0,
      speaking: connected && state === "SPEAKING" ? 1 : 0,
      error: connected && state === "ERROR" ? 1 : 0,
    };

    const drawFrame = (ts: number) => {
      const dt = Math.min(0.036, Math.max(0.004, (ts - lastTs) / 1000));
      lastTs = ts;
      const t = ts / 1000;
      const cur = stateRef.current;

      const isOfflineNow = !cur.connected || cur.state === "OFFLINE";
      const targets = {
        idle: cur.connected && cur.state === "IDLE" ? 1 : 0,
        offline: isOfflineNow ? 1 : 0,
        listening: cur.connected && cur.state === "LISTENING" ? 1 : 0,
        thinking: cur.connected && cur.state === "THINKING" ? 1 : 0,
        speaking: cur.connected && cur.state === "SPEAKING" ? 1 : 0,
        error: cur.connected && cur.state === "ERROR" ? 1 : 0,
      };

      const smooth = 1 - Math.exp(-dt * 6.5);
      mix.idle += (targets.idle - mix.idle) * smooth;
      mix.offline += (targets.offline - mix.offline) * (1 - Math.exp(-dt * 3.8));
      mix.listening += (targets.listening - mix.listening) * smooth;
      mix.thinking += (targets.thinking - mix.thinking) * smooth;
      mix.speaking += (targets.speaking - mix.speaking) * smooth;
      mix.error += (targets.error - mix.error) * smooth;

      const spin =
        0.15 * mix.idle +
        0.1 * mix.offline +
        0.42 * mix.listening +
        1.12 * mix.thinking +
        0.68 * mix.speaking +
        0.34 * mix.error;

      const burstBoost = ts < burstUntilRef.current ? 0.35 : 0;
      const velNorm = Math.max(0, Math.min(1, (spin - 0.15) / 0.92 + burstBoost));

      if (!reducedMotion) {
        rotY += dt * spin;
        rotX =
          0.22 +
          Math.sin(t * 0.45) * (0.04 + 0.07 * mix.speaking) +
          mix.thinking * (dt * 0.25);
        rotRef.current.y = rotY;
        rotRef.current.x = rotX;
      }

      ctx.globalCompositeOperation = "source-over";
      ctx.clearRect(0, 0, size, size);

      const cx = size / 2;
      const cy = size / 2;
      const micBoost = Math.max(0, Math.min(1, cur.micLevel)) * mix.listening;
      const baseRadius =
        104 +
        mix.listening * (3 + micBoost * 9 + (reducedMotion ? 0 : Math.sin(t * 2.6) * 2.4)) +
        mix.speaking * (reducedMotion ? 2 : Math.sin(t * 8.2) * 4.5 + Math.cos(t * 13.1) * 1.8);

      const cosY = Math.cos(rotY);
      const sinY = Math.sin(rotY);
      const cosX = Math.cos(rotX);
      const sinX = Math.sin(rotX);

      const disp = dispRef.current;
      const vel = velRef.current;
      const hover = hoverRef.current;

      const springK = 52.0;
      const damping = Math.exp(-dt * 9.0);

      for (let i = 0; i < PARTICLE_COUNT; i += 1) {
        const pt = ORB_POINTS[i];
        const idx = i * 3;

        // Rotate base unit sphere normal
        const nx1 = pt.x * cosY - pt.z * sinY;
        const nz1 = pt.z * cosY + pt.x * sinY;
        const ny2 = pt.y * cosX - nz1 * sinX;
        const nz2 = nz1 * cosX + pt.y * sinX;

        if (!reducedMotion) {
          // Spring target: 0 on sphere, outward peel along rotated surface normal + gentle curl when OFFLINE
          const offlineTarget = mix.offline * 0.46;
          let driftX = 0;
          let driftY = 0;
          let driftZ = 0;
          if (offlineTarget > 0.02) {
            const curlWave = Math.sin(t * 0.9 + pt.phase) * 0.12;
            driftX = nx1 * offlineTarget + (-nz2 * curlWave);
            driftY = ny2 * offlineTarget + Math.cos(t * 0.7 + pt.phase) * 0.08 * mix.offline;
            driftZ = nz2 * offlineTarget + (nx1 * curlWave);
          }

          // Subtle magnetic scatter under cursor hover
          let hovForceX = 0;
          let hovForceY = 0;
          let hovForceZ = 0;
          if (hover.active && nz2 > -0.25) {
            const dxH = nx1 - hover.nx;
            const dyH = ny2 - hover.ny;
            const dSq = dxH * dxH + dyH * dyH;
            if (dSq < 0.16 && dSq > 1e-5) {
              const repulse = (0.16 - dSq) * 14.0;
              const invD = 1 / Math.sqrt(dSq);
              hovForceX = dxH * invD * repulse;
              hovForceY = dyH * invD * repulse;
              hovForceZ = 0.6 * repulse;
            }
          }

          vel[idx] = (vel[idx] + ((driftX - disp[idx]) * springK + hovForceX) * dt) * damping;
          vel[idx + 1] =
            (vel[idx + 1] + ((driftY - disp[idx + 1]) * springK + hovForceY) * dt) * damping;
          vel[idx + 2] =
            (vel[idx + 2] + ((driftZ - disp[idx + 2]) * springK + hovForceZ) * dt) * damping;

          disp[idx] += vel[idx] * dt;
          disp[idx + 1] += vel[idx + 1] * dt;
          disp[idx + 2] += vel[idx + 2] * dt;
        }

        const px = nx1 + (reducedMotion ? 0 : disp[idx]);
        const py = ny2 + (reducedMotion ? 0 : disp[idx + 1]);
        const pz = nz2 + (reducedMotion ? 0 : disp[idx + 2]);

        // Directional surface-normal lighting (dot(normal, lightDir)) + Fresnel rim
        const nDotL = nx1 * LX + ny2 * LY + nz2 * LZ;
        const diffuse = Math.max(0, nDotL);
        const fresnel = Math.pow(Math.max(0, 1 - Math.abs(nz2)), 2.3) * (diffuse * 0.45 + 0.16);
        const speedMag = Math.min(0.32, (Math.abs(vel[idx]) + Math.abs(vel[idx + 1])) * 0.12);
        const lit = Math.max(
          0,
          Math.min(1, 0.08 + diffuse * 0.78 + fresnel * 0.34 + velNorm * 0.14 + speedMag),
        );

        let radial = baseRadius;
        if (!reducedMotion && mix.speaking > 0.02) {
          radial += Math.sin(t * 8.4 + pt.phase) * 3.2 * mix.speaking;
        }
        if (!reducedMotion && micBoost > 0.01) {
          radial += Math.sin(t * 10 + pt.phase) * 5.0 * micBoost;
        }

        const perspective = 2.9 / (2.9 - pz * 0.68);
        projX[i] = cx + px * radial * perspective;
        projY[i] = cy + py * radial * perspective;
        const depth = Math.max(0, Math.min(1, (pz + 1) * 0.5));
        projDepth[i] = depth;
        // Fine pinpoint grain sizing (1.1px - 1.5px core range modulated smoothly by depth/lighting)
        projRad[i] = 1.05 + lit * 0.25 + depth * 0.2;
        projLit[i] = lit;

        const crimsonWave =
          (pt.crimsonBand ? 0.72 + velNorm * 0.28 : 0) +
          mix.speaking * (pt.crimsonBand ? 0.35 : 0.14) +
          mix.listening * (pt.crimsonBand ? 0.3 + micBoost * 0.35 : 0) +
          mix.error * (i % 3 === 0 ? 0.98 : 0.25);

        projCrimson[i] = crimsonWave > 0.5 ? 1 : 0;
      }

      // Theme endpoints: Obsidian #f4f4f6 -> #E11D48, Porcelain #181A1F -> #E11D48
      const baseRgb: [number, number, number] =
        cur.theme === "obsidian" ? [244, 244, 246] : [24, 26, 31];
      const crimsonRgb: [number, number, number] = [225, 29, 72];

      // 6 sculptural lighting tiers (3 shadowed->lit neutral + 3 shadowed->lit crimson)
      const tiers = [
        { crimson: 0, minLit: 0, maxLit: 0.28, alpha: 0.1, mixC: 0.0 },
        { crimson: 0, minLit: 0.28, maxLit: 0.62, alpha: 0.44 + velNorm * 0.1, mixC: 0.0 },
        { crimson: 0, minLit: 0.62, maxLit: 2.0, alpha: 0.9 + velNorm * 0.08, mixC: 0.0 },
        { crimson: 1, minLit: 0, maxLit: 0.34, alpha: 0.16 + velNorm * 0.08, mixC: 0.86 },
        { crimson: 1, minLit: 0.34, maxLit: 0.68, alpha: 0.58 + velNorm * 0.18, mixC: 0.95 },
        { crimson: 1, minLit: 0.68, maxLit: 2.0, alpha: 0.95, mixC: 1.0 },
      ];

      const offlineFade = 1 - mix.offline * 0.52;

      for (let tIdx = 0; tIdx < tiers.length; tIdx += 1) {
        const tier = tiers[tIdx];
        const rCol = Math.round(baseRgb[0] + (crimsonRgb[0] - baseRgb[0]) * tier.mixC);
        const gCol = Math.round(baseRgb[1] + (crimsonRgb[1] - baseRgb[1]) * tier.mixC);
        const bCol = Math.round(baseRgb[2] + (crimsonRgb[2] - baseRgb[2]) * tier.mixC);
        const finalAlpha = Math.max(0.05, Math.min(0.98, tier.alpha * offlineFade));

        ctx.beginPath();
        for (let i = 0; i < PARTICLE_COUNT; i += 1) {
          if (projCrimson[i] === tier.crimson && projLit[i] >= tier.minLit && projLit[i] < tier.maxLit) {
            const x = projX[i];
            const y = projY[i];
            const r = projRad[i];
            ctx.moveTo(x + r, y);
            ctx.arc(x, y, r, 0, Math.PI * 2);
          }
        }
        ctx.fillStyle = `rgba(${rCol}, ${gCol}, ${bCol}, ${finalAlpha.toFixed(3)})`;
        ctx.fill();
      }

      if (!reducedMotion && isVisible && !document.hidden) {
        rafId = window.requestAnimationFrame(drawFrame);
      }
    };

    const startOrStop = () => {
      window.cancelAnimationFrame(rafId);
      if (reducedMotion || !isVisible || document.hidden) {
        drawFrame(performance.now());
        return;
      }
      lastTs = performance.now();
      rafId = window.requestAnimationFrame(drawFrame);
    };

    const observer =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            (entries) => {
              isVisible = entries[0]?.isIntersecting ?? true;
              startOrStop();
            },
            { threshold: 0.05 },
          )
        : null;

    if (observer) observer.observe(stage);

    const onVisibility = () => startOrStop();
    document.addEventListener("visibilitychange", onVisibility);

    startOrStop();

    return () => {
      window.cancelAnimationFrame(rafId);
      document.removeEventListener("visibilitychange", onVisibility);
      observer?.disconnect();
    };
  }, [reducedMotion]);

  const handlePointerMove = (e: PointerEvent<HTMLCanvasElement>) => {
    if (reducedMotion) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2.4;
    const ny = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2.4;
    hoverRef.current = { active: true, nx, ny };
  };

  return (
    <div ref={stageRef} className="orb-stage">
      <canvas
        ref={canvasRef}
        className="orb-canvas"
        aria-label={`VICTOR orb state: ${state}`}
        onPointerMove={handlePointerMove}
        onPointerLeave={() => {
          hoverRef.current.active = false;
        }}
        onClick={() => triggerFractureBurst(0.45)}
      />
    </div>
  );
}
