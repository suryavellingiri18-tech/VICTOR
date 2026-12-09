import { memo, PointerEvent, useEffect, useRef, useState } from "react";
import { OrbVisualState, ThemeMode } from "../types/events";

interface OrbProps {
  state: OrbVisualState;
  connected: boolean;
  theme: ThemeMode;
  impulseSeq?: number;
  colors?: readonly [string, string, string];
  hoverIntensity?: number;
  trail?: number;
  rotateOnHover?: boolean;
  followCursor?: boolean;
  highlight?: number;
  clickPulse?: boolean;
  intro?: boolean;
  throttled?: boolean;
  onClickOrb?: () => void;
}

const DEFAULT_COLORS: readonly [string, string, string] = ["#4a0202", "#ef4444", "#17171c"];

const VERT_SRC = `#version 300 es
precision highp float;
in vec2 position;
in vec2 uv;
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position, 0.0, 1.0);
}
`;

// React Bits <Orb /> 3D simplex-noise plasma shader with glow, bleed, orbiting trail & intro coalesce
const FRAG_SRC = `#version 300 es
precision highp float;

uniform float uTime;
uniform vec2 uResolution;
uniform float uHover;
uniform float uRot;
uniform float uHoverIntensity;
uniform float uTrailAmp;
uniform float uHighlight;
uniform float uGlow;
uniform float uBleed;
uniform float uPulse;
uniform float uIntro;
uniform float uSpinSpeed;
uniform float uWobbleAmp;
uniform float uRingTight;
uniform float uSpeakPulse;
uniform float uWarnMix;
uniform vec2 uPointer;
uniform vec3 uColor1;
uniform vec3 uColor2;
uniform vec3 uColor3;
uniform vec3 uWarnAmber;
uniform float uIsPorcelain;

in vec2 vUv;
out vec4 fragColor;

vec3 hash33(vec3 p3) {
  p3 = fract(p3 * vec3(0.1031, 0.11369, 0.13787));
  p3 += dot(p3, p3.yxz + 19.19);
  return -1.0 + 2.0 * fract(vec3(p3.x + p3.y, p3.x + p3.z, p3.y + p3.z) * p3.zyx);
}

float snoise3(vec3 p) {
  const float K1 = 0.333333333;
  const float K2 = 0.166666667;
  vec3 i = floor(p + (p.x + p.y + p.z) * K1);
  vec3 d0 = p - (i - (i.x + i.y + i.z) * K2);
  vec3 e = step(vec3(0.0), d0 - d0.yzx);
  vec3 i1 = e * (1.0 - e.zxy);
  vec3 i2 = 1.0 - e.zxy * (1.0 - e);
  vec3 d1 = d0 - (i1 - K2);
  vec3 d2 = d0 - (i2 - K1);
  vec3 d3 = d0 - 0.5;
  vec4 h = max(0.6 - vec4(dot(d0, d0), dot(d1, d1), dot(d2, d2), dot(d3, d3)), 0.0);
  vec4 n = h * h * h * h * vec4(
    dot(d0, hash33(i)),
    dot(d1, hash33(i + i1)),
    dot(d2, hash33(i + i2)),
    dot(d3, hash33(i + 1.0))
  );
  return dot(vec4(31.316), n);
}

float light1(float intensity, float attenuation, float dist) {
  return intensity / (1.0 + dist * attenuation);
}

float light2(float intensity, float attenuation, float dist) {
  return intensity / (1.0 + dist * dist * attenuation);
}

void main() {
  vec2 center = uResolution * 0.5;
  float minDim = min(uResolution.x, uResolution.y);
  // Generous coordinate margin + smooth intro coalesce from wide plasma to crisp ring
  float introScale = mix(1.48, 1.0, uIntro);
  vec2 uv = ((vUv * uResolution) - center) / (minDim * 0.31 * introScale);

  // Follow cursor smoothly
  uv -= uPointer * 0.09 * uHover;

  float s = sin(uRot);
  float c = cos(uRot);
  uv = vec2(c * uv.x - s * uv.y, s * uv.x + c * uv.y);

  float len = length(uv);
  float speakMod = uSpeakPulse * 0.045 * sin(uTime * 8.4) * smoothstep(0.3, 1.1, len);
  float pulseWave = uPulse * 0.13 * sin(len * 13.5 - uTime * 7.5) * exp(-len * 1.25);
  float wobbleStrength = uWobbleAmp + uHover * uHoverIntensity * 0.11;
  uv.x += wobbleStrength * 0.12 * sin(uv.y * 8.2 + uTime * 1.65) + (pulseWave + speakMod) * uv.x;
  uv.y += wobbleStrength * 0.12 * sin(uv.x * 8.2 - uTime * 1.45) + (pulseWave + speakMod) * uv.y;

  float ang = atan(uv.y, uv.x);
  len = length(uv);
  float invLen = len > 0.0001 ? 1.0 / len : 0.0;

  // Dual-octave 3D simplex noise contour modulated smoothly by active wobble state
  float n0 = snoise3(vec3(uv * 0.65, uTime * 0.5)) * 0.5 + 0.5;
  float n1 = snoise3(vec3(uv * 1.35 + vec2(0.0, uTime * 0.18), uTime * 0.35)) * 0.5 + 0.5;
  float rawNMix = mix(n0, n1, 0.28);
  float morphAmt = clamp(uWobbleAmp * 2.4 + uHover * uHoverIntensity * 0.24, 0.0, 1.0);
  float nMix = mix(0.14, rawNMix, morphAmt);

  float innerR = mix(0.56, 0.68, uRingTight);
  float calmBreath = 0.014 * sin(uTime * 1.35);
  float r0 = mix(mix(innerR, 0.98, 0.44), mix(0.44, 0.64, 0.52), nMix) + calmBreath;
  float d0 = distance(uv, (r0 * invLen) * uv);
  float v0 = light1(1.0 * uHighlight, 9.5, d0);
  v0 *= smoothstep(r0 * 1.08, r0, len);

  // Bright orbiting specular highlight + multi-tap comet trail
  float orbitAng = ang + uTime * (-1.05 * uSpinSpeed);
  vec2 pos = vec2(cos(orbitAng), sin(orbitAng)) * r0;
  float d = distance(uv, pos);
  float v1 = light2(1.55 * uHighlight, 4.6, d) * light1(1.0, 42.0, d0);

  vec2 trail1 = vec2(cos(orbitAng + 0.55), sin(orbitAng + 0.55)) * r0;
  vec2 trail2 = vec2(cos(orbitAng + 1.15), sin(orbitAng + 1.15)) * r0;
  float vTrail =
    (light2(0.92 * uTrailAmp, 5.2, distance(uv, trail1)) +
     light2(0.48 * uTrailAmp, 6.4, distance(uv, trail2))) *
    light1(1.0, 48.0, d0);

  float v2 = smoothstep(1.02, mix(innerR, 1.02, nMix * 0.5), len);
  float v3 = smoothstep(innerR, mix(innerR, 1.0, 0.52), len);
  float ringShape = v2 * v3;

  vec3 warnTone = mix(uColor2, uWarnAmber, uWarnMix * (0.45 + 0.55 * sin(uTime * 4.6)));
  vec3 cMid = mix(uColor1, warnTone, cos(ang + uTime * 1.7) * 0.5 + 0.5);

  float innerBleed = smoothstep(0.76, 0.14, len) * uBleed * (0.28 + 0.24 * uSpeakPulse + 0.25 * uPulse);
  float outerAura = exp(-max(0.0, len - 0.88) * (3.3 - uBleed * 0.8)) * uGlow * (0.34 + 0.26 * uHover + 0.32 * uPulse);
  float radialFade = 1.0 - smoothstep(1.06, 1.44, len);

  vec3 finalCol;
  float finalAlpha;

  if (uIsPorcelain > 0.5) {
    vec3 rubyDeep = vec3(0.68, 0.07, 0.14);
    vec3 roseEdge = vec3(0.98, 0.42, 0.48);
    vec3 tintCol = mix(rubyDeep, warnTone, clamp(v0 * 0.85, 0.0, 1.0));
    tintCol = mix(tintCol, roseEdge, clamp((v1 + vTrail) * 0.62, 0.0, 0.88));
    float ringAlpha = clamp((v0 * 0.86 + (v1 + vTrail) * 0.58) * ringShape + outerAura * 0.34 + innerBleed * 0.16, 0.0, 0.95);
    finalCol = tintCol;
    finalAlpha = clamp(ringAlpha * radialFade * uIntro, 0.0, 1.0);
  } else {
    float innerCoreMask = smoothstep(0.68, 0.14, len);
    vec3 colObs = mix(uColor3, cMid, clamp(v0, 0.0, 1.0));
    colObs = (colObs + (v1 + vTrail) * warnTone) * ringShape;
    colObs += uColor3 * innerCoreMask * 0.62 + cMid * innerBleed * 0.42;
    colObs += warnTone * outerAura * 0.68;
    float alphaObs = clamp(max(max(colObs.r, colObs.g), colObs.b) * 1.38 + innerCoreMask * 0.55 + outerAura * 0.5, 0.0, 1.0);
    finalCol = clamp(colObs, 0.0, 1.0);
    finalAlpha = clamp(alphaObs * radialFade * uIntro, 0.0, 1.0);
  }

  fragColor = vec4(finalCol * finalAlpha, finalAlpha);
}
`;

function hexToRgb01(hex: string): [number, number, number] {
  const clean = hex.replace("#", "");
  const num = parseInt(clean, 16);
  if (Number.isNaN(num)) return [0.9, 0.15, 0.2];
  return [
    ((num >> 16) & 255) / 255,
    ((num >> 8) & 255) / 255,
    (num & 255) / 255,
  ];
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const s = gl.createShader(type);
  if (!s) return null;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    if ((import.meta as ImportMeta & { env?: { DEV?: boolean } }).env?.DEV) {
      // eslint-disable-next-line no-console
      console.error("[Orb] Shader compile error:", gl.getShaderInfoLog(s));
    }
    gl.deleteShader(s);
    return null;
  }
  return s;
}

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

export const Orb = memo(function Orb({
  state,
  connected,
  theme,
  impulseSeq = 0,
  colors = DEFAULT_COLORS,
  hoverIntensity = 1,
  trail = 1,
  rotateOnHover = true,
  followCursor = true,
  highlight = 1.2,
  clickPulse = true,
  intro = true,
  throttled = false,
  onClickOrb,
}: OrbProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const reducedMotion = usePrefersReducedMotion();
  const [glFailed, setGlFailed] = useState(false);

  const hoverRef = useRef(false);
  const pointerRef = useRef({ x: 0, y: 0 });
  const pulseRef = useRef(0);
  const prevSeqRef = useRef(impulseSeq);
  if (impulseSeq !== prevSeqRef.current) {
    prevSeqRef.current = impulseSeq;
    if (clickPulse && !reducedMotion) {
      pulseRef.current = 1.0;
    }
  }

  const stopOrbRef = useRef<(() => void) | null>(null);
  const resumeOrbRef = useRef<(() => void) | null>(null);
  const liveRef = useRef({
    state,
    connected,
    theme,
    reducedMotion,
    colors,
    hoverIntensity,
    trail,
    rotateOnHover,
    followCursor,
    highlight,
    intro,
    throttled,
  });
  liveRef.current = {
    state,
    connected,
    theme,
    reducedMotion,
    colors,
    hoverIntensity,
    trail,
    rotateOnHover,
    followCursor,
    highlight,
    intro,
    throttled,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;

    const gl = canvas.getContext("webgl2", {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      powerPreference: "low-power",
    });
    if (!gl) {
      if ((import.meta as ImportMeta & { env?: { DEV?: boolean } }).env?.DEV) {
        // eslint-disable-next-line no-console
        console.error("[Orb] WebGL2 context unavailable.");
      }
      setGlFailed(true);
      return undefined;
    }

    if (gl.isContextLost()) {
      gl.getExtension("WEBGL_lose_context")?.restoreContext?.();
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs);
      if (fs) gl.deleteShader(fs);
      setGlFailed(true);
      return undefined;
    }

    const prog = gl.createProgram();
    if (!prog) {
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      setGlFailed(true);
      return undefined;
    }
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      if ((import.meta as ImportMeta & { env?: { DEV?: boolean } }).env?.DEV) {
        // eslint-disable-next-line no-console
        console.error("[Orb] Program link error:", gl.getProgramInfoLog(prog));
      }
      gl.deleteProgram(prog);
      setGlFailed(true);
      return undefined;
    }

    setGlFailed(false);

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([
        -1, -1, 0, 0,
        3, -1, 2, 0,
        -1, 3, 0, 2,
      ]),
      gl.STATIC_DRAW,
    );

    const posLoc = gl.getAttribLocation(prog, "position");
    const uvLoc = gl.getAttribLocation(prog, "uv");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(uvLoc);
    gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 16, 8);

    const uTime = gl.getUniformLocation(prog, "uTime");
    const uRes = gl.getUniformLocation(prog, "uResolution");
    const uHover = gl.getUniformLocation(prog, "uHover");
    const uRot = gl.getUniformLocation(prog, "uRot");
    const uHoverIntensity = gl.getUniformLocation(prog, "uHoverIntensity");
    const uTrailAmp = gl.getUniformLocation(prog, "uTrailAmp");
    const uHighlight = gl.getUniformLocation(prog, "uHighlight");
    const uGlow = gl.getUniformLocation(prog, "uGlow");
    const uBleed = gl.getUniformLocation(prog, "uBleed");
    const uPulse = gl.getUniformLocation(prog, "uPulse");
    const uIntro = gl.getUniformLocation(prog, "uIntro");
    const uSpinSpeed = gl.getUniformLocation(prog, "uSpinSpeed");
    const uWobbleAmp = gl.getUniformLocation(prog, "uWobbleAmp");
    const uRingTight = gl.getUniformLocation(prog, "uRingTight");
    const uSpeakPulse = gl.getUniformLocation(prog, "uSpeakPulse");
    const uWarnMix = gl.getUniformLocation(prog, "uWarnMix");
    const uPointer = gl.getUniformLocation(prog, "uPointer");
    const uColor1 = gl.getUniformLocation(prog, "uColor1");
    const uColor2 = gl.getUniformLocation(prog, "uColor2");
    const uColor3 = gl.getUniformLocation(prog, "uColor3");
    const uWarnAmber = gl.getUniformLocation(prog, "uWarnAmber");
    const uIsPorcelain = gl.getUniformLocation(prog, "uIsPorcelain");

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(240, Math.round(rect.width * dpr));
      const h = Math.max(240, Math.round(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
    };
    resize();

    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(resize) : null;
    ro?.observe(canvas);

    let rafId = 0;
    let disposed = false;
    let lastTs = performance.now();
    const introStartTs = lastTs;
    let curTime = 0;
    let curHover = 0;
    let curRot = 0;
    let ptrX = 0;
    let ptrY = 0;

    // Smoothed state-driven uniform values (lerped every frame)
    let curSpin = 0.55;
    let curWobble = 0.03;
    let curHighlight = highlight;
    let curTrail = trail * 0.78;
    let curGlow = 0.85;
    let curBleed = 0.6;
    let curRingTight = 0.0;
    let curSpeakPulse = 0.0;
    let curWarnMix = 0.0;

    const render = (ts: number) => {
      const dt = Math.min(0.05, Math.max(0.004, (ts - lastTs) / 1000));
      lastTs = ts;
      const cur = liveRef.current;

      const effectiveState: OrbVisualState = !cur.connected ? "OFFLINE" : cur.state;
      let tSpin = 0.55;
      let tWobble = 0.03;
      let tHighlight = cur.highlight;
      let tTrail = cur.trail * 0.78;
      let tGlow = 0.85;
      let tBleed = 0.6;
      let tTight = 0.0;
      let tSpeak = 0.0;
      let tWarn = 0.0;

      if (effectiveState === "OFFLINE") {
        tSpin = 0.28;
        tWobble = 0.015;
        tHighlight = cur.highlight * 0.72;
        tTrail = cur.trail * 0.52;
        tGlow = 0.55;
        tBleed = 0.38;
      } else if (effectiveState === "LISTENING") {
        tSpin = 0.95;
        tWobble = 0.32;
        tHighlight = cur.highlight * 1.15;
        tTrail = cur.trail * 1.18;
        tGlow = 1.0;
        tBleed = 0.72;
        tTight = 0.06;
        tSpeak = 0.18;
      } else if (effectiveState === "THINKING") {
        tSpin = 1.65;
        tWobble = 0.42;
        tHighlight = cur.highlight * 1.25;
        tTrail = cur.trail * 1.08;
        tGlow = 1.05;
        tBleed = 0.78;
        tTight = 0.22;
        tSpeak = 0.25;
      } else if (effectiveState === "SPEAKING") {
        tSpin = 1.15;
        tWobble = 0.28;
        tHighlight = cur.highlight * 1.18;
        tTrail = cur.trail * 1.02;
        tGlow = 1.02;
        tBleed = 0.75;
        tTight = 0.08;
        tSpeak = 1.0;
      } else if (effectiveState === "ERROR") {
        tSpin = 0.75;
        tWobble = 0.22;
        tHighlight = cur.highlight * 1.05;
        tTrail = cur.trail * 0.85;
        tGlow = 0.9;
        tBleed = 0.65;
        tTight = 0.05;
        tSpeak = 0.42;
        tWarn = 1.0;
      }

      const lerpRate = 1 - Math.exp(-dt * 4.5);
      curSpin += (tSpin - curSpin) * lerpRate;
      curWobble += (tWobble - curWobble) * lerpRate;
      curHighlight += (tHighlight - curHighlight) * lerpRate;
      curTrail += (tTrail - curTrail) * lerpRate;
      curGlow += (tGlow - curGlow) * lerpRate;
      curBleed += (tBleed - curBleed) * lerpRate;
      curRingTight += (tTight - curRingTight) * lerpRate;
      curSpeakPulse += (tSpeak - curSpeakPulse) * lerpRate;
      curWarnMix += (tWarn - curWarnMix) * lerpRate;

      const hovTarget = !cur.reducedMotion && hoverRef.current ? 1.0 : 0.0;
      curHover += (hovTarget - curHover) * lerpRate;
      const targetPtrX = !cur.reducedMotion && cur.followCursor && hoverRef.current ? pointerRef.current.x : 0;
      const targetPtrY = !cur.reducedMotion && cur.followCursor && hoverRef.current ? -pointerRef.current.y : 0;
      ptrX += (targetPtrX - ptrX) * lerpRate;
      ptrY += (targetPtrY - ptrY) * lerpRate;

      pulseRef.current *= Math.exp(-dt * 3.8);

      // ~950ms first-load intro coalesce animation
      let curIntro = 1.0;
      if (cur.intro && !cur.reducedMotion) {
        const rawT = Math.max(0, Math.min(1, (ts - introStartTs) / 950));
        curIntro = 1 - Math.pow(1 - rawT, 3);
      }

      if (!cur.reducedMotion) {
        curTime += dt * curSpin;
        if (cur.rotateOnHover && hoverRef.current) {
          curRot += dt * 0.36;
        }
      }

      const c1 = hexToRgb01(cur.colors[0]);
      const c2 = hexToRgb01(cur.colors[1]);
      const c3 = hexToRgb01(cur.colors[2]);
      const amber = hexToRgb01("#e5a13b");

      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(prog);
      gl.bindVertexArray(vao);

      gl.uniform1f(uTime, curTime);
      gl.uniform2f(uRes, canvas.width, canvas.height);
      gl.uniform1f(uHover, curHover);
      gl.uniform1f(uRot, curRot);
      gl.uniform1f(uHoverIntensity, cur.reducedMotion ? 0 : cur.hoverIntensity);
      gl.uniform1f(uTrailAmp, curTrail);
      gl.uniform1f(uHighlight, curHighlight);
      gl.uniform1f(uGlow, curGlow);
      gl.uniform1f(uBleed, curBleed);
      gl.uniform1f(uPulse, cur.reducedMotion ? 0 : pulseRef.current);
      gl.uniform1f(uIntro, curIntro);
      gl.uniform1f(uSpinSpeed, curSpin);
      gl.uniform1f(uWobbleAmp, cur.reducedMotion ? 0.015 : curWobble);
      gl.uniform1f(uRingTight, curRingTight);
      gl.uniform1f(uSpeakPulse, cur.reducedMotion ? 0 : curSpeakPulse);
      gl.uniform1f(uWarnMix, curWarnMix);
      gl.uniform2f(uPointer, ptrX, ptrY);
      gl.uniform3f(uColor1, c1[0], c1[1], c1[2]);
      gl.uniform3f(uColor2, c2[0], c2[1], c2[2]);
      gl.uniform3f(uColor3, c3[0], c3[1], c3[2]);
      gl.uniform3f(uWarnAmber, amber[0], amber[1], amber[2]);
      gl.uniform1f(uIsPorcelain, cur.theme === "porcelain" ? 1.0 : 0.0);

      gl.drawArrays(gl.TRIANGLES, 0, 3);

      if (!cur.reducedMotion && !document.hidden && !cur.throttled && !disposed) {
        rafId = window.requestAnimationFrame(render);
      } else {
        rafId = 0;
      }
    };

    const onVisibility = () => {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
      if (!liveRef.current.reducedMotion && !document.hidden && !liveRef.current.throttled) {
        lastTs = performance.now();
        rafId = window.requestAnimationFrame(render);
      } else {
        render(performance.now());
      }
    };

    stopOrbRef.current = () => {
      if (rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    resumeOrbRef.current = () => {
      if (
        !disposed &&
        !liveRef.current.reducedMotion &&
        !document.hidden &&
        !liveRef.current.throttled &&
        rafId === 0
      ) {
        lastTs = performance.now();
        rafId = window.requestAnimationFrame(render);
      }
    };

    window.addEventListener("resize", resize);
    document.addEventListener("visibilitychange", onVisibility);

    if (liveRef.current.reducedMotion || liveRef.current.throttled) {
      render(performance.now());
    } else {
      rafId = window.requestAnimationFrame(render);
    }

    // Do NOT call WEBGL_lose_context.loseContext() here so React StrictMode remount re-acquires WebGL2 cleanly
    return () => {
      disposed = true;
      stopOrbRef.current = null;
      resumeOrbRef.current = null;
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      document.removeEventListener("visibilitychange", onVisibility);
      ro?.disconnect();
      gl.deleteBuffer(vbo);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(prog);
    };
  }, []);

  useEffect(() => {
    if (throttled) {
      stopOrbRef.current?.();
    } else {
      resumeOrbRef.current?.();
    }
  }, [throttled]);

  const handlePointerMove = (e: PointerEvent<HTMLCanvasElement>) => {
    if (reducedMotion || throttled || !followCursor) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const rx = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2;
    const ry = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2;
    hoverRef.current = true;
    pointerRef.current = { x: rx, y: ry };
  };

  const handleClick = () => {
    if (clickPulse && !reducedMotion) {
      pulseRef.current = 1.0;
    }
    onClickOrb?.();
  };

  const effectiveState: OrbVisualState = !connected ? "OFFLINE" : state;

  return (
    <div className="orb-stage" data-state={effectiveState} data-theme={theme}>
      <div className="orb-crest-halo" aria-hidden="true" />
      <div className="orb-crest-recess" aria-hidden="true" />
      <img
        src="/victor-logo.svg"
        alt=""
        aria-hidden="true"
        className="orb-crest-emblem"
        draggable={false}
      />
      {!glFailed ? (
        <canvas
          ref={canvasRef}
          className="orb-webgl-canvas"
          aria-label={`VICTOR orb state: ${effectiveState}`}
          onPointerMove={handlePointerMove}
          onPointerLeave={() => {
            hoverRef.current = false;
          }}
          onClick={handleClick}
        />
      ) : (
        <div
          className="orb-fallback-ring"
          aria-label={`VICTOR orb state: ${effectiveState}`}
          onClick={handleClick}
        />
      )}
    </div>
  );
});
