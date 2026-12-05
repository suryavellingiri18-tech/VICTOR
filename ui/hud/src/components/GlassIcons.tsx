import { useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";

export interface GlassIconItem {
  id: string;
  label: string;
  title: string;
  icon: JSX.Element;
  disabled?: boolean;
  active?: boolean;
  crimson?: boolean;
  onClick: () => void;
}

interface GlassIconsProps {
  items: GlassIconItem[];
  theme: ThemeMode;
}

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const FRAG_SRC = `#version 300 es
precision mediump float;
in vec2 v_uv;
uniform float u_hover;
uniform float u_crimson;
uniform float u_dark;
uniform float u_time;
out vec4 outColor;

float sdRoundBox(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + r;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
  vec2 p = v_uv * 2.0 - 1.0;
  float d = sdRoundBox(p, vec2(0.88, 0.88), 0.34);
  if (d > 0.02) discard;

  float rim = smoothstep(-0.14, 0.01, d);
  float sweep = 0.5 + 0.5 * sin((v_uv.x * 2.4 + v_uv.y * 1.4) + u_time * 0.8);
  vec3 baseDark = vec3(0.085, 0.095, 0.125);
  vec3 baseLight = vec3(0.95, 0.96, 0.98);
  vec3 baseCol = mix(baseLight, baseDark, u_dark);

  vec3 silverRim = mix(vec3(0.65, 0.68, 0.75), vec3(0.85, 0.88, 0.94), u_dark);
  vec3 crimson = vec3(0.882, 0.114, 0.282);
  vec3 tint = mix(silverRim, crimson, u_crimson);

  float spec = pow(sweep, 3.0) * (0.14 + u_hover * 0.28);
  vec3 col = baseCol + tint * (rim * (0.28 + u_hover * 0.35 + u_crimson * 0.32) + spec);
  float alpha = mix(0.82, 0.92, u_dark);
  outColor = vec4(col, alpha);
}`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

export function GlassIcons({ items, theme }: GlassIconsProps) {
  const rowRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawRef = useRef<() => void>(() => {});
  const [hoveredIdx, setHoveredIdx] = useState<number>(-1);
  const [pressedIdx, setPressedIdx] = useState<number>(-1);
  const [glFailed, setGlFailed] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);

  const stateRef = useRef({ items, theme, hoveredIdx, pressedIdx });
  stateRef.current = { items, theme, hoveredIdx, pressedIdx };

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const row = rowRef.current;
    if (!canvas || !row) return undefined;

    const gl = canvas.getContext("webgl2", {
      alpha: true,
      antialias: true,
      premultipliedAlpha: false,
      powerPreference: "low-power",
    });
    if (!gl) {
      setGlFailed(true);
      return undefined;
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      setGlFailed(true);
      return undefined;
    }

    const program = gl.createProgram();
    if (!program) {
      setGlFailed(true);
      return undefined;
    }
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      setGlFailed(true);
      return undefined;
    }

    const vao = gl.createVertexArray();
    const buf = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW,
    );
    const loc = gl.getAttribLocation(program, "a_pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const uHover = gl.getUniformLocation(program, "u_hover");
    const uCrimson = gl.getUniformLocation(program, "u_crimson");
    const uDark = gl.getUniformLocation(program, "u_dark");
    const uTime = gl.getUniformLocation(program, "u_time");

    let rafId = 0;

    const drawPlates = (ts: number) => {
      const rect = row.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const pw = Math.max(1, Math.round(rect.width * dpr));
      const ph = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }

      gl.disable(gl.SCISSOR_TEST);
      gl.viewport(0, 0, pw, ph);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(program);
      gl.bindVertexArray(vao);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.enable(gl.SCISSOR_TEST);

      const cur = stateRef.current;
      const darkFlag = cur.theme === "obsidian" ? 1.0 : 0.0;
      const children = row.querySelectorAll<HTMLElement>("[data-glass-plate='true']");

      children.forEach((btn, idx) => {
        const bRect = btn.getBoundingClientRect();
        const sx = Math.round((bRect.left - rect.left) * dpr);
        const sy = Math.round((rect.bottom - bRect.bottom) * dpr);
        const sw = Math.max(1, Math.round(bRect.width * dpr));
        const sh = Math.max(1, Math.round(bRect.height * dpr));
        gl.viewport(sx, sy, sw, sh);
        gl.scissor(sx, sy, sw, sh);

        const item = cur.items[idx];
        const hoverAmt = cur.hoveredIdx === idx || cur.pressedIdx === idx ? 1.0 : 0.0;
        const crimsonAmt = item?.crimson ? 1.0 : 0.0;
        gl.uniform1f(uHover, hoverAmt);
        gl.uniform1f(uCrimson, crimsonAmt);
        gl.uniform1f(uDark, darkFlag);
        gl.uniform1f(uTime, reducedMotion ? 0.4 : ts * 0.001 + idx * 0.7);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      });

      if (!reducedMotion && !document.hidden && (stateRef.current.hoveredIdx !== -1 || stateRef.current.pressedIdx !== -1)) {
        rafId = window.requestAnimationFrame(drawPlates);
      } else {
        rafId = 0;
      }
    };

    const kick = () => {
      if (rafId === 0) rafId = window.requestAnimationFrame(drawPlates);
    };
    drawRef.current = kick;
    drawPlates(performance.now());

    const onResize = () => drawPlates(performance.now());
    window.addEventListener("resize", onResize);
    row.addEventListener("pointerenter", kick);
    row.addEventListener("pointermove", kick);

    return () => {
      window.cancelAnimationFrame(rafId);
      drawRef.current = () => {};
      window.removeEventListener("resize", onResize);
      row.removeEventListener("pointerenter", kick);
      row.removeEventListener("pointermove", kick);
      gl.deleteBuffer(buf);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    };
  }, [reducedMotion]);

  // Redraw existing WebGL2 context smoothly without recreating shaders on hover/press/theme swap
  useEffect(() => {
    drawRef.current();
  }, [hoveredIdx, pressedIdx, theme, items]);

  // Clear stuck hover/press states whenever theme swaps or pointer releases globally
  useEffect(() => {
    setHoveredIdx(-1);
    setPressedIdx(-1);
  }, [theme]);

  useEffect(() => {
    const clearPress = () => setPressedIdx(-1);
    window.addEventListener("pointerup", clearPress);
    window.addEventListener("pointercancel", clearPress);
    return () => {
      window.removeEventListener("pointerup", clearPress);
      window.removeEventListener("pointercancel", clearPress);
    };
  }, []);

  return (
    <div ref={rowRef} className={`glass-icons-row ${glFailed ? "css-fallback" : ""}`}>
      {!glFailed && <canvas ref={canvasRef} className="glass-icons-canvas" aria-hidden="true" />}

      {items.map((item, idx) => (
        <button
          key={item.id}
          type="button"
          data-glass-plate="true"
          disabled={item.disabled}
          className={`glass-plate-btn ${item.crimson ? "crimson accent-spark" : ""} ${item.active ? "active" : ""} ${pressedIdx === idx ? "pressed" : ""}`}
          onPointerEnter={(e) => {
            if (e.pointerType !== "touch") setHoveredIdx(idx);
          }}
          onPointerLeave={() => {
            setHoveredIdx(-1);
            setPressedIdx(-1);
          }}
          onPointerDown={() => setPressedIdx(idx)}
          onPointerUp={() => setPressedIdx(-1)}
          onPointerCancel={() => {
            setHoveredIdx(-1);
            setPressedIdx(-1);
          }}
          onFocus={(e) => {
            if (e.currentTarget.matches(":focus-visible")) {
              setHoveredIdx(idx);
            }
          }}
          onBlur={() => {
            setHoveredIdx(-1);
            setPressedIdx(-1);
          }}
          onClick={(e) => {
            if (e.detail > 0) {
              e.currentTarget.blur();
            }
            setHoveredIdx(-1);
            setPressedIdx(-1);
            item.onClick();
          }}
          title={item.title}
          aria-label={item.label}
        >
          <span className="glass-plate-icon">{item.icon}</span>
          <span className="glass-plate-label">{item.label}</span>
        </button>
      ))}
    </div>
  );
}
