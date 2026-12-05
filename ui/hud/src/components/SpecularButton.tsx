import { ButtonHTMLAttributes, PointerEvent, useEffect, useRef, useState } from "react";
import { ThemeMode } from "../types/events";

interface SpecularButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  theme: ThemeMode;
  variant?: "default" | "crimson";
  cta?: boolean;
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
uniform vec2 u_mouse;
uniform float u_hover;
uniform float u_crimson;
uniform float u_dark;
uniform float u_cta;
out vec4 outColor;

void main() {
  vec2 d = v_uv - u_mouse;
  float dist = length(d);
  float sheen = exp(-dist * 3.4) * (0.18 + u_hover * 0.42);
  float edgeX = min(v_uv.x, 1.0 - v_uv.x);
  float edgeY = min(v_uv.y, 1.0 - v_uv.y);
  float border = 1.0 - smoothstep(0.0, 0.09, min(edgeX, edgeY));

  vec3 normalBase = mix(vec3(0.98, 0.98, 0.99), vec3(0.09, 0.1, 0.13), u_dark);
  vec3 ctaBase = mix(vec3(0.09, 0.1, 0.13), vec3(0.93, 0.94, 0.97), u_dark);
  vec3 base = mix(normalBase, ctaBase, u_cta);
  vec3 silver = mix(vec3(0.25, 0.28, 0.34), vec3(0.92, 0.94, 0.98), u_dark);
  vec3 crimson = vec3(0.882, 0.114, 0.282);
  vec3 rim = mix(silver, crimson, u_crimson);

  vec3 col = mix(
    base + rim * (sheen + border * (0.28 + u_hover * 0.35 + u_crimson * 0.35)),
    mix(base + vec3(sheen * 0.16), crimson + vec3(sheen * 0.22), u_crimson),
    u_cta
  );
  outColor = vec4(col, 0.96);
}`;

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const s = gl.createShader(type);
  if (!s) return null;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    gl.deleteShader(s);
    return null;
  }
  return s;
}

export function SpecularButton({
  theme,
  variant = "default",
  cta = false,
  className = "",
  children,
  onPointerMove,
  onPointerEnter,
  onPointerLeave,
  ...rest
}: SpecularButtonProps) {
  const btnRef = useRef<HTMLButtonElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [glFailed, setGlFailed] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);

  const stateRef = useRef({
    mx: 0.5,
    my: 0.5,
    hover: 0,
    crimson: variant === "crimson" ? 1 : 0,
    dark: theme === "obsidian" ? 1 : 0,
    cta: cta ? 1 : 0,
  });
  stateRef.current.crimson = variant === "crimson" ? 1 : 0;
  stateRef.current.dark = theme === "obsidian" ? 1 : 0;
  stateRef.current.cta = cta ? 1 : 0;

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const drawRef = useRef<() => void>(() => {});

  useEffect(() => {
    const canvas = canvasRef.current;
    const btn = btnRef.current;
    if (!canvas || !btn) return undefined;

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

    const vs = compile(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compile(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      setGlFailed(true);
      return undefined;
    }

    const prog = gl.createProgram();
    if (!prog) {
      setGlFailed(true);
      return undefined;
    }
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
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
    const loc = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    const uMouse = gl.getUniformLocation(prog, "u_mouse");
    const uHover = gl.getUniformLocation(prog, "u_hover");
    const uCrimson = gl.getUniformLocation(prog, "u_crimson");
    const uDark = gl.getUniformLocation(prog, "u_dark");
    const uCta = gl.getUniformLocation(prog, "u_cta");

    const renderOnce = () => {
      const rect = btn.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const pw = Math.max(1, Math.round(rect.width * dpr));
      const ph = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }
      gl.viewport(0, 0, pw, ph);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(prog);
      gl.bindVertexArray(vao);

      const st = stateRef.current;
      gl.uniform2f(uMouse, st.mx, st.my);
      gl.uniform1f(uHover, reducedMotion ? 0 : st.hover);
      gl.uniform1f(uCrimson, st.crimson);
      gl.uniform1f(uDark, st.dark);
      gl.uniform1f(uCta, st.cta);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };

    drawRef.current = renderOnce;
    renderOnce();
    window.addEventListener("resize", renderOnce);

    return () => {
      window.removeEventListener("resize", renderOnce);
      drawRef.current = () => {};
      gl.deleteBuffer(buf);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(prog);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    };
  }, [reducedMotion]);

  useEffect(() => {
    drawRef.current();
  }, [theme, variant, cta]);

  const handleMove = (e: PointerEvent<HTMLButtonElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    stateRef.current.mx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    stateRef.current.my = 1 - Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
    stateRef.current.hover = 1;
    drawRef.current();
    onPointerMove?.(e);
  };

  return (
    <button
      ref={btnRef}
      {...rest}
      className={`specular-btn specular-rim ${cta ? "cta" : ""} ${variant === "crimson" ? "crimson" : ""} ${glFailed ? "css-fallback" : ""} ${className}`}
      onPointerMove={handleMove}
      onPointerEnter={(e) => {
        stateRef.current.hover = 1;
        drawRef.current();
        onPointerEnter?.(e);
      }}
      onPointerLeave={(e) => {
        stateRef.current.hover = 0;
        stateRef.current.mx = 0.5;
        stateRef.current.my = 0.5;
        drawRef.current();
        onPointerLeave?.(e);
      }}
      onBlur={() => {
        stateRef.current.hover = 0;
        drawRef.current();
      }}
      onClick={(e) => {
        if (e.detail > 0) {
          e.currentTarget.blur();
          stateRef.current.hover = 0;
          drawRef.current();
        }
        rest.onClick?.(e);
      }}
    >
      {!glFailed && <canvas ref={canvasRef} className="specular-btn-canvas" aria-hidden="true" />}
      <span className="specular-btn-content">{children}</span>
    </button>
  );
}
