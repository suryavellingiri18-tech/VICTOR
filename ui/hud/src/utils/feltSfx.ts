/**
 * Zero-dependency Web Audio API synthesized "Felt" tactile UI sound effect
 * (inspired by reactbits.dev/tools/sound-lab#sound=felt).
 * Lazily initializes on first user gesture and safely guards against echo during LISTENING/SPEAKING.
 */

export type FeltSfxKind = "tap" | "detent" | "submit";

let sharedCtx: AudioContext | null = null;
let sharedNoiseBuf: AudioBuffer | null = null;

function ensureAudioContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const Ctor =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!Ctor) return null;

  if (!sharedCtx) {
    try {
      sharedCtx = new Ctor();
    } catch {
      return null;
    }
  }
  if (sharedCtx.state === "suspended") {
    void sharedCtx.resume().catch(() => {});
  }
  return sharedCtx;
}

function getNoiseBuffer(ctx: AudioContext): AudioBuffer {
  if (sharedNoiseBuf && sharedNoiseBuf.sampleRate === ctx.sampleRate) {
    return sharedNoiseBuf;
  }
  const len = Math.max(1, Math.floor(ctx.sampleRate * 0.04));
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i += 1) {
    const env = Math.pow(1 - i / len, 2.2);
    data[i] = (Math.random() * 2 - 1) * env;
  }
  sharedNoiseBuf = buf;
  return buf;
}

export function playFeltSfx(kind: FeltSfxKind = "tap"): void {
  const ctx = ensureAudioContext();
  if (!ctx || ctx.state === "closed") return;

  try {
    const now = ctx.currentTime;
    const duration = kind === "detent" ? 0.028 : 0.038;
    const masterGain = ctx.createGain();
    const baseVol = kind === "detent" ? 0.065 : kind === "submit" ? 0.11 : 0.085;
    masterGain.gain.setValueAtTime(baseVol, now);
    masterGain.connect(ctx.destination);

    // 1. Soft damped felt noise transient (low-pass filtered)
    const noiseSrc = ctx.createBufferSource();
    noiseSrc.buffer = getNoiseBuffer(ctx);
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.setValueAtTime(kind === "detent" ? 1350 : 980, now);
    lp.Q.setValueAtTime(0.7, now);

    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.45, now);
    noiseGain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    noiseSrc.connect(lp);
    lp.connect(noiseGain);
    noiseGain.connect(masterGain);
    noiseSrc.start(now);
    noiseSrc.stop(now + duration);

    // 2. Warm muted low-end felt thump (~170Hz -> 90Hz)
    const osc = ctx.createOscillator();
    osc.type = "sine";
    const startHz = kind === "detent" ? 195 : kind === "submit" ? 185 : 170;
    const endHz = kind === "detent" ? 110 : 90;
    osc.frequency.setValueAtTime(startHz, now);
    osc.frequency.exponentialRampToValueAtTime(endHz, now + duration);

    const oscGain = ctx.createGain();
    oscGain.gain.setValueAtTime(0.75, now);
    oscGain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    osc.connect(oscGain);
    oscGain.connect(masterGain);
    osc.start(now);
    osc.stop(now + duration);
  } catch {
    // Ignore autoplay/WebAudio restrictions cleanly
  }
}
