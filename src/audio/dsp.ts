/**
 * Building blocks of the sound effects: noise painted on a spectrogram, and the small events (bubbles, drops, stones)
 * that give it grain. No recordings are used: see waterSounds.ts, landSounds.ts and animalSounds.ts. Runs in a worker,
 * so nothing here may touch the page or three.js.
 */

export interface Sound {
  rate: number;
  /** One channel, or one per ear. */
  channels: Float32Array<ArrayBuffer>[];
}

export type Chance = () => number;

/** Always the same numbers for the same seed (mulberry32). */
export function chance(seed: number): Chance {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Bell-shaped, mean 0 and deviation 1. */
export const bell = (r: Chance): number => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

export const between = (r: Chance, a: number, b: number): number => a + (b - a) * r();
/** Even in octaves rather than in hertz or metres. */
export const betweenLog = (r: Chance, a: number, b: number): number => a * Math.pow(b / a, r());

export const decibels = (db: number): number => Math.pow(10, db / 20);
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const ramp = (a: number, b: number, x: number): number => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
/** A hill around `hz`, `octaves` wide, on a scale of octaves. */
export const hill = (f: number, hz: number, octaves: number): number => {
  const o = Math.log2(Math.max(f, 1) / hz) / octaves;
  return Math.exp(-0.5 * o * o);
};
/** Rises `up` dB per octave to `hz` and falls `down` dB per octave after it, round at the top. */
export const peakAt = (f: number, hz: number, up: number, down: number): number => {
  const o = Math.log2(Math.max(f, 8) / hz);
  const blunt = Math.sqrt(o * o + 0.36) - 0.6;
  return decibels(-(o < 0 ? up : down) * blunt);
};

// ---------------------------------------------------------------- noise

/** Inverse Fourier transform of `n` (a power of two) complex numbers, in place. */
class Inverse {
  private readonly cos: Float64Array;
  private readonly sin: Float64Array;
  private readonly swap: Uint32Array;

  constructor(private readonly n: number) {
    this.cos = Float64Array.from({ length: n / 2 }, (_, i) => Math.cos((2 * Math.PI * i) / n));
    this.sin = Float64Array.from({ length: n / 2 }, (_, i) => Math.sin((2 * Math.PI * i) / n));
    const bits = Math.log2(n);
    this.swap = Uint32Array.from({ length: n }, (_, i) => {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      return r;
    });
  }

  run(re: Float64Array, im: Float64Array): void {
    const { n, cos, sin, swap } = this;
    for (let i = 0; i < n; i++) {
      const j = swap[i];
      if (j <= i) continue;
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
    for (let half = 1; half < n; half *= 2) {
      const step = n / (2 * half);
      for (let i = 0; i < n; i += 2 * half) {
        for (let k = 0; k < half; k++) {
          const c = cos[k * step];
          const s = sin[k * step];
          const a = i + k;
          const b = a + half;
          const x = re[b] * c - im[b] * s;
          const y = re[b] * s + im[b] * c;
          re[b] = re[a] - x;
          im[b] = im[a] - y;
          re[a] += x;
          im[a] += y;
        }
      }
    }
  }
}

/**
 * What tells water or leaves from plain noise is how the loudness of each part of the spectrum flickers, and how much
 * of that flicker they share (McDermott and Simoncelli, 2011).
 */
export interface Flicker {
  /** Typical swing, dB. */
  depth: number;
  /** 0: each band on its own, 1: all as one. */
  shared: number;
  /** Seconds that the slowest and fastest swings take. */
  slow: number;
  fast: number;
}

const BANDS = 26;
const LOWEST = 50;
/** Bands per hertz as the ear divides them (Glasberg and Moore). */
const earBand = (hz: number): number => 21.4 * Math.log10(1 + 0.00437 * hz);

/** Ups and downs of every speed between two times, with no beginning or end. Mean 0 and deviation 1. */
function drift(count: number, step: number, slow: number, fast: number, r: Chance): Float32Array {
  const out = new Float32Array(count);
  const speeds: number[] = [];
  for (let t = slow; t >= fast * 0.99; t /= 3) speeds.push(t);
  for (const t of speeds) {
    const keep = Math.exp(-step / t);
    const push = Math.sqrt(1 - keep * keep);
    const kicks = Float32Array.from({ length: count }, () => bell(r) * push);
    let v = 0;
    // The first time round only finds the value that joins the end to the start.
    for (let turn = 0; turn < 2; turn++) {
      for (let i = 0; i < count; i++) {
        v = v * keep + kicks[i];
        if (turn) out[i] += v / Math.sqrt(speeds.length);
      }
    }
  }
  return out;
}

export interface Painting {
  seconds: number;
  rate: number;
  seed: number;
  /** Pressure in a hertz of bandwidth, at a frequency and a time. */
  level: (hz: number, t: number) => number;
  flicker?: Flicker;
  /** The end runs into the start. */
  loop?: boolean;
  /** Samples per brush stroke: short ones follow quick changes, long ones draw low notes better. */
  stroke?: 512 | 1024 | 2048 | 4096;
}

/** Noise with the spectrum that `level` asks for at each moment. */
export function paint({ seconds, rate, seed, level, flicker, loop = false, stroke = 1024 }: Painting): Float32Array<ArrayBuffer> {
  const r = chance(seed);
  const hop = stroke / 4;
  const frames = Math.max(4, Math.round((seconds * rate) / hop));
  const length = frames * hop;
  const out = new Float32Array(loop ? length : length + stroke);
  const inverse = new Inverse(stroke);
  const re = new Float64Array(stroke);
  const im = new Float64Array(stroke);
  const half = stroke / 2;
  // Four Hann windows overlap: their squares add up to 1.5.
  const brush = Float64Array.from({ length: stroke }, (_, i) => (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / stroke)) / Math.sqrt(1.5));
  const perBin = Math.sqrt(rate / stroke / 2);

  const step = hop / rate;
  const tracks: Float32Array[] = [];
  let all: Float32Array | null = null;
  if (flicker) {
    all = drift(frames, step, flicker.slow, flicker.fast, r);
    for (let b = 0; b < BANDS; b++) tracks.push(drift(frames, step, flicker.slow, flicker.fast, r));
  }
  const low = earBand(LOWEST);
  const high = earBand(rate / 2);
  const bandOf = Float32Array.from({ length: half + 1 }, (_, k) =>
    Math.min(BANDS - 1.001, Math.max(0, ((earBand((k * rate) / stroke) - low) / (high - low)) * (BANDS - 1))),
  );
  const swing = new Float32Array(BANDS);

  for (let m = 0; m < frames; m++) {
    if (flicker && all) {
      const own = Math.sqrt(1 - flicker.shared);
      const same = Math.sqrt(flicker.shared);
      // Loudness, not decibels, keeps its mean.
      const mean = Math.pow(flicker.depth * 0.115, 2);
      for (let b = 0; b < BANDS; b++) swing[b] = Math.exp(flicker.depth * 0.115 * (tracks[b][m] * own + all[m] * same) - mean);
    }
    // The middle of the stroke.
    const t = m * step + (loop ? 0 : half / rate);
    re.fill(0);
    im.fill(0);
    for (let k = 1; k < half; k++) {
      let a = level((k * rate) / stroke, t) * perBin;
      if (flicker) {
        const b = bandOf[k] | 0;
        a *= swing[b] + (swing[b + 1] - swing[b]) * (bandOf[k] - b);
      }
      if (a <= 0) continue;
      const x = a * bell(r);
      const y = a * bell(r);
      re[k] = x;
      im[k] = y;
      re[stroke - k] = x;
      im[stroke - k] = -y;
    }
    inverse.run(re, im);
    const at = loop ? m * hop - half + length : m * hop;
    for (let i = 0; i < stroke; i++) out[loop ? (at + i) % length : at + i] += re[i] * brush[i];
  }
  return out;
}

// ---------------------------------------------------------------- small events

/** Adds `value` at a place that may lie past the end: loops take it from the start again. */
const put = (out: Float32Array, i: number, value: number, loop: boolean): void => {
  if (i < out.length) out[i] += value;
  else if (loop) out[i % out.length] += value;
};

/**
 * A bubble that closes under water rings like a bell: 3.26 kHz for a radius of a millimetre, lower the bigger it is
 * (Minnaert), and dies out sooner the smaller it is. Near the surface the note rises (van den Doel, 2005).
 */
export function bubble(out: Float32Array, rate: number, at: number, radius: number, strength: number, rise = 0.1, loop = false): void {
  const hz = 3260 / radius;
  if (hz > rate * 0.45) return;
  const metres = radius / 1000;
  const fade = 0.13 / metres + 0.0072 * Math.pow(metres, -1.5);
  const count = Math.min(rate, Math.ceil((6.2 / fade) * rate));
  const start = Math.floor(at * rate);
  const attack = Math.max(4, rate / hz / 3);
  let phase = 0;
  for (let i = 0; i < count; i++) {
    const t = i / rate;
    phase += (2 * Math.PI * hz * (1 + rise * fade * t)) / rate;
    put(out, start + i, strength * Math.exp(-fade * t) * Math.sin(phase) * Math.min(1, i / attack), loop);
  }
}

/** A dry tick or splat: a burst of noise around `hz` that lasts `ms`. */
export function tick(out: Float32Array, rate: number, at: number, hz: number, ms: number, strength: number, r: Chance, loop = false): void {
  const fade = 6.9 / (ms / 1000);
  const count = Math.ceil((ms / 1000) * rate);
  const start = Math.floor(at * rate);
  const w = Math.min(1, (2 * Math.PI * hz) / rate);
  let low = 0;
  let band = 0;
  for (let i = 0; i < count; i++) {
    // A resonant filter with little resonance.
    low += w * band;
    band += w * ((r() * 2 - 1) * 2.4 - low - band * 0.9);
    put(out, start + i, strength * band * Math.exp((-fade * i) / rate), loop);
  }
}

/** Two stones that knock, the smaller `size` metres across: a hard click whose pitch goes with size (Thorne, 1986). */
export function clack(out: Float32Array, rate: number, at: number, size: number, strength: number, r: Chance, wet = 0.5, loop = false): void {
  const base = (209 / Math.pow(size, 0.88)) * between(r, 0.8, 1.25);
  const start = Math.floor(at * rate);
  // Broken shapes: no two stones share their notes.
  const notes = [1, between(r, 1.45, 1.8), between(r, 2.2, 2.8), between(r, 3.3, 4.1)];
  for (let k = 0; k < notes.length; k++) {
    const hz = base * notes[k];
    if (hz > rate * 0.45) break;
    const fade = hz * between(r, 0.4, 0.85) * (1 + wet * 0.5);
    const loud = strength * Math.pow(0.66 - wet * 0.14, k) * between(r, 0.5, 1);
    const count = Math.min(rate * 0.12, Math.ceil((6.2 / fade) * rate));
    const touch = Math.max(2, (0.12 / hz) * rate);
    // It begins at the top of the swing: a stone this small moves no air at lower notes.
    for (let i = 0; i < count; i++) {
      put(out, start + i, loud * Math.min(1, (i + 1) / touch) * Math.exp((-fade * i) / rate) * Math.cos((2 * Math.PI * hz * i) / rate), loop);
    }
  }
}

/** Times at which events of a kind happen: `rate(t)` a second on average, each by chance. */
export function happen(seconds: number, perSecond: (t: number) => number, most: number, r: Chance, each: (t: number) => void): void {
  for (let t = -Math.log(1 - r()) / most; t < seconds; t += -Math.log(1 - r()) / most) if (r() * most < perSecond(t)) each(t);
}

// ---------------------------------------------------------------- finishing

export function mixInto(out: Float32Array, more: Float32Array, gain: number, at = 0): void {
  const n = Math.min(out.length - at, more.length);
  for (let i = 0; i < n; i++) out[at + i] += more[i] * gain;
}

/** Takes out what lies under `hz` (first order): slow swings one does not hear but that use up the range. */
export function cutBelow(a: Float32Array, rate: number, hz: number): void {
  const keep = Math.exp((-2 * Math.PI * hz) / rate);
  let slow = a[0];
  for (let i = 0; i < a.length; i++) {
    slow = slow * keep + a[i] * (1 - keep);
    a[i] -= slow;
  }
}

export function cutAbove(a: Float32Array, rate: number, hz: number): void {
  const keep = Math.exp((-2 * Math.PI * hz) / rate);
  let slow = 0;
  for (let i = 0; i < a.length; i++) a[i] = slow = slow * keep + a[i] * (1 - keep);
}

/** No click at either end. */
export function soften(a: Float32Array, rate: number, start = 0.004, end = 0.08): void {
  const s = Math.floor(start * rate);
  const e = Math.floor(end * rate);
  for (let i = 0; i < s; i++) a[i] *= i / s;
  for (let i = 0; i < e; i++) a[a.length - 1 - i] *= i / e;
}

/** Loudest half second, or the whole of a loop: what the levels of the mix refer to. */
function loudness(channels: Float32Array[], rate: number, loop: boolean): number {
  const span = loop ? channels[0].length : Math.min(channels[0].length, Math.floor(rate / 2));
  let top = 0;
  for (const a of channels) {
    for (let from = 0; from + span <= a.length; from += Math.max(1, span >> 1)) {
      let sum = 0;
      for (let i = from; i < from + span; i++) sum += a[i] * a[i];
      top = Math.max(top, sum / span);
    }
  }
  return Math.sqrt(top);
}

/** Brings a sound to a loudness of 1 (see `loudness`), so that the mix can speak of decibels at a distance. */
export function level(channels: Float32Array<ArrayBuffer>[], rate: number, loop = false): Sound {
  const gain = 1 / Math.max(1e-9, loudness(channels, rate, loop));
  for (const a of channels) for (let i = 0; i < a.length; i++) a[i] *= gain;
  return { rate, channels };
}
