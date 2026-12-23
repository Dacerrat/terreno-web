/**
 * The animals one hears on this coast. Gulls: the yellow-legged gulls of the Cantabrian, with pitch, length and pace as
 * Teyssedre (1983) measured them on the Basque coast. Field crickets: four pulses of 21 ms at 4.7 kHz to a chirp. And
 * the stonechat, which sits on the gorse and sounds like two pebbles knocked together.
 */
import { bell, between, betweenLog, type Chance, chance, cutBelow, hill, lerp, level, ramp, soften, type Sound } from './dsp.js';

const RATE = 44100;

interface Note {
  /** Seconds. */
  at: number;
  lasts: number;
  /** Seconds it takes to climb to its highest pitch. */
  climb: number;
  /** Hertz: where it begins, its highest, and where it ends. */
  from: number;
  top: number;
  to: number;
  loud: number;
  /** 0: clear, 1: hoarse. */
  hoarse: number;
}

/** What throat and beak let through: it stays put while the pitch slides, so each note changes its vowel. */
const throat = (hz: number, bright: number): number =>
  0.08 + hill(hz, 1250, 0.42) + (0.5 + 0.35 * bright) * hill(hz, 2650, 0.3) + (0.2 + 0.25 * bright) * hill(hz, 4300, 0.26);

function sing(out: Float32Array, n: Note, bright: number, r: Chance): void {
  const count = Math.floor(n.lasts * RATE);
  const start = Math.floor(n.at * RATE);
  const voices = Math.min(14, Math.floor(8500 / n.top));
  const shifts = Array.from({ length: voices }, () => r() * 6.28);
  const tilt = lerp(0.8, 0.35, bright);
  let phase = 0;
  let shake = 0;
  let slow = 0;
  let breath = 0;
  const growl = between(r, 62, 95);
  for (let i = 0; i < count; i++) {
    const t = i / RATE;
    const x = t / n.lasts;
    // The pitch of a living thing never holds still.
    shake += (bell(r) - shake) * 0.012;
    slow += (bell(r) - slow) * 0.0012;
    const down = Math.max(0, (t - n.climb) / Math.max(0.01, n.lasts - n.climb));
    const line = t < n.climb ? lerp(n.from, n.top, ramp(0, n.climb, t)) : lerp(n.top, n.to, 0.72 * down + 0.28 * down * down * down);
    const hz = line * (1 + shake * (0.03 + 0.11 * n.hoarse) + slow * 0.1);
    phase += (2 * Math.PI * hz) / RATE;
    let v = 0;
    for (let k = 1; k <= voices; k++) v += Math.sin(k * phase + shifts[k - 1]) * throat(k * hz, bright) * Math.pow(k, -tilt);
    breath += (r() * 2 - 1 - breath) * 0.42;
    const rough = 1 - n.hoarse * 0.42 * (0.5 + 0.5 * Math.sin(2 * Math.PI * growl * t + 3 * shake));
    const swell = Math.min(1, t / 0.014) * (1 - ramp(0.55, 1, x)) * (0.75 + 0.25 * Math.sin(Math.PI * Math.min(1, x * 1.6)));
    const j = start + i;
    if (j < out.length) out[j] += n.loud * swell * rough * (v + breath * (0.16 + 0.75 * n.hoarse));
  }
}

const finish = (out: Float32Array<ArrayBuffer>): Sound => {
  cutBelow(out, RATE, 260);
  soften(out, RATE, 0.003, 0.03);
  return level([out], RATE);
};

/** One "kyow", or a couple. */
export function gullCall(seed: number): Sound {
  const r = chance(seed);
  const times = r() < 0.6 ? 1 : 2 + Math.floor(r() * 2);
  const top = 1188 + bell(r) * 110;
  const out = new Float32Array(Math.ceil((0.45 + (times - 1) * 0.62) * RATE));
  let at = 0.01;
  for (let i = 0; i < times; i++) {
    const lasts = 0.33 + bell(r) * 0.03;
    sing(out, { at, lasts, climb: 0.055 + r() * 0.02, from: top * 0.74, top: top * between(r, 0.96, 1.04), to: 667 * between(r, 0.9, 1.15), loud: between(r, 0.8, 1), hoarse: between(r, 0.1, 0.4) }, between(r, 0.3, 0.8), r);
    at += lasts + between(r, 0.16, 0.34);
  }
  return finish(out);
}

/** The long call: a couple of drawn-out notes, head down, then a volley thrown at the sky that fades away. */
export function gullLongCall(seed: number): Sound {
  const r = chance(seed);
  const count = 8 + Math.floor(r() * 7);
  const beat = 1 / (3.9 + bell(r) * 0.25);
  const top = 1249 + bell(r) * 60;
  const out = new Float32Array(Math.ceil((1.9 + count * beat * 1.15) * RATE));
  const bright = between(r, 0.45, 0.85);
  sing(out, { at: 0.02, lasts: 0.42, climb: 0.1, from: top * 0.62, top: top * 0.8, to: top * 0.62, loud: 0.42, hoarse: 0.45 }, bright, r);
  sing(out, { at: 0.62, lasts: 0.72, climb: 0.16, from: top * 0.7, top: top * 1.06, to: top * 0.76, loud: 0.85, hoarse: 0.25 }, bright, r);
  let at = 1.52;
  for (let i = 0; i < count; i++) {
    const late = i / count;
    sing(
      out,
      { at, lasts: 0.18 + bell(r) * 0.012, climb: 0.05, from: top * 0.8, top: top * lerp(1.03, 0.9, late) * between(r, 0.985, 1.015), to: 1038 * lerp(1, 0.86, late), loud: lerp(1, 0.32, late * late) * between(r, 0.88, 1), hoarse: lerp(0.18, 0.4, late) },
      bright,
      r,
    );
    at += beat * lerp(1, 1.14, late) * between(r, 0.97, 1.03);
  }
  return finish(out);
}

/** The mew, long and plaintive. */
export function gullMew(seed: number): Sound {
  const r = chance(seed);
  const lasts = 0.78 + bell(r) * 0.12;
  const top = 1126 + bell(r) * 90;
  const out = new Float32Array(Math.ceil((lasts + 0.08) * RATE));
  sing(out, { at: 0.01, lasts, climb: lasts * between(r, 0.3, 0.45), from: top * 0.82, top, to: top * between(r, 0.74, 0.86), loud: 1, hoarse: between(r, 0.02, 0.15) }, between(r, 0, 0.3), r);
  return finish(out);
}

/** "Ga-ga-ga": low, hoarse and quick, when something bothers them. */
export function gullAlarm(seed: number): Sound {
  const r = chance(seed);
  const count = 3 + Math.floor(r() * 3);
  const top = 465 + bell(r) * 35;
  const out = new Float32Array(Math.ceil((0.12 + count / 8.5 + 0.05) * RATE));
  for (let i = 0; i < count; i++) {
    sing(out, { at: 0.01 + (i / 8.5) * between(r, 0.96, 1.04), lasts: 0.08 + r() * 0.01, climb: 0.022, from: top * 0.8, top: top * between(r, 0.96, 1.05), to: top * 0.72, loud: between(r, 0.75, 1), hoarse: 0.7 }, 0.75, r);
  }
  return finish(out);
}

/** A field cricket at the mouth of its burrow, over and over. */
export function cricket(seed: number): Sound {
  const r = chance(seed);
  const carrier = 4700 + bell(r) * 160;
  const every = 1 / between(r, 2.3, 3.1);
  const chirps = 16;
  const length = Math.round(chirps * every * RATE);
  const out = new Float32Array(length);
  for (let c = 0; c < chirps; c++) {
    const at = c * every + (c ? bell(r) * 0.006 : 0.004);
    const pulses = r() < 0.12 ? 3 : 4;
    for (let p = 0; p < pulses; p++) {
      const lasts = 0.021 * between(r, 0.92, 1.1);
      const start = Math.floor((at + p * 0.037) * RATE);
      const count = Math.floor(lasts * RATE);
      // Each closing of the wings rings a little higher at first, and the first pulse is the softest.
      const loud = lerp(0.55, 1, Math.min(1, p / 1.6)) * between(r, 0.9, 1);
      const own = carrier * (1 + bell(r) * 0.003);
      let phase = 0;
      for (let i = 0; i < count; i++) {
        const x = i / count;
        phase += (2 * Math.PI * own * (1.012 - 0.024 * x)) / RATE;
        const swell = Math.pow(Math.sin(Math.PI * Math.min(1, x * 1.0)), 0.7) * ramp(0, 0.25, x);
        out[(start + i) % length] += loud * swell * (Math.sin(phase) + 0.07 * Math.sin(2 * phase + 1) + 0.03 * Math.sin(3 * phase));
      }
    }
  }
  return level([out], RATE, true);
}

/** "Huit, chak-chak": a thin whistle and two pebbles. */
export function stonechat(seed: number): Sound {
  const r = chance(seed);
  const whistles = r() < 0.7 ? 1 : 2;
  const knocks = 1 + Math.floor(r() * 3);
  const out = new Float32Array(Math.ceil((0.35 * whistles + 0.24 * knocks + 0.2) * RATE));
  let at = 0.01;
  for (let w = 0; w < whistles; w++) {
    const count = Math.floor(between(r, 0.15, 0.22) * RATE);
    const from = between(r, 4100, 4600);
    const to = from * between(r, 1.12, 1.28);
    let phase = 0;
    for (let i = 0; i < count; i++) {
      const x = i / count;
      phase += (2 * Math.PI * lerp(from, to, x * x)) / RATE;
      out[Math.floor(at * RATE) + i] += 0.5 * Math.sin(Math.PI * x) * Math.sin(phase);
    }
    at += count / RATE + between(r, 0.08, 0.16);
  }
  for (let k = 0; k < knocks; k++) {
    const start = Math.floor(at * RATE);
    const notes = [betweenLog(r, 1900, 2400), betweenLog(r, 2900, 3600), betweenLog(r, 4400, 5600)];
    for (let i = 0; i < 0.035 * RATE; i++) {
      const t = i / RATE;
      let v = (r() * 2 - 1) * 0.5 * Math.exp(-t / 0.004);
      notes.forEach((hz, n) => (v += Math.sin(2 * Math.PI * hz * t) * Math.exp(-t / (0.0065 - n * 0.0012)) * (0.9 - n * 0.2)));
      out[start + i] += v * Math.min(1, t / 0.0006);
    }
    at += between(r, 0.17, 0.27);
  }
  soften(out, RATE, 0.002, 0.02);
  return level([out], RATE);
}
