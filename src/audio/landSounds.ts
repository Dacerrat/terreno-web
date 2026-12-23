/** Wind, what it moves, stone, and the echo of places. Loops, except the echoes: the mix makes them swell with each gust. */
import { bell, betweenLog, chance, clack, cutAbove, cutBelow, happen, hill, lerp, level, paint, peakAt, ramp, type Sound, tick } from './dsp.js';

/** Air that tumbles past the ears: under 200 Hz, and different in each of them. */
export function windAtEars(seed: number): Sound {
  const rate = 8000;
  const ear = (own: number): Float32Array<ArrayBuffer> =>
    paint({
      seconds: 19,
      rate,
      seed: seed + own,
      level: (f) => peakAt(f, 52, 1.5, 9.5),
      flicker: { depth: 6.5, shared: 0.6, slow: 1.8, fast: 0.06 },
      loop: true,
      stroke: 2048,
    });
  return level([ear(1), ear(2)], rate, true);
}

/** The breath of wind over land and round rock. The mix moves a filter along it, up as the wind rises. */
export function windOverLand(seed: number): Sound {
  const rate = 16000;
  const ear = (own: number): Float32Array<ArrayBuffer> =>
    paint({
      seconds: 23,
      rate,
      seed: seed + own,
      level: (f) => hill(f, 270, 1.15) + 0.12 * hill(f, 1500, 1.1),
      flicker: { depth: 3.8, shared: 0.55, slow: 2.6, fast: 0.12 },
      loop: true,
      stroke: 2048,
    });
  return level([ear(1), ear(2)], rate, true);
}

/** Edges and cracks that sing when it blows hard. */
export function whistle(seed: number): Sound {
  const rate = 16000;
  const seconds = 21;
  // Whole numbers of turns, so that the loop closes.
  const sway = (t: number, turns: number, shift: number): number => Math.sin((2 * Math.PI * turns * t) / seconds + shift);
  const a = paint({
    seconds,
    rate,
    seed,
    level: (f, t) => {
      const wander = 0.22 * sway(t, 3, 0.4) + 0.13 * sway(t, 7, 2.1) + 0.06 * sway(t, 17, 1);
      return hill(f, 460 * (1 + wander), 0.075) + 0.55 * hill(f, 735 * (1 + wander * 0.8), 0.06) + 0.2 * hill(f, 1290 * (1 + wander * 1.1), 0.08);
    },
    flicker: { depth: 5, shared: 0.8, slow: 2.4, fast: 0.2 },
    loop: true,
    stroke: 4096,
  });
  return level([a], rate, true);
}

/** Blades that brush against each other (`stiff` 0) or leaves, thorns and fronds (1): a hiss made of tiny touches. */
export function rustle(seed: number, stiff: number): Sound {
  const rate = 44100;
  const seconds = 11;
  const r = chance(seed * 17 + 3);
  const out = paint({
    seconds,
    rate,
    seed,
    level: (f) => hill(f, lerp(3300, 1900, stiff), lerp(0.9, 1.1, stiff)) * (f > 8000 ? Math.pow(8000 / f, 2) : 1),
    flicker: { depth: 4.6, shared: 0.5, slow: 0.7, fast: 0.014 },
    loop: true,
    stroke: 512,
  });
  let sum = 0;
  for (const v of out) sum += v * v;
  const body = Math.sqrt(sum / out.length);
  happen(seconds, () => lerp(1100, 420, stiff), 1100, r, (t) => {
    const hz = betweenLog(r, lerp(2100, 900, stiff), lerp(6800, 4600, stiff));
    tick(out, rate, t, hz, betweenLog(r, 1, lerp(3, 7, stiff)), body * lerp(0.8, 1.3, stiff) * Math.exp(Math.min(2, bell(r)) * 0.65), r, true);
  });
  cutBelow(out, rate, lerp(800, 320, stiff));
  cutAbove(out, rate, 9000);
  return level([out], rate, true);
}

/** Rock that is pushed about: for the sculpting tools. */
export function grinding(seed: number): Sound {
  const rate = 32000;
  const seconds = 7;
  const r = chance(seed * 5 + 1);
  const out = paint({
    seconds,
    rate,
    seed,
    level: (f) => peakAt(f, 85, 2, 5.4) + 0.05 * hill(f, 2600, 1),
    flicker: { depth: 5, shared: 0.5, slow: 0.5, fast: 0.03 },
    loop: true,
  });
  let sum = 0;
  for (const v of out) sum += v * v;
  const body = Math.sqrt(sum / out.length);
  happen(seconds, () => 95, 95, r, (t) => {
    const size = Math.min(0.75, 0.07 * Math.exp(bell(r) * 0.8));
    clack(out, rate, t, size, body * 0.8 * Math.pow(size / 0.07, 0.35) * Math.exp(bell(r) * 0.7), r, 0.1, true);
  });
  cutBelow(out, rate, 35);
  return level([out], rate, true);
}

/** How a cave answers: at once and for more than a second, low notes the longest. */
export function caveEcho(seed: number): Sound {
  const rate = 32000;
  const ear = (own: number): Float32Array<ArrayBuffer> => {
    const last = (f: number): number => lerp(1.75, 0.4, ramp(2.1, 3.95, Math.log10(Math.max(f, 1))));
    return paint({
      seconds: 1.9,
      rate,
      seed: seed + own,
      level: (f, t) => Math.pow(10, (-3 * t) / last(f)) * (f < 90 ? f / 90 : 1),
      flicker: { depth: 4, shared: 0.7, slow: 0.03, fast: 0.008 },
      stroke: 512,
    });
  };
  return { rate, channels: [ear(1), ear(2)] };
}

/** How a bay ringed by cliffs answers: late, soft and from every wall at a different time. */
export function bayEcho(seed: number): Sound {
  const rate = 24000;
  const r = chance(seed);
  const walls = Array.from({ length: 11 }, () => ({ at: 0.13 + 1.1 * Math.pow(r(), 1.3), wide: 0.02 + 0.07 * r(), loud: 0.4 + 0.6 * r() }));
  const ear = (own: number): Float32Array<ArrayBuffer> =>
    paint({
      seconds: 1.9,
      rate,
      seed: seed + own,
      level: (f, t) => {
        let a = 0.05 * ramp(0.08, 0.3, t) * Math.exp(-t / 0.45);
        for (const w of walls) a += w.loud * Math.exp(-w.at / 0.42) * Math.exp(-Math.pow((t - w.at) / w.wide, 2));
        return a * peakAt(f, 700, 2.5, 5 + 4 * t);
      },
      stroke: 512,
    });
  return { rate, channels: [ear(1), ear(2)] };
}
