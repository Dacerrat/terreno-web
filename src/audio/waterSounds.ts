/**
 * The sea: breakers, the run-up and the rattle of stones it drags back, blows against rock, and the roar of the coast
 * as a whole. Spectra follow measurements in air by Bolin and Abom (2010): a broad peak at 1 kHz for waves under a
 * metre, at 250 to 400 Hz for bigger ones, then some 5 dB less per octave.
 */
import {
  bell,
  between,
  betweenLog,
  bubble,
  type Chance,
  chance,
  clack,
  cutAbove,
  cutBelow,
  happen,
  hill,
  lerp,
  level,
  mixInto,
  paint,
  peakAt,
  ramp,
  soften,
  type Sound,
  tick,
} from './dsp.js';

const RATE = 44100;

/** Millimetres. Many small ones and few big ones, as in breaking waves. */
const bubbleSize = (r: Chance, least: number, most: number): number => {
  const [a, b] = [Math.pow(least, -1.7), Math.pow(most, -1.7)];
  return Math.pow(a + (b - a) * r(), -1 / 1.7);
};

/** Water that shoots off and falls back: `density(t)` drops a second, most of them small. */
function drops(out: Float32Array, seconds: number, density: (t: number) => number, most: number, strength: number, r: Chance): void {
  happen(seconds, density, most, r, (t) => {
    const loud = strength * Math.exp(bell(r) * 0.7);
    if (r() < 0.55) bubble(out, RATE, t, bubbleSize(r, 0.42, 3.4), loud * 1.3, between(r, 0.02, 0.14));
    else tick(out, RATE, t, betweenLog(r, 1700, 8500), betweenLog(r, 1.5, 7), loud, r);
  });
}

/** Seconds from the start of `breaker` to the moment when the crest comes down. */
export const BREAKER_LEAD = 0.45;

/** A wave that topples and runs on as a wall of foam. `height` in metres: the bigger, the deeper. */
export function breaker(seed: number, height: number): Sound {
  const r = chance(seed);
  const big = ramp(0.35, 1.5, height);
  const seconds = lerp(5.2, 7.2, big);
  const down = BREAKER_LEAD;
  const life = lerp(1.05, 1.75, big);
  // The front keeps tumbling over itself on the way in.
  const surges = Array.from({ length: 4 }, (_, i) => ({ at: down + 0.35 + i * between(r, 0.35, 0.7), loud: between(r, 0.2, 0.62) }));
  const rush = (t: number, slower: number): number => {
    const spill = 0.2 * Math.pow(ramp(0, down, t), 2) * Math.exp(-Math.max(0, t - down) * 3);
    let a = t > down ? (1 - Math.exp(-(t - down) / 0.05)) * Math.exp(-(t - down) / (life * slower)) : 0;
    for (const s of surges) if (t > s.at) a += s.loud * (1 - Math.exp(-(t - s.at) / 0.11)) * Math.exp(-(t - s.at) / (life * 0.55 * slower));
    return spill + a;
  };
  const deep = lerp(1000, 300, big) * between(r, 0.88, 1.14);
  const roar = paint({
    seconds,
    rate: RATE,
    seed: seed * 7 + 1,
    level: (f, t) => {
      // Big bubbles rise and burst first: what is left turns from a roar into a hiss.
      const hz = deep * (1 + 1.6 * ramp(down + 0.5, down + 4, t));
      return rush(t, 0.72 + 0.55 * ramp(250, 6000, f)) * peakAt(f, hz, 3.4, 6.4) * (f > 9000 ? 9000 / f : 1);
    },
    flicker: { depth: 3.4, shared: 0.4, slow: 0.5, fast: 0.018 },
  });
  const out = new Float32Array(roar.length);
  mixInto(out, roar, 1);
  const body = loudest(roar);

  // The blow itself: air trapped under the lip.
  tick(out, RATE, down - 0.01, lerp(170, 72, big) * between(r, 0.9, 1.15), lerp(200, 420, big), body * lerp(2.2, 5.5, big), r);
  happen(seconds, (t) => 260 * rush(t, 0.8), 450, r, (t) => {
    const size = bubbleSize(r, 1.6, lerp(9, 19, big));
    bubble(out, RATE, t, size, body * 0.4 * Math.pow(size / 4, 0.5) * Math.exp(bell(r) * 0.55) * Math.sqrt(rush(t, 1)), between(r, 0, 0.12));
  });
  drops(out, seconds, (t) => 520 * Math.max(0, rush(t - 0.06, 1)), 900, body * 0.13, r);
  // Foam left behind, bursting.
  happen(seconds, (t) => 2300 * ramp(down, down + 1, t) * Math.exp(-Math.max(0, t - down - 0.8) / 1.7), 2400, r, (t) => {
    bubble(out, RATE, t, betweenLog(r, 0.26, 0.85), body * 0.075 * Math.exp(bell(r) * 0.6), 0.02);
  });

  cutBelow(out, RATE, 32);
  soften(out, RATE, 0.05, 1.1);
  return level([out], RATE);
}

/** A sheet of water that runs up the beach and stops. `stones`: 0 over sand, 1 over cobbles, where it gurgles. */
export function runUp(seed: number, stones: number): Sound {
  const r = chance(seed);
  const seconds = 3.9;
  const top = between(r, 1.0, 1.35);
  const flow = (t: number): number => Math.pow(ramp(0, top, t), 1.4) * (t < top ? 1 : Math.exp(-(t - top) / 0.85));
  const hiss = paint({
    seconds,
    rate: RATE,
    seed: seed * 5 + 2,
    level: (f, t) => {
      const hz = lerp(1300, 3400, ramp(0.4, 2.6, t)) * lerp(1.15, 0.72, stones);
      return flow(t) * (peakAt(f, hz, 3.2, 5.6) + 0.5 * stones * hill(f, 420, 0.8)) * (f > 10000 ? 10000 / f : 1);
    },
    flicker: { depth: 4.2, shared: 0.22, slow: 0.35, fast: 0.012 },
    stroke: 512,
  });
  const out = new Float32Array(hiss.length);
  mixInto(out, hiss, 1);
  const body = loudest(hiss);
  happen(seconds, (t) => 90 * flow(t) * (0.35 + stones), 130, r, (t) => {
    bubble(out, RATE, t, bubbleSize(r, 1.8, 15), body * 0.42 * Math.exp(bell(r) * 0.6), between(r, 0.02, 0.2));
  });
  drops(out, seconds, (t) => 420 * flow(t), 420, body * 0.17, r);
  happen(seconds, (t) => 2600 * Math.sqrt(flow(t)), 2600, r, (t) => {
    bubble(out, RATE, t, betweenLog(r, 0.24, 0.7), body * 0.09 * Math.exp(bell(r) * 0.6), 0.02);
  });
  cutBelow(out, RATE, 90);
  soften(out, RATE, 0.05, 0.6);
  return level([out], RATE);
}

/** The sea draws back and drags the stones along: thousands of knocks that merge into a rattle, and the water under them. */
export function dragBack(seed: number): Sound {
  const r = chance(seed);
  const seconds = 4.4;
  const crest = between(r, 0.8, 1.15);
  const pull = (t: number): number => Math.pow(ramp(0, crest, t), 1.6) * (t < crest ? 1 : Math.exp(-Math.pow((t - crest) / 1.25, 1.3)));
  const water = paint({
    seconds,
    rate: RATE,
    seed: seed * 3 + 5,
    level: (f, t) => pull(t) * (peakAt(f, 1500, 3, 5) + 0.7 * hill(f, 330, 0.7)),
    flicker: { depth: 4.5, shared: 0.3, slow: 0.4, fast: 0.015 },
    stroke: 512,
  });
  const out = new Float32Array(water.length);
  mixInto(out, water, 0.42);
  const body = loudest(water);
  // Stones roll in bunches: one that slips sets its neighbours going.
  const rolling = paintedBunches(seconds, r);
  happen(seconds, (t) => 900 * pull(t) * rolling(t), 2200, r, (t) => {
    const size = Math.min(0.17, Math.max(0.014, 0.034 * Math.exp(bell(r) * 0.52)));
    // Those nearby stand out from the mass.
    const near = Math.pow(r(), 5);
    clack(out, RATE, t, size, body * (0.42 + 2.0 * near) * Math.pow(size / 0.034, 0.45) * Math.exp(bell(r) * 0.45), r, 0.75);
  });
  happen(seconds, (t) => 60 * pull(t), 60, r, (t) => {
    bubble(out, RATE, t, bubbleSize(r, 1.9, 16), body * 0.36 * Math.exp(bell(r) * 0.5), between(r, 0.05, 0.22));
  });
  cutBelow(out, RATE, 110);
  soften(out, RATE, 0.05, 0.7);
  return level([out], RATE);
}

function paintedBunches(seconds: number, r: Chance): (t: number) => number {
  const starts = Array.from({ length: Math.round(seconds * 7) }, () => ({ at: r() * seconds, loud: between(r, 0.4, 2.2), life: between(r, 0.05, 0.22) }));
  return (t) => {
    let a = 0.45;
    for (const s of starts) if (t > s.at) a += s.loud * Math.exp(-(t - s.at) / s.life);
    return a;
  };
}

/** A wave stopped short by a wall of rock: a dull blow, water thrown up, and its fall a second or two later. */
export function blow(seed: number, power: number): Sound {
  const r = chance(seed);
  const seconds = lerp(3.4, 4.8, power);
  const at = 0.03;
  const falls = at + lerp(0.75, 1.45, power) * between(r, 0.9, 1.1);
  const burst = (t: number): number => (t < at ? 0 : (1 - Math.exp(-(t - at) / 0.012)) * (Math.exp(-(t - at) / lerp(0.12, 0.22, power)) + 0.16 * Math.exp(-(t - at) / 0.7)));
  const rain = (t: number): number => Math.pow(ramp(falls - 0.4, falls + 0.15, t), 1.5) * Math.exp(-Math.max(0, t - falls - 0.1) / lerp(0.38, 0.62, power));
  const splash = paint({
    seconds,
    rate: RATE,
    seed: seed * 11 + 3,
    level: (f, t) => burst(t) * peakAt(f, lerp(620, 330, power), 2.4, 5.6) + 0.12 * rain(t) * peakAt(f, 1900, 3.5, 5),
    flicker: { depth: 3.6, shared: 0.35, slow: 0.25, fast: 0.012 },
    stroke: 512,
  });
  const out = new Float32Array(splash.length);
  mixInto(out, splash, 1);
  const body = loudest(splash);
  for (let i = 0; i < 3; i++) {
    tick(out, RATE, at + i * between(r, 0.004, 0.03), lerp(120, 58, power) * between(r, 0.8, 1.5), lerp(180, 420, power), body * lerp(1.4, 3.6, power), r);
  }
  // Shreds of water, then the shower.
  drops(out, seconds, (t) => 900 * Math.exp(-Math.pow((t - at - 0.16) / 0.2, 2)) + 2300 * rain(t), 3200, body * 0.1, r);
  happen(seconds, (t) => 90 * burst(t), 90, r, (t) => {
    bubble(out, RATE, t, bubbleSize(r, 1.9, 20), body * 0.34 * Math.exp(bell(r) * 0.5), between(r, 0.02, 0.16));
  });
  happen(seconds, (t) => 130 * rain(t), 130, r, (t) => {
    bubble(out, RATE, t, bubbleSize(r, 1.2, 4.5), body * 0.2 * Math.exp(bell(r) * 0.5), between(r, 0.02, 0.16));
  });
  // It streams down the rock afterwards.
  happen(seconds, (t) => 90 * ramp(falls, falls + 0.5, t), 90, r, (t) => {
    bubble(out, RATE, t, bubbleSize(r, 0.8, 3.2), body * 0.1 * Math.exp(bell(r) * 0.6), between(r, 0.02, 0.12));
  });
  cutBelow(out, RATE, 28);
  soften(out, RATE, 0.002, 0.9);
  return level([out], RATE);
}

/** Swell that rises and falls between rocks without breaking: gulps and gurgles in the cracks. */
export function lap(seed: number): Sound {
  const r = chance(seed);
  const seconds = 4.2;
  const top = between(r, 1.0, 1.5);
  const swell = (t: number): number => Math.pow(ramp(0, top, t), 1.3) * (1 - ramp(top + 0.3, seconds, t));
  const hollow = betweenLog(r, 190, 360);
  const water = paint({
    seconds,
    rate: RATE,
    seed: seed * 13 + 4,
    level: (f, t) => swell(t) * (0.9 * hill(f, hollow * (1 + 0.5 * ramp(0, top, t)), 0.55) + peakAt(f, 900, 3, 5.5) * 0.7),
    flicker: { depth: 4.6, shared: 0.3, slow: 0.45, fast: 0.02 },
  });
  const out = new Float32Array(water.length);
  mixInto(out, water, 0.8);
  const body = loudest(water);
  happen(seconds, (t) => 34 * swell(t), 34, r, (t) => {
    const size = bubbleSize(r, 2.6, 26);
    bubble(out, RATE, t, size, body * 0.8 * Math.pow(size / 6, 0.4) * Math.exp(bell(r) * 0.5), between(r, 0.08, 0.32));
  });
  drops(out, seconds, (t) => 130 * swell(t), 130, body * 0.24, r);
  cutBelow(out, RATE, 45);
  soften(out, RATE, 0.05, 0.8);
  return level([out], RATE);
}

/** All the waves that break along the coast, too many and too far to tell apart. */
export function coastRoar(seed: number): Sound {
  const rate = 16000;
  const ear = (own: number): Float32Array<ArrayBuffer> => {
    const a = paint({
      seconds: 24,
      rate,
      seed: seed + own,
      level: (f) => peakAt(f, 210, 3.2, 4.4),
      flicker: { depth: 2.2, shared: 0.45, slow: 3.2, fast: 0.1 },
      loop: true,
      stroke: 2048,
    });
    cutAbove(a, rate, 5200);
    return a;
  };
  return level([ear(1), ear(2)], rate, true);
}

/** One drop that falls from a cave's roof into still water. */
export function drip(seed: number): Sound {
  const r = chance(seed);
  const out = new Float32Array(Math.floor(RATE * 0.5));
  tick(out, RATE, 0.004, between(r, 3500, 6500), 3, 0.25, r);
  // The bubble closes a few hundredths after the splash, and its note climbs.
  const late = between(r, 0.014, 0.034);
  const size = betweenLog(r, 1.5, 3.4);
  bubble(out, RATE, late, size, 1, between(r, 0.12, 0.3));
  if (r() < 0.5) bubble(out, RATE, late + between(r, 0.03, 0.09), size * between(r, 0.6, 0.9), 0.4, 0.15);
  soften(out, RATE, 0.001, 0.05);
  return level([out], RATE);
}

/** Loudness of the busiest stretch, to size the small events against. */
function loudest(a: Float32Array): number {
  const span = 4410;
  let top = 0;
  for (let from = 0; from + span <= a.length; from += span) {
    let sum = 0;
    for (let i = from; i < from + span; i++) sum += a[i] * a[i];
    top = Math.max(top, sum / span);
  }
  return Math.sqrt(top);
}
