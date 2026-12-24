import { ridged2D3 } from '../sdf/karstNoise.js';
import { bumps, clamp, distanceTo, type Ground, heightAt, lerp, ramp, resample, weather, wobble } from './geology.js';

/** Pieces of landscape that one draws or places, and that come out as if water, waves and time had made them. */
export type LandformKind = 'range' | 'mountain' | 'headland' | 'island' | 'cove' | 'valley';

export interface Landform {
  kind: LandformKind;
  /** World points (x, z) of the stroke; a single one where something is placed. */
  path: [number, number][];
  /** Metres from the middle to the foot. */
  size: number;
  /** Metres of the highest point over the sea, or of the valley's walls. */
  height: number;
  /** 0-1: from soft hills to bare crags. */
  rough: number;
  /** Another number, another one of its kind. */
  seed: number;
  /** Direction in which the beds of the rock run, radians. */
  strike: number;
}

export interface Shaped {
  /** The new ground of the piece that changes, on the grid of the world. */
  ground: Ground;
  /** Where in the world's grid it goes. */
  ix: number;
  iz: number;
}

interface Piece {
  g: Ground;
  ix: number;
  iz: number;
}

/** The part of the world around a stroke, and some room beside it. */
function around(world: Ground, path: [number, number][], reach: number): Piece {
  let [x0, x1, z0, z1] = [1e9, -1e9, 1e9, -1e9];
  for (const [x, z] of path) {
    x0 = Math.min(x0, x - reach);
    x1 = Math.max(x1, x + reach);
    z0 = Math.min(z0, z - reach);
    z1 = Math.max(z1, z + reach);
  }
  // In steps of eight, so that the coarse grids end on the same points.
  const from = (v: number, start: number): number => Math.max(0, Math.floor((v - start) / world.cell / 8) * 8);
  const ix = from(x0, world.x0);
  const iz = from(z0, world.z0);
  const w = Math.min(world.w - ix, Math.ceil((x1 - world.x0) / world.cell / 8) * 8 - ix + 1);
  const h = Math.min(world.h - iz, Math.ceil((z1 - world.z0) / world.cell / 8) * 8 - iz + 1);
  const y = new Float32Array(Math.max(0, w) * Math.max(0, h));
  for (let j = 0; j < h; j++) y.set(world.y.subarray((iz + j) * world.w + ix, (iz + j) * world.w + ix + w), j * w);
  return { g: { w, h, cell: world.cell, x0: world.x0 + ix * world.cell, z0: world.z0 + iz * world.cell, y }, ix, iz };
}

/** Metres to a stroke and how far along it, 0-1, is the nearest point. */
function nearest(path: [number, number][], x: number, z: number): [number, number] {
  if (path.length === 1) return [Math.hypot(x - path[0][0], z - path[0][1]), 0.5];
  let best = 1e18;
  let along = 0;
  let gone = 0;
  let where = 0;
  for (let i = 1; i < path.length; i++) {
    const [ax, az] = path[i - 1];
    const dx = path[i][0] - ax;
    const dz = path[i][1] - az;
    const len2 = dx * dx + dz * dz || 1e-9;
    const t = clamp(((x - ax) * dx + (z - az) * dz) / len2, 0, 1);
    const ex = x - ax - dx * t;
    const ez = z - az - dz * t;
    const d = ex * ex + ez * ez;
    const len = Math.sqrt(len2);
    if (d < best) {
      best = d;
      where = gone + len * t;
    }
    gone += len;
  }
  along = gone > 0 ? where / gone : 0;
  return [Math.sqrt(best), along];
}

/** Everything fades towards the rim of the world, which has to meet what lies beyond. */
const HALF = 384;
const inWorld = (x: number, z: number): number => ramp(HALF - 3, HALF - 40, Math.max(Math.abs(x), Math.abs(z)));

/** Metres a point is pushed aside, so that no outline is a circle or a straight line. */
function pushed(x: number, z: number, by: number, size: number, seed: number): [number, number] {
  return [
    x + wobble(x, z, size, seed) * by + wobble(x, z, size * 0.31, seed + 5) * by * 0.35,
    z + wobble(x, z, size, seed + 9) * by + wobble(x, z, size * 0.31, seed + 13) * by * 0.35,
  ];
}

/** Level under which nothing is rained on: a little below the waves. */
const SEABED = -1.5;

interface Rising {
  /** 0-1: outline and shape of what comes up. */
  lift: (x: number, z: number) => number;
  height: number;
  rough: number;
  seed: number;
  /** How deep streams cut, and how much the ground keeps coming up meanwhile, metres a step. */
  cut: number;
  rise: number;
  /** Steps on each grid, from the coarse one to that of the world. */
  turns: [number, number, number];
  /** Share of the height that sinks at the end: the sea walks into the valleys. */
  sink: number;
}

/** Raises land and lets it weather: coarse first, for the large valleys, and then finer. Returns the new heights. */
function raise(g: Ground, r: Rising): Float32Array {
  let extra: Ground | null = null;
  for (const [i, step] of [4, 2, 1].entries()) {
    if (r.turns[i] === 0) continue;
    const base = step === 1 ? g : resample(g, g.cell * step);
    const n = base.y.length;
    const now: Ground = { ...base, y: new Float32Array(n) };
    const fixed = new Uint8Array(n);
    const rise = new Float32Array(n);
    const steepest = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const x = base.x0 + (k % base.w) * base.cell;
      const z = base.z0 + Math.floor(k / base.w) * base.cell;
      const u = r.lift(x, z);
      const floor = Math.max(base.y[k], SEABED);
      const rolling = (wobble(x, z, 64, r.seed + 1) * 0.1 + wobble(x, z, 23, r.seed + 2) * 0.05) * r.height * Math.min(1, u * 3);
      const grown = extra ? heightAt(extra, x, z) : u * r.height * 1.2 + rolling;
      // Without unevenness water runs down side by side and never gathers into gullies.
      const uneven = bumps(x, z, base.cell * 2.3, r.seed + i) * 0.34 + bumps(x, z, base.cell * 5.1, r.seed + i + 7) * 0.5;
      now.y[k] = floor + grown + uneven * base.cell * Math.min(1, u * 4) * (r.rise > 0 ? 1 : 0.35);
      fixed[k] = u <= 0 ? 1 : 0;
      rise[k] = Math.min(1, u * 1.6) * r.rise;
      // Hard and soft bands of rock: some stand as walls, others lie as slopes.
      const hard = 0.5 + 0.32 * wobble(x, z, 46, r.seed + 3) + 0.26 * bumps(x, z, 15, r.seed + 4) + 0.12 * bumps(x, z, 6.5, r.seed + 6);
      steepest[k] = lerp(0.42, 0.9, r.rough) + lerp(0.12, 2.1, r.rough) * ramp(0.3, 0.8, hard);
    }
    weather(now, { old: Float32Array.from(base.y, (v) => Math.max(v, SEABED)), fixed, rise, steps: r.turns[i], cut: r.cut, steepest, soft: lerp(0.24, 0.07, r.rough) * (step === 1 ? 0.6 : 1) });
    for (let k = 0; k < n; k++) now.y[k] -= Math.max(base.y[k], SEABED);
    extra = now;
  }
  // As high as asked for, whatever the rain has left of it.
  const tall = Float32Array.from(extra!.y).sort();
  const top = tall[Math.floor(tall.length * 0.9985)];
  const s = clamp((r.height * (1 + r.sink)) / Math.max(top, 1), 0.6, 1.8);
  const out = new Float32Array(g.y.length);
  for (let k = 0; k < out.length; k++) {
    const e = extra!.y[k] * s;
    // Only what is new sinks, and never under the ground there was.
    out[k] = Math.max(g.y[k], SEABED) + Math.max(0, e - r.height * r.sink * (g.y[k] < 0.35 ? 1 : 0));
  }
  return out;
}

/**
 * What the sea does to new land: cliffs where the waves reach it, a platform of rock at their feet and, on the seabed, a
 * slope down to the depths there were. `reach`: metres that the waves have eaten.
 */
function byTheSea(g: Ground, y: Float32Array, reach: number, seed: number, strike: number): void {
  const land = (k: number): boolean => y[k] > 0.35;
  const toSea = distanceTo(g, (k) => !land(k) && g.y[k] < 0.35);
  const cs = Math.cos(strike);
  const sn = Math.sin(strike);
  for (let k = 0; k < y.length; k++) {
    if (!land(k) || g.y[k] > 0.35) continue;
    const x = g.x0 + (k % g.w) * g.cell;
    const z = g.z0 + Math.floor(k / g.w) * g.cell;
    // Soft beds are eaten sooner: narrow inlets along them, with spurs in between.
    const across = x * cs + z * sn;
    const along = z * cs - x * sn;
    const beds = bumps(across, along * 0.16, 8.5, seed + 21) * 0.5 + bumps(across, along * 0.22, 23, seed + 27) * 0.5;
    const eaten = reach * (0.62 + 0.5 * wobble(x, z, 70, seed + 31) + 0.62 * beds);
    const d = toSea[k];
    if (d >= eaten + 3.5) continue;
    const foot = lerp(-1.6, 1.5, clamp(d / Math.max(eaten, 1), 0, 1)) + bumps(x, z, 5, seed + 37) * 0.7;
    y[k] = Math.min(y[k], lerp(foot, y[k], ramp(eaten, eaten + 3.5, d)));
  }
  const toLand = distanceTo(g, (k) => y[k] > 0.35);
  for (let k = 0; k < y.length; k++) {
    if (y[k] > 0.35 || g.y[k] > 0.35) continue;
    const x = g.x0 + (k % g.w) * g.cell;
    const z = g.z0 + Math.floor(k / g.w) * g.cell;
    const shelf = -0.5 - toLand[k] * (0.24 + 0.1 * wobble(x, z, 30, seed + 41)) + bumps(x, z, 9, seed + 43) * 1.3;
    // It runs out before the edge of what is being worked on.
    const [i, j] = [k % g.w, Math.floor(k / g.w)];
    const rim = ramp(0, 9, Math.min(i, j, g.w - 1 - i, g.h - 1 - j));
    y[k] = lerp(g.y[k], Math.max(g.y[k], Math.min(shelf, 0.3)), rim);
  }
}

function range(g: Ground, f: Landform): Float32Array {
  const long = f.path.reduce((s, p, i) => (i ? s + Math.hypot(p[0] - f.path[i - 1][0], p[1] - f.path[i - 1][1]) : 0), 0);
  const lift = (x: number, z: number): number => {
    const [px, pz] = pushed(x, z, f.size * 0.3, f.size * 1.5, f.seed);
    const [d, t] = nearest(f.path, px, pz);
    const r = d / f.size;
    if (r >= 1) return 0;
    // Peaks and saddles, and both ends come down.
    const peaks = long > 1 ? 0.8 + 0.34 * wobble(t * long, f.seed * 3, 95, f.seed + 2) : 1;
    const ends = long > 1 ? 0.55 + 0.45 * ramp(0, 0.24, t) * ramp(1, 0.76, t) : 1;
    // Steep on top, and long skirts that run out into the land around.
    const body = Math.pow(1 - r, lerp(1.3, 1.1, f.rough)) * ramp(1, 0.76, r);
    return body * peaks * ends * inWorld(x, z);
  };
  const y = raise(g, { lift, height: f.height, rough: f.rough, seed: f.seed, cut: lerp(0.22, 0.5, f.rough), rise: 0.5, turns: [14, 9, 5], sink: 0.05 });
  byTheSea(g, y, f.size * 0.1 + 5, f.seed, f.strike);
  return y;
}

/** High ground with a flat top that ends in walls. */
function tableland(g: Ground, f: Landform, inside: (x: number, z: number) => number): Float32Array {
  const cs = Math.cos(f.strike);
  const sn = Math.sin(f.strike);
  // The beds dip: one side stands higher than the other.
  const lean = f.seed * 2.4;
  const [mx, mz] = f.path[Math.floor(f.path.length / 2)];
  const lift = (x: number, z: number): number => {
    const u = inside(x, z);
    if (u <= 0) return 0;
    const tilt = clamp(((x - mx) * Math.cos(lean) + (z - mz) * Math.sin(lean)) / (f.size * 2.4), -0.5, 0.5);
    const roll = 0.86 + 0.13 * wobble(x, z, 85, f.seed + 4) + tilt * 0.5;
    return ramp(0, 0.16, u) * roll * inWorld(x, z);
  };
  const y = raise(g, { lift, height: f.height, rough: f.rough, seed: f.seed, cut: lerp(0.05, 0.16, f.rough), rise: 0, turns: [0, 7, 3], sink: 0.05 });
  // Clefts in the rim, along the beds.
  for (let k = 0; k < y.length; k++) {
    if (y[k] < 6 || g.y[k] > y[k] - 4) continue;
    const x = g.x0 + (k % g.w) * g.cell;
    const z = g.z0 + Math.floor(k / g.w) * g.cell;
    const u = inside(x, z);
    if (u > 0.5) continue;
    const across = x * cs + z * sn;
    const along = z * cs - x * sn;
    const cleft = ramp(0.62, 0.86, ridged2D3(across / 26 + f.seed, along / 90 + f.seed * 0.7));
    y[k] = lerp(y[k], Math.max(g.y[k], y[k] * 0.35), cleft * ramp(0.5, 0.1, u) * (0.45 + 0.5 * f.rough));
  }
  byTheSea(g, y, f.size * 0.09 + 5, f.seed, f.strike);
  return y;
}

function headland(g: Ground, f: Landform): Float32Array {
  const inside = (x: number, z: number): number => {
    const [px, pz] = pushed(x, z, f.size * 0.34, f.size * 1.15, f.seed);
    const [d, t] = nearest(f.path, px, pz);
    // It narrows towards its tip.
    const wide = f.size * lerp(1.0, 0.62, f.path.length > 1 ? t : 0.5);
    return clamp(1 - d / wide, 0, 1);
  };
  return tableland(g, f, inside);
}

function island(g: Ground, f: Landform): Float32Array {
  const [cx, cz] = f.path[0];
  const rnd = (n: number): number => {
    const v = Math.sin(f.seed * 91.7 + n * 47.3) * 43758.5453;
    return v - Math.floor(v);
  };
  // A main body, a second one leaning on it, and stacks that the sea has cut off.
  const lean = rnd(1) * Math.PI * 2;
  const bodies: [number, number, number][] = [
    [cx, cz, f.size * 0.7],
    [cx + Math.cos(lean) * f.size * 0.5, cz + Math.sin(lean) * f.size * 0.5, f.size * 0.42],
  ];
  const y = tableland(g, f, (x, z) => {
    const [px, pz] = pushed(x, z, f.size * 0.3, f.size * 0.9, f.seed);
    let u = 0;
    for (const [bx, bz, r] of bodies) u = Math.max(u, 1 - Math.hypot(px - bx, (pz - bz) * 1.12) / r);
    return clamp(u, 0, 1);
  });
  for (let i = 0; i < 5; i++) {
    const a = lean + 0.7 + rnd(i + 2) * 4.6;
    const away = f.size * (0.78 + 0.3 * rnd(i + 12));
    const r = 4 + rnd(i + 22) * f.size * 0.09;
    const tall = f.height * (0.2 + 0.55 * rnd(i + 32) * rnd(i + 33));
    pillar(g, y, cx + Math.cos(a) * away, cz + Math.sin(a) * away, r, tall, f.seed + i);
  }
  return y;
}

/** A stack: a stump of the cliffs that were there. */
function pillar(g: Ground, y: Float32Array, cx: number, cz: number, r: number, tall: number, seed: number): void {
  const reach = r * 2.6;
  for (let j = Math.max(0, Math.floor((cz - reach - g.z0) / g.cell)); j < Math.min(g.h, (cz + reach - g.z0) / g.cell); j++) {
    for (let i = Math.max(0, Math.floor((cx - reach - g.x0) / g.cell)); i < Math.min(g.w, (cx + reach - g.x0) / g.cell); i++) {
      const x = g.x0 + i * g.cell;
      const z = g.z0 + j * g.cell;
      const [px, pz] = pushed(x, z, r * 0.7, r * 2.2, seed);
      const d = Math.hypot(px - cx, pz - cz) / r;
      if (d > 2.4) continue;
      const k = j * g.w + i;
      const top = tall * (0.82 + 0.3 * bumps(x, z, 5, seed)) * inWorld(x, z);
      const stone = d < 1 ? lerp(top, 1.2, ramp(0.62, 1, d)) : lerp(1.2, -5, ramp(1, 2.4, d));
      y[k] = Math.max(y[k], stone);
    }
  }
}

function cove(g: Ground, f: Landform, world: Ground): Float32Array {
  const [cx, cz] = f.path[0];
  // Which way is the open sea?
  let best = -1e9;
  let way = 0;
  for (let a = 0; a < 48; a++) {
    const t = (a / 48) * Math.PI * 2;
    let sea = 0;
    for (let d = 10; d < 260; d += 10) sea += heightAt(world, cx + Math.cos(t) * d, cz + Math.sin(t) * d) < -0.5 ? 1 - d / 420 : -0.5;
    if (sea > best) {
      best = sea;
      way = t;
    }
  }
  const [ox, oz] = [Math.cos(way), Math.sin(way)];
  let toSea = 0;
  while (toSea < 240 && heightAt(world, cx + ox * toSea, cz + oz * toSea) > -2.5) toSea += 4;
  const y = Float32Array.from(g.y);
  for (let k = 0; k < y.length; k++) {
    const x = g.x0 + (k % g.w) * g.cell;
    const z = g.z0 + Math.floor(k / g.w) * g.cell;
    const [px, pz] = pushed(x, z, f.size * 0.3, f.size * 0.85, f.seed);
    const out = (px - cx) * ox + (pz - cz) * oz;
    const side = Math.abs((pz - cz) * ox - (px - cx) * oz);
    // A horseshoe: round inland, and opening towards the sea.
    const mouth = f.size * (1 + 0.55 * ramp(0, Math.max(toSea, f.size), out) - 0.16 * ramp(0, f.size * 0.7, out));
    const d = out < 0 ? Math.hypot(out * 1.12, side) / f.size : side / mouth;
    if (d > 1.3 || out > toSea + f.size * 1.6) continue;
    // Level sand behind, sloping into the water.
    const sand = clamp(1.2 - (out + f.size * 0.2) * (5.4 / f.size), -4.4, 3.6) + wobble(x, z, 38, f.seed + 6) * 0.35;
    // Broken walls, and fallen earth and stones at their foot.
    const clefts = wobble(x, z, 26, f.seed + 8) * 0.12 + wobble(x, z, 9, f.seed + 10) * 0.05;
    const foot = sand + ramp(0.66, 0.98, d) * f.size * 0.08 * (1 + wobble(x, z, 20, f.seed + 12));
    const cut = lerp(foot, Math.max(g.y[k], foot), ramp(0.9 + clefts, 1.12 + clefts * 1.4, d));
    if (g.y[k] > sand) y[k] = lerp(g.y[k], Math.min(g.y[k], cut), inWorld(x, z));
    else y[k] = lerp(g.y[k], sand, ramp(1, 0.6, d) * ramp(f.size * 1.5, f.size * 0.5, out) * inWorld(x, z));
  }
  return y;
}

function valley(g: Ground, f: Landform): Float32Array {
  const y = Float32Array.from(g.y);
  const path = f.path;
  const from = heightAt(g, path[0][0], path[0][1]);
  const to = heightAt(g, path[path.length - 1][0], path[path.length - 1][1]);
  // Water runs down: from the higher end to the lower one, steep at first and then ever less.
  const [high, low] = from >= to ? [from, to] : [to, from];
  const down = (t: number): number => (from >= to ? t : 1 - t);
  const depth = f.height;
  const bedAt = (t: number): number => {
    const q = down(t);
    const natural = lerp(high, low, 1 - Math.pow(1 - q, 1.7));
    return Math.max(natural - depth * ramp(0, 0.35, q), Math.min(low, natural));
  };
  // Its walls on a coarser grid: finer, they would be combed with gullies.
  const c = resample(g, g.cell * 2);
  const before = Float32Array.from(c.y);
  const fixed = new Uint8Array(c.y.length);
  const steepest = new Float32Array(c.y.length);
  const near = new Float32Array(c.y.length);
  for (let k = 0; k < c.y.length; k++) {
    const x = c.x0 + (k % c.w) * c.cell;
    const z = c.z0 + Math.floor(k / c.w) * c.cell;
    const [px, pz] = pushed(x, z, f.size * 0.2, 70, f.seed);
    const [d, t] = nearest(path, px, pz);
    const q = down(t);
    near[k] = d / (f.size * lerp(0.5, 1.05, q));
    const floor = lerp(2.2, f.size * 0.17, q * q) * (1 + 0.5 * wobble(x, z, 45, f.seed + 8));
    fixed[k] = d < floor || near[k] >= 1 ? 1 : 0;
    if (d < floor) c.y[k] = Math.min(c.y[k], bedAt(t) + d * 0.04);
    const hard = 0.5 + 0.4 * wobble(x, z, 40, f.seed + 3) + 0.2 * bumps(x, z, 14, f.seed + 5);
    steepest[k] = lerp(0.4, 0.75, f.rough) + lerp(0.2, 1.5, f.rough) * ramp(0.4, 0.8, hard);
  }
  weather(c, { fixed, rise: new Float32Array(c.y.length), steps: 6, cut: 0.35, steepest, soft: lerp(0.3, 0.1, f.rough) });
  for (let k = 0; k < c.y.length; k++) c.y[k] = Math.min(0, c.y[k] - before[k]) * ramp(1, 0.7, near[k]);
  for (let k = 0; k < y.length; k++) {
    const x = g.x0 + (k % g.w) * g.cell;
    const z = g.z0 + Math.floor(k / g.w) * g.cell;
    y[k] = g.y[k] + heightAt(c, x, z) * inWorld(x, z);
  }
  return y;
}

export function shapeLandform(world: Ground, f: Landform): Shaped {
  const reach = f.size * (f.kind === 'cove' ? 1.5 : f.kind === 'valley' ? 1.3 : 1.45) + 36;
  const path = f.kind === 'cove' ? ([f.path[0], [f.path[0][0] + f.size * 2.4, f.path[0][1] + f.size * 2.4], [f.path[0][0] - f.size * 2.4, f.path[0][1] - f.size * 2.4]] as [number, number][]) : f.path;
  const { g, ix, iz } = around(world, path, reach);
  const y =
    f.kind === 'range' || f.kind === 'mountain' ? range(g, f)
    : f.kind === 'headland' ? headland(g, f)
    : f.kind === 'island' ? island(g, f)
    : f.kind === 'cove' ? cove(g, f, world)
    : valley(g, f);
  return { ground: { ...g, y }, ix, iz };
}
