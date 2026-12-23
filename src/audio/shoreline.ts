import { breakingAt, type CoastField } from '../scene/CoastalWaves.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';

/** A stretch of coast that is heard from one point. */
export interface ShorePlace {
  /** Where waves topple, where they run up loose ground, or where they rise and fall against rock. */
  kind: 'breaker' | 'beach' | 'rocks';
  cell: number;
  x: number;
  z: number;
  /** Metres of coast it stands for. */
  span: number;
  /** Beach: 0 sand, 1 cobbles. */
  stones: number;
}

/** What the sea is like: wind near the ground (see `WeatherValues`) and height of the waves. */
export interface SeaState {
  wind: number;
  height: number;
}

/** Metres: beyond this waves are no longer told apart (see `coastPower`). */
export const SHORE_REACH = 210;
/** Height of the sea over depth from which a wave topples, for waves of ordinary size. */
const TOPPLES = 0.45;
const ORDINARY = 0.8;

const cellX = (c: CoastField, n: number): number => c.start + (n % c.n) * c.cell;
const cellZ = (c: CoastField, n: number): number => c.start + Math.floor(n / c.n) * c.cell;

const topples = (c: CoastField, n: number, sea: SeaState): number =>
  (breakingAt(c.depth[n], c.energy[n], sea.wind, sea.height).height * ORDINARY) / Math.max(c.depth[n], 0.12);

const isShore = (c: CoastField, n: number): boolean =>
  c.depth[n] <= 0.1 &&
  c.energy[n] > 0.02 &&
  (c.depth[n - 1] > 0.1 || c.depth[n + 1] > 0.1 || c.depth[n - c.n] > 0.1 || c.depth[n + c.n] > 0.1);

/**
 * The coast around a point, as a few places: close together near the listener, farther apart with distance, as ears
 * tell them apart. Those of `before` that still serve are kept, so that sounds don't jump about.
 */
export function shoreNear(coast: CoastField, world: KarstSDFWorld, x: number, z: number, sea: SeaState, before: Iterable<ShorePlace>): ShorePlace[] {
  const breaking: { n: number; far: number }[] = [];
  const shore: { n: number; far: number }[] = [];
  const at = (v: number): number => Math.round((v - coast.start) / coast.cell);
  const cells = Math.ceil(SHORE_REACH / coast.cell);
  for (let j = Math.max(1, at(z) - cells); j <= Math.min(coast.n - 2, at(z) + cells); j++) {
    for (let i = Math.max(1, at(x) - cells); i <= Math.min(coast.n - 2, at(x) + cells); i++) {
      const n = j * coast.n + i;
      const far = Math.hypot(coast.start + i * coast.cell - x, coast.start + j * coast.cell - z);
      if (far > SHORE_REACH) continue;
      const depth = coast.depth[n];
      if (depth > 0.15) {
        if (depth > 9 || coast.energy[n] < 0.03) continue;
        const rel = topples(coast, n, sea);
        if (rel > TOPPLES * 0.86 && rel < TOPPLES * 1.35) breaking.push({ n, far });
      } else if (isShore(coast, n)) shore.push({ n, far });
    }
  }

  const out: ShorePlace[] = [];
  const kept = new Map([...before].map((p) => [p.cell, p]));
  const choose = (from: { n: number; far: number }[], most: number, gap: (far: number) => number, make: (n: number, span: number) => ShorePlace): void => {
    // Those in use go first, then the nearest.
    from.sort((a, b) => Number(kept.has(b.n)) - Number(kept.has(a.n)) || a.far - b.far);
    const chosen: ShorePlace[] = [];
    for (const { n, far } of from) {
      if (chosen.length >= most) break;
      const span = gap(far);
      const [px, pz] = [cellX(coast, n), cellZ(coast, n)];
      if (chosen.some((p) => Math.hypot(p.x - px, p.z - pz) < Math.max(span, p.span) * 0.9)) continue;
      chosen.push({ ...(kept.get(n) ?? make(n, span)), span });
    }
    out.push(...chosen);
  };
  choose(breaking, 9, (far) => Math.max(13, far * 0.5), (cell, span) => ({ kind: 'breaker', cell, x: cellX(coast, cell), z: cellZ(coast, cell), span, stones: 0 }));
  choose(shore, 9, (far) => Math.max(9, far * 0.5), (cell, span) => {
    const [px, pz] = [cellX(coast, cell), cellZ(coast, cell)];
    return { kind: loose(world, px, pz) ? 'beach' : 'rocks', cell, x: px, z: pz, span, stones: world.land ? 1 : 0 };
  });
  return out;
}

/** Whether waves run up here or meet rock. */
function loose(world: KarstSDFWorld, x: number, z: number): boolean {
  if (world.land) return Math.max(world.land.beach(x, z), world.land.beach(x + 4, z), world.land.beach(x - 4, z), world.land.beach(x, z + 4), world.land.beach(x, z - 4)) > 0.45;
  let steepest = 0;
  for (const [dx, dz] of [[5, 0], [-5, 0], [0, 5], [0, -5]]) steepest = Math.max(steepest, world.sampleBaseHeight2D(x + dx, z + dz));
  return steepest < 2.4;
}

/** Loudness of a breaker a metre from it, decibels: some 74 at ten metres for a wave of one metre. */
export const breakerLoudness = (height: number): number => 94 + 22 * Math.log10(Math.max(0.08, height));

export interface CoastPower {
  /** Loudness at the listener, decibels. */
  loud: number;
  /** Where most of it comes from. */
  x: number;
  z: number;
  far: number;
}

/** The rest of the coast, beyond the reach of `shoreNear`, seen towards four sides (+x, +z, -x, -z). */
export function coastPower(coast: CoastField, x: number, z: number, height: number, sea: SeaState): CoastPower[] {
  const step = 3;
  const sum = [0, 1, 2, 3].map(() => ({ p: 0, x: 0, z: 0 }));
  for (let j = 1; j < coast.n - 1; j += step) {
    for (let i = 1; i < coast.n - 1; i += step) {
      const n = j * coast.n + i;
      const depth = coast.depth[n];
      if (depth <= 0.15 || depth > 9 || coast.energy[n] < 0.03) continue;
      const rel = topples(coast, n, sea);
      if (rel < TOPPLES * 0.86 || rel > TOPPLES * 1.35) continue;
      const [dx, dz] = [coast.start + i * coast.cell - x, coast.start + j * coast.cell - z];
      const flat = Math.hypot(dx, dz);
      const near = Math.min(1, Math.max(0, (flat - SHORE_REACH * 0.55) / (SHORE_REACH * 0.45)));
      if (near <= 0) continue;
      const loud = breakerLoudness(depth * rel) + 10 * Math.log10((coast.cell * step) / 15) - 4;
      const p = (near * Math.pow(10, loud / 10)) / (flat * flat + height * height + 1);
      for (let k = 0; k < 4; k++) {
        const side = Math.max(0, (k % 2 ? dz : dx) * (k < 2 ? 1 : -1)) / Math.max(1, flat);
        const s = sum[k];
        const w = p * side * side;
        s.p += w;
        s.x += w * dx;
        s.z += w * dz;
      }
    }
  }
  return sum.map((s, k) => {
    if (s.p <= 0) return { loud: -40, x: x + (k % 2 ? 0 : k ? -300 : 300), z: z + (k % 2 ? (k > 1 ? -300 : 300) : 0), far: 300 };
    const [dx, dz] = [s.x / s.p, s.z / s.p];
    return { loud: 10 * Math.log10(s.p), x: x + dx, z: z + dz, far: Math.hypot(dx, dz, height) };
  });
}
