import { float, inverseSqrt, max, min, pow, smoothstep } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { LIGHT } from '../core/device.js';

/**
 * How the plants of real maps thin out with distance. They are never switched off: from `full` metres on, fewer and fewer
 * of them are drawn, always the same ones, and those that stay grow wider to cover for the rest. At that size nobody can
 * tell one plant from two, and the hillside keeps its cover, its colour and its outline against the sky. It is the
 * "stochastic simplification" of Cook, Halstead, Planck and Ryu (2007). By `end` only the ground is left, which is painted
 * with the same plants seen from above (`canopyAt` in layeredRock.ts).
 */
export interface Thinning {
  full: number;
  power: number;
  widest: number;
  end: number;
}

/** Phones thin them out sooner. */
const SEEN = LIGHT ? 0.6 : 1;
const SCRUB: Thinning = { full: 110 * SEEN, power: 1.25, widest: 2.2, end: 1100 * SEEN };
export const THINNING = {
  shrub: SCRUB,
  upright: SCRUB,
  // The ground under grass has its same colour: here fewer plants may well leave some of it uncovered.
  meadow: { full: 28 * SEEN, power: 1.05, widest: 1.45, end: 320 * SEEN },
  plume: { full: 30 * SEEN, power: 1.2, widest: 1.6, end: 170 * SEEN },
  fern: { full: 45 * SEEN, power: 1.1, widest: 2.1, end: 300 * SEEN },
  flower: { full: 45 * SEEN, power: 0.9, widest: 1.4, end: 170 * SEEN },
  groundcover: { full: 20 * SEEN, power: 1.2, widest: 1.5, end: 60 * SEEN },
} satisfies Record<string, Thinning>;

/** Plants on their way out shrink: those ranked up to this much above the share still show. */
const LEAVING = 1.25;

const shareAt = (t: Thinning, distance: number): number => Math.min(1, Math.pow(t.full / Math.max(distance, 1), t.power));

/** Twin of `shareAt` for one plant. `size`: 1 while it is drawn, 0 once it is gone; `wide`: how much broader it grows. */
export function thinned(
  t: Thinning,
  distance: Node<'float'>,
  rank: Node<'float'>,
): { size: Node<'float'>; wide: Node<'float'> } {
  const share = min(pow(float(t.full).div(max(distance, 1.0)), t.power), 1.0);
  return {
    size: smoothstep(share.mul(LEAVING), share, rank).mul(smoothstep(t.end, t.end * 0.75, distance)),
    wide: min(inverseSqrt(share), t.widest),
  };
}

const BINS = 256;

/** Four numbers for each plant in every list but the last. */
export interface PlantArrays {
  posYaw: Float32Array;
  normalAO: Float32Array;
  /** The rank, 0-1, comes last of each four. */
  colony: Float32Array;
  /** Height above the bare ground, once known. Not a number: the plant stays put when the ground is sculpted. */
  above?: Float32Array;
}

/** Plants in order of rank, so that a share of them is simply the first so many. */
export interface Ranked extends PlantArrays {
  /** How many have a rank below n / BINS. */
  below: Uint32Array;
}

export function rankPlants(plants: PlantArrays, count: number): Ranked {
  const { posYaw, normalAO, colony, above } = plants;
  const below = new Uint32Array(BINS + 1);
  const bin = (i: number): number => Math.min(BINS - 1, Math.floor(colony[i * 4 + 3] * BINS));
  for (let i = 0; i < count; i++) below[bin(i) + 1]++;
  for (let b = 0; b < BINS; b++) below[b + 1] += below[b];
  const next = below.slice();
  const out: Ranked = {
    posYaw: new Float32Array(count * 4),
    normalAO: new Float32Array(count * 4),
    colony: new Float32Array(count * 4),
    above: above && new Float32Array(count),
    below,
  };
  for (let i = 0; i < count; i++) {
    const place = next[bin(i)]++;
    const to = place * 4;
    if (above) out.above![place] = above[i];
    for (let k = 0; k < 4; k++) {
      out.posYaw[to + k] = posYaw[i * 4 + k];
      out.normalAO[to + k] = normalAO[i * 4 + k];
      out.colony[to + k] = colony[i * 4 + k];
    }
  }
  return out;
}

/** Plants to draw when the nearest of them is `distance` metres away. */
export const drawnAt = (below: Uint32Array, t: Thinning, distance: number): number =>
  distance > t.end ? 0 : below[Math.min(BINS, Math.ceil(shareAt(t, distance) * LEAVING * BINS))];
