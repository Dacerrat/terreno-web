import type { BufferGeometry } from 'three';
import { random } from '../rocks/stoneMaterial.js';
import type { Paint } from '../sculpt/paint.js';
import type { RealLand } from '../sdf/realMap.js';
import { fieldAt, grassHeight, HAY, HEDGE, swardAt, valueNoiseAt, wildCover } from '../terrain/landCover.js';

/**
 * Where each clump of grass stands around the camera, cell by cell. Runs on the CPU, because the ground is a mesh that
 * can be sculpted; everything else about the grass happens on the GPU (see NearGrass.ts).
 */

/** Side of a cell, metres. Chunks of ground (48 m) are split evenly into them. */
export const CELL = 6;
const CHUNK = 48;
const SIDE = CHUNK / CELL;
/** Clumps are made and uploaded this many at a time; the densest cells take PAGES of them. */
export const PAGE = 256;
export const PAGES = 16;
/** Clumps on a square metre of thick meadow, right at one's feet. */
export const PER_M2 = ((PAGE * PAGES) / (CELL * CELL)) * 0.97;

/** 0-1: how well plants grow at a point of the ground, by its slope, height, shade and shape. */
export type Suitability = (x: number, y: number, z: number, ny: number, ao: number, curvature: number) => number;

/** Ground of one chunk with its triangles sorted into cells. */
export interface Ground {
  geometry: BufferGeometry;
  /** Triangles in order of cell, and where those of each cell start. */
  order: Uint32Array;
  start: Uint32Array;
}

export function sortTriangles(geometry: BufferGeometry, x0: number, z0: number): Ground {
  const pos = geometry.getAttribute('position').array;
  const idx = geometry.index!.array;
  const triangles = Math.floor(Math.min(idx.length, geometry.drawRange.count) / 3);
  const start = new Uint32Array(SIDE * SIDE + 1);
  const bins = new Uint16Array(triangles);
  const bin = (v: number): number => Math.min(SIDE - 1, Math.max(0, Math.floor(v / CELL)));
  for (let t = 0; t < triangles; t++) {
    const [a, b, c] = [idx[t * 3] * 3, idx[t * 3 + 1] * 3, idx[t * 3 + 2] * 3];
    bins[t] = bin((pos[a + 2] + pos[b + 2] + pos[c + 2]) / 3 - z0) * SIDE + bin((pos[a] + pos[b] + pos[c]) / 3 - x0);
    start[bins[t] + 1]++;
  }
  for (let k = 0; k < SIDE * SIDE; k++) start[k + 1] += start[k];
  const next = start.slice();
  const order = new Uint32Array(triangles);
  for (let t = 0; t < triangles; t++) order[next[bins[t]]++] = t;
  return { geometry, order, start };
}

/** Per triangle: how it is kept (-1 wild, else the tone of its field), hedge, openness, suitability and colour. */
const FACTS = 8;

/** The ground of one cell as grass sees it. */
export interface Soil {
  ground: Ground;
  tri: Uint32Array;
  /** Running total of clumps, triangle after triangle. */
  sum: Float32Array;
  facts: Float32Array;
  /** Clumps when it is at its densest. */
  count: number;
  minY: number;
  maxY: number;
  seed: number;
}

const tint = [0, 0, 0];

/** Reads the triangles of cell (ix, iz), counted from the corner of the editable square. */
export function readSoil(ground: Ground, land: RealLand, paint: Paint | null, suitability: Suitability, ix: number, iz: number): Soil {
  const g = ground.geometry;
  const pos = g.getAttribute('position').array;
  const nor = g.getAttribute('normal').array;
  const ao = g.getAttribute('aCavityAO').array;
  const curv = g.getAttribute('aCurvature').array;
  const idx = g.index!.array;
  const bin = (iz % SIDE) * SIDE + (ix % SIDE);
  const from = ground.start[bin];
  const n = ground.start[bin + 1] - from;
  const tri = new Uint32Array(n);
  const sum = new Float32Array(n);
  const facts = new Float32Array(n * FACTS);
  let kept = 0;
  let total = 0;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const t = ground.order[from + i] * 3;
    const [a, b, c] = [idx[t] * 3, idx[t + 1] * 3, idx[t + 2] * 3];
    const ny = (nor[a + 1] + nor[b + 1] + nor[c + 1]) / 3;
    if (ny < 0.5) continue;
    const x = (pos[a] + pos[b] + pos[c]) / 3;
    const y = (pos[a + 1] + pos[b + 1] + pos[c + 1]) / 3;
    const z = (pos[a + 2] + pos[b + 2] + pos[c + 2]) / 3;
    const suit = suitability(x, y, z, ny, (ao[idx[t]] + ao[idx[t + 1]] + ao[idx[t + 2]]) / 3, (curv[idx[t]] + curv[idx[t + 1]] + curv[idx[t + 2]]) / 3);
    if (suit < 0.05) continue;
    const [ux, uy, uz] = [pos[b] - pos[a], pos[b + 1] - pos[a + 1], pos[b + 2] - pos[a + 2]];
    const [vx, vy, vz] = [pos[c] - pos[a], pos[c + 1] - pos[a + 1], pos[c + 2] - pos[a + 2]];
    const area = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
    const f = kept * FACTS;
    let cover: number;
    const byHand = paint?.any ? paint.at(x, z) : 0;
    if (byHand === 0 && land.pasture(x, z) > 0.5) {
      const field = fieldAt(x, z);
      facts[f] = field.tone;
      facts[f + 1] = field.toHedge;
      cover = field.toHedge < HEDGE ? 0.35 : 1;
      facts[f + 2] = 1;
    } else {
      // Under closed scrub there is only litter with a few blades; its openings are full of grass.
      const wild = byHand ? paint!.cover(x, z, wildCover(x, z)) : wildCover(x, z);
      const open = Math.min(1, wild.glade * 1.7);
      facts[f] = -1;
      facts[f + 1] = 99;
      facts[f + 2] = open;
      cover = (0.34 + 0.66 * open) * (1 - 0.72 * wild.thick);
    }
    facts[f + 3] = suit;
    swardAt(x, z, facts[f], tint);
    facts[f + 4] = tint[0];
    facts[f + 5] = tint[1];
    facts[f + 6] = tint[2];
    total += area * cover * Math.min(1, 0.25 + suit * 1.2) * PER_M2;
    tri[kept] = t;
    sum[kept++] = total;
    minY = Math.min(minY, pos[a + 1], pos[b + 1], pos[c + 1]);
    maxY = Math.max(maxY, pos[a + 1], pos[b + 1], pos[c + 1]);
  }
  return {
    ground,
    tri: tri.subarray(0, kept),
    sum: sum.subarray(0, kept),
    facts,
    count: Math.min(PAGE * PAGES, Math.floor(total)),
    minY,
    maxY,
    seed: ix * 83492791 + iz * 19349669,
  };
}


/** Grass of the coast lies the way the wind has combed it all its life. */
const COMBED = [0.2, 0.11] as const;

const byte = (v: number): number => Math.max(0, Math.min(255, Math.round(v * 255)));
const pack = (a: number, b: number, c: number, d: number): number => (byte(a) | (byte(b) << 8) | (byte(c) << 16) | (byte(d) << 24)) >>> 0;
/** Of -1 to 1. */
const signed = (v: number): number => v * 0.5 + 0.5;

/** What the packed bytes stand for at 255; the shader multiplies by the same (see grassBlades.ts). */
export const SCALE = { height: 1.28, stout: 4, spread: 0.64, colour: 0.5 } as const;

/**
 * Writes page `page` of a cell: `place` (x, y, z and rank) and `look` (four packed bytes in each number). Ranks run from
 * 0 to 1 over the whole cell, so that dropping the highest ones thins it out evenly. Returns how many it has.
 */
export function growPage(
  soil: Soil,
  page: number,
  suitability: Suitability,
  place: Float32Array,
  look: Uint32Array,
  at: number,
): number {
  const first = page * PAGE;
  const n = Math.min(PAGE, soil.count - first);
  if (n <= 0) return 0;
  const g = soil.ground.geometry;
  const pos = g.getAttribute('position').array;
  const nor = g.getAttribute('normal').array;
  const ao = g.getAttribute('aCavityAO').array;
  const curv = g.getAttribute('aCurvature').array;
  const idx = g.index!.array;
  const { tri, sum, facts } = soil;
  const total = sum[sum.length - 1];
  const rand = random(soil.seed + page * 7919 + 5);
  const shift = (((soil.seed * 0.0137) % 1) + 1) % 1;
  for (let i = 0; i < n; i++) {
    const k = first + i;
    const target = ((k * 0.6180339887498949 + shift) % 1) * total;
    let lo = 0;
    let hi = sum.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (sum[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    const t = tri[lo];
    const [ia, ib, ic] = [idx[t], idx[t + 1], idx[t + 2]];
    const [a, b, c] = [ia * 3, ib * 3, ic * 3];
    let u = rand();
    let v = rand();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    const w = 1 - u - v;
    const x = pos[a] * w + pos[b] * u + pos[c] * v;
    const y = pos[a + 1] * w + pos[b + 1] * u + pos[c + 1] * v;
    const z = pos[a + 2] * w + pos[b + 2] * u + pos[c + 2] * v;
    let nx = nor[a] * w + nor[b] * u + nor[c] * v;
    let ny = nor[a + 1] * w + nor[b + 1] * u + nor[c + 1] * v;
    let nz = nor[a + 2] * w + nor[b + 2] * u + nor[c + 2] * v;
    const len = 1 / Math.max(Math.hypot(nx, ny, nz), 1e-4);
    nx *= len;
    ny *= len;
    nz *= len;
    const light = ao[ia] * w + ao[ib] * u + ao[ic] * v;

    const f = lo * FACTS;
    const tone = facts[f];
    const inField = tone >= 0;
    const open = facts[f + 2];
    let suit = facts[f + 3];
    // Along the edge of bare rock the triangles would show: there each clump asks for itself.
    if (suit < 0.8) suit = suitability(x, y, z, ny, light, curv[ia] * w + curv[ib] * u + curv[ic] * v);

    const r1 = rand();
    const r2 = rand();
    const r3 = rand();
    const tuft = valueNoiseAt(x * 0.9 + 7.7, z * 0.9 + 2.9);
    const tall = inField ? grassHeight({ tone, toHedge: facts[f + 1] }, x, z) : (0.62 + 0.95 * valueNoiseAt(x * 0.29 + 9.4, z * 0.29 + 2.6)) * (0.78 + 0.22 * open);
    const short = tall < 0.55;
    let height = (short ? 0.29 : 0.34) * tall * (0.58 + 0.55 * tuft + 0.42 * r1) * (0.35 + 0.65 * Math.min(1, suit * 1.5));
    if (suit < 0.1) height *= Math.max(0, suit * 10);
    // One in many is a tussock: taller, stiffer, darker.
    const tussock = !short && r2 > 0.972;
    // Plantain, sorrel, clover: broad leaves close to the ground.
    const herb = !tussock && r2 < (inField ? 0.05 : 0.07);
    let stout = 0.72 + 0.5 * r3 + (tuft > 0.62 ? 0.35 : 0);
    let spread = short ? 0.17 + 0.09 * r3 : 0.2 + 0.13 * r3;
    if (tussock) {
      height *= 1.45;
      stout = 1.15;
      spread = 0.14;
    } else if (herb) {
      height = Math.min(height * 0.5, 0.13);
      stout = 3.1 + 0.8 * r3;
      spread = 0.11;
    }

    // It lies in swirls a few metres wide, as wind and rain leave it.
    const turn = (valueNoiseAt(x * 0.21 + 3.1, z * 0.21 + 8.8) + 0.45 * valueNoiseAt(x * 0.83 + 1.7, z * 0.83 + 5.1)) * 9.0;
    const lie = (0.1 + 0.62 * valueNoiseAt(x * 0.34 + 12.6, z * 0.34 + 1.4) ** 2) * (short ? 0.7 : 1) * (tussock ? 0.35 : 1);
    const leanX = COMBED[0] + Math.cos(turn) * lie;
    const leanZ = COMBED[1] + Math.sin(turn) * lie;

    // Each clump its own green: some yellower, some bluer, more of them light than dark.
    const own = 0.84 + 0.32 * rand();
    const warm = rand() - 0.5;
    const deep = tussock ? 0.8 : herb ? 0.86 : 1;
    const enc = (c: number): number => Math.sqrt(Math.min(1, c / SCALE.colour));
    const dry = herb ? 0 : (inField ? 0.05 : 0.13) + (short ? 0.02 : 0.1 * Math.max(0, valueNoiseAt(x * 0.13 + 2.2, z * 0.13 + 6.1) - 0.5) * 2);
    // Stalks that have gone to seed, where nobody mows.
    const stalk = !short && !herb && (!inField || tone > HAY) && rand() < 0.03 * (0.3 + open) ? 1 : 0;

    const to = (at + i) * 4;
    place[to] = x;
    place[to + 1] = y - 0.015;
    place[to + 2] = z;
    place[to + 3] = (k + 0.5) / soil.count;
    look[to] = pack(signed(nx), signed(nz), signed(leanX), signed(leanZ));
    look[to + 1] = pack(
      enc(facts[f + 4] * own * deep * (1 + warm * 0.3)),
      enc(facts[f + 5] * own * deep),
      enc(facts[f + 6] * own * deep * (1 - warm * 0.5) * (herb ? 1.25 : 1)),
      Math.min(1, light * 1.08),
    );
    look[to + 2] = pack(height / SCALE.height, stout / SCALE.stout, (r1 * 7.3) % 1, rand());
    look[to + 3] = pack(spread / SCALE.spread, dry, stalk, short ? 1 : 0);
  }
  return n;
}


