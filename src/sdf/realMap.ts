import type { MapExtras } from './dressMap.js';
import { SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from './karstTypes.js';

/**
 * Maps that come in a file: measured relief (scripts/build-real-map.mjs), or drawn by hand (scripts/build-island.mjs).
 * File: gzip( 'TRM1' | u32 jsonBytes | json | i16 near[] | i16 far[] | u8 beach[] ). Heights are delta-coded
 * along their rows; `beach` shares the layout of `near`.
 */
export interface HeightGrid {
  w: number;
  h: number;
  cell: number;
  /** World position of the first cell. */
  x0: number;
  z0: number;
  data: Float32Array;
}

export interface RealMap {
  /** 5 m grid: the editable square and about 550 m around it, seabed included. */
  near: HeightGrid;
  /** 0-1 on the `near` grid: bays that collect loose stones (1) or shores swept to bare rock (0). */
  beach: HeightGrid;
  /** The same as it was measured, before anything was sculpted. */
  measuredBeach: Float32Array;
  /** 0-1 every 2 m: where those stones really lie, as far up as the slope lets them. */
  loose: HeightGrid;
  /** 25 m grid of the whole region, for the horizon. */
  far: HeightGrid;
  /** Heights read once at the editable world's own spacing, to +-970 m: the mesher asks for them millions of times. */
  ground: HeightGrid;
  /** 0-1 every 6 m: level ground away from the cliffs, which people mow or graze. */
  pasture: HeightGrid;
  /** 0-1 on the same grid: open to the sea wind (0) or sheltered (1). */
  shelter: HeightGrid;
  /** Every 3 m: metres to the nearest beach or sea, and the height of the ground there. */
  shoreGap: HeightGrid;
  shoreLevel: HeightGrid;
  /** Chunks with cliffs or reefs, meshed with the relief of their beds: see `reliefAt`. */
  relief: Uint8Array;
  /** Who measured it; empty if nobody did. */
  credit: string;
  extras: MapExtras;
}

const CHUNK = 48; // metres, the chunks of SurfaceNetsMesher
/** Chunks of land around the editable square, on each side (to +-960 m). */
export const RING_CHUNKS = 12;
const SQUARE_CHUNKS = SDF_WORLD_XZ / CHUNK;
const RELIEF_N = SQUARE_CHUNKS + RING_CHUNKS * 2;
const GROUND_MARGIN = 390; // cells beyond the square

interface PackedGrid extends Omit<HeightGrid, 'data'> {
  scale: number;
}

const loaded = new Map<string, Promise<RealMap>>();

export async function fetchMap(url: string): Promise<RealMap> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
  const buf = await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  if (new TextDecoder().decode(new Uint8Array(buf, 0, 4)) !== 'TRM1') throw new Error('Mapa no válido');
  const jsonBytes = new DataView(buf).getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, jsonBytes))) as {
    near: PackedGrid;
    far: PackedGrid;
    source?: string;
    license?: string;
    extras?: MapExtras;
  };
  let offset = 8 + jsonBytes;
  const unpack = ({ scale, ...g }: PackedGrid): HeightGrid => {
    const d = new Int16Array(buf, offset, g.w * g.h);
    offset += d.byteLength;
    const acc = new Int32Array(d.length);
    const data = new Float32Array(d.length);
    for (let i = 0; i < d.length; i++) {
      acc[i] = d[i] + (i % g.w ? acc[i - 1] : i ? acc[i - g.w] : 0);
      data[i] = acc[i] * scale;
    }
    return { ...g, data };
  };
  const near = unpack(head.near);
  const far = unpack(head.far);
  const beach: HeightGrid = { ...near, data: Float32Array.from(new Uint8Array(buf, offset, near.data.length), (v) => v / 255) };
  const cell = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
  const w = SDF_HMAP_RES + GROUND_MARGIN * 2;
  const x0 = -SDF_HALF_XZ - GROUND_MARGIN * cell;
  const ground: HeightGrid = { w, h: w, cell, x0, z0: x0, data: new Float32Array(w * w) };
  for (let j = 0; j < w; j++) for (let i = 0; i < w; i++) ground.data[j * w + i] = measuredHeight(near, far, x0 + i * cell, x0 + j * cell);
  const pasture: HeightGrid = { ...ground, w: 324, h: 324, cell: 6, x0: -969, z0: -969, data: new Float32Array(324 * 324) };
  const shelter: HeightGrid = { ...pasture, data: new Float32Array(pasture.data.length) };
  const loose: HeightGrid = { ...ground, w: 970, h: 970, cell: 2, x0: -969, z0: -969, data: new Float32Array(970 * 970) };
  const shoreGap: HeightGrid = { ...ground, w: 647, h: 647, cell: 3, x0: -969, z0: -969, data: new Float32Array(647 * 647) };
  const shoreLevel: HeightGrid = { ...shoreGap, data: new Float32Array(shoreGap.data.length) };
  const relief = new Uint8Array(RELIEF_N * RELIEF_N);
  const map: RealMap = { near, far, beach, measuredBeach: beach.data.slice(), loose, ground, pasture, shelter, shoreGap, shoreLevel, relief, credit: head.source ? `${head.source} (${head.license})` : '', extras: head.extras ?? {} };
  findRelief(map);
  const measured: Height = (x, z) => regionHeight(map, x, z);
  findPastures(map, measured, EVERYWHERE);
  findShelter(map, measured, EVERYWHERE);
  findLoose(map, measured, EVERYWHERE);
  findShore(map, (x, z) => measuredHeight(near, far, x, z), EVERYWHERE);
  return map;
}

type Height = (x: number, z: number) => number;
interface Area {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}
const EVERYWHERE: Area = { minX: -1e9, maxX: 1e9, minZ: -1e9, maxZ: 1e9 };

/** Calls `f` for every point of a grid inside an area and up to `pad` metres around it. */
function each(g: HeightGrid, a: Area, pad: number, f: (k: number, x: number, z: number) => void): void {
  const first = (v: number, start: number): number => Math.max(0, Math.ceil((v - pad - start) / g.cell));
  const last = (v: number, start: number, n: number): number => Math.min(n - 1, Math.floor((v + pad - start) / g.cell));
  for (let j = first(a.minZ, g.z0); j <= last(a.maxZ, g.z0, g.h); j++) {
    for (let i = first(a.minX, g.x0); i <= last(a.maxX, g.x0, g.w); i++) f(j * g.w + i, g.x0 + i * g.cell, g.z0 + j * g.cell);
  }
}

const straight = (a: number, b: number, x: number): number => Math.min(1, Math.max(0, (x - a) / (b - a)));

function findLoose(map: RealMap, height: Height, area: Area): void {
  const g = map.loose;
  each(g, area, 4, (k, x, z) => {
    const y = height(x, z);
    if (y > 8) {
      g.data[k] = 0;
      return;
    }
    const slope = Math.hypot(height(x + 1.5, z) - height(x - 1.5, z), height(x, z + 1.5) - height(x, z - 1.5)) / 3;
    g.data[k] = sampleMask(map.beach, x, z) * straight(0.72, 0.52, slope) * straight(8, 6, y);
  });
}

/** Two sweeps over the grid carry the distance to the nearest shore, and its level, to every cell. */
function findShore(map: RealMap, height: Height, area: Area): void {
  const { loose, shoreGap: gap, shoreLevel: level } = map;
  const { w, h, cell } = gap;
  // Nobody asks about anything further from the shore than this.
  const pad = 30;
  each(gap, area, pad, (k, x, z) => {
    const y = height(x, z);
    const isShore = y < 1 || sampleMask(loose, x, z) > 0.5;
    gap.data[k] = isShore ? 0 : 1e4;
    level.data[k] = Math.max(0, y);
  });
  const take = (k: number, from: number, step: number): void => {
    if (gap.data[from] + step >= gap.data[k]) return;
    gap.data[k] = gap.data[from] + step;
    level.data[k] = level.data[from];
  };
  const slant = cell * Math.SQRT2;
  const cells: number[] | null = area === EVERYWHERE ? null : [];
  if (cells) each(gap, area, pad, (k) => cells.push(k));
  const count = cells ? cells.length : w * h;
  for (const way of [1, -1]) {
    for (let n = 0; n < count; n++) {
      const at = way > 0 ? n : count - 1 - n;
      const k = cells ? cells[at] : at;
      const i = k % w;
      const j = Math.floor(k / w);
      const row = j - way >= 0 && j - way < h;
      if (i - way >= 0 && i - way < w) take(k, k - way, cell);
      if (!row) continue;
      take(k, k - way * w, cell);
      if (i > 0) take(k, k - way * w - 1, slant);
      if (i < w - 1) take(k, k - way * w + 1, slant);
    }
  }
}

/** Level, high and at least 30 m from any drop. */
function findPastures(map: RealMap, height: Height, area: Area): void {
  const g = map.pasture;
  each(g, area, 33, (k, x, z) => {
    const h = height(x, z);
    g.data[k] = 0;
    if (h < 28 || map.extras.wild) return;
    let drop = 0;
    let steep = 0;
    for (let d = 0; d < 8; d++) {
      const cx = Math.cos((d * Math.PI) / 4);
      const cz = Math.sin((d * Math.PI) / 4);
      steep = Math.max(steep, Math.abs(height(x + cx * 9, z + cz * 9) - h) / 9);
      drop = Math.max(drop, h - height(x + cx * 30, z + cz * 30));
    }
    g.data[k] = straight(0.24, 0.15, steep) * straight(9, 5.5, drop) * straight(28, 40, h);
  });
}

/** The wind comes from the north-west: rising ground on that side stops it, and hollows lie below it. */
function findShelter(map: RealMap, height: Height, area: Area): void {
  const g = map.shelter;
  each(g, area, 90, (k, x, z) => {
    const h = height(x, z);
    g.data[k] = 0;
    if (h < 3) return;
    let rise = -1;
    for (const d of [12, 26, 50, 90]) rise = Math.max(rise, (height(x - d * 0.707, z - d * 0.707) - h) / d);
    let around = 0;
    for (let d = 0; d < 8; d++) around += height(x + Math.cos((d * Math.PI) / 4) * 22, z + Math.sin((d * Math.PI) / 4) * 22) / 8;
    g.data[k] = 0.55 * straight(-0.34, 0.14, rise) + 0.45 * straight(-2.6, 3.4, around - h);
  });
}

/**
 * Beaches, meadows, shelter and spray follow the ground once it has been sculpted. `height`: the ground as it is now.
 * Where it is not what was measured, gentle shores collect sand and stones.
 */
export function followGround(map: RealMap, height: Height, area: Area): void {
  const b = map.beach;
  const own = map.measuredBeach;
  each(b, area, 6, (k, x, z) => {
    const y = height(x, z);
    b.data[k] = own[k];
    if (y > 7 || y < -9 || Math.max(Math.abs(x), Math.abs(z)) > SDF_HALF_XZ) return;
    const changed = straight(0.6, 2.4, Math.abs(y - regionHeight(map, x, z)));
    if (changed <= 0) return;
    const e = 7;
    const slope = Math.hypot(height(x + e, z) - height(x - e, z), height(x, z + e) - height(x, z - e)) / (2 * e);
    b.data[k] = own[k] + (straight(0.42, 0.24, slope) - own[k]) * changed;
  });
  findPastures(map, height, area);
  findShelter(map, height, area);
  findLoose(map, height, area);
  findShore(map, height, area);
}

/** Steep chunks and rocky shores; the editable square always counts. */
function findRelief(map: RealMap): void {
  const step = 6;
  const n = (RELIEF_N * CHUNK) / step + 1;
  const start = -SDF_HALF_XZ - RING_CHUNKS * CHUNK;
  const h = new Float32Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) h[j * n + i] = regionHeight(map, start + i * step, start + j * step);
  const per = CHUNK / step;
  for (let cz = 0; cz < RELIEF_N; cz++) {
    for (let cx = 0; cx < RELIEF_N; cx++) {
      let found = inSquare(cx) && inSquare(cz);
      for (let k = 0; k < per * per && !found; k++) {
        const i = cx * per + (k % per);
        const j = cz * per + Math.floor(k / per);
        const v = h[j * n + i];
        if (v < -0.8) continue;
        found =
          Math.hypot(h[j * n + i + 1] - v, h[(j + 1) * n + i] - v) > step * 0.9 ||
          (v < 2.5 && sampleMask(map.beach, start + i * step, start + j * step) < 0.35);
      }
      map.relief[cz * RELIEF_N + cx] = found ? 1 : 0;
    }
  }
}

const inSquare = (c: number): boolean => c >= RING_CHUNKS && c < RING_CHUNKS + SQUARE_CHUNKS;

/** Chunk indices as in the square's own grid: 0-15 inside it, negative or above around it. */
export function hasRelief(map: RealMap, cx: number, cz: number): boolean {
  const i = cx + RING_CHUNKS;
  const j = cz + RING_CHUNKS;
  return i >= 0 && j >= 0 && i < RELIEF_N && j < RELIEF_N && map.relief[j * RELIEF_N + i] === 1;
}

/** 0-1: relief allowed at a point. It dies out towards plain chunks, so both kinds of mesh meet on bare ground. */
function reliefAt(map: RealMap, x: number, z: number): number {
  const fx = (x + SDF_HALF_XZ) / CHUNK;
  const fz = (z + SDF_HALF_XZ) / CHUNK;
  const cx = Math.floor(fx);
  const cz = Math.floor(fz);
  if (!hasRelief(map, cx, cz)) return 0;
  const tx = (fx - cx) * CHUNK;
  const tz = (fz - cz) * CHUNK;
  let d = 99;
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      if ((i === 0 && j === 0) || hasRelief(map, cx + i, cz + j)) continue;
      const dx = i < 0 ? tx : i > 0 ? CHUNK - tx : 0;
      const dz = j < 0 ? tz : j > 0 ? CHUNK - tz : 0;
      d = Math.min(d, Math.hypot(dx, dz));
    }
  }
  const t = Math.min(1, Math.max(0, (d - 2) / 11));
  return t * t * (3 - 2 * t);
}

/** `fetchMap` on another thread: half a second that the page has better uses for. */
function fetchAside(url: string): Promise<RealMap> {
  return new Promise((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('./mapWorker.ts', import.meta.url), { type: 'module' });
    } catch {
      resolve(fetchMap(url));
      return;
    }
    worker.onmessage = ({ data }: MessageEvent<RealMap | { error: string }>) => {
      if ('error' in data) reject(new Error(data.error));
      else resolve(data);
      worker.terminate();
    };
    worker.onerror = () => {
      worker.terminate();
      resolve(fetchMap(url));
    };
    worker.postMessage(url);
  });
}

export function loadRealMap(file: string): Promise<RealMap> {
  let p = loaded.get(file);
  if (!p) {
    p = fetchAside(new URL(`${import.meta.env.BASE_URL}maps/${file}.bin`, document.baseURI).href);
    p.catch(() => loaded.delete(file));
    loaded.set(file, p);
  }
  return p;
}

const cubic = (a: number, b: number, c: number, d: number, t: number): number =>
  b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));

/** Smooth (Catmull-Rom) height at a world point, clamped to the grid. */
export function sampleGrid(g: HeightGrid, x: number, z: number): number {
  const fx = Math.min(Math.max((x - g.x0) / g.cell, 0), g.w - 1.001);
  const fz = Math.min(Math.max((z - g.z0) / g.cell, 0), g.h - 1.001);
  const ix = Math.floor(fx);
  const iz = Math.floor(fz);
  const tx = fx - ix;
  const tz = fz - iz;
  const xa = Math.max(ix - 1, 0);
  const xd = Math.min(ix + 2, g.w - 1);
  const row = (r: number): number => {
    const o = Math.min(Math.max(r, 0), g.h - 1) * g.w;
    return cubic(g.data[o + xa], g.data[o + ix], g.data[o + ix + 1], g.data[o + xd], tx);
  };
  return cubic(row(iz - 1), row(iz), row(iz + 1), row(iz + 2), tz);
}

/** Bilinear read, clamped to the grid. */
export function sampleMask(g: HeightGrid, x: number, z: number): number {
  const fx = Math.min(Math.max((x - g.x0) / g.cell, 0), g.w - 1.001);
  const fz = Math.min(Math.max((z - g.z0) / g.cell, 0), g.h - 1.001);
  const o = Math.floor(fz) * g.w + Math.floor(fx);
  const tx = fx - Math.floor(fx);
  const tz = fz - Math.floor(fz);
  const a = g.data[o] + (g.data[o + 1] - g.data[o]) * tx;
  const b = g.data[o + g.w] + (g.data[o + g.w + 1] - g.data[o + g.w]) * tx;
  return a + (b - a) * tz;
}

/** Heights of the editable square on the world's own grid. */
export function realMapHeights({ ground }: RealMap): Float32Array {
  const n = SDF_HMAP_RES;
  const out = new Float32Array(n * n);
  for (let iz = 0; iz < n; iz++) {
    const row = (iz + GROUND_MARGIN) * ground.w + GROUND_MARGIN;
    out.set(ground.data.subarray(row, row + n), iz * n);
  }
  return out;
}

/** Ground height anywhere in the region. */
export function regionHeight(map: RealMap, x: number, z: number): number {
  const g = map.ground;
  const reach = -g.x0 - g.cell;
  return x > -reach && x < reach && z > -reach && z < reach ? sampleMask(g, x, z) : measuredHeight(map.near, map.far, x, z);
}

/** The survey's fine grid, handing over to the coarse one at its border. */
function measuredHeight(near: HeightGrid, far: HeightGrid, x: number, z: number): number {
  const inside = Math.min(
    x - near.x0,
    z - near.z0,
    near.x0 + (near.w - 1) * near.cell - x,
    near.z0 + (near.h - 1) * near.cell - z,
  );
  if (inside >= 60) return sampleGrid(near, x, z);
  const coarse = sampleGrid(far, x, z);
  if (inside <= 0) return coarse;
  const t = inside / 60;
  return coarse + (sampleGrid(near, x, z) - coarse) * t * t * (3 - 2 * t);
}

/** What the world needs to know about a real place, as functions of position. */
export interface RealLand {
  /** Ground height, also outside the editable square. */
  height(x: number, z: number): number;
  /** 0-1: loose beach or bare rock on low shores. */
  beach(x: number, z: number): number;
  /** 0-1: how much of the beds' relief the ground may show. */
  relief(x: number, z: number): number;
  /** 0-1: level meadow, mown or grazed. */
  pasture(x: number, z: number): number;
  /** 0-1: open to the sea wind or sheltered from it. */
  shelter(x: number, z: number): number;
  /** 0-1: bays full of loose stones, the walls around them included. */
  bay(x: number, z: number): number;
  /** Height of the nearest beach, or of the sea where there is none. */
  shoreLevel(x: number, z: number): number;
  /** Brings all of these up to date with the ground of the world, `height`, in an area. */
  follow(height: (x: number, z: number) => number, area: { minX: number; maxX: number; minZ: number; maxZ: number }): void;
  /** 0-1: rock the sea reaches. 1 at the foot of a cliff, level with the beach or the sea there; 0 from 14 m above it. */
  spray(x: number, y: number, z: number): number;
}

export const landOf = (map: RealMap): RealLand => ({
  height: (x, z) => regionHeight(map, x, z),
  beach: (x, z) => sampleMask(Math.max(Math.abs(x), Math.abs(z)) < 965 ? map.loose : map.beach, x, z),
  relief: (x, z) => reliefAt(map, x, z),
  pasture: (x, z) => sampleMask(map.pasture, x, z),
  shelter: (x, z) => sampleMask(map.shelter, x, z),
  bay: (x, z) => sampleMask(map.beach, x, z),
  shoreLevel: (x, z) => sampleMask(map.shoreLevel, x, z),
  follow: (height, area) => followGround(map, height, area),
  spray: (x, y, z) => {
    if (y > 22) return 0;
    const gap = sampleMask(map.shoreGap, x, z);
    if (gap > 20) return 0;
    const height = 1 - Math.max(0, y - sampleMask(map.shoreLevel, x, z)) / SPRAY_TOP;
    return Math.max(0, height) * Math.min(1, (20 - gap) / 10);
  },
});

/** Metres above the beach where `spray` ends. */
export const SPRAY_TOP = 14;

/**
 * One vertex value for all, falling without a jump from the beach up the cliff: loose beach (1 to 0), rock at its foot
 * (-1) and rock out of reach of the sea (-2, see `spray`). On high ground, pasture (0 to 1). `standing`: metres the rock
 * stands out of the beach there.
 */
export function groundMask(land: RealLand, x: number, y: number, z: number, standing = 0): number {
  if (y > 22) return land.pasture(x, z);
  const beach = land.beach(x, z) * (1 - Math.min(1, Math.max(0, (standing - 0.1) / 0.4)));
  return beach > 0.04 ? beach : land.spray(x, y, z) - 2;
}
