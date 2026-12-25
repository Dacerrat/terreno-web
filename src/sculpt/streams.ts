import { type DirtyBoundsXZ, SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import { clamp, drain, type Ground, heightAt, lerp, ramp, resample, wobble } from './geology.js';

/** Where a stream is born, and how wide it is by the time it reaches the sea, metres. */
export interface Spring {
  x: number;
  z: number;
  width: number;
}

/** A point along a stream. */
export interface Station {
  x: number;
  z: number;
  /** Height of the water: the same all along a pool. */
  level: number;
  /** Height of the bed in the middle. */
  floor: number;
  /** Half the width of the water, metres. */
  half: number;
  /** 1 at the lip of a fall, 2 on the rock it comes down, 0 everywhere else. */
  fall: 0 | 1 | 2;
  /** It fills a hollow of the ground, as far as that goes, instead of a bed of its own. */
  pond: boolean;
}

export interface Stream {
  spring: Spring;
  /** From the spring to the sea, to the edge of the map or to another stream. */
  stations: Station[];
}

/** Metres between stations. */
export const STEP = 1.25;
const CELL = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
const EDGE = SDF_HALF_XZ - 6;
/** The shortest stream worth it, stations. */
const SHORTEST = 9;
/** Rock too steep for a bed: water falls down it. */
const FACE = 1.15;
/** The least that counts as a fall, metres: below that the water only hurries. */
export const LEAP = 0.5;

export const groundOf = (hmap: Float32Array): Ground => ({ w: SDF_HMAP_RES, h: SDF_HMAP_RES, cell: CELL, x0: -SDF_HALF_XZ, z0: -SDF_HALF_XZ, y: hmap });

/** 0-1 from two whole numbers, always the same. */
export function luck(a: number, b: number): number {
  let h = (Math.imul(a | 0, 374761393) + Math.imul(b | 0, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

interface Way {
  x: number[];
  z: number[];
  /** Height at which water would stand there: over the ground in hollows. */
  water: number[];
  /** The station of another stream it runs into, if any. */
  into: Station | null;
}

/** Follows the water down to the sea, to the edge of the map, or to one of the `others`: a station, or the shore of a pond. */
function trace(hmap: Float32Array, spring: Spring, others: Stream[], swing: boolean, rest: Station[] = []): Way {
  const g = resample(groundOf(hmap), CELL * 2);
  const taken = new Map<number, Station>();
  const ponds = new Set<number>();
  const deep = others.flatMap((o) => o.stations.filter((s) => s.pond));
  for (const k of deep.length > 0 ? pondCells(hmap, others).keys() : []) {
    const [x, z] = [-SDF_HALF_XZ + (k % SDF_HMAP_RES) * CELL, -SDF_HALF_XZ + Math.floor(k / SDF_HMAP_RES) * CELL];
    const at = Math.round((z - g.z0) / g.cell) * g.w + Math.round((x - g.x0) / g.cell);
    if (ponds.has(at)) continue;
    ponds.add(at);
    taken.set(at, deep.reduce((a, b) => (Math.hypot(b.x - x, b.z - z) < Math.hypot(a.x - x, a.z - z) ? b : a)));
  }
  for (const s of [...others.flatMap((o) => o.stations), ...rest]) {
    const r = Math.max(g.cell * 0.75, s.half);
    for (let j = Math.ceil((s.z - r - g.z0) / g.cell); j <= (s.z + r - g.z0) / g.cell; j++) {
      for (let i = Math.ceil((s.x - r - g.x0) / g.cell); i <= (s.x + r - g.x0) / g.cell; i++) {
        if (i >= 0 && j >= 0 && i < g.w && j < g.h && !ponds.has(j * g.w + i)) taken.set(j * g.w + i, s);
      }
    }
  }
  const d = drain(g, (k) => g.y[k] < 0.05 || taken.has(k));
  const at = (v: number, o: number, n: number): number => clamp(Math.round((v - o) / g.cell), 1, n - 2);
  let k = at(spring.z, g.z0, g.h) * g.w + at(spring.x, g.x0, g.w);
  let way: [number, number, number][] = [[spring.x, spring.z, d.level[k]]];
  for (let n = 0; n < 3000 && d.to[k] !== k; n++) {
    k = d.lean[k] > 0.5 ? d.beside[k] : d.to[k];
    way.push([g.x0 + (k % g.w) * g.cell, g.z0 + Math.floor(k / g.w) * g.cell, d.level[k]]);
  }
  const into = taken.get(k) ?? null;
  if (into) way[way.length - 1] = ponds.has(k) ? [way[way.length - 1][0], way[way.length - 1][1], into.level] : [into.x, into.z, into.level];
  else if (way.length > 1) {
    // The last steps go on into the sea.
    const [ax, az] = way[way.length - 2];
    const [bx, bz, y] = way[way.length - 1];
    way.push([bx + (bx - ax) * 1.6, bz + (bz - az) * 1.6, y]);
  }
  // Without the corners of the grid.
  for (let n = 0; n < 4; n++) {
    way = way.map((p, q) => (q === 0 || q === way.length - 1 ? p : [(way[q - 1][0] + p[0] * 2 + way[q + 1][0]) / 4, (way[q - 1][1] + p[1] * 2 + way[q + 1][1]) / 4, p[2]]));
  }
  const long = way.reduce((s, p, q) => (q ? s + Math.hypot(p[0] - way[q - 1][0], p[1] - way[q - 1][1]) : 0), 0);
  const out: Way = { x: [], z: [], water: [], into };
  let s = 0;
  let next = 0;
  for (let q = 1; q < way.length; q++) {
    const [ax, az, ay] = way[q - 1];
    const [bx, bz, by] = way[q];
    const len = Math.hypot(bx - ax, bz - az);
    while (next <= s + len && len > 0) {
      const t = (next - s) / len;
      let x = lerp(ax, bx, t);
      let z = lerp(az, bz, t);
      if (Math.max(Math.abs(x), Math.abs(z)) > EDGE) return out;
      // It sways where the ground is gentle.
      const e = 5;
      const steep = Math.hypot(heightAt(g, x + e, z) - heightAt(g, x - e, z), heightAt(g, x, z + e) - heightAt(g, x, z - e)) / (2 * e);
      const sway = swing ? wobble(next, spring.x + spring.z, 24, 4) * ramp(0.5, 0.08, steep) * ramp(0, 14, next) * ramp(0, 14, long - next) * 2.8 : 0;
      x -= ((bz - az) / len) * sway;
      z += ((bx - ax) / len) * sway;
      out.x.push(x);
      out.z.push(z);
      out.water.push(lerp(ay, by, t));
      next += STEP;
    }
    s += len;
  }
  return out;
}

/** Whether there is a lip between two stations. */
const fallsTo = (s: Station, next: Station): boolean => next.fall === 2 || s.level - next.level >= LEAP;

/**
 * Pools, one below the other, and the falls between them: the steeper the ground, the shorter and the closer together, as
 * in any mountain stream. `from`: height of the water that comes in. `to`: that of what it runs into.
 */
function pools(hmap: Float32Array, way: Way, width: (i: number) => number, seed: number, from: number, to: number, ponds = true): Station[] {
  const g = groundOf(hmap);
  const n = way.x.length;
  const top = new Float32Array(n);
  const pond = new Uint8Array(n);
  let low = from;
  for (let i = 0; i < n; i++) {
    const own = heightAt(g, way.x[i], way.z[i]);
    pond[i] = ponds && way.water[i] - own > 0.9 && way.water[i] > 0.5 ? 1 : 0;
    // It never climbs: hollows fill up, and what else stands in its way is cut through.
    low = Math.min(low, pond[i] ? way.water[i] : own);
    top[i] = low;
  }
  const slope = (i: number): number => {
    const [a, b] = [Math.max(0, i - 2), Math.min(n - 1, i + 2)];
    return (top[a] - top[b]) / Math.max(STEP, (b - a) * STEP);
  };
  const out: Station[] = [];
  const add = (i: number, level: number, half: number, deep: number, fall: 0 | 2): void => {
    out.push({ x: way.x[i], z: way.z[i], level, floor: level - deep, half, fall, pond: pond[i] === 1 });
  };
  let i = 0;
  while (i < n) {
    if (slope(i) > FACE && top[i] > to + 0.4) {
      add(i, Math.max(top[i], to), width(i) * 0.44, 0.1, 2);
      i++;
      continue;
    }
    const lean = (slope(i) + slope(Math.min(n - 1, i + 2))) / 2;
    const chance = luck(i, seed);
    const reach = lean < 0.05 ? 8 + 9 * chance : lean < 0.22 ? 4 + 4.5 * chance : 2.4 + 2.4 * chance;
    let e = Math.min(n - 1, i + Math.max(1, Math.round(reach / STEP)));
    // Most steps are low; now and then there is a tall one.
    const tall = 1.2 + 3.4 * luck(i, seed + 11) ** 2;
    for (let k = i + 1; k <= e; k++) {
      if ((slope(k) > FACE && top[k] > to + 0.4) || top[i] - top[k] > tall) {
        e = k - 1;
        break;
      }
    }
    // A little sunk in the ground, or it would spread over it at every lip.
    const level = Math.max(top[e] - 0.32, to);
    for (let k = i; k <= e; k++) {
      const t = e === i ? 0.5 : (k - i) / (e - i);
      const belly = Math.sin(Math.PI * clamp(t * 0.85 + 0.1, 0, 1));
      const w = width(k);
      // Widest and deepest where the water comes down, narrow and shallow at the lip.
      const half = w * 0.5 * (0.74 + belly * (0.34 + 0.24 * luck(i, seed + 5)));
      add(k, level, half, (0.16 + belly * (0.3 + w * 0.07)) * (t < 0.6 ? 1.15 : 1), 0);
    }
    i = e + 1;
  }
  for (let k = 0; k < out.length - 1; k++) if (out[k].fall === 0 && fallsTo(out[k], out[k + 1])) out[k].fall = 1;
  // Over the edge it only goes down: rock that stands higher than the water that comes to it is sawn through.
  for (let k = 1; k < out.length; k++) {
    if (out[k].fall !== 2) continue;
    out[k].level = Math.min(out[k].level, out[k - 1].level - 0.14);
    out[k].floor = out[k].level - 0.1;
  }
  if (out.length > 1 && out[0].fall === 2) out[0].fall = 1;
  // A hollow that does not hold the water is cut through like anything else.
  return ponds && !floods(hmap, out) ? pools(hmap, way, width, seed, from, to, false) : out;
}

const grown = (spring: Spring, long: number) => (s: number): number =>
  spring.width * lerp(0.5, 1, Math.sqrt(clamp(s / Math.max(long, 60), 0, 1))) * (1 + 0.16 * wobble(s, spring.x * 0.7, 15, 9));

/** A stream from a spring down, or null where no water can run. Nothing is dug yet (see `carve`). */
export function newStream(hmap: Float32Array, spring: Spring, others: Stream[]): Stream | null {
  const way = trace(hmap, spring, others, true);
  if (way.x.length < SHORTEST) return null;
  const long = way.x.length * STEP;
  const wide = grown(spring, long);
  const stations = pools(hmap, way, (i) => wide(i * STEP), Math.round(spring.x * 7 + spring.z * 13), Infinity, way.into?.level ?? 0.02);
  return { spring, stations };
}

/** Whether the bed is still as it was dug. */
function intact(g: Ground, s: Station): boolean {
  return Math.abs(heightAt(g, s.x, s.z) - s.floor) < 0.4;
}

/**
 * The ground under a stream has been worked on: keeps what is still whole, and from there the water looks for another way,
 * back to its old bed if it can. Returns the same stream when nothing is broken. `anyway`: what lies in the area counts as
 * broken.
 */
export function mend(hmap: Float32Array, stream: Stream, others: Stream[], near: DirtyBoundsXZ, anyway = false): Stream | null {
  const g = groundOf(hmap);
  const old = stream.stations;
  const m = 3;
  const broken = (s: Station): boolean => s.x > near.minX - m && s.x < near.maxX + m && s.z > near.minZ - m && s.z < near.maxZ + m && (anyway || !intact(g, s));
  const first = old.findIndex(broken);
  if (first < 0) return stream;
  let last = first;
  for (let i = first; i < old.length; i++) if (broken(old[i])) last = i;
  const keep = Math.max(0, first - 2);
  const start = old[keep];
  const rest = old.slice(last + 3);
  const spring = { x: start.x, z: start.z, width: stream.spring.width };
  const way = trace(hmap, spring, others, false, rest);
  if (way.x.length < 3) return keep > SHORTEST ? { spring: stream.spring, stations: old.slice(0, keep + 1) } : null;
  const back = way.into ? rest.indexOf(way.into) : -1;
  const wide = grown(stream.spring, (keep + way.x.length + (back < 0 ? 0 : rest.length - back)) * STEP);
  const between = pools(hmap, way, (i) => wide((keep + i) * STEP), Math.round(spring.x * 7 + spring.z * 13), keep > 0 ? old[keep - 1].level : Infinity, way.into?.level ?? 0.02);
  const stations = [...old.slice(0, keep), ...between, ...(back < 0 ? [] : rest.slice(back + 1))];
  // Where the pieces meet there may be a fall now, or no longer.
  for (let k = 0; k < stations.length - 1; k++) {
    const s = stations[k];
    if (s.fall === 2) continue;
    const fall = fallsTo(s, stations[k + 1]) ? 1 : 0;
    if (s.fall !== fall) stations[k] = { ...s, fall };
  }
  return stations.length < SHORTEST ? null : { spring: stream.spring, stations };
}

/** The station of a stream where another ends, or -1. What enters a pond leaves it where the pond does. */
export function meets(stream: Stream, side: Stream): number {
  const end = side.stations[side.stations.length - 1];
  let from = -1;
  let least = 3;
  stream.stations.forEach((s, i) => {
    const d = Math.hypot(s.x - end.x, s.z - end.z);
    if (d < least) [least, from] = [d, i];
  });
  if (from >= 0) return from;
  stream.stations.forEach((s, i) => {
    if (s.pond && Math.abs(s.level - end.level) < 0.25 && Math.hypot(s.x - end.x, s.z - end.z) < POND) from = i;
  });
  return from;
}

/** Where a stream takes in another, it goes on wider. Returns the same one if none comes in, and from where it changes. */
export function swell(stream: Stream, side: Stream): { stream: Stream; from: number } | null {
  const end = side.stations[side.stations.length - 1];
  const from = meets(stream, side);
  if (from < 0) return null;
  const stations = stream.stations.map((s, i) => (i <= from ? s : { ...s, half: lerp(s.half, Math.min(s.half * 1.45, Math.hypot(s.half, end.half)), ramp(0, 7, i - from)) }));
  return { stream: { ...stream, stations }, from };
}

/** How far a pond may reach from the stream that feeds it, metres. */
const POND = 55;

/** Points of the grid under the water of the ponds of a stream, and its level at each. Null if one of them would run out. */
function floods(hmap: Float32Array, stations: Station[]): Map<number, number> | null {
  const N = SDF_HMAP_RES;
  const out = new Map<number, number>();
  if (!stations.some((s) => s.pond)) return out;
  // The water leaves by its own bed, and what is in there is not part of the pond.
  const beds = new Set<number>();
  for (const s of stations) {
    if (s.pond) continue;
    const r = s.half + 1.6;
    for (let j = Math.ceil((s.z - r + SDF_HALF_XZ) / CELL); j <= (s.z + r + SDF_HALF_XZ) / CELL; j++) {
      for (let i = Math.ceil((s.x - r + SDF_HALF_XZ) / CELL); i <= (s.x + r + SDF_HALF_XZ) / CELL; i++) beds.add(j * N + i);
    }
  }
  for (const s of stations) {
    if (!s.pond) continue;
    const start = Math.round((s.z + SDF_HALF_XZ) / CELL) * N + Math.round((s.x + SDF_HALF_XZ) / CELL);
    if (out.has(start) || hmap[start] > s.level) continue;
    const queue = [start];
    out.set(start, s.level);
    for (let q = 0; q < queue.length; q++) {
      const k = queue[q];
      for (const to of [k - 1, k + 1, k - N, k + N]) {
        if (to < 0 || to >= hmap.length || out.has(to) || beds.has(to) || hmap[to] > s.level + 0.02) continue;
        const away = Math.hypot(-SDF_HALF_XZ + (to % N) * CELL - s.x, -SDF_HALF_XZ + Math.floor(to / N) * CELL - s.z);
        if (away > POND || hmap[to] < 0) return null;
        out.set(to, s.level);
        queue.push(to);
      }
    }
  }
  return out;
}

/** Points of the grid under the water of every pond, and its level at each. */
export function pondCells(hmap: Float32Array, streams: Stream[]): Map<number, number> {
  const out = new Map<number, number>();
  for (const s of streams) for (const [k, level] of floods(hmap, s.stations) ?? []) out.set(k, level);
  return out;
}

/**
 * Digs the bed of a stream in the ground, in place, from station `first` on: a bowl for each pool, walls that open out, and
 * a low bank where the ground beside it is lower than the water. Returns the area it covers, and writes down how deep the
 * bed has ended up in each station.
 */
export function carve(hmap: Float32Array, stations: Station[], dig: (i: number) => boolean = () => true): DirtyBoundsXZ | null {
  const N = SDF_HMAP_RES;
  const nearest = new Map<number, [number, number]>();
  const area: DirtyBoundsXZ = { minX: 1e9, maxX: -1e9, minZ: 1e9, maxZ: -1e9 };
  stations.forEach((s, i) => {
    const reach = s.half + (s.fall === 2 ? 1.5 : 6);
    const at = (v: number, up: boolean): number => clamp(up ? Math.floor((v + SDF_HALF_XZ) / CELL) : Math.ceil((v + SDF_HALF_XZ) / CELL), 1, N - 2);
    for (let b = at(s.z - reach, false); b <= at(s.z + reach, true); b++) {
      for (let a = at(s.x - reach, false); a <= at(s.x + reach, true); a++) {
        const d = Math.hypot(-SDF_HALF_XZ + a * CELL - s.x, -SDF_HALF_XZ + b * CELL - s.z);
        const k = b * N + a;
        const best = nearest.get(k);
        if (d < reach && (!best || d < best[1])) nearest.set(k, [i, d]);
      }
    }
  });
  const was = hmap.slice();
  for (const [k, [i, d]] of nearest) {
    if (!dig(i)) continue;
    const s = stations[i];
    if (s.pond) continue;
    let y = was[k];
    if (s.fall === 2) {
      y = Math.min(y - 0.4 * Math.max(0, 1 - (d / (s.half + 0.8)) ** 2), s.level - 0.08 + Math.max(0, d - s.half) * 1.3);
    } else {
      const h = s.half + 0.2;
      if (d < h) {
        y = Math.min(y, s.level - (s.level - s.floor) * (1 - 0.75 * (d / h) ** 2));
      } else {
        const off = d - h;
        y = Math.min(y, s.level + 0.05 + off * 0.5 + off * off * 0.13);
        if (off < 3 && was[k] > 0.4 && s.level > 0.1) y = Math.max(y, s.level + 0.24 - Math.max(0, off - 1.5) * 0.7);
      }
    }
    if (y === hmap[k]) continue;
    hmap[k] = y;
    const [x, z] = [-SDF_HALF_XZ + (k % N) * CELL, -SDF_HALF_XZ + Math.floor(k / N) * CELL];
    area.minX = Math.min(area.minX, x - CELL);
    area.maxX = Math.max(area.maxX, x + CELL);
    area.minZ = Math.min(area.minZ, z - CELL);
    area.maxZ = Math.max(area.maxZ, z + CELL);
  }
  const g = groundOf(hmap);
  for (const s of stations) s.floor = heightAt(g, s.x, s.z);
  return area.maxX < area.minX ? null : area;
}
