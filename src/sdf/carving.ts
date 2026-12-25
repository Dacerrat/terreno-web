import { DELTA_NX, DELTA_NY, DELTA_NZ, DELTA_PLANE, SDF_HALF_XZ, SDF_HMAP_RES, SDF_MIN_Y, SDF_WORLD_XZ, SDF_WORLD_Y } from './karstTypes.js';

const CELL = SDF_WORLD_XZ / (DELTA_NX - 1);
const ROW = SDF_WORLD_Y / (DELTA_NY - 1);
const GROUND_CELL = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);

/** Further than this from the ground, metres, the 3D brushes do not reach. */
const FAR = 32;
/** Where the nearest ground is looked for: every cell close by, every other one further away. From the middle outwards. */
const AROUND: readonly (readonly [i: number, j: number])[] = (() => {
  const out: [number, number][] = [];
  const n = Math.ceil(FAR / GROUND_CELL);
  for (let j = -n; j <= n; j++) {
    for (let i = -n; i <= n; i++) {
      const r = Math.hypot(i, j) * GROUND_CELL;
      if (r > FAR || (r > 12 && (i & 1 || j & 1))) continue;
      out.push([i, j]);
    }
  }
  return out.sort((a, b) => Math.hypot(...a) - Math.hypot(...b));
})();

/** Shares of four values in a row that make a smooth curve through the two in the middle. */
function smooth(t: number, w: Float32Array): void {
  const t2 = t * t;
  const t3 = t2 * t;
  w[0] = 0.5 * (-t3 + 2 * t2 - t);
  w[1] = 0.5 * (3 * t3 - 5 * t2 + 2);
  w[2] = 0.5 * (-3 * t3 + 4 * t2 + t);
  w[3] = 0.5 * (t3 - t2);
}

const clampIndex = (i: number, n: number): number => (i < 0 ? 0 : i > n - 1 ? n - 1 : i);

/**
 * What the 3D brushes have added to the rock (< 0) or taken from it (> 0), read as a smooth volume: its nodes are 3.5 m
 * apart, and straight lines between them would show as facets. Along with it goes the real distance to the ground there
 * was before: height differences turn into spikes wherever a wall ends.
 */
export class Carving {
  private readonly weights = [new Float32Array(4), new Float32Array(4), new Float32Array(4)];
  /** Distances of the nodes of a column, by its number, and what the ground around it added up to. */
  private readonly known: { revision: number; sum: number; away: Float32Array }[] = [];
  /** First and last row of each column with anything in it, and the revision that was looked at. */
  private readonly from = new Int16Array(DELTA_NX * DELTA_NZ);
  private readonly to = new Int16Array(DELTA_NX * DELTA_NZ);
  private readonly looked = new Int32Array(DELTA_NX * DELTA_NZ).fill(-1);
  private revision = -1;

  /** The column being read: see `stand`. */
  private readonly added = new Float32Array(DELTA_NY);
  private readonly away = new Float32Array(DELTA_NY);
  private readonly heights = new Float32Array(AROUND.length);
  private readonly beside = new Float32Array(AROUND.length);
  /** Rows of the column in hand with anything in them. */
  private lo = 0;
  private hi = -1;

  constructor(
    private readonly volume: Float32Array,
    private readonly ground: Float32Array,
  ) {}

  /** Everything read from now on is of the world at that revision. */
  public at(revision: number): this {
    this.revision = revision;
    return this;
  }

  /** Metres from the nodes of a column to the ground, < 0 below it. */
  private distances(ix: number, iz: number): Float32Array {
    const key = iz * DELTA_NX + ix;
    const known = this.known[key];
    if (known?.revision === this.revision) return known.away;
    const [x, z] = [ix * CELL, iz * CELL];
    const [gx, gz] = [Math.round(x / GROUND_CELL), Math.round(z / GROUND_CELL)];
    const { heights, beside, ground } = this;
    let lowest = Infinity;
    let highest = -Infinity;
    let sum = 0;
    for (let k = 0; k < AROUND.length; k++) {
      const i = clampIndex(gx + AROUND[k][0], SDF_HMAP_RES);
      const j = clampIndex(gz + AROUND[k][1], SDF_HMAP_RES);
      const h = (heights[k] = ground[j * SDF_HMAP_RES + i]);
      const dx = (gx + AROUND[k][0]) * GROUND_CELL - x;
      const dz = (gz + AROUND[k][1]) * GROUND_CELL - z;
      beside[k] = dx * dx + dz * dz;
      if (h < lowest) lowest = h;
      if (h > highest) highest = h;
      sum += h * (k + 1);
    }
    if (known) known.revision = this.revision;
    if (known?.sum === sum) return known.away;
    const out = known?.away ?? new Float32Array(DELTA_NY);
    const here = heights[0];
    for (let iy = 0; iy < DELTA_NY; iy++) {
      const y = SDF_MIN_Y + iy * ROW;
      const over = y > here;
      if (over ? y > highest + FAR : y < lowest - FAR) {
        out[iy] = over ? FAR : -FAR;
        continue;
      }
      // The ground is a solid column under each of its points.
      let best = FAR * FAR;
      for (let k = 0; k < heights.length && beside[k] < best; k++) {
        const dy = over ? Math.max(0, y - heights[k]) : Math.max(0, heights[k] - y);
        const d = beside[k] + dy * dy;
        if (d < best) best = d;
      }
      out[iy] = over ? Math.sqrt(best) : -Math.sqrt(best);
    }
    if (known) known.sum = sum;
    else this.known[key] = { revision: this.revision, sum, away: out };
    return out;
  }

  /** Finds the rows of a column that are not empty. */
  private look(key: number): void {
    if (this.looked[key] === this.revision) return;
    this.looked[key] = this.revision;
    const o = key % DELTA_NX * DELTA_NY + Math.floor(key / DELTA_NX) * DELTA_PLANE;
    let lo = 0;
    while (lo < DELTA_NY && this.volume[o + lo] === 0) lo++;
    let hi = DELTA_NY - 1;
    while (hi >= lo && this.volume[o + hi] === 0) hi--;
    this.from[key] = lo;
    this.to[key] = hi;
  }

  /**
   * The change at a point, and how far the ground is from it (see `nearly`), with straight lines between the nodes: for
   * what nobody will see the edges of.
   */
  public roughly(x: number, y: number, z: number, withDistances: boolean): number {
    const fx = (x + SDF_HALF_XZ) / CELL;
    const fy = (y - SDF_MIN_Y) / ROW;
    const fz = (z + SDF_HALF_XZ) / CELL;
    if (fx <= 1 || fy <= 0 || fz <= 1 || fx >= DELTA_NX - 2 || fy >= DELTA_NY - 1.001 || fz >= DELTA_NZ - 2) return 0;
    const [ix, iy, iz] = [Math.floor(fx), Math.floor(fy), Math.floor(fz)];
    const [tx, ty, tz] = [fx - ix, fy - iy, fz - iz];
    let sum = 0;
    this.nearly = 0;
    for (let c = 0; c < 4; c++) {
      const [i, j] = [ix + (c & 1), iz + (c >> 1)];
      const key = j * DELTA_NX + i;
      this.look(key);
      const w = (c & 1 ? tx : 1 - tx) * (c >> 1 ? tz : 1 - tz);
      if (iy + 1 >= this.from[key] && iy <= this.to[key]) {
        const o = j * DELTA_PLANE + i * DELTA_NY + iy;
        sum += (this.volume[o] + (this.volume[o + 1] - this.volume[o]) * ty) * w;
      }
      if (!withDistances) continue;
      const d = this.distances(i, j);
      this.nearly += (d[iy] + (d[iy + 1] - d[iy]) * ty) * w;
    }
    return sum;
  }

  /** Metres to the ground from the point last asked about with `roughly`. */
  public nearly = 0;

  /** Goes to a column of the world. False if nothing has been carved or added there. */
  public stand(x: number, z: number, withDistances = true): boolean {
    const fx = (x + SDF_HALF_XZ) / CELL;
    const fz = (z + SDF_HALF_XZ) / CELL;
    this.lo = 0;
    this.hi = -1;
    if (fx <= 1 || fz <= 1 || fx >= DELTA_NX - 2 || fz >= DELTA_NZ - 2) return false;
    const ix = Math.floor(fx);
    const iz = Math.floor(fz);
    const { added, away, volume } = this;
    const [wx, , wz] = this.weights;
    smooth(fx - ix, wx);
    smooth(fz - iz, wz);
    let lo = DELTA_NY;
    let hi = -1;
    for (let j = 0; j < 4; j++) {
      for (let i = 0; i < 4; i++) {
        const key = (iz - 1 + j) * DELTA_NX + ix - 1 + i;
        this.look(key);
        if (this.to[key] < this.from[key]) continue;
        if (this.from[key] < lo) lo = this.from[key];
        if (this.to[key] > hi) hi = this.to[key];
      }
    }
    if (hi < 0) return false;
    this.lo = lo = Math.max(0, lo - 2);
    this.hi = hi = Math.min(DELTA_NY - 1, hi + 2);
    added.fill(0, lo, hi + 1);
    away.fill(0, lo, hi + 1);
    for (let j = 0; j < 4; j++) {
      for (let i = 0; i < 4; i++) {
        const w = wx[i] * wz[j];
        const from = (iz - 1 + j) * DELTA_PLANE + (ix - 1 + i) * DELTA_NY;
        const key = (iz - 1 + j) * DELTA_NX + ix - 1 + i;
        for (let iy = this.from[key], end = this.to[key]; iy <= end; iy++) added[iy] += volume[from + iy] * w;
        if (!withDistances) continue;
        const d = this.distances(ix - 1 + i, iz - 1 + j);
        for (let iy = lo; iy <= hi; iy++) away[iy] += d[iy] * w;
      }
    }
    return true;
  }

  private read(values: Float32Array, y: number): number {
    const f = (y - SDF_MIN_Y) / ROW;
    const iy = Math.floor(f);
    if (iy < this.lo + 1 || iy > this.hi - 2) return iy < this.lo || iy > this.hi - 1 ? 0 : values[iy] + (values[iy + 1] - values[iy]) * (f - iy);
    const w = this.weights[1];
    smooth(f - iy, w);
    return values[iy - 1] * w[0] + values[iy] * w[1] + values[iy + 1] * w[2] + values[iy + 2] * w[3];
  }

  /** Metres added (< 0) or taken away (> 0) at that height of the column one stands in. */
  public change(y: number): number {
    return this.hi < 0 ? 0 : this.read(this.added, y);
  }

  /** Metres from there to the ground there was, < 0 below it. Only where something has changed. */
  public distance(y: number): number {
    return this.read(this.away, y);
  }
}

/** How much of what one sees at a point is the work of the 3D brushes, 0-1. */
export function carvedShare(change: number): number {
  const t = Math.min(1, Math.max(0, (Math.abs(change) - 0.25) / 2.75));
  return t * t * (3 - 2 * t);
}
