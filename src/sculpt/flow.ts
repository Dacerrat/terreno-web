import { SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import { clamp, lerp, ramp } from './geology.js';
import { meets, pondCells, type Station, STEP, type Stream } from './streams.js';

/** Metres between points of the grid the water runs on: a whole number of them fits in each cell of the ground's. */
export const FINE = SDF_WORLD_XZ / (SDF_HMAP_RES - 1) / 4;
/** Points of that grid from one side of the map to the other. */
export const SIDE = 2048;
export const cellAt = (v: number): number => Math.round((v + SDF_HALF_XZ) / FINE);
export const metresAt = (i: number): number => -SDF_HALF_XZ + i * FINE;

const GRAVITY = 9.8;
/** Drag of a bed full of stones. */
const DRAG = 0.075;
/** Water that runs downhill is held back by its own turmoil: how many times the speed of a wave it can reach. */
const FASTEST = 1.35;
/** Deeper than this it runs no faster, metres. */
const DEEP = 1.2;
/** What dry ground beside a bed drinks up, metres a second. */
const THIRST = 0.12;
/** How far beyond its bed the water of a pool is looked for, metres. */
const BESIDE = 7;
/** Metres of water that count as such. */
export const WET = 0.008;

/** The ground around some streams, where their water may go: points of the fine grid, a number each. */
export interface Basin {
  keys: Int32Array;
  /** The stream each one belongs to, and its nearest station. */
  owner: Int16Array;
  station: Int16Array;
  /** 0 in the bed and beside it, 1 where the ground drinks up whatever gets there. */
  thirst: Float32Array;
}

export function basinOf(streams: Stream[], hmap: Float32Array): Basin {
  const at = new Int32Array(SIDE * SIDE);
  const keys: number[] = [];
  const owner: number[] = [];
  const station: number[] = [];
  const gap: number[] = [];
  const thirst: number[] = [];
  const claim = (key: number, o: number, i: number, d: number, dry: number): void => {
    const k = at[key] - 1;
    if (k < 0) {
      at[key] = keys.length + 1;
      keys.push(key);
      owner.push(o);
      station.push(i);
      gap.push(d);
      thirst.push(dry);
      return;
    }
    thirst[k] = Math.min(thirst[k], dry);
    if (d >= gap[k]) return;
    owner[k] = o;
    station[k] = i;
    gap[k] = d;
  };
  streams.forEach(({ stations }, o) => {
    stations.forEach((s, i) => {
      // Out at sea there is nothing of it to be seen.
      if (s.level < 0.1 && s.floor < -0.8) return;
      const safe = s.half + (s.fall === 2 ? 1.7 : 1.0);
      const reach = safe + BESIDE;
      for (let b = cellAt(s.z - reach); b <= cellAt(s.z + reach); b++) {
        for (let a = cellAt(s.x - reach); a <= cellAt(s.x + reach); a++) {
          const d = Math.hypot(metresAt(a) - s.x, metresAt(b) - s.z);
          // Where two streams meet, the wider one has it.
          if (d < reach) claim(b * SIDE + a, o, i, d - s.half * 0.35, ramp(safe, safe + 2.3, d));
        }
      }
    });
  });
  const ponds = pondCells(hmap, streams);
  if (ponds.size > 0) {
    // Whose they are: the nearest of the stations that lie in one.
    const wet = streams.flatMap(({ stations }, o) => stations.flatMap((s, i) => (s.pond ? [{ s, o, i }] : [])));
    for (const k of ponds.keys()) {
      const [a, b] = [(k % SDF_HMAP_RES) * 4, Math.floor(k / SDF_HMAP_RES) * 4];
      let best = wet[0];
      let least = Infinity;
      for (const w of wet) {
        const d = Math.hypot(metresAt(a) - w.s.x, metresAt(b) - w.s.z);
        if (d < least) [least, best] = [d, w];
      }
      for (let j = -14; j <= 14; j++) for (let i = -14; i <= 14; i++) claim((b + j) * SIDE + a + i, best.o, best.i, least, Math.max(Math.abs(i), Math.abs(j)) > 4 ? 1 : 0);
    }
  }
  return { keys: Int32Array.from(keys), owner: Int16Array.from(owner), station: Int16Array.from(station), thirst: Float32Array.from(thirst) };
}

/** Water that has been running for a while: everything about it at each point of its basin. */
export class Flow {
  public readonly count: number;
  /** Where each point of the grid is in the lists, plus one; 0 for those outside. */
  private readonly at = new Int32Array(SIDE * SIDE);
  /** Depth, metres. */
  public readonly depth: Float32Array;
  /** Height of the surface; under the ground beside the water, so that both meet where they should. */
  public readonly surface: Float32Array;
  /** Metres a second. */
  public readonly vx: Float32Array;
  public readonly vz: Float32Array;
  /** 1 under water; 2, 3 and so on, up to 7, as many steps away from it less one; 0 beyond. */
  public readonly known: Uint8Array;
  /** What passes, square metres a second. */
  public readonly flux: Float32Array;
  private usual = new Float32Array(0);
  /** How steep the surface is, metres down for each one along. */
  public readonly steep: Float32Array;
  /** The four around each point: east, south, west and north, or -1. */
  public readonly around: [Int32Array, Int32Array, Int32Array, Int32Array];

  constructor(
    public readonly basin: Basin,
    /** Height of the ground, stones and all. */
    public readonly ground: Float32Array,
    private readonly streams: Stream[],
  ) {
    const { keys } = basin;
    const n = (this.count = keys.length);
    for (let k = 0; k < n; k++) this.at[keys[k]] = k + 1;
    const side = (step: number): Int32Array => Int32Array.from(keys, (key) => this.at[key + step] - 1);
    this.around = [side(1), side(SIDE), side(-1), side(-SIDE)];
    this.depth = new Float32Array(n);
    this.surface = new Float32Array(n);
    this.vx = new Float32Array(n);
    this.vz = new Float32Array(n);
    this.flux = new Float32Array(n);
    this.known = new Uint8Array(n);
    this.steep = new Float32Array(n);
  }

  /** The point of a place on the grid, or -1. */
  public index(a: number, b: number): number {
    return a < 0 || b < 0 || a >= SIDE || b >= SIDE ? -1 : this.at[b * SIDE + a] - 1;
  }

  public nearest(x: number, z: number): number {
    return this.index(cellAt(x), cellAt(z));
  }

  /** `field` between its points, or `otherwise` outside. */
  public read(field: Float32Array, x: number, z: number, otherwise: number): number {
    const u = (x + SDF_HALF_XZ) / FINE;
    const v = (z + SDF_HALF_XZ) / FINE;
    const [a, b] = [Math.floor(u), Math.floor(v)];
    const [i, j, k, m] = [this.index(a, b), this.index(a + 1, b), this.index(a, b + 1), this.index(a + 1, b + 1)];
    if (i < 0 || j < 0 || k < 0 || m < 0) return otherwise;
    return lerp(lerp(field[i], field[j], u - a), lerp(field[k], field[m], u - a), v - b);
  }

  /** What each station of a stream carries, cubic metres a second: more and more on its way down. */
  private carried(): Float32Array[] {
    return this.streams.map(({ spring, stations }) => {
      const long = Math.max(stations.length * STEP, 60);
      return Float32Array.from(stations, (_, i) => 0.13 * Math.pow(spring.width * lerp(0.5, 1, Math.sqrt(clamp((i * STEP) / long, 0, 1))), 1.35));
    });
  }

  /** The same with what others bring, and what those took in. */
  private withOthers(carried: Float32Array[]): Float32Array[] {
    const joins = this.joins();
    let all = carried;
    for (let round = 0; round < 3; round++) {
      const next = carried.map((c) => c.slice());
      joins.forEach((j, o) => {
        if (j) for (let i = j.from; i < next[j.into].length; i++) next[j.into][i] += all[o][all[o].length - 1];
      });
      all = next;
    }
    return all;
  }

  /**
   * The part of its basin that the water can get to: the beds with their banks, and whatever beside them lies lower than the
   * water and holds it. Where it would run away downhill it is left to the thirst of the ground.
   */
  public confined(): { basin: Basin; ground: Float32Array } {
    const { count: n, ground, around, basin } = this;
    const { keys, owner, station } = basin;
    const thirst = basin.thirst.slice();
    const levels = this.levels(this.withOthers(this.carried()));
    const level = (k: number): number => levels[owner[k]][station[k]];
    const low = (k: number): boolean => ground[k] < level(k) + 0.02;
    const seen = new Uint8Array(n);
    let edge: number[] = [];
    for (let first = 0; first < n; first++) {
      if (seen[first] || basin.thirst[first] === 0 || !low(first)) continue;
      const pool = [first];
      seen[first] = 1;
      let [fed, leaks] = [false, false];
      for (let q = 0; q < pool.length; q++) {
        const k = pool[q];
        if (ground[k] < level(k) - 1.4) leaks = true;
        for (const side of around) {
          const o = side[k];
          if (o < 0) leaks = true;
          else if (basin.thirst[o] === 0) fed ||= low(o);
          else if (!seen[o] && low(o)) {
            seen[o] = 1;
            pool.push(o);
          }
        }
      }
      if (!fed || leaks) continue;
      for (const k of pool) thirst[k] = 0;
      edge.push(...pool);
    }
    // And the banks around it.
    const kept = Uint8Array.from(thirst, (v) => (v < 1 ? 1 : 0));
    for (let step = 0; step < 6; step++) {
      const next: number[] = [];
      for (const k of edge) {
        for (const side of around) {
          const o = side[k];
          if (o < 0 || (kept[o] && thirst[o] === 0)) continue;
          kept[o] = 1;
          if (step < 4) thirst[o] = 0;
          next.push(o);
        }
      }
      edge = next;
    }
    const list: number[] = [];
    for (let k = 0; k < n; k++) if (kept[k]) list.push(k);
    const some = Int32Array.from(list);
    // What gets to its limits runs away.
    for (const k of list) if (around.some((side) => side[k] < 0 || !kept[side[k]])) thirst[k] = 60;
    return {
      basin: { keys: some.map((k) => keys[k]), owner: Int16Array.from(some, (k) => owner[k]), station: Int16Array.from(some, (k) => station[k]), thirst: Float32Array.from(some, (k) => thirst[k]) },
      ground: Float32Array.from(some, (k) => ground[k]),
    };
  }

  /** Which stream, if any, each one runs into, and where. */
  private joins(): ({ into: number; from: number } | null)[] {
    return this.streams.map((side, o) => {
      const into = this.streams.findIndex((other, q) => q !== o && meets(other, side) >= 0);
      return into < 0 ? null : { into, from: meets(this.streams[into], side) };
    });
  }

  /**
   * The level at each station for the water it carries, from the sea upwards: it stands behind each lip as high as it takes
   * to get over it. The sections are those of the ground as it is.
   */
  private levels(carried: Float32Array[]): Float32Array[] {
    return this.streams.map(({ stations }, o) => {
      const out = new Float32Array(stations.length);
      let below = -Infinity;
      for (let i = stations.length - 1; i >= 0; i--) {
        const s = stations[i];
        const [p, q] = [stations[Math.max(0, i - 1)], stations[Math.min(stations.length - 1, i + 1)]];
        const len = Math.hypot(q.x - p.x, q.z - p.z) || 1;
        const [nx, nz] = [-(q.z - p.z) / len, (q.x - p.x) / len];
        const reach = Math.ceil((s.half + 1.4) / FINE);
        const cut: number[] = [];
        let low = 0;
        for (let k = -reach; k <= reach; k++) {
          cut.push(this.read(this.ground, s.x + nx * k * FINE, s.z + nz * k * FINE, 1e4));
          if (cut[cut.length - 1] < cut[low] && Math.abs(k) * FINE < s.half + 0.5) low = cut.length - 1;
        }
        // What passes at the speed of its own waves, which is how water goes over an edge.
        const passes = (level: number): number => {
          let [area, wide] = [0, 0];
          for (const way of [-1, 1]) {
            for (let k = way < 0 ? low - 1 : low; k >= 0 && k < cut.length && cut[k] < level; k += way) {
              area += (level - cut[k]) * FINE;
              wide += FINE;
            }
          }
          return wide > 0 ? area * Math.sqrt((GRAVITY * area) / wide) : 0;
        };
        let [lo, hi] = [cut[low], cut[low] + 1.6];
        for (let n = 0; n < 14; n++) {
          const mid = (lo + hi) / 2;
          if (passes(mid) < carried[o][i]) lo = mid;
          else hi = mid;
        }
        out[i] = Math.max(hi, below + 0.002);
        if (cut[low] > 1e3) out[i] = s.level;
        below = out[i];
      }
      return out;
    });
  }

  /** Lets it run for some seconds. */
  public run(seconds: number): void {
    const { count: n, ground, depth, around, basin } = this;
    const carried = this.carried();
    const wanted = this.withOthers(carried);
    const levels = this.levels(wanted);
    const { owner, station } = basin;
    const h = depth;
    for (let k = 0; k < n; k++) {
      const s = this.streams[owner[k]].stations[station[k]];
      h[k] = basin.thirst[k] === 0 ? Math.max(0, levels[owner[k]][station[k]] - ground[k]) : 0;
      if (s.fall === 2) h[k] = Math.min(h[k], 0.12);
    }

    // From each point to the one east of it, and to the one south of it.
    const from: number[] = [];
    const to: number[] = [];
    for (const side of [around[0], around[1]]) {
      for (let k = 0; k < n; k++) {
        if (side[k] < 0) continue;
        from.push(k);
        to.push(side[k]);
      }
    }
    const [A, B] = [Int32Array.from(from), Int32Array.from(to)];
    const faces = A.length;
    const q = new Float32Array(faces);
    const out = new Float32Array(n);
    const share = new Float32Array(n);
    const wells: [number, number][] = [];
    this.streams.forEach(({ stations }, o) => {
      stations.forEach((s, i) => {
        const more = carried[o][i] - (i > 0 ? carried[o][i - 1] : 0);
        // Where it is born, and by the banks all the way down.
        const k = this.nearest(s.x, s.z);
        if (k >= 0 && more > 0) wells.push([k, more / (FINE * FINE)]);
      });
    });
    const sea: number[] = [];
    for (let k = 0; k < n; k++) if (ground[k] < -0.12) sea.push(k);

    const dt = (0.62 * FINE) / Math.sqrt(GRAVITY * DEEP);
    const steps = Math.ceil(seconds / dt);
    const settled = Math.floor(steps * 0.8);
    const meanDepth = new Float32Array(n);
    const meanFlow = new Float32Array(faces);
    const run = dt / FINE;
    // More than half of the basin is dry: only what has water near is gone through, and looked up again every so often.
    const wetted = new Uint8Array(n);
    const cells = new Int32Array(n);
    const live = new Int32Array(faces);
    let [some, many] = [0, 0];
    const lookUp = (): void => {
      for (let k = 0; k < n; k++) wetted[k] = h[k] > 1e-4 ? 1 : 0;
      for (let ring = 1; ring < 4; ring++) {
        for (let f = 0; f < faces; f++) {
          const a = wetted[A[f]];
          const b = wetted[B[f]];
          if (a === ring && b === 0) wetted[B[f]] = ring + 1;
          else if (b === ring && a === 0) wetted[A[f]] = ring + 1;
        }
      }
      some = many = 0;
      for (let k = 0; k < n; k++) if (wetted[k]) cells[some++] = k;
      for (let f = 0; f < faces; f++) if (wetted[A[f]] && wetted[B[f]]) live[many++] = f;
    };
    for (let step = 0; step < steps; step++) {
      if (step % 10 === 0) lookUp();
      for (let m = 0; m < many; m++) {
        const f = live[m];
        const i = A[f];
        const j = B[f];
        const hi = h[i];
        const hj = h[j];
        if (hi < 1e-4 && hj < 1e-4) {
          q[f] = 0;
          continue;
        }
        const zi = ground[i];
        const zj = ground[j];
        const yi = zi + hi;
        const yj = zj + hj;
        let over = (yi > yj ? yi : yj) - (zi > zj ? zi : zj);
        if (over < 1e-3) {
          q[f] = 0;
          continue;
        }
        if (over > DEEP) over = DEEP;
        let v = q[f] - (GRAVITY * over * dt * (yj - yi)) / FINE;
        v /= 1 + (dt * DRAG * (v < 0 ? -v : v)) / (over * over);
        const most = over * Math.sqrt(GRAVITY * over) * FASTEST;
        v = v > most ? most : v < -most ? -most : v;
        q[f] = v;
        if (v > 0) out[i] += v;
        else out[j] -= v;
      }
      for (let m = 0; m < some; m++) {
        const k = cells[m];
        const leaves = out[k] * run;
        share[k] = leaves > h[k] ? h[k] / leaves : 1;
        out[k] = 0;
      }
      for (let m = 0; m < many; m++) {
        const f = live[m];
        let v = q[f];
        if (v === 0) continue;
        v *= v > 0 ? share[A[f]] : share[B[f]];
        q[f] = v;
        h[A[f]] -= v * run;
        h[B[f]] += v * run;
      }
      const { thirst } = basin;
      for (let m = 0; m < some; m++) {
        const k = cells[m];
        const left = h[k] - thirst[k] * THIRST * dt;
        h[k] = left > 1e-6 ? left : 0;
      }
      for (const [k, more] of wells) h[k] += more * dt;
      for (const k of sea) h[k] = -ground[k];
      if (step < settled) continue;
      for (let m = 0; m < some; m++) meanDepth[cells[m]] += h[cells[m]];
      for (let m = 0; m < many; m++) meanFlow[live[m]] += q[live[m]];
    }
    const taken = steps - settled;
    for (let k = 0; k < n; k++) h[k] = meanDepth[k] / taken;
    // What usually passes at each point of the bed it belongs to.
    this.usual = Float32Array.from(owner, (o, k) => wanted[o][station[k]] / (2 * this.streams[o].stations[station[k]].half));
    this.settle(A, B, meanFlow.map((v) => v / taken));
  }

  /** The speed at each point, from what passes between them, and the shape of the surface. */
  private settle(A: Int32Array, B: Int32Array, q: Float32Array): void {
    const { count: n, ground, depth: h, surface: y, vx, vz, flux, steep, around } = this;
    const [east, , west, north] = around;
    const pace = new Float32Array(A.length);
    const ofEast = new Int32Array(n).fill(-1);
    const ofSouth = new Int32Array(n).fill(-1);
    const [downX, downZ] = [new Float32Array(n), new Float32Array(n)];
    for (let k = 0; k < n; k++) y[k] = ground[k] + h[k];
    for (let f = 0; f < A.length; f++) {
      const [i, j] = [A[f], B[f]];
      if (east[i] === j) ofEast[i] = f;
      else ofSouth[i] = f;
      const v = q[f];
      if (v === 0) continue;
      pace[f] = v / Math.max(0.03, Math.max(y[i], y[j]) - Math.max(ground[i], ground[j]));
      if (Math.abs(v) <= 0.004) continue;
      const drop = Math.abs(y[i] - y[j]) / FINE;
      const [upper, most] = [v > 0 ? i : j, east[i] === j ? downX : downZ];
      if (drop > most[upper]) most[upper] = drop;
    }
    for (let k = 0; k < n; k++) steep[k] = Math.hypot(downX[k], downZ[k]);
    const mean = (of: Float32Array, a: number, b: number): number => ((a < 0 ? 0 : of[a]) + (b < 0 ? 0 : of[b])) / 2;
    for (let k = 0; k < n; k++) {
      const [e, s] = [ofEast[k], ofSouth[k]];
      const w = west[k] < 0 ? -1 : ofEast[west[k]];
      const u = north[k] < 0 ? -1 : ofSouth[north[k]];
      flux[k] = Math.hypot(mean(q, e, w), mean(q, s, u));
      // A film that trickles down the rock wets it, and that is all there is to see of it.
      if (steep[k] > 0.3 && flux[k] < this.usual[k] * 0.07) {
        h[k] = flux[k] = steep[k] = 0;
        y[k] = ground[k];
      }
      if (h[k] < WET) continue;
      vx[k] = mean(pace, e, w);
      vz[k] = mean(pace, s, u);
    }
    this.dryPuddles(12);
    // Beside the water its surface goes on level until the ground covers it. Where the ground falls away it dives into it.
    const known = this.known;
    for (let k = 0; k < n; k++) known[k] = h[k] > WET ? 1 : 0;
    for (let ring = 2; ring < 8; ring++) {
      const next: [number, number][] = [];
      for (let k = 0; k < n; k++) {
        if (known[k]) continue;
        // The lowest of those beside it, or it would climb up the rock behind a fall.
        let least = Infinity;
        for (const side of around) {
          const o = side[k];
          if (o >= 0 && known[o]) least = Math.min(least, y[o]);
        }
        if (least < Infinity) next.push([k, least]);
      }
      for (const [k, level] of next) {
        known[k] = ring;
        y[k] = level < ground[k] ? level : ground[k] - 0.03;
      }
    }
    for (let k = 0; k < n; k++) if (!known[k]) y[k] = ground[k] - 0.4;
  }

  /** Takes away the water that stands by itself, a few points of it, where some splashed out of its bed. */
  private dryPuddles(least: number): void {
    const { count: n, depth: h, around } = this;
    const seen = new Uint8Array(n);
    for (let first = 0; first < n; first++) {
      if (seen[first] || h[first] <= WET) continue;
      const all = [first];
      seen[first] = 1;
      for (let q = 0; q < all.length; q++) {
        for (const side of around) {
          const o = side[all[q]];
          if (o < 0 || seen[o] || h[o] <= WET) continue;
          seen[o] = 1;
          all.push(o);
        }
      }
      if (all.length < least) for (const k of all) h[k] = this.flux[k] = this.steep[k] = this.vx[k] = this.vz[k] = 0;
    }
  }

  /**
   * Something the water carries along and loses on the way: `source` is what each point gives it a second, and it lasts some
   * `seconds`. Returns how much of it there is once it changes no more.
   */
  public carry(source: Float32Array, seconds: number): Float32Array {
    const { count: n, depth: h, vx, vz, around } = this;
    let now = new Float32Array(n);
    let next = new Float32Array(n);
    let top = 0.5;
    for (let k = 0; k < n; k++) top = Math.max(top, Math.abs(vx[k]) + Math.abs(vz[k]));
    const dt = (0.8 * FINE) / top;
    const steps = Math.min(700, Math.ceil((seconds * 3.2) / dt));
    const fade = 1 / (1 + dt / seconds);
    const [cx, cz] = [Float32Array.from(vx, (v) => (v * dt) / FINE), Float32Array.from(vz, (v) => (v * dt) / FINE)];
    // The point upstream on each axis.
    const upX = Int32Array.from(vx, (v, k) => (v > 0 ? around[2][k] : around[0][k]));
    const upZ = Int32Array.from(vz, (v, k) => (v > 0 ? around[3][k] : around[1][k]));
    for (let s = 0; s < steps; s++) {
      for (let k = 0; k < n; k++) {
        if (h[k] < WET) continue;
        const own = now[k];
        const i = upX[k];
        const j = upZ[k];
        const a = Math.abs(cx[k]);
        const b = Math.abs(cz[k]);
        const c = own + a * ((i >= 0 && h[i] > WET ? now[i] : own) - own) + b * ((j >= 0 && h[j] > WET ? now[j] : own) - own) + source[k] * dt;
        next[k] = c * fade;
      }
      [now, next] = [next, now];
    }
    return now;
  }

  /** The mean of each point and those around it, only among those under water. */
  public soften(field: Float32Array, times: number): Float32Array {
    let now = field;
    for (let t = 0; t < times; t++) {
      const next = now.slice();
      for (let k = 0; k < this.count; k++) {
        if (this.depth[k] < WET) continue;
        let [sum, m] = [now[k] * 2, 2];
        for (const side of this.around) {
          const o = side[k];
          if (o < 0 || this.depth[o] < WET) continue;
          sum += now[o];
          m++;
        }
        next[k] = sum / m;
      }
      now = next;
    }
    return now;
  }

  /** Whether little of the stream goes by a point: what strays from it, down the sides. */
  public few(k: number): boolean {
    return this.flux[k] < this.usual[k] * 0.35;
  }

  /** The station nearest to a point. */
  public stationOf(k: number): Station {
    return this.streams[this.basin.owner[k]].stations[this.basin.station[k]];
  }
}
