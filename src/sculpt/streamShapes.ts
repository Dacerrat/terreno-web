import { type Basin, FINE, Flow, metresAt, SIDE, WET } from './flow.js';
import { bumps, clamp, lerp, ramp } from './geology.js';
import { SDF_HMAP_RES as SIDE_OF_GROUND } from '../sdf/karstTypes.js';
import { luck, type Station, STEP, type Stream } from './streams.js';

const GRAVITY = 9.8;
/** Steeper than this (metres down for each one along) the water is no longer a surface: it slides and falls. */
const TUMBLES = 0.85;
/** The least it has to go down for that to count, metres. */
const TUMBLE = 0.32;
/** How far the ripples of a fall can be seen, metres. */
const RIPPLES = 18;

/** The surface of pools and shallows. */
export interface Sheet {
  position: Float32Array;
  normal: Float32Array;
  /** Metres a second eastwards and southwards, air in the water and turmoil (0-1). */
  flow: Float32Array;
  /** Depth, and how much of the surface a fall takes the place of (0-1). */
  water: Float32Array;
  /** Where the ripples come from, x and z, and how high they are (0-1): the nearest place where water falls into the pool. */
  from: Float32Array;
  index: Uint32Array;
}

/** Water that falls, or slides down steep rock: sheets woven with the ways of many drops side by side. */
export interface Veils {
  position: Float32Array;
  normal: Float32Array;
  /** Metres across, seconds since it left the edge, chance, and how far the side of the sheet is (0 there, 1 well inside). */
  own: Float32Array;
  /** How much water there is and how much of it has nothing under it, 0-1. */
  body: Float32Array;
  index: Uint32Array;
}

/** Where falling water lands. */
export interface Splash {
  x: number;
  y: number;
  z: number;
  /** Which way it was going. */
  dx: number;
  dz: number;
  drop: number;
  wide: number;
}

/** A stone in the bed or on its banks. */
export interface StreamStone {
  x: number;
  /** Ground it lies on. */
  y: number;
  z: number;
  size: number;
  chance: number;
}

export interface StreamShapes {
  sheet: Sheet;
  veils: Veils;
  splashes: Splash[];
  stones: StreamStone[];
  /** Squares of two points of the fine grid to the side where the water gets to, or nearly: see `Paint.setSoaked`. */
  soaked: Int32Array;
}

/** What a stretch of a stream is like, beyond its stations. */
interface Course {
  st: Station[];
  tx: Float32Array;
  tz: Float32Array;
  /** Metres to the next lip and from the last fall. */
  toLip: Float32Array;
  since: Float32Array;
}

function courseOf({ stations: st }: Stream): Course {
  const n = st.length;
  const c: Course = { st, tx: new Float32Array(n), tz: new Float32Array(n), toLip: new Float32Array(n).fill(99), since: new Float32Array(n).fill(99) };
  for (let i = 0; i < n; i++) {
    const [a, b] = [st[Math.max(0, i - 1)], st[Math.min(n - 1, i + 1)]];
    const len = Math.hypot(b.x - a.x, b.z - a.z) || 1;
    c.tx[i] = (b.x - a.x) / len;
    c.tz[i] = (b.z - a.z) / len;
  }
  let d = 99;
  for (let i = n - 1; i >= 0; i--) c.toLip[i] = d = st[i].fall === 1 ? 0 : d + STEP;
  d = 99;
  for (let i = 0; i < n; i++) c.since[i] = d = st[i].fall !== 2 && i > 0 && st[i - 1].fall !== 0 ? 0 : d + STEP;
  return c;
}

/** Many small ones and few large. */
const sizeOf = (min: number, max: number, chance: number): number => Math.min(max, min * Math.pow(1 - chance * 0.995, -1 / 1.9));

const FEET: readonly [number, number][] = [[0, 0], ...[0, 1, 2, 3, 4, 5].map((k): [number, number] => [Math.cos((k * Math.PI) / 3), Math.sin((k * Math.PI) / 3)])];

function layStones(c: Course, seed: number, ground: (x: number, z: number) => number, out: StreamStone[]): void {
  const { st } = c;
  const mine: StreamStone[] = [];
  const put = (i: number, along: number, off: number, size: number, chance: number): void => {
    const x = st[i].x + c.tx[i] * along - c.tz[i] * off;
    const z = st[i].z + c.tz[i] * along + c.tx[i] * off;
    let [lo, hi] = [Infinity, -Infinity];
    for (const [a, b] of FEET) {
      const y = ground(x + a * size * 0.36, z + b * size * 0.36);
      lo = Math.min(lo, y);
      hi = Math.max(hi, y);
    }
    // It has to lie on something: neither over the edge of a drop nor against a wall.
    if (!(hi - lo < 0.12 + size * 0.34) || lo < st[i].floor - 0.6) return;
    if (mine.some((s) => Math.abs(s.x - x) < 3 && Math.hypot(s.x - x, s.z - z) < (s.size + size) * 0.4)) return;
    mine.push({ x, y: lerp(lo, hi, 0.2), z, size, chance });
  };
  for (let i = 0; i < st.length; i++) {
    const s = st[i];
    if (s.fall === 2 || s.pond || s.level < 0.15) continue;
    const r = (k: number): number => luck(i * 37 + k, seed);
    // Floods leave them in heaps: here a jumble, there none.
    const heap = clamp(0.5 + bumps(s.x, s.z, 7, seed & 63) * 0.9, 0.06, 1);
    if (s.fall === 1) {
      // A step stands because of the boulders that hold it.
      const big = 0.42 + s.half * 0.2;
      for (const side of [-1, 1]) {
        if (r(side + 1) < 0.35 + 0.5 * heap) put(i, -0.5 - 0.7 * r(side + 3), side * s.half * (0.85 + 0.4 * r(side + 5)), big * (0.7 + 0.8 * r(side + 7)), r(side + 9));
        if (r(side + 11) < heap) put(i, -0.3 - 1.4 * r(side + 13), side * (s.half + 0.3 + 0.7 * r(side + 15)), big * (0.4 + 0.9 * r(side + 17)), r(side + 19));
      }
      if (s.half > 1.1 && r(20) < 0.6) put(i, -0.5 - 0.4 * r(21), (r(22) - 0.5) * 1.3 * s.half, big * (0.55 + 0.4 * r(23)), r(24));
      continue;
    }
    for (let k = 0; k < 7; k++) {
      if (r(30 + k) > heap * 0.72) continue;
      const side = r(40 + k) < 0.5 ? -1 : 1;
      put(i, (r(50 + k) - 0.5) * STEP * 1.4, side * (s.half * (0.72 + 0.5 * r(60 + k)) + 0.7 * r(70 + k) ** 2), sizeOf(0.15, 0.7 + s.half * 0.25, r(80 + k)), r(90 + k));
    }
    // Shallows between two pools are full of them.
    const shallow = c.toLip[i] > 3 && c.since[i] > 4 ? 0.8 : 0.3;
    for (let k = 0; k < 4; k++) {
      if (r(100 + k) < shallow * (0.35 + 0.65 * heap)) put(i, (r(110 + k) - 0.5) * STEP, (r(120 + k) - 0.5) * 1.8 * s.half, sizeOf(0.16, 0.45 + s.half * 0.22, r(130 + k)), r(140 + k));
    }
  }
  out.push(...mine);
}

/** Small stones along the water's edge, wherever it has turned out to be: in drifts, with bare stretches in between. */
function layShore({ count, known, depth, ground, basin, around, steep }: Flow, out: StreamStone[], most: number): void {
  const edge: number[] = [];
  for (let k = 0; k < count; k++) if ((known[k] === 1 && depth[k] < 0.22 && steep[k] < 0.4) || known[k] === 2 || known[k] === 3) edge.push(k);
  const chance = Math.min(1, (most * 3.2) / Math.max(1, edge.length));
  let n = 0;
  for (const k of edge) {
    const key = basin.keys[k];
    const r = (q: number): number => luck(key, q);
    const [x, z] = [metresAt(key % SIDE) + (r(1) - 0.5) * FINE, metresAt(Math.floor(key / SIDE)) + (r(2) - 0.5) * FINE];
    const drift = clamp(0.32 + bumps(x, z, 3.4, 17) * 0.75 + bumps(x, z, 1.1, 5) * 0.25, 0, 1);
    if (n >= most || r(3) > chance * drift) continue;
    const [e, w] = [around[0][k], around[2][k]];
    const [s, u] = [around[1][k], around[3][k]];
    if (e < 0 || w < 0 || s < 0 || u < 0 || Math.max(Math.abs(ground[e] - ground[w]), Math.abs(ground[s] - ground[u])) > FINE * 1.3) continue;
    out.push({ x, y: ground[k] - 0.01, z, size: sizeOf(0.09, 0.42, r(4)), chance: r(5) });
    n++;
  }
}

/** The way of a drop: x, y, z, seconds since the edge, and 0-1 whether it is in the air, one after another. */
type Way = number[];
const PER = 5;

interface Landing {
  x: number;
  y: number;
  z: number;
  vx: number;
  vz: number;
  /** How hard it hits, metres a second. */
  hard: number;
  /** Cubic metres a second. */
  much: number;
}

/** Lets a drop go from a place on the surface: along with the water, over the edge, and down until it ends in a pool. */
function drop(flow: Flow, x0: number, z0: number, dx: number, dz: number, push: number, aside: number, hop: number, end: (l: Omit<Landing, 'much'>) => void): Way | null {
  const { surface, depth, steep } = flow;
  let [x, z] = [x0, z0];
  let y = flow.read(surface, x, z, -1e3);
  if (y < -900) return null;
  const own = [flow.read(flow.vx, x, z, 0), flow.read(flow.vz, x, z, 0)];
  const ahead = own[0] * dx + own[1] * dz;
  const pace = Math.max(0.55, Math.min(2.4, ahead)) * push;
  let vx = dx * pace + (own[0] - ahead * dx) * 0.6 - dz * aside;
  let vz = dz * pace + (own[1] - ahead * dz) * 0.6 + dx * aside;
  let vy = 0;
  let [t, air, idle, gone] = [0, 0, 0, false];
  const top = y;
  const way: Way = [];
  const dt = 0.02;
  for (let n = 0; n < 700; n++) {
    way.push(x, y, z, t, air);
    if (gone) {
      t += dt;
      vy -= GRAVITY * dt;
    }
    x += vx * dt;
    y += vy * dt;
    z += vz * dt;
    const floor = flow.read(surface, x, z, -1e3);
    if (floor < -900) break;
    if (!gone) {
      // Still on the pool, until its surface goes down faster than it would.
      y = floor + 0.012;
      if (flow.read(steep, x, z, 0) > TUMBLES * 0.45 || top - floor > 0.05) {
        gone = true;
        vy = hop;
      } else if (n > 110) return null;
      continue;
    }
    const over = y - floor;
    air = clamp(air + (over > 0.03 ? dt : -dt) / 0.12, 0, 1);
    if (over > 0.02) continue;
    const e = FINE * 0.7;
    const gx = (flow.read(surface, x + e, z, floor) - flow.read(surface, x - e, z, floor)) / (2 * e);
    const gz = (flow.read(surface, x, z + e, floor) - flow.read(surface, x, z - e, floor)) / (2 * e);
    const lean = Math.hypot(gx, gz);
    const one = 1 / Math.sqrt(1 + lean * lean);
    const [nx, ny, nz] = [-gx * one, one, -gz * one];
    const into = Math.min(0, vx * nx + vy * ny + vz * nz);
    if (lean < 0.42 && top - y > 0.2 && flow.read(depth, x, z, 0) > 0.05) {
      way.push(x, floor, z, t, air);
      end({ x, y: floor, z, vx, vz, hard: -into });
      break;
    }
    vx -= nx * into * 1.1;
    vy -= ny * into * 1.1;
    vz -= nz * into * 1.1;
    const rub = Math.exp(-dt * (lean < 0.5 ? 2.6 : 1.5));
    vx *= rub;
    vy *= rub;
    vz *= rub;
    y = floor + 0.02;
    idle = lean < 0.42 ? idle + dt : 0;
    if (idle > 0.35 || (n > 20 && Math.hypot(vx, vy, vz) < 0.3)) break;
  }
  return gone && way.length > PER * 4 ? way : null;
}

/** An edge the water goes over: a point every so often across it, from one bank to the other. */
interface Lip {
  /** Middle, the way the water goes and the way across. */
  x: number;
  z: number;
  dx: number;
  dz: number;
  /** Metres across of its first point, and between points. */
  from: number;
  step: number;
  /** Metres ahead of the middle, and square metres a second that pass, at each. */
  ahead: number[];
  much: number[];
}

/** Where the surface breaks and the water starts to go down. */
function lipsOf(flow: Flow): Lip[] {
  const { count, depth, steep, flux, vx, vz, around, surface, basin } = flow;
  const down = (k: number): number => (Math.abs(vx[k]) > Math.abs(vz[k]) ? (vx[k] > 0 ? 0 : 2) : vz[k] > 0 ? 1 : 3);
  const edge = new Uint8Array(count);
  for (let k = 0; k < count; k++) {
    if (depth[k] < WET || flux[k] < 0.008 || steep[k] < TUMBLES) continue;
    const up = around[(down(k) + 2) % 4][k];
    if (up >= 0 && depth[up] > WET && steep[up] > TUMBLES) continue;
    let at = k;
    for (let s = 0; s < 4; s++) {
      const next = around[down(at)][at];
      if (next < 0) break;
      at = next;
    }
    if (surface[k] - surface[at] > TUMBLE) edge[k] = 1;
  }
  const lips: Lip[] = [];
  for (let first = 0; first < count; first++) {
    if (edge[first] !== 1) continue;
    const group = [first];
    edge[first] = 2;
    for (let q = 0; q < group.length; q++) {
      const key = basin.keys[group[q]];
      for (let b = -2; b <= 2; b++) {
        for (let a = -2; a <= 2; a++) {
          const o = flow.index((key % SIDE) + a, Math.floor(key / SIDE) + b);
          if (o < 0 || edge[o] !== 1 || Math.abs(surface[o] - surface[group[q]]) > 0.5) continue;
          edge[o] = 2;
          group.push(o);
        }
      }
    }
    let [x, z, sx, sz, all] = [0, 0, 0, 0, 0];
    const place = group.map((k) => [metresAt(basin.keys[k] % SIDE), metresAt(Math.floor(basin.keys[k] / SIDE))]);
    group.forEach((k, n) => {
      const pace = Math.hypot(vx[k], vz[k]) || 1;
      x += place[n][0] * flux[k];
      z += place[n][1] * flux[k];
      sx += (vx[k] / pace) * flux[k];
      sz += (vz[k] / pace) * flux[k];
      all += flux[k];
    });
    const len = Math.hypot(sx, sz);
    if (len < 1e-5 || all * FINE < 0.012) continue;
    [x, z] = [x / all, z / all];
    const [dx, dz] = [sx / len, sz / len];
    const across = place.map(([px, pz]) => (pz - z) * dx - (px - x) * dz);
    const least = Math.min(...across);
    const bins = Math.round((Math.max(...across) - least) / FINE) + 1;
    const ahead: number[] = new Array(bins).fill(NaN);
    const much: number[] = new Array(bins).fill(0);
    group.forEach((k, n) => {
      const b = Math.round((across[n] - least) / FINE);
      const s = (place[n][0] - x) * dx + (place[n][1] - z) * dz;
      if (!(ahead[b] < s)) ahead[b] = s;
      much[b] = Math.max(much[b], flux[k]);
    });
    for (let b = 0; b < bins; b++) {
      if (!Number.isNaN(ahead[b])) continue;
      let [p, q] = [b - 1, b + 1];
      while (q < bins && Number.isNaN(ahead[q])) q++;
      if (q >= bins) q = p;
      const t = q === p ? 0 : (b - p) / (q - p);
      ahead[b] = lerp(ahead[p], ahead[q], t);
      much[b] = lerp(much[p], much[q], t);
    }
    const soft = (v: number[]): number[] => v.map((m, i) => (v[Math.max(0, i - 1)] + m * 2 + v[Math.min(v.length - 1, i + 1)]) / 4);
    lips.push({ x, z, dx, dz, from: least, step: FINE, ahead: soft(soft(ahead)), much: soft(much) });
  }
  return lips;
}

/** What comes over one lip: sheets one behind another, each woven with drops that leave at a pace of their own. */
class Fall {
  public readonly layers: { ways: (Way | null)[]; chance: number }[] = [];
  public readonly landings: Landing[] = [];
  /** Metres between drops, and square metres a second at each. */
  public readonly gap: number;
  public readonly much: number[] = [];
  public readonly wide: number;

  constructor(flow: Flow, public readonly lip: Lip, seed: number, deep: number) {
    const wide = (this.wide = (lip.ahead.length - 1) * FINE + FINE * 1.2);
    const count = Math.round(clamp(wide / 0.17, 4, 34));
    this.gap = wide / count;
    const at = (values: number[], u: number): number => {
      const v = clamp((u - lip.from) / lip.step, 0, values.length - 1);
      const i = Math.min(values.length - 1, Math.floor(v));
      return lerp(values[i], values[Math.min(values.length - 1, i + 1)], v - i);
    };
    const go = (u: number, back: number, push: number, aside: number, hop: number, share: number): Way | null => {
      const s = at(lip.ahead, u) - back;
      const much = at(lip.much, u) * this.gap * share;
      return drop(flow, lip.x + lip.dx * s - lip.dz * u, lip.z + lip.dz * s + lip.dx * u, lip.dx, lip.dz, push, aside, hop, (l) => this.landings.push({ ...l, much }));
    };
    const first = lip.from - FINE * 0.6;
    for (let c = 0; c <= count; c++) this.much.push(at(lip.much, first + c * this.gap));
    for (let l = 0; l < deep; l++) {
      const chance = luck(l + 5, seed);
      const push = deep === 1 ? 1 : lerp(0.84, 1.3, l / (deep - 1));
      const ways: (Way | null)[] = [];
      for (let c = 0; c <= count; c++) {
        const u = first + c * this.gap;
        const own = bumps(u + l * 13.7, seed % 61, 0.55, 3) * 0.2 + bumps(u + l * 5.1, seed % 47, 0.21, 9) * 0.08;
        ways.push(go(u, 0.42 + 0.1 * l, push * (1 + own), own * 0.7, 0, 1 / deep));
      }
      this.layers.push({ ways, chance });
    }
  }
}

/** Pushes a point of a way off the rock, by more where that is steep: there the height of the ground is a poor guide to where it is. */
function offTheRock(flow: Flow, own: Float32Array, o: number): void {
  const [x, y, z] = [own[o], own[o + 1], own[o + 2]];
  const read = (a: number, b: number, otherwise: number): number => flow.read(flow.surface, a, b, otherwise);
  const floor = read(x, z, -1e3);
  if (floor < -900) return;
  const [gx, gz] = [(read(x + 0.3, z, floor) - read(x - 0.3, z, floor)) / 0.6, (read(x, z + 0.3, floor) - read(x, z - 0.3, floor)) / 0.6];
  const one = 1 / Math.sqrt(1 + gx * gx + gz * gz);
  const need = 0.025 + 0.07 * Math.min(2, Math.hypot(gx, gz)) - (y - floor) * one;
  if (need <= 0) return;
  own[o] -= gx * one * need;
  own[o + 1] += one * need;
  own[o + 2] -= gz * one * need;
}

/** Collects the points of the meshes. */
class Weave {
  public readonly position: number[] = [];
  public readonly normal: number[] = [];
  public readonly own: number[] = [];
  public readonly body: number[] = [];
  public readonly index: number[] = [];

  /** Weaves a sheet with ways that go side by side. `steps`: about how many rows the longest gets. */
  public sheet(flow: Flow, { ways, chance }: { ways: (Way | null)[]; chance: number }, fall: Fall, steps: number): void {
    const long = ways.map((w) => {
      if (!w) return 0;
      let s = 0;
      for (let p = PER; p < w.length; p += PER) s += Math.hypot(w[p] - w[p - PER], w[p + 1] - w[p - PER + 1], w[p + 2] - w[p - PER + 2]);
      return s;
    });
    const each = clamp(Math.max(...long) / steps, 0.12, 0.6);
    // Points at even distances along each.
    let rows: (Float32Array | null)[] = ways.map((w, c) => {
      if (!w) return null;
      const n = Math.max(3, Math.ceil(long[c] / each) + 1);
      const out = new Float32Array(n * PER);
      let [p, s, seg] = [PER, 0, 0];
      const length = (q: number): number => Math.hypot(w[q] - w[q - PER], w[q + 1] - w[q - PER + 1], w[q + 2] - w[q - PER + 2]);
      seg = length(p);
      for (let r = 0; r < n; r++) {
        const want = Math.min(long[c] - 1e-4, r * each);
        while (s + seg < want && p < w.length - PER) {
          s += seg;
          p += PER;
          seg = length(p);
        }
        const t = seg > 1e-6 ? clamp((want - s) / seg, 0, 1) : 1;
        for (let k = 0; k < PER; k++) out[r * PER + k] = lerp(w[p - PER + k], w[p + k], t);
      }
      return out;
    });
    const apart = (a: Float32Array, b: Float32Array, r: number): number => Math.hypot(a[r * PER] - b[r * PER], a[r * PER + 1] - b[r * PER + 1], a[r * PER + 2] - b[r * PER + 2]);
    const reach = Math.max(0.9, fall.gap * 4);
    // Neighbours pull at each other: water holds together.
    for (let pass = 0; pass < 3; pass++) {
      rows = rows.map((own, c) => {
        if (!own) return null;
        const out = own.slice();
        for (let r = 1; r < own.length / PER - 1; r++) {
          let m = 2;
          for (let k = 0; k < PER; k++) out[r * PER + k] = own[r * PER + k] * 2;
          for (const o of [rows[c - 1], rows[c + 1]]) {
            if (!o || r >= o.length / PER || apart(own, o, r) > reach) continue;
            m++;
            for (let k = 0; k < PER; k++) out[r * PER + k] += o[r * PER + k];
          }
          for (let k = 0; k < PER; k++) out[r * PER + k] /= m;
        }
        return out;
      });
    }
    this.spread(rows, fall);
    for (const own of rows) for (let o = PER; own && o < own.length - PER; o += PER) offTheRock(flow, own, o);
    const start = rows.map(() => -1);
    const tall = Math.max(0, ...rows.map((r) => (r ? r.length / PER : 0)));
    // Where each goes along with the next one. Not those that only meet for a moment: that would be a rag in the air.
    const joined = rows.map((a, c) => {
      const out = new Uint8Array(tall);
      const b = rows[c + 1];
      if (!a || !b) return out;
      const [la, lb] = [a.length / PER - 1, b.length / PER - 1];
      for (let r = 0; r < Math.max(la, lb) + 1; r++) out[r] = apart(a, b, Math.min(r, la, lb)) < reach * 1.6 ? 1 : 0;
      for (let r = 0; r < tall; ) {
        let e = r;
        while (e < tall && out[e] === out[r]) e++;
        if (out[r] === 1 && e - r < 8 && e - r < Math.min(la, lb)) out.fill(0, r, e);
        r = e;
      }
      return out;
    });
    const withNext = (c: number, r: number): boolean => c >= 0 && joined[c][r] === 1;
    const width = rows.map((own, c) => {
      if (!own) return null;
      const free = (way: number): Float32Array => {
        const out = new Float32Array(own.length / PER);
        for (let r = 0; r < out.length; r++) {
          let n = 0;
          while (n < 3 && withNext(way > 0 ? c + n : c - n - 1, r)) n++;
          out[r] = n / 3;
        }
        // Nothing starts or ends all at once.
        for (let pass = 0; pass < 4; pass++) for (let r = 1; r < out.length - 1; r++) out[r] = Math.min(out[r], (out[r - 1] + out[r] + out[r + 1]) / 3);
        return out;
      };
      const [a, b] = [free(-1), free(1)];
      return a.map((v, r) => Math.min(v, b[r]));
    });
    rows.forEach((own, c) => {
      if (!own || !(joined[c].includes(1) || (c > 0 && joined[c - 1].includes(1)))) return;
      start[c] = this.position.length / 3;
      const last = own.length / PER - 1;
      for (let r = 0; r <= last; r++) {
        const o = r * PER;
        this.position.push(own[o], own[o + 1], own[o + 2]);
        const [p, q] = [Math.max(0, r - 1) * PER, Math.min(last, r + 1) * PER];
        const [a, b] = [rows[c - 1], rows[c + 1]];
        const [left, right] = [a && withNext(c - 1, r) ? a : own, b && withNext(c, r) ? b : own];
        const [i, j] = [Math.min(o, left.length - PER), Math.min(o, right.length - PER)];
        const [ax, ay, az] = [own[q] - own[p], own[q + 1] - own[p + 1], own[q + 2] - own[p + 2]];
        let [bx, by, bz] = [right[j] - left[i], right[j + 1] - left[i + 1], right[j + 2] - left[i + 2]];
        if (left === right) [bx, by, bz] = [-az, 0, ax];
        // Across first, then down: it looks up and away from the rock.
        const [nx, ny, nz] = [by * az - bz * ay, bz * ax - bx * az, bx * ay - by * ax];
        const size = Math.hypot(nx, ny, nz) || 1;
        const sign = ny < 0 ? -1 : 1;
        this.normal.push((nx / size) * sign, (ny / size) * sign, (nz / size) * sign);
        this.own.push(c * fall.gap, own[o + 3], chance, width[c]![r]);
        // It comes out of the pool little by little, and goes into the next one.
        this.body.push(ramp(0.004, 0.11, fall.much[c]) * ramp(0, 3, r) * ramp(last + 0.6, last - 0.8, r), own[o + 4]);
      }
    });
    for (let c = 0; c < rows.length - 1; c++) {
      const [a, b] = [rows[c], rows[c + 1]];
      if (!a || !b) continue;
      const [la, lb] = [a.length / PER - 1, b.length / PER - 1];
      for (let r = 0; r < tall - 1 && (r < la || r < lb); r++) {
        if (!withNext(c, r) || !withNext(c, r + 1)) continue;
        const [i, j, k, m] = [start[c] + Math.min(r, la), start[c + 1] + Math.min(r, lb), start[c] + Math.min(r + 1, la), start[c + 1] + Math.min(r + 1, lb)];
        if (r < la) this.index.push(i, k, j);
        if (r < lb) this.index.push(j, k, m);
      }
    }
  }

  /** Falling water opens out: a tall fall that the rock has gathered in a gully is given its width back, row by row. */
  private spread(rows: (Float32Array | null)[], { lip, wide }: Fall): void {
    const [ax, az] = [-lip.dz, lip.dx];
    const tall = Math.max(0, ...rows.map((r) => (r ? r.length : 0)));
    const top = Math.max(...rows.map((r) => (r ? r[1] : -Infinity)));
    for (let o = PER; o < tall; o += PER) {
      const some = rows.filter((r): r is Float32Array => !!r && o < r.length - PER);
      if (some.length < 3) continue;
      const [x, y, z] = [0, 1, 2].map((k) => some.reduce((s, r) => s + r[o + k], 0) / some.length);
      const off = some.map((r) => (r[o] - x) * ax + (r[o + 2] - z) * az);
      const has = Math.max(...off) - Math.min(...off);
      // Not a short one, that has no time to.
      const wants = wide * Math.min(1.8, 0.62 + 0.2 * Math.sqrt(Math.max(0, top - y))) * ramp(3.5, 9, top - y);
      if (has >= wants) continue;
      const more = Math.min(3, wants / Math.max(has, 0.05));
      some.forEach((r, c) => {
        const by = lerp(off[c] * more, (c / (some.length - 1) - 0.5) * wants, 0.55) - off[c];
        r[o] += ax * by;
        r[o + 2] += az * by;
      });
    }
  }

  public done(): Veils {
    return { position: new Float32Array(this.position), normal: new Float32Array(this.normal), own: new Float32Array(this.own), body: new Float32Array(this.body), index: new Uint32Array(this.index) };
  }
}

/**
 * For each point, that of the quiet water beside it: itself if it is `quiet`, or the one whose level goes on under it, some
 * steps into the rock or behind what falls there. -1 where there is none.
 */
function reachOf({ count, known, around, surface, ground }: Flow, quiet: (k: number) => boolean, steps: number): Int32Array {
  const out = new Int32Array(count).fill(-1);
  let last: number[] = [];
  for (let k = 0; k < count; k++) {
    if (known[k] !== 1 || !quiet(k)) continue;
    out[k] = k;
    last.push(k);
  }
  for (let step = 0; step < steps; step++) {
    const next: number[] = [];
    for (const k of last) {
      for (const side of around) {
        const o = side[k];
        if (o < 0 || out[o] >= 0 || Math.max(surface[o], ground[o]) < surface[out[k]] - 0.02) continue;
        out[o] = out[k];
        next.push(o);
      }
    }
    last = next;
  }
  return out;
}

/** The surface of all that runs or stands still, with whatever else is known of it at each point. */
function sheetOf(flow: Flow, air: Float32Array, boil: Float32Array, hidden: Float32Array, splashes: Splash[]): Sheet {
  const { count, basin, ground, surface, known, depth, around, vx, vz } = flow;
  const position: number[] = [];
  const normal: number[] = [];
  const run: number[] = [];
  const water: number[] = [];
  const from: number[] = [];
  const index: number[] = [];
  const at = new Int32Array(count).fill(-1);
  const add = (k: number, y: number, like: number): number => {
    const v = position.length / 3;
    const [x, z] = [metresAt(basin.keys[k] % SIDE), metresAt(Math.floor(basin.keys[k] / SIDE))];
    position.push(x, y, z);
    let best: Splash | null = null;
    let least = RIPPLES;
    for (const s of splashes) {
      if (Math.abs(s.x - x) > RIPPLES || Math.abs(s.z - z) > RIPPLES || Math.abs(s.y - y) > 0.3) continue;
      const d = Math.hypot(s.x - x, s.z - z) - Math.min(2, s.drop);
      if (d < least) [least, best] = [d, s];
    }
    if (best) from.push(best.x, best.z, Math.min(1, 0.32 + 0.3 * Math.sqrt(best.drop)));
    else from.push(x + 3, z, 0);
    const slope = (p: number, q: number): number => {
      const rise = (o: number): number => (o < 0 || known[o] === 0 || known[o] > 2 || Math.abs(surface[o] - surface[like]) > 0.3 ? NaN : surface[o] - surface[like]);
      const [a, b] = [rise(p), rise(q)];
      return (Number.isNaN(a) ? (Number.isNaN(b) ? 0 : b) : Number.isNaN(b) ? -a : (b - a) / 2) / FINE;
    };
    const [gx, gz] = [slope(around[2][like], around[0][like]), slope(around[3][like], around[1][like])];
    const one = 1 / Math.sqrt(1 + gx * gx + gz * gz);
    normal.push(-gx * one, one, -gz * one);
    run.push(vx[like], vz[like], air[like], boil[like]);
    water.push(k === like ? depth[k] : Math.max(depth[like], 0.1), k === like ? hidden[k] : 0);
    return v;
  };
  // What the wet ones know, those beside them are told.
  for (const field of [vx, vz, air, boil]) {
    for (let ring = 2; ring < 8; ring++) {
      for (let k = 0; k < count; k++) {
        if (known[k] !== ring) continue;
        let [sum, m] = [0, 0];
        for (const side of around) {
          const o = side[k];
          if (o >= 0 && known[o] > 0 && known[o] < ring) {
            sum += field[o];
            m++;
          }
        }
        field[k] = m > 0 ? sum / m : 0;
      }
    }
  }
  for (let ring = 2; ring < 8; ring++) {
    for (let k = 0; k < count; k++) if (known[k] === ring) for (const side of around) if (side[k] >= 0 && known[side[k]] > 0 && known[side[k]] < ring) hidden[k] = Math.max(hidden[k], hidden[side[k]]);
  }
  const point = (k: number): number => (at[k] < 0 ? (at[k] = add(k, surface[k], k)) : at[k]);
  const pool = reachOf(flow, (k) => hidden[k] < 0.4 && flow.steep[k] < 0.3, 4);
  const lower = new Int32Array(count).fill(-1);
  for (let k = 0; k < count; k++) {
    const [r, d] = [around[0][k], around[1][k]];
    if (r < 0 || d < 0) continue;
    const x = around[0][d];
    if (x < 0) continue;
    const four = [k, r, d, x];
    if (four.some((o) => known[o] === 0)) continue;
    const ys = four.map((o) => surface[o]);
    const [lo, hi] = [Math.min(...ys), Math.max(...ys)];
    // All of it under the ground, for good.
    if (four.every((o) => surface[o] < ground[o] - 0.12 && known[o] > 2)) continue;
    let corners: number[];
    // Under a wall or a fall, or trickles that come down the rock, the pool goes on, level, until it meets the ground.
    const climbs = hi - lo > 0.5 || (four.some((o, c) => ys[c] > lo + 0.03 && hidden[o] > 0.4) && four.every((o, c) => ys[c] < lo + 0.12 || hidden[o] > 0.4));
    if (climbs && four.some((o) => pool[o] === o) && four.every((o) => pool[o] >= 0)) {
      corners = four.map((o) => (pool[o] === o ? point(o) : lower[o] < 0 ? (lower[o] = add(o, surface[pool[o]], pool[o])) : lower[o]));
    } else {
      if (hi - lo > 2.5 || four.every((o) => hidden[o] > 0.98)) continue;
      corners = four.map(point);
    }
    const [a, b, c, e] = corners;
    // Folded the way it bends least.
    if (Math.abs(ys[0] - ys[3]) < Math.abs(ys[1] - ys[2])) index.push(a, c, e, a, e, b);
    else index.push(a, c, b, b, c, e);
  }
  return { position: new Float32Array(position), normal: new Float32Array(normal), flow: new Float32Array(run), water: new Float32Array(water), from: new Float32Array(from), index: new Uint32Array(index) };
}

/** Everything there is to draw of some streams, from their stations and the ground they run over. `plain`: on a phone. */
export function shapeStreams(streams: Stream[], around: Basin, heights: Float32Array, plain = false): StreamShapes {
  const { basin, ground } = new Flow(around, heights, streams).confined();
  const flow = new Flow(basin, ground, streams);
  const stones: StreamStone[] = [];
  streams.forEach((s) => layStones(courseOf(s), Math.round(s.spring.x * 7 + s.spring.z * 13), (x, z) => flow.read(ground, x, z, NaN), stones));
  // The water goes round them.
  for (const s of stones) {
    if (s.size < 0.3) continue;
    const r = s.size * 0.5;
    const near = flow.nearest(s.x, s.z);
    if (near < 0) continue;
    const [a, b] = [basin.keys[near] % SIDE, Math.floor(basin.keys[near] / SIDE)];
    const w = Math.ceil(r / FINE);
    for (let j = -w; j <= w; j++) {
      for (let i = -w; i <= w; i++) {
        const k = flow.index(a + i, b + j);
        const d = Math.hypot(metresAt(a + i) - s.x, metresAt(b + j) - s.z) / r;
        if (k >= 0 && d < 1) ground[k] = Math.max(ground[k], s.y + s.size * 0.44 * Math.sqrt(1 - d * d));
      }
    }
  }
  flow.run(plain ? 16 : 24);

  const { count, flux, steep, depth, known, surface } = flow;
  const weave = new Weave();
  const splashes: Splash[] = [];
  const beaten = new Float32Array(count);
  const hidden = new Float32Array(count);
  lipsOf(flow).forEach((lip, n) => {
    const seed = Math.round(lip.x * 31 + lip.z * 17) + n;
    const fall = new Fall(flow, lip, seed, plain ? 2 : 3);
    for (const layer of fall.layers) {
      weave.sheet(flow, layer, fall, plain ? 34 : 60);
      for (const way of layer.ways) {
        for (let p = 0; way && p < way.length; p += PER) {
          const k = flow.nearest(way[p], way[p + 2]);
          if (k >= 0 && way[p + 3] > 0.04) hidden[k] = 1;
        }
      }
    }
    // What lands beats air into the water.
    for (const l of fall.landings) {
      const near = flow.nearest(l.x, l.z);
      if (near < 0 || l.much === 0) continue;
      const [a, b] = [basin.keys[near] % SIDE, Math.floor(basin.keys[near] / SIDE)];
      const power = (l.much * l.hard * l.hard) / 2 / (FINE * FINE * 5);
      for (let j = -3; j <= 3; j++) {
        for (let i = -3; i <= 3; i++) {
          const k = flow.index(a + i, b + j);
          if (k >= 0 && depth[k] > WET) beaten[k] += power * Math.exp(-(i * i + j * j) / 3.2);
        }
      }
    }
    // And throws some of it up, all along its foot.
    const landed = fall.landings.filter((l) => l.much > 0).sort((p, q) => (p.z - q.z) * lip.dx - (p.x - q.x) * lip.dz);
    const each = Math.max(1, Math.round((0.55 / fall.gap) * fall.layers.length));
    for (let i = 0; i < landed.length; i += each) {
      const some = landed.slice(i, i + each);
      if (some.reduce((s, l) => s + l.much, 0) < 0.012) continue;
      const mean = (of: (l: Landing) => number): number => some.reduce((s, l) => s + of(l), 0) / some.length;
      const [x, z] = [mean((l) => l.x), mean((l) => l.z)];
      splashes.push({ x, y: Math.max(...some.map((l) => l.y)), z, dx: mean((l) => l.vx) * 0.4, dz: mean((l) => l.vz) * 0.4, drop: mean((l) => l.hard) ** 2 / (2 * GRAVITY), wide: Math.max(0.35, Math.hypot(some[0].x - some[some.length - 1].x, some[0].z - some[some.length - 1].z)) });
    }
  });
  const source = new Float32Array(count);
  for (let k = 0; k < count; k++) {
    if (depth[k] < WET) continue;
    // Water that hurries down rough ground whitens by itself.
    const rough = GRAVITY * flux[k] * Math.min(1.2, steep[k]);
    source[k] = 2.6 * (1 - Math.exp(-beaten[k] / 0.9)) + 1.1 * (1 - Math.exp(-Math.max(0, rough - 0.1) / 0.8));
  }
  const air = flow.soften(flow.carry(source, 1.9), 1).map((v) => 1 - Math.exp(-v * 1.25));
  const boil = flow.soften(flow.carry(source, 0.7), 1).map((v) => 1 - Math.exp(-v * 1.9));
  // Where it goes down steeply there is no surface to be seen, whether a veil hides it or it is only a trickle.
  const beside = reachOf(flow, (k) => depth[k] > 0.1 && steep[k] < 0.2, 3);
  const cover = hidden.map((v, k) => {
    let all = v;
    let some = v;
    for (const side of flow.around) {
      if (side[k] < 0) continue;
      all = Math.min(all, hidden[side[k]]);
      some = Math.max(some, hidden[side[k]]);
    }
    // What slides down the rock behind a fall, into the pool.
    if (some > 0 && beside[k] >= 0 && surface[k] > surface[beside[k]] + 0.05) return 1;
    return Math.max(v * (0.4 + 0.6 * all) * ramp(0.5, 1, steep[k]), flow.few(k) ? ramp(0.45, 0.8, steep[k]) : ramp(0.95, 1.4, steep[k]), ramp(0.3, 0.6, steep[k]) * (beside[k] < 0 ? ramp(0.035, 0.012, flux[k]) : some > 0 ? 1 : ramp(0.085, 0.045, flux[k])));
  });
  layShore(flow, stones, plain ? 350 : 1100);
  const soaked = new Set<number>();
  for (let k = 0; k < count; k++) {
    if (!(hidden[k] > 0 || (known[k] > 0 && known[k] < 4))) continue;
    const [a, b] = [basin.keys[k] % SIDE, Math.floor(basin.keys[k] / SIDE)];
    soaked.add(Math.round(b / 2) * (SIDE_OF_GROUND * 2) + Math.round(a / 2));
  }
  return { sheet: sheetOf(flow, air, boil, cover, splashes), veils: weave.done(), splashes, stones, soaked: Int32Array.from(soaked) };
}
