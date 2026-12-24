import { fbm2D3, valueNoise2D } from '../sdf/karstNoise.js';

/** A piece of the ground: heights in metres on a square grid. */
export interface Ground {
  w: number;
  h: number;
  /** Metres between points, and where the first one is. */
  cell: number;
  x0: number;
  z0: number;
  y: Float32Array;
}

export const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const ramp = (a: number, b: number, x: number): number => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

/** Bilinear height at a world point, clamped to the grid. */
export function heightAt(g: Ground, x: number, z: number): number {
  const fx = clamp((x - g.x0) / g.cell, 0, g.w - 1.001);
  const fz = clamp((z - g.z0) / g.cell, 0, g.h - 1.001);
  const i = Math.floor(fx);
  const j = Math.floor(fz);
  const o = j * g.w + i;
  const tx = fx - i;
  return lerp(lerp(g.y[o], g.y[o + 1], tx), lerp(g.y[o + g.w], g.y[o + g.w + 1], tx), fz - j);
}

/** The same ground with points further apart (or closer together) by a whole factor. */
export function resample(g: Ground, cell: number): Ground {
  const w = Math.max(2, Math.floor(((g.w - 1) * g.cell) / cell) + 1);
  const h = Math.max(2, Math.floor(((g.h - 1) * g.cell) / cell) + 1);
  const out: Ground = { w, h, cell, x0: g.x0, z0: g.z0, y: new Float32Array(w * h) };
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) out.y[j * w + i] = heightAt(g, g.x0 + i * cell, g.z0 + j * cell);
  return out;
}

const DX = [1, 0, -1, 0, 1, -1, -1, 1];
const DZ = [0, 1, 0, -1, 1, 1, -1, -1];
const AWAY = [1, 1, 1, 1, Math.SQRT2, Math.SQRT2, Math.SQRT2, Math.SQRT2];

/** Which way the water of each point goes. */
export interface Drainage {
  /** Outlets first, and each point after the one it drains to. */
  order: Int32Array;
  /** The point it drains to: itself where water leaves. */
  to: Int32Array;
  /** Water seldom runs straight at a point of the grid, but between two: the other one, and how near it goes, 0-1. */
  beside: Int32Array;
  lean: Float32Array;
  /** Metres to where it crosses the line between both. */
  run: Float32Array;
  /** Square metres whose water goes through. */
  area: Float32Array;
  /** Level at which water would stand: above the ground in hollows. */
  level: Float32Array;
}

/**
 * Drainage of a piece of ground: from the outlets upwards, lowest first, so that hollows fill up and spill over their lip
 * instead of swallowing the water (priority flood, Barnes 2014).
 */
export function drain(g: Ground, outlet: (k: number) => boolean, turn = 0): Drainage {
  const { w, h, cell, y } = g;
  const n = w * h;
  const order = new Int32Array(n);
  const to = new Int32Array(n).fill(-1);
  const beside = new Int32Array(n);
  const lean = new Float32Array(n);
  const run = new Float32Array(n);
  const area = new Float32Array(n).fill(cell * cell);
  const level = new Float32Array(n);

  const key = new Float32Array(n + 1);
  const id = new Int32Array(n + 1);
  let size = 0;
  const push = (k: number, v: number): void => {
    let i = ++size;
    while (i > 1) {
      const p = i >> 1;
      if (key[p] <= v) break;
      key[i] = key[p];
      id[i] = id[p];
      i = p;
    }
    key[i] = v;
    id[i] = k;
  };
  const pop = (): number => {
    const top = id[1];
    const v = key[size];
    const last = id[size--];
    let i = 1;
    for (;;) {
      let c = i << 1;
      if (c > size) break;
      if (c < size && key[c + 1] < key[c]) c++;
      if (key[c] >= v) break;
      key[i] = key[c];
      id[i] = id[c];
      i = c;
    }
    key[i] = v;
    id[i] = last;
    return top;
  };

  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const k = j * w + i;
      if (i > 0 && j > 0 && i < w - 1 && j < h - 1 && !outlet(k)) continue;
      to[k] = k;
      level[k] = y[k];
      push(k, y[k]);
    }
  }
  let count = 0;
  while (size > 0) {
    const k = pop();
    order[count++] = k;
    const i = k % w;
    const j = (k - i) / w;
    for (let d = 0; d < 8; d++) {
      const ni = i + DX[d];
      const nj = j + DZ[d];
      if (ni < 0 || nj < 0 || ni >= w || nj >= h) continue;
      const m = nj * w + ni;
      if (to[m] >= 0) continue;
      to[m] = k;
      run[m] = AWAY[d] * cell;
      level[m] = Math.max(y[m], level[k] + 1e-4);
      push(m, level[m]);
    }
  }
  // Out of the hollows water takes the steepest way, whatever its direction (Tarboton 1997): bound to the eight of the grid,
  // slopes would come out like folded paper. A little luck in it keeps it from running side by side for ever.
  const luck = (m: number, d: number): number => {
    const v = Math.imul(m + turn * 7919, 374761393) ^ Math.imul(d + 11, 668265263);
    return 0.8 + (((Math.imul(v ^ (v >>> 13), 1274126177) >>> 8) & 1023) / 1023) * 0.4;
  };
  const straight = [1, w, -1, -w];
  for (let c = 0; c < count; c++) {
    const k = order[c];
    beside[k] = to[k];
    if (to[k] === k || level[k] > y[k]) continue;
    const i = k % w;
    const j = (k - i) / w;
    if (i === 0 || j === 0 || i === w - 1 || j === h - 1) continue;
    let best = 0;
    const own = level[k];
    for (let d = 0; d < 8; d++) {
      // Each eighth of the way round lies between a straight neighbour and a slanting one.
      const near = straight[d >> 1];
      const side = straight[((d >> 1) + ((d & 1) === 0 ? 1 : 3)) & 3];
      const a = k + near;
      const b = a + side;
      const s1 = (own - level[a]) / cell;
      const s2 = (level[a] - level[b]) / cell;
      let t = s1 > 0 ? s2 / s1 : level[b] < own ? 1 : -1;
      if (t < 0) {
        if (s1 <= 0) continue;
        t = 0;
      }
      if (t > 1) t = 1;
      const far = Math.sqrt(1 + t * t);
      const fall = ((own - level[a] - (level[b] - level[a]) * t) / (far * cell)) * luck(k, d);
      if (fall <= best || (t < 1 && level[a] >= own) || (t > 0 && level[b] >= own)) continue;
      best = fall;
      to[k] = a;
      beside[k] = b;
      lean[k] = t;
      run[k] = far * cell;
    }
  }
  for (let c = count - 1; c >= 0; c--) {
    const k = order[c];
    if (to[k] === k) continue;
    const part = Math.atan(lean[k]) / (Math.PI / 4);
    area[to[k]] += area[k] * (1 - part);
    if (part > 0) area[beside[k]] += area[k] * part;
  }
  return { order, to, beside, lean, run, area, level };
}

export interface Weather {
  /** The ground there was before: it does not come down, only what has been laid on it. */
  old?: Float32Array;
  /** Points that keep their height, and where the water leaves. */
  fixed: Uint8Array;
  /** Metres that each point is pushed up in a step. */
  rise: Float32Array;
  steps: number;
  /** How fast streams cut down: 1 leaves room for a net of valleys. */
  cut: number;
  /** Steepest slope the ground stands at, for each point. */
  steepest: Float32Array;
  /** 0-1: how much the tops are rounded in each step. */
  soft: number;
}

/** Where a slope has gathered this much, square metres, water starts to run in a bed. */
const HEAD = 90;

/**
 * Lets time go by over a piece of ground: it is pushed up, streams cut their valleys the deeper the more water they carry,
 * and slopes slide until they hold (the stream power law, solved from the outlets upwards: Braun and Willett 2013,
 * Cordonnier et al. 2016).
 */
export function weather(g: Ground, o: Weather): void {
  const { w, h, y } = g;
  const smooth = new Float32Array(y.length);
  for (let s = 0; s < o.steps; s++) {
    const d = drain(g, (k) => o.fixed[k] === 1, s);
    for (let c = 0; c < d.order.length; c++) {
      const k = d.order[c];
      const r = d.to[k];
      if (r === k || o.fixed[k]) continue;
      const bed = (o.cut * Math.pow(d.area[k] / HEAD, 0.5)) / d.run[k];
      const below = y[r] + (y[d.beside[k]] - y[r]) * d.lean[k];
      // Old cliffs stay: what falls is only what lies on them, though water bites into its edge.
      const cliff = o.old ? Math.max(0, o.old[k] - o.old[r] - (o.old[d.beside[k]] - o.old[r]) * d.lean[k]) : 0;
      let v = (y[k] + o.rise[k] + bed * (below + cliff * 0.62)) / (1 + bed);
      const top = below + cliff + o.steepest[k] * d.run[k];
      if (v > top) v = top;
      y[k] = v;
    }
    if (o.soft > 0) {
      smooth.set(y);
      for (let j = 1; j < h - 1; j++) {
        for (let i = 1; i < w - 1; i++) {
          const k = j * w + i;
          if (o.fixed[k]) continue;
          const mean = (smooth[k - 1] + smooth[k + 1] + smooth[k - w] + smooth[k + w]) * 0.25;
          y[k] += (mean - smooth[k]) * o.soft;
        }
      }
    }
  }
}

/** Metres from each point to the nearest one that `is` true (two sweeps, a few per cent off). */
export function distanceTo(g: Ground, is: (k: number) => boolean): Float32Array {
  const { w, h, cell } = g;
  const out = new Float32Array(w * h);
  for (let k = 0; k < out.length; k++) out[k] = is(k) ? 0 : 1e6;
  const slant = cell * Math.SQRT2;
  const long = cell * Math.sqrt(5);
  for (const way of [1, -1]) {
    for (let n = 0; n < w * h; n++) {
      const k = way > 0 ? n : w * h - 1 - n;
      const i = k % w;
      const j = (k - i) / w;
      let v = out[k];
      const look = (di: number, dj: number, step: number): void => {
        const a = i + di;
        const b = j + dj;
        if (a < 0 || b < 0 || a >= w || b >= h) return;
        const t = out[b * w + a] + step;
        if (t < v) v = t;
      };
      look(-way, 0, cell);
      look(0, -way, cell);
      look(-way, -way, slant);
      look(way, -way, slant);
      look(-2 * way, -way, long);
      look(2 * way, -way, long);
      look(-way, -2 * way, long);
      look(way, -2 * way, long);
      out[k] = v;
    }
  }
  return out;
}

/** Even noise, -1 to 1, with features of about `size` metres. */
export const wobble = (x: number, z: number, size: number, seed: number): number => (fbm2D3(x / size + seed * 1.37, z / size + seed * 2.11) - 0.5) * 2;
export const bumps = (x: number, z: number, size: number, seed: number): number => (valueNoise2D(x / size + seed * 3.71, z / size + seed * 0.93) - 0.5) * 2;
