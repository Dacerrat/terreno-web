import { shared } from '../core/shared.js';
import { BufferAttribute, BufferGeometry } from 'three';
import { attribute, cameraPosition, float, length, max, mix, positionGeometry, positionWorld, sin, smoothstep, varying, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import type { HeightGrid } from '../sdf/realMap.js';
import { clamp, lerp, ramp, wobble } from '../sculpt/geology.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';

/** Depth of the sea where nobody has measured it. */
const SEABED = -12;
/** Metres from the middle of the map to where the land ends for good, under the haze: the camera sees 28 km. */
const END = 24500;

/** Sharp crests with valleys between them, 0-1. */
const crests = (x: number, z: number, size: number, seed: number): number => {
  const [px, pz] = [x + wobble(x, z, size * 0.7, seed + 7) * size * 0.22, z + wobble(x, z, size * 0.7, seed + 11) * size * 0.22];
  const a = 1 - Math.abs(wobble(px, pz, size, seed));
  const b = 1 - Math.abs(wobble(px, pz, size * 0.43, seed + 3));
  const c = 1 - Math.abs(wobble(px, pz, size * 0.19, seed + 5));
  return clamp(a * a * 0.62 + a * b * b * 0.3 + a * c * 0.14 - 0.06, 0, 1);
};

/** A mainland out there: the way to it (radians from +x to +z) and metres to its shore. */
export interface Mainland {
  turn: number;
  far: number;
}

/**
 * The land past the edges of a region, where there are no measurements. If the region is a piece of coast with the sea to
 * the north (-z), its shore runs on to both sides; if it is an island, there is a `mainland`. Inland the hills grow into
 * mountains.
 */
export function landBeyond(g: HeightGrid, mainland?: Mainland): (x: number, z: number) => number {
  const { w, h, cell, x0, z0, data } = g;
  const [x1, z1] = [x0 + (w - 1) * cell, z0 + (h - 1) * cell];
  // Going south along an edge, the first shore that has land behind it.
  const shoreOf = (i: number): number => {
    for (let j = 0; j < h - 12; j++) {
      let land = 0;
      for (let n = 0; n < 12; n++) if (data[(j + n) * w + i] > 0) land++;
      if (land > 10 && data[j * w + i] > 0) return z0 + j * cell;
    }
    return z1;
  };
  const [west, east] = [shoreOf(0), shoreOf(w - 1)];
  const shore = (x: number): number => {
    const past = Math.max(x0 - x, x - x1, 0);
    return lerp(west, east, clamp((x - x0) / (x1 - x0), 0, 1)) + wobble(x, 3.1, 5200, 41) * 1900 * ramp(0, 5000, past) + wobble(x, 9.7, 1300, 43) * 420 * ramp(0, 1400, past);
  };
  const at = (x: number, z: number): number => data[clamp(Math.round((z - z0) / cell), 0, h - 1) * w + clamp(Math.round((x - x0) / cell), 0, w - 1)];

  return (x, z) => {
    const [bx, bz] = [clamp(x, x0, x1), clamp(z, z0, z1)];
    const past = Math.hypot(x - bx, z - bz);
    // What the edge is like there. Further out a longer stretch of it counts, or every knoll would be drawn out into a ridge.
    let edge = 0;
    const wide = past * 0.55;
    for (let n = -4; n <= 4; n++) edge += past < 1 ? at(bx, bz) : bx === x ? at(bx + (n / 4) * wide, bz) : bz === z ? at(bx, bz + (n / 4) * wide) : at(bx - Math.sign(x - bx) * ((n + 4) / 8) * wide, bz);
    edge /= 9;
    let inland = 0;
    if (mainland) {
      const [c, s] = [Math.cos(mainland.turn), Math.sin(mainland.turn)];
      const run = z * c - x * s;
      inland = x * c + z * s - mainland.far - wobble(run, 3.1, 5200, 41) * 1500 - wobble(run, 9.7, 1300, 43) * 420;
    } else inland = z - shore(x);
    const plain = 62 + 34 * wobble(x, z, 1500, 21);
    const hills = ramp(600, 5200, inland) * (70 + 470 * crests(x, z, 3600, 23));
    const peaks = ramp(6000, 18500, inland) * (380 + 1500 * crests(x, z, 6100, 29) ** 1.25);
    const own = inland <= 0 ? SEABED : lerp(2, plain + hills + peaks, ramp(0, 90, inland));
    return lerp(edge, own, ramp(0, 2400, past));
  };
}

/** That land as rings that widen with distance, in slices that can be left out when they are behind the camera. */
export function buildBeyond(g: HeightGrid, mainland?: Mainland): BufferGeometry[] {
  const height = landBeyond(g, mainland);
  const [x1, z1] = [g.x0 + (g.w - 1) * g.cell, g.z0 + (g.h - 1) * g.cell];
  const TURN = 480;
  const SLICES = 12;
  const steps = [-70, 0];
  for (let s = 70; steps[steps.length - 1] < END; s *= 1.125) steps.push(steps[steps.length - 1] + s);
  const rows = steps.length;
  const pos = new Float32Array(TURN * rows * 3);
  for (let a = 0; a < TURN; a++) {
    const turn = (a / TURN) * Math.PI * 2;
    const [dx, dz] = [Math.cos(turn), Math.sin(turn)];
    // Metres along this ray to the edge of the region.
    const edge = Math.min(dx > 0 ? x1 / dx : dx < 0 ? g.x0 / dx : Infinity, dz > 0 ? z1 / dz : dz < 0 ? g.z0 / dz : Infinity);
    for (let k = 0; k < rows; k++) {
      const r = Math.min(END, edge + steps[k]);
      const [x, z] = [dx * r, dz * r];
      // The first ring is tucked under the land that was measured.
      pos.set([x, height(x, z) - (k === 0 ? 9 : 0), z], (a * rows + k) * 3);
    }
  }
  const nor = new Float32Array(pos.length);
  const point = (a: number, k: number): number => ((a + TURN) % TURN) * rows * 3 + clamp(k, 0, rows - 1) * 3;
  for (let a = 0; a < TURN; a++) {
    for (let k = 0; k < rows; k++) {
      const [p, q, r, s] = [point(a + 1, k), point(a - 1, k), point(a, k + 1), point(a, k - 1)];
      const u = [0, 1, 2].map((c) => pos[p + c] - pos[q + c]);
      const v = [0, 1, 2].map((c) => pos[r + c] - pos[s + c]);
      const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      const len = (n[1] < 0 ? -1 : 1) / (Math.hypot(n[0], n[1], n[2]) || 1);
      nor.set(n.map((c) => c * len), point(a, k));
    }
  }
  const out: BufferGeometry[] = [];
  const [position, normal] = [new BufferAttribute(pos, 3), new BufferAttribute(nor, 3)];
  for (let slice = 0; slice < SLICES; slice++) {
    const idx: number[] = [];
    for (let a = (slice * TURN) / SLICES; a < ((slice + 1) * TURN) / SLICES; a++) {
      const b = (a + 1) % TURN;
      for (let k = 0; k < rows - 1; k++) {
        const q = [a * rows + k, a * rows + k + 1, b * rows + k, b * rows + k + 1];
        if (q.every((i) => pos[i * 3 + 1] < -1)) continue; // open sea
        idx.push(q[0], q[2], q[1], q[1], q[2], q[3]);
      }
    }
    if (idx.length === 0) continue;
    // Each slice keeps only its own points.
    const own = new Map<number, number>();
    const index = idx.map((i) => own.get(i) ?? (own.set(i, own.size), own.size - 1));
    const geo = new BufferGeometry();
    const pick = (from: BufferAttribute): BufferAttribute => {
      const arr = new Float32Array(own.size * 3);
      for (const [i, n] of own) arr.set((from.array as Float32Array).subarray(i * 3, i * 3 + 3), n * 3);
      return new BufferAttribute(arr, 3);
    };
    geo.setAttribute('position', pick(position));
    geo.setAttribute('normal', pick(normal));
    geo.setIndex(index);
    out.push(geo);
  }
  return out;
}

/** Metres of surf in front of the shore, and behind it, up to where it runs out between the rocks. */
const OUT = 46;
const IN = 9;

/** A band of surf along the shores of a region, between `from` and `to` metres from the middle of the map. */
export function buildSurf(g: HeightGrid, from: number, to = Infinity): BufferGeometry | null {
  const { w, h, cell, x0, z0, data } = g;
  const pos: number[] = [];
  const sea: number[] = [];
  const idx: number[] = [];
  const made = new Map<number, number>();
  /** The shore between two neighbours of the grid: two points, one ashore and one out at sea. */
  const shoreOn = (i: number, j: number, down: boolean): number => {
    const key = (j * w + i) * 2 + (down ? 1 : 0);
    const known = made.get(key);
    if (known !== undefined) return known;
    const [a, b] = [data[j * w + i], data[(j + (down ? 1 : 0)) * w + i + (down ? 0 : 1)]];
    const t = a / (a - b);
    const [x, z] = [x0 + (i + (down ? 0 : t)) * cell, z0 + (j + (down ? t : 0)) * cell];
    // Away from the land all around, not only from these two.
    let [sx, sz] = [0, 0];
    for (let n = -3; n <= 3; n++) {
      for (let m = -3; m <= 3; m++) {
        const v = data[clamp(j + n, 0, h - 1) * w + clamp(i + m, 0, w - 1)];
        const [px, pz] = [x0 + (i + m) * cell - x, z0 + (j + n) * cell - z];
        const s = (v > 0 ? -1 : 1) / (px * px + pz * pz + 200);
        sx += px * s;
        sz += pz * s;
      }
    }
    const len = Math.hypot(sx, sz) || 1;
    const n = pos.length / 3;
    pos.push(x - (sx / len) * IN, 0.25, z - (sz / len) * IN, x + (sx / len) * OUT, 0.25, z + (sz / len) * OUT);
    sea.push(-IN / OUT, 1);
    made.set(key, n);
    return n;
  };
  for (let j = 0; j < h - 1; j++) {
    for (let i = 0; i < w - 1; i++) {
      const away = Math.max(Math.abs(x0 + (i + 0.5) * cell), Math.abs(z0 + (j + 0.5) * cell));
      if (away < from || away >= to) continue;
      const [a, b, c, d] = [data[j * w + i] > 0, data[j * w + i + 1] > 0, data[(j + 1) * w + i] > 0, data[(j + 1) * w + i + 1] > 0];
      const cross: number[] = [];
      if (a !== b) cross.push(shoreOn(i, j, false));
      if (a !== c) cross.push(shoreOn(i, j, true));
      if (b !== d) cross.push(shoreOn(i + 1, j, true));
      if (c !== d) cross.push(shoreOn(i, j + 1, false));
      for (let n = 0; n + 1 < cross.length; n += 2) idx.push(cross[n], cross[n] + 1, cross[n + 1], cross[n + 1], cross[n] + 1, cross[n + 1] + 1);
    }
  }
  if (idx.length === 0) return null;
  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  geo.setAttribute('normal', new BufferAttribute(new Float32Array(pos.length).map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  geo.setAttribute('aSea', new BufferAttribute(new Float32Array(sea), 1));
  geo.setIndex(idx);
  return geo;
}

/** The same heights on wider steps. */
export function coarser(g: HeightGrid, by: number): HeightGrid {
  const [w, h] = [Math.floor((g.w - 1) / by) + 1, Math.floor((g.h - 1) / by) + 1];
  return { ...g, w, h, cell: g.cell * by, data: Float32Array.from({ length: w * h }, (_, k) => g.data[Math.floor(k / w) * by * g.w + (k % w) * by]) };
}

/** Height of the waves on that shore. */
export const uFarSwell = shared(1);

/** White water that comes in, breaks up and runs back, seen from a kilometre and more. */
export function createSurfMaterial(uTime: Node<'float'>): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false, fog: true });
  // A little closer to the eye along the same line of sight: the land behind it must not cut it into teeth.
  m.positionNode = cameraPosition.add(positionGeometry.sub(cameraPosition).mul(0.9965));
  const out = varying(attribute('aSea', 'float'), 'vSea') as unknown as Node<'float'>;
  const p = positionWorld.xz;
  const wide = valueNoise2D(p.mul(0.011).add(vec2(3.3, 8.1)));
  const mid = valueNoise2D(p.mul(0.047).add(vec2(uTime.mul(0.05), 4.7)));
  const fine = valueNoise2D(p.mul(0.16).add(vec2(7.1, uTime.mul(0.11))));
  const lace = fine.mul(0.55).add(valueNoise2D(p.mul(0.41).add(vec2(uTime.mul(0.17), 2.9))).mul(0.45));
  const away = max(out, 0.0);
  // Three lines of breakers on their way in, and what they leave behind.
  const coming = sin(away.mul(15.0).add(uTime.mul(0.55)).add(wide.mul(17.0)).add(mid.mul(5.0))).mul(0.5).add(0.5);
  const reach = wide.mul(0.85).add(0.2).mul(mix(float(0.5), float(1.3), smoothstep(0.4, 2.2, uFarSwell)));
  const band = smoothstep(reach, reach.mul(0.1), away.add(mid.sub(0.5).mul(0.5)));
  const white = band.mul(coming.mul(coming).mul(0.8).add(0.3)).add(smoothstep(0.12, 0.0, away).mul(0.35));
  const camDist = length(cameraPosition.sub(positionWorld));
  // From far away the lace is too fine to be seen: all that is left of it is that the sea shows through.
  const seen = mix(smoothstep(0.42, 0.72, lace.mul(0.62).add(white.mul(0.5))), white.mul(0.62), smoothstep(1800.0, 5200.0, camDist));
  m.opacityNode = seen.mul(smoothstep(0.0, 0.22, white)).mul(0.74).mul(smoothstep(1.0, 0.62, away)).mul(smoothstep(120.0, 320.0, camDist));
  m.colorNode = vec3(0.8, 0.84, 0.85).mul(lace.mul(0.35).add(0.75));
  m.roughnessNode = float(1.0);
  m.metalnessNode = float(0.0);
  return m;
}
