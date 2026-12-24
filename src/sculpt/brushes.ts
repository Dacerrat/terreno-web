import { ridged2D3 } from '../sdf/karstNoise.js';
import { type DirtyBoundsXZ, SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import { bumps, clamp, type Ground, heightAt, lerp, ramp, weather, wobble } from './geology.js';

/** Brushes that shape the ground there is, instead of just adding to it or taking from it. */
export type ShapingBrush = 'erosion' | 'terraces' | 'crags' | 'drag';

const CELL = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);

export interface Dab {
  x: number;
  z: number;
  radius: number;
  strength: number;
  /** Seconds that the brush has been at work since the last dab. */
  dt: number;
  /** How far the pointer has come since then, metres. */
  moved: [number, number];
  /** Metres from one terrace to the next. */
  step: number;
  /** The other way round: fills gullies, dissolves terraces, wears crags down. */
  invert: boolean;
}

/** Works on the heights of the world, in place. Returns the area it has touched, or null when it is all out of the map. */
export function dab(brush: ShapingBrush, y: Float32Array, b: Dab): DirtyBoundsXZ | null {
  const N = SDF_HMAP_RES;
  const reach = b.radius + (brush === 'drag' ? Math.hypot(...b.moved) : 0) + 3;
  const lo = (v: number): number => clamp(Math.floor((v - reach + SDF_HALF_XZ) / CELL), 1, N - 2);
  const hi = (v: number): number => clamp(Math.ceil((v + reach + SDF_HALF_XZ) / CELL), 1, N - 2);
  const [x0, x1, z0, z1] = [lo(b.x), hi(b.x), lo(b.z), hi(b.z)];
  const w = x1 - x0 + 1;
  const h = z1 - z0 + 1;
  if (w < 4 || h < 4) return null;
  const was: Ground = { w, h, cell: CELL, x0: -SDF_HALF_XZ + x0 * CELL, z0: -SDF_HALF_XZ + z0 * CELL, y: new Float32Array(w * h) };
  for (let j = 0; j < h; j++) was.y.set(y.subarray((z0 + j) * N + x0, (z0 + j) * N + x0 + w), j * w);
  const now: Ground = { ...was, y: was.y.slice() };
  const force = new Float32Array(w * h);
  for (let k = 0; k < force.length; k++) {
    const x = was.x0 + (k % w) * CELL;
    const z = was.z0 + Math.floor(k / w) * CELL;
    const d = Math.hypot(x - b.x, z - b.z) / b.radius;
    force[k] = ramp(1, 0.25, d) * ramp(SDF_HALF_XZ - 2, SDF_HALF_XZ - 14, Math.max(Math.abs(x), Math.abs(z)));
  }
  const rate = clamp(b.strength * b.dt, 0, 0.2);

  if (brush === 'erosion' && !b.invert) {
    const fixed = new Uint8Array(w * h);
    const steepest = new Float32Array(w * h);
    for (let k = 0; k < fixed.length; k++) {
      const x = was.x0 + (k % w) * CELL;
      const z = was.z0 + Math.floor(k / w) * CELL;
      fixed[k] = force[k] <= 0 || was.y[k] < 0.2 ? 1 : 0;
      steepest[k] = 0.75 + 1.7 * ramp(0.35, 0.8, 0.5 + 0.5 * bumps(x, z, 17, 3));
      if (!fixed[k]) now.y[k] += bumps(x, z, 5.5, 8) * rate * 1.6;
    }
    weather(now, { fixed, rise: new Float32Array(w * h), steps: 1, cut: rate * 2.4, steepest, soft: 0.05 });
    for (let k = 0; k < force.length; k++) now.y[k] = lerp(was.y[k], now.y[k], clamp(force[k] * (0.35 + rate * 5), 0, 1));
  } else if (brush === 'erosion') {
    // What water carries off settles in the hollows.
    for (let j = 2; j < h - 2; j++) {
      for (let i = 2; i < w - 2; i++) {
        const k = j * w + i;
        const mean = (was.y[k - 2] + was.y[k + 2] + was.y[k - 2 * w] + was.y[k + 2 * w]) / 4;
        now.y[k] += Math.max(0, mean - was.y[k]) * clamp(force[k] * rate * 9, 0, 0.8);
      }
    }
  } else if (brush === 'terraces') {
    for (let k = 0; k < force.length; k++) {
      if (force[k] <= 0 || was.y[k] < 1) continue;
      const x = was.x0 + (k % w) * CELL;
      const z = was.z0 + Math.floor(k / w) * CELL;
      // They follow the hill, and none is quite level or as wide as the next.
      const off = wobble(x, z, 90, 2) * b.step * 0.7;
      const at = (was.y[k] + off) / b.step;
      const floor = Math.floor(at);
      const flat = (floor + ramp(0.62, 0.98, at - floor) + (at - floor) * 0.1) * b.step - off;
      const mean = k > w && k < force.length - w ? (was.y[k - 1] + was.y[k + 1] + was.y[k - w] + was.y[k + w]) / 4 : was.y[k];
      now.y[k] = lerp(was.y[k], b.invert ? mean : flat, clamp(force[k] * rate * (b.invert ? 9 : 4.5), 0, 0.85));
    }
  } else if (brush === 'crags') {
    for (let k = 0; k < force.length; k++) {
      if (force[k] <= 0) continue;
      const x = was.x0 + (k % w) * CELL;
      const z = was.z0 + Math.floor(k / w) * CELL;
      const size = clamp(b.radius * 0.55, 14, 60);
      const ridge = ridged2D3(x / size + 4.1, z / size + 7.7) - 0.42;
      const teeth = ridged2D3(x / (size * 0.36) + 1.3, z / (size * 0.36) + 2.9) - 0.45;
      now.y[k] += (ridge * 1.0 + teeth * 0.38) * force[k] * rate * 34 * (b.invert ? -1 : 1);
    }
  } else {
    // Takes the ground along with it, like a finger through wet sand.
    const [mx, mz] = b.moved;
    for (let k = 0; k < force.length; k++) {
      if (force[k] <= 0) continue;
      const x = was.x0 + (k % w) * CELL;
      const z = was.z0 + Math.floor(k / w) * CELL;
      const f = force[k] * clamp(0.55 + b.strength * 0.35, 0, 0.98);
      now.y[k] = lerp(was.y[k], heightAt(was, x - mx * f, z - mz * f), Math.min(1, f * 1.6));
    }
  }
  for (let j = 0; j < h; j++) {
    for (let i = 0; i < w; i++) {
      const k = j * w + i;
      if (force[k] > 0) y[(z0 + j) * N + x0 + i] = clamp(now.y[k], -18, 236);
    }
  }
  return { minX: b.x - reach, maxX: b.x + reach, minZ: b.z - reach, maxZ: b.z + reach };
}
