import { DataTexture, LinearMipmapLinearFilter, RepeatWrapping, RGBAFormat, UnsignedByteType } from 'three';

function hashPeriodic(ix: number, iy: number, period: number, seed: number): number {
  const px = ((ix % period) + period) % period;
  const py = ((iy % period) + period) % period;
  let h = Math.imul(px, 374761393) ^ Math.imul(py, 668265263) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function periodicValueNoise(u: number, v: number, period: number, seed: number): number {
  const gx = u * period;
  const gy = v * period;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const fx = gx - ix;
  const fy = gy - iy;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uy = fy * fy * (3.0 - 2.0 * fy);

  const a = hashPeriodic(ix, iy, period, seed);
  const b = hashPeriodic(ix + 1, iy, period, seed);
  const c = hashPeriodic(ix, iy + 1, period, seed);
  const d = hashPeriodic(ix + 1, iy + 1, period, seed);

  const x0 = a + (b - a) * ux;
  const x1 = c + (d - c) * ux;
  return x0 + (x1 - x0) * uy;
}

function periodicFbm(u: number, v: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0.0;
  let amp = 0.5;
  let norm = 0.0;
  let p = basePeriod;
  for (let o = 0; o < octaves; o++) {
    sum += periodicValueNoise(u, v, p, seed + o * 97) * amp;
    norm += amp;
    p *= 2;
    amp *= 0.5;
  }
  return sum / norm;
}

function periodicRidged(u: number, v: number, basePeriod: number, octaves: number, seed: number): number {
  let sum = 0.0;
  let amp = 0.55;
  let norm = 0.0;
  let p = basePeriod;
  for (let o = 0; o < octaves; o++) {
    const n = periodicValueNoise(u, v, p, seed + o * 131);
    const r = 1.0 - Math.abs(n * 2.0 - 1.0);
    sum += r * r * amp;
    norm += amp;
    p *= 2;
    amp *= 0.5;
  }
  return sum / norm;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.max(0.0, Math.min(1.0, (x - e0) / (e1 - e0)));
  return t * t * (3.0 - 2.0 * t);
}

/** Tileable web of bubble-cell walls: distance to the border between the two closest cell centres. */
function cellWalls(u: number, v: number, period: number, seed: number): number {
  const gx = u * period;
  const gy = v * period;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  let d1 = 9;
  let d2 = 9;
  for (let j = iy - 1; j <= iy + 1; j++) {
    for (let i = ix - 1; i <= ix + 1; i++) {
      const dx = i + hashPeriodic(i, j, period, seed) - gx;
      const dy = j + hashPeriodic(i, j, period, seed + 7) - gy;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < d1) {
        d2 = d1;
        d1 = d;
      } else if (d < d2) d2 = d;
    }
  }
  return d2 - d1;
}

/** Replaces each value by its rank (0-1), so the top X% of the pattern covers exactly X% of the surface. */
function toRanks(values: Float32Array): Float32Array {
  // Bucket ranks are plenty for 8 bits and far faster than sorting.
  const bins = new Uint32Array(4097);
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  const bin = (v: number) => Math.min(4095, Math.floor(((v - lo) / (hi - lo)) * 4096));
  for (const v of values) bins[bin(v) + 1]++;
  for (let i = 1; i < bins.length; i++) bins[i] += bins[i - 1];
  return values.map((v) => bins[bin(v)] / values.length);
}

/**
 * Generates a tileable 512x512 organic broken sea-foam texture once on startup (~25 ms):
 * - ZERO geometric Voronoi polygons or artificial spiral swirls!
 * - Uses intense multi-octave periodic FBM domain warping over broken ridged foam filaments
 *   + turbulent frothy cloudlets + granular micro-bubbles:
 *   - R: shredded irregular lacy foam wisps (receding swash & surf edges)
 *   - G: turbulent dense broken seafoam patches (breaking wave lips & windward surf)
 *   - B: fine granular micro-bubble spray
 *   - A: net of old foam (warped bubble-cell walls at two scales), stored as ranks
 */
export function createCellularFoamTexture(size = 512): DataTexture {
  const data = new Uint8Array(size * size * 4);
  const inv = 1.0 / size;
  const web = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    const v = y * inv;
    for (let x = 0; x < size; x++) {
      const u = x * inv;

      // Two-stage heavy periodic FBM domain warp -> completely breaks any grid or polygonal structure!
      const w1x = (periodicFbm(u, v, 4, 4, 17) - 0.5) * 0.24;
      const w1y = (periodicFbm(u + 0.37, v + 0.61, 4, 4, 53) - 0.5) * 0.24;
      const u1 = u + w1x;
      const v1 = v + w1y;

      const w2x = (periodicFbm(u1, v1, 8, 3, 109) - 0.5) * 0.11;
      const w2y = (periodicFbm(u1 + 0.19, v1 + 0.43, 8, 3, 191) - 0.5) * 0.11;
      const wu = u1 + w2x;
      const wv = v1 + w2y;

      // Shredded irregular lacy wisps (warped multi-scale ridged filaments broken by FBM erosion holes)
      const wispsA = periodicRidged(wu, wv, 8, 4, 241);
      const wispsB = periodicRidged(wu + 0.27, wv + 0.51, 16, 3, 313);
      const erosionHoles = periodicFbm(wu + 0.11, wv + 0.73, 12, 4, 401);
      const laceRaw = wispsA * 0.62 + wispsB * 0.38;
      const lace = Math.min(
        1.0,
        smoothstep(0.46, 0.88, laceRaw) * smoothstep(0.24, 0.72, erosionHoles),
      );

      // Turbulent broken frothy foam (uneven shredded clouds of whitewater for wave lips)
      const frothMacro = periodicFbm(wu, wv, 6, 4, 509);
      const frothMid = periodicFbm(u1 + 0.41, v1 + 0.17, 16, 4, 617);
      const frothFine = periodicValueNoise(u, v, 64, 709);
      const froth = Math.min(
        1.0,
        smoothstep(0.28, 0.82, frothMacro * 0.45 + frothMid * 0.4 + frothFine * 0.15) *
          (0.45 + 0.55 * smoothstep(0.32, 0.82, wispsB)),
      );

      // Granular sparkling micro-bubble spray
      const grainA = periodicValueNoise(u + w2x * 0.25, v + w2y * 0.25, 48, 821);
      const grainB = periodicValueNoise(u, v, 96, 947);
      const grainC = periodicValueNoise(u, v, 192, 1087);
      const bubbles = Math.min(
        1.0,
        smoothstep(0.32, 0.86, grainA * 0.42 + grainB * 0.38 + grainC * 0.2) *
          (0.35 + 0.65 * frothMacro),
      );

      const idx = (y * size + x) * 4;
      data[idx] = Math.round(lace * 255);
      data[idx + 1] = Math.round(froth * 255);
      data[idx + 2] = Math.round(bubbles * 255);
      const holes = periodicFbm(wu + 0.63, wv + 0.29, 6, 3, 1201);
      const big = Math.min(1, cellWalls(u + w1x * 0.55, v + w1y * 0.55, 11, 1301) * 1.5);
      const small = Math.min(1, cellWalls(u1 + w2x * 0.6, v1 + w2y * 0.6, 29, 1409) * 1.7);
      web[y * size + x] = (1 - big) * 0.55 + (1 - small) * 0.3 + holes * 0.75 + bubbles * 0.12;
    }
  }

  const ranks = toRanks(web);
  for (let i = 0; i < ranks.length; i++) data[i * 4 + 3] = Math.round(ranks[i] * 255);

  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}
