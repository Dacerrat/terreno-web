/** Pixels of the three textures that the clouds are made of. */
export interface CloudNoise {
  /** 64 x 64 x 64, 32 x 32 x 32 and 512 x 512, four bytes each. */
  base: Uint8Array;
  detail: Uint8Array;
  weather: Uint8Array;
}

function hash3(ix: number, iy: number, iz: number, seed: number): number {
  let n =
    Math.imul(ix, 374761393) +
    Math.imul(iy, 668265263) +
    Math.imul(iz, 2147483647) +
    Math.imul(seed, 1274126177);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function hash2(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function fade(t: number): number {
  return t * t * t * (t * (t * 6 - 15) + 10);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function remap01(v: number, lo: number, hi: number): number {
  return clamp01((v - lo) / Math.max(hi - lo, 1e-5));
}

function modInt(a: number, m: number): number {
  const r = a % m;
  return r < 0 ? r + m : r;
}

function tileableNoise3D(u: number, v: number, w: number, period: number, seed: number): number {
  const x = u * period;
  const y = v * period;
  const z = w * period;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const z0 = Math.floor(z);
  const fx = x - x0;
  const fy = y - y0;
  const fz = z - z0;
  const sx = fade(fx);
  const sy = fade(fy);
  const sz = fade(fz);

  const ix0 = modInt(x0, period);
  const iy0 = modInt(y0, period);
  const iz0 = modInt(z0, period);
  const ix1 = (ix0 + 1) % period;
  const iy1 = (iy0 + 1) % period;
  const iz1 = (iz0 + 1) % period;

  const c000 = hash3(ix0, iy0, iz0, seed);
  const c100 = hash3(ix1, iy0, iz0, seed);
  const c010 = hash3(ix0, iy1, iz0, seed);
  const c110 = hash3(ix1, iy1, iz0, seed);
  const c001 = hash3(ix0, iy0, iz1, seed);
  const c101 = hash3(ix1, iy0, iz1, seed);
  const c011 = hash3(ix0, iy1, iz1, seed);
  const c111 = hash3(ix1, iy1, iz1, seed);

  const x00 = lerp(c000, c100, sx);
  const x10 = lerp(c010, c110, sx);
  const x01 = lerp(c001, c101, sx);
  const x11 = lerp(c011, c111, sx);
  return lerp(lerp(x00, x10, sy), lerp(x01, x11, sy), sz);
}

function buildWorleyGrid3D(period: number, seed: number): Float32Array {
  const pts = new Float32Array(period * period * period * 3);
  let p = 0;
  for (let z = 0; z < period; z++) {
    for (let y = 0; y < period; y++) {
      for (let x = 0; x < period; x++) {
        pts[p++] = 0.1 + 0.8 * hash3(x, y, z, seed + 13);
        pts[p++] = 0.1 + 0.8 * hash3(x, y, z, seed + 47);
        pts[p++] = 0.1 + 0.8 * hash3(x, y, z, seed + 83);
      }
    }
  }
  return pts;
}

function sampleInvertedWorley3D(
  u: number,
  v: number,
  w: number,
  period: number,
  pts: Float32Array,
): number {
  const x = u * period;
  const y = v * period;
  const z = w * period;
  const cx = Math.floor(x);
  const cy = Math.floor(y);
  const cz = Math.floor(z);
  const fx = x - cx;
  const fy = y - cy;
  const fz = z - cz;

  let minDistSq = 4.0;
  for (let dz = -1; dz <= 1; dz++) {
    const nz = modInt(cz + dz, period);
    const zOff = nz * period * period;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = modInt(cy + dy, period);
      const yzOff = zOff + ny * period;
      for (let dx = -1; dx <= 1; dx++) {
        const nx = modInt(cx + dx, period);
        const idx = (yzOff + nx) * 3;
        const rx = dx + pts[idx] - fx;
        const ry = dy + pts[idx + 1] - fy;
        const rz = dz + pts[idx + 2] - fz;
        const dSq = rx * rx + ry * ry + rz * rz;
        if (dSq < minDistSq) minDistSq = dSq;
      }
    }
  }
  return clamp01(1.0 - Math.sqrt(minDistSq) * 1.06);
}

function tileableNoise2D(
  u: number,
  v: number,
  periodX: number,
  periodY: number,
  seed: number,
): number {
  const x = u * periodX;
  const y = v * periodY;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const sx = fade(fx);
  const sy = fade(fy);

  const ix0 = modInt(x0, periodX);
  const iy0 = modInt(y0, periodY);
  const ix1 = (ix0 + 1) % periodX;
  const iy1 = (iy0 + 1) % periodY;

  const a = hash2(ix0, iy0, seed);
  const b = hash2(ix1, iy0, seed);
  const c = hash2(ix0, iy1, seed);
  const d = hash2(ix1, iy1, seed);
  return lerp(lerp(a, b, sx), lerp(c, d, sx), sy);
}

function buildWorleyGrid2D(period: number, seed: number): Float32Array {
  const pts = new Float32Array(period * period * 2);
  let p = 0;
  for (let y = 0; y < period; y++) {
    for (let x = 0; x < period; x++) {
      pts[p++] = 0.14 + 0.72 * hash2(x, y, seed + 17);
      pts[p++] = 0.14 + 0.72 * hash2(x, y, seed + 53);
    }
  }
  return pts;
}

function sampleInvertedWorley2D(
  u: number,
  v: number,
  period: number,
  pts: Float32Array,
): number {
  const x = u * period;
  const y = v * period;
  const cx = Math.floor(x);
  const cy = Math.floor(y);
  const fx = x - cx;
  const fy = y - cy;
  let minDistSq = 4.0;
  for (let dy = -1; dy <= 1; dy++) {
    const ny = modInt(cy + dy, period);
    const yOff = ny * period;
    for (let dx = -1; dx <= 1; dx++) {
      const nx = modInt(cx + dx, period);
      const idx = (yOff + nx) * 2;
      const rx = dx + pts[idx] - fx;
      const ry = dy + pts[idx + 1] - fy;
      const dSq = rx * rx + ry * ry;
      if (dSq < minDistSq) minDistSq = dSq;
    }
  }
  return clamp01(1.0 - Math.sqrt(minDistSq) * 1.02);
}

/**
 * The noise of the clouds. A third of a second of work: `baked.ts` has it done on another thread.
 * 1) `base3D` (64×64×64 Data3DTexture): R=Perlin-Worley macro cumulus, G=Worley4, B=Worley8, A=Worley12/billow
 * 2) `detail3D` (32×32×32 Data3DTexture): R=Worley4, G=Worley8, B=Worley12, A=pre-blended Worley FBM for crisp edge erosion
 * 3) `weather2D` (512×512 DataTexture): R=coverage, G=height/type, B=density/thickness, A=high wispy cirrus
 */
export function cloudNoise(): CloudNoise {
  // --- 1. Base 3D (64×64×64, ~1.0 MB) ---
  const baseSize = 64;
  const baseData = new Uint8Array(baseSize * baseSize * baseSize * 4);
  const bw4 = buildWorleyGrid3D(4, 101);
  const bw8 = buildWorleyGrid3D(8, 211);

  let pBase = 0;
  for (let z = 0; z < baseSize; z++) {
    const w = (z + 0.5) / baseSize;
    for (let y = 0; y < baseSize; y++) {
      const v = (y + 0.5) / baseSize;
      for (let x = 0; x < baseSize; x++) {
        const u = (x + 0.5) / baseSize;

        const p4 = tileableNoise3D(u, v, w, 4, 17);
        const p8 = tileableNoise3D(u, v, w, 8, 41);
        const p16 = tileableNoise3D(u, v, w, 16, 89);
        const perlinFbm = p4 * 0.54 + p8 * 0.3 + p16 * 0.16;

        const w4 = sampleInvertedWorley3D(u, v, w, 4, bw4);
        const w8 = sampleInvertedWorley3D(u, v, w, 8, bw8);
        const w12Approx = clamp01((1.0 - Math.abs(p16 * 2.0 - 1.0)) * 0.65 + w8 * 0.35);
        const worleyFbm = w4 * 0.625 + w8 * 0.25 + w12Approx * 0.125;

        // Classic Nubis Perlin-Worley blend: dense puffy cores with crisp rounded cellular lobes
        const perlinWorley = remap01(perlinFbm, (1.0 - worleyFbm) * 0.64, 1.0);

        baseData[pBase++] = Math.round(clamp01(perlinWorley) * 255);
        baseData[pBase++] = Math.round(clamp01(w4) * 255);
        baseData[pBase++] = Math.round(clamp01(w8) * 255);
        baseData[pBase++] = Math.round(clamp01(w12Approx) * 255);
      }
    }
  }

  // --- 2. Detail 3D (32×32×32, ~128 KB): 3 true high-frequency inverted Worley octaves ---
  const detSize = 32;
  const detData = new Uint8Array(detSize * detSize * detSize * 4);
  const dw4 = buildWorleyGrid3D(4, 313);
  const dw8 = buildWorleyGrid3D(8, 419);
  const dw12 = buildWorleyGrid3D(12, 547);

  let pDet = 0;
  for (let z = 0; z < detSize; z++) {
    const w = (z + 0.5) / detSize;
    for (let y = 0; y < detSize; y++) {
      const v = (y + 0.5) / detSize;
      for (let x = 0; x < detSize; x++) {
        const u = (x + 0.5) / detSize;

        const r = sampleInvertedWorley3D(u, v, w, 4, dw4);
        const g = sampleInvertedWorley3D(u, v, w, 8, dw8);
        const b = sampleInvertedWorley3D(u, v, w, 12, dw12);
        const fbm = clamp01(r * 0.625 + g * 0.25 + b * 0.125);

        detData[pDet++] = Math.round(r * 255);
        detData[pDet++] = Math.round(g * 255);
        detData[pDet++] = Math.round(b * 255);
        detData[pDet++] = Math.round(fbm * 255);
      }
    }
  }

  // --- 3. Weather Map 2D (512×512): R=coverage, G=height/type, B=density, A=high cirrus ---
  const wSize = 512;
  const wData = new Uint8Array(wSize * wSize * 4);
  const w2d3 = buildWorleyGrid2D(3, 607);
  const w2d6 = buildWorleyGrid2D(6, 709);

  let pW = 0;
  for (let y = 0; y < wSize; y++) {
    const v = (y + 0.5) / wSize;
    for (let x = 0; x < wSize; x++) {
      const u = (x + 0.5) / wSize;

      const wx =
        (tileableNoise2D(u, v, 3, 3, 503) - 0.5) * 0.15 +
        (tileableNoise2D(u, v, 6, 6, 521) - 0.5) * 0.055;
      const wy =
        (tileableNoise2D(u, v, 3, 3, 541) - 0.5) * 0.15 +
        (tileableNoise2D(u, v, 6, 6, 557) - 0.5) * 0.055;
      const wu = u + wx;
      const wv = v + wy;

      // R: Broken Atlantic cumulus banks (distinct separated cloud masses with deep blue sky windows)
      const cP3 = tileableNoise2D(wu, wv, 3, 3, 601);
      const cP6 = tileableNoise2D(wu, wv, 6, 6, 617);
      const cP12 = tileableNoise2D(wu, wv, 12, 12, 641);
      const cW3 = sampleInvertedWorley2D(wu, wv, 3, w2d3);
      const cW6 = sampleInvertedWorley2D(wu, wv, 6, w2d6);
      const rawCov = cP3 * 0.32 + cP6 * 0.22 + cP12 * 0.1 + cW3 * 0.24 + cW6 * 0.12;
      const coverage = remap01(rawCov, 0.26, 0.82);

      // G: Cloud top height / cumulus type (0.35 flat cumulus humilis -> 1.0 towering cumulus congestus)
      const h2 = tileableNoise2D(wu + 0.23, wv + 0.41, 2, 2, 701);
      const h5 = tileableNoise2D(wu + 0.11, wv + 0.19, 5, 5, 727);
      const heightType = clamp01(0.32 + 0.68 * (h2 * 0.6 + h5 * 0.4));

      // B: Cloud density / optical weight (drives darker moody Atlantic cloud undersides!)
      const d3 = tileableNoise2D(wu + 0.47, wv + 0.13, 3, 3, 761);
      const d7 = tileableNoise2D(wu + 0.31, wv + 0.67, 7, 7, 787);
      const density = clamp01(0.45 + 0.55 * (d3 * 0.65 + d7 * 0.35));

      // A: High-altitude wispy cirrus veil
      const cWarpX = (tileableNoise2D(u, v, 4, 4, 809) - 0.5) * 0.18;
      const cWarpY = (tileableNoise2D(u, v, 4, 4, 823) - 0.5) * 0.14;
      const cu = u + cWarpX;
      const cv = v + cWarpY;
      const sU = cu + cv;
      const sV = cv * 2.0 - cu;
      const cir1 = tileableNoise2D(sU, sV, 2, 6, 853);
      const cir2 = tileableNoise2D(sU, sV, 4, 12, 877);
      const cir3 = tileableNoise2D(sU, sV, 8, 24, 907);
      const cirMacro = tileableNoise2D(cu, cv, 3, 3, 929);
      const cirrus = clamp01(
        remap01(cir1 * 0.45 + cir2 * 0.33 + cir3 * 0.22, 0.44, 0.78) *
          remap01(cirMacro, 0.28, 0.8),
      );

      wData[pW++] = Math.round(coverage * 255);
      wData[pW++] = Math.round(heightType * 255);
      wData[pW++] = Math.round(density * 255);
      wData[pW++] = Math.round(cirrus * 255);
    }
  }

  return { base: baseData, detail: detData, weather: wData };
}
