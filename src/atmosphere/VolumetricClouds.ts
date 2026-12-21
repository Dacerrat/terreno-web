import {
  Data3DTexture,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  RepeatWrapping,
  RGBAFormat,
  UnsignedByteType,
} from 'three';
import {
  Break,
  clamp,
  dot,
  exp,
  float,
  Fn,
  If,
  int,
  length,
  Loop,
  max,
  min,
  mix,
  normalize,
  pow,
  smoothstep,
  sqrt,
  texture,
  texture3D,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type { AtmosphereUniforms } from './atmosphereParams.js';

const PI = 3.14159265359;
export const CLOUD_EARTH_RADIUS_KM = 6371.0;
export const CLOUD_BASE_KM = 1.4;
export const CLOUD_TOP_KM = 2.8;
const CLOUD_THICK_KM = CLOUD_TOP_KM - CLOUD_BASE_KM;
const WEATHER_SCALE = 0.082; // ~12.2 km per tile -> realistic 400-1100 m Atlantic cumulus banks & coastal shadows

export interface NubisCloudTextures {
  base3D: Data3DTexture;
  detail3D: Data3DTexture;
  weather2D: DataTexture;
  dispose: () => void;
}

export interface VolumetricCloudsNodes {
  textures: NubisCloudTextures;
  computeVolumetricClouds: (rayDir: Node<'vec3'>) => Node<'vec4'>;
  computeCirrusLayer: (rayDir: Node<'vec3'>) => Node<'vec4'>;
  computeFastCloudReflection: (rayDir: Node<'vec3'>) => Node<'vec4'>;
  computeCloudShadow: (worldPos: Node<'vec3'>) => Node<'float'>;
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
 * Pre-bakes all three Nubis cloud textures ONCE at startup (~1.1 MB total VRAM, zero Storage3DTexture bugs!):
 * 1) `base3D` (64×64×64 Data3DTexture): R=Perlin-Worley macro cumulus, G=Worley4, B=Worley8, A=Worley12/billow
 * 2) `detail3D` (32×32×32 Data3DTexture): R=Worley4, G=Worley8, B=Worley12, A=pre-blended Worley FBM for crisp edge erosion
 * 3) `weather2D` (512×512 DataTexture): R=coverage, G=height/type, B=density/thickness, A=high wispy cirrus
 */
export function bakeNubisCloudTextures(): NubisCloudTextures {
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

  const base3D = new Data3DTexture(baseData, baseSize, baseSize, baseSize);
  base3D.format = RGBAFormat;
  base3D.type = UnsignedByteType;
  base3D.wrapS = RepeatWrapping;
  base3D.wrapT = RepeatWrapping;
  base3D.wrapR = RepeatWrapping;
  base3D.minFilter = LinearFilter;
  base3D.magFilter = LinearFilter;
  base3D.generateMipmaps = false;
  base3D.needsUpdate = true;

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

  const detail3D = new Data3DTexture(detData, detSize, detSize, detSize);
  detail3D.format = RGBAFormat;
  detail3D.type = UnsignedByteType;
  detail3D.wrapS = RepeatWrapping;
  detail3D.wrapT = RepeatWrapping;
  detail3D.wrapR = RepeatWrapping;
  detail3D.minFilter = LinearFilter;
  detail3D.magFilter = LinearFilter;
  detail3D.generateMipmaps = false;
  detail3D.needsUpdate = true;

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

  const weather2D = new DataTexture(wData, wSize, wSize, RGBAFormat, UnsignedByteType);
  weather2D.wrapS = RepeatWrapping;
  weather2D.wrapT = RepeatWrapping;
  weather2D.minFilter = LinearMipmapLinearFilter;
  weather2D.magFilter = LinearFilter;
  weather2D.generateMipmaps = true;
  weather2D.needsUpdate = true;

  return {
    base3D,
    detail3D,
    weather2D,
    dispose: () => {
      base3D.dispose();
      detail3D.dispose();
      weather2D.dispose();
    },
  };
}

const henyeyGreenstein = Fn(([cosTheta, g]: [Node<'float'>, Node<'float'>]) => {
  const g2 = g.mul(g);
  const denom = max(float(1.0).add(g2).sub(g.mul(2.0).mul(cosTheta)), 0.0025);
  return float(1.0 / (4.0 * PI)).mul(float(1.0).sub(g2)).div(pow(denom, 1.5));
});

const remapClamp = (val: Node<'float'>, lo: Node<'float'>, hi: Node<'float'>): Node<'float'> =>
  clamp(val.sub(lo).div(max(hi.sub(lo), 0.0001)), 0.0, 1.0);

/**
 * Nubis-style 3D Volumetric Atlantic Clouds directly in the SkyDome (works identically in main camera,
 * planar water reflector(), and PMREM IBL with ZERO blue-noise grain and ZERO half-res artifacts!):
 * - Adaptive empty-space skipping + 16-22 fine steps strictly inside cloud density > 0
 * - Base 64^3 Perlin-Worley volume eroded via remap() with Detail 32^3 cellular Worley for crisp puffy borders
 * - 3-octave multi-scattering + dual-lobe Henyey-Greenstein (g=+0.72 silver lining, g=-0.25 back-relief)
 * - Warm bright sunlit cumulus domes vs rich dark slate-blue shadowed undersides
 * - Synchronized 1-tap Cloud Shadows projected from y = 1.4 km cloud base along sunDir
 */
export function createVolumetricClouds(
  uniforms: AtmosphereUniforms,
  computeLightTransmittance: (altKm: Node<'float'>, sunMu: Node<'float'>) => Node<'vec3'>,
  computeFastHorizonColor: (dir: Node<'vec3'>) => Node<'vec3'>,
): VolumetricCloudsNodes {
  const {
    uSunDir,
    uHaze,
    uCloudCoverage,
    uCloudWindSpeed,
    uCirrusCoverage,
    uCirrusDensity,
    uWindSpeed,
    uTime,
  } = uniforms;

  const textures = bakeNubisCloudTextures();
  const R_CLOUD_MIN = CLOUD_EARTH_RADIUS_KM + CLOUD_BASE_KM;
  const R_CLOUD_MAX = CLOUD_EARTH_RADIUS_KM + CLOUD_TOP_KM;

  const getCloudWindDrift = () => {
    const drift = uTime.mul(uCloudWindSpeed).mul(0.0024);
    return vec2(drift.mul(0.92), drift.mul(0.39));
  };

  /**
   * Cheap base cloud density (Weather2D + Base3D Perlin-Worley):
   * Used both for fast empty-space skipping and the 5-step sun light march.
   * Returns vec2(baseCloudDensity, weatherDensityB).
   */
  const sampleBaseCloud = Fn(([posKm, hNorm]: [Node<'vec3'>, Node<'float'>]) => {
    const outRes = vec2(0.0, 0.7).toVar();

    If(hNorm.greaterThan(0.002).and(hNorm.lessThan(0.998)), () => {
      const drift = getCloudWindDrift();
      const weather = texture(textures.weather2D, posKm.xz.mul(WEATHER_SCALE).add(drift)).level(
        float(0.0),
      );

      // Map user coverage (0..1) cleanly onto weather.r (broken cumulus at 0.55, overcast at 0.90)
      const covThresh = mix(float(0.94), float(0.1), clamp(uCloudCoverage, 0.0, 1.0));
      const covSignal = smoothstep(covThresh, min(covThresh.add(0.32), float(0.99)), weather.x);

      If(covSignal.greaterThan(0.002), () => {
        // Nubis vertical height gradient: flat crisp condensation base + rounded billowing crown
        const topCap = mix(float(0.46), float(0.98), weather.y);
        const flatBase = smoothstep(0.0, 0.13, hNorm);
        const roundTop = smoothstep(topCap, topCap.mul(0.46), hNorm);
        const hGrad = flatBase.mul(roundTop);

        // 64^3 Base Perlin-Worley macro cumulus volume + gentle altitude wind shear
        const shearXZ = vec2(hNorm.mul(0.24), hNorm.mul(0.1));
        const baseUVW = vec3(
          posKm.x.mul(0.35).add(drift.x.mul(1.85)).add(shearXZ.x),
          hNorm.mul(0.74),
          posKm.z.mul(0.35).add(drift.y.mul(1.85)).add(shearXZ.y),
        );
        const sBase = texture3D(textures.base3D, baseUVW).level(float(0.0));
        const lowFreqFbm = sBase.y.mul(0.625).add(sBase.z.mul(0.25)).add(sBase.w.mul(0.125));
        const baseShape = remapClamp(sBase.x, float(1.0).sub(lowFreqFbm).mul(0.42), float(1.0));

        // Combine height gradient + weather coverage via Nubis remap for defined, separated cumulus bodies
        const shaped = baseShape.mul(hGrad);
        const baseCloud = remapClamp(shaped, float(1.0).sub(covSignal), float(1.0)).mul(covSignal);

        outRes.assign(vec2(baseCloud, weather.z));
      });
    });

    return outRes;
  });

  /**
   * Full Nubis eroded cloud density (strictly evaluated inside fine steps where baseCloud > 0):
   * Subtracts high-frequency 32^3 cellular Worley FBM via remap() for crisp cauliflower edges (NEVER blurry smoke!).
   */
  const sampleDetailedCloud = Fn(([posKm, hNorm, distKm]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
    const outDens = vec2(0.0, 0.7).toVar();
    const baseInfo = sampleBaseCloud(posKm, hNorm);
    const baseCloud = baseInfo.x;
    const wDens = baseInfo.y;

    If(baseCloud.greaterThan(0.002), () => {
      const drift = getCloudWindDrift();
      const detUVW = vec3(
        posKm.x.mul(1.28).add(drift.x.mul(3.4)).add(hNorm.mul(0.35)),
        hNorm.mul(1.45),
        posKm.z.mul(1.28).add(drift.y.mul(3.4)).add(hNorm.mul(0.16)),
      );
      const detFbm = texture3D(textures.detail3D, detUVW).level(float(0.0)).w;

      // Nubis height-dependent edge modifier: wispy near base, crisp puffy cauliflower billows on domes!
      const detMod = mix(detFbm, float(1.0).sub(detFbm), clamp(hNorm.mul(2.4), 0.0, 1.0));
      // Distance-damped erosion keeps horizon stratocumulus silky without aliasing/banding
      const distFade = smoothstep(26.0, 4.5, distKm);
      const eroded = remapClamp(baseCloud, detMod.mul(0.38).mul(distFade), float(1.0));

      // Height + weather density ramp -> dense sculptural cauliflower tops & solid shadowed undersides
      const heightRamp = mix(float(0.85), float(1.42), smoothstep(0.06, 0.62, hNorm));
      const finalD = eroded.mul(heightRamp).mul(mix(float(0.75), float(1.3), wDens)).mul(3.6);
      outDens.assign(vec2(finalD, wDens));
    });

    return outDens;
  });

  /**
   * Adaptive Nubis Volumetric Cloud Raymarcher (1.4 km -> 2.8 km curved shell):
   * - Coarse empty-space skipping + ~16-22 fine detailed steps strictly inside density > 0
   * - 3-octave multi-scattering + dual Henyey-Greenstein (g=+0.72 silver lining, g=-0.25 back relief)
   * - Warm bright sunlit domes vs rich dark blue-grey shadowed bellies
   * - ZERO blue-noise dithering (clean smooth motion without TAA!)
   * Returns vec4(scatteredRGB, transmittance).
   */
  const computeVolumetricClouds = Fn(([rayDirRaw]: [Node<'vec3'>]) => {
    const rd = normalize(rayDirRaw);
    const accumLight = vec3(0.0, 0.0, 0.0).toVar();
    const transmittance = float(1.0).toVar();

    If(rd.y.greaterThan(0.008).and(uCloudCoverage.greaterThan(0.01)), () => {
      const p0 = vec3(0.0, CLOUD_EARTH_RADIUS_KM + 0.05, 0.0);
      const b = dot(p0, rd);
      const r0Sq = (CLOUD_EARTH_RADIUS_KM + 0.05) * (CLOUD_EARTH_RADIUS_KM + 0.05);

      const discMin = max(b.mul(b).sub(r0Sq - R_CLOUD_MIN * R_CLOUD_MIN), 0.0);
      const discMax = max(b.mul(b).sub(r0Sq - R_CLOUD_MAX * R_CLOUD_MAX), 0.0);
      const tEnter = max(b.negate().add(sqrt(discMin)), 0.0);
      const tExit = max(b.negate().add(sqrt(discMax)), tEnter.add(0.05));

      If(tEnter.lessThan(46.0), () => {
        const marchLen = min(tExit.sub(tEnter), float(15.0));
        const tEnd = tEnter.add(marchLen);
        const dtCoarse = marchLen.div(float(20.0));
        const dtFine = dtCoarse.mul(0.45);

        const cosTheta = dot(rd, uSunDir);
        // Precompute 3-octave dual-lobe Henyey-Greenstein phase values ONCE per ray!
        // Forward g = +0.72 (crisp solar silver lining) + Backward g = -0.25 (sculpted opposite-sun relief)
        const phaseOct0 = mix(
          henyeyGreenstein(cosTheta, float(-0.25)),
          henyeyGreenstein(cosTheta, float(0.72)),
          0.68,
        );
        const phaseOct1 = mix(
          henyeyGreenstein(cosTheta, float(-0.125)),
          henyeyGreenstein(cosTheta, float(0.36)),
          0.68,
        );
        const phaseOct2 = mix(
          henyeyGreenstein(cosTheta, float(-0.062)),
          henyeyGreenstein(cosTheta, float(0.18)),
          0.68,
        );

        const sunTransCloud = computeLightTransmittance(float(2.1), uSunDir.y);
        const sunDay = smoothstep(-0.06, 0.32, uSunDir.y);
        // Slightly warm sunlit cloud domes calibrated for ACESFilmic (crisp bright tops without clipping!)
        const directSunCol = sunTransCloud
          .mul(mix(vec3(1.24, 0.7, 0.36), vec3(1.18, 1.12, 1.02), sunDay))
          .mul(3.15);

        // Strong vertical ambient gradient: dark moody blue-grey bellies -> bright sunlit azure crowns
        const darkBellyAmb = mix(vec3(0.014, 0.022, 0.042), vec3(0.042, 0.072, 0.14), sunDay);
        const brightCrownAmb = mix(vec3(0.05, 0.075, 0.13), vec3(0.26, 0.43, 0.68), sunDay);
        const sigmaExt = float(2.95);

        const t = tEnter.add(dtCoarse.mul(0.25)).toVar();
        const inCloud = float(0.0).toVar();
        const emptyStreak = int(0).toVar();
        const fineCount = int(0).toVar();

        // Adaptive march: coarse empty-space skip with full step-back (ZERO grazing edge cutouts!)
        // + ~16-22 fine Nubis steps strictly inside density > 0!
        Loop({ start: 0, end: 42, type: 'int' }, () => {
          If(t.greaterThanEqual(tEnd).or(transmittance.lessThan(0.015)), () => {
            Break();
          });

          const pos = p0.add(rd.mul(t));
          const altKm = length(pos).sub(CLOUD_EARTH_RADIUS_KM);
          const hNorm = clamp(altKm.sub(CLOUD_BASE_KM).div(CLOUD_THICK_KM), 0.0, 1.0);

          If(inCloud.lessThan(0.5), () => {
            const probe = sampleBaseCloud(pos, hNorm).x;
            If(probe.greaterThan(0.001), () => {
              // Step back a FULL coarse step with negative emptyStreak grace window -> ZERO ping-pong & ZERO clipped edges!
              t.assign(max(tEnter.add(0.01), t.sub(dtCoarse.mul(0.85))));
              inCloud.assign(1.0);
              emptyStreak.assign(-3);
            }).Else(() => {
              t.addAssign(dtCoarse);
            });
          }).Else(() => {
            const detInfo = sampleDetailedCloud(pos, hNorm, t);
            const dens = detInfo.x;
            const wDens = detInfo.y;

            If(dens.greaterThan(0.002), () => {
              emptyStreak.assign(0);
              fineCount.addAssign(1);

              // 5-step exponentially spaced sun light march (cheap base shape)
              const sunTau = float(0.0).toVar();
              const stepLen = float(0.085).toVar();
              const sunDist = float(0.0).toVar();
              Loop({ start: 0, end: 5, type: 'int' }, () => {
                sunDist.addAssign(stepLen);
                const lPos = pos.add(uSunDir.mul(sunDist));
                const lAlt = length(lPos).sub(CLOUD_EARTH_RADIUS_KM);
                const lH = clamp(lAlt.sub(CLOUD_BASE_KM).div(CLOUD_THICK_KM), 0.0, 1.0);
                const lBase = sampleBaseCloud(lPos, lH).x;
                sunTau.addAssign(lBase.mul(3.15).mul(stepLen));
                stepLen.mulAssign(1.75);
              });

              // 3-Octave Multi-Scattering (Oz / Nubis) + Dual Henyey-Greenstein phase
              // Stronger self-shadowing gives sculptural warm white domes & genuine dark blue-grey bellies!
              const oct0 = exp(sunTau.negate().mul(1.75)).mul(phaseOct0);
              const oct1 = exp(sunTau.negate().mul(0.82)).mul(phaseOct1).mul(0.46);
              const oct2 = exp(sunTau.negate().mul(0.32)).mul(phaseOct2).mul(0.16);
              const powder = float(1.0).sub(exp(sunTau.negate().mul(2.5)).mul(0.42));
              const scatterEnergy = oct0.add(oct1).add(oct2).mul(powder).mul(3.05);

              // Rich vertical ambient gradient: dark moody slate-blue undersides, sunlit crown bounce
              const underbellyOcclusion = exp(sunTau.negate().mul(0.42));
              const thickDarken = mix(float(1.0), float(0.68), wDens);
              const ambientCol = mix(darkBellyAmb.mul(thickDarken), brightCrownAmb, smoothstep(0.08, 0.88, hNorm))
                .mul(mix(float(0.42), float(1.0), underbellyOcclusion));

              const stepLight = directSunCol.mul(scatterEnergy).add(ambientCol);
              const stepDt = fineCount.greaterThan(22).select(dtFine.mul(1.5), dtFine);
              const stepTrans = exp(dens.mul(stepDt).mul(sigmaExt).negate());
              const stepScatter = stepLight.mul(float(1.0).sub(stepTrans));

              accumLight.addAssign(transmittance.mul(stepScatter));
              transmittance.mulAssign(stepTrans);
              t.addAssign(stepDt);
            }).Else(() => {
              emptyStreak.addAssign(1);
              If(emptyStreak.greaterThanEqual(3), () => {
                inCloud.assign(0.0);
              });
              t.addAssign(dtFine);
            });
          });
        });

        // Seamless horizon aerial blend into marine sky (ZERO hard horizon cutoff!)
        const midDistKm = min(tEnter.add(marchLen.mul(0.32)), 44.0);
        const cloudAlphaRaw = float(1.0).sub(transmittance);
        const horizonMask = smoothstep(0.065, 0.19, rd.y).mul(smoothstep(42.0, 15.0, tEnter));
        const hazeBlend = float(1.0).sub(exp(midDistKm.negate().mul(float(0.014).add(uHaze.mul(0.018)))));

        const horizonCol = computeFastHorizonColor(rd);
        const avgCloudCol = accumLight.div(max(cloudAlphaRaw, 0.0005));
        const hazedCloudCol = mix(avgCloudCol, horizonCol, clamp(hazeBlend, 0.0, 0.88));
        const finalAlpha = clamp(cloudAlphaRaw.mul(horizonMask), 0.0, 1.0);

        accumLight.assign(hazedCloudCol.mul(finalAlpha));
        transmittance.assign(float(1.0).sub(finalAlpha));
      });
    });

    return vec4(accumLight.x, accumLight.y, accumLight.z, transmittance);
  });

  /**
   * 1-lookup high-altitude cirrus veil on curved 8.8 km shell (pre-baked in weather2D.a!).
   */
  const computeCirrusLayer = Fn(([rayDir]: [Node<'vec3'>]) => {
    const rd = normalize(rayDir);
    // Clean horizon fade eliminates grazing horizontal projection striping near the top of low-angle frames!
    const valid = smoothstep(0.08, 0.24, rd.y);

    const R_CIRRUS = CLOUD_EARTH_RADIUS_KM + 8.8;
    const p0 = vec3(0.0, CLOUD_EARTH_RADIUS_KM + 0.05, 0.0);
    const b = dot(p0, rd);
    const c = (CLOUD_EARTH_RADIUS_KM + 0.05) * (CLOUD_EARTH_RADIUS_KM + 0.05) - R_CIRRUS * R_CIRRUS;
    const disc = max(b.mul(b).sub(c), 0.0);
    const tCloud = max(b.negate().add(sqrt(disc)), 0.0);
    const hitPos = p0.add(rd.mul(tCloud));

    const drift = uTime.mul(uWindSpeed.add(uCloudWindSpeed.mul(0.45))).mul(0.0014);
    const cirrusUV = vec2(hitPos.x.mul(0.011).add(drift), hitPos.z.mul(0.011).add(drift.mul(0.34)));
    const rawCirrus = texture(textures.weather2D, cirrusUV).w;

    const thresh = mix(float(0.88), float(0.18), clamp(uCirrusCoverage, 0.0, 1.0));
    const mask = smoothstep(thresh, thresh.add(0.32), rawCirrus);
    const alpha = clamp(mask.mul(uCirrusDensity).mul(0.32).mul(valid), 0.0, 0.48);

    const sunTransCloud = computeLightTransmittance(float(8.8), uSunDir.y);
    const cosTheta = dot(rd, uSunDir);
    const hgFwd = henyeyGreenstein(cosTheta, float(0.72)).mul(2.4);
    const sunDay = smoothstep(-0.08, 0.35, uSunDir.y);
    const amb = mix(vec3(0.03, 0.045, 0.09), vec3(0.16, 0.26, 0.44), sunDay);
    const direct = sunTransCloud
      .mul(mix(vec3(1.15, 0.82, 0.6), vec3(1.22, 1.16, 1.06), sunDay))
      .mul(float(0.95).add(hgFwd));
    const cirrusCol = direct.add(amb);

    const hazeFade = exp(tCloud.negate().mul(0.0045).mul(float(0.6).add(uHaze.mul(0.6))));
    return vec4(cirrusCol.x, cirrusCol.y, cirrusCol.z, alpha.mul(hazeFade));
  });

  /**
   * 1-lookup fast analytic cloud reflection for far ocean outside planar reflector bounds & wet-sand Fresnel.
   */
  const computeFastCloudReflection = Fn(([rayDir]: [Node<'vec3'>]) => {
    const rd = normalize(rayDir);
    const result = vec4(0.0, 0.0, 0.0, 0.0).toVar();

    If(rd.y.greaterThan(0.015).and(uCloudCoverage.greaterThan(0.01)), () => {
      const tHit = float(1.9).div(max(rd.y, 0.03));
      const hitXZ = rd.xz.mul(tHit);
      const drift = getCloudWindDrift();
      const weather = texture(textures.weather2D, hitXZ.mul(WEATHER_SCALE).add(drift)).level(
        float(0.0),
      );
      const covThresh = mix(float(0.94), float(0.12), clamp(uCloudCoverage, 0.0, 1.0));
      const cov = smoothstep(covThresh, min(covThresh.add(0.32), float(0.99)), weather.x);
      const alpha = smoothstep(0.05, 0.72, cov)
        .mul(smoothstep(0.015, 0.11, rd.y))
        .mul(exp(tHit.negate().mul(0.02)))
        .mul(0.88);

      const sunDay = smoothstep(-0.06, 0.32, uSunDir.y);
      const sunTrans = computeLightTransmittance(float(2.1), uSunDir.y);
      const warmTop = sunTrans.mul(mix(vec3(1.15, 0.72, 0.45), vec3(1.38, 1.32, 1.24), sunDay));
      const coolBelly = mix(vec3(0.04, 0.06, 0.1), vec3(0.24, 0.34, 0.48), sunDay);
      const col = mix(coolBelly, warmTop, clamp(weather.y.mul(0.72).add(0.2), 0.0, 1.0));
      result.assign(vec4(col.x, col.y, col.z, alpha));
    });

    return result;
  });

  /**
   * Synchronized 1-lookup Cloud Shadows projected from exact cloud base altitude (1.4 km) along sunDir:
   * Shares the EXACT same Weather Map 2D & wind drift as the 3D sky clouds!
   */
  const computeCloudShadow = Fn(([wPos]: [Node<'vec3'>]) => {
    const sunY = max(uSunDir.y, 0.2);
    const projXZKm = wPos.xz.add(uSunDir.xz.mul(float(CLOUD_BASE_KM * 1000.0).div(sunY))).mul(0.001);
    const drift = getCloudWindDrift();
    const weather = texture(textures.weather2D, projXZKm.mul(WEATHER_SCALE).add(drift)).level(
      float(0.0),
    );

    const covThresh = mix(float(0.94), float(0.12), clamp(uCloudCoverage, 0.0, 1.0));
    const covSignal = smoothstep(covThresh, min(covThresh.add(0.32), float(0.99)), weather.x);
    const shadowDensity = smoothstep(0.12, 0.84, covSignal).mul(mix(float(0.55), float(1.0), weather.z));

    const active = smoothstep(0.01, 0.08, uCloudCoverage).mul(smoothstep(0.03, 0.22, uSunDir.y));
    return clamp(float(1.0).sub(shadowDensity.mul(0.56).mul(active)), 0.44, 1.0);
  });

  return {
    textures,
    computeVolumetricClouds,
    computeCirrusLayer,
    computeFastCloudReflection,
    computeCloudShadow,
  };
}
