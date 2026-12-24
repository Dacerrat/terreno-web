import {
  Data3DTexture,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  RepeatWrapping,
  RGBAFormat,
  UnsignedByteType,
  Vector2,
} from 'three';
import {
  Break,
  clamp,
  dot,
  exp,
  float,
  Fn,
  If,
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
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type { WebGPURenderer } from 'three/webgpu';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import { type AtmosphereUniforms, overcastFor } from './atmosphereParams.js';
import type { CloudRay } from './CloudMap.js';
import { CloudShade } from './CloudShade.js';

const PI = 3.14159265359;
export const CLOUD_EARTH_RADIUS_KM = 6371.0;

export interface NubisCloudTextures {
  base3D: Data3DTexture;
  detail3D: Data3DTexture;
  weather2D: DataTexture;
  dispose: () => void;
}

export interface VolumetricCloudsNodes {
  textures: NubisCloudTextures;
  /** Km per second. */
  wind: Node<'vec2'>;
  /** Km up to what one sees of them from below. */
  height: Node<'float'>;
  /** 0-1: from scattered clouds to a closed grey sky. */
  overcast: Node<'float'>;
  computeClouds: CloudRay;
  computeFastCloudReflection: (rayDir: Node<'vec3'>) => Node<'vec4'>;
  computeCloudShadow: (worldPos: Node<'vec3'>) => Node<'float'>;
  /** Once per frame, for `computeCloudShadow`. `key` changes with the weather. */
  updateShade: (renderer: WebGPURenderer, key: string) => void;
  /** Takes note of the sun for the sky about to be drawn. */
  beginSky: () => void;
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

/** Noise repeats every so many km: heaps, banks of them and clear regions, then the billows from 700 to 15 m wide. */
const HEAPS = 1 / 4.7;
const BANKS = 1 / 15;
const REGIONS = 1 / 47;
const BILLOWS = 1 / 2.9;
const LUMPS = 1 / 0.78;
const WISPS = 1 / 0.21;
/** Optical depth of a kilometre of solid cloud. */
const THICKNESS = 34;
/** Light of the sun on the clouds, in the units of the scene's own sun (SunLighting.ts). */
const SUN = 6.6;
const FARTHEST = 58; // km
/** How thick the weather map must be for a cloud to stand there, with no clouds at all and with all of them. */
const RIMS = [0.87, 0.47] as const;

/** 0: heaps with blue between them; 1: a closed grey deck, lower and thinner. Twin of `overcastFor`. */
export const overcastAt = (coverage: Node<'float'>): Node<'float'> => smoothstep(0.66, 0.84, coverage);

/** From an ordinary grey deck to the dark one of a storm. Twin of `gloomFor`. */
export const gloomAt = (coverage: Node<'float'>): Node<'float'> => smoothstep(0.88, 1.0, coverage);

/**
 * Fair-weather cumulus that close into a grey lid as the coverage grows, and cirrus far above. Each heap stands on a flat
 * base, as wide as the weather map says, and rises in a dome that billows of every size eat into. Rays take up to 120
 * steps, small ones where they enter a cloud: far too many for every pixel of every frame, hence `CloudMap`.
 */
export function createVolumetricClouds(
  uniforms: AtmosphereUniforms,
  computeLightTransmittance: (altKm: Node<'float'>, sunMu: Node<'float'>) => Node<'vec3'>,
): VolumetricCloudsNodes {
  const { uSunDir, uHaze, uCloudCoverage, uCloudWindSpeed, uCirrusCoverage, uCirrusDensity, uTime } = uniforms;
  const textures = bakeNubisCloudTextures();

  const overcast = overcastAt(uCloudCoverage);
  const base = mix(float(1.1), float(0.75), overcast);
  const depth = mix(float(1.7), float(0.75), overcast);
  const wind = vec2(0.92, 0.39).mul(uCloudWindSpeed.mul(0.009));
  const day = smoothstep(-0.06, 0.32, uSunDir.y);
  /** The sun in the sky being drawn (see `CloudMap`): it must not move halfway through. */
  const uSkySun = uniform(uSunDir.value.clone());
  const skyDay = smoothstep(-0.06, 0.32, uSkySun.y);
  const gloom = gloomAt(uCloudCoverage);

  /** How much of a cloud stands over a point (0 at its rim, 1 in the middle), how tall it may grow, and how dense. */
  const cloudAt = Fn(([q]: [Node<'vec2'>]) => {
    const read = (scale: number, turn: number, shift: number): Node<'vec4'> => {
      const [c, s] = [Math.cos(turn) * scale, Math.sin(turn) * scale];
      const at = vec2(q.x.mul(c).sub(q.y.mul(s)), q.x.mul(s).add(q.y.mul(c))).add(vec2(shift, shift * 0.3));
      return texture(textures.weather2D, at).level(float(0.0));
    };
    const heap = read(HEAPS, 0.6, 0.0);
    const bank = read(BANKS, 2.1, 0.37);
    const region = read(REGIONS, 0.2, 0.71);
    const raw = heap.x.mul(0.5).add(bank.x.mul(0.3)).add(region.x.mul(0.2));
    const rim = mix(float(RIMS[0]), float(RIMS[1]), clamp(uCloudCoverage, 0.0, 1.0));
    const cover = smoothstep(rim, rim.add(0.2), raw);
    return vec3(mix(cover, raw.mul(0.5).add(0.6), overcast), bank.y.mul(0.5).add(heap.y.mul(0.5)), bank.z);
  });

  /** Solid cloud at height `h` (0 base, 1 highest top), 0-1. `fine`: how much of the smallest billows to add. */
  const density = Fn(([q, h, cloud, fine]: [Node<'vec2'>, Node<'float'>, Node<'vec3'>, Node<'float'>]) => {
    const solid = float(0.0).toVar();
    If(cloud.x.greaterThan(0.004).and(h.greaterThan(0.0)).and(h.lessThan(1.0)), () => {
      const top = mix(mix(float(0.24), float(1.0), cloud.y.mul(cloud.y)), float(0.9), overcast).mul(sqrt(cloud.x));
      const up = h.mul(depth);
      const billow = texture3D(textures.base3D, vec3(q.x, up.mul(1.15), q.y).mul(BILLOWS)).level(float(0.0));
      const lump = texture3D(textures.detail3D, vec3(q.x, up.mul(1.1), q.y).mul(LUMPS)).level(float(0.0)).w;
      const eaten = float(1.0).sub(billow.y.mul(0.35).add(billow.z.mul(0.65))).mul(0.45).add(lump.oneMinus().mul(0.5)).toVar();
      If(fine.greaterThan(0.02), () => {
        const wisp = texture3D(textures.detail3D, vec3(q.x, up, q.y).mul(WISPS)).level(float(0.0)).w;
        eaten.addAssign(wisp.oneMinus().sub(0.55).mul(0.3).mul(fine));
      });
      // Kilometres to the nearest side: rim, dome and base. Billows eat up to half a kilometre into the first two.
      const lid = float(0.0).toVar();
      lid.assign(lump.oneMinus().mul(mix(float(0.07), float(0.0), overcast)).add(billow.z.mul(0.2).mul(overcast)));
      const side = min(cloud.x.mul(0.95), top.sub(h).mul(depth).mul(1.1));
      const inside = side.sub(eaten.mul(mix(float(0.78), float(0.22), overcast)).mul(smoothstep(-0.12, 0.22, h)));
      // Crisp billows above, frayed skirts below.
      solid.assign(clamp(inside.div(mix(float(0.13), float(0.045), smoothstep(0.1, 0.45, h))), 0.0, 1.0).mul(smoothstep(lid, lid.add(mix(float(0.05), float(0.25), overcast)), h)));
    });
    return solid;
  });

  const heightAt = (dirY: Node<'float'>, t: Node<'float'>): Node<'float'> =>
    dirY.mul(t).add(t.mul(t).div(2 * CLOUD_EARTH_RADIUS_KM));
  /** Distance to a layer `alt` km up, over a round Earth. */
  const reach = (dirY: Node<'float'>, alt: Node<'float'>): Node<'float'> => {
    const c = alt.mul(alt.add(2 * CLOUD_EARTH_RADIUS_KM));
    const b = dirY.mul(CLOUD_EARTH_RADIUS_KM);
    return c.div(b.add(sqrt(b.mul(b).add(c))));
  };

  const marchHeaps = Fn(([rd, time]: [Node<'vec3'>, Node<'float'>]) => {
    const light = vec3(0.0).toVar();
    const through = float(1.0).toVar();
    const far = float(0.0).toVar();

    const drift = wind.mul(time);
    const end = min(reach(rd.y, base.add(depth)), FARTHEST);
    const t = reach(rd.y, base).toVar();
    /** 0 in the open; above 1, small steps left while entering a cloud; 1 inside. */
    const entering = float(0.0).toVar();

    const mu = dot(rd, uSkySun);
    const p0 = mix(henyeyGreenstein(mu, float(-0.2)), henyeyGreenstein(mu, float(0.8)), 0.82);
    const p1 = henyeyGreenstein(mu, float(0.42)).mul(0.6);
    const p2 = henyeyGreenstein(mu, float(0.16)).mul(0.42);
    const p3 = float(0.2 / (4.0 * PI));
    // Film turns bright colours white: a deeper one is needed for the clouds to look golden.
    const open = pow(computeLightTransmittance(float(2.0), uSkySun.y), vec3(mix(float(1.35), float(1.0), skyDay))).mul(SUN);
    // Through a closed deck comes light from all over the sky, grey, and hardly any once the sun is low.
    const closed = vec3(dot(open, vec3(0.3, 0.5, 0.2))).mul(smoothstep(-0.02, 0.3, uSkySun.y)).mul(gloom.mul(0.55).oneMinus());
    const sun = mix(open, closed, overcast);
    const zenith = mix(vec3(0.02, 0.03, 0.06), vec3(0.17, 0.225, 0.32), skyDay);
    const below = mix(vec3(0.004, 0.006, 0.01), vec3(0.055, 0.07, 0.08), skyDay);

    Loop({ start: 0, end: 120, type: 'int' }, () => {
      If(t.greaterThan(end).or(through.lessThan(0.01)), () => {
        Break();
      });
      const stride = t.mul(0.0078).add(0.047).toVar();
      const alt = heightAt(rd.y, t);
      const h = alt.sub(base).div(depth);
      const q = rd.xz.mul(t).add(drift);
      const cloud = cloudAt(q);
      const fine = smoothstep(16.0, 4.0, t);
      const solid = density(q, h, cloud, fine);

      If(solid.greaterThan(0.004), () => {
        If(entering.lessThan(0.5), () => {
          t.subAssign(stride.mul(0.8));
          entering.assign(7.0);
        }).Else(() => {
          stride.mulAssign(entering.greaterThan(1.5).select(float(0.2), float(1.0)));

          // How much cloud lies between here and the sun.
          const shade = float(0.0).toVar();
          const leg = float(0.045).toVar();
          const gone = float(0.0).toVar();
          const step = (near: boolean): void => {
            gone.addAssign(leg.mul(0.5));
            const lq = q.add(uSkySun.xz.mul(gone));
            const lh = h.add(uSkySun.y.mul(gone).div(depth));
            // A hundred metres on, it is still the same cloud.
            shade.addAssign(density(lq, lh, near ? cloud : cloudAt(lq), near ? fine : float(0.0)).mul(leg));
            gone.addAssign(leg.mul(0.5));
            leg.mulAssign(1.75);
          };
          step(true);
          step(true);
          Loop({ start: 0, end: 4, type: 'int' }, () => {
            // Out of the top, or so deep that nothing gets through any more.
            If(shade.lessThan(0.9).and(h.add(uSkySun.y.mul(gone).div(depth)).lessThan(1.0)), () => step(false));
          });
          const tau = shade.mul(THICKNESS);

          // Light that has bounced once, a few times, or so often that it comes from everywhere.
          const lit = p0.mul(exp(tau.negate()))
            .add(p1.mul(exp(tau.mul(-0.32))))
            .add(p2.mul(exp(tau.mul(-0.1))))
            .add(float(p3).mul(exp(tau.mul(-0.026))))
            .mul(3.1);
          const buried = max(sqrt(cloud.x).mul(mix(float(0.3), float(1.0), cloud.y)).sub(h), 0.0).mul(depth);
          const sky = exp(buried.mul(-1.5));
          const around = zenith.mul(sky.mul(0.75).add(0.2)).add(below.mul(h.oneMinus())).mul(gloom.mul(0.4).oneMinus());
          const glow = sun.mul(lit).add(around);

          const kept = exp(solid.mul(stride).mul(-THICKNESS));
          const caught = through.mul(kept.oneMinus());
          light.addAssign(glow.mul(caught));
          far.addAssign(t.mul(caught));
          through.mulAssign(kept);
          t.addAssign(stride);
          entering.assign(max(entering.sub(1.0), 1.0));
        });
      }).Else(() => {
        t.addAssign(stride.mul(entering.greaterThan(1.5).select(float(0.2), float(1.0))));
        entering.assign(max(entering.sub(1.0), 0.0));
      });
    });

    // Far clouds melt into the air in front of them, which has the colour of the sky behind.
    const cover = through.oneMinus();
    const away = far.div(max(cover, 0.001));
    const clear = exp(away.mul(uHaze.mul(0.022).add(0.012)).negate()).mul(smoothstep(FARTHEST, FARTHEST * 0.7, away));
    return vec4(light.mul(clear), cover.mul(clear).oneMinus());
  });

  /** Ice clouds 9 km up: streaks combed by the wind, in patches. */
  const cirrus = Fn(([rd, time]: [Node<'vec3'>, Node<'float'>]) => {
    const t = reach(rd.y, float(9.0));
    const q = rd.xz.mul(t).add(wind.mul(time).mul(1.6));
    const patches = valueNoise2D(q.mul(0.021).add(vec2(5.1, 2.7))).mul(0.6).add(valueNoise2D(q.mul(0.053).add(vec2(1.3, 8.9))).mul(0.4));
    const bend = vec2(valueNoise2D(q.mul(0.045)), valueNoise2D(q.mul(0.045).add(vec2(31.0, 17.0)))).sub(0.5).mul(16.0);
    const p = q.add(bend);
    const along = p.x.mul(0.91).add(p.y.mul(0.41));
    const across = p.y.mul(0.91).sub(p.x.mul(0.41));
    const comb = (n: number): Node<'float'> => valueNoise2D(vec2(along.mul(0.035 * n), across.mul(0.15 * n)).add(n * 3.7));
    const streaks = comb(1).mul(0.36).add(comb(2.1).mul(0.27)).add(comb(4.3).mul(0.2)).add(comb(9.1).mul(0.11)).add(comb(19).mul(0.06));
    const need = mix(float(0.8), float(0.36), clamp(uCirrusCoverage, 0.0, 1.0));
    const ice = smoothstep(need, need.add(0.42), streaks.mul(0.62).add(patches.mul(0.5)));
    const mu = dot(rd, uSkySun);
    const glow = computeLightTransmittance(float(9.0), uSkySun.y)
      .mul(SUN)
      .mul(henyeyGreenstein(mu, float(0.7)).mul(0.9).add(0.11))
      .add(mix(vec3(0.02, 0.03, 0.06), vec3(0.12, 0.16, 0.24), skyDay));
    const cover = ice.mul(uCirrusDensity).mul(0.75).mul(exp(t.mul(-0.011))).mul(overcast.oneMinus());
    return vec4(glow.mul(cover), cover.oneMinus());
  });

  const computeClouds = (dir: Node<'vec3'>, time: Node<'float'>): Node<'vec4'> =>
    Fn(() => {
      const rd = normalize(vec3(dir.x, max(dir.y, 0.006), dir.z)).toVar();
      const high = cirrus(rd, time);
      const low = vec4(0.0, 0.0, 0.0, 1.0).toVar();
      If(uCloudCoverage.greaterThan(0.01), () => {
        low.assign(marchHeaps(rd, time));
      });
      return vec4(high.xyz.mul(low.w).add(low.xyz), high.w.mul(low.w));
    })();

  const shade = new CloudShade((at) => {
    const cloud = cloudAt(at);
    return vec3(smoothstep(0.18, 0.62, cloud.x).mul(mix(float(0.45), float(0.7), cloud.z)), smoothstep(0.1, 0.6, cloud.x), cloud.y);
  });

  /** One lookup, for reflections that need no detail: colour and cover. */
  const computeFastCloudReflection = Fn(([rayDir]: [Node<'vec3'>]) => {
    const rd = normalize(rayDir);
    const t = base.add(0.4).div(max(rd.y, 0.03));
    const cloud = shade.sample(rd.xz.mul(t).add(wind.mul(uTime)));
    const cover = cloud.y
      .mul(smoothstep(0.01, 0.08, rd.y))
      .mul(exp(t.mul(-0.02)))
      .mul(smoothstep(0.0, 0.02, uCloudCoverage));
    const sun = computeLightTransmittance(float(2.0), uSunDir.y);
    const lit = sun.mul(mix(float(1.05), float(0.3), overcast));
    const dim = mix(vec3(0.03, 0.04, 0.07), vec3(0.3, 0.37, 0.46), day);
    return vec4(mix(dim, lit, cloud.z.mul(0.6).add(0.15)), cover.mul(0.92));
  });

  /** Where the sunlight that falls on the middle of the world comes through the clouds, km. */
  const uAbove = uniform(new Vector2());
  const updateShade = (renderer: WebGPURenderer, key: string): void => {
    const sun = uSunDir.value;
    const t = overcastFor(uCloudCoverage.value);
    const rise = (1.35 - 0.35 * t) / Math.max(sun.y, 0.2);
    const drift = uCloudWindSpeed.value * 0.009 * uTime.value;
    uAbove.value.set(sun.x * rise + 0.92 * drift, sun.z * rise + 0.39 * drift);
    shade.update(renderer, uAbove.value.x, uAbove.value.y, key);
  };
  /** Sunlight left under the clouds at a point of the ground, 0-1. */
  const computeCloudShadow = Fn(([wPos]: [Node<'vec3'>]) => {
    const active = smoothstep(0.01, 0.08, uCloudCoverage).mul(smoothstep(0.03, 0.22, uSunDir.y));
    // Under a closed deck the sun itself is dimmed instead (SunLighting.ts).
    return shade.sample(wPos.xz.mul(0.001).add(uAbove)).x.mul(active).mul(overcast.oneMinus()).oneMinus();
  });

  const beginSky = (): void => {
    uSkySun.value.copy(uSunDir.value);
  };

  const height = base.add(depth.mul(mix(float(0.28), float(0.1), overcast)));

  return { textures, wind, height, overcast, beginSky, computeClouds, computeFastCloudReflection, computeCloudShadow, updateShade };
}
