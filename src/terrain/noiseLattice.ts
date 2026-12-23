import { DataTexture, FloatType, NearestFilter, RGBAFormat, RepeatWrapping } from 'three';

/**
 * Random values of the value-noise lattice, precomputed.
 *
 * The terrain shader evaluates ~60 value noises per pixel and each one used to hash its four corners.
 * Here one texel holds the four corner values of a cell, so a noise is a single unfiltered fetch plus the same
 * interpolation in full precision: the picture doesn't change, only the cost.
 * It covers cells -256..255 and repeats beyond that.
 */
export const NOISE_LATTICE_SIZE = 512;

/** Same hash as `hash21` in cliffGeology.ts (Hoskins, no sine). */
function hash21(px: number, py: number): number {
  const fr = (v: number) => v - Math.floor(v);
  const x = fr(px * 0.1031);
  const y = fr(py * 0.1031);
  const d = x * (y + 33.33) + y * (x + 33.33) + x * (x + 33.33);
  return fr((x + d + (y + d)) * (x + d));
}

function bake(): DataTexture {
  const n = NOISE_LATTICE_SIZE;
  const h = new Float32Array(n * n);
  const cell = (i: number) => (i < n / 2 ? i : i - n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) h[j * n + i] = hash21(cell(i), cell(j));
  }
  const data = new Float32Array(n * n * 4);
  for (let j = 0; j < n; j++) {
    const j1 = (j + 1) % n;
    for (let i = 0; i < n; i++) {
      const i1 = (i + 1) % n;
      const o = (j * n + i) * 4;
      data[o] = h[j * n + i];
      data[o + 1] = h[j * n + i1];
      data[o + 2] = h[j1 * n + i];
      data[o + 3] = h[j1 * n + i1];
    }
  }
  const t = new DataTexture(data, n, n, RGBAFormat, FloatType);
  t.minFilter = NearestFilter;
  t.magFilter = NearestFilter;
  t.wrapS = RepeatWrapping;
  t.wrapT = RepeatWrapping;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}

export const noiseLatticeTexture = bake();
