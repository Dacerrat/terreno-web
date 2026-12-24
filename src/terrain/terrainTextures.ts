import {
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  type LoadingManager,
  NoColorSpace,
  RepeatWrapping,
  SRGBColorSpace,
  Texture,
  TextureLoader,
} from 'three';
import { LIGHT } from '../core/device.js';

export interface PBRTextureSet {
  diff: Texture;
  nor: Texture;
  rough: Texture;
  disp?: Texture;
}

export interface PBRHeightTextureSet extends PBRTextureSet {
  disp: Texture;
}

export interface TerrainTextures {
  cliff: PBRTextureSet;
  /** `diffHeight` = colour in rgb, displacement in alpha: one texture slot instead of two (WebGPU allows 16). */
  cliffPale: PBRHeightTextureSet & { diffHeight: Texture };
  cliffSlate: PBRHeightTextureSet;
  sand: PBRHeightTextureSet;
  beach: PBRTextureSet;
  grass: PBRHeightTextureSet;
}

/** On phones, pictures of more than 1024 px are halved: a quarter of the memory, on a screen where nobody can tell. */
export function fitToDevice(tex: Texture): void {
  const img = tex.image as HTMLImageElement;
  if (!LIGHT || Math.max(img.width, img.height) <= 1024) return;
  const canvas = document.createElement('canvas');
  canvas.width = img.width / 2;
  canvas.height = img.height / 2;
  const ctx = canvas.getContext('2d')!;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  tex.image = canvas;
  tex.needsUpdate = true;
}

function configureTexture(tex: Texture, isColor: boolean): void {
  tex.colorSpace = isColor ? SRGBColorSpace : NoColorSpace;
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
}

async function loadTextureSet(
  loader: TextureLoader,
  basePath: string,
  prefix: string,
): Promise<PBRTextureSet> {
  const [diff, nor, rough] = await Promise.all([
    loader.loadAsync(`${basePath}/${prefix}_diff_1k.webp`),
    loader.loadAsync(`${basePath}/${prefix}_nor_gl_1k.webp`),
    loader.loadAsync(`${basePath}/${prefix}_rough_1k.webp`),
  ]);

  configureTexture(diff, true);
  configureTexture(nor, false);
  configureTexture(rough, false);

  return { diff, nor, rough };
}

async function loadHeightTextureSet(
  loader: TextureLoader,
  basePath: string,
  prefix: string,
): Promise<PBRHeightTextureSet> {
  const [diff, nor, rough, disp] = await Promise.all([
    loader.loadAsync(`${basePath}/${prefix}_diff_1k.webp`),
    loader.loadAsync(`${basePath}/${prefix}_nor_gl_1k.webp`),
    loader.loadAsync(`${basePath}/${prefix}_rough_1k.webp`),
    loader.loadAsync(`${basePath}/${prefix}_disp_1k.webp`),
  ]);

  configureTexture(diff, true);
  configureTexture(nor, false);
  configureTexture(rough, false);
  configureTexture(disp, false);

  return { diff, nor, rough, disp };
}

function pixels(tex: Texture): ImageData {
  const img = tex.image as HTMLImageElement;
  const canvas = document.createElement('canvas');
  canvas.width = img.width;
  canvas.height = img.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, img.width, img.height);
}

function packed(out: Uint8Array, w: number, h: number, isColor: boolean): Texture {
  const tex = new DataTexture(out, w, h);
  configureTexture(tex, isColor);
  tex.magFilter = LinearFilter;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  return tex;
}

function packHeightInAlpha(color: Texture, height: Texture): Texture {
  const c = pixels(color);
  const h = pixels(height);
  if (c.width !== h.width || c.height !== h.height) {
    throw new Error('Colour and height textures must have the same size to be packed');
  }
  const w = c.width;
  const out = new Uint8Array(c.data.length);
  for (let y = 0; y < c.height; y++) {
    // Images are uploaded flipped, raw data is not.
    const src = (c.height - 1 - y) * w * 4;
    for (let i = 0; i < w * 4; i += 4) {
      const o = y * w * 4 + i;
      out[o] = c.data[src + i];
      out[o + 1] = c.data[src + i + 1];
      out[o + 2] = c.data[src + i + 2];
      out[o + 3] = h.data[src + i];
    }
  }
  return packed(out, w, c.height, true);
}

export interface TurfTextures {
  diff: Texture;
  /** Red, green: normal of the turf. Blue, alpha: scrub seen from the air, its light and its height. */
  cover: Texture;
}

/** Ground of the real maps (scripts/paint-turf.py, paint-canopy.py); the island's grass scan is littered with leaves. */
export function loadTurf(): Promise<TurfTextures> {
  turf ??= fetchTurf();
  turf.catch(() => (turf = null));
  return turf;
}
let turf: Promise<TurfTextures> | null = null;

async function fetchTurf(): Promise<TurfTextures> {
  const loader = new TextureLoader();
  const load = (name: string): Promise<Texture> => loader.loadAsync(`${import.meta.env.BASE_URL}textures/grass/${name}.webp`);
  const [diff, nor, canopy] = await Promise.all([load('turf_diff'), load('turf_nor'), load('canopy')]);
  configureTexture(diff, true);
  const n = pixels(nor);
  const c = pixels(canopy); // light and height side by side
  const w = n.width;
  const out = new Uint8Array(w * w * 4);
  for (let y = 0; y < w; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      const turf = ((w - 1 - y) * w + x) * 4; // images are uploaded flipped, raw data is not
      const top = (y * w * 2 + x) * 4;
      out[o] = n.data[turf];
      out[o + 1] = n.data[turf + 1];
      out[o + 2] = c.data[top];
      out[o + 3] = c.data[top + w * 4];
    }
  }
  return { diff, cover: packed(out, w, w, false) };
}

export async function loadTerrainTextures(manager?: LoadingManager): Promise<TerrainTextures> {
  const loader = new TextureLoader(manager);
  const [cliff, cliffPale, cliffSlate, sand, beach, grass] = await Promise.all([
    loadTextureSet(loader, `${import.meta.env.BASE_URL}textures/cliff`, 'cliff_side'),
    loadHeightTextureSet(loader, `${import.meta.env.BASE_URL}textures/cliff_pale`, 'marble_cliff_01'),
    loadHeightTextureSet(loader, `${import.meta.env.BASE_URL}textures/cliff_slate`, 'marble_cliff_05'),
    loadHeightTextureSet(loader, `${import.meta.env.BASE_URL}textures/sand`, 'aerial_beach_01'),
    loadTextureSet(loader, `${import.meta.env.BASE_URL}textures/beach`, 'coast_sand_rocks_02'),
    loadHeightTextureSet(loader, `${import.meta.env.BASE_URL}textures/grass`, 'leafy_grass'),
  ]);
  return {
    cliff,
    cliffPale: { ...cliffPale, diffHeight: packHeightInAlpha(cliffPale.diff, cliffPale.disp) },
    cliffSlate,
    sand,
    beach,
    grass,
  };
}
