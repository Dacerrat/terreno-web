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

function packHeightInAlpha(color: Texture, height: Texture): Texture {
  const pixels = (tex: Texture) => {
    const img = tex.image as HTMLImageElement;
    const canvas = document.createElement('canvas');
    canvas.width = img.width;
    canvas.height = img.height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(img, 0, 0);
    return ctx.getImageData(0, 0, img.width, img.height);
  };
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
  const packed = new DataTexture(out, w, c.height);
  configureTexture(packed, true);
  packed.magFilter = LinearFilter;
  packed.minFilter = LinearMipmapLinearFilter;
  packed.generateMipmaps = true;
  return packed;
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
