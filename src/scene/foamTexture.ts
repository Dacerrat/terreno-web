import { DataTexture, LinearMipmapLinearFilter, RepeatWrapping, RGBAFormat, UnsignedByteType } from 'three';
import { baked } from '../core/baked.js';

/** The sea's foam (see `foamPixels.ts`). */
export function createCellularFoamTexture(): DataTexture {
  const size = 512;
  const data = baked().foam as Uint8Array<ArrayBuffer>;
  const tex = new DataTexture(data, size, size, RGBAFormat, UnsignedByteType);
  tex.wrapS = RepeatWrapping;
  tex.wrapT = RepeatWrapping;
  tex.minFilter = LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}
