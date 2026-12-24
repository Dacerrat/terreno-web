import { LinearMipmapLinearFilter, NoColorSpace, SRGBColorSpace, type Texture, TextureLoader } from 'three';
import { fitToDevice } from '../terrain/terrainTextures.js';

export interface ScrubPictures {
  albedo: Texture;
  normal: Texture;
}

let asked: Promise<ScrubPictures> | null = null;

/** Pictures of the scrub, asked for once: the sooner the better. */
export function scrubPictures(): Promise<ScrubPictures> {
  asked ??= (async () => {
    const loader = new TextureLoader();
    const load = async (name: string, colorSpace: typeof SRGBColorSpace | typeof NoColorSpace): Promise<Texture> => {
      const t = await loader.loadAsync(`${import.meta.env.BASE_URL}textures/foliage/${name}.webp`);
      fitToDevice(t);
      t.colorSpace = colorSpace;
      t.minFilter = LinearMipmapLinearFilter;
      t.anisotropy = 4;
      return t;
    };
    const [albedo, normal] = await Promise.all([load('scrub_albedo', SRGBColorSpace), load('scrub_normal', NoColorSpace)]);
    return { albedo, normal };
  })();
  asked.catch(() => (asked = null));
  return asked;
}
