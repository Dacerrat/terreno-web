// Works out on a thread of its own what the scene needs and nobody has to wait for (see `baked.ts`).
import { cloudNoise, type CloudNoise } from '../atmosphere/cloudNoise.js';
import { foamPixels } from '../scene/foamPixels.js';

export interface Baked {
  clouds: CloudNoise;
  foam: Uint8Array;
}

const clouds = cloudNoise();
const foam = foamPixels(512);
(self as unknown as { postMessage(m: Baked, transfer: Transferable[]): void }).postMessage(
  { clouds, foam },
  [clouds.base, clouds.detail, clouds.weather, foam].map((a) => a.buffer as ArrayBuffer),
);
