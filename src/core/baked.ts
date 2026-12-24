import { cloudNoise } from '../atmosphere/cloudNoise.js';
import { foamPixels } from '../scene/foamPixels.js';
import type { Baked } from './bakeWorker.js';

let ready: Baked | null = null;

/** Sets a thread to work out the noise of clouds and foam, as soon as the page opens: by the time it is wanted it is there. */
export const baking: Promise<void> = new Promise((done) => {
  try {
    const worker = new Worker(new URL('./bakeWorker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }: MessageEvent<Baked>) => {
      ready = data;
      worker.terminate();
      done();
    };
    // Without threads it is done here, when it is asked for.
    worker.onerror = () => done();
  } catch {
    done();
  }
});

export function baked(): Baked {
  ready ??= { clouds: cloudNoise(), foam: foamPixels(512) };
  return ready;
}
