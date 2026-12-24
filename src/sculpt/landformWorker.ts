// Shapes landforms away from the main thread: a mountain takes some tenths of a second.
import { type Landform, type Shaped, shapeLandform } from './landforms.js';
import type { Ground } from './geology.js';

export interface LandformRequest {
  id: number;
  world: Ground;
  form: Landform;
}

export interface LandformReply {
  id: number;
  shaped: Shaped;
}

const scope = self as unknown as { postMessage(m: LandformReply, transfer: Transferable[]): void };

self.onmessage = ({ data }: MessageEvent<LandformRequest>): void => {
  const shaped = shapeLandform(data.world, data.form);
  scope.postMessage({ id: data.id, shaped }, [shaped.ground.y.buffer as ArrayBuffer]);
};
