// Lets the water of the streams run away from the main thread: it takes about a second.
import type { Basin } from './flow.js';
import { shapeStreams, type StreamShapes } from './streamShapes.js';
import type { Stream } from './streams.js';

export interface FlowRequest {
  streams: Stream[];
  basin: Basin;
  /** Height of the ground at each point of the basin. */
  ground: Float32Array;
  plain: boolean;
}

export interface FlowReply {
  shapes?: StreamShapes;
  error?: string;
}

const scope = self as unknown as { postMessage(m: FlowReply, transfer: Transferable[]): void };
self.onmessage = ({ data }: MessageEvent<FlowRequest>): void => {
  try {
    const shapes = shapeStreams(data.streams, data.basin, data.ground, data.plain);
    const arrays = [shapes.sheet, shapes.veils].flatMap((mesh) => Object.values(mesh) as (Float32Array | Uint32Array)[]);
    arrays.push(shapes.soaked as unknown as Uint32Array);
    scope.postMessage({ shapes }, arrays.map((a) => a.buffer as ArrayBuffer));
  } catch (err) {
    scope.postMessage({ error: err instanceof Error ? (err.stack ?? err.message) : String(err) }, []);
  }
};
