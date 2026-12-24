import type { Mesh } from 'three';
import type { WebGPURenderer } from 'three/webgpu';

/** Stretches of the buffers of a mesh, to be drawn one after another. */
export interface Pieces {
  count: number;
  /** Where the indices of each begin, how many there are, and what is added to them. */
  first: Uint32Array;
  size: Uint32Array;
  base: Uint32Array;
  /** Copies of each, and the first of them. One if left out. */
  copies?: Uint32Array;
  firstCopy?: Uint32Array;
}

export type PiecedMesh = Mesh & { pieces: Pieces };

type Draw = (
  renderObject: { object: Partial<PiecedMesh> },
  info: unknown,
  context: unknown,
  pipeline: unknown,
  bindings: unknown,
  buffers: unknown,
  params: { vertexCount: number; firstVertex: number; instanceCount: number; firstInstance: number },
  pass: GPURenderPassEncoder,
  sets: unknown,
  slot?: number,
) => void;

const NOTHING = { vertexCount: 0, firstVertex: 0, instanceCount: 0, firstInstance: 0 };

/**
 * Lets a mesh draw many stretches of its buffers. As many meshes, each would cost the processor a thousand times what the
 * order to draw does: its place, its values, its seven buffers, in every picture.
 */
export function allowPieces(renderer: WebGPURenderer): void {
  const backend = renderer.backend as unknown as { _draw?: Draw };
  const draw = backend._draw;
  if (typeof draw !== 'function') throw new Error('This version of three.js draws in another way: see src/core/pieces.ts');
  backend._draw = function (this: unknown, renderObject, info, context, pipeline, bindings, buffers, params, pass, sets, slot) {
    const p = renderObject.object.pieces;
    if (!p) {
      draw.call(this, renderObject, info, context, pipeline, bindings, buffers, params, pass, sets, slot);
      return;
    }
    if (p.count === 0) return;
    draw.call(this, renderObject, info, context, pipeline, bindings, buffers, NOTHING, pass, sets, slot);
    for (let i = 0; i < p.count; i++) {
      pass.drawIndexed(p.size[i], p.copies ? p.copies[i] : 1, p.first[i], p.base[i], p.firstCopy ? p.firstCopy[i] : 0);
    }
  };
}
