import { StorageBufferAttribute } from 'three/webgpu';
import { clamp, float, floor, Fn, fract, int, max, mix, storage, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { shared } from '../core/shared.js';
import { AROUND_CELL, AROUND_HALF, AROUND_N } from '../sdf/shallows.js';

const heights = new StorageBufferAttribute(new Float32Array(AROUND_N * AROUND_N).fill(-22), 1);
const readable = storage(heights, 'float', AROUND_N * AROUND_N).toReadOnly();

/** 1 on maps with land around the square, once its heights are known. */
export const uAround = shared(0);

export function setAround(ground: Float32Array | null): void {
  uAround.value = ground ? 1 : 0;
  if (!ground) return;
  (heights.array as Float32Array).set(ground);
  heights.needsUpdate = true;
}

/** Height of the ground at a point around the square, its slope along x and along z, and how high it gets right beside it. */
export const groundAround = Fn(([xz]: [Node<'vec2'>]) => {
  const g = clamp(xz.add(AROUND_HALF).div(AROUND_CELL), 0.0, AROUND_N - 1.001).toVar();
  const cell = floor(g);
  const f = fract(g);
  const i = int(cell.y).mul(AROUND_N).add(int(cell.x)).toVar();
  const a = readable.element(i).toVar();
  const b = readable.element(i.add(1)).toVar();
  const c = readable.element(i.add(AROUND_N)).toVar();
  const d = readable.element(i.add(AROUND_N + 1)).toVar();
  return vec4(
    mix(mix(a, b, f.x), mix(c, d, f.x), f.y),
    mix(b.sub(a), d.sub(c), f.y).div(float(AROUND_CELL)),
    mix(c.sub(a), d.sub(b), f.x).div(float(AROUND_CELL)),
    max(max(a, b), max(c, d)),
  );
});
