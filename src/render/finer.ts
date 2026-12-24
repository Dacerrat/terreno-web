import type { Texture } from 'three';
import { texture } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { shared } from '../core/shared.js';

/** How many sizes finer than the pixels drawn would have it, below zero, and the same as a share of a pixel's width. */
export const uFiner = shared(0);
export const uFinerStep = shared(1);

/**
 * With fewer pixels drawn than there are on screen the graphics chip reads its pictures coarser, as if the screen were
 * smaller, and `Temporal` cannot bring back what was never read. This reads them as the whole screen would.
 */
export const picture = (map: Texture, uv: Node<'vec2'>): Node<'vec4'> => texture(map, uv).bias(uFiner as never) as unknown as Node<'vec4'>;

/** The same inside a branch, where the chip cannot tell how much `uv` changes to the next pixel: `dx` and `dy` say it. */
export const pictureWhere = (map: Texture, uv: Node<'vec2'>, dx: Node<'vec2'>, dy: Node<'vec2'>): Node<'vec4'> =>
  texture(map, uv).grad(dx.mul(uFinerStep), dy.mul(uFinerStep)) as unknown as Node<'vec4'>;

/** `share`: pixels drawn for each one on screen, side by side. */
export function readFor(share: number): void {
  uFiner.value = Math.log2(share);
  uFinerStep.value = share;
}
