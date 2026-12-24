import type { Texture } from 'three';
import { viewportDepthTexture } from 'three/tsl';

/**
 * Depth of what is solid, for whatever is drawn over it: `.sample(uv)`, or as it is for the pixel at hand. Every
 * `viewportDepthTexture()` of its own would stop the picture and copy the whole depth once more.
 */
export const depthSoFar = viewportDepthTexture();

/** Draws another picture halfway through this one, whose depth is still wanted afterwards. */
export function keepingDepth<T>(draw: () => T): T {
  const node = depthSoFar as unknown as { value: Texture };
  const was = node.value;
  try {
    return draw();
  } finally {
    node.value = was;
  }
}
