import { EqualDepth } from 'three';
import { context } from 'three/tsl';
import { MeshBasicNodeMaterial, type NodeMaterial } from 'three/webgpu';

/**
 * For plants, dozens of leaves deep. What this returns goes first and leaves only how far away the foremost ones are, for
 * next to nothing; `material` comes after, and works out the light and colour of just those.
 */
export function coverFirst(material: NodeMaterial): MeshBasicNodeMaterial {
  const cover = new MeshBasicNodeMaterial({ side: material.side, fog: false, colorWrite: false, alphaTest: material.alphaTest });
  cover.positionNode = material.positionNode;
  cover.opacityNode = material.opacityNode;
  material.opacityNode = null;
  material.alphaTest = 0;
  material.depthWrite = false;
  material.depthFunc = EqualDepth;
  // So that each leaf comes out at the same place in both, to the last digit.
  cover.contextNode = material.contextNode = context({ invariant: true });
  return cover;
}
