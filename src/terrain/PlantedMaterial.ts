import type Node from 'three/src/nodes/core/Node.js';
import { specularColor, specularColorBlended, specularF90 } from 'three/tsl';
import { MeshStandardNodeMaterial } from 'three/webgpu';

/**
 * Ground seen as a whole that is really covered in plants. Light gets lost between their leaves, so it must not mirror
 * the sky the way a solid surface of that colour does: at a low angle a meadow would turn as grey as asphalt.
 */
export class PlantedMaterial extends MeshStandardNodeMaterial {
  /** 0-1: how much of a solid surface's reflection is left. */
  public shineNode: Node<'float'> | null = null;

  public override setupSpecular(): void {
    super.setupSpecular();
    if (!this.shineNode) return;
    for (const reflection of [specularColor, specularColorBlended, specularF90] as unknown as Node<'vec3'>[]) {
      reflection.mulAssign(this.shineNode);
    }
  }
}
