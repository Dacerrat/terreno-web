import { specularColor, specularColorBlended, specularF90, vec3 } from 'three/tsl';
import type { MeshStandardNodeMaterial } from 'three/webgpu';

/** Share of the sun's glint that is kept: with all of it the waves are lost in a white blaze. */
const KEPT = 0.62;

/** Water sends back half as much light, seen straight on, as the plastic that a standard material stands for. */
export function glintsLikeWater(material: MeshStandardNodeMaterial): void {
  (material as unknown as { setupSpecular(): void }).setupSpecular = () => {
    specularColor.assign(vec3(0.02 * KEPT));
    specularColorBlended.assign(vec3(0.02 * KEPT));
    specularF90.assign(KEPT);
  };
}
