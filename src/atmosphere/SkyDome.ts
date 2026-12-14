import { BackSide, Camera, Mesh, SphereGeometry } from 'three';
import { cameraPosition, normalize, positionWorld } from 'three/tsl';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import type { SkyShaderNodes } from './skyShader.js';

export class SkyDome {
  public readonly mesh: Mesh;

  constructor(skyShader: SkyShaderNodes) {
    const geometry = new SphereGeometry(16000, 48, 32);
    const material = new MeshBasicNodeMaterial({
      side: BackSide,
      depthTest: true,
      depthWrite: false,
      fog: false,
    });

    const viewDir = normalize(positionWorld.sub(cameraPosition));
    material.colorNode = skyShader.applySeaMistToSky(skyShader.computeSkyRadiance(viewDir, true), viewDir);

    this.mesh = new Mesh(geometry, material);
    this.mesh.name = 'SkyDome';
    this.mesh.frustumCulled = false;
    // Render after opaque terrain (renderOrder 0) so Early-Z skips occluded sky pixels
    this.mesh.renderOrder = 1;
  }

  public update(camera: Camera): void {
    this.mesh.position.copy(camera.position);
  }
}
