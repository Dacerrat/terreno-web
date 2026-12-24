import { BackSide, Mesh, Scene, SphereGeometry } from 'three';
import { clamp, float, mix, normalize, pmremTexture, positionLocal, smoothstep, uniform, varying, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial, PMREMGenerator, type WebGPURenderer } from 'three/webgpu';
import type { SkyShaderNodes } from './skyShader.js';
import { uBanks } from './air.js';
import { uRain } from './storm.js';

/**
 * Real GPU PMREM Image-Based Lighting (IBL) baked directly from the physical sky + 3D volumetric clouds.
 * - Baked ONCE at startup and regenerated ONLY when sun/cloud/haze parameters change (debounced, 0 ms/frame!).
 * - Feeds `scene.environment` so wet beach sand, karst limestone, and intertidal skerries reflect real sky & clouds!
 */
export class SkyEnvironmentIBL {
  private readonly pmrem: PMREMGenerator;
  private readonly envScene: Scene;
  private readonly envMesh: Mesh;
  private currentTarget: ReturnType<PMREMGenerator['fromScene']> | null = null;
  private readonly uStrength = uniform(1);
  private rebakePending = false;
  private rebakeDueMs = 0;

  constructor(renderer: WebGPURenderer, skyShader: SkyShaderNodes) {
    this.pmrem = new PMREMGenerator(renderer);
    this.envScene = new Scene();

    const geo = new SphereGeometry(40, 32, 24);
    const mat = new MeshBasicNodeMaterial({
      side: BackSide,
      depthWrite: false,
      fog: false,
    });
    const dir = normalize(positionLocal);
    const sky = skyShader.computeSkyRadianceForIBL(dir);
    // When it rains, or in the fog, the horizon is lost in it, for whatever mirrors it as well.
    mat.colorNode = mix(sky, mix(sky, skyShader.applySeaMistToSky(sky, dir), smoothstep(-0.03, 0.02, dir.y)), clamp(uRain.mul(8.0).add(uBanks.mul(4.0)), 0.0, 1.0));

    this.envMesh = new Mesh(geo, mat);
    this.envMesh.name = 'SkyEnvIBLDome';
    this.envScene.add(this.envMesh);
  }

  public bakeNow(targetScene: Scene): void {
    // Always into the same texture: with another one three.js would build every material of the scene again, and the
    // picture would freeze for half a second.
    this.currentTarget = this.pmrem.fromScene(this.envScene, 0.015, 0.1, 100, {
      size: 256,
      renderTarget: this.currentTarget,
    });
    targetScene.environment = this.currentTarget.texture;
    this.rebakePending = false;
  }

  /**
   * What something white gives back of the light of the whole sky, for what is not lit by `scene.environment` on its own.
   * Read at the corners of each triangle: it is the same all over the map.
   */
  public skyLight(): Node<'vec3'> {
    const sky = pmremTexture(this.currentTarget!.texture, vec3(0.0, 1.0, 0.0), float(1.0)) as unknown as Node<'vec3'>;
    return varying(sky).mul(this.uStrength);
  }

  public requestRebake(nowMs: number, delayMs = 180): void {
    this.rebakePending = true;
    this.rebakeDueMs = nowMs + delayMs;
  }

  public updateIfDue(targetScene: Scene, nowMs: number): boolean {
    this.uStrength.value = targetScene.environmentIntensity;
    if (!this.rebakePending || nowMs < this.rebakeDueMs) {
      return false;
    }
    this.bakeNow(targetScene);
    return true;
  }

  public dispose(targetScene?: Scene): void {
    if (targetScene && this.currentTarget && targetScene.environment === this.currentTarget.texture) {
      targetScene.environment = null;
    }
    if (this.currentTarget) {
      this.currentTarget.dispose();
      this.currentTarget = null;
    }
    this.envMesh.geometry.dispose();
    (this.envMesh.material as MeshBasicNodeMaterial).dispose();
    this.pmrem.dispose();
  }
}
