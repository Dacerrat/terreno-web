import { Mesh } from 'three';
import {
  abs,
  clamp,
  float,
  Fn,
  max,
  mix,
  normalWorldGeometry,
  normalize,
  positionWorld,
  pow,
  smoothstep,
  texture,
  transformNormalToView,
  vec2,
  vec3,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import type { KarstSkerryFootprint } from '../sdf/KarstSDF.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import type { TerrainTextures } from '../terrain/terrainTextures.js';
import type { RockAssetKey, RockAssetMap } from './rockAssets.js';

import { skyVisibilityVertex } from '../lighting/skyVisibility.js';
import { StillGroup } from '../core/StillGroup.js';
const SKERRY_KEYS: RockAssetKey[] = ['cragRock', 'angularBlock', 'cliffBlockA'];

/**
 * 4-6 small, angular, dark wet intertidal sea skerries (escollos negros) emerging from the surf
 * at the foot of the stone arch & leaning fin for real human-scale reference.
 * Uses real scanned Poly Haven .glb rock meshes with soaked algae/kelp intertidal PBR (roughness ~0.18).
 */
export class IntertidalSkerries {
  public readonly group = new StillGroup();
  private readonly material: MeshStandardNodeMaterial;
  private readonly assets: RockAssetMap;
  private meshes: Mesh[] = [];

  constructor(assets: RockAssetMap, textures: TerrainTextures, skyShader?: SkyShaderNodes) {
    this.group.name = 'IntertidalBlackSkerries';
    this.assets = assets;

    const mat = new MeshStandardNodeMaterial({ fog: true });
    mat.metalnessNode = float(0.0);

    const wPos = positionWorld;
    const baseN = normalize(normalWorldGeometry);
    const absN = abs(baseN);
    const powN = pow(absN, vec3(4.0, 4.0, 4.0));
    const triW = powN.div(max(powN.x.add(powN.y).add(powN.z), 0.0001));

    const scale = 0.24;
    const uvX = wPos.zy.mul(scale);
    const uvY = wPos.xz.mul(scale);
    const uvZ = wPos.xy.mul(scale);

    const diffSample = texture(textures.cliffSlate.diff, uvX)
      .xyz.mul(triW.x)
      .add(texture(textures.cliffSlate.diff, uvY).xyz.mul(triW.y))
      .add(texture(textures.cliffSlate.diff, uvZ).xyz.mul(triW.z));

    const norX = texture(textures.cliffSlate.nor, uvX).xyz.mul(2.0).sub(1.0);
    const norY = texture(textures.cliffSlate.nor, uvY).xyz.mul(2.0).sub(1.0);
    const norZ = texture(textures.cliffSlate.nor, uvZ).xyz.mul(2.0).sub(1.0);
    const detailN = vec3(float(0.0), norX.y, norX.x)
      .mul(triW.x)
      .add(vec3(norY.x, float(0.0), norY.y).mul(triW.y))
      .add(vec3(norZ.x, norZ.y, float(0.0)).mul(triW.z));

    // Very dark wet intertidal algae/barnacle rock (charcoal-kelp near water, slightly weathered damp slate on upper tip)
    const bioNoise = valueNoise2D(wPos.xz.mul(0.95).add(vec2(wPos.y.mul(0.8), 3.7)));
    const tipMask = smoothstep(1.3, 2.5, wPos.y);
    const kelpBase = mix(vec3(0.022, 0.03, 0.03), vec3(0.058, 0.072, 0.056), bioNoise);
    const darkWetSlate = diffSample.mul(vec3(0.14, 0.16, 0.19));
    const albedo = mix(kelpBase.add(darkWetSlate.mul(0.45)), darkWetSlate.mul(1.8), tipMask.mul(0.55));

    // Glossy wet intertidal sheen (~0.18 roughness)
    const roughness = clamp(mix(float(0.16), float(0.28), tipMask).add(bioNoise.sub(0.5).mul(0.06)), 0.13, 0.34);
    const contactAO = clamp(mix(float(0.26), float(0.95), smoothstep(0.0, 1.4, wPos.y)), 0.2, 1.0);

    mat.colorNode = albedo;
    mat.roughnessNode = roughness;
    mat.aoNode = contactAO.mul(skyVisibilityVertex(positionWorld));
    mat.normalNode = transformNormalToView(normalize(baseN.add(detailN.mul(0.85))));
    if (skyShader) {
      const cloudShadowFn = Fn(([shadow]: [Node<'vec3'>]) =>
        shadow.mul(skyShader.computeCloudShadow(positionWorld)),
      );
      mat.receivedShadowNode = cloudShadowFn as unknown as typeof mat.receivedShadowNode;
    }

    this.material = mat;
  }

  public syncFromFootprints(skerries: readonly KarstSkerryFootprint[]): void {
    for (const m of this.meshes) {
      this.group.remove(m);
    }
    this.meshes = [];

    for (let i = 0; i < skerries.length; i++) {
      const sk = skerries[i];
      const key = SKERRY_KEYS[sk.assetIndex % SKERRY_KEYS.length];
      const asset = this.assets[key];
      const mesh = new Mesh(asset.geometry, this.material);
      mesh.name = `IntertidalSkerry_${i}`;
      mesh.castShadow = true;
      mesh.receiveShadow = true;

      // Sharp tilted Asturian reef-tooth proportions emerging 1.6-2.8 m above y = 0, deeply rooted underwater
      const sx = sk.radius * 1.1;
      const sy = sk.height * 1.95;
      const sz = sk.radius * 0.72;
      mesh.scale.set(sx, sy, sz);
      mesh.position.set(sk.x, -sy * 0.22, sk.z);
      mesh.rotation.set(sk.tilt * 1.75 + 0.18, sk.yaw, sk.tilt * -1.35);

      this.group.add(mesh);
      this.meshes.push(mesh);
    }
  }

  public setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  public dispose(): void {
    for (const m of this.meshes) {
      this.group.remove(m);
    }
    this.meshes = [];
    this.material.dispose();
  }
}
