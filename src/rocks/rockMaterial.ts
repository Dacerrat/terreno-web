import {
  abs,
  clamp,
  dot,
  float,
  Fn,
  instanceIndex,
  max,
  mix,
  normalMap,
  normalWorldGeometry,
  normalize,
  positionWorld,
  pow,
  smoothstep,
  texture,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  applyIntertidalZone,
  evaluateCliffGeology,
  evaluateCoastalSurfaceBlend,
  hash21,
  sampleRotatedTriplanar,
} from '../terrain/cliffGeology.js';
import { soak } from '../atmosphere/storm.js';
import { GREY_ROCK_SIZE, PALE_ROCK_SIZE, toShingleGrey } from '../terrain/layeredRock.js';
import type { TerrainTextures } from '../terrain/terrainTextures.js';
import type { RockAsset } from './rockAssets.js';

import { skyVisibilityVertex, uBounceLight } from '../lighting/skyVisibility.js';
import { picture } from '../render/finer.js';
export function createCliffRockMaterial(
  asset: RockAsset,
  terrainTextures: TerrainTextures,
  uStrataAngleRad: Node<'float'>,
  uDebugRed: Node<'float'>,
  isBeachCobbles = false,
  bakedTerrainInfoNode?: Node<'vec4'>,
  /** Stable per-rock seed for colour variation (instanceIndex changes when rocks are re-sorted by LOD). */
  instanceSeedNode?: Node<'float'>,
  /** 1 on real maps: stones broken off layered grey cliffs instead of the island's limestone. */
  uLayeredRock: Node<'float'> = float(0.0),
): MeshStandardNodeMaterial {
  const material = new MeshStandardNodeMaterial({
    fog: true,
  });
  material.metalnessNode = float(0.0);

  const uvNode = uv();
  const wPos = positionWorld;

  // ZERO StorageBuffer reads per vertex! Reads pre-baked per-instance (normal.xyz, terrainH) computed ONCE on terrain edit
  const terrainInfoSource =
    bakedTerrainInfoNode ?? vec4(float(0.0), float(1.0), float(0.0), positionWorld.y);

  // Per-instance subtle mineral tint & roughness variation so neighboring 3D rocks never look like clones
  const computeInstVariation = Fn(() => {
    const fi = instanceSeedNode ?? float(instanceIndex);
    const r1 = hash21(vec2(fi.mul(0.73).add(3.1), fi.mul(1.37).add(9.7)));
    const r2 = hash21(vec2(fi.mul(2.19).add(11.3), fi.mul(0.41).add(5.3)));
    // Mix between cool pale limestone, warm weathered buff, and slightly darker coastal grey
    const coolTint = vec3(0.88, 0.91, 0.95);
    const chalkTint = vec3(1.1, 1.09, 1.05);
    const warmTint = vec3(1.12, 1.03, 0.91);
    const baseTint = mix(coolTint, chalkTint, r1);
    const finalTint = mix(baseTint, warmTint, smoothstep(0.55, 0.95, r2).mul(0.65));
    const roughShift = r2.sub(0.5).mul(0.14);
    return vec4(finalTint.x, finalTint.y, finalTint.z, roughShift);
  });

  const vTerrainInfo = varying(terrainInfoSource, 'vRockTerrainInfo');
  const vInstVar = varying(computeInstVariation(), 'vRockInstVar');
  const terrainNormalW = normalize(vec3(vTerrainInfo.x, vTerrainInfo.y, vTerrainInfo.z));
  const terrainH = vTerrainInfo.w;
  const instTint = vec3(vInstVar.x, vInstVar.y, vInstVar.z);
  const instRoughShift = vInstVar.w;

  // Use rock's OWN geometric world normal for triplanar weights (non-cyclic, zero stretching on angled faces)
  const rockGeomN = normalize(normalWorldGeometry);
  const absN = abs(rockGeomN);
  const powN = pow(absN, vec3(4.0, 4.0, 4.0));
  const triWeights = powN.div(max(powN.x.add(powN.y).add(powN.z), 0.0001));

  // World-aligned dual-limestone cliff albedo matching TerrainMesh.ts 1:1
  const verticalTexAngle = uStrataAngleRad.sub(Math.PI * 0.5);
  const cliffPaleRaw = sampleRotatedTriplanar(
    terrainTextures.cliffPale.diff,
    wPos,
    triWeights,
    mix(float(0.052), float(1 / PALE_ROCK_SIZE), uLayeredRock),
    verticalTexAngle,
  );
  const cliffSlateRaw = sampleRotatedTriplanar(
    terrainTextures.cliffSlate.diff,
    wPos,
    triWeights,
    mix(float(0.084), float(1 / GREY_ROCK_SIZE), uLayeredRock),
    verticalTexAngle,
  );
  const geology = evaluateCliffGeology(
    cliffPaleRaw,
    cliffSlateRaw,
    wPos,
    terrainNormalW,
    uStrataAngleRad,
    float(1.0),
  );
  const cliffLuma = geology.cliffLuma;
  const paleLuma = dot(cliffPaleRaw, vec3(0.299, 0.587, 0.114));
  const layeredAlbedo = cliffSlateRaw.mul(clamp(paleLuma.div(0.42), 0.4, 1.45)).mul(vec3(0.8, 0.79, 0.77));
  const terrainCliffAlbedo = mix(geology.albedo, layeredAlbedo, uLayeredRock);

  const sandUV = wPos.xz.mul(0.085);
  const sandRaw = picture(terrainTextures.sand.diff, sandUV).xyz;
  const sandHeight = texture(terrainTextures.sand.disp, sandUV).x;
  const grassUV = wPos.xz.mul(0.11);
  const grassRaw = picture(terrainTextures.grass.diff, grassUV).xyz;
  const grassHeight = texture(terrainTextures.grass.disp, grassUV).x;

  const surface = evaluateCoastalSurfaceBlend(
    grassRaw,
    sandRaw,
    wPos,
    terrainNormalW.y,
    cliffLuma,
    sandHeight,
    grassHeight,
  );

  const beachAlbedo = mix(surface.sandAlbedo, toShingleGrey(surface.sandAlbedo), uLayeredRock);
  const terrainSurfaceAlbedo = terrainCliffAlbedo
    .mul(surface.wCliff)
    .add(beachAlbedo.mul(surface.wSand))
    .add(surface.rimDirtAlbedo.mul(surface.wRimDirt))
    .add(surface.grassAlbedo.mul(surface.wGrass));

  // Preserve each unique photogrammetry scan's authentic mineral detail & slight chroma + per-instance tint
  const rawScan = picture(asset.albedoMap, uvNode).xyz;
  const scanLuma = dot(rawScan, vec3(0.299, 0.587, 0.114));
  const scanChroma = rawScan.div(max(scanLuma, 0.08));
  const scanNormalized = mix(vec3(1.0, 1.0, 1.0), clamp(scanChroma, 0.78, 1.22), 0.18).mul(
    mix(0.84, 1.16, clamp(scanLuma.mul(1.15), 0.0, 1.0)),
  );

  const harmonizedRock = isBeachCobbles
    ? mix(
        beachAlbedo,
        terrainCliffAlbedo.mul(scanNormalized).mul(instTint),
        smoothstep(0.94, 0.74, rockGeomN.y),
      )
    : terrainCliffAlbedo.mul(scanNormalized).mul(instTint);

  const armSample = asset.armMap ? picture(asset.armMap, uvNode).xyz : vec3(1.0, 0.86, 0.0);
  const rockAO = clamp(armSample.x, 0.68, 1.0);
  const rockRough = clamp(armSample.y.add(instRoughShift), 0.55, 0.96);

  // Clumpy scrub cap on flat upper ledges of high protruding rocks & stone arch decks
  const topMossMask = isBeachCobbles
    ? float(0.0)
    : smoothstep(0.68, 0.86, rockGeomN.y).mul(smoothstep(8.5, 14.5, wPos.y));
  const outerRockAlbedo = mix(harmonizedRock, surface.grassAlbedo, topMossMask.mul(0.76));

  // Symmetric distance from terrain surface ONLY for gentle albedo seam harmonization (zero normal distortion!)
  const absPerpDist = abs(wPos.y.sub(terrainH)).mul(max(terrainNormalW.y, 0.25));
  const organicDist = absPerpDist.add(scanLuma.sub(0.5).mul(0.3));
  const seamAlbedo = smoothstep(0.95, 0.0, organicDist).mul(isBeachCobbles ? 0.72 : 0.45);

  const blendedAlbedo = mix(outerRockAlbedo, terrainSurfaceAlbedo, seamAlbedo);
  const blendedRough = clamp(
    mix(rockRough.add(geology.roughOffset.mul(0.5)), float(0.86), seamAlbedo.mul(0.4)),
    0.34,
    0.96,
  );

  const baseAO = mix(rockAO, float(1.0), seamAlbedo.mul(0.5));
  // Keep boulders submerged or right in surf dark wet intertidal, while dry beach boulders blend naturally with cliff/sand
  const beachDryEase = surface.wSand.mul(smoothstep(0.85, 1.85, wPos.y)).mul(0.75);
  const tidal = applyIntertidalZone(
    blendedAlbedo,
    blendedRough,
    baseAO,
    wPos,
    isBeachCobbles ? surface.wSand.mul(0.7) : beachDryEase,
  );
  // Weed on real shores is a dull film, not bright green.
  const film = vec3(1.0, 0.985, 0.92).mul(dot(tidal.albedo, vec3(0.299, 0.587, 0.114)));
  const shoreAlbedo = mix(tidal.albedo, film, uLayeredRock.mul(0.72));
  const finalAlbedo = mix(shoreAlbedo, vec3(0.95, 0.14, 0.14), clamp(uDebugRed, 0.0, 1.0));

  const skyVis = skyVisibilityVertex(positionWorld, normalWorldGeometry);
  const soaked = soak({
    albedo: finalAlbedo,
    rough: tidal.roughness,
    wPos,
    normal: rockGeomN,
    open: skyVis,
    porous: float(0.2),
    holds: float(0.0),
    camDist: float(100.0),
    near: false,
  });
  material.colorNode = soaked.albedo;
  material.roughnessNode = soaked.rough;
  material.aoNode = tidal.ao.mul(skyVis);
  material.emissiveNode = finalAlbedo.mul(uBounceLight).mul(float(1.0).sub(skyVis));
  material.normalNode = normalMap(picture(asset.normalMap, uvNode), vec2(0.62, 0.62));

  return material;
}
