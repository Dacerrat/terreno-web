import { shared } from '../core/shared.js';
import { Box3, BufferAttribute, Mesh, PlaneGeometry, Vector3 } from 'three';
import {
  abs,
  cameraPosition,
  clamp,
  cos,
  float,
  floor,
  Fn,
  int,
  length,
  max,
  mix,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  texture,
  transformNormalToView,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  applyIntertidalZone,
  computeParallaxUV5Tap,
  evaluateCliffGeology,
  evaluateCoastalSurfaceBlend,
  rotateUV2D,
  samplePrecomputedTriplanarNormalOffset,
  valueNoise2D,
} from './cliffGeology.js';
import {
  TERRAIN_CELL_SIZE,
  TERRAIN_GRID,
  TERRAIN_HALF_WORLD,
  TERRAIN_MAX_Y,
  TERRAIN_MIN_Y,
  TERRAIN_WORLD_SIZE,
  TerrainGPU,
} from './TerrainGPU.js';
import type { TerrainTextures } from './terrainTextures.js';

/**
 * Faceted 3D stratified rock displacement (Far Cry 5 inspired):
 * gently pushes steep cliff wall vertices outward along normal.xz (±1.25 m) using tilted cellular planes
 * to break flat heightmap silhouettes without folding triangles.
 */
const evalCliffStrataDisp = Fn(
  ([wx, wy, wz, angleRad]: [Node<'float'>, Node<'float'>, Node<'float'>, Node<'float'>]) => {
    const ca = cos(angleRad);
    const sa = sin(angleRad);
    const rotX = wx.mul(ca).add(wz.mul(sa));
    const rotZ = wz.mul(ca).sub(wx.mul(sa));

    // Two tilted angular block frequencies (~16 m macro rock faces + ~8 m stepped ledges)
    const p1 = vec2(rotX.mul(0.055).add(wy.mul(0.032)), rotZ.mul(0.055));
    const p2 = vec2(rotZ.mul(0.095).sub(wy.mul(0.048)), rotX.mul(0.095).add(wy.mul(0.025)));
    const n1 = valueNoise2D(p1);
    const n2 = valueNoise2D(p2);

    // Sharp faceted sawtooth/ridge profile (creates crisp angular rock shoulders instead of round bumps)
    const facet1 = float(1.0).sub(abs(n1.mul(2.0).sub(1.0)));
    const facet2 = float(1.0).sub(abs(n2.mul(2.0).sub(1.0)));
    return facet1.mul(0.65).add(facet2.mul(0.35)).sub(0.5);
  },
);

export class TerrainMesh {
  public readonly mesh: Mesh;
  public readonly uShowCursor = shared(1.0);
  public readonly uCursorPressed = shared(0.0);
  public readonly uStrataAngleRad = shared((68 * Math.PI) / 180);

  constructor(terrainGPU: TerrainGPU, textures: TerrainTextures) {
    const segments = TERRAIN_GRID - 1;
    const geometry = new PlaneGeometry(TERRAIN_WORLD_SIZE, TERRAIN_WORLD_SIZE, segments, segments);
    geometry.rotateX(-Math.PI / 2);

    // Checkerboard alternating-diagonal triangulation prevents sawtooth edges on diagonal ridges
    const stride = TERRAIN_GRID;
    const indices = new Uint32Array(segments * segments * 6);
    let ptr = 0;
    for (let iz = 0; iz < segments; iz++) {
      for (let ix = 0; ix < segments; ix++) {
        const a = iz * stride + ix;
        const b = a + 1;
        const c = a + stride;
        const d = c + 1;
        if ((ix + iz) % 2 === 0) {
          indices[ptr++] = a;
          indices[ptr++] = c;
          indices[ptr++] = b;
          indices[ptr++] = b;
          indices[ptr++] = c;
          indices[ptr++] = d;
        } else {
          indices[ptr++] = a;
          indices[ptr++] = c;
          indices[ptr++] = d;
          indices[ptr++] = a;
          indices[ptr++] = d;
          indices[ptr++] = b;
        }
      }
    }
    geometry.setIndex(new BufferAttribute(indices, 1));

    geometry.boundingBox = new Box3(
      new Vector3(-TERRAIN_HALF_WORLD - 4, TERRAIN_MIN_Y - 5, -TERRAIN_HALF_WORLD - 4),
      new Vector3(TERRAIN_HALF_WORLD + 4, TERRAIN_MAX_Y + 10, TERRAIN_HALF_WORLD + 4),
    );

    const material = new MeshStandardNodeMaterial({
      fog: true,
    });
    material.metalnessNode = float(0.0);

    // 1. Direct 1:1 GPU vertex height + normal + Cavity AO + subtle 3D Voronoi rock displacement on steep walls
    const ixNode = int(
      floor(
        positionLocal.x
          .add(TERRAIN_HALF_WORLD)
          .div(TERRAIN_WORLD_SIZE)
          .mul(float(TERRAIN_GRID - 1))
          .add(0.5),
      ),
    );
    const izNode = int(
      floor(
        positionLocal.z
          .add(TERRAIN_HALF_WORLD)
          .div(TERRAIN_WORLD_SIZE)
          .mul(float(TERRAIN_GRID - 1))
          .add(0.5),
      ),
    );

    const hC = terrainGPU.sampleHeightCell(ixNode, izNode);

    const computeSurfaceInfo = Fn(
      ([ix, iz, centerH, lx, lz]: [
        Node<'int'>,
        Node<'int'>,
        Node<'float'>,
        Node<'float'>,
        Node<'float'>,
      ]) => {
        const epsSpan = float(TERRAIN_CELL_SIZE * 4.0);
        const hL = terrainGPU.sampleHeightCell(ix.sub(2), iz);
        const hR = terrainGPU.sampleHeightCell(ix.add(2), iz);
        const hD = terrainGPU.sampleHeightCell(ix, iz.sub(2));
        const hU = terrainGPU.sampleHeightCell(ix, iz.add(2));

        const slopeX = hR.sub(hL).div(epsSpan);
        const slopeZ = hU.sub(hD).div(epsSpan);
        const normalW = normalize(vec3(slopeX.negate(), float(1.0), slopeZ.negate()));

        // Subtle 3D lateral cliff displacement on steep bare walls (breaks smooth heightmap silhouettes!)
        const steepWallMask = smoothstep(0.68, 0.28, normalW.y).mul(smoothstep(2.8, 8.5, centerH));
        const dispC = evalCliffStrataDisp(lx, centerH, lz, this.uStrataAngleRad);
        const dispR = evalCliffStrataDisp(lx.add(2.5), hR, lz, this.uStrataAngleRad);
        const dispU = evalCliffStrataDisp(lx, hU, lz.add(2.5), this.uStrataAngleRad);

        // Perturb vertex normal consistently with the 3D facet displacement
        const dDx = dispR.sub(dispC).mul(steepWallMask).mul(0.55);
        const dDz = dispU.sub(dispC).mul(steepWallMask).mul(0.55);
        const facetedNormal = normalize(normalW.add(vec3(dDx.negate(), float(0.0), dDz.negate())));

        const avgNeighbors = hL.add(hR).add(hD).add(hU).mul(0.25);
        const laplacian = avgNeighbors.sub(centerH);
        const cavityAO = clamp(
          float(1.0).sub(max(laplacian, 0.0).mul(1.1)).add(dispC.mul(steepWallMask).mul(0.25)),
          0.42,
          1.0,
        );

        // Pack (nx, ny, nz, cavityAO) in vSurfaceData; return vec4
        return vec4(facetedNormal.x, facetedNormal.y, facetedNormal.z, cavityAO);
      },
    );

    const computeDisplacedPos = Fn(
      ([ix, iz, centerH, lx, lz]: [
        Node<'int'>,
        Node<'int'>,
        Node<'float'>,
        Node<'float'>,
        Node<'float'>,
      ]) => {
        const epsSpan = float(TERRAIN_CELL_SIZE * 4.0);
        const hL = terrainGPU.sampleHeightCell(ix.sub(2), iz);
        const hR = terrainGPU.sampleHeightCell(ix.add(2), iz);
        const hD = terrainGPU.sampleHeightCell(ix, iz.sub(2));
        const hU = terrainGPU.sampleHeightCell(ix, iz.add(2));

        const slopeX = hR.sub(hL).div(epsSpan);
        const slopeZ = hU.sub(hD).div(epsSpan);
        const normalW = normalize(vec3(slopeX.negate(), float(1.0), slopeZ.negate()));

        const steepWallMask = smoothstep(0.68, 0.28, normalW.y).mul(smoothstep(2.8, 8.5, centerH));
        const disp = evalCliffStrataDisp(lx, centerH, lz, this.uStrataAngleRad)
          .mul(steepWallMask)
          .mul(2.35);

        return vec3(
          lx.add(normalW.x.mul(disp)),
          centerH.add(disp.mul(0.22)),
          lz.add(normalW.z.mul(disp)),
        );
      },
    );

    material.positionNode = computeDisplacedPos(
      ixNode,
      izNode,
      hC,
      positionLocal.x,
      positionLocal.z,
    );

    const vSurfaceData = varying(
      computeSurfaceInfo(ixNode, izNode, hC, positionLocal.x, positionLocal.z),
      'vSurfaceData',
    );

    // 2. Fragment Material: Rotated Biplanar/Triplanar 5-Tap POM + Dual Limestone + AAA Height-Lerp
    const wPos = positionWorld;
    const baseNormal = normalize(vec3(vSurfaceData.x, vSurfaceData.y, vSurfaceData.z));
    const cavityAO = vSurfaceData.w;

    const absN = abs(baseNormal);
    const powN = pow(absN, vec3(4.0, 4.0, 4.0));
    const triWeights = powN.div(max(powN.x.add(powN.y).add(powN.z), 0.0001));

    // Camera view direction & distance fade for POM (sharp 3D rock crevices up to 160 m, zero distant shimmer)
    const toCam = cameraPosition.sub(wPos);
    const camDist = length(toCam);
    const viewDir = toCam.div(max(camDist, 0.0001));

    const verticalTexAngle = this.uStrataAngleRad.sub(Math.PI * 0.5);
    const cRot = cos(verticalTexAngle);
    const sRot = sin(verticalTexAngle);

    const paleScale = 0.052;
    const slateScale = 0.084;
    const slateScaleRatio = slateScale / paleScale;

    const baseUvX = rotateUV2D(wPos.zy.mul(paleScale), cRot, sRot);
    const baseUvY = rotateUV2D(wPos.xz.mul(paleScale), cRot, sRot);
    const baseUvZ = rotateUV2D(wPos.xy.mul(paleScale), cRot, sRot);

    // Project viewDir into each rotated wall's tangent space for true 3D Parallax Occlusion Mapping
    const cliffRoughMask = smoothstep(0.84, 0.42, baseNormal.y);
    const pomStrength = float(0.055)
      .mul(smoothstep(165.0, 40.0, camDist))
      .mul(cliffRoughMask);

    const parDirX = rotateUV2D(vec2(viewDir.z, viewDir.y), cRot, sRot)
      .div(max(abs(viewDir.x), 0.36))
      .mul(pomStrength);
    const parDirZ = rotateUV2D(vec2(viewDir.x, viewDir.y), cRot, sRot)
      .div(max(abs(viewDir.z), 0.36))
      .mul(pomStrength);

    // 5-tap WGSL-uniform POM on X and Z cliff walls + 1-tap height on Y top
    const pomX = computeParallaxUV5Tap(textures.cliffPale.disp, baseUvX, parDirX);
    const pomZ = computeParallaxUV5Tap(textures.cliffPale.disp, baseUvZ, parDirZ);
    const hY = texture(textures.cliffPale.disp, baseUvY).x;

    const uvX = vec2(pomX.x, pomX.y);
    const uvY = baseUvY;
    const uvZ = vec2(pomZ.x, pomZ.y);

    // True POM-displaced rock height for crevice self-shadowing AO + AAA Height-Lerp
    const rockHeight = pomX.z
      .mul(triWeights.x)
      .add(hY.mul(triWeights.y))
      .add(pomZ.z.mul(triWeights.z));
    const pomCreviceAO = mix(float(0.6), float(1.0), smoothstep(0.06, 0.56, rockHeight));
    const combinedCliffAO = cavityAO.mul(mix(float(1.0), pomCreviceAO, cliffRoughMask));

    // Sample primary fractured limestone (marble_cliff_01) using POM-displaced UVs
    const cliffPaleRaw = texture(textures.cliffPale.diff, uvX)
      .xyz.mul(triWeights.x)
      .add(texture(textures.cliffPale.diff, uvY).xyz.mul(triWeights.y))
      .add(texture(textures.cliffPale.diff, uvZ).xyz.mul(triWeights.z));

    const cliffRoughBase = texture(textures.cliffPale.rough, uvX)
      .x.mul(triWeights.x)
      .add(texture(textures.cliffPale.rough, uvY).x.mul(triWeights.y))
      .add(texture(textures.cliffPale.rough, uvZ).x.mul(triWeights.z));

    // Sample secondary silver-grey striated quartzite (marble_cliff_05) shifted by matching POM parallax
    const uvXSlate = uvX.mul(slateScaleRatio);
    const uvYSlate = uvY.mul(slateScaleRatio);
    const uvZSlate = uvZ.mul(slateScaleRatio);
    const cliffSlateRaw = texture(textures.cliffSlate.diff, uvXSlate)
      .xyz.mul(triWeights.x)
      .add(texture(textures.cliffSlate.diff, uvYSlate).xyz.mul(triWeights.y))
      .add(texture(textures.cliffSlate.diff, uvZSlate).xyz.mul(triWeights.z));

    const geology = evaluateCliffGeology(
      cliffPaleRaw,
      cliffSlateRaw,
      wPos,
      baseNormal,
      this.uStrataAngleRad,
      combinedCliffAO,
    );
    const cliffAlbedo = geology.albedo;
    const cliffRough = clamp(cliffRoughBase.add(geology.roughOffset), 0.34, 0.96);

    const cliffNorPale = samplePrecomputedTriplanarNormalOffset(
      textures.cliffPale.nor,
      uvX,
      uvY,
      uvZ,
      triWeights,
      cRot,
      sRot,
    );
    const cliffNorSlate = samplePrecomputedTriplanarNormalOffset(
      textures.cliffSlate.nor,
      uvXSlate,
      uvYSlate,
      uvZSlate,
      triWeights,
      cRot,
      sRot,
    );
    const cliffNor = mix(cliffNorPale, cliffNorSlate, geology.rockMix).add(geology.strataBump);

    // Fine beach sand (with real height map for crisp Height-Lerp into limestone cracks!)
    const sandUV = wPos.xz.mul(0.085);
    const sandRaw = texture(textures.sand.diff, sandUV).xyz;
    const sandRough = texture(textures.sand.rough, sandUV).x;
    const sandHeight = texture(textures.sand.disp, sandUV).x;
    const sandNorSample = texture(textures.sand.nor, sandUV).xyz.mul(2.0).sub(1.0);
    const sandNor = vec3(sandNorSample.x, float(0.0), sandNorSample.y);

    // Atlantic coastal scrub (with real height map for crisp Height-Lerp against upper cliff limestone!)
    const grassUV = wPos.xz.mul(0.11);
    const grassRaw = texture(textures.grass.diff, grassUV).xyz;
    const grassRoughBase = texture(textures.grass.rough, grassUV).x;
    const grassHeight = texture(textures.grass.disp, grassUV).x;
    const grassNorSample = texture(textures.grass.nor, grassUV).xyz.mul(2.0).sub(1.0);
    const grassNor = vec3(grassNorSample.x, float(0.0), grassNorSample.y);

    const surface = evaluateCoastalSurfaceBlend(
      grassRaw,
      sandRaw,
      wPos,
      baseNormal.y,
      rockHeight,
      sandHeight,
      grassHeight,
    );
    const wGrass = surface.wGrass;
    const wSand = surface.wSand;
    const wRimDirt = surface.wRimDirt;
    const wCliff = surface.wCliff;
    const grassRough = clamp(grassRoughBase.add(surface.clumpTuft.sub(0.5).mul(0.18)), 0.65, 0.98);

    const baseAlbedo = cliffAlbedo
      .mul(wCliff)
      .add(surface.sandAlbedo.mul(wSand))
      .add(surface.rimDirtAlbedo.mul(wRimDirt))
      .add(surface.grassAlbedo.mul(wGrass));

    const baseRough = cliffRough
      .mul(wCliff)
      .add(sandRough.mul(wSand.add(wRimDirt)))
      .add(grassRough.mul(wGrass));

    const baseAO = mix(combinedCliffAO, float(1.0), wSand.mul(0.7));
    const tidal = applyIntertidalZone(baseAlbedo, baseRough, baseAO, wPos, wSand);

    const detailNormal = cliffNor
      .mul(wCliff)
      .add(sandNor.mul(wSand.mul(0.65).add(wRimDirt.mul(0.8))))
      .add(grassNor.mul(wGrass));
    const bumpScale = mix(0.76, 0.52, wGrass);
    const worldNormal = normalize(baseNormal.add(detailNormal.mul(bumpScale)));

    material.colorNode = tidal.albedo;
    material.roughnessNode = tidal.roughness;
    material.aoNode = tidal.ao;
    material.normalNode = transformNormalToView(worldNormal);

    // 3. 3D Projected Subtle Brush Ring (whisper-soft on hover, crisp when clicking/sculpting)
    const cursorGlowFn = Fn(([pWorld]: [Node<'vec3'>]) => {
      const pick = terrainGPU.pickResultRO.element(0);
      const pickPos = vec3(pick.x, pick.y, pick.z);
      const dist = length(pWorld.sub(pickPos));
      const baseThick = clamp(terrainGPU.uCursorRadius.mul(0.013), 0.16, 0.72);
      const thickness = baseThick.mul(mix(float(0.82), float(1.18), this.uCursorPressed));
      const ring = smoothstep(thickness, 0.0, abs(dist.sub(terrainGPU.uCursorRadius)));
      const centerDot = smoothstep(thickness.mul(1.15), 0.0, dist).mul(
        mix(float(0.1), float(0.36), this.uCursorPressed),
      );
      const innerTint = smoothstep(terrainGPU.uCursorRadius, 0.0, dist).mul(
        mix(float(0.006), float(0.042), this.uCursorPressed),
      );
      const ringGain = mix(float(0.17), float(0.76), this.uCursorPressed);

      const active = pick.w.mul(this.uShowCursor);
      const ringColor = vec3(0.55, 0.9, 1.0);
      return ringColor.mul(ring.mul(ringGain).add(centerDot).add(innerTint)).mul(active);
    });

    material.emissiveNode = cursorGlowFn(positionWorld);

    this.mesh = new Mesh(geometry, material);
    this.mesh.name = 'TerrainMesh';
    this.mesh.renderOrder = 0;
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = false;
  }
}
