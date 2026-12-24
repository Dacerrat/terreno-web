import { BufferAttribute, BufferGeometry, Mesh, PlaneGeometry, Texture, Vector3 } from 'three';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dFdx,
  dFdy,
  dot,
  exp2,
  float,
  Fn,
  If,
  length,
  max,
  mix,
  normalGeometry,
  normalize,
  positionWorld,
  pow,
  reflect,
  sign,
  sin,
  step,
  smoothstep,
  texture,
  transformNormalToView,
  uniform,
  normalWorld,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import {
  MeshBasicNodeMaterial,
  MeshPhysicalNodeMaterial,
  MeshStandardNodeMaterial,
} from 'three/webgpu';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import {
  GRASS_SIZE,
  GREY_ROCK_SIZE,
  type CanopyView,
  layeredRock,
  PALE_ROCK_FAR_SIZE,
  PALE_ROCK_SIZE,
  plantedGround,
  SAND_SIZE,
  shingleBeach,
} from '../terrain/layeredRock.js';
import { PlantedMaterial } from '../terrain/PlantedMaterial.js';
import { landInReflectionVertex, swashClockVertex } from '../scene/CoastalWaves.js';
import {
  applyIntertidalZone,
  valueNoise2D,
  valueNoise3D,
  evaluateCliffGeology,
  evaluateCoastalSurfaceBlend,
  plantSlope,
  REAL_SALT_DROP,
  SPRAY_SALT,
  rotateUV2D,
  samplePrecomputedTriplanarNormalOffset,
} from '../terrain/cliffGeology.js';
import { soak } from '../atmosphere/storm.js';
import { DETAIL, LIGHT } from '../core/device.js';
import { loadTurf, type TerrainTextures, type TurfTextures } from '../terrain/terrainTextures.js';
import {
  KarstSDFWorld,
  SDF_HALF_XZ,
  SDF_MIN_Y,
  type DirtyBoundsXZ,
  type KarstSDFParams,
} from './KarstSDF.js';
import {
  buildSurfaceNetsChunk,
  chunkRestLod,
  type ChunkGeoLOD,
  CHUNK_CELLS_XZ,
  CHUNK_COUNT_XZ,
  VOXEL_SIZE,
} from './SurfaceNetsMesher.js';
import { MeshFarm } from './MeshFarm.js';
import type { RealMap } from './realMap.js';

import { skyVisibilityVertex, uBounceLight } from '../lighting/skyVisibility.js';
import { StillGroup } from '../core/StillGroup.js';
export interface KarstBuildStats {
  activeChunks: number;
  totalTriangles: number;
  buildMs: number;
}

/** Phones get the coarser mesh everywhere: a quarter of the triangles. */
const restLod = (world: KarstSDFWorld, cx: number, cz: number): ChunkGeoLOD => (LIGHT ? 1 : chunkRestLod(world, cx, cz));
const WATERLINE_COARSE = 384; // 384x384 (~2.4 m/cell across 920 m) crisp shoreline & skerry surf contour!
const MIN_INLAND_POOL_AREA_M2 = 12.0; // Allows small rock pools/charcas (~4 m across); closes only minuscule puddles!
const MIN_INLAND_POOL_DEPTH_M = 0.16;

export interface RockMaterials {
  /** Full detail, up to `NEAR_ROCK_DISTANCE`. */
  near: MeshStandardNodeMaterial;
  far: MeshStandardNodeMaterial;
}

export class KarstTerrainMesh {
  public readonly group = new StillGroup();
  /** Rock materials of the current map: chunks near the camera / beyond 180 m. */
  public get material(): MeshStandardNodeMaterial {
    return this.materials.near;
  }
  public get farMaterial(): MeshStandardNodeMaterial {
    return this.materials.far;
  }
  private materials: RockMaterials;
  private readonly karstMaterials: RockMaterials;
  private layeredMaterials: RockMaterials | null = null;
  /** Null until a real map is opened. */
  private turf: TurfTextures | null = null;
  private readonly makeMaterials: (layered: boolean) => RockMaterials;
  public readonly uStrataAngleRad = uniform((68 * Math.PI) / 180);
  public readonly uPickPos = uniform(new Vector3(0, 0, 0));
  public readonly uPickActive = uniform(0.0);
  public readonly uCursorRadius = uniform(24.0);
  public readonly uShowCursor = uniform(1.0);
  public readonly uCursorPressed = uniform(0.0);

  private readonly chunkSlots: (Mesh | null)[] = new Array(CHUNK_COUNT_XZ * CHUNK_COUNT_XZ).fill(
    null,
  );
  private readonly chunkGeoLOD = new Uint8Array(CHUNK_COUNT_XZ * CHUNK_COUNT_XZ).fill(1);
  private readonly stagedGeometries: (BufferGeometry | null | undefined)[] = new Array(
    CHUNK_COUNT_XZ * CHUNK_COUNT_XZ,
  ).fill(undefined);
  private stagedCount = 0;
  private batchAtomic = false;
  private readonly dirtyFlags = new Uint8Array(CHUNK_COUNT_XZ * CHUNK_COUNT_XZ);
  private readonly dirtyQueue: number[] = [];
  private dirtyCount = 0;

  /** Threads for the detailed meshes; undefined until first needed, null if there are none. */
  private farm: MeshFarm | null | undefined;
  private map: RealMap | null = null;
  /** Chunks showing a quick mesh that wait for their detailed one. */
  private readonly finalQueue: number[] = [];
  private readonly finalFlags = new Uint8Array(CHUNK_COUNT_XZ * CHUNK_COUNT_XZ);
  private readonly finished: { slot: number; stamp: number; lod: ChunkGeoLOD; geometry: BufferGeometry | null }[] = [];
  private underWay = 0;
  /** Goes up whenever a chunk has to be meshed again: a detailed mesh asked for earlier is out of date. */
  private readonly stamps = new Uint32Array(CHUNK_COUNT_XZ * CHUNK_COUNT_XZ);
  private focusX = 0;
  private focusZ = 0;
  private readonly coarseWaterline = new Float32Array(WATERLINE_COARSE * WATERLINE_COARSE);
  private readonly coarseGround = new Float32Array(WATERLINE_COARSE * WATERLINE_COARSE);
  /** `coarseWaterline` before small puddles are taken out of it, and the notch depth it was made with. */
  private readonly rawWaterline = new Float32Array(WATERLINE_COARSE * WATERLINE_COARSE);
  private rawNotchDepth = NaN;
  private readonly bfsVisited = new Uint8Array(WATERLINE_COARSE * WATERLINE_COARSE);
  private readonly bfsQueue = new Int32Array(WATERLINE_COARSE * WATERLINE_COARSE);
  private waterlineOut: Float32Array | null = null;
  private groundOut: Float32Array | null = null;
  private activeMeshList: Mesh[] = [];
  private readonly deepSeabedMesh: Mesh;
  public lastStats: KarstBuildStats = { activeChunks: 0, totalTriangles: 0, buildMs: 0 };

  constructor(
    textures: TerrainTextures,
    private readonly uSunDir: Node<'vec3'>,
    uTime: Node<'float'>,
    uWindSpeed: Node<'float'>,
    uWindDir: Node<'vec2'>,
    skyShader: SkyShaderNodes,
    foamTex: Texture,
  ) {
    this.group.name = 'KarstSDFTerrainGroup';

    // Continuous deep seabed floor right at SDF_MIN_Y + 0.35 (-9.65 m, 2 triangles -> 0.001 ms!):
    // Guarantees ZERO empty sky void or straight underwater chunk cutoff line when zooming over transparent water!
    const seabedGeo = new PlaneGeometry(2400, 2400, 1, 1);
    seabedGeo.rotateX(-Math.PI / 2);
    const seabedMat = new MeshBasicNodeMaterial({ fog: true });
    seabedMat.colorNode = vec3(0.009, 0.022, 0.026);
    this.deepSeabedMesh = new Mesh(seabedGeo, seabedMat);
    this.deepSeabedMesh.name = 'ContinuousDeepSeabed';
    this.deepSeabedMesh.position.y = SDF_MIN_Y + 0.35;
    this.deepSeabedMesh.renderOrder = 0;
    this.deepSeabedMesh.frustumCulled = false;
    this.group.add(this.deepSeabedMesh);

    // Two distinct compiled WGSL materials for per-chunk LOD (ZERO non-uniform `if` around textures!):
    // - `material` (near, MeshPhysicalNodeMaterial): includes wet-sand/intertidal mirror clearcoat reflecting PMREM
    //   sky+clouds, dual-scale crisp sand grain (< 40 m), 4x rock micro-normal & 1-tap sun crevice shadow
    // - `farMaterial` (chunks > 180 m, MeshStandardNodeMaterial): omits clearcoat & close-up taps -> high FPS!
    this.makeMaterials = (layered) => {
      const make = (highDetail: boolean) =>
        this.createKarstMaterial(textures, uSunDir, uTime, uWindSpeed, uWindDir, skyShader, foamTex, highDetail, layered);
      return { near: make(true), far: make(false) };
    };
    this.karstMaterials = this.makeMaterials(false);
    this.materials = this.karstMaterials;
  }

  /** What the ground of real maps needs besides the island's textures. Call before `setLayeredRock(true)`. */
  public async loadTurf(): Promise<void> {
    this.turf ??= await loadTurf();
  }

  /** Switches between the island's karst and the layered rock of real maps. Drops the current mesh. */
  public setLayeredRock(layered: boolean): void {
    if (layered) this.layeredMaterials ??= this.makeMaterials(true);
    const next = layered ? this.layeredMaterials! : this.karstMaterials;
    if (next === this.materials) return;
    this.materials = next;
    this.clearStagedGeometries();
    for (let slot = 0; slot < this.chunkSlots.length; slot++) this.swapChunkGeometry(slot, 0, 0, null);
    this.refreshMeshListAndStats(0);
  }

  /** The real place the world stands in, or null on the island. */
  public setMap(map: RealMap | null): void {
    this.map = map;
    this.farm?.setMap(map);
  }

  private get threads(): MeshFarm | null {
    if (this.farm === undefined) {
      this.farm = MeshFarm.create();
      this.farm?.setMap(this.map);
    }
    return this.farm;
  }

  /** Rock and grass of real maps, for the land around the editable square. */
  public getLayeredMaterials(): RockMaterials {
    this.layeredMaterials ??= this.makeMaterials(true);
    return this.layeredMaterials;
  }

  /** Plants seen from afar, for the land beyond the detailed ring. After `loadTurf`. */
  public canopy(): Pick<CanopyView, 'cover' | 'sunDir'> {
    return { cover: this.turf!.cover, sunDir: this.uSunDir };
  }

  private createKarstMaterial(
    textures: TerrainTextures,
    uSunDir: Node<'vec3'>,
    uTime: Node<'float'>,
    uWindSpeed: Node<'float'>,
    uWindDir: Node<'vec2'>,
    skyShader: SkyShaderNodes,
    foamTex: Texture,
    highDetail: boolean,
    layered: boolean,
  ): MeshStandardNodeMaterial {
    const material = highDetail
      ? new MeshPhysicalNodeMaterial({
          fog: true,
        })
      : new PlantedMaterial({
          fog: true,
        });
    material.metalnessNode = float(0.0);

    // Precomputed vertex attributes via varying (0 extra fragment SDF cost, non-cyclic!)
    // - vKarstAO: 4-tap evalMacroSDF Ambient Occlusion -> connected STRICTLY to aoNode (never colorNode!)
    // - vKarstCurv: 6-neighbor Laplacian curvature -> bleaches convex ridges & controls rock-meadow transition
    const wPos = positionWorld;
    const vKarstNormal = varying(normalGeometry, 'vKarstNormal');
    const vKarstAO = varying(attribute('aCavityAO', 'float'), 'vKarstAO');
    const vKarstCurv = varying(attribute('aCurvature', 'float'), 'vKarstCurv');
    const smoothNormal = normalize(vKarstNormal);
    let baseNormal: Node<'vec3'> = smoothNormal;
    if (layered) {
      // Shade cliffs by the plane of each facet: broken rock has edges, not curves.
      const facet = normalize(cross(dFdx(positionWorld), dFdy(positionWorld)));
      const outward = facet.mul(sign(dot(facet, smoothNormal)));
      // Up close the triangles themselves would show.
      const edges = smoothstep(6.0, 45.0, length(cameraPosition.sub(wPos))).mul(0.4).add(0.4);
      baseNormal = normalize(mix(smoothNormal, outward, smoothstep(0.92, 0.72, smoothNormal.y).mul(edges)));
    }
    const sdfAO = vKarstAO;
    const curvature = vKarstCurv;

    // Softer triplanar exponent (3.0) prevents sharp triplanar axis-switching seams on 45° rock ridges!
    const absN = abs(baseNormal);
    const powN = pow(absN, vec3(3.0, 3.0, 3.0));
    const triWeights = powN.div(max(powN.x.add(powN.y).add(powN.z), 0.0001));

    const toCam = cameraPosition.sub(wPos);
    // On phones every detail fades out nearer.
    const camDist = length(toCam).div(DETAIL);

    const verticalTexAngle = layered ? float(0.2) : this.uStrataAngleRad.sub(Math.PI * 0.5);
    const cRot = cos(verticalTexAngle);
    const sRot = sin(verticalTexAngle);

    // Far away the cracks of the close-up scan are lost: the distant material reads it three times larger.
    const paleScale = layered ? 1 / (highDetail ? PALE_ROCK_SIZE : PALE_ROCK_FAR_SIZE) : 0.056;
    const slateScale = layered ? 1 / GREY_ROCK_SIZE : 0.09;
    const slateScaleRatio = slateScale / paleScale;

    const uvXBase = rotateUV2D(wPos.zy.mul(paleScale), cRot, sRot);
    // Cheap procedural domain warp on flat horizontal rock projection (uvY) to eliminate square tile grids behind beaches (0 extra texture reads!)
    const flatWarpX = sin(wPos.x.mul(0.052).add(cos(wPos.z.mul(0.047)).mul(1.8))).mul(0.26);
    const flatWarpZ = cos(wPos.z.mul(0.058).sub(sin(wPos.x.mul(0.043)).mul(1.7))).mul(0.26);
    const uvY = rotateUV2D(wPos.xz.mul(paleScale), cRot, sRot).add(vec2(flatWarpX, flatWarpZ));
    const uvZBase = rotateUV2D(wPos.xy.mul(paleScale), cRot, sRot);

    const hX = texture(textures.cliffPale.diffHeight, uvXBase).w;
    const hY = texture(textures.cliffPale.diffHeight, uvY).w;
    const hZ = texture(textures.cliffPale.diffHeight, uvZBase).w;
    const rockHeight = hX.mul(triWeights.x).add(hY.mul(triWeights.y)).add(hZ.mul(triWeights.z));

    // Zero-extra-texture-fetch Parallax Offset Mapping for near rock walls (< 45 m):
    // Reuses the already-sampled `hX`/`hZ` displacement heights to shift diffuse/normal UVs -> 0 extra WGSL taps!
    let uvX: Node<'vec2'> = uvXBase;
    let uvZ: Node<'vec2'> = uvZBase;
    if (highDetail) {
      const pomFade = smoothstep(45.0, 12.0, camDist).mul(smoothstep(0.84, 0.45, baseNormal.y));
      const viewDir = toCam.div(max(camDist, 0.001));
      const pomDepth = float(0.036).mul(pomFade);
      const pDirX = rotateUV2D(vec2(viewDir.z, viewDir.y).div(max(abs(viewDir.x), 0.38)), cRot, sRot).mul(pomDepth);
      const pDirZ = rotateUV2D(vec2(viewDir.x, viewDir.y).div(max(abs(viewDir.z), 0.38)), cRot, sRot).mul(pomDepth);
      uvX = uvXBase.sub(pDirX.mul(float(0.5).sub(hX)));
      uvZ = uvZBase.sub(pDirZ.mul(float(0.5).sub(hZ)));
    }

    // Near material: biplanar wall-only 1-tap sun crevice shadow, sharpened at close range (< 75 m) & faded to 1.0 by 135 m!
    // Far material: completely omits hSunX/hSunZ texture fetches (0 extra WGSL taps!)
    let creviceSunShadow: Node<'float'> = float(1.0);
    if (highDetail) {
      const creviceFade = smoothstep(135.0, 92.0, camDist);
      const nearCreviceBoost = smoothstep(78.0, 18.0, camDist);
      const sunOffsetScale = mix(float(0.014), float(0.022), nearCreviceBoost).mul(
        smoothstep(135.0, 22.0, camDist),
      );
      const sunOffX = rotateUV2D(vec2(uSunDir.z, uSunDir.y), cRot, sRot).mul(sunOffsetScale);
      const sunOffZ = rotateUV2D(vec2(uSunDir.x, uSunDir.y), cRot, sRot).mul(sunOffsetScale);

      const hSunX = texture(textures.cliffPale.diffHeight, uvX.add(sunOffX)).w;
      const hSunZ = texture(textures.cliffPale.diffHeight, uvZ.add(sunOffZ)).w;
      const rockHeightSun = hSunX
        .mul(triWeights.x)
        .add(hY.mul(triWeights.y))
        .add(hSunZ.mul(triWeights.z));

      const sunSlope = max(rockHeightSun.sub(rockHeight), 0.0);
      const sunUpMask = smoothstep(-0.02, 0.16, uSunDir.y).mul(creviceFade);
      const slopeGain = layered ? float(1.6) : mix(float(3.6), float(6.0), nearCreviceBoost);
      creviceSunShadow = mix(
        float(1.0),
        clamp(float(1.0).sub(sunSlope.mul(slopeGain)), 0.3, 1.0),
        sunUpMask,
      );
    }

    const cliffRoughMask = smoothstep(0.84, 0.4, baseNormal.y);
    // The height map is a blur next to the photograph: on real maps the lines of the layers do this work.
    const microCreviceAO = mix(float(layered ? 0.8 : 0.44), float(1.0), smoothstep(0.08, 0.62, rockHeight));
    const combinedIndirectAO = clamp(
      sdfAO.mul(mix(float(1.0), microCreviceAO, cliffRoughMask)),
      0.08,
      1.0,
    );

    // Fragment textures must stay <= 16, the limit every WebGPU device guarantees:
    // cliffPale (diff+height, nor), noise lattice, cliffSlate (diff, nor), sand (diff, nor), grass (diff, nor),
    // CloudShade map (cloud shadow), foamTex (beach swash), 3 shadow cascades, PMREM envMap, BRDF table.
    const cliffPaleRaw = texture(textures.cliffPale.diffHeight, uvX)
      .xyz.mul(triWeights.x)
      .add(texture(textures.cliffPale.diffHeight, uvY).xyz.mul(triWeights.y))
      .add(texture(textures.cliffPale.diffHeight, uvZ).xyz.mul(triWeights.z));

    const cliffRoughTex = clamp(float(0.92).sub(rockHeight.mul(0.28)), 0.58, 0.94);

    const uvXSlate = uvX.mul(slateScaleRatio);
    const uvYSlate = uvY.mul(slateScaleRatio);
    const uvZSlate = uvZ.mul(slateScaleRatio);
    const cliffSlateRaw = texture(textures.cliffSlate.diff, uvXSlate)
      .xyz.mul(triWeights.x)
      .add(texture(textures.cliffSlate.diff, uvYSlate).xyz.mul(triWeights.y))
      .add(texture(textures.cliffSlate.diff, uvZSlate).xyz.mul(triWeights.z));

    // Note: applyCavityToAlbedo = false -> SDF AO drives ONLY material.aoNode (indirect/ambient light)!
    const geology = evaluateCliffGeology(
      cliffPaleRaw,
      cliffSlateRaw,
      wPos,
      baseNormal,
      this.uStrataAngleRad,
      sdfAO,
      curvature,
      creviceSunShadow,
      false,
    );

    const strata = varying(layered ? attribute('aStrata', 'vec4') : vec4(0.0), 'vStrata');
    const paint = varying(attribute('aPaint', 'vec4'), 'vPaint');
    // Bare rock within reach of the waves: 1 at the foot of a cliff (see `groundMask`).
    const spray = clamp(strata.w.add(2.0), 0.0, 1.0).mul(smoothstep(20.4, 19.0, wPos.y));
    const wall = max(smoothstep(0.92, 0.7, smoothNormal.y), smoothstep(5.0, 2.0, wPos.y));
    const scanDetail = highDetail
      ? smoothstep(75.0, 12.0, camDist).mul(layered ? smoothstep(12.0, 3.0, camDist).mul(0.25).add(0.7) : 0.7)
      : smoothstep(170.0, 260.0, camDist).mul(0.6);
    const overhangMask = smoothstep(-0.05, -0.65, baseNormal.y);
    const cliffShade = mix(float(1.0), float(0.82), overhangMask);
    // Calibrated dry-limestone (0.88-0.95) vs dark/damp (0.55-0.70) modulated by texture micro-roughness
    const cliffRough = clamp(
      (layered ? float(0.9) : geology.roughTarget).add(cliffRoughTex.sub(0.75).mul(0.24)),
      0.52,
      0.96,
    );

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

    let cliffNor: Node<'vec3'> = layered
      ? cliffNorSlate.mul(smoothstep(75.0, 16.0, camDist).mul(-1.1).add(1.2)).add(cliffNorPale.mul(scanDetail.mul(0.32).add(0.1)))
      : mix(cliffNorPale, cliffNorSlate, geology.rockMix).add(geology.strataBump);
    let nearRockGrainContrast: Node<'float'> = float(1.0);
    if (highDetail) {
      // Close-range (< 80 m) crisp limestone 4x micro-normal + dry mineral grain contrast (fades cleanly to 0 before farMaterial!)
      const microNearBoost = smoothstep(82.0, 18.0, camDist);
      const microFade = smoothstep(135.0, 24.0, camDist).mul(mix(float(0.42), float(0.84), microNearBoost));
      const uvXMicro = uvX.mul(4.0);
      const uvYMicro = uvY.mul(4.0);
      const uvZMicro = uvZ.mul(4.0);
      const cliffNorMicro = samplePrecomputedTriplanarNormalOffset(
        textures.cliffPale.nor,
        uvXMicro,
        uvYMicro,
        uvZMicro,
        triWeights,
        cRot,
        sRot,
      );
      cliffNor = cliffNor.add(cliffNorMicro.mul(layered ? microFade.mul(0.45) : microFade));

      // Derive crisp dry limestone mineral grain & hairline fissures directly from cliffNorMicro (0 extra texture fetches!)
      const grainFade = smoothstep(96.0, 20.0, camDist);
      const microGrain = cliffNorMicro.x
        .mul(0.55)
        .add(cliffNorMicro.y.mul(0.75))
        .add(cliffNorMicro.z.mul(0.55));
      nearRockGrainContrast = clamp(
        float(1.0).add(microGrain.mul(0.24).mul(grainFade)),
        0.84,
        1.16,
      );
    }

    const sandUV = wPos.xz.mul(layered ? 1 / SAND_SIZE : 0.085);
    const sandRaw = texture(textures.sand.diff, sandUV).xyz;
    const sandRough = float(0.88);
    const sandHeight = clamp(sandRaw.x.mul(0.5).add(sandRaw.y.mul(0.5)), 0.15, 0.95);
    const sandNorSample = texture(textures.sand.nor, sandUV).xyz.mul(2.0).sub(1.0);
    let sandNor: Node<'vec3'> = vec3(sandNorSample.x, float(0.0), sandNorSample.y);
    let nearSandGrainContrast: Node<'float'> = float(1.0);
    if (highDetail) {
      // Close-range (< 75 m) crisp dual-scale fine mineral sand grain normal + granular micro-albedo contrast
      // Uses hardware-mipmapped rotated sand normal maps -> 100% temporally stable (ZERO sparkling hash glitter!)
      const sandMicroFade = smoothstep(78.0, 8.0, camDist);
      const sandFineFade = smoothstep(42.0, 4.0, camDist);
      const sMicroA = texture(textures.sand.nor, sandUV.mul(4.5)).xyz.mul(2.0).sub(1.0);
      const sandRotUV = vec2(
        sandUV.x.mul(0.7071).sub(sandUV.y.mul(0.7071)),
        sandUV.x.mul(0.7071).add(sandUV.y.mul(0.7071)),
      );
      const sMicroB = texture(textures.sand.nor, sandRotUV.mul(12.5)).xyz.mul(2.0).sub(1.0);
      sandNor = sandNor
        .mul(0.32)
        .add(vec3(sMicroA.x, float(0.0), sMicroA.y).mul(sandMicroFade.mul(0.88)))
        .add(vec3(sMicroB.x, float(0.0), sMicroB.y).mul(sandFineFade.mul(0.82)));

      const grainSignal = sMicroB.x.mul(0.65).add(sMicroB.y.mul(0.55)).add(sMicroA.x.mul(0.45));
      nearSandGrainContrast = clamp(
        float(1.0).add(grainSignal.mul(0.24).mul(sandMicroFade)),
        0.8,
        1.2,
      );
    }

    const grass = layered ? { diff: this.turf!.diff, nor: this.turf!.cover } : textures.grass;
    const grassUV = wPos.xz.mul(layered ? 1 / GRASS_SIZE : 0.11);
    let grassRaw: Node<'vec3'> = texture(grass.diff, grassUV).xyz;
    if (layered) {
      const turned = vec2(grassUV.x.mul(0.59).sub(grassUV.y.mul(0.38)), grassUV.x.mul(0.38).add(grassUV.y.mul(0.59)));
      const pick = smoothstep(0.35, 0.65, valueNoise2D(wPos.xz.mul(0.23).add(vec2(6.6, 3.1))));
      grassRaw = mix(grassRaw, texture(grass.diff, turned).xyz, pick);
    }
    const grassRoughBase = float(0.86);
    const grassHeight = clamp(grassRaw.y.mul(1.25).add(grassRaw.x.mul(0.35)), 0.08, 0.96);
    const grassNorSample = texture(grass.nor, grassUV).xyz.mul(2.0).sub(1.0);
    let grassNor: Node<'vec3'> = vec3(grassNorSample.x, float(0.0), grassNorSample.y);
    let nearGrassGrainContrast: Node<'float'> = float(1.0);
    if (highDetail) {
      // Close-range (< 75 m) crisp turf blade/clump grain with ONLY 1 extra grass.nor tap (0 cost in farMaterial!)
      const grassMicroFade = smoothstep(88.0, 18.0, camDist);
      const grassMicroUV = grassUV.mul(3.4);
      const gMicroNorS = texture(grass.nor, grassMicroUV).xyz.mul(2.0).sub(1.0);
      grassNor = grassNor.add(
        vec3(gMicroNorS.x, float(0.0), gMicroNorS.y).mul(grassMicroFade.mul(0.55)),
      );
      nearGrassGrainContrast = clamp(
        float(1.0).add(gMicroNorS.x.add(gMicroNorS.y).mul(0.16).mul(grassMicroFade)),
        0.86,
        1.14,
      );
    }

    const surface = evaluateCoastalSurfaceBlend(
      grassRaw,
      sandRaw,
      wPos,
      baseNormal.y,
      rockHeight,
      sandHeight,
      grassHeight,
      curvature,
      this.uStrataAngleRad,
      sdfAO,
      // The rock's own relief frays the patches, or they would end in straight lines along the mesh.
      layered ? plantSlope(smoothNormal.y.add(rockHeight.sub(0.5).mul(0.24))) : undefined,
      layered ? float(REAL_SALT_DROP).sub(spray.mul(SPRAY_SALT)) : undefined,
    );
    // What has been planted, or cleared, by hand (see `Paint`). It takes the place of whatever was there.
    const bed = paint.y.mul(paint.w);
    const planted = clamp(paint.x.add(paint.z), 0.0, 1.0).mul(paint.w.oneMinus()).mul(smoothstep(1.2, 2.4, wPos.y)).mul(smoothstep(0.55, 0.72, smoothNormal.y));
    const wGrass = mix(surface.wGrass, float(1.0), planted).mul(paint.w.oneMinus());
    const room = planted.oneMinus();
    // Real maps know where the shore is loose beach; elsewhere low ground is bare rock.
    const wSand = (layered ? surface.wSand.mul(smoothstep(0.3, 0.6, strata.w.add(rockHeight.sub(0.5).mul(0.3)))) : surface.wSand).mul(room).mul(bed.oneMinus()).add(bed.mul(smoothstep(0.62, 0.8, smoothNormal.y)));
    const wRimDirt = surface.wRimDirt.mul(room).mul(bed.oneMinus());
    const wCliff = layered ? max(float(1.0).sub(wGrass).sub(wRimDirt).sub(wSand), 0.0) : max(surface.wCliff.mul(room).add(surface.wGrass.mul(paint.w)), bed).mul(max(bed.oneMinus(), wSand.oneMinus()));
    const rock = layered
      ? layeredRock({
          shown: wCliff,
          normal: baseNormal,
          sunDir: uSunDir,
          close: highDetail ? textures.cliffPale.diffHeight : null,
          look: {
            face: cliffSlateRaw.mul(vec3(0.98, 0.94, 0.87)),
            detail: cliffPaleRaw,
            strata: strata.xyz,
            wPos,
            wall: max(wall, smoothstep(0.02, 0.3, spray)),
            spray,
            camDist,
            detailWeight: scanDetail,
            sunCrevice: creviceSunShadow,
          },
        })
      : null;
    const cliffAlbedo = (rock ? rock.albedo : geology.albedo).mul(cliffShade);
    const grassRough = clamp(grassRoughBase.add(surface.clumpTuft.sub(0.5).mul(0.18)), 0.65, 0.98);

    // Large-scale tonal variation (tens of metres) so 1k textures don't read as tiled wallpaper:
    // rock gets lighter/darker, warmer/cooler bands; meadows get sun-dried yellow and lush dark patches.
    const macroA = valueNoise3D(wPos.mul(0.018));
    const macroB = valueNoise2D(wPos.xz.mul(0.0065).add(vec2(13.0, 7.0)));
    const rockMacro = mix(vec3(0.84, 0.86, 0.9), vec3(1.14, 1.08, 0.98), macroA.mul(0.65).add(macroB.mul(0.35)));
    const grassMacro = mix(
      vec3(0.78, 0.9, 0.82),
      vec3(1.22, 1.12, 0.7),
      smoothstep(0.35, 0.8, macroB.mul(0.6).add(macroA.mul(0.4))),
    );

    // The beach of real maps is grey shingle.
    const stoneScan = texture(textures.cliffPale.diffHeight, wPos.xz.mul(1.45)).xyz;
    const stoneGrain = clamp(dot(stoneScan, vec3(0.299, 0.587, 0.114)).div(0.324), 0.55, 1.35);
    const shingle = layered ? shingleBeach({ shown: wSand, sand: surface.sandAlbedo, grain: stoneGrain, wPos, camDist }) : null;
    let turfAlbedo: Node<'vec3'> = surface.grassAlbedo.mul(grassMacro).mul(nearGrassGrainContrast);
    if (layered) {
      const pasture = max(strata.w, 0.0).mul(smoothstep(18.0, 26.0, wPos.y)).mul(room);
      const planted = plantedGround({
        shown: wGrass,
        xz: wPos.xz,
        pasture,
        paint,
        scan: grassRaw,
        cover: this.turf!.cover,
        sunDir: uSunDir,
        camDist,
      });
      turfAlbedo = planted.albedo;
      grassNor = grassNor.mul(0.5).add(planted.tilt);
    }
    const baseAlbedo = cliffAlbedo
      .mul(rockMacro)
      .mul(nearRockGrainContrast)
      .mul(wCliff)
      .add((shingle ? shingle.albedo : surface.sandAlbedo.mul(nearSandGrainContrast)).mul(wSand))
      .add(surface.rimDirtAlbedo.mul(nearRockGrainContrast).mul(wRimDirt))
      .add(turfAlbedo.mul(wGrass));

    // Rock beside a stream, or behind a fall, is dark and shiny with its water.
    const beside = paint.y.mul(planted.oneMinus()).mul(smoothstep(0.15, 0.75, paint.y.add(rockHeight.sub(0.5).mul(0.9))));
    const baseRough = cliffRough
      .mul(wCliff)
      .add(sandRough.mul(wSand))
      .add(mix(cliffRough, grassRough, 0.45).mul(wRimDirt))
      .add(grassRough.mul(wGrass));

    const baseAO = mix(combinedIndirectAO, float(1.0), wSand.mul(0.7));
    const tidal = applyIntertidalZone(
      baseAlbedo.mul(mix(vec3(1.0), vec3(0.42, 0.43, 0.44), beside)),
      mix(baseRough, float(0.52), beside),
      baseAO,
      wPos,
      wSand,
      baseNormal.y,
      uTime,
      uWindSpeed,
      vec2(baseNormal.x, baseNormal.z),
      uWindDir,
      foamTex,
      swashClockVertex(positionWorld, uTime),
      layered ? 0 : 1,
    );

    // Large-scale sky visibility (caves, arches, gullies) on top of the short-range SDF AO.
    const baked = skyVisibilityVertex(positionWorld, normalWorld);
    // The bake only covers the editable square; the land around it lies in the open.
    const skyVis = layered
      ? mix(baked, float(1.0), step(SDF_HALF_XZ, max(abs(wPos.x), abs(wPos.z))))
      : baked;
    const soaked = soak({
      albedo: tidal.albedo,
      rough: tidal.roughness,
      wPos,
      normal: smoothNormal,
      open: skyVis,
      porous: clamp(wSand.mul(layered ? 0.35 : 0.95).add(wRimDirt.mul(0.8)).add(wGrass.mul(0.7)), 0.0, 1.0),
      holds: clamp(wCliff.add(wRimDirt.mul(0.9)).add(wGrass.mul(0.3)).add(wSand.mul(layered ? 0.12 : 0.6)), 0.0, 1.0),
      camDist,
      near: highDetail,
    });

    // Physical beach normal zoning:
    // - Swash / freshly wet sand: dead smooth (0.03) -> mirror-like sky & cloud reflection!
    // - Intermediate damp sand: subtle tidal micro-grain (0.24, NO desert dunes!)
    // - Upper dry sand: crisp fine sand grain (0.58) + coarser shingle/rock bump strictly at cliff feet!
    const beachNorScale = mix(
      mix(float(0.58), float(0.24), tidal.dampZoneMask),
      float(0.03),
      tidal.swashSmoothMask,
    );
    // Stones stay round even where the swash leaves sand as smooth as a mirror.
    const looseNor = shingle ? sandNor.mul(0.12).add(shingle.normal) : sandNor.mul(beachNorScale);
    const shingleNor = mix(looseNor, cliffNor.mul(0.45), surface.gravelMask.mul(shingle ? 0.0 : 0.72));
    // CRITICAL: wRimDirt uses rocky cliff/turf normal (NEVER sandNor beach-wave ripples on high cliff rims!)
    const rimDirtNor = cliffNor.mul(0.55).add(grassNor.mul(0.45));
    const detailNormal = cliffNor
      .mul(wCliff)
      .add(shingleNor.mul(wSand))
      .add(rimDirtNor.mul(wRimDirt))
      .add(grassNor.mul(wGrass));
    const bumpScale = mix(0.84, 0.52, wGrass);
    let shaped: Node<'vec3'> = baseNormal.add(detailNormal.mul(bumpScale));
    if (rock) shaped = shaped.add(rock.tilt.mul(wCliff));
    // Standing water is level, whatever lies under it.
    shaped = mix(shaped, vec3(0.0, 1.0, 0.0), soaked.pool.mul(0.985)).add(soaked.tilt);
    const worldNormal = normalize(shaped);

    material.colorNode = soaked.albedo;
    material.roughnessNode = soaked.rough;
    material.aoNode = tidal.ao.mul(skyVis);
    material.normalNode = transformNormalToView(worldNormal);

    // Cloud Shadows projected along sunDir directly modulate directional sunlight (1 cheap 2D fetch!)
    const terrainCloudShadowFn = Fn(([shadow]: [Node<'vec3'>]) => {
      const sun = shadow.mul(skyShader.computeCloudShadow(positionWorld));
      return rock ? sun.mul(mix(float(1.0), rock.sun, wCliff)) : sun;
    });
    material.receivedShadowNode =
      terrainCloudShadowFn as unknown as typeof material.receivedShadowNode;
    // What gets the light is the plants, which stand above the ground.
    if (layered) {
      const stands = smoothstep(20.0, 160.0, camDist).mul(1.4).add(0.3).mul(wGrass);
      material.receivedShadowPositionNode = positionWorld.add(uSunDir.mul(stands));
    }

    // Physical Lagarde Specular Occlusion + clearcoat water film on nearMaterial:
    // - Attenuates IBL/Fresnel sky glare inside crevices, overhangs & shadowed cliff faces (eliminates milky wash!)
    // - Preserves mirror-wet beach sand & soaked intertidal rock reflections cleanly (0 cost on farMaterial!)
    const landReflection = highDetail ? landInReflectionVertex(positionWorld) : float(0.0);
    const wetSandSky = float(1.0).sub(landReflection.mul(tidal.wetMirrorMask).mul(0.9));
    const shine = layered ? max(wGrass.mul(-0.82).add(1.0), soaked.pool) : null;
    const mirror = max(tidal.wetMirrorMask, soaked.pool);
    if (material instanceof PlantedMaterial) material.shineNode = shine;
    if (highDetail && material instanceof MeshPhysicalNodeMaterial) {
      const toCamNorm = normalize(cameraPosition.sub(wPos));
      const nDotV = clamp(dot(worldNormal, toCamNorm), 0.0, 1.0);
      const lagardeSpecOcc = clamp(
        pow(nDotV.add(tidal.ao), exp2(tidal.roughness.mul(-16.0).sub(1.0)))
          .sub(1.0)
          .add(tidal.ao),
        0.03,
        1.0,
      );
      material.specularIntensityNode = mix(
        lagardeSpecOcc,
        float(1.0),
        mirror.mul(0.92),
      ).mul(shine ? wetSandSky.mul(shine) : wetSandSky);
      material.clearcoatNode = clamp(
        mirror
          .mul(wetSandSky)
          .add(soaked.film.mul(wCliff).mul(0.42).mul(lagardeSpecOcc))
          // On a beach the cliffs start metres above the water: no film of it there to mirror the sun.
          .add(tidal.tidalWetRock.mul(layered ? smoothstep(2.6, 1.2, wPos.y).mul(0.55) : 0.55).mul(lagardeSpecOcc)),
        0.0,
        1.0,
      );
      material.clearcoatRoughnessNode = mix(mix(float(0.03), float(0.11), tidal.wetDryProgress), float(0.24), soaked.film.mul(mirror.oneMinus()));
    }

    // 3D Projected Subtle Brush Ring (whisper-soft on hover, crisp when clicking/sculpting)
    // + Physical Fresnel Sky/Cloud Mirror on Wet Beach Sand (0 cost on dry cliffs!)
    const cursorAndWetMirrorFn = Fn(([pWorld, nWorld, wetMask]: [Node<'vec3'>, Node<'vec3'>, Node<'float'>]) => {
      const dist = length(pWorld.sub(this.uPickPos));
      const baseThick = clamp(this.uCursorRadius.mul(0.013), 0.16, 0.72);
      const thickness = baseThick.mul(mix(float(0.82), float(1.18), this.uCursorPressed));
      const ring = smoothstep(thickness, 0.0, abs(dist.sub(this.uCursorRadius)));
      const centerDot = smoothstep(thickness.mul(1.15), 0.0, dist).mul(
        mix(float(0.1), float(0.36), this.uCursorPressed),
      );
      const innerTint = smoothstep(this.uCursorRadius, 0.0, dist).mul(
        mix(float(0.006), float(0.042), this.uCursorPressed),
      );
      const ringGain = mix(float(0.17), float(0.76), this.uCursorPressed);
      const active = this.uPickActive.mul(this.uShowCursor);
      const outCol = vec3(0.55, 0.9, 1.0)
        .mul(ring.mul(ringGain).add(centerDot).add(innerTint))
        .mul(active)
        .toVar();

      if (highDetail) {
        // Preserves crisp glassy sky+cloud mirror reflection on wet sand even at low 6:1 environmentIntensity (~0.42)!
        If(wetMask.greaterThan(0.015), () => {
          const viewDir = normalize(pWorld.sub(cameraPosition));
          const nDotV = clamp(dot(nWorld, viewDir.negate()), 0.0, 1.0);
          const fresnel = float(0.025).add(float(0.975).mul(pow(float(1.0).sub(nDotV), 4.5)));
          const reflDir = reflect(viewDir, nWorld);
          const safeRefl = normalize(vec3(reflDir.x, max(reflDir.y, 0.02), reflDir.z));
          const skyMirror = skyShader.computeSkyRadiance(safeRefl, false, false);
          // Where a cliff stands behind the beach the film shows its sunlit rock, not the sky.
          const rockMirror = uBounceLight.mul(1.3);
          outCol.addAssign(
            mix(skyMirror.mul(0.22), rockMirror, landReflection).mul(fresnel).mul(wetMask),
          );
        });
      }

      return outCol;
    });
    // Only the live water sheet gets the extra sky mirror; damp sand just darkens.
    // Plus warm light bounced off sunlit rock and sand into the places the sky can't reach.
    material.emissiveNode = cursorAndWetMirrorFn(positionWorld, worldNormal, max(tidal.swashSmoothMask, soaked.pool)).add(
      tidal.albedo.mul(uBounceLight).mul(float(1.0).sub(skyVis)),
    );

    return material;
  }

  /**
   * Zero-pop per-chunk material LOD (~0.02 ms/frame for 146 chunks):
   * Chunks whose center is > 180 m from camera switch to `farMaterial` (5 fewer WGSL texture reads/pixel).
   * Because `nearMaterial` smoothly fades micro-normal & crevice shadow to 0 by 138 m (and chunk radius <= 38 m),
   * the transition at 180 m (166 m hysteresis) is 100% visually seamless!
   */
  public updateChunkMaterialLOD(camPos: Vector3): void {
    const farDistSq = (180.0 * DETAIL) ** 2;
    const nearDistSq = (166.0 * DETAIL) ** 2;
    const list = this.activeMeshList;
    for (let i = 0; i < list.length; i++) {
      const mesh = list[i];
      const sphere = mesh.geometry.boundingSphere;
      if (!sphere) continue;
      const dx = sphere.center.x - camPos.x;
      const dy = sphere.center.y - camPos.y;
      const dz = sphere.center.z - camPos.z;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (mesh.material === this.material) {
        if (dSq > farDistSq) mesh.material = this.farMaterial;
      } else if (dSq < nearDistSq) {
        mesh.material = this.material;
      }
    }
  }

  /**
   * Dynamic 2-level geometric LOD streaming (0.75 m LOD0 near camera < 112 m, 1.50 m LOD1 mid/far > 134 m):
   * - Never competes with live sculpting (`isSculpting || dirtyCount > 0`)
   * - Upgrades/downgrades at most `maxRebuilds` chunk per frame (1 while flying -> zero hitches!)
   * - Watertight LOD0 skirts guarantee ZERO cracks between 0.75 m and 1.50 m neighbors!
   */
  public updateChunkGeoLOD(
    camPos: Vector3,
    world: KarstSDFWorld,
    params: KarstSDFParams,
    isSculpting: boolean,
    maxRebuilds = 1,
  ): boolean {
    if (isSculpting || this.dirtyCount > 0) return false;
    const upgradeDistSq = 76.0 * 76.0;
    const downgradeDistSq = 96.0 * 96.0;
    const chunkSpan = CHUNK_CELLS_XZ * VOXEL_SIZE;

    let changed = false;
    for (let step = 0; step < maxRebuilds; step++) {
      let bestUpgradeSlot = -1;
      let bestUpgradeDistSq = upgradeDistSq;
      let bestDowngradeSlot = -1;
      let bestDowngradeDistSq = downgradeDistSq;

      for (let slot = 0; slot < this.chunkSlots.length; slot++) {
        const mesh = this.chunkSlots[slot];
        if (!mesh) continue;
        const cz = Math.floor(slot / CHUNK_COUNT_XZ);
        const cx = slot - cz * CHUNK_COUNT_XZ;
        const centerX = -SDF_HALF_XZ + (cx + 0.5) * chunkSpan;
        const centerZ = -SDF_HALF_XZ + (cz + 0.5) * chunkSpan;
        const dx = centerX - camPos.x;
        const dz = centerZ - camPos.z;
        const dSq = dx * dx + dz * dz;

        if (this.chunkGeoLOD[slot] === 1 && dSq < bestUpgradeDistSq) {
          bestUpgradeDistSq = dSq;
          bestUpgradeSlot = slot;
        } else if (this.chunkGeoLOD[slot] === 0 && dSq > bestDowngradeDistSq) {
          bestDowngradeDistSq = dSq;
          bestDowngradeSlot = slot;
        }
      }

      const targetSlot = bestUpgradeSlot >= 0 ? bestUpgradeSlot : bestDowngradeSlot;
      if (targetSlot < 0) break;

      const targetLod: ChunkGeoLOD = bestUpgradeSlot >= 0 ? 0 : 1;
      const cz = Math.floor(targetSlot / CHUNK_COUNT_XZ);
      const cx = targetSlot - cz * CHUNK_COUNT_XZ;
      this.chunkGeoLOD[targetSlot] = targetLod;
      this.rebuildSingleChunk(world, cx, cz, params, false, targetLod);
      changed = true;
    }

    if (changed) {
      this.refreshMeshListAndStats(0);
    }
    return changed;
  }

  public getChunkMeshes(): Mesh[] {
    return this.activeMeshList;
  }

  private refreshMeshListAndStats(buildMs: number): KarstBuildStats {
    const list: Mesh[] = [];
    let totalTriangles = 0;
    for (let i = 0; i < this.chunkSlots.length; i++) {
      const m = this.chunkSlots[i];
      if (!m) continue;
      list.push(m);
      const idx = m.geometry.getIndex();
      if (idx) {
        const activeIdx = m.geometry.drawRange.count < Infinity ? m.geometry.drawRange.count : idx.count;
        totalTriangles += activeIdx / 3;
      }
    }
    this.activeMeshList = list;
    this.lastStats = { activeChunks: list.length, totalTriangles, buildMs };
    return this.lastStats;
  }

  private swapChunkGeometry(slot: number, cx: number, cz: number, geom: BufferGeometry | null): void {
    const prev = this.chunkSlots[slot];
    if (!geom) {
      if (prev) {
        this.group.remove(prev);
        prev.geometry.dispose();
        this.chunkSlots[slot] = null;
      }
      return;
    }

    // Zero-GPUBuffer-churn in-place update: when existing chunk buffers have enough capacity,
    // copy directly into its attributes + setDrawRange -> ZERO dispose/GPUBuffer stalls!
    // Never mark them DynamicDrawUsage: three.js uploads such buffers whole in EVERY frame, edited or not, and each
    // edited chunk would slow the scene down for good. `needsUpdate` uploads them once.
    if (prev) {
      const oldGeo = prev.geometry;
      const oldIdx = oldGeo.getIndex() as BufferAttribute | null;
      const newIdx = geom.getIndex() as BufferAttribute;
      const names = Object.keys(geom.attributes);
      const fits =
        oldIdx &&
        oldIdx.array.length >= newIdx.array.length &&
        names.every((n) => {
          const o = oldGeo.getAttribute(n) as BufferAttribute | undefined;
          return o && o.array.length >= (geom.getAttribute(n) as BufferAttribute).array.length;
        });

      if (fits) {
        const copy = (to: BufferAttribute, from: BufferAttribute): void => {
          to.array.set(from.array);
          to.clearUpdateRanges();
          to.addUpdateRange(0, from.array.length);
          to.needsUpdate = true;
        };
        for (const n of names) {
          copy(oldGeo.getAttribute(n) as BufferAttribute, geom.getAttribute(n) as BufferAttribute);
        }
        copy(oldIdx, newIdx);

        oldGeo.setDrawRange(0, newIdx.count);
        if (geom.boundingBox) oldGeo.boundingBox = geom.boundingBox.clone();
        if (geom.boundingSphere) oldGeo.boundingSphere = geom.boundingSphere.clone();
        geom.dispose();
        return;
      }

      // Capacity grew: allocate with 1.35x headroom so future strokes update in-place without reallocating!
      const padded = new BufferGeometry();
      for (const n of names) {
        const from = geom.getAttribute(n) as BufferAttribute;
        const Kind = from.array.constructor as new (n: number) => Float32Array;
        const arr = new Kind(Math.ceil(from.count * 1.35) * from.itemSize);
        arr.set(from.array);
        padded.setAttribute(n, new BufferAttribute(arr, from.itemSize, from.normalized));
      }
      const iArr = new Uint32Array(Math.ceil(newIdx.count * 1.35));
      iArr.set(newIdx.array);
      padded.setIndex(new BufferAttribute(iArr, 1));
      padded.setDrawRange(0, newIdx.count);
      if (geom.boundingBox) padded.boundingBox = geom.boundingBox.clone();
      if (geom.boundingSphere) padded.boundingSphere = geom.boundingSphere.clone();

      prev.geometry = padded;
      oldGeo.dispose();
      geom.dispose();
      return;
    }

    const mesh = new Mesh(geom, this.material);
    mesh.name = `KarstChunk_${cx}_${cz}`;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.renderOrder = 0;
    this.group.add(mesh);
    this.chunkSlots[slot] = mesh;
  }

  private clearStagedGeometries(): void {
    if (this.stagedCount <= 0) return;
    for (let i = 0; i < this.stagedGeometries.length; i++) {
      const g = this.stagedGeometries[i];
      if (g) g.dispose();
      this.stagedGeometries[i] = undefined;
    }
    this.stagedCount = 0;
  }

  private commitStagedBatch(): boolean {
    if (this.stagedCount <= 0) return false;
    for (let slot = 0; slot < this.stagedGeometries.length; slot++) {
      const staged = this.stagedGeometries[slot];
      if (staged === undefined) continue;
      const cz = Math.floor(slot / CHUNK_COUNT_XZ);
      const cx = slot - cz * CHUNK_COUNT_XZ;
      this.swapChunkGeometry(slot, cx, cz, staged);
      this.stagedGeometries[slot] = undefined;
    }
    this.stagedCount = 0;
    return true;
  }

  private rebuildSingleChunk(
    world: KarstSDFWorld,
    cx: number,
    cz: number,
    params: KarstSDFParams,
    fastDragAO = false,
    lodLevel: ChunkGeoLOD = 1,
  ): void {
    const slot = cz * CHUNK_COUNT_XZ + cx;
    this.chunkGeoLOD[slot] = lodLevel;
    const geom = buildSurfaceNetsChunk(world, cx, cz, params, fastDragAO, lodLevel);
    this.swapChunkGeometry(slot, cx, cz, geom);
  }

  /** Meshes the whole square, pausing every ~100 ms so a progress bar can move. */
  public async rebuildAllChunksInSteps(
    world: KarstSDFWorld,
    params: KarstSDFParams,
    onProgress: (fraction: number) => Promise<void>,
  ): Promise<void> {
    this.beginFullRebuild(params);
    const total = CHUNK_COUNT_XZ * CHUNK_COUNT_XZ;
    const t0 = performance.now();
    let pausedAt = t0;
    const farm = this.threads;
    if (farm) {
      let next = 0;
      let done = 0;
      const lane = async (): Promise<void> => {
        while (next < total) {
          const slot = next++;
          const cz = Math.floor(slot / CHUNK_COUNT_XZ);
          const cx = slot - cz * CHUNK_COUNT_XZ;
          const lod = restLod(world, cx, cz);
          const geometry = await farm.build(world, cx, cz, params, lod);
          this.chunkGeoLOD[slot] = lod;
          this.swapChunkGeometry(slot, cx, cz, geometry);
          done++;
          if (performance.now() - pausedAt > 100) {
            pausedAt = performance.now();
            await onProgress(done / total);
          }
        }
      };
      try {
        await Promise.all(Array.from({ length: farm.capacity }, lane));
        this.refreshMeshListAndStats(performance.now() - t0);
        return;
      } catch (err) {
        this.dropThreads(err);
      }
    }
    for (let slot = 0; slot < total; slot++) {
      const cz = Math.floor(slot / CHUNK_COUNT_XZ);
      const cx = slot - cz * CHUNK_COUNT_XZ;
      this.rebuildSingleChunk(world, cx, cz, params, false, restLod(world, cx, cz));
      if (performance.now() - pausedAt > 100) {
        await onProgress((slot + 1) / total);
        pausedAt = performance.now();
      }
    }
    this.refreshMeshListAndStats(performance.now() - t0);
  }

  private beginFullRebuild(params: KarstSDFParams): void {
    this.uStrataAngleRad.value = params.strataAngleRad;
    this.clearStagedGeometries();
    this.dirtyFlags.fill(0);
    this.forgetFinals();
    this.chunkGeoLOD.fill(1);
    this.dirtyQueue.length = 0;
    this.dirtyCount = 0;
    this.batchAtomic = false;
  }

  public rebuildAllChunks(world: KarstSDFWorld, params: KarstSDFParams): KarstBuildStats {
    const t0 = performance.now();
    this.beginFullRebuild(params);

    for (let cz = 0; cz < CHUNK_COUNT_XZ; cz++) {
      for (let cx = 0; cx < CHUNK_COUNT_XZ; cx++) {
        this.rebuildSingleChunk(world, cx, cz, params, false, restLod(world, cx, cz));
      }
    }

    const stats = this.refreshMeshListAndStats(performance.now() - t0);
    console.info(
      `[KarstSDF] Built ${stats.activeChunks} chunks (${Math.round(stats.totalTriangles).toLocaleString()} tris) in ${stats.buildMs.toFixed(1)} ms`,
    );
    return stats;
  }

  /**
   * Queues all chunks touching dirty bounds in FIFO order (zero neighbor-chunk starvation!).
   * For brush & arch edits (<= 16 chunks), meshes into a double-buffered atomic batch and swaps
   * ALL touched chunks in the same frame so adjacent chunks NEVER split or show blue cracks while dragging!
   */
  public markBoundsDirty(bounds: DirtyBoundsXZ, cursorX?: number, cursorZ?: number): void {
    const chunkSpan = CHUNK_CELLS_XZ * VOXEL_SIZE;
    const minCx = Math.max(0, Math.floor((bounds.minX + SDF_HALF_XZ - VOXEL_SIZE * 1.25) / chunkSpan));
    const maxCx = Math.min(
      CHUNK_COUNT_XZ - 1,
      Math.floor((bounds.maxX + SDF_HALF_XZ + VOXEL_SIZE * 1.25) / chunkSpan),
    );
    const minCz = Math.max(0, Math.floor((bounds.minZ + SDF_HALF_XZ - VOXEL_SIZE * 1.25) / chunkSpan));
    const maxCz = Math.min(
      CHUNK_COUNT_XZ - 1,
      Math.floor((bounds.maxZ + SDF_HALF_XZ + VOXEL_SIZE * 1.25) / chunkSpan),
    );

    this.focusX = cursorX ?? (bounds.minX + bounds.maxX) * 0.5;
    this.focusZ = cursorZ ?? (bounds.minZ + bounds.maxZ) * 0.5;

    const added: number[] = [];
    for (let cz = minCz; cz <= maxCz; cz++) {
      for (let cx = minCx; cx <= maxCx; cx++) {
        const slot = cz * CHUNK_COUNT_XZ + cx;
        this.stamps[slot]++;
        if (this.dirtyFlags[slot] === 0) {
          this.dirtyFlags[slot] = 1;
          this.dirtyCount++;
          added.push(slot);
        }
      }
    }

    // Order newly added slots closest-first, then append FIFO so earlier outer chunks NEVER starve
    added.sort((a, b) => {
      const az = Math.floor(a / CHUNK_COUNT_XZ);
      const ax = a - az * CHUNK_COUNT_XZ;
      const bz = Math.floor(b / CHUNK_COUNT_XZ);
      const bx = b - bz * CHUNK_COUNT_XZ;
      const adx = -SDF_HALF_XZ + (ax + 0.5) * chunkSpan - this.focusX;
      const adz = -SDF_HALF_XZ + (az + 0.5) * chunkSpan - this.focusZ;
      const bdx = -SDF_HALF_XZ + (bx + 0.5) * chunkSpan - this.focusX;
      const bdz = -SDF_HALF_XZ + (bz + 0.5) * chunkSpan - this.focusZ;
      return adx * adx + adz * adz - (bdx * bdx + bdz * bdz);
    });
    for (let i = 0; i < added.length; i++) {
      this.dirtyQueue.push(added[i]);
    }

    if (this.dirtyCount <= 16) {
      this.batchAtomic = true;
    } else if (this.batchAtomic) {
      // Flush any small staged batch if a large multi-chunk operation starts
      this.commitStagedBatch();
      this.batchAtomic = false;
    }
  }

  public queueAllChunks(focusX = 0, focusZ = 0): void {
    this.clearStagedGeometries();
    this.batchAtomic = false;
    this.focusX = focusX;
    this.focusZ = focusZ;
    this.dirtyFlags.fill(1);
    this.forgetFinals();
    this.dirtyQueue.length = 0;

    const chunkSpan = CHUNK_CELLS_XZ * VOXEL_SIZE;
    const total = CHUNK_COUNT_XZ * CHUNK_COUNT_XZ;
    for (let slot = 0; slot < total; slot++) {
      this.dirtyQueue.push(slot);
    }
    this.dirtyQueue.sort((a, b) => {
      const az = Math.floor(a / CHUNK_COUNT_XZ);
      const ax = a - az * CHUNK_COUNT_XZ;
      const bz = Math.floor(b / CHUNK_COUNT_XZ);
      const bx = b - bz * CHUNK_COUNT_XZ;
      const adx = -SDF_HALF_XZ + (ax + 0.5) * chunkSpan - this.focusX;
      const adz = -SDF_HALF_XZ + (az + 0.5) * chunkSpan - this.focusZ;
      const bdx = -SDF_HALF_XZ + (bx + 0.5) * chunkSpan - this.focusX;
      const bdz = -SDF_HALF_XZ + (bz + 0.5) * chunkSpan - this.focusZ;
      return adx * adx + adz * adz - (bdx * bdx + bdz * bdz);
    });
    this.dirtyCount = total;
  }

  public hasPendingChunks(): boolean {
    return this.dirtyCount > 0;
  }

  /**
   * Processes queued dirty chunks in FIFO order within a frame time budget (`maxMs`).
   * In atomic batch mode (brush & arch edits), stages geometries off-screen and swaps ALL
   * touched chunks simultaneously when the batch finishes -> ZERO chunk-border cracks while dragging!
   * Returns true only when visible scene geometry actually changed.
   */
  public processDirtyQueue(
    world: KarstSDFWorld,
    params: KarstSDFParams,
    maxChunks = 4,
    maxMs = 9.5,
    fastDragAO = false,
  ): boolean {
    if (this.dirtyCount <= 0) return false;
    this.uStrataAngleRad.value = params.strataAngleRad;
    const t0 = performance.now();
    let rebuilt = 0;
    let visibleChanged = false;

    while (
      rebuilt < maxChunks &&
      this.dirtyQueue.length > 0 &&
      (rebuilt === 0 || performance.now() - t0 < maxMs)
    ) {
      const slot = this.dirtyQueue.shift()!;
      if (this.dirtyFlags[slot] === 0) continue;
      this.dirtyFlags[slot] = 0;
      this.dirtyCount--;

      const cz = Math.floor(slot / CHUNK_COUNT_XZ);
      const cx = slot - cz * CHUNK_COUNT_XZ;
      // Quick and coarse first; the chunk settles at its own detail later, on another thread if there is one.
      const quick = fastDragAO || this.threads !== null;
      const lod = quick ? 1 : restLod(world, cx, cz);
      if (quick && this.finalFlags[slot] === 0) {
        this.finalFlags[slot] = 1;
        this.finalQueue.push(slot);
      }

      if (this.batchAtomic) {
        const prevStaged = this.stagedGeometries[slot];
        if (prevStaged) prevStaged.dispose();
        else if (prevStaged === undefined) this.stagedCount++;
        this.chunkGeoLOD[slot] = lod;
        this.stagedGeometries[slot] = buildSurfaceNetsChunk(world, cx, cz, params, quick, lod);
      } else {
        this.rebuildSingleChunk(world, cx, cz, params, quick, lod);
        visibleChanged = true;
      }
      rebuilt++;
    }

    if (this.batchAtomic && this.dirtyCount === 0) {
      if (this.commitStagedBatch()) {
        visibleChanged = true;
      }
      this.batchAtomic = false;
    }

    if (visibleChanged) {
      this.refreshMeshListAndStats(performance.now() - t0);
      return true;
    }
    return false;
  }

  /** The brush was lifted: its chunks need their detailed mesh. With threads they already wait for it. */
  public finishStroke(bounds: DirtyBoundsXZ): void {
    if (!this.threads) this.markBoundsDirty(bounds);
  }

  /** Some chunk still shows its quick mesh. */
  public isSettling(): boolean {
    return this.finalQueue.length > 0 || this.underWay > 0 || this.finished.length > 0;
  }

  /**
   * Once per frame while nobody sculpts: puts the detailed meshes that are ready in place and asks for more.
   * Returns the area that changed, if any.
   */
  public settle(world: KarstSDFWorld, params: KarstSDFParams, maxMs = 3.0): DirtyBoundsXZ | null {
    if (!this.isSettling()) return null;
    const farm = this.threads;
    const t0 = performance.now();
    const chunkSpan = CHUNK_CELLS_XZ * VOXEL_SIZE;
    let area: DirtyBoundsXZ | null = null;
    while (this.finished.length > 0 && (!area || performance.now() - t0 < maxMs)) {
      const { slot, stamp, lod, geometry } = this.finished.shift()!;
      if (stamp !== this.stamps[slot]) {
        geometry?.dispose();
        continue;
      }
      const cz = Math.floor(slot / CHUNK_COUNT_XZ);
      const cx = slot - cz * CHUNK_COUNT_XZ;
      this.chunkGeoLOD[slot] = lod;
      this.swapChunkGeometry(slot, cx, cz, geometry);
      const x = -SDF_HALF_XZ + cx * chunkSpan;
      const z = -SDF_HALF_XZ + cz * chunkSpan;
      area ??= { minX: x, maxX: x + chunkSpan, minZ: z, maxZ: z + chunkSpan };
      area.minX = Math.min(area.minX, x);
      area.maxX = Math.max(area.maxX, x + chunkSpan);
      area.minZ = Math.min(area.minZ, z);
      area.maxZ = Math.max(area.maxZ, z + chunkSpan);
    }
    while (farm && this.underWay < farm.capacity && this.finalQueue.length > 0) {
      const slot = this.finalQueue.shift()!;
      if (this.finalFlags[slot] === 0) continue;
      this.finalFlags[slot] = 0;
      const cz = Math.floor(slot / CHUNK_COUNT_XZ);
      const cx = slot - cz * CHUNK_COUNT_XZ;
      const lod = restLod(world, cx, cz);
      const stamp = this.stamps[slot];
      this.underWay++;
      farm
        .build(world, cx, cz, params, lod)
        .then((geometry) => this.finished.push({ slot, stamp, lod, geometry }))
        .catch((err: unknown) => {
          this.finalQueue.push(slot);
          this.finalFlags[slot] = 1;
          this.dropThreads(err);
        })
        .finally(() => this.underWay--);
    }
    if (area) this.refreshMeshListAndStats(performance.now() - t0);
    return area;
  }

  /** From here on the main thread makes the detailed meshes, starting with the ones that were still waiting. */
  private dropThreads(err: unknown): void {
    if (this.farm) console.warn('[TerrenoWeb] Falló un hilo de mallado; sigue el principal.', err);
    this.farm = null;
    const chunkSpan = CHUNK_CELLS_XZ * VOXEL_SIZE;
    for (const slot of this.finalQueue.splice(0)) {
      if (this.finalFlags[slot] === 0) continue;
      this.finalFlags[slot] = 0;
      const x = -SDF_HALF_XZ + ((slot % CHUNK_COUNT_XZ) + 0.5) * chunkSpan;
      const z = -SDF_HALF_XZ + (Math.floor(slot / CHUNK_COUNT_XZ) + 0.5) * chunkSpan;
      this.markBoundsDirty({ minX: x, maxX: x, minZ: z, maxZ: z });
    }
  }

  private forgetFinals(): void {
    for (let i = 0; i < this.stamps.length; i++) this.stamps[i]++;
    this.finalFlags.fill(0);
    this.finalQueue.length = 0;
  }

  public rebuildChunksInBounds(
    world: KarstSDFWorld,
    bounds: DirtyBoundsXZ,
    params: KarstSDFParams,
  ): void {
    this.markBoundsDirty(bounds);
    this.processDirtyQueue(world, params, CHUNK_COUNT_XZ * CHUNK_COUNT_XZ, 1000);
  }

  /**
   * Builds two synchronized 512x512 heightfields in ~3-4 ms:
   * 1) `waterline`: smooth depth + surf collar for HorizonWater, with BFS connected-component masking
   *    that keeps open ocean + small inland pools (>= 12 m² & >= 0.16 m deep) and closes ONLY minuscule puddles.
   * 2) `ground`: TRUE unmodified 3D SDF terrain surface height for CliffRocksGPU & rockMaterial
   *    so boulders, stones & cobbles ALWAYS sit embedded in real ground and NEVER float over dry hollows!
   *
   * `area`: all that has changed since the last call. Leave it out when anything may have.
   */
  public buildWaterlineAndGroundHeightmaps(
    world: KarstSDFWorld,
    gridSize: number,
    worldSize: number,
    halfWorld: number,
    notchDepth: number,
    area: DirtyBoundsXZ | null = null,
  ): { waterline: Float32Array; ground: Float32Array } {
    const W = WATERLINE_COARSE;
    const cStep = worldSize / (W - 1);
    const cellAreaM2 = cStep * cStep;

    // Evaluating all of it takes several frames' worth of time: after an edit, only what lies in or beside it.
    const part = area !== null && this.rawNotchDepth === notchDepth;
    const cell = (v: number): number => Math.max(0, Math.min(W - 1, Math.round((v + halfWorld) / cStep)));
    const x0 = part ? cell(area.minX - 10.0) : 0;
    const x1 = part ? cell(area.maxX + 10.0) : W - 1;
    const z0 = part ? cell(area.minZ - 10.0) : 0;
    const z1 = part ? cell(area.maxZ + 10.0) : W - 1;
    this.rawNotchDepth = notchDepth;
    for (let iz = z0; iz <= z1; iz++) {
      const z = -halfWorld + iz * cStep;
      const row = iz * W;
      const absZ = Math.abs(z);
      for (let ix = x0; ix <= x1; ix++) {
        const x = -halfWorld + ix * cStep;
        if (absZ > SDF_HALF_XZ + 4.0 || Math.abs(x) > SDF_HALF_XZ + 4.0) {
          const h = world.land ? world.land.height(x, z) : -20.0;
          this.rawWaterline[row + ix] = h;
          this.coarseGround[row + ix] = h;
        } else {
          this.rawWaterline[row + ix] = world.evalSmoothWaterlineHeight(x, z, notchDepth);
          this.coarseGround[row + ix] = world.evalTrueGroundHeight(x, z, notchDepth);
        }
      }
    }
    this.coarseWaterline.set(this.rawWaterline);

    // 2D BFS connected-component water filter on `coarseWaterline` ONLY (NEVER modifies `coarseGround`!):
    // - Open ocean (connected to map edges): always kept
    // - Small inland pools / rock pools (>= 12 m² & >= 0.16 m deep): KEPT as real water!
    // - Minuscule disconnected puddles (< 12 m² or shallow < 0.16 m smudges): masked out of HorizonWater
    const totalCoarse = W * W;
    const visited = this.bfsVisited;
    const queue = this.bfsQueue;
    visited.fill(0);
    let head = 0;
    let tail = 0;

    for (let i = 0; i < W; i++) {
      const top = i;
      const bot = (W - 1) * W + i;
      const left = i * W;
      const right = i * W + (W - 1);
      if (this.coarseWaterline[top] < 0.0 && !visited[top]) {
        visited[top] = 1;
        queue[tail++] = top;
      }
      if (this.coarseWaterline[bot] < 0.0 && !visited[bot]) {
        visited[bot] = 1;
        queue[tail++] = bot;
      }
      if (this.coarseWaterline[left] < 0.0 && !visited[left]) {
        visited[left] = 1;
        queue[tail++] = left;
      }
      if (this.coarseWaterline[right] < 0.0 && !visited[right]) {
        visited[right] = 1;
        queue[tail++] = right;
      }
    }

    while (head < tail) {
      const idx = queue[head++];
      const iz = (idx / W) | 0;
      const ix = idx - iz * W;
      if (ix > 0) {
        const n = idx - 1;
        if (!visited[n] && this.coarseWaterline[n] < 0.0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (ix < W - 1) {
        const n = idx + 1;
        if (!visited[n] && this.coarseWaterline[n] < 0.0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (iz > 0) {
        const n = idx - W;
        if (!visited[n] && this.coarseWaterline[n] < 0.0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (iz < W - 1) {
        const n = idx + W;
        if (!visited[n] && this.coarseWaterline[n] < 0.0) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
    }

    // Measure each remaining disconnected inland water body by area & depth:
    // keep small pools (>= 12 m² & >= 0.16 m deep), close ONLY minuscule micro-puddles!
    for (let i = 0; i < totalCoarse; i++) {
      if (visited[i] || this.coarseWaterline[i] >= 0.0) continue;
      let cHead = 0;
      let cTail = 0;
      let maxDepth = 0.0;
      visited[i] = 2; // 2 = inland disconnected pool
      queue[cTail++] = i;

      while (cHead < cTail) {
        const idx = queue[cHead++];
        const dHere = -this.coarseWaterline[idx];
        if (dHere > maxDepth) maxDepth = dHere;
        const iz = (idx / W) | 0;
        const ix = idx - iz * W;
        if (ix > 0) {
          const n = idx - 1;
          if (!visited[n] && this.coarseWaterline[n] < 0.0) {
            visited[n] = 2;
            queue[cTail++] = n;
          }
        }
        if (ix < W - 1) {
          const n = idx + 1;
          if (!visited[n] && this.coarseWaterline[n] < 0.0) {
            visited[n] = 2;
            queue[cTail++] = n;
          }
        }
        if (iz > 0) {
          const n = idx - W;
          if (!visited[n] && this.coarseWaterline[n] < 0.0) {
            visited[n] = 2;
            queue[cTail++] = n;
          }
        }
        if (iz < W - 1) {
          const n = idx + W;
          if (!visited[n] && this.coarseWaterline[n] < 0.0) {
            visited[n] = 2;
            queue[cTail++] = n;
          }
        }
      }

      const areaM2 = cTail * cellAreaM2;
      if (areaM2 < MIN_INLAND_POOL_AREA_M2 || maxDepth < MIN_INLAND_POOL_DEPTH_M) {
        for (let k = 0; k < cTail; k++) {
          // Raise masked-out minuscule inland puddles to +1.5 m so HorizonWater hides ONLY them cleanly!
          this.coarseWaterline[queue[k]] = 1.5;
        }
      }
    }

    // NOTE: Removed aggressive `wetNeighbors <= 1` shore-finger pruning so narrow rocky coves & tidal gorges
    // fill cleanly with water all the way to their natural curved shoreline (ZERO straight diagonal cutoffs!).

    if (!this.waterlineOut || this.waterlineOut.length !== gridSize * gridSize) {
      this.waterlineOut = new Float32Array(gridSize * gridSize);
    }
    if (!this.groundOut || this.groundOut.length !== gridSize * gridSize) {
      this.groundOut = new Float32Array(gridSize * gridSize);
    }
    const wOut = this.waterlineOut;
    const gOut = this.groundOut;
    const scale = (W - 1) / (gridSize - 1);
    for (let iz = 0; iz < gridSize; iz++) {
      const fv = iz * scale;
      const z0 = Math.min(Math.floor(fv), W - 2);
      const fz = fv - z0;
      const r0 = z0 * W;
      const r1 = (z0 + 1) * W;
      const outRow = iz * gridSize;
      for (let ix = 0; ix < gridSize; ix++) {
        const fu = ix * scale;
        const x0 = Math.min(Math.floor(fu), W - 2);
        const fx = fu - x0;

        const w00 = this.coarseWaterline[r0 + x0];
        const w10 = this.coarseWaterline[r0 + x0 + 1];
        const w01 = this.coarseWaterline[r1 + x0];
        const w11 = this.coarseWaterline[r1 + x0 + 1];
        const wa = w00 + (w10 - w00) * fx;
        const wb = w01 + (w11 - w01) * fx;
        wOut[outRow + ix] = wa + (wb - wa) * fz;

        const g00 = this.coarseGround[r0 + x0];
        const g10 = this.coarseGround[r0 + x0 + 1];
        const g01 = this.coarseGround[r1 + x0];
        const g11 = this.coarseGround[r1 + x0 + 1];
        const ga = g00 + (g10 - g00) * fx;
        const gb = g01 + (g11 - g01) * fx;
        gOut[outRow + ix] = ga + (gb - ga) * fz;
      }
    }
    return { waterline: wOut, ground: gOut };
  }

  /**
   * Ultra-fast partial waterline update (~0.1-0.25 ms!) restricted STRICTLY to DirtyBoundsXZ while dragging:
   * - Updates only the coarse cells touched by the brush (+8 m surf pad) — ~400 cells instead of 147,456!
   * - Skips global BFS and ground/rock rebuilds until pointerup!
   */
  public updateWaterlineRegionInBounds(
    world: KarstSDFWorld,
    bounds: DirtyBoundsXZ,
    gridSize: number,
    worldSize: number,
    halfWorld: number,
    notchDepth: number,
  ): { waterline: Float32Array; minRow?: number; maxRow?: number } {
    if (!this.waterlineOut || this.waterlineOut.length !== gridSize * gridSize) {
      return {
        waterline: this.buildWaterlineAndGroundHeightmaps(world, gridSize, worldSize, halfWorld, notchDepth).waterline,
      };
    }

    const W = WATERLINE_COARSE;
    const cStep = worldSize / (W - 1);
    const invCStep = (W - 1) / worldSize;
    const pad = 8.5;

    const minCx = Math.max(0, Math.floor((bounds.minX - pad + halfWorld) * invCStep));
    const maxCx = Math.min(W - 1, Math.ceil((bounds.maxX + pad + halfWorld) * invCStep));
    const minCz = Math.max(0, Math.floor((bounds.minZ - pad + halfWorld) * invCStep));
    const maxCz = Math.min(W - 1, Math.ceil((bounds.maxZ + pad + halfWorld) * invCStep));
    let outMinIz: number | undefined;
    let outMaxIz: number | undefined;

    if (minCx <= maxCx && minCz <= maxCz) {
      for (let iz = minCz; iz <= maxCz; iz++) {
        const z = -halfWorld + iz * cStep;
        const row = iz * W;
        const absZ = Math.abs(z);
        for (let ix = minCx; ix <= maxCx; ix++) {
          const x = -halfWorld + ix * cStep;
          if (absZ > SDF_HALF_XZ + 4.0 || Math.abs(x) > SDF_HALF_XZ + 4.0) {
            this.coarseWaterline[row + ix] = world.land ? world.land.height(x, z) : -20.0;
          } else {
            this.coarseWaterline[row + ix] = world.evalSmoothWaterlineHeight(x, z, notchDepth);
          }
        }
      }

      const wOut = this.waterlineOut;
      const scale = (W - 1) / (gridSize - 1);
      const invScale = (gridSize - 1) / (W - 1);
      const outMinIx = Math.max(0, Math.floor(minCx * invScale) - 1);
      const outMaxIx = Math.min(gridSize - 1, Math.ceil(maxCx * invScale) + 1);
      outMinIz = Math.max(0, Math.floor(minCz * invScale) - 1);
      outMaxIz = Math.min(gridSize - 1, Math.ceil(maxCz * invScale) + 1);

      for (let iz = outMinIz; iz <= outMaxIz; iz++) {
        const fv = iz * scale;
        const z0 = Math.min(Math.floor(fv), W - 2);
        const fz = fv - z0;
        const r0 = z0 * W;
        const r1 = (z0 + 1) * W;
        const outRow = iz * gridSize;
        for (let ix = outMinIx; ix <= outMaxIx; ix++) {
          const fu = ix * scale;
          const x0 = Math.min(Math.floor(fu), W - 2);
          const fx = fu - x0;

          const w00 = this.coarseWaterline[r0 + x0];
          const w10 = this.coarseWaterline[r0 + x0 + 1];
          const w01 = this.coarseWaterline[r1 + x0];
          const w11 = this.coarseWaterline[r1 + x0 + 1];
          const wa = w00 + (w10 - w00) * fx;
          const wb = w01 + (w11 - w01) * fx;
          wOut[outRow + ix] = wa + (wb - wa) * fz;
        }
      }
    }

    return { waterline: this.waterlineOut, minRow: outMinIz, maxRow: outMaxIz };
  }

  public setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  public dispose(): void {
    this.farm?.dispose();
    this.clearStagedGeometries();
    for (let i = 0; i < this.chunkSlots.length; i++) {
      const m = this.chunkSlots[i];
      if (m) {
        this.group.remove(m);
        m.geometry.dispose();
        this.chunkSlots[i] = null;
      }
    }
    this.activeMeshList = [];
    for (const m of [this.karstMaterials, this.layeredMaterials]) {
      m?.near.dispose();
      m?.far.dispose();
    }
  }
}
