import { Vector3 } from 'three';
import {
  abs,
  clamp,
  cos,
  dot,
  float,
  floor,
  Fn,
  fract,
  If,
  instanceIndex,
  int,
  length,
  Loop,
  max,
  min,
  mix,
  pow,
  select,
  sin,
  smoothstep,
  storage,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type ComputeNode from 'three/src/nodes/gpgpu/ComputeNode.js';
import { StorageBufferAttribute, WebGPURenderer } from 'three/webgpu';
import type { TerrainBrushState } from '../core/state.js';
import { BRUSH_TOOL_LABELS } from '../core/state.js';

export const TERRAIN_GRID = 512;
export const TERRAIN_CELL_COUNT = TERRAIN_GRID * TERRAIN_GRID;
export const TERRAIN_WORLD_SIZE = 920;
export const TERRAIN_HALF_WORLD = TERRAIN_WORLD_SIZE * 0.5;
export const TERRAIN_CELL_SIZE = TERRAIN_WORLD_SIZE / (TERRAIN_GRID - 1);
export const TERRAIN_MIN_Y = -30;
export const TERRAIN_MAX_Y = 140;

// GPU value & ridged noise helpers used by terrain preset & strata brush compute shaders
const hash21 = Fn(([p]: [Node<'vec2'>]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

const noise2D = Fn(([p]: [Node<'vec2'>]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  return mix(
    mix(hash21(i), hash21(i.add(vec2(1.0, 0.0))), u.x),
    mix(hash21(i.add(vec2(0.0, 1.0))), hash21(i.add(vec2(1.0, 1.0))), u.x),
    u.y,
  );
});

const ridgedFbm4 = Fn(([pStart]: [Node<'vec2'>]) => {
  const sum = float(0.0).toVar();
  const amp = float(0.55).toVar();
  const weight = float(1.0).toVar();
  const p = vec2(pStart.x, pStart.y).toVar();

  Loop({ start: 0, end: 4, type: 'int' }, () => {
    const n = float(1.0).sub(abs(noise2D(p).mul(2.0).sub(1.0)));
    const ridge = n.mul(n).mul(weight);
    weight.assign(clamp(ridge.mul(1.8), 0.15, 1.0));
    sum.addAssign(ridge.mul(amp));

    const nx = p.x.mul(1.68).sub(p.y.mul(1.18)).add(7.13);
    const ny = p.x.mul(1.18).add(p.y.mul(1.68)).add(3.71);
    p.assign(vec2(nx, ny));
    amp.mulAssign(0.48);
  });

  return sum;
});

const fbm4 = Fn(([pStart]: [Node<'vec2'>]) => {
  const sum = float(0.0).toVar();
  const amp = float(0.5).toVar();
  const p = vec2(pStart.x, pStart.y).toVar();

  Loop({ start: 0, end: 4, type: 'int' }, () => {
    sum.addAssign(amp.mul(noise2D(p)));
    const nx = p.x.mul(1.63).sub(p.y.mul(1.22)).add(11.3);
    const ny = p.x.mul(1.22).add(p.y.mul(1.63)).add(5.7);
    p.assign(vec2(nx, ny));
    amp.mulAssign(0.5);
  });

  return sum;
});

const TOOL_INDEX_MAP: Record<string, number> = {
  strata: 0,
  carve: 1,
  erode: 2,
  flatten: 3,
  smooth: 4,
};

export class TerrainGPU {
  public readonly heightMainAttr: StorageBufferAttribute;
  public readonly heightTempAttr: StorageBufferAttribute;
  public readonly groundHeightAttr: StorageBufferAttribute;
  public readonly pickResultAttr: StorageBufferAttribute;
  public readonly strokeTargetAttr: StorageBufferAttribute;

  public readonly uCursorRadius = uniform(24.0);
  private readonly uUseGroundHeight = uniform(0.0);

  private readonly uBrushRadius = uniform(24.0);
  private readonly uBrushStrength = uniform(0.85);
  private readonly uBrushMode = uniform(0);
  private readonly uBrushDeltaTime = uniform(0.016);
  private readonly uStrataAngleRad = uniform((32 * Math.PI) / 180);
  private readonly uStrataDip = uniform(1.25);

  private readonly uRayOrigin = uniform(new Vector3(0, 50, 100));
  private readonly uRayDir = uniform(new Vector3(0, 0, -1));
  private readonly uPointerInside = uniform(0.0);

  private readonly heightMainRO;
  private readonly groundHeightRO;
  public readonly pickResultRO;

  private readonly initCalaAsturianaCompute: ComputeNode;
  private readonly initFlatPlaneCompute: ComputeNode;
  private readonly captureStrokeTargetCompute: ComputeNode;
  private readonly brushCompute: ComputeNode;
  private readonly globalErodeCompute: ComputeNode;
  private readonly smoothPassCompute: ComputeNode;
  private readonly copyTempToMainCompute: ComputeNode;
  private readonly rayPickCompute: ComputeNode;

  public readonly sampleHeightAtWorldXZ: (worldXZ: Node<'vec2'>) => Node<'float'>;
  public readonly sampleGroundHeightAtWorldXZ: (worldXZ: Node<'vec2'>) => Node<'float'>;
  public readonly sampleHeightCell: (ix: Node<'int'>, iz: Node<'int'>) => Node<'float'>;

  constructor() {
    this.heightMainAttr = new StorageBufferAttribute(TERRAIN_CELL_COUNT, 1);
    this.heightTempAttr = new StorageBufferAttribute(TERRAIN_CELL_COUNT, 1);
    this.groundHeightAttr = new StorageBufferAttribute(TERRAIN_CELL_COUNT, 1);
    this.pickResultAttr = new StorageBufferAttribute(1, 4);
    this.strokeTargetAttr = new StorageBufferAttribute(1, 1);

    const heightMainRW = storage(this.heightMainAttr, 'float', TERRAIN_CELL_COUNT);
    const heightMainRO = storage(this.heightMainAttr, 'float', TERRAIN_CELL_COUNT).toReadOnly();
    const groundHeightRO = storage(this.groundHeightAttr, 'float', TERRAIN_CELL_COUNT).toReadOnly();
    const heightTempRW = storage(this.heightTempAttr, 'float', TERRAIN_CELL_COUNT);
    const heightTempRO = storage(this.heightTempAttr, 'float', TERRAIN_CELL_COUNT).toReadOnly();
    const pickResultRW = storage(this.pickResultAttr, 'vec4', 1);
    const pickResultRO = storage(this.pickResultAttr, 'vec4', 1).toReadOnly();
    const strokeTargetRW = storage(this.strokeTargetAttr, 'float', 1);
    const strokeTargetRO = storage(this.strokeTargetAttr, 'float', 1).toReadOnly();

    this.heightMainRO = heightMainRO;
    this.groundHeightRO = groundHeightRO;
    this.pickResultRO = pickResultRO;

    const sampleCell = Fn(([ixIn, izIn]: [Node<'int'>, Node<'int'>]) => {
      const ix = int(clamp(float(ixIn), 0.0, float(TERRAIN_GRID - 1)));
      const iz = int(clamp(float(izIn), 0.0, float(TERRAIN_GRID - 1)));
      return this.heightMainRO.element(iz.mul(TERRAIN_GRID).add(ix));
    });
    this.sampleHeightCell = sampleCell;

    /**
     * Bilinear GPU heightmap sampler in world XZ coordinates (m).
     * Smoothly transitions to -22 m seafloor outside the 320x320 m editable block.
     */
    const sampleHeightFn = Fn(([worldXZ]: [Node<'vec2'>]) => {
      const u = worldXZ.x
        .add(TERRAIN_HALF_WORLD)
        .div(TERRAIN_WORLD_SIZE)
        .mul(float(TERRAIN_GRID - 1));
      const v = worldXZ.y
        .add(TERRAIN_HALF_WORLD)
        .div(TERRAIN_WORLD_SIZE)
        .mul(float(TERRAIN_GRID - 1));

      const uf = clamp(u, 0.0, float(TERRAIN_GRID - 1.001));
      const vf = clamp(v, 0.0, float(TERRAIN_GRID - 1.001));

      const x0f = floor(uf);
      const z0f = floor(vf);
      const x0 = int(x0f);
      const z0 = int(z0f);
      const x1 = int(min(x0f.add(1.0), float(TERRAIN_GRID - 1)));
      const z1 = int(min(z0f.add(1.0), float(TERRAIN_GRID - 1)));

      const fx = uf.sub(x0f);
      const fz = vf.sub(z0f);

      const h00 = this.heightMainRO.element(z0.mul(TERRAIN_GRID).add(x0));
      const h10 = this.heightMainRO.element(z0.mul(TERRAIN_GRID).add(x1));
      const h01 = this.heightMainRO.element(z1.mul(TERRAIN_GRID).add(x0));
      const h11 = this.heightMainRO.element(z1.mul(TERRAIN_GRID).add(x1));

      const h = mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);

      const edgeDist = max(abs(worldXZ.x), abs(worldXZ.y));
      const insideFade = smoothstep(TERRAIN_HALF_WORLD - 2.0, TERRAIN_HALF_WORLD - 28.0, edgeDist);
      return mix(float(-22.0), h, insideFade);
    });
    this.sampleHeightAtWorldXZ = sampleHeightFn;

    /**
     * Bilinear GPU true-ground surface height sampler for 3D rocks & cobbles:
     * In SDF mode reads groundHeightAttr (TRUE SDF elevation, never polluted by water puddle-masking
     * or ocean surf-collar ramps -> 0% floating rocks!). In legacy heightmap mode falls back to heightMainRO.
     */
    const sampleGroundHeightFn = Fn(([worldXZ]: [Node<'vec2'>]) => {
      const u = worldXZ.x
        .add(TERRAIN_HALF_WORLD)
        .div(TERRAIN_WORLD_SIZE)
        .mul(float(TERRAIN_GRID - 1));
      const v = worldXZ.y
        .add(TERRAIN_HALF_WORLD)
        .div(TERRAIN_WORLD_SIZE)
        .mul(float(TERRAIN_GRID - 1));

      const uf = clamp(u, 0.0, float(TERRAIN_GRID - 1.001));
      const vf = clamp(v, 0.0, float(TERRAIN_GRID - 1.001));

      const x0f = floor(uf);
      const z0f = floor(vf);
      const x0 = int(x0f);
      const z0 = int(z0f);
      const x1 = int(min(x0f.add(1.0), float(TERRAIN_GRID - 1)));
      const z1 = int(min(z0f.add(1.0), float(TERRAIN_GRID - 1)));

      const fx = uf.sub(x0f);
      const fz = vf.sub(z0f);

      const i00 = z0.mul(TERRAIN_GRID).add(x0);
      const i10 = z0.mul(TERRAIN_GRID).add(x1);
      const i01 = z1.mul(TERRAIN_GRID).add(x0);
      const i11 = z1.mul(TERRAIN_GRID).add(x1);

      const h = float(-22.0).toVar();
      If(this.uUseGroundHeight.greaterThan(0.5), () => {
        const g00 = this.groundHeightRO.element(i00);
        const g10 = this.groundHeightRO.element(i10);
        const g01 = this.groundHeightRO.element(i01);
        const g11 = this.groundHeightRO.element(i11);
        h.assign(mix(mix(g00, g10, fx), mix(g01, g11, fx), fz));
      }).Else(() => {
        const m00 = this.heightMainRO.element(i00);
        const m10 = this.heightMainRO.element(i10);
        const m01 = this.heightMainRO.element(i01);
        const m11 = this.heightMainRO.element(i11);
        h.assign(mix(mix(m00, m10, fx), mix(m01, m11, fx), fz));
      });

      const edgeDist = max(abs(worldXZ.x), abs(worldXZ.y));
      const insideFade = smoothstep(TERRAIN_HALF_WORLD - 2.0, TERRAIN_HALF_WORLD - 28.0, edgeDist);
      return mix(float(-22.0), h, insideFade);
    });
    this.sampleGroundHeightAtWorldXZ = sampleGroundHeightFn;

    // 1. Preset: Cala Asturiana (Playa del Silencio inspired cove, headland & sea stacks)
    this.initCalaAsturianaCompute = Fn(() => {
      const idx = int(instanceIndex);
      const iz = idx.div(TERRAIN_GRID);
      const ix = idx.sub(iz.mul(TERRAIN_GRID));

      const x = float(ix)
        .div(float(TERRAIN_GRID - 1))
        .mul(TERRAIN_WORLD_SIZE)
        .sub(TERRAIN_HALF_WORLD);
      const z = float(iz)
        .div(float(TERRAIN_GRID - 1))
        .mul(TERRAIN_WORLD_SIZE)
        .sub(TERRAIN_HALF_WORLD);

      const p = vec2(x, z);
      const warpX = fbm4(p.mul(0.018).add(vec2(2.1, 5.3))).sub(0.5).mul(26.0);
      const warpZ = fbm4(p.mul(0.018).add(vec2(9.4, 1.7))).sub(0.5).mul(26.0);
      const wp = p.add(vec2(warpX, warpZ));

      // Curved amphitheater cove centered around (-14, -10), opening toward NW (-X, -Z)
      const rel = wp.sub(vec2(-14.0, -10.0));
      const coveRadius = length(vec2(rel.x.mul(0.86), rel.y.mul(1.04)));
      const relDir = rel.div(max(coveRadius, 1.0));
      const seaSide = rel.x.mul(-0.64).add(rel.y.mul(-0.77));
      const isCoveMouth = smoothstep(-16.0, 44.0, seaSide);

      // Domain-warped, ~20°-tilted asymmetric limestone buttresses localized to select fractured zones
      // (eliminates uniform 90° "corrugated sheet metal / organ pipe" stripes)
      const fluteWarpX = fbm4(wp.mul(0.024).add(vec2(6.3, 1.9))).sub(0.5).mul(2.4);
      const fluteWarpY = fbm4(wp.mul(0.024).add(vec2(14.1, 8.7))).sub(0.5).mul(2.4);
      const dipShear = coveRadius.mul(0.038);
      const fluteCoord = relDir
        .mul(5.2)
        .add(vec2(fluteWarpX.add(dipShear), fluteWarpY.sub(dipShear.mul(0.65))));
      const wallFlutes = ridgedFbm4(fluteCoord);

      // Irregular fracture-zone mask: ~35-40% of cliff gets deep craggy breaks, ~60% stays broader limestone planes
      const cragZoneMask = smoothstep(0.46, 0.74, fbm4(wp.mul(0.017).add(vec2(19.4, 7.2))));
      const flutedRadius = coveRadius.add(
        wallFlutes
          .sub(0.5)
          .mul(7.5)
          .mul(float(0.22).add(cragZoneMask.mul(0.78))),
      );

      // Open asymmetric L/U Asturian headland cape (breaks closed circular donut!)
      const northSeaOpen = smoothstep(-20.0, -68.0, wp.y.sub(wp.x.mul(0.32)));
      const eastSeaOpen = smoothstep(36.0, 86.0, wp.x.sub(wp.y.mul(0.55)));
      const openOceanCut = max(northSeaOpen, eastSeaOpen.mul(smoothstep(38.0, -12.0, wp.y)));

      const headlandDist = length(vec2(wp.x.add(74.0).mul(0.92), wp.y.sub(6.0).mul(0.45)));
      const headlandMask = smoothstep(66.0, 18.0, headlandDist);

      const archSpurDist = length(vec2(wp.x.add(72.0).mul(0.8), wp.y.add(40.0).mul(0.95)));
      const archSpurMask = smoothstep(46.0, 12.0, archSpurDist).mul(0.88);

      const southArmDist = length(vec2(wp.x.sub(28.0).mul(0.45), wp.y.sub(66.0).mul(0.88)));
      const southArmMask = smoothstep(58.0, 18.0, southArmDist).mul(0.84);

      const eastWingDist = length(vec2(wp.x.sub(66.0).mul(0.78), wp.y.sub(18.0).mul(0.76)));
      const eastWing = smoothstep(44.0, 14.0, eastWingDist)
        .mul(0.72)
        .mul(float(1.0).sub(northSeaOpen.mul(0.85)));

      const coveCarve = smoothstep(50.0, 20.0, flutedRadius);

      // Organic tapering peninsula silhouette
      const peninsulaRadius = length(vec2(wp.x.sub(6.0).mul(0.88), wp.y.sub(4.0).mul(0.9)));
      const peninsulaFade = smoothstep(144.0, 90.0, peninsulaRadius);

      const capeTaper = smoothstep(-105.0, 68.0, wp.y.mul(0.82).sub(wp.x.mul(0.35)));

      const rawCape = max(max(headlandMask, archSpurMask), max(southArmMask, eastWing));
      const landMask = clamp(
        rawCape
          .mul(float(1.0).sub(coveCarve.mul(0.86)))
          .mul(float(1.0).sub(openOceanCut.mul(0.82))),
        0.0,
        1.0,
      ).mul(peninsulaFade);

      const sa = float(1.18);
      const cs = cos(sa);
      const sn = sin(sa);
      const strataCoord = vec2(
        wp.x.mul(cs).sub(wp.y.mul(sn)),
        wp.x.mul(sn).add(wp.y.mul(cs)).mul(0.28),
      );
      // Sharp faceted tectonic cleavage ribs concentrated in select rocky zones, broader planes elsewhere
      const macroRoll = fbm4(p.mul(0.014));
      const strataRibs = ridgedFbm4(strataCoord.mul(0.028));
      const detailCracks = ridgedFbm4(strataCoord.mul(0.056).add(vec2(4.2, 8.7)));

      const steepLand = pow(landMask, 1.32);
      const wallZone = smoothstep(0.08, 0.45, steepLand).mul(smoothstep(0.96, 0.52, steepLand));
      const heightEnvelope = mix(float(28.0), float(64.0), capeTaper);
      const cragBoost = float(0.45).add(cragZoneMask.mul(0.55));
      const cliffHeight = steepLand
        .mul(
          heightEnvelope
            .add(macroRoll.mul(14.5))
            .add(strataRibs.mul(9.5).mul(cragBoost))
            .add(detailCracks.mul(3.6).mul(cragBoost)),
        )
        .add(wallZone.mul(wallFlutes.sub(0.48).mul(7.2).mul(cragZoneMask)));

      // Seafloor bathymetry inside cove & open sea
      const seaDepth = mix(float(-21.0), float(-1.4), smoothstep(68.0, 24.0, coveRadius));
      const seaFloor = seaDepth.add(fbm4(p.mul(0.04)).sub(0.5).mul(1.2));

      // Flat, gently inclined crescent pebble/gravel beach shelf (-2.6 m submerged -> +2.35 m dry shingle)
      const beachSlope = smoothstep(20.0, 56.0, coveRadius);
      const beachShelfH = mix(float(-2.6), float(2.35), beachSlope).add(
        fbm4(p.mul(0.055)).sub(0.5).mul(0.22),
      );
      const beachBlend = smoothstep(-6.0, 26.0, seaSide.negate())
        .mul(smoothstep(74.0, 52.0, coveRadius))
        .mul(peninsulaFade);
      const coveWithBeach = mix(seaFloor, max(seaFloor, beachShelfH), beachBlend);

      // Offshore sea stacks / farallones + iconic jagged cove-edge rock spire
      const stack1 = smoothstep(18.0, 3.0, length(p.sub(vec2(-96.0, -46.0)))).mul(24.0);
      const stack2 = smoothstep(13.0, 2.0, length(p.sub(vec2(-56.0, -76.0)))).mul(19.0);
      const stack3 = smoothstep(11.0, 2.0, length(p.sub(vec2(8.0, -86.0)))).mul(15.0);
      const stackInner = smoothstep(9.5, 1.5, length(p.sub(vec2(-32.0, -34.0)))).mul(13.5);
      const stacks = max(max(stack1, stack2), max(stack3, stackInner)).mul(
        float(0.68).add(detailCracks.mul(0.48)),
      );

      const cliffBody = cliffHeight.sub(float(16.0).mul(float(1.0).sub(steepLand)));
      const combined = max(coveWithBeach, cliffBody).add(stacks);

      const edgeDist = max(abs(x), abs(z));
      const perimeterMask = smoothstep(TERRAIN_HALF_WORLD - 8.0, TERRAIN_HALF_WORLD - 36.0, edgeDist);
      const finalH = clamp(
        mix(float(-22.0), combined, perimeterMask),
        TERRAIN_MIN_Y,
        TERRAIN_MAX_Y,
      );

      heightMainRW.element(idx).assign(finalH);
    })().compute(TERRAIN_CELL_COUNT);

    // 2. Preset: Plano costero suave desde cero
    this.initFlatPlaneCompute = Fn(() => {
      const idx = int(instanceIndex);
      const iz = idx.div(TERRAIN_GRID);
      const ix = idx.sub(iz.mul(TERRAIN_GRID));

      const x = float(ix)
        .div(float(TERRAIN_GRID - 1))
        .mul(TERRAIN_WORLD_SIZE)
        .sub(TERRAIN_HALF_WORLD);
      const z = float(iz)
        .div(float(TERRAIN_GRID - 1))
        .mul(TERRAIN_WORLD_SIZE)
        .sub(TERRAIN_HALF_WORLD);

      const r = length(vec2(x, z));
      const islandMask = smoothstep(145.0, 108.0, r);
      const micro = fbm4(vec2(x, z).mul(0.03)).sub(0.5).mul(0.45);
      const edgeDist = max(abs(x), abs(z));
      const perimeterMask = smoothstep(TERRAIN_HALF_WORLD - 2.0, TERRAIN_HALF_WORLD - 32.0, edgeDist);
      const h = mix(
        float(-22.0),
        mix(float(-18.0), float(2.2).add(micro), islandMask),
        perimeterMask,
      );

      heightMainRW.element(idx).assign(h);
    })().compute(TERRAIN_CELL_COUNT);

    // 3. Capture initial flatten height on GPU directly from latest ray-pick result
    this.captureStrokeTargetCompute = Fn(() => {
      const pick = pickResultRO.element(0);
      strokeTargetRW.element(0).assign(pick.y);
    })().compute(1);

    // 4. Real-time GPU Sculpting Brush (reads heightMainRO + pickResultRO + strokeTargetRO -> writes heightTempRW)
    this.brushCompute = Fn(() => {
      const idx = int(instanceIndex);
      const iz = idx.div(TERRAIN_GRID);
      const ix = idx.sub(iz.mul(TERRAIN_GRID));

      const x = float(ix)
        .div(float(TERRAIN_GRID - 1))
        .mul(TERRAIN_WORLD_SIZE)
        .sub(TERRAIN_HALF_WORLD);
      const z = float(iz)
        .div(float(TERRAIN_GRID - 1))
        .mul(TERRAIN_WORLD_SIZE)
        .sub(TERRAIN_HALF_WORLD);

      const hC = heightMainRO.element(idx);
      const outH = hC.toVar();

      const pick = pickResultRO.element(0);
      const targetY = strokeTargetRO.element(0);

      If(pick.w.greaterThan(0.5), () => {
        const distToBrush = length(vec2(x, z).sub(vec2(pick.x, pick.z)));
        const edgeDist = max(abs(x), abs(z));
        const edgeGuard = smoothstep(TERRAIN_HALF_WORLD - 3.0, TERRAIN_HALF_WORLD - 16.0, edgeDist);

        If(distToBrush.lessThan(this.uBrushRadius), () => {
          const t = distToBrush.div(max(this.uBrushRadius, 0.001));
          const falloff = smoothstep(1.0, 0.0, t);
          const dtRate = this.uBrushStrength.mul(this.uBrushDeltaTime).mul(edgeGuard);

          // Mode 0: Geological Strata Raise (organic mix of broad limestone slabs & localized craggy ribs)
          If(this.uBrushMode.lessThan(0.5), () => {
            const cs = cos(this.uStrataAngleRad);
            const sn = sin(this.uStrataAngleRad);
            const warpB = fbm4(vec2(x, z).mul(0.025).add(vec2(3.4, 8.1))).sub(0.5).mul(14.0);
            const rotXZ = vec2(
              x.mul(cs).sub(z.mul(sn)).add(warpB),
              x.mul(sn).add(z.mul(cs)).mul(0.32),
            );
            const ridge = ridgedFbm4(rotXZ.mul(0.032));
            const localCrag = smoothstep(0.42, 0.76, fbm4(vec2(x, z).mul(0.022).add(vec2(11.2, 4.9))));
            const flute = ridgedFbm4(rotXZ.mul(0.056).add(vec2(5.1, 2.7))).mul(localCrag);
            const dipPhase = rotXZ.x.mul(0.11).add(hC.mul(0.09).mul(this.uStrataDip));
            const strataBand = float(0.68).add(abs(sin(dipPhase)).mul(0.44));
            const delta = falloff
              .mul(dtRate)
              .mul(28.0)
              .mul(float(0.52).add(ridge.mul(0.55)).add(flute.mul(0.26)))
              .mul(strataBand);
            outH.assign(min(hC.add(delta), TERRAIN_MAX_Y));
          })
            // Mode 1: Carve / Cove
            .ElseIf(this.uBrushMode.lessThan(1.5), () => {
              const detail = float(0.72).add(ridgedFbm4(vec2(x, z).mul(0.06)).mul(0.45));
              const delta = falloff.mul(dtRate).mul(26.0).mul(detail);
              outH.assign(max(hC.sub(delta), TERRAIN_MIN_Y));
            })
            // Mode 2: Local Thermal Erosion
            .ElseIf(this.uBrushMode.lessThan(2.5), () => {
              const hL = sampleCell(ix.sub(1), iz);
              const hR = sampleCell(ix.add(1), iz);
              const hD = sampleCell(ix, iz.sub(1));
              const hU = sampleCell(ix, iz.add(1));

              const talus = float(0.68);
              const avgN = hL.add(hR).add(hD).add(hU).mul(0.25);
              const maxDiff = max(
                max(abs(hC.sub(hL)), abs(hC.sub(hR))),
                max(abs(hC.sub(hD)), abs(hC.sub(hU))),
              );
              const excess = max(maxDiff.sub(talus), 0.0);
              const eroded = mix(
                hC,
                avgN,
                clamp(excess.mul(0.35).mul(falloff).mul(this.uBrushStrength), 0.0, 0.45),
              );
              outH.assign(eroded);
            })
            // Mode 3: Flatten to stroke start height
            .ElseIf(this.uBrushMode.lessThan(3.5), () => {
              const alpha = clamp(
                falloff.mul(this.uBrushStrength).mul(this.uBrushDeltaTime).mul(5.0),
                0.0,
                1.0,
              );
              outH.assign(mix(hC, targetY, alpha.mul(edgeGuard)));
            })
            // Mode 4: Smooth
            .Else(() => {
              const hL = sampleCell(ix.sub(1), iz);
              const hR = sampleCell(ix.add(1), iz);
              const hD = sampleCell(ix, iz.sub(1));
              const hU = sampleCell(ix, iz.add(1));
              const avg = hC.mul(2.0).add(hL).add(hR).add(hD).add(hU).div(6.0);
              const alpha = clamp(
                falloff.mul(this.uBrushStrength).mul(this.uBrushDeltaTime).mul(6.0),
                0.0,
                0.65,
              );
              outH.assign(mix(hC, avg, alpha));
            });
        });
      });

      heightTempRW.element(idx).assign(outH);
    })().compute(TERRAIN_CELL_COUNT);

    // 5. Global Thermal Erosion Step
    this.globalErodeCompute = Fn(() => {
      const idx = int(instanceIndex);
      const iz = idx.div(TERRAIN_GRID);
      const ix = idx.sub(iz.mul(TERRAIN_GRID));

      const hC = heightMainRO.element(idx);
      const hL = sampleCell(ix.sub(1), iz);
      const hR = sampleCell(ix.add(1), iz);
      const hD = sampleCell(ix, iz.sub(1));
      const hU = sampleCell(ix, iz.add(1));

      const dL = hC.sub(hL);
      const dR = hC.sub(hR);
      const dD = hC.sub(hD);
      const dU = hC.sub(hU);

      const talus = select(hC.lessThan(0.5), float(0.28), float(0.76));

      const flowOut = max(dL.sub(talus), 0.0)
        .add(max(dR.sub(talus), 0.0))
        .add(max(dD.sub(talus), 0.0))
        .add(max(dU.sub(talus), 0.0));

      const flowIn = max(dL.negate().sub(talus), 0.0)
        .add(max(dR.negate().sub(talus), 0.0))
        .add(max(dD.negate().sub(talus), 0.0))
        .add(max(dU.negate().sub(talus), 0.0));

      const newH = clamp(hC.add(flowIn.sub(flowOut).mul(0.16)), TERRAIN_MIN_Y, TERRAIN_MAX_Y);
      heightTempRW.element(idx).assign(newH);
    })().compute(TERRAIN_CELL_COUNT);

    // 6. Anti-Aliasing Smooth Pass (softens 1-cell jagged ridges without losing cliff steepness)
    this.smoothPassCompute = Fn(() => {
      const idx = int(instanceIndex);
      const iz = idx.div(TERRAIN_GRID);
      const ix = idx.sub(iz.mul(TERRAIN_GRID));

      const hC = heightMainRO.element(idx);
      const hL = sampleCell(ix.sub(1), iz);
      const hR = sampleCell(ix.add(1), iz);
      const hD = sampleCell(ix, iz.sub(1));
      const hU = sampleCell(ix, iz.add(1));

      const smoothed = hC.mul(0.5).add(hL.add(hR).add(hD).add(hU).mul(0.125));
      heightTempRW.element(idx).assign(smoothed);
    })().compute(TERRAIN_CELL_COUNT);

    // 7. Ping-Pong Copy (heightTempRO -> heightMainRW)
    this.copyTempToMainCompute = Fn(() => {
      const idx = int(instanceIndex);
      heightMainRW.element(idx).assign(heightTempRO.element(idx));
    })().compute(TERRAIN_CELL_COUNT);

    // 7. Zero-Latency GPU Ray-Marching + Binary Search Picker (writes pickResultRW directly in VRAM)
    this.rayPickCompute = Fn(() => {
      const hitPos = vec3(0.0, 0.0, 0.0).toVar();
      const hitValid = float(0.0).toVar();

      If(this.uPointerInside.greaterThan(0.5), () => {
        const orig = this.uRayOrigin;
        const dir = this.uRayDir;

        const safeDir = vec3(
          select(abs(dir.x).lessThan(1e-5), float(1e-5), dir.x),
          select(abs(dir.y).lessThan(1e-5), float(1e-5), dir.y),
          select(abs(dir.z).lessThan(1e-5), float(1e-5), dir.z),
        );

        const boxMin = vec3(-TERRAIN_HALF_WORLD, TERRAIN_MIN_Y - 2.0, -TERRAIN_HALF_WORLD);
        const boxMax = vec3(TERRAIN_HALF_WORLD, TERRAIN_MAX_Y + 5.0, TERRAIN_HALF_WORLD);

        const t0 = boxMin.sub(orig).div(safeDir);
        const t1 = boxMax.sub(orig).div(safeDir);
        const tMinV = min(t0, t1);
        const tMaxV = max(t0, t1);

        const tEnter = max(max(tMinV.x, tMinV.y), max(tMinV.z, 0.0));
        const tExit = min(min(tMaxV.x, tMaxV.y), tMaxV.z);

        If(tExit.greaterThan(tEnter), () => {
          const STEPS = 128;
          const dt = tExit.sub(tEnter).div(float(STEPS));
          const tPrev = tEnter.toVar();

          Loop({ start: 0, end: STEPS, type: 'int' }, ({ i }) => {
            If(hitValid.lessThan(0.5), () => {
              const tCurr = tEnter.add(float(i).add(1.0).mul(dt));
              const pos = orig.add(dir.mul(tCurr));
              const h = sampleHeightFn(pos.xz);

              If(pos.y.lessThanEqual(h), () => {
                const lo = tPrev.toVar();
                const hi = tCurr.toVar();
                Loop({ start: 0, end: 8, type: 'int' }, () => {
                  const mid = lo.add(hi).mul(0.5);
                  const mp = orig.add(dir.mul(mid));
                  const mh = sampleHeightFn(mp.xz);
                  If(mp.y.lessThanEqual(mh), () => {
                    hi.assign(mid);
                  }).Else(() => {
                    lo.assign(mid);
                  });
                });
                const finalT = lo.add(hi).mul(0.5);
                const fp = orig.add(dir.mul(finalT));
                const fh = sampleHeightFn(fp.xz);
                hitPos.assign(vec3(fp.x, fh, fp.z));
                hitValid.assign(1.0);
              }).Else(() => {
                tPrev.assign(tCurr);
              });
            });
          });
        });

        If(hitValid.lessThan(0.5).and(dir.y.lessThan(-0.005)), () => {
          const tSea = orig.y.negate().div(safeDir.y);
          If(tSea.greaterThan(0.0), () => {
            const seaP = orig.add(dir.mul(tSea));
            If(
              abs(seaP.x)
                .lessThan(TERRAIN_HALF_WORLD - 4.0)
                .and(abs(seaP.z).lessThan(TERRAIN_HALF_WORLD - 4.0)),
              () => {
                hitPos.assign(vec3(seaP.x, 0.0, seaP.z));
                hitValid.assign(1.0);
              },
            );
          });
        });
      });

      pickResultRW.element(0).assign(vec4(hitPos.x, hitPos.y, hitPos.z, hitValid));
    })().compute(1);
  }

  public initCalaAsturiana(renderer: WebGPURenderer): void {
    this.uUseGroundHeight.value = 0.0;
    renderer.compute(this.initCalaAsturianaCompute);
    for (let i = 0; i < 2; i++) {
      renderer.compute(this.smoothPassCompute);
      renderer.compute(this.copyTempToMainCompute);
    }
  }

  public initFlatPlane(renderer: WebGPURenderer): void {
    this.uUseGroundHeight.value = 0.0;
    renderer.compute(this.initFlatPlaneCompute);
  }

  /**
   * Uploads a CPU-computed 512x512 waterline/seafloor heightfield to the GPU heightmap buffer.
   * When `minRow`/`maxRow` are provided (partial brush update), uses `addUpdateRange` to upload
   * ONLY the modified rows (~20-60 KB instead of 1.05 MB!).
   */
  public uploadHeightmapData(data: Float32Array, minRow?: number, maxRow?: number): void {
    const arr = this.heightMainAttr.array as Float32Array;
    if (minRow !== undefined && maxRow !== undefined && minRow <= maxRow) {
      const start = Math.max(0, minRow) * TERRAIN_GRID;
      const end = Math.min(TERRAIN_GRID, maxRow + 1) * TERRAIN_GRID;
      const count = end - start;
      arr.set(data.subarray(start, end), start);
      this.heightMainAttr.clearUpdateRanges();
      this.heightMainAttr.addUpdateRange(start, count);
    } else {
      arr.set(data);
      this.heightMainAttr.clearUpdateRanges();
    }
    this.heightMainAttr.needsUpdate = true;
  }

  /**
   * Uploads the TRUE unmodified 512x512 SDF ground surface heightfield for 3D rocks & cobbles
   * so rocks NEVER float over masked-out small depressions or surf-collar ramps.
   */
  public uploadGroundHeightmapData(data: Float32Array): void {
    const arr = this.groundHeightAttr.array as Float32Array;
    arr.set(data);
    this.groundHeightAttr.needsUpdate = true;
    this.uUseGroundHeight.value = 1.0;
  }

  public applyGlobalErosion(renderer: WebGPURenderer, iterations = 10): void {
    for (let i = 0; i < iterations; i++) {
      renderer.compute(this.globalErodeCompute);
      renderer.compute(this.copyTempToMainCompute);
    }
  }

  public updateRayPick(
    renderer: WebGPURenderer,
    origin: Vector3,
    dir: Vector3,
    pointerInside: boolean,
  ): void {
    this.uPointerInside.value = pointerInside ? 1.0 : 0.0;
    if (pointerInside) {
      this.uRayOrigin.value.copy(origin);
      this.uRayDir.value.copy(dir).normalize();
    }
    renderer.compute(this.rayPickCompute);
  }

  public captureStrokeTarget(renderer: WebGPURenderer): void {
    renderer.compute(this.captureStrokeTargetCompute);
  }

  public applyBrush(
    renderer: WebGPURenderer,
    brush: TerrainBrushState,
    deltaTime: number,
  ): void {
    this.uBrushRadius.value = brush.radius;
    this.uBrushStrength.value = brush.strength;
    this.uBrushMode.value = TOOL_INDEX_MAP[brush.tool] ?? 0;
    this.uBrushDeltaTime.value = Math.min(deltaTime, 0.05);
    this.uStrataAngleRad.value = (brush.strataAngleDeg * Math.PI) / 180;
    this.uStrataDip.value = brush.strataDip;

    renderer.compute(this.brushCompute);
    renderer.compute(this.copyTempToMainCompute);
  }

  /**
   * One-off 16-byte GPU readback used exclusively by the Stone Arch spline placement tool
   * (never called during normal terrain hovering or sculpting).
   */
  public async readLatestPickPoint(
    renderer: WebGPURenderer,
  ): Promise<{ hit: boolean; point: Vector3 }> {
    const buffer = await renderer.getArrayBufferAsync(this.pickResultAttr);
    const data = new Float32Array(buffer);
    if (data.length >= 4 && data[3] > 0.5) {
      return { hit: true, point: new Vector3(data[0], data[1], data[2]) };
    }
    return { hit: false, point: new Vector3() };
  }
}

export { BRUSH_TOOL_LABELS };
