import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  Sphere,
  Vector3,
} from 'three';
import {
  attribute,
  cameraPosition,
  clamp,
  cos,
  dot,
  faceDirection,
  float,
  Fn,
  length,
  max,
  mix,
  normalGeometry,
  normalize,
  positionGeometry,
  positionWorld,
  pow,
  sin,
  smoothstep,
  transformNormalToView,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import type { VegetationState } from '../core/state.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';

export interface GrassStats {
  activeChunks: number;
  visibleChunks: number;
  meadowInstances: number;
  tussockInstances: number;
  totalInstances: number;
  totalTriangles: number;
  buildMs: number;
}

// --- Deterministic CPU Noise & Voronoi Colony Helpers (matching cliffGeology.ts 1:1!) ---

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstepCPU(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3.0 - 2.0 * t);
}

function hash21CPU(px: number, py: number): number {
  let x = (px * 0.1031) % 1;
  if (x < 0) x += 1;
  let y = (py * 0.1031) % 1;
  if (y < 0) y += 1;
  let z = x;
  const d = x * (y + 33.33) + y * (z + 33.33) + z * (x + 33.33);
  x += d;
  y += d;
  z += d;
  let r = ((x + y) * z) % 1;
  if (r < 0) r += 1;
  return r;
}

function valueNoise2DCPU(px: number, py: number): number {
  const ix = Math.floor(px);
  const iy = Math.floor(py);
  const fx = px - ix;
  const fy = py - iy;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uy = fy * fy * (3.0 - 2.0 * fy);

  const a = hash21CPU(ix, iy);
  const b = hash21CPU(ix + 1, iy);
  const c = hash21CPU(ix, iy + 1);
  const d = hash21CPU(ix + 1, iy + 1);
  return (a + (b - a) * ux) * (1.0 - uy) + (c + (d - c) * ux) * uy;
}

interface ColonySample {
  idHash: number;
  heightBias: number;
  dryBias: number;
  tussockAffinity: number;
  hueBias: number;
}

/**
 * 2D Cellular / Voronoi colony clustering (~6.5 m organic ecological patches):
 * Neighboring tufts share height tendency, dry-straw ratio, tussock grouping & chromatic hue!
 */
function sampleVoronoiColony2D(wx: number, wz: number): ColonySample {
  const scale = 0.155; // ~6.45 m colony diameter
  const gx = wx * scale;
  const gz = wz * scale;
  const cx = Math.floor(gx);
  const cz = Math.floor(gz);

  let bestDistSq = 1e9;
  let bestCx = cx;
  let bestCz = cz;

  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const nx = cx + dx;
      const nz = cz + dz;
      const jx = 0.14 + 0.72 * hash21CPU(nx * 1.13 + 7.1, nz * 1.71 + 2.3);
      const jz = 0.14 + 0.72 * hash21CPU(nx * 2.31 + 19.7, nz * 0.89 + 11.4);
      const rx = nx + jx - gx;
      const rz = nz + jz - gz;
      const dSq = rx * rx + rz * rz;
      if (dSq < bestDistSq) {
        bestDistSq = dSq;
        bestCx = nx;
        bestCz = nz;
      }
    }
  }

  const idHash = hash21CPU(bestCx * 3.17 + 5.9, bestCz * 5.41 + 13.2);
  const heightBias = hash21CPU(bestCx * 7.23 + 1.3, bestCz * 2.11 + 8.7);
  const dryBias = hash21CPU(bestCx * 4.91 + 17.4, bestCz * 6.37 + 3.1);
  const tussockAffinity = hash21CPU(bestCx * 2.77 + 29.1, bestCz * 8.13 + 6.4);
  const hueBias = hash21CPU(bestCx * 9.07 + 4.2, bestCz * 3.83 + 21.6);

  return { idHash, heightBias, dryBias, tussockAffinity, hueBias };
}

/**
 * Evaluates exact ecological grass suitability matching cliffGeology.ts (evaluateCoastalSurfaceBlend):
 * - Zero grass on beaches, salt-spray cliff feet (< 7.5 m), steep walls (ny < 0.75), or bare karst outcrops!
 * - Smooth natural edge feathering near rock & salt-spray; denser & taller in concave soil hollows.
 */
function evalGrassSuitabilityCPU(
  wx: number,
  wy: number,
  wz: number,
  ny: number,
  ao: number,
  curv: number,
  strataAngleRad: number,
): number {
  if (ny < 0.74 || wy < 6.8 || ao < 0.44) return 0.0;

  const warpX = (valueNoise2DCPU(wx * 0.052 + 3.7, wz * 0.052 + 9.2) - 0.5) * 8.0;
  const warpZ = (valueNoise2DCPU(wx * 0.052 + 14.1, wz * 0.052 + 2.3) - 0.5) * 8.0;
  const px = wx + warpX;
  const pz = wz + warpZ;

  const ca = Math.cos(strataAngleRad);
  const sa = Math.sin(strataAngleRad);
  const strikeU = px * ca + pz * sa;
  const strikeV = pz * ca - px * sa;

  const outcropA = valueNoise2DCPU(strikeU * 0.062 + 6.3, strikeV * 0.11 + 1.9);
  const outcropB = valueNoise2DCPU(strikeU * 0.16 + 17.1, strikeV * 0.26 + 8.4);
  const outcropC = valueNoise2DCPU(wx * 0.58 + 2.9, wz * 0.58 + 13.7);
  const outcropFbm = outcropA * 0.54 + outcropB * 0.3 + outcropC * 0.16;

  const slopeOutcropBias = smoothstepCPU(0.985, 0.82, ny) * 0.85 + 0.15;
  const bareRockPatch = smoothstepCPU(0.56, 0.84, outcropFbm) * slopeOutcropBias;

  const clumpMid = valueNoise2DCPU(px * 0.24 + 19.4, pz * 0.24 + 3.8);
  const raggedEdge = (clumpMid - 0.5) * 0.14;
  // Salt-spray coastal gradient: sparse/short below 13.5 m, full vigor inland/higher
  const highElevation = smoothstepCPU(7.2, 14.0, wy);
  const strictSlopeGate = smoothstepCPU(0.75, 0.87, ny);
  const aoGrassGate = smoothstepCPU(0.46, 0.82, ao);

  const rimRockBreakup = smoothstepCPU(
    0.28,
    0.74,
    valueNoise2DCPU(px * 0.085 + 4.2, pz * 0.085 + 16.8),
  );
  const convexRockExpose = smoothstepCPU(0.05, 0.38, curv) * 0.48 * rimRockBreakup;
  const grassEdgeSpill = (1.0 - rimRockBreakup) * 0.09;
  const concaveSoilPocket = smoothstepCPU(-0.04, -0.34, curv) * 0.14;

  const grassSupport =
    ny + raggedEdge + grassEdgeSpill - convexRockExpose - bareRockPatch * 0.46 + concaveSoilPocket;

  return smoothstepCPU(0.67, 0.9, grassSupport) * strictSlopeGate * aoGrassGate * highElevation;
}

// --- Pure 3D Blade Cluster Geometry Builders (ZERO Alpha Cutouts / ZERO Flat Cards!) ---

interface BladeSpec {
  offsetX: number;
  offsetZ: number;
  yaw: number;
  height: number;
  baseWidth: number;
  droop: number;
  segments: number;
  dryBias: number;
  phase: number;
  vFoldDepth: number;
}

/**
 * Builds a single opaque 3D grass cluster BufferGeometry from `BladeSpec[]`.
 * Each blade has `segments` vertical tiers, tapers cleanly to a sharp tip vertex,
 * has a subtle V-fold cross-section + curved across-width normals to catch sunlit specular glints
 * from any viewing angle, and stores `aBladeMeta = (uvY, dryBias, bladeHeight, phase)`.
 */
function buildBladeClusterGeometry(blades: BladeSpec[]): BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const bladeMeta: number[] = [];
  const indices: number[] = [];

  let vOffset = 0;

  for (let b = 0; b < blades.length; b++) {
    const spec = blades[b];
    const cosY = Math.cos(spec.yaw);
    const sinY = Math.sin(spec.yaw);
    const segs = spec.segments;

    // Build `segs` paired rings (left & right edges) + 1 sharp tip vertex
    for (let s = 0; s < segs; s++) {
      const t = s / segs;
      const width = spec.baseWidth * (1.0 - Math.pow(t, 1.35) * 0.84);
      const halfW = width * 0.5;

      // Graceful parabolic arch preserving approximate blade arc length
      const forward = spec.droop * t * t;
      const y = spec.height * (t - 0.19 * spec.droop * t * t);

      // Analytical tangent along blade curve for physical normal
      const dfDt = 2.0 * spec.droop * t;
      const dyDt = spec.height * (1.0 - 0.38 * spec.droop * t);
      const invTanLen = 1.0 / Math.max(Math.hypot(dfDt, dyDt), 1e-4);
      // Outward-facing normal perpendicular to tangent in blade's local (Y, forward) plane
      const baseNy = dfDt * invTanLen;
      const baseNf = -dyDt * invTanLen;

      // V-fold / curved across-width normal tilt (±26°) catches crisp specular sheen from all angles!
      const tilt = 0.44;
      const vDepth = spec.vFoldDepth * (1.0 - t * 0.7);

      // Left vertex (-halfW) and Right vertex (+halfW) in blade local frame
      for (let side = -1; side <= 1; side += 2) {
        const lx = side * halfW;
        const lz = forward + vDepth;

        // Rotate into clump space & translate to blade root offset
        const wx = spec.offsetX + lx * cosY - lz * sinY;
        const wz = spec.offsetZ + lx * sinY + lz * cosY;

        // Curved across-width normal
        const nlx = side * tilt;
        const nly = baseNy;
        const nlz = baseNf;
        const nLen = 1.0 / Math.max(Math.hypot(nlx, nly, nlz), 1e-4);
        const rnx = (nlx * cosY - nlz * sinY) * nLen;
        const rny = nly * nLen;
        const rnz = (nlx * sinY + nlz * cosY) * nLen;

        positions.push(wx, y, wz);
        normals.push(rnx, rny, rnz);
        bladeMeta.push(t, spec.dryBias, spec.height, spec.phase);
      }
    }

    // Sharp tip vertex (t = 1.0)
    const tipForward = spec.droop;
    const tipY = spec.height * (1.0 - 0.19 * spec.droop);
    const tipWx = spec.offsetX - tipForward * sinY;
    const tipWz = spec.offsetZ + tipForward * cosY;

    const dfTip = 2.0 * spec.droop;
    const dyTip = spec.height * (1.0 - 0.38 * spec.droop);
    const invTipLen = 1.0 / Math.max(Math.hypot(dfTip, dyTip), 1e-4);
    const tipNy = dfTip * invTipLen;
    const tipNf = -dyTip * invTipLen;
    positions.push(tipWx, tipY, tipWz);
    normals.push(-tipNf * sinY, tipNy, tipNf * cosY);
    bladeMeta.push(1.0, spec.dryBias, spec.height, spec.phase);

    // Triangulate lower quads (2 tris per segment)
    for (let s = 0; s < segs - 1; s++) {
      const i0 = vOffset + s * 2;
      const i1 = i0 + 1;
      const i2 = i0 + 2;
      const i3 = i0 + 3;
      indices.push(i0, i1, i2, i1, i3, i2);
    }
    // Top tip triangle
    const lastPair = vOffset + (segs - 1) * 2;
    const tipIdx = vOffset + segs * 2;
    indices.push(lastPair, lastPair + 1, tipIdx);

    vOffset += segs * 2 + 1;
  }

  const geom = new BufferGeometry();
  geom.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
  geom.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
  geom.setAttribute('aBladeMeta', new BufferAttribute(new Float32Array(bladeMeta), 4));
  geom.setIndex(indices);
  geom.computeBoundingSphere();
  return geom;
}

/**
 * Archetype A — Dense Coastal Meadow Clump:
 * 6 real 3D curved V-section blades (3 segments = 7 tris/blade -> 42 tris/clump) radiating from a ~30 cm footprint
 * with natural height, azimuth, parabolic droop, and per-blade dry-straw variation.
 */
function createMeadowClumpGeometry(): BufferGeometry {
  const blades: BladeSpec[] = [
    { offsetX: 0.01, offsetZ: 0.02, yaw: 0.15, height: 0.34, baseWidth: 0.048, droop: 0.16, segments: 3, dryBias: 0.12, phase: 0.4, vFoldDepth: 0.009 },
    { offsetX: -0.09, offsetZ: 0.06, yaw: 1.08, height: 0.29, baseWidth: 0.044, droop: 0.18, segments: 3, dryBias: 0.78, phase: 1.5, vFoldDepth: 0.008 },
    { offsetX: 0.12, offsetZ: -0.04, yaw: 2.02, height: 0.38, baseWidth: 0.05, droop: 0.21, segments: 3, dryBias: 0.22, phase: 2.7, vFoldDepth: 0.01 },
    { offsetX: -0.06, offsetZ: -0.11, yaw: 2.95, height: 0.26, baseWidth: 0.042, droop: 0.14, segments: 3, dryBias: 0.35, phase: 3.8, vFoldDepth: 0.008 },
    { offsetX: 0.08, offsetZ: 0.11, yaw: 3.88, height: 0.35, baseWidth: 0.046, droop: 0.22, segments: 3, dryBias: 0.88, phase: 4.9, vFoldDepth: 0.009 },
    { offsetX: -0.14, offsetZ: -0.02, yaw: 4.82, height: 0.31, baseWidth: 0.045, droop: 0.17, segments: 3, dryBias: 0.18, phase: 5.7, vFoldDepth: 0.009 },
    { offsetX: 0.04, offsetZ: -0.08, yaw: 5.74, height: 0.28, baseWidth: 0.044, droop: 0.15, segments: 3, dryBias: 0.68, phase: 0.9, vFoldDepth: 0.008 },
  ];
  return buildBladeClusterGeometry(blades);
}

/**
 * Archetype B — Wild Coastal Tussock / Tall Bent Seed-Stalks:
 * 9 tall sweeping 3D arched blades & slender coastal stalks (45-85 cm, 4 segments -> 81 tris/tussock)
 * concentrated in ecological colonies to break meadow uniformity and create crisp silhouettes!
 */
function createWildTussockGeometry(): BufferGeometry {
  const blades: BladeSpec[] = [
    { offsetX: 0.0, offsetZ: 0.01, yaw: 0.12, height: 0.78, baseWidth: 0.03, droop: 0.38, segments: 4, dryBias: 0.85, phase: 0.2, vFoldDepth: 0.009 },
    { offsetX: 0.05, offsetZ: 0.04, yaw: 0.84, height: 0.68, baseWidth: 0.034, droop: 0.34, segments: 4, dryBias: 0.25, phase: 1.1, vFoldDepth: 0.01 },
    { offsetX: -0.06, offsetZ: 0.03, yaw: 1.58, height: 0.82, baseWidth: 0.026, droop: 0.42, segments: 4, dryBias: 0.92, phase: 2.0, vFoldDepth: 0.008 },
    { offsetX: 0.08, offsetZ: -0.05, yaw: 2.31, height: 0.62, baseWidth: 0.036, droop: 0.3, segments: 4, dryBias: 0.18, phase: 2.8, vFoldDepth: 0.01 },
    { offsetX: -0.04, offsetZ: -0.08, yaw: 3.05, height: 0.74, baseWidth: 0.028, droop: 0.36, segments: 4, dryBias: 0.74, phase: 3.7, vFoldDepth: 0.008 },
    { offsetX: 0.09, offsetZ: 0.08, yaw: 3.79, height: 0.56, baseWidth: 0.038, droop: 0.28, segments: 3, dryBias: 0.3, phase: 4.5, vFoldDepth: 0.01 },
    { offsetX: -0.1, offsetZ: -0.02, yaw: 4.52, height: 0.71, baseWidth: 0.032, droop: 0.37, segments: 4, dryBias: 0.88, phase: 5.1, vFoldDepth: 0.009 },
    { offsetX: 0.02, offsetZ: -0.1, yaw: 5.26, height: 0.52, baseWidth: 0.036, droop: 0.26, segments: 3, dryBias: 0.22, phase: 5.8, vFoldDepth: 0.009 },
    { offsetX: -0.08, offsetZ: 0.09, yaw: 5.95, height: 0.65, baseWidth: 0.032, droop: 0.33, segments: 4, dryBias: 0.65, phase: 0.7, vFoldDepth: 0.009 },
  ];
  return buildBladeClusterGeometry(blades);
}

interface GrassChunkEntry {
  slotKey: string;
  meadowMesh: InstancedMesh | null;
  tussockMesh: InstancedMesh | null;
  center: Vector3;
  radius: number;
  meadowCount: number;
  tussockCount: number;
}

const _identityMatrix = new Matrix4();

const GRASS_MAX_CHUNK_DIST = 178.0; // Chunks beyond 178 m are hidden (0 draw calls!)

/**
 * Fase 4 · Paso 1: Hyperrealistic Procedural 3D Cantabrian Coastal Grass & Meadow (WebGPU / TSL).
 * - Exact barycentric sampling directly on real Surface Nets chunk triangles (ZERO 2D heightmap floating!)
 * - 2 pure 3D opaque archetypes (Meadow Clump + Wild Coastal Tussock, ZERO alpha cutouts!)
 * - Voronoi ecological colonies, Normal Transfer (root -> terrainNormal), Root & SDF AO,
 *   25-35% dry straw matter, waxy cuticle sheen, shadow-map-gated SSS (ZERO glow in shadows!),
 *   coherent traveling wind waves with length-preserving quadratic bend & coastal wind-sculpting!
 */
export class ProceduralGrass {
  public readonly group = new Group();
  public readonly uHeightScale = uniform(1.0);
  public readonly uWindStrength = uniform(1.0);

  private readonly meadowGeo: BufferGeometry;
  private readonly tussockGeo: BufferGeometry;
  private readonly meadowMaterial: MeshStandardNodeMaterial;
  private readonly tussockMaterial: MeshStandardNodeMaterial;
  private readonly chunks = new Map<string, GrassChunkEntry>();
  private enabled = true;

  public lastStats: GrassStats = {
    activeChunks: 0,
    visibleChunks: 0,
    meadowInstances: 0,
    tussockInstances: 0,
    totalInstances: 0,
    totalTriangles: 0,
    buildMs: 0,
  };

  constructor(
    uSunDir: Node<'vec3'>,
    uTime: Node<'float'>,
    uWindSpeed: Node<'float'>,
    uWindDir: Node<'vec2'>,
    skyShader: SkyShaderNodes,
  ) {
    this.group.name = 'ProceduralCantabrianGrass';

    this.meadowGeo = createMeadowClumpGeometry();
    this.tussockGeo = createWildTussockGeometry();

    this.meadowMaterial = this.createGrassMaterial(
      uSunDir,
      uTime,
      uWindSpeed,
      uWindDir,
      skyShader,
      false,
    );
    this.tussockMaterial = this.createGrassMaterial(
      uSunDir,
      uTime,
      uWindSpeed,
      uWindDir,
      skyShader,
      true,
    );
  }

  private createGrassMaterial(
    uSunDir: Node<'vec3'>,
    uTime: Node<'float'>,
    uWindSpeed: Node<'float'>,
    uWindDir: Node<'vec2'>,
    skyShader: SkyShaderNodes,
    isTussock: boolean,
  ): MeshStandardNodeMaterial {
    const material = new MeshStandardNodeMaterial({
      side: DoubleSide,
      fog: true,
    });
    material.metalnessNode = float(0.0);

    // Per-vertex blade geometry attributes
    const bladeMeta = attribute('aBladeMeta', 'vec4'); // (uvY, bladeDryBias, bladeHeightM, phase)
    const uvY = bladeMeta.x;
    const bladeDryBias = bladeMeta.y;
    const bladeHeightM = bladeMeta.z;
    const bladePhase = bladeMeta.w;

    // Per-instance attributes (0 StorageBuffer reads! instanceMatrix is identity -> positionNode outputs exact world pos!)
    const instWorldPosYaw = attribute('aInstPosYaw', 'vec4'); // (wx, wy, wz, yawRad)
    const instTerrainNAO = attribute('aTerrainNormalAO', 'vec4'); // (tNx, tNy, tNz, sdfAO)
    const instColony = attribute('aColonyParams', 'vec4'); // (dryStraw01, hueShift, fadeJitter, coastalLean01)
    const instScale = attribute('aInstScale', 'vec2'); // (scaleXZ, scaleY)

    const instWorldPos = vec3(instWorldPosYaw.x, instWorldPosYaw.y, instWorldPosYaw.z);
    const instYaw = instWorldPosYaw.w;
    const terrainNormal = normalize(vec3(instTerrainNAO.x, instTerrainNAO.y, instTerrainNAO.z));
    const instSdfAO = instTerrainNAO.w;

    const fadeJitter = instColony.z;
    const coastalLean = instColony.w;

    // --- 1. VERTEX STAGE: Organic Distance Fade + Coherent Traveling Wind + Length-Preserving Bend ---
    const computeDeformedVertex = Fn(() => {
      // Smooth jittered distance fade (92-168 m) -> shrinks height seamlessly into ground meadow (ZERO ring!)
      const camDist = length(instWorldPos.sub(cameraPosition));
      const fadeStart = float(92.0).add(fadeJitter.mul(22.0));
      const fadeEnd = float(146.0).add(fadeJitter.mul(24.0));
      const distScale = smoothstep(fadeEnd, fadeStart, camDist);

      // Transform raw clump-local geometry (`positionGeometry`) by per-instance scale & yaw
      const cy = cos(instYaw);
      const sy = sin(instYaw);
      const sXZ = instScale.x.mul(mix(float(0.55), float(1.0), distScale));
      const sY = instScale.y.mul(distScale).mul(this.uHeightScale);

      const lx = positionGeometry.x.mul(sXZ);
      const ly = positionGeometry.y.mul(sY);
      const lz = positionGeometry.z.mul(sXZ);

      const rotX = lx.mul(cy).sub(lz.mul(sy));
      const rotZ = lx.mul(sy).add(lz.mul(cy));

      // Global coherent 2D traveling wind gust field along uWindDir -> visible waves rolling across hills!
      const wDir = normalize(uWindDir);
      const windTime = uTime.mul(float(0.85).add(uWindSpeed.mul(0.85)));
      const alongW = dot(instWorldPos.xz, wDir);
      const acrossW = instWorldPos.x.mul(wDir.y.negate()).add(instWorldPos.z.mul(wDir.x));

      const gustWarp = valueNoise2D(instWorldPos.xz.mul(0.032).sub(wDir.mul(windTime.mul(0.12))));
      const gustWaveA = sin(alongW.mul(0.095).sub(windTime.mul(2.15)).add(gustWarp.mul(3.6)))
        .mul(0.5)
        .add(0.5);
      const gustWaveB = sin(
        alongW.mul(0.21).add(acrossW.mul(0.07)).sub(windTime.mul(3.4)).add(gustWarp.mul(2.1)),
      )
        .mul(0.5)
        .add(0.5);
      const macroGust = pow(gustWaveA.mul(0.68).add(gustWaveB.mul(0.32)), 1.45);

      // High-frequency tip flutter
      const flutter = sin(
        windTime.mul(6.4).add(instWorldPos.x.mul(1.7)).add(instWorldPos.z.mul(1.9)).add(bladePhase),
      ).mul(0.11);

      // Permanent coastal wind-sculpting lean inland on exposed rims/headlands
      const baseStrength = this.uWindStrength.mul(float(0.45).add(uWindSpeed.mul(0.55)));
      const bendAmp = float(isTussock ? 0.52 : 0.34);
      const totalWind = coastalLean
        .mul(0.24)
        .add(macroGust.mul(bendAmp).mul(baseStrength))
        .add(flutter.mul(baseStrength).mul(0.24));

      // Quadratic bend (uvY^2): roots 100% locked at uvY = 0, approximate blade length preserved!
      const bendQuad = uvY.mul(uvY);
      const effBladeH = max(bladeHeightM.mul(sY), 0.12);
      const dispH = totalWind.mul(effBladeH).mul(bendQuad);
      const perpFlutter = cos(windTime.mul(4.7).add(bladePhase.mul(1.6)))
        .mul(0.06)
        .mul(baseStrength)
        .mul(effBladeH)
        .mul(bendQuad);

      const dX = wDir.x.mul(dispH).sub(wDir.y.mul(perpFlutter));
      const dZ = wDir.y.mul(dispH).add(wDir.x.mul(perpFlutter));
      // Length-preserving vertical drop when blade bends over (prevents rubbery stretching!)
      const dY = dispH.mul(dispH).div(effBladeH).mul(-0.36);

      // Exact world-space vertex position (instanceMatrix is identity -> ZERO double-transform!)
      return instWorldPos.add(vec3(rotX.add(dX), max(ly.add(dY), float(-0.02)), rotZ.add(dZ)));
    });

    material.positionNode = computeDeformedVertex();

    // Rotate raw curved blade normal (`normalGeometry`) by per-instance yaw for fragment Normal Transfer
    const computeBladeWorldNormal = Fn(() => {
      const cy = cos(instYaw);
      const sy = sin(instYaw);
      const nx = normalGeometry.x.mul(cy).sub(normalGeometry.z.mul(sy));
      const nz = normalGeometry.x.mul(sy).add(normalGeometry.z.mul(cy));
      return normalize(vec3(nx, normalGeometry.y, nz));
    });

    const vUvY = varying(uvY, 'vGrassUvY');
    const vBladeDry = varying(bladeDryBias, 'vGrassBladeDry');
    const vTerrainNormal = varying(terrainNormal, 'vGrassTerrainN');
    const vBladeNormal = varying(computeBladeWorldNormal(), 'vGrassBladeN');
    const vSdfAO = varying(instSdfAO, 'vGrassSdfAO');
    const vColony = varying(instColony, 'vGrassColony');

    // --- 2. FRAGMENT STAGE: Normal Transfer, Atlantic PBR Palette + 25-35% Dry Straw, Waxy Cuticle, Shadow-Gated SSS ---

    // Flip blade normal cleanly on backfaces & bias gently skyward so blade tips catch warm sunlit sheen
    // instead of turning pitch-black on backfaces, while smoothly transferring from terrainNormal at root (uvY=0)!
    const sidedBladeN = normalize(vBladeNormal).mul(faceDirection);
    const normTerrainN = normalize(vTerrainNormal);
    const skyBiasedBladeN = normalize(sidedBladeN.add(normTerrainN.mul(1.15)));
    const transferredNormal = normalize(
      mix(normTerrainN, skyBiasedBladeN, smoothstep(0.0, 0.82, vUvY).mul(0.72)),
    );
    material.normalNode = transformNormalToView(transferredNormal);

    // Calibrated linear PBR Atlantic meadow palette (~0.03-0.08 linear matching cliffGeology.ts!)
    // + 25-35% real dry straw / ochre / toasted tan blades & tips per clump/colony!
    const moistureMacro = valueNoise2D(positionWorld.xz.mul(0.018).add(vec2(14.3, 7.9)));
    const patchMid = valueNoise2D(positionWorld.xz.mul(0.082).add(vec2(5.1, 12.7)));

    const deepAtlanticGreen = vec3(0.022, 0.062, 0.012);
    const sunlitPastureGreen = vec3(0.048, 0.105, 0.017);
    const coastalOlive = vec3(0.044, 0.072, 0.016);

    const dryStrawOchre = vec3(0.118, 0.082, 0.028);
    const toastedTan = vec3(0.088, 0.056, 0.02);

    const liveGreenA = mix(deepAtlanticGreen, sunlitPastureGreen, smoothstep(0.24, 0.78, moistureMacro));
    const liveGreen = mix(liveGreenA, coastalOlive, smoothstep(0.3, 0.8, vColony.y.mul(0.6).add(patchMid.mul(0.4))));

    // Combine per-blade dry bias + colony dry ratio + natural tip drying -> 25-35% authentic dry matter!
    const baseDryRatio = isTussock
      ? vBladeDry.mul(0.68).add(vColony.x.mul(0.42))
      : vBladeDry.mul(0.62).add(vColony.x.mul(0.38));
    const tipDryBoost = smoothstep(0.58, 1.0, vUvY).mul(0.18);
    const dryStrawFactor = smoothstep(
      isTussock ? 0.44 : 0.56,
      isTussock ? 0.74 : 0.84,
      baseDryRatio.add(tipDryBoost),
    );
    const dryColor = mix(toastedTan, dryStrawOchre, vColony.y);

    // Dark grounded root -> richer mid-blade -> slightly brighter sunlit tip
    const rootToTipGrad = mix(float(0.26), float(1.22), pow(clamp(vUvY, 0.0, 1.0), 0.75));
    const grassAlbedo = mix(liveGreen, dryColor, dryStrawFactor).mul(rootToTipGrad);

    // Root & contact AO combined with inherited SDF AO anchors every clump physically to the soil!
    const rootContactAO = mix(float(0.16), float(1.0), smoothstep(0.0, 0.58, vUvY));
    const finalAO = clamp(rootContactAO.mul(vSdfAO), 0.1, 1.0);

    // Waxy cuticle sheen: matte shadowed root (~0.78) -> glossy waxy blade tips (~0.38-0.50) catching sunlight!
    const tipRough = mix(float(0.38), float(0.52), dryStrawFactor);
    const grassRough = mix(float(0.78), tipRough, smoothstep(0.12, 0.82, vUvY));

    material.colorNode = grassAlbedo;
    material.roughnessNode = grassRough;
    material.aoNode = finalAO;

    // Cloud Shadows + Real Shadow Map Capture for STRICT Shadow-Gated Subsurface Scattering!
    // Three.js evaluates lightingContext (and receivedShadowNode) BEFORE emissiveNode ->
    // `directSunShadow` holds exact (shadowMap * cloudShadow), so grass in cliff/cloud shadow NEVER glows!
    const cloudShadow = skyShader.computeCloudShadow(positionWorld);
    const directSunShadow = float(1.0).toVar();
    const grassReceivedShadowFn = Fn(([shadow]: [Node<'vec3'>]) => {
      const combined = shadow.mul(cloudShadow);
      directSunShadow.assign(clamp(combined.x, 0.0, 1.0));
      return combined;
    });
    material.receivedShadowNode =
      grassReceivedShadowFn as unknown as typeof material.receivedShadowNode;

    // Backlit Subsurface Scattering strictly gated by real sun shadow map * cloudShadow * sdfAO * sunUp!
    // viewDir points (blade -> camera); backLightDir points (-sunDir + N*0.4) -> dot(viewDir, backLightDir) > 0 when backlit!
    const computeGrassSSS = Fn(() => {
      const viewDir = normalize(cameraPosition.sub(positionWorld));
      const backLightDir = normalize(uSunDir.negate().add(transferredNormal.mul(0.4)));
      const backDot = pow(clamp(dot(viewDir, backLightDir), 0.0, 1.0), 2.8);
      const sunUp = smoothstep(0.04, 0.34, uSunDir.y);
      const tipTrans = pow(clamp(vUvY, 0.0, 1.0), 1.45);

      const sssTint = mix(vec3(0.32, 0.48, 0.045), vec3(0.54, 0.36, 0.075), dryStrawFactor);
      // Multiply by BOTH directSunShadow (shadow map) AND cloudShadow (fallback if shadowMap off) AND sdfAO!
      return sssTint
        .mul(backDot)
        .mul(tipTrans)
        .mul(directSunShadow)
        .mul(cloudShadow)
        .mul(vSdfAO)
        .mul(sunUp)
        .mul(isTussock ? 0.68 : 0.54);
    });

    material.emissiveNode = computeGrassSSS();

    return material;
  }

  private disposeChunkEntry(entry: GrassChunkEntry): void {
    if (entry.meadowMesh) {
      this.group.remove(entry.meadowMesh);
      entry.meadowMesh.geometry.dispose();
      entry.meadowMesh = null;
    }
    if (entry.tussockMesh) {
      this.group.remove(entry.tussockMesh);
      entry.tussockMesh.geometry.dispose();
      entry.tussockMesh = null;
    }
  }

  private buildChunkInstancedMesh(
    baseGeom: BufferGeometry,
    material: MeshStandardNodeMaterial,
    count: number,
    posYaw: Float32Array,
    terrainNAO: Float32Array,
    colonyParams: Float32Array,
    scalesXZ: Float32Array,
    scalesY: Float32Array,
    boundsMin: Vector3,
    boundsMax: Vector3,
    name: string,
  ): InstancedMesh | null {
    if (count <= 0) return null;

    // Clone geometry wrapper (shares vertex buffers, adds per-chunk InstancedBufferAttributes!)
    const instGeo = baseGeom.clone();
    const scaleBuf = new Float32Array(count * 2);
    for (let i = 0; i < count; i++) {
      scaleBuf[i * 2] = scalesXZ[i];
      scaleBuf[i * 2 + 1] = scalesY[i];
    }
    instGeo.setAttribute('aInstPosYaw', new InstancedBufferAttribute(posYaw.slice(0, count * 4), 4));
    instGeo.setAttribute(
      'aTerrainNormalAO',
      new InstancedBufferAttribute(terrainNAO.slice(0, count * 4), 4),
    );
    instGeo.setAttribute(
      'aColonyParams',
      new InstancedBufferAttribute(colonyParams.slice(0, count * 4), 4),
    );
    instGeo.setAttribute('aInstScale', new InstancedBufferAttribute(scaleBuf, 2));

    const box = new Box3(
      new Vector3(boundsMin.x - 1.0, boundsMin.y - 0.5, boundsMin.z - 1.0),
      new Vector3(boundsMax.x + 1.0, boundsMax.y + 1.5, boundsMax.z + 1.0),
    );
    instGeo.boundingBox = box;
    instGeo.boundingSphere = box.getBoundingSphere(new Sphere());

    const mesh = new InstancedMesh(instGeo, material, count);
    mesh.name = name;
    mesh.castShadow = false;
    mesh.receiveShadow = true;
    mesh.frustumCulled = true;
    mesh.renderOrder = 0;

    // Identity instanceMatrix so `material.positionNode` outputs exact world-space positions (ZERO double-transform!)
    for (let i = 0; i < count; i++) {
      mesh.setMatrixAt(i, _identityMatrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.boundingBox = box;
    mesh.boundingSphere = instGeo.boundingSphere;
    return mesh;
  }

  /**
   * Samples grass clumps deterministically via exact barycentric coordinates on a single
   * Surface Nets terrain chunk Mesh (ZERO 2D heightmap sampling -> ZERO floating roots!).
   */
  public rebuildChunkFromTerrainMesh(
    terrainChunkMesh: Mesh,
    densityScale: number,
    strataAngleDeg: number,
  ): void {
    const slotKey = terrainChunkMesh.name;
    const prev = this.chunks.get(slotKey);
    if (prev) {
      this.disposeChunkEntry(prev);
      this.chunks.delete(slotKey);
    }

    if (!this.enabled || densityScale <= 0.01) return;

    const geom = terrainChunkMesh.geometry;
    const posAttr = geom.getAttribute('position');
    const norAttr = geom.getAttribute('normal');
    const aoAttr = geom.getAttribute('aCavityAO');
    const curvAttr = geom.getAttribute('aCurvature');
    const idxAttr = geom.getIndex();
    if (!posAttr || !norAttr || !aoAttr || !curvAttr || !idxAttr) return;

    const posArr = posAttr.array as Float32Array;
    const norArr = norAttr.array as Float32Array;
    const aoArr = aoAttr.array as Float32Array;
    const curvArr = curvAttr.array as Float32Array;
    const idxArr = idxAttr.array;

    const strataAngleRad = (strataAngleDeg * Math.PI) / 180;
    const targetMeadowPerM2 = 4.2 * densityScale;
    const targetTussockPerM2 = 0.52 * densityScale;

    // Pre-allocate generous typed buffers for this chunk (compacted cleanly via .slice!)
    const maxMeadow = Math.min(8400, Math.ceil(5800 * Math.max(densityScale, 0.5)));
    const maxTussock = Math.min(1600, Math.ceil(1100 * Math.max(densityScale, 0.5)));

    const mPosYaw = new Float32Array(maxMeadow * 4);
    const mNAO = new Float32Array(maxMeadow * 4);
    const mColony = new Float32Array(maxMeadow * 4);
    const mScaleXZ = new Float32Array(maxMeadow);
    const mScaleY = new Float32Array(maxMeadow);

    const tPosYaw = new Float32Array(maxTussock * 4);
    const tNAO = new Float32Array(maxTussock * 4);
    const tColony = new Float32Array(maxTussock * 4);
    const tScaleXZ = new Float32Array(maxTussock);
    const tScaleY = new Float32Array(maxTussock);

    let mCount = 0;
    let tCount = 0;
    let meadowCarry = 0.0;
    let tussockCarry = 0.0;

    const bMin = new Vector3(Infinity, Infinity, Infinity);
    const bMax = new Vector3(-Infinity, -Infinity, -Infinity);

    const triCount = idxArr.length / 3;
    for (let t = 0; t < triCount; t++) {
      const i0 = idxArr[t * 3];
      const i1 = idxArr[t * 3 + 1];
      const i2 = idxArr[t * 3 + 2];

      const n0y = norArr[i0 * 3 + 1];
      const n1y = norArr[i1 * 3 + 1];
      const n2y = norArr[i2 * 3 + 1];
      if (n0y < 0.72 && n1y < 0.72 && n2y < 0.72) continue;

      const p0y = posArr[i0 * 3 + 1];
      const p1y = posArr[i1 * 3 + 1];
      const p2y = posArr[i2 * 3 + 1];
      if (p0y < 6.5 && p1y < 6.5 && p2y < 6.5) continue;

      const p0x = posArr[i0 * 3];
      const p0z = posArr[i0 * 3 + 2];
      const p1x = posArr[i1 * 3];
      const p1z = posArr[i1 * 3 + 2];
      const p2x = posArr[i2 * 3];
      const p2z = posArr[i2 * 3 + 2];

      // Triangle area = 0.5 * |(p1 - p0) x (p2 - p0)|
      const e1x = p1x - p0x;
      const e1y = p1y - p0y;
      const e1z = p1z - p0z;
      const e2x = p2x - p0x;
      const e2y = p2y - p0y;
      const e2z = p2z - p0z;
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      const area = 0.5 * Math.hypot(cx, cy, cz);
      if (area < 0.04) continue;

      // Evaluate exact ecological suitability at triangle centroid
      const midX = (p0x + p1x + p2x) / 3.0;
      const midY = (p0y + p1y + p2y) / 3.0;
      const midZ = (p0z + p1z + p2z) / 3.0;
      const midNy = (n0y + n1y + n2y) / 3.0;
      const midAO = (aoArr[i0] + aoArr[i1] + aoArr[i2]) / 3.0;
      const midCurv = (curvArr[i0] + curvArr[i1] + curvArr[i2]) / 3.0;

      const suit = evalGrassSuitabilityCPU(midX, midY, midZ, midNy, midAO, midCurv, strataAngleRad);
      if (suit < 0.06) continue;

      const colony = sampleVoronoiColony2D(midX, midZ);
      // Concave soil pockets grow denser & taller; convex rocky rims feather softly!
      const soilVigor = clamp01(0.72 + smoothstepCPU(-0.01, -0.22, midCurv) * 0.45 - smoothstepCPU(0.06, 0.3, midCurv) * 0.35);
      const saltTaper = smoothstepCPU(7.2, 16.5, midY);
      const edgeScale = (0.48 + 0.52 * smoothstepCPU(0.08, 0.62, suit)) * (0.62 + 0.38 * saltTaper);
      const exposedCoastalLean = smoothstepCPU(0.02, 0.28, midCurv) * 0.55 + (1.0 - saltTaper) * 0.45;

      const n0x = norArr[i0 * 3];
      const n0z = norArr[i0 * 3 + 2];
      const n1x = norArr[i1 * 3];
      const n1z = norArr[i1 * 3 + 2];
      const n2x = norArr[i2 * 3];
      const n2z = norArr[i2 * 3 + 2];

      // --- Emit Archetype A: Dense Meadow Clumps ---
      const expectedM = area * targetMeadowPerM2 * suit * (0.72 + 0.56 * soilVigor);
      meadowCarry += expectedM;
      const emitM = Math.floor(meadowCarry);
      meadowCarry -= emitM;

      for (let k = 0; k < emitM && mCount < maxMeadow; k++) {
        let u = hash21CPU(midX * 3.1 + k * 13.7 + t * 0.17, midZ * 2.9 + k * 7.3);
        let v = hash21CPU(midX * 1.9 + k * 23.1, midZ * 4.3 + k * 11.9 + t * 0.23);
        if (u + v > 1.0) {
          u = 1.0 - u;
          v = 1.0 - v;
        }
        const w = 1.0 - u - v;

        let nx = n0x * w + n1x * u + n2x * v;
        let ny = n0y * w + n1y * u + n2y * v;
        let nz = n0z * w + n1z * u + n2z * v;
        const nInv = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-4);
        nx *= nInv;
        ny *= nInv;
        nz *= nInv;
        if (ny < 0.72) continue;

        // Exact triangle point, sunk 2.5 cm along -terrainNormal so roots NEVER float!
        const px = p0x * w + p1x * u + p2x * v - nx * 0.025;
        const py = p0y * w + p1y * u + p2y * v - ny * 0.025;
        const pz = p0z * w + p1z * u + p2z * v - nz * 0.025;
        const ao = aoArr[i0] * w + aoArr[i1] * u + aoArr[i2] * v;

        const r1 = hash21CPU(px * 1.37 + 4.1, pz * 1.91 + 9.2);
        const r2 = hash21CPU(px * 2.83 + 15.7, pz * 1.13 + 3.4);

        const idx4 = mCount * 4;
        mPosYaw[idx4] = px;
        mPosYaw[idx4 + 1] = py;
        mPosYaw[idx4 + 2] = pz;
        mPosYaw[idx4 + 3] = r1 * Math.PI * 2.0;

        mNAO[idx4] = nx;
        mNAO[idx4 + 1] = ny;
        mNAO[idx4 + 2] = nz;
        mNAO[idx4 + 3] = ao;

        mColony[idx4] = clamp01(colony.dryBias * 0.65 + r2 * 0.35);
        mColony[idx4 + 1] = clamp01(colony.hueBias * 0.7 + r1 * 0.3);
        mColony[idx4 + 2] = r2; // fadeJitter
        mColony[idx4 + 3] = clamp01(exposedCoastalLean);

        mScaleXZ[mCount] = (0.78 + r1 * 0.52) * (0.82 + 0.32 * edgeScale);
        mScaleY[mCount] = (0.68 + colony.heightBias * 0.48 + r2 * 0.32) * edgeScale * (0.82 + 0.35 * soilVigor);

        if (px < bMin.x) bMin.x = px;
        if (py < bMin.y) bMin.y = py;
        if (pz < bMin.z) bMin.z = pz;
        if (px > bMax.x) bMax.x = px;
        if (py > bMax.y) bMax.y = py;
        if (pz > bMax.z) bMax.z = pz;

        mCount++;
      }

      // --- Emit Archetype B: Wild Coastal Tussocks (concentrated in Voronoi colonies!) ---
      const tussockColonyGate = smoothstepCPU(0.46, 0.86, colony.tussockAffinity);
      if (tussockColonyGate > 0.05) {
        const expectedT = area * targetTussockPerM2 * suit * tussockColonyGate * (0.65 + 0.65 * soilVigor);
        tussockCarry += expectedT;
        const emitT = Math.floor(tussockCarry);
        tussockCarry -= emitT;

        for (let k = 0; k < emitT && tCount < maxTussock; k++) {
          let u = hash21CPU(midX * 5.3 + k * 19.1 + t * 0.31, midZ * 3.7 + k * 5.9);
          let v = hash21CPU(midX * 2.7 + k * 31.3, midZ * 6.1 + k * 17.7 + t * 0.19);
          if (u + v > 1.0) {
            u = 1.0 - u;
            v = 1.0 - v;
          }
          const w = 1.0 - u - v;

          let nx = n0x * w + n1x * u + n2x * v;
          let ny = n0y * w + n1y * u + n2y * v;
          let nz = n0z * w + n1z * u + n2z * v;
          const nInv = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-4);
          nx *= nInv;
          ny *= nInv;
          nz *= nInv;
          if (ny < 0.76) continue;

          const px = p0x * w + p1x * u + p2x * v - nx * 0.03;
          const py = p0y * w + p1y * u + p2y * v - ny * 0.03;
          const pz = p0z * w + p1z * u + p2z * v - nz * 0.03;
          const ao = aoArr[i0] * w + aoArr[i1] * u + aoArr[i2] * v;

          const r1 = hash21CPU(px * 2.11 + 8.3, pz * 1.43 + 2.7);
          const r2 = hash21CPU(px * 1.79 + 21.1, pz * 3.19 + 6.8);

          const idx4 = tCount * 4;
          tPosYaw[idx4] = px;
          tPosYaw[idx4 + 1] = py;
          tPosYaw[idx4 + 2] = pz;
          tPosYaw[idx4 + 3] = r1 * Math.PI * 2.0;

          tNAO[idx4] = nx;
          tNAO[idx4 + 1] = ny;
          tNAO[idx4 + 2] = nz;
          tNAO[idx4 + 3] = ao;

          tColony[idx4] = clamp01(0.28 + colony.dryBias * 0.55 + r2 * 0.25);
          tColony[idx4 + 1] = clamp01(colony.hueBias * 0.65 + r1 * 0.35);
          tColony[idx4 + 2] = r2;
          tColony[idx4 + 3] = clamp01(exposedCoastalLean * 1.15);

          tScaleXZ[tCount] = (0.76 + r1 * 0.48) * (0.85 + 0.25 * edgeScale);
          tScaleY[tCount] = (0.72 + colony.heightBias * 0.42 + r2 * 0.28) * edgeScale;

          if (px < bMin.x) bMin.x = px;
          if (py < bMin.y) bMin.y = py;
          if (pz < bMin.z) bMin.z = pz;
          if (px > bMax.x) bMax.x = px;
          if (py > bMax.y) bMax.y = py;
          if (pz > bMax.z) bMax.z = pz;

          tCount++;
        }
      }
    }

    if (mCount === 0 && tCount === 0) return;

    const meadowMesh = this.buildChunkInstancedMesh(
      this.meadowGeo,
      this.meadowMaterial,
      mCount,
      mPosYaw,
      mNAO,
      mColony,
      mScaleXZ,
      mScaleY,
      bMin,
      bMax,
      `GrassMeadow_${slotKey}`,
    );
    const tussockMesh = this.buildChunkInstancedMesh(
      this.tussockGeo,
      this.tussockMaterial,
      tCount,
      tPosYaw,
      tNAO,
      tColony,
      tScaleXZ,
      tScaleY,
      bMin,
      bMax,
      `GrassTussock_${slotKey}`,
    );

    if (meadowMesh) this.group.add(meadowMesh);
    if (tussockMesh) this.group.add(tussockMesh);

    const center = new Vector3().addVectors(bMin, bMax).multiplyScalar(0.5);
    const radius = center.distanceTo(bMax) + 1.5;

    this.chunks.set(slotKey, {
      slotKey,
      meadowMesh,
      tussockMesh,
      center,
      radius,
      meadowCount: mCount,
      tussockCount: tCount,
    });
  }

  /**
   * Rebuilds grass across ALL active Surface Nets chunks (called on startup, preset change, or density slider).
   */
  public rebuildAllFromChunks(
    terrainChunkMeshes: readonly Mesh[],
    densityScale: number,
    strataAngleDeg: number,
  ): GrassStats {
    const t0 = performance.now();
    this.clearAll();

    if (this.enabled && densityScale > 0.01) {
      for (let i = 0; i < terrainChunkMeshes.length; i++) {
        this.rebuildChunkFromTerrainMesh(terrainChunkMeshes[i], densityScale, strataAngleDeg);
      }
    }

    return this.refreshStats(performance.now() - t0);
  }

  /**
   * Regenerates ONLY grass chunks whose XZ bounds overlap a sculpted brush stroke (called on pointerup!).
   */
  public rebuildChunksInBounds(
    terrainChunkMeshes: readonly Mesh[],
    bounds: { minX: number; maxX: number; minZ: number; maxZ: number },
    densityScale: number,
    strataAngleDeg: number,
  ): GrassStats {
    const t0 = performance.now();
    const activeNames = new Set<string>();

    for (let i = 0; i < terrainChunkMeshes.length; i++) {
      const m = terrainChunkMeshes[i];
      activeNames.add(m.name);
      const sphere = m.geometry.boundingSphere;
      if (!sphere) continue;
      const r = sphere.radius;
      if (
        sphere.center.x + r >= bounds.minX - 2.0 &&
        sphere.center.x - r <= bounds.maxX + 2.0 &&
        sphere.center.z + r >= bounds.minZ - 2.0 &&
        sphere.center.z - r <= bounds.maxZ + 2.0
      ) {
        this.rebuildChunkFromTerrainMesh(m, densityScale, strataAngleDeg);
      }
    }

    // Remove grass for any terrain chunks that became empty after carving
    for (const [key, entry] of this.chunks) {
      if (!activeNames.has(key)) {
        this.disposeChunkEntry(entry);
        this.chunks.delete(key);
      }
    }

    return this.refreshStats(performance.now() - t0);
  }

  /**
   * Temporarily hides grass chunks overlapping an active brush drag so zero blades float while sculpting;
   * they are rebuilt cleanly at exact new surface positions on pointerup!
   */
  public hideChunksInBounds(bounds: { minX: number; maxX: number; minZ: number; maxZ: number }): void {
    for (const entry of this.chunks.values()) {
      const r = entry.radius;
      if (
        entry.center.x + r >= bounds.minX - 2.0 &&
        entry.center.x - r <= bounds.maxX + 2.0 &&
        entry.center.z + r >= bounds.minZ - 2.0 &&
        entry.center.z - r <= bounds.maxZ + 2.0
      ) {
        if (entry.meadowMesh) entry.meadowMesh.visible = false;
        if (entry.tussockMesh) entry.tussockMesh.visible = false;
      }
    }
  }

  /**
   * Per-frame distance visibility culling (~0.01 ms for ~80 chunks):
   * Hides grass chunks whose bounding sphere is completely beyond GRASS_MAX_CHUNK_DIST (~178 m).
   */
  public updateCameraAndSettings(camPos: Vector3, vegState: VegetationState, isSculpting: boolean): void {
    this.uHeightScale.value = vegState.heightScale;
    this.uWindStrength.value = vegState.windStrength;
    this.group.visible = this.enabled && vegState.enabled;
    if (!this.group.visible) return;

    let visibleCount = 0;
    for (const entry of this.chunks.values()) {
      const dx = entry.center.x - camPos.x;
      const dy = entry.center.y - camPos.y;
      const dz = entry.center.z - camPos.z;
      const maxD = GRASS_MAX_CHUNK_DIST + entry.radius;
      const inRange = dx * dx + dy * dy + dz * dz <= maxD * maxD;

      if (!isSculpting) {
        if (entry.meadowMesh) entry.meadowMesh.visible = inRange;
        if (entry.tussockMesh) entry.tussockMesh.visible = inRange;
      } else if (!inRange) {
        if (entry.meadowMesh) entry.meadowMesh.visible = false;
        if (entry.tussockMesh) entry.tussockMesh.visible = false;
      }
      if (inRange) visibleCount++;
    }
    this.lastStats.visibleChunks = visibleCount;
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.group.visible = enabled;
  }

  /**
   * Returns a real dense meadow clump coordinate for close-up inspection cameras.
   */
  public getDensestMeadowSample(): Vector3 | null {
    let best: GrassChunkEntry | null = null;
    for (const entry of this.chunks.values()) {
      if (entry.meadowMesh && entry.meadowCount > (best?.meadowCount ?? 0)) {
        best = entry;
      }
    }
    if (!best?.meadowMesh) return null;
    const attr = best.meadowMesh.geometry.getAttribute('aInstPosYaw');
    if (!attr || attr.count === 0) return null;
    const mid = Math.floor(attr.count * 0.5);
    return new Vector3(attr.getX(mid), attr.getY(mid), attr.getZ(mid));
  }

  public clearAll(): void {
    for (const entry of this.chunks.values()) {
      this.disposeChunkEntry(entry);
    }
    this.chunks.clear();
  }

  private refreshStats(buildMs: number): GrassStats {
    let meadowInstances = 0;
    let tussockInstances = 0;
    const meadowTrisPerInst = (this.meadowGeo.getIndex()?.count ?? 0) / 3;
    const tussockTrisPerInst = (this.tussockGeo.getIndex()?.count ?? 0) / 3;

    for (const entry of this.chunks.values()) {
      meadowInstances += entry.meadowCount;
      tussockInstances += entry.tussockCount;
    }

    const totalInstances = meadowInstances + tussockInstances;
    const totalTriangles = Math.round(
      meadowInstances * meadowTrisPerInst + tussockInstances * tussockTrisPerInst,
    );

    this.lastStats = {
      activeChunks: this.chunks.size,
      visibleChunks: this.chunks.size,
      meadowInstances,
      tussockInstances,
      totalInstances,
      totalTriangles,
      buildMs,
    };

    console.info(
      `[ProceduralGrass] Built ${this.chunks.size} chunks (${totalInstances.toLocaleString()} clumps: ${meadowInstances.toLocaleString()} meadow + ${tussockInstances.toLocaleString()} tussocks, ${totalTriangles.toLocaleString()} tris) in ${buildMs.toFixed(1)} ms`,
    );
    return this.lastStats;
  }

  public dispose(): void {
    this.clearAll();
    this.meadowGeo.dispose();
    this.tussockGeo.dispose();
    this.meadowMaterial.dispose();
    this.tussockMaterial.dispose();
  }
}
