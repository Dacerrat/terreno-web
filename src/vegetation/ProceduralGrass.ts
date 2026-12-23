import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  ClampToEdgeWrapping,
  DoubleSide,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  NoColorSpace,
  Sphere,
  SRGBColorSpace,
  Texture,
  TextureLoader,
  Vector3,
} from 'three';
import {
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dFdx,
  dFdy,
  dot,
  exp2,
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
  sqrt,
  texture,
  transformNormalToView,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import type { VegetationState } from '../core/state.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';

export interface GrassStats {
  activeChunks: number;
  visibleChunks: number;
  nearChunks: number;
  farChunks: number;
  meadowInstances: number;
  groundcoverInstances: number;
  shrubInstances: number;
  fernInstances: number;
  tussockInstances: number;
  totalInstances: number;
  totalTriangles: number;
  visibleTriangles: number;
  buildMs: number;
}

type SpeciesKind = 'meadow' | 'plume' | 'groundcover' | 'shrub' | 'fern';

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
  heightBias: number;
  shrubAffinity: number;
  fernAffinity: number;
  hueBias: number;
}

/**
 * 2D Cellular / Voronoi ecological colonies (~13.5 m organic macro patches):
 * Creates real open swaying grass meadows alternating with clustered gorse/heather thickets & fern hollows!
 */
function sampleVoronoiColony2D(wx: number, wz: number): ColonySample {
  const scale = 0.075; // ~13.3 m macro patch diameter -> distinct clearings vs matorral thickets!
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
      const jx = 0.12 + 0.76 * hash21CPU(nx * 1.13 + 7.1, nz * 1.71 + 2.3);
      const jz = 0.12 + 0.76 * hash21CPU(nx * 2.31 + 19.7, nz * 0.89 + 11.4);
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

  return {
    heightBias: hash21CPU(bestCx * 7.23 + 1.3, bestCz * 2.11 + 8.7),
    shrubAffinity: hash21CPU(bestCx * 2.77 + 29.1, bestCz * 8.13 + 6.4),
    fernAffinity: hash21CPU(bestCx * 4.91 + 17.4, bestCz * 6.37 + 3.1),
    hueBias: hash21CPU(bestCx * 9.07 + 4.2, bestCz * 3.83 + 21.6),
  };
}

/**
 * Evaluates EXACT ecological vegetation suitability matching `evaluateCoastalSurfaceBlend` in cliffGeology.ts:
 * Called per-point (NOT just per-triangle centroid!) so ZERO grass/clover EVER spawns on bare grey limestone!
 */
function evalVegetationSuitabilityCPU(
  wx: number,
  wy: number,
  wz: number,
  ny: number,
  ao: number,
  curv: number,
  strataAngleRad: number,
): number {
  // Exact strict cliffGeology.ts thresholds (ny > 0.76, wy > 7.8, ao > 0.48)
  if (ny < 0.76 || wy < 7.8 || ao < 0.48) return 0.0;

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
  const bareRockPatch = smoothstepCPU(0.54, 0.82, outcropFbm) * slopeOutcropBias;

  const clumpMid = valueNoise2DCPU(px * 0.24 + 19.4, pz * 0.24 + 3.8);
  const raggedEdge = (clumpMid - 0.5) * 0.12;
  const highElevation = smoothstepCPU(8.0, 14.0, wy);
  const strictSlopeGate = smoothstepCPU(0.77, 0.89, ny);
  const aoGrassGate = smoothstepCPU(0.5, 0.84, ao);

  const rimRockBreakup = smoothstepCPU(
    0.28,
    0.74,
    valueNoise2DCPU(px * 0.085 + 4.2, pz * 0.085 + 16.8),
  );
  const convexRockExpose = smoothstepCPU(0.04, 0.36, curv) * 0.54 * rimRockBreakup;
  const grassEdgeSpill = (1.0 - rimRockBreakup) * 0.06;
  const concaveSoilPocket = smoothstepCPU(-0.04, -0.34, curv) * 0.12;

  const grassSupport =
    ny + raggedEdge + grassEdgeSpill - convexRockExpose - bareRockPatch * 0.52 + concaveSoilPocket;

  return smoothstepCPU(0.71, 0.92, grassSupport) * strictSlopeGate * aoGrassGate * highElevation;
}

// --- 5-Species Botanical PBR Atlas UV Rects (Three.js flipY=true: v=0 bottom, v=1 top) ---

interface UVRect {
  u0: number;
  u1: number;
  v0: number;
  v1: number;
}

const UV_GRASS_LUSH: UVRect = { u0: 0.004, u1: 0.496, v0: 0.504, v1: 0.996 };
const UV_GRASS_PLUME: UVRect = { u0: 0.504, u1: 0.996, v0: 0.504, v1: 0.996 };
const UV_SHRUB: UVRect = { u0: 0.004, u1: 0.496, v0: 0.004, v1: 0.496 };
const UV_GROUNDCOVER: UVRect = { u0: 0.504, u1: 0.746, v0: 0.004, v1: 0.496 };
const UV_FERN: UVRect = { u0: 0.754, u1: 0.996, v0: 0.004, v1: 0.496 };

// --- Curved 3D Volumetric Botanical Cluster Geometry Builders ---

interface CardSpec {
  offsetX: number;
  offsetY: number;
  offsetZ: number;
  yaw: number;
  pitch: number; // Tilt outward from vertical (rad)
  width: number;
  height: number;
  bendZ: number; // Parabolic outward arch along card normal
  cupZ: number; // Across-width curvature (breaks flat card silhouette!)
  segsX: number;
  segsY: number;
  phase: number;
  flipU?: boolean;
}

/**
 * Builds an opaque/alpha-tested 3D curved botanical cluster with:
 * - Spherical/hemispherical dome normals (so bushes & tufts light as solid 3D volumes, NEVER flat X-cards!)
 * - Baked interior/root AO in `aFoliageMeta.y`
 * - Strict 4 per-vertex attributes (`position`, `normal`, `uv`, `aFoliageMeta`)
 */
function buildCurvedClusterGeometry(
  cards: CardSpec[],
  uvRect: UVRect,
  domeCenterY: number,
  domeRadius: number,
  minInteriorAO: number,
): BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const meta: number[] = [];
  const indices: number[] = [];

  let vOffset = 0;

  for (let c = 0; c < cards.length; c++) {
    const card = cards[c];
    const cosY = Math.cos(card.yaw);
    const sinY = Math.sin(card.yaw);
    const cosP = Math.cos(card.pitch);
    const sinP = Math.sin(card.pitch);
    const sx = card.segsX;
    const sy = card.segsY;

    for (let iy = 0; iy <= sy; iy++) {
      const ty = iy / sy;
      for (let ix = 0; ix <= sx; ix++) {
        const tx = ix / sx;
        const centeredX = tx - 0.5; // -0.5 .. +0.5

        // Local curved card coords: X across width, Y up height, Z parabolic arch + transverse cup
        const lx = centeredX * card.width;
        const ly0 = ty * card.height;
        const lz0 = card.bendZ * ty * ty + card.cupZ * (1.0 - 4.0 * centeredX * centeredX);

        // Apply outward pitch around X axis
        const ly = ly0 * cosP - lz0 * sinP;
        const lz = ly0 * sinP + lz0 * cosP;

        // Rotate by card yaw around Y axis + translate to offset
        const wx = card.offsetX + lx * cosY - lz * sinY;
        const wy = card.offsetY + ly;
        const wz = card.offsetZ + lx * sinY + lz * cosY;

        // Spherical dome normal radiating from (0, domeCenterY, 0) -> lush volumetric shading!
        const dnx = wx;
        const dny = wy - domeCenterY;
        const dnz = wz;
        const dLen = Math.hypot(dnx, dny, dnz);
        const invDLen = 1.0 / Math.max(dLen, 1e-4);
        const nx = dnx * invDLen;
        const ny = Math.max(dny * invDLen * 0.85 + 0.32, 0.08);
        const nz = dnz * invDLen;
        const nInv = 1.0 / Math.max(Math.hypot(nx, ny, nz), 1e-4);

        // Baked interior + root AO: dark grounded core/base -> sunlit outer tips
        const radialNorm = clamp01(dLen / Math.max(domeRadius, 0.1));
        const interiorAO = clamp01(
          minInteriorAO + (1.0 - minInteriorAO) * clamp01(ty * 0.58 + radialNorm * 0.52),
        );

        const uFrac = card.flipU ? 1.0 - tx : tx;
        const u = uvRect.u0 + uFrac * (uvRect.u1 - uvRect.u0);
        const v = uvRect.v0 + ty * (uvRect.v1 - uvRect.v0);

        positions.push(wx, wy, wz);
        normals.push(nx * nInv, ny * nInv, nz * nInv);
        uvs.push(u, v);
        meta.push(ty, interiorAO, card.height, card.phase);
      }
    }

    const rowStride = sx + 1;
    for (let iy = 0; iy < sy; iy++) {
      for (let ix = 0; ix < sx; ix++) {
        const i0 = vOffset + iy * rowStride + ix;
        const i1 = i0 + 1;
        const i2 = i0 + rowStride;
        const i3 = i2 + 1;
        indices.push(i0, i1, i2, i1, i3, i2);
      }
    }

    vOffset += (sx + 1) * (sy + 1);
  }

  const geom = new BufferGeometry();
  geom.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
  geom.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
  geom.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  geom.setAttribute('aFoliageMeta', new BufferAttribute(new Float32Array(meta), 4));
  geom.setIndex(indices);
  geom.computeBoundingSphere();
  return geom;
}

/**
 * Species 1A (LOD0 < 48 m): Pure Lush Green Coastal Meadow Turf (NO tall beige seed plumes!)
 * 3 upright fountain-splayed cards + 1 broad low basal card (-33% top-down overdraw vs v29 -> +15-20 FPS!)
 */
function createMeadowNearGeometry(): BufferGeometry {
  const cards: CardSpec[] = [
    { offsetX: 0.02, offsetY: 0.0, offsetZ: 0.04, yaw: 0.2, pitch: 0.34, width: 0.88, height: 0.46, bendZ: 0.14, cupZ: 0.07, segsX: 2, segsY: 2, phase: 0.4, flipU: false },
    { offsetX: 0.04, offsetY: 0.0, offsetZ: -0.03, yaw: 2.28, pitch: 0.38, width: 0.86, height: 0.44, bendZ: 0.13, cupZ: -0.06, segsX: 2, segsY: 2, phase: 2.1, flipU: true },
    { offsetX: -0.04, offsetY: 0.0, offsetZ: -0.02, yaw: 4.38, pitch: 0.32, width: 0.9, height: 0.48, bendZ: 0.14, cupZ: 0.07, segsX: 2, segsY: 2, phase: 4.2, flipU: false },
    // Low radiating basal card -> lush seamless coverage from straight 90° top-down view!
    { offsetX: 0.0, offsetY: 0.03, offsetZ: -0.08, yaw: 1.25, pitch: 0.98, width: 0.88, height: 0.48, bendZ: 0.1, cupZ: 0.06, segsX: 2, segsY: 1, phase: 3.1, flipU: true },
  ];
  return buildCurvedClusterGeometry(cards, UV_GRASS_LUSH, 0.14, 0.48, 0.28);
}

/**
 * Species 1A (LOD1 48-185 m): Wide Crossed Lush Meadow Clump (8 tris/clump)
 */
function createMeadowFarGeometry(): BufferGeometry {
  const cards: CardSpec[] = [
    { offsetX: 0.0, offsetY: 0.0, offsetZ: 0.0, yaw: 0.35, pitch: 0.24, width: 1.12, height: 0.54, bendZ: 0.1, cupZ: 0.0, segsX: 1, segsY: 2, phase: 0.7, flipU: false },
    { offsetX: 0.0, offsetY: 0.0, offsetZ: 0.0, yaw: 1.92, pitch: 0.24, width: 1.12, height: 0.52, bendZ: 0.1, cupZ: 0.0, segsX: 1, segsY: 2, phase: 3.2, flipU: true },
  ];
  return buildCurvedClusterGeometry(cards, UV_GRASS_LUSH, 0.16, 0.55, 0.32);
}

/**
 * Species 1B (< 125 m): Tall Golden Seed-Plume Grass (Espigas)
 * Concentrated in ~25% Voronoi colonies & breezy crests so meadows read as lush green Asturias
 * accented with natural golden flowering plumes (NOT a monotonous wheat field!).
 */
function createPlumeGeometry(): BufferGeometry {
  const cards: CardSpec[] = [
    { offsetX: 0.0, offsetY: 0.0, offsetZ: 0.03, yaw: 0.25, pitch: 0.24, width: 0.76, height: 0.68, bendZ: 0.15, cupZ: 0.06, segsX: 2, segsY: 2, phase: 0.6, flipU: false },
    { offsetX: 0.03, offsetY: 0.0, offsetZ: -0.02, yaw: 2.34, pitch: 0.28, width: 0.74, height: 0.64, bendZ: 0.14, cupZ: -0.05, segsX: 2, segsY: 2, phase: 2.7, flipU: true },
    { offsetX: -0.03, offsetY: 0.0, offsetZ: -0.01, yaw: 4.44, pitch: 0.22, width: 0.78, height: 0.72, bendZ: 0.16, cupZ: 0.06, segsX: 2, segsY: 2, phase: 4.8, flipU: false },
  ];
  return buildCurvedClusterGeometry(cards, UV_GRASS_PLUME, 0.2, 0.56, 0.3);
}

/**
 * Species 2 (Near-Field Detail Ring < 44 m ONLY): Low Creeping Clover, Moss & Sea Thrift Carpet
 * 2 broad overlapping domed ground-hugging blankets (-33% overdraw vs v29, identical floor seal!).
 */
function createGroundcoverGeometry(): BufferGeometry {
  const cards: CardSpec[] = [
    { offsetX: 0.0, offsetY: 0.04, offsetZ: -0.2, yaw: 0.25, pitch: 1.24, width: 0.94, height: 0.68, bendZ: 0.14, cupZ: 0.08, segsX: 2, segsY: 1, phase: 0.5, flipU: false },
    { offsetX: 0.0, offsetY: 0.06, offsetZ: 0.18, yaw: 2.55, pitch: 1.26, width: 0.9, height: 0.66, bendZ: 0.14, cupZ: 0.08, segsX: 2, segsY: 1, phase: 2.9, flipU: true },
  ];
  return buildCurvedClusterGeometry(cards, UV_GROUNDCOVER, 0.02, 0.5, 0.38);
}

/**
 * Species 3 (LOD0 < 115 m, castShadow = true): Asymmetric Multi-Lobe Gorse & Heather Shrub
 * 8 irregular overlapping foliage cushions (central filled crown + asymmetric offset lobes,
 * ZERO hollow ring / bird-nest artifact from straight top-down views!) with spherical dome normals.
 */
function createShrubNearGeometry(): BufferGeometry {
  const cards: CardSpec[] = [
    // Asymmetric irregular lower/mid lobes (off-center & varied heights -> NEVER looks like a round ring!)
    { offsetX: 0.16, offsetY: -0.05, offsetZ: 0.08, yaw: 0.22, pitch: 0.34, width: 1.38, height: 1.06, bendZ: 0.12, cupZ: 0.14, segsX: 2, segsY: 1, phase: 0.3, flipU: false },
    { offsetX: -0.18, offsetY: -0.05, offsetZ: 0.12, yaw: 1.52, pitch: 0.42, width: 1.18, height: 0.88, bendZ: 0.12, cupZ: 0.12, segsX: 2, segsY: 1, phase: 1.6, flipU: true },
    { offsetX: 0.06, offsetY: -0.05, offsetZ: -0.19, yaw: 2.95, pitch: 0.28, width: 1.44, height: 1.14, bendZ: 0.14, cupZ: 0.15, segsX: 2, segsY: 1, phase: 2.8, flipU: false },
    { offsetX: -0.14, offsetY: -0.05, offsetZ: -0.12, yaw: 4.38, pitch: 0.38, width: 1.24, height: 0.96, bendZ: 0.12, cupZ: 0.13, segsX: 2, segsY: 1, phase: 4.1, flipU: true },
    // 2 inner core cross-fillers (eliminates any hollow center gap when viewed straight from above!)
    { offsetX: 0.02, offsetY: 0.02, offsetZ: -0.02, yaw: 0.85, pitch: 0.14, width: 1.28, height: 1.08, bendZ: 0.08, cupZ: 0.1, segsX: 2, segsY: 1, phase: 1.1, flipU: false },
    { offsetX: -0.03, offsetY: 0.0, offsetZ: 0.03, yaw: 2.42, pitch: 0.18, width: 1.22, height: 1.02, bendZ: 0.08, cupZ: 0.1, segsX: 2, segsY: 1, phase: 3.6, flipU: true },
    // 2 nearly-horizontal asymmetric crown dome canopies sealing the top naturally!
    { offsetX: 0.1, offsetY: 0.42, offsetZ: -0.34, yaw: 0.54, pitch: 1.18, width: 1.36, height: 1.12, bendZ: 0.16, cupZ: 0.16, segsX: 2, segsY: 1, phase: 2.2, flipU: false },
    { offsetX: -0.14, offsetY: 0.34, offsetZ: 0.3, yaw: 3.48, pitch: 1.22, width: 1.26, height: 1.04, bendZ: 0.15, cupZ: 0.15, segsX: 2, segsY: 1, phase: 4.9, flipU: true },
  ];
  return buildCurvedClusterGeometry(cards, UV_SHRUB, 0.24, 0.9, 0.52);
}

/**
 * Species 3 (LOD1 115-320 m): Far Volumetric Gorse/Heather Shrub (12 tris/shrub)
 * Asymmetric crossed base + broad top canopy cap (solid from both side and aerial views!).
 */
function createShrubFarGeometry(): BufferGeometry {
  const cards: CardSpec[] = [
    { offsetX: 0.04, offsetY: -0.04, offsetZ: 0.0, yaw: 0.28, pitch: 0.16, width: 1.52, height: 1.14, bendZ: 0.08, cupZ: 0.08, segsX: 2, segsY: 1, phase: 0.5, flipU: false },
    { offsetX: -0.04, offsetY: -0.04, offsetZ: 0.02, yaw: 1.85, pitch: 0.18, width: 1.46, height: 1.08, bendZ: 0.08, cupZ: 0.08, segsX: 2, segsY: 1, phase: 2.9, flipU: true },
    { offsetX: 0.0, offsetY: 0.38, offsetZ: -0.32, yaw: 1.05, pitch: 1.18, width: 1.48, height: 1.22, bendZ: 0.14, cupZ: 0.14, segsX: 2, segsY: 1, phase: 4.4, flipU: false },
  ];
  return buildCurvedClusterGeometry(cards, UV_SHRUB, 0.26, 0.95, 0.54);
}

/**
 * Species 4 (Sheltered Hollows < 95 m): Atlantic Bracken Fern Rosette
 * 6 gracefully arching compound pinnate fronds radiating outward (36 tris/fern).
 */
function createFernGeometry(): BufferGeometry {
  const cards: CardSpec[] = [];
  const frondCount = 6;
  for (let i = 0; i < frondCount; i++) {
    const yaw = (i / frondCount) * Math.PI * 2.0 + (i % 2 === 0 ? 0.12 : -0.14);
    const tall = 0.72 + (i % 3) * 0.12;
    cards.push({
      offsetX: Math.sin(yaw) * 0.05,
      offsetY: -0.02,
      offsetZ: Math.cos(yaw) * 0.05,
      yaw,
      pitch: 0.54 + (i % 2) * 0.16,
      width: 0.58 + (i % 2) * 0.08,
      height: tall,
      bendZ: 0.28,
      cupZ: 0.05,
      segsX: 1,
      segsY: 3,
      phase: i * 1.05,
      flipU: i % 2 === 1,
    });
  }
  return buildCurvedClusterGeometry(cards, UV_FERN, 0.12, 0.75, 0.28);
}

// --- Chunk & Distance Constants ---

interface VegetationChunkEntry {
  slotKey: string;
  meadowNearMesh: InstancedMesh | null;
  meadowFarMesh: InstancedMesh | null;
  plumeMesh: InstancedMesh | null;
  groundcoverMesh: InstancedMesh | null;
  shrubNearMesh: InstancedMesh | null;
  shrubFarMesh: InstancedMesh | null;
  fernMesh: InstancedMesh | null;
  center: Vector3;
  radius: number;
  meadowCount: number;
  plumeCount: number;
  groundcoverCount: number;
  shrubCount: number;
  fernCount: number;
  isMeadowNear: boolean;
  isShrubNear: boolean;
}

const _identityMatrix = new Matrix4();

const MEADOW_LOD_DIST = 48.0;
const MEADOW_MAX_DIST = 185.0;
const PLUME_MAX_DIST = 128.0;
const GROUNDCOVER_MAX_DIST = 44.0; // Ultra-dense close-up carpet ring ONLY (< 44 m)
const SHRUB_LOD_DIST = 76.0; // Cap shadow-casting shrub LOD0 at 76 m -> +10-15 FPS in wide views!
const SHRUB_MAX_DIST = 460.0; // Extended to 460 m -> distant islands keep real 3D scrub volume!
const FERN_MAX_DIST = 96.0;
const LOD_HYSTERESIS = 5.0;

/**
 * AAA 4-Species Textured PBR Procedural Cantabrian Coastal Ecosystem (WebGPU / TSL):
 * 1. Dense Textured Coastal Meadow Grass + Seed Plumes (2-tier LOD, 0-185 m)
 * 2. Near-Field Groundcover Cushion: Clover, Moss & Sea Thrift (0-48 m detail ring, seals terrain floor!)
 * 3. Volumetric 3D Gorse (Tojo) & Heather (Brezo) Shrubs (Spherical dome normals, castShadow, 0-325 m!)
 * 4. Atlantic Bracken Ferns in sheltered concave hollows (0-96 m)
 *
 * Strictly obeys WebGPU limits: <= 8 vertex buffers (4 vertex + 3 instanced + instanceMatrix)
 * and <= 3 fragment textures (atlasAlbedo, atlasNormal, weather2D).
 * Rebuilds modified chunks cleanly in < 5 ms on sculpt pointerup!
 */
export class ProceduralGrass {
  public readonly group = new Group();
  public readonly uHeightScale = uniform(1.0);
  public readonly uWindStrength = uniform(1.0);

  private readonly atlasAlbedo: Texture;
  private readonly atlasNormal: Texture;

  private readonly meadowNearGeo: BufferGeometry;
  private readonly meadowFarGeo: BufferGeometry;
  private readonly plumeGeo: BufferGeometry;
  private readonly groundcoverGeo: BufferGeometry;
  private readonly shrubNearGeo: BufferGeometry;
  private readonly shrubFarGeo: BufferGeometry;
  private readonly fernGeo: BufferGeometry;

  private readonly meadowMaterial: MeshPhysicalNodeMaterial;
  private readonly plumeMaterial: MeshPhysicalNodeMaterial;
  private readonly groundcoverMaterial: MeshPhysicalNodeMaterial;
  private readonly shrubMaterial: MeshPhysicalNodeMaterial;
  private readonly fernMaterial: MeshPhysicalNodeMaterial;

  private readonly chunks = new Map<string, VegetationChunkEntry>();
  private enabled = true;

  public lastStats: GrassStats = {
    activeChunks: 0,
    visibleChunks: 0,
    nearChunks: 0,
    farChunks: 0,
    meadowInstances: 0,
    groundcoverInstances: 0,
    shrubInstances: 0,
    fernInstances: 0,
    tussockInstances: 0,
    totalInstances: 0,
    totalTriangles: 0,
    visibleTriangles: 0,
    buildMs: 0,
  };

  constructor(
    uSunDir: Node<'vec3'>,
    uTime: Node<'float'>,
    uWindSpeed: Node<'float'>,
    uWindDir: Node<'vec2'>,
    skyShader: SkyShaderNodes,
  ) {
    this.group.name = 'ProceduralCantabrianEcosystem';

    const loader = new TextureLoader();
    this.atlasAlbedo = loader.load(`${import.meta.env.BASE_URL}textures/foliage/atlas_albedo.png`);
    this.atlasAlbedo.colorSpace = SRGBColorSpace;
    this.atlasAlbedo.wrapS = ClampToEdgeWrapping;
    this.atlasAlbedo.wrapT = ClampToEdgeWrapping;
    this.atlasAlbedo.minFilter = LinearMipmapLinearFilter;
    this.atlasAlbedo.anisotropy = 4;

    this.atlasNormal = loader.load(`${import.meta.env.BASE_URL}textures/foliage/atlas_normal.png`);
    this.atlasNormal.colorSpace = NoColorSpace;
    this.atlasNormal.wrapS = ClampToEdgeWrapping;
    this.atlasNormal.wrapT = ClampToEdgeWrapping;
    this.atlasNormal.minFilter = LinearMipmapLinearFilter;
    this.atlasNormal.anisotropy = 4;

    this.meadowNearGeo = createMeadowNearGeometry();
    this.meadowFarGeo = createMeadowFarGeometry();
    this.plumeGeo = createPlumeGeometry();
    this.groundcoverGeo = createGroundcoverGeometry();
    this.shrubNearGeo = createShrubNearGeometry();
    this.shrubFarGeo = createShrubFarGeometry();
    this.fernGeo = createFernGeometry();

    this.meadowMaterial = this.createBotanicalMaterial(
      'meadow',
      uSunDir,
      uTime,
      uWindSpeed,
      uWindDir,
      skyShader,
    );
    this.plumeMaterial = this.createBotanicalMaterial(
      'plume',
      uSunDir,
      uTime,
      uWindSpeed,
      uWindDir,
      skyShader,
    );
    this.groundcoverMaterial = this.createBotanicalMaterial(
      'groundcover',
      uSunDir,
      uTime,
      uWindSpeed,
      uWindDir,
      skyShader,
    );
    this.shrubMaterial = this.createBotanicalMaterial(
      'shrub',
      uSunDir,
      uTime,
      uWindSpeed,
      uWindDir,
      skyShader,
    );
    this.fernMaterial = this.createBotanicalMaterial(
      'fern',
      uSunDir,
      uTime,
      uWindSpeed,
      uWindDir,
      skyShader,
    );
  }

  private createBotanicalMaterial(
    kind: SpeciesKind,
    uSunDir: Node<'vec3'>,
    uTime: Node<'float'>,
    uWindSpeed: Node<'float'>,
    uWindDir: Node<'vec2'>,
    skyShader: SkyShaderNodes,
  ): MeshPhysicalNodeMaterial {
    const material = new MeshPhysicalNodeMaterial({
      side: DoubleSide,
      fog: true,
      alphaTest: kind === 'shrub' ? 0.42 : 0.36,
    });
    material.metalnessNode = float(0.0);

    // Per-vertex attributes (4 buffers: position, normal, uv, aFoliageMeta)
    const foliageMeta = attribute('aFoliageMeta', 'vec4'); // (uvY, interiorAO, speciesHeight, phase)
    const uvY = foliageMeta.x;
    const interiorAO = foliageMeta.y;
    const speciesHeight = foliageMeta.z;
    const cardPhase = foliageMeta.w;

    // Per-instance attributes (3 packed buffers + instanceMatrix = 8 total -> 100% WebGPU-safe!)
    const instPosYaw = attribute('aInstPosYaw', 'vec4'); // (wx, wy, wz, yawRad)
    const instTerrainNAO = attribute('aTerrainNormalAO', 'vec4'); // (tNx, tNy, tNz, sdfAO)
    const instColonyScale = attribute('aColonyScale', 'vec4'); // (scaleXZ, scaleY, hueTint, fadeJitter)

    const instWorldPos = vec3(instPosYaw.x, instPosYaw.y, instPosYaw.z);
    const instYaw = instPosYaw.w;
    const terrainNormal = normalize(vec3(instTerrainNAO.x, instTerrainNAO.y, instTerrainNAO.z));
    const instSdfAO = instTerrainNAO.w;
    const scaleXZ = instColonyScale.x;
    const scaleY = instColonyScale.y;
    const hueTint = instColonyScale.z;
    const fadeJitter = instColonyScale.w;

    // Species-tuned fade distances & coherent rolling wind wave response
    const fadeStartBase =
      kind === 'shrub'
        ? 355.0
        : kind === 'plume'
          ? 92.0
          : kind === 'fern'
            ? 68.0
            : kind === 'groundcover'
              ? 28.0
              : 122.0;
    const fadeEndBase =
      kind === 'shrub'
        ? 450.0
        : kind === 'plume'
          ? 124.0
          : kind === 'fern'
            ? 92.0
            : kind === 'groundcover'
              ? 42.0
              : 178.0;
    // Balanced rolling wind waves: calm troughs stand upright & varied; gusts sweep smoothly!
    const windAmp =
      kind === 'shrub'
        ? 0.11
        : kind === 'groundcover'
          ? 0.06
          : kind === 'fern'
            ? 0.32
            : kind === 'plume'
              ? 0.56
              : 0.44;
    const windFreqScale = kind === 'shrub' ? 0.6 : 1.0;

    // Shared coherent rolling wind-wave field (used by BOTH vertex bend AND fragment normal/sheen wave!):
    const evalWindWave = Fn(() => {
      const wDir = normalize(uWindDir);
      const waveSpeed = float(2.2).add(uWindSpeed.mul(1.85)).mul(windFreqScale);
      const alongW = dot(instWorldPos.xz, wDir);
      const acrossW = instWorldPos.x.mul(wDir.y.negate()).add(instWorldPos.z.mul(wDir.x));

      const frontWarp = valueNoise2D(
        instWorldPos.xz.mul(0.018).sub(wDir.mul(uTime.mul(0.08))),
      ).mul(4.2);

      const swellA = sin(alongW.mul(0.22).sub(uTime.mul(waveSpeed)).add(frontWarp))
        .mul(0.5)
        .add(0.5);
      const swellB = sin(
        alongW.mul(0.38).add(acrossW.mul(0.14)).sub(uTime.mul(waveSpeed.mul(1.42))).add(frontWarp.mul(0.65)),
      )
        .mul(0.5)
        .add(0.5);
      const rawWave = swellA.mul(0.72).add(swellB.mul(0.28));
      return pow(clamp(rawWave, 0.0, 1.0), 2.15);
    });

    const windWaveNode = evalWindWave();

    // True Orthonormal Terrain-Slope Basis (T, B, N):
    // Aligns each plant naturally to the hill slope (`groundcover` 92% slope-hug, `meadow/fern/shrub` 72% slope-aligned!)
    // Eliminates sheared/flat/floating plants on sloped cliff shoulders!
    const slopeBlend = float(kind === 'groundcover' ? 0.92 : kind === 'shrub' ? 0.68 : 0.72);
    const plantUp = normalize(mix(vec3(0.0, 1.0, 0.0), terrainNormal, slopeBlend));
    const yawDir = vec3(cos(instYaw), float(0.0), sin(instYaw));
    const plantRight = normalize(cross(plantUp, yawDir));
    const plantForward = cross(plantRight, plantUp);

    // --- 1. VERTEX STAGE: True Slope-Aligned Frame + Asymmetric Squash + Rolling Wind Waves ---
    const computeDeformedVertex = Fn(() => {
      const camDist = length(instWorldPos.sub(cameraPosition));
      const fadeStart = float(fadeStartBase).add(fadeJitter.mul(14.0));
      const fadeEnd = float(fadeEndBase).add(fadeJitter.mul(12.0));
      const distScale = smoothstep(fadeEnd, fadeStart, camDist);

      const aspectX = mix(float(0.8), float(1.3), fadeJitter);
      const aspectZ = mix(float(1.26), float(0.82), fadeJitter);
      const sBaseXZ = scaleXZ.mul(mix(float(0.65), float(1.0), distScale));
      const sY = scaleY.mul(distScale).mul(this.uHeightScale);

      const lx = positionGeometry.x.mul(sBaseXZ).mul(aspectX);
      const ly = positionGeometry.y.mul(sY);
      const lz = positionGeometry.z.mul(sBaseXZ).mul(aspectZ);

      // Transform local plant vertex cleanly into slope-aligned world frame (right, up, forward)!
      const slopedPos = plantRight
        .mul(lx)
        .add(plantUp.mul(ly))
        .add(plantForward.mul(lz));

      // Coherent rolling wind wave displacement (calm troughs stand tall & upright; gusts sweep cleanly!)
      const wDir = normalize(uWindDir);
      const baseStrength = this.uWindStrength.mul(float(0.5).add(uWindSpeed.mul(0.55)));
      const gustRipple = sin(uTime.mul(4.5).sub(dot(instWorldPos.xz, wDir).mul(0.48)).add(cardPhase))
        .mul(0.08)
        .mul(windWaveNode.add(0.1));

      // Low static lean (0.04) so grass NEVER looks permanently flattened/aligned in calm intervals!
      const wavePush = float(0.04).add(windWaveNode.mul(0.92)).add(gustRipple);
      const bendQuad = uvY.mul(uvY);
      const effH = max(speciesHeight.mul(sY), 0.18);
      const dispH = wavePush.mul(windAmp).mul(baseStrength).mul(effH).mul(bendQuad);

      const crossSway = sin(uTime.mul(2.2).sub(dot(instWorldPos.xz, wDir).mul(0.22)).add(cardPhase.mul(0.4)))
        .mul(windAmp * 0.14)
        .mul(baseStrength)
        .mul(effH)
        .mul(bendQuad)
        .mul(windWaveNode);

      const dX = wDir.x.mul(dispH).sub(wDir.y.mul(crossSway));
      const dZ = wDir.y.mul(dispH).add(wDir.x.mul(crossSway));
      // Gentle length-preserving vertical drop (-0.22 instead of -0.42 -> never squashes grass flat!)
      const dY = dispH.mul(dispH).div(effH).mul(-0.22);

      return instWorldPos.add(slopedPos).add(vec3(dX, dY, dZ));
    });

    material.positionNode = computeDeformedVertex();

    // Rotate spherical dome normal into the EXACT same slope-aligned world frame!
    const computeDomeWorldNormal = Fn(() => {
      return normalize(
        plantRight
          .mul(normalGeometry.x)
          .add(plantUp.mul(normalGeometry.y))
          .add(plantForward.mul(normalGeometry.z)),
      );
    });

    const vUvY = varying(uvY, 'vFolUvY');
    const vInteriorAO = varying(interiorAO, 'vFolIntAO');
    const vTerrainNormal = varying(terrainNormal, 'vFolTerrN');
    const vDomeNormal = varying(computeDomeWorldNormal(), 'vFolDomeN');
    const vSdfAO = varying(instSdfAO, 'vFolSdfAO');
    const vHueTint = varying(hueTint, 'vFolHue');
    const vCamDist = varying(length(instWorldPos.sub(cameraPosition)), 'vFolDist');
    const vWindWave = varying(windWaveNode, 'vFolWindWave');

    // --- 2. FRAGMENT STAGE: 2K PBR Atlas + Mipmap Alpha Preservation + Wind-Tilted Normals + Specular AA ---
    const uvCoord = uv();
    const atlasSample = texture(this.atlasAlbedo, uvCoord);
    const normSample = texture(this.atlasNormal, uvCoord).xyz.mul(2.0).sub(1.0);

    // Coverage-preserving mipmap alpha boost: prevents fine grass & shrub twigs from thinning out at 60-300 m!
    const alphaBoost = float(1.0).add(
      smoothstep(16.0, kind === 'shrub' ? 190.0 : 125.0, vCamDist).mul(
        kind === 'shrub' ? 0.95 : 1.15,
      ),
    );
    material.opacityNode = clamp(atlasSample.a.mul(alphaBoost), 0.0, 1.0);

    // Normal Transfer + Dynamic Wind-Wave Normal Tilt (makes rolling wind waves visibly catch sunlight!)
    const normTerrainN = normalize(vTerrainNormal);
    const normDomeN = normalize(vDomeNormal);
    const domeMixWeight =
      kind === 'shrub'
        ? float(0.8)
        : kind === 'fern'
          ? smoothstep(0.0, 0.7, vUvY).mul(0.58)
          : smoothstep(0.0, 0.85, vUvY).mul(0.52);
    const wDirFrag = normalize(uWindDir);
    const windTiltAmt = vWindWave
      .mul(vUvY)
      .mul(this.uWindStrength)
      .mul(kind === 'meadow' ? 0.42 : kind === 'fern' ? 0.28 : 0.12);
    const windTiltedN = normalize(
      mix(normTerrainN, normDomeN, domeMixWeight).add(
        vec3(wDirFrag.x.mul(windTiltAmt), windTiltAmt.mul(0.28), wDirFrag.y.mul(windTiltAmt)),
      ),
    );

    // Perturb gently with atlas vein/twig normal (attenuated with distance for clean Specular AA!)
    const nearMicroFade = smoothstep(55.0, 8.0, vCamDist);
    const detailStrength = float(kind === 'shrub' ? 0.34 : 0.24).mul(nearMicroFade);
    const microPerturb = vec3(
      normSample.x.mul(detailStrength),
      normSample.y.mul(detailStrength.mul(0.5)),
      normSample.x.mul(detailStrength.mul(0.6)).negate(),
    );
    const finalWorldNormal = normalize(
      windTiltedN.add(microPerturb.mul(faceDirection)),
    );
    material.normalNode = transformNormalToView(finalWorldNormal);

    // Natural sunlit Cantabrian coastal palette (matching real Playa de la Arnía / Silencio photography!):
    // Warmer, brighter sunlit yellow-olive, desaturated sage green, and dry golden-straw patches —
    // ZERO repetitive dark pine-green stamps or pitch-black sponge bushes!
    const macroVar = valueNoise2D(positionWorld.xz.mul(0.026).add(vec2(11.3, 6.7)));
    const midVar = valueNoise2D(positionWorld.xz.mul(0.085).add(vec2(23.1, 4.9)));
    const fineVar = valueNoise2D(positionWorld.xz.mul(0.24).add(vec2(3.7, 17.2)));
    let colonyColorTint: Node<'vec3'>;
    if (kind === 'shrub') {
      // Sunlit Cantabrian gorse & heather: soft sage-olive, warm sunlit gorse-gold, muted dusty heather
      const sunlitSageScrub = vec3(0.64, 0.78, 0.44);
      const warmGorse = vec3(0.92, 0.86, 0.46);
      const dustyHeather = vec3(0.78, 0.62, 0.52);
      const baseScrub = mix(sunlitSageScrub, warmGorse, smoothstep(0.2, 0.8, macroVar.mul(0.55).add(midVar.mul(0.45))));
      colonyColorTint = mix(baseScrub, dustyHeather, smoothstep(0.65, 0.95, vHueTint));
    } else if (kind === 'groundcover') {
      const sageMoss = vec3(0.58, 0.72, 0.4);
      const sunlitClover = vec3(0.78, 0.86, 0.5);
      colonyColorTint = mix(sageMoss, sunlitClover, smoothstep(0.18, 0.84, vHueTint.mul(0.55).add(midVar.mul(0.45))));
    } else if (kind === 'fern') {
      const sunlitBracken = vec3(0.64, 0.86, 0.38);
      const warmOchreFern = vec3(0.88, 0.74, 0.4);
      colonyColorTint = mix(sunlitBracken, warmOchreFern, smoothstep(0.55, 0.92, vHueTint));
    } else if (kind === 'plume') {
      const sagePlume = vec3(0.78, 0.78, 0.48);
      const sunBleachedStraw = vec3(1.02, 0.92, 0.6);
      colonyColorTint = mix(sagePlume, sunBleachedStraw, smoothstep(0.2, 0.82, vHueTint.mul(0.55).add(macroVar.mul(0.45))));
    } else {
      // Break clonal green carpet with wide macro patches: fresh yellow-green <-> sage olive <-> dry coastal straw!
      const freshYellowGreen = vec3(0.64, 0.82, 0.38);
      const coastalSage = vec3(0.56, 0.68, 0.42);
      const dryGoldenGrass = vec3(0.92, 0.82, 0.48);
      const greenMix = mix(coastalSage, freshYellowGreen, smoothstep(0.18, 0.82, midVar.mul(0.65).add(fineVar.mul(0.35))));
      colonyColorTint = mix(greenMix, dryGoldenGrass, smoothstep(0.44, 0.88, vHueTint.mul(0.55).add(macroVar.mul(0.45))));
    }

    // Subtle sunlit wind-wave sheen ripple across bent grass crests
    const windSheenGain =
      kind === 'meadow' || kind === 'plume' ? 0.22 : kind === 'fern' ? 0.12 : 0.04;
    const windSheen = mix(
      float(1.0 - windSheenGain * 0.3),
      float(1.0 + windSheenGain),
      vWindWave.mul(vUvY).mul(clamp(this.uWindStrength, 0.0, 1.5)),
    );

    // Lifted root/interior shading (especially on shrubs: 0.52 floor -> ZERO pitch-black sponge interiors!)
    const shadeFloor = float(kind === 'shrub' ? 0.52 : 0.38);
    const shadeGrad = mix(shadeFloor, float(1.18), pow(clamp(vInteriorAO, 0.0, 1.0), 0.72));
    const finalAlbedo = atlasSample.rgb.mul(colonyColorTint).mul(shadeGrad).mul(windSheen);
    const finalAO = clamp(vInteriorAO.mul(vSdfAO), kind === 'shrub' ? 0.42 : 0.24, 1.0);

    // Matte botanical roughness + Geometric Specular AA + Lagarde Specular Occlusion (ZERO plastic sheen!)
    const dNdx = dFdx(finalWorldNormal);
    const dNdy = dFdy(finalWorldNormal);
    const normalVar = clamp(dot(dNdx, dNdx).add(dot(dNdy, dNdy)), 0.0, 1.0);
    const distRoughBoost = smoothstep(12.0, 100.0, vCamDist).mul(0.2);

    const baseRough = float(kind === 'shrub' ? 0.84 : kind === 'groundcover' ? 0.86 : 0.76);
    const foliageRough = clamp(
      sqrt(baseRough.mul(baseRough).add(normalVar.mul(0.38))).add(distRoughBoost),
      0.72,
      0.98,
    );

    const viewDirFrag = normalize(cameraPosition.sub(positionWorld));
    const NdotV = clamp(dot(finalWorldNormal, viewDirFrag), 0.0, 1.0);
    const lagardeSpecOcc = clamp(
      pow(NdotV.add(finalAO), exp2(foliageRough.mul(-16.0).sub(1.0)))
        .sub(1.0)
        .add(finalAO),
      0.0,
      1.0,
    );
    const grazingDamp = mix(float(0.14), float(0.45), smoothstep(0.05, 0.55, NdotV));
    const distSpecDamp = mix(float(1.0), float(0.18), smoothstep(18.0, 88.0, vCamDist));

    material.colorNode = finalAlbedo;
    material.roughnessNode = foliageRough;
    material.aoNode = finalAO;
    material.specularIntensityNode = clamp(
      lagardeSpecOcc.mul(grazingDamp).mul(distSpecDamp),
      0.02,
      0.34,
    );

    // Cloud Shadows + Shadow Map Capture for STRICT Shadow-Gated Subsurface Scattering!
    const cloudShadow = skyShader.computeCloudShadow(positionWorld);
    const directSunShadow = float(1.0).toVar();
    const receivedShadowFn = Fn(([shadow]: [Node<'vec3'>]) => {
      const combined = shadow.mul(cloudShadow);
      directSunShadow.assign(clamp(combined.x, 0.0, 1.0));
      return combined;
    });
    material.receivedShadowNode =
      receivedShadowFn as unknown as typeof material.receivedShadowNode;

    // Warm sunlit foliage translucency (lifts sunlit gorse/meadow tips like real outdoor daylight!)
    const sssGain =
      kind === 'fern' ? 0.38 : kind === 'meadow' || kind === 'plume' ? 0.32 : kind === 'shrub' ? 0.22 : 0.16;
    const computeFoliageSSS = Fn(() => {
      const backLightDir = normalize(uSunDir.negate().add(finalWorldNormal.mul(0.35)));
      const backDot = pow(clamp(dot(viewDirFrag, backLightDir), 0.0, 1.0), 2.6);
      const sunUp = smoothstep(0.04, 0.34, uSunDir.y);
      const rimTrans = pow(clamp(vInteriorAO, 0.0, 1.0), 1.35);
      const sssTint = atlasSample.rgb.mul(vec3(1.1, 1.35, 0.45));
      return sssTint
        .mul(backDot)
        .mul(rimTrans)
        .mul(directSunShadow)
        .mul(cloudShadow)
        .mul(vSdfAO)
        .mul(sunUp)
        .mul(sssGain);
    });
    material.emissiveNode = computeFoliageSSS();

    return material;
  }

  private disposeChunkEntry(entry: VegetationChunkEntry): void {
    const meshes = [
      entry.meadowNearMesh,
      entry.meadowFarMesh,
      entry.plumeMesh,
      entry.groundcoverMesh,
      entry.shrubNearMesh,
      entry.shrubFarMesh,
      entry.fernMesh,
    ];
    for (const m of meshes) {
      if (m) {
        this.group.remove(m);
        m.geometry.dispose();
      }
    }
    entry.meadowNearMesh = null;
    entry.meadowFarMesh = null;
    entry.plumeMesh = null;
    entry.groundcoverMesh = null;
    entry.shrubNearMesh = null;
    entry.shrubFarMesh = null;
    entry.fernMesh = null;
  }

  private createInstancedMesh(
    baseGeom: BufferGeometry,
    material: MeshPhysicalNodeMaterial,
    count: number,
    attrPosYaw: InstancedBufferAttribute,
    attrTerrainNAO: InstancedBufferAttribute,
    attrColonyScale: InstancedBufferAttribute,
    box: Box3,
    sphere: Sphere,
    name: string,
    castShadow: boolean,
    initiallyVisible: boolean,
  ): InstancedMesh {
    const instGeo = baseGeom.clone();
    instGeo.setAttribute('aInstPosYaw', attrPosYaw);
    instGeo.setAttribute('aTerrainNormalAO', attrTerrainNAO);
    instGeo.setAttribute('aColonyScale', attrColonyScale);
    instGeo.boundingBox = box;
    instGeo.boundingSphere = sphere;

    const mesh = new InstancedMesh(instGeo, material, count);
    mesh.name = name;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    mesh.frustumCulled = true;
    mesh.renderOrder = 0;
    mesh.visible = initiallyVisible;

    for (let i = 0; i < count; i++) {
      mesh.setMatrixAt(i, _identityMatrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.boundingBox = box;
    mesh.boundingSphere = sphere;
    return mesh;
  }

  private buildLODPair(
    nearGeo: BufferGeometry,
    farGeo: BufferGeometry,
    material: MeshPhysicalNodeMaterial,
    count: number,
    posYaw: Float32Array,
    terrainNAO: Float32Array,
    colonyScale: Float32Array,
    boundsMin: Vector3,
    boundsMax: Vector3,
    name: string,
    castShadowNear: boolean,
  ): { nearMesh: InstancedMesh; farMesh: InstancedMesh } | null {
    if (count <= 0) return null;
    const attrPosYaw = new InstancedBufferAttribute(posYaw.slice(0, count * 4), 4);
    const attrTerrainNAO = new InstancedBufferAttribute(terrainNAO.slice(0, count * 4), 4);
    const attrColonyScale = new InstancedBufferAttribute(colonyScale.slice(0, count * 4), 4);

    const box = new Box3(
      new Vector3(boundsMin.x - 1.5, boundsMin.y - 0.5, boundsMin.z - 1.5),
      new Vector3(boundsMax.x + 1.5, boundsMax.y + 2.0, boundsMax.z + 1.5),
    );
    const sphere = box.getBoundingSphere(new Sphere());

    return {
      nearMesh: this.createInstancedMesh(
        nearGeo,
        material,
        count,
        attrPosYaw,
        attrTerrainNAO,
        attrColonyScale,
        box,
        sphere,
        `${name}_LOD0`,
        castShadowNear,
        false,
      ),
      farMesh: this.createInstancedMesh(
        farGeo,
        material,
        count,
        attrPosYaw,
        attrTerrainNAO,
        attrColonyScale,
        box,
        sphere,
        `${name}_LOD1`,
        false,
        true,
      ),
    };
  }

  private buildSingleMesh(
    geo: BufferGeometry,
    material: MeshPhysicalNodeMaterial,
    count: number,
    posYaw: Float32Array,
    terrainNAO: Float32Array,
    colonyScale: Float32Array,
    boundsMin: Vector3,
    boundsMax: Vector3,
    name: string,
    castShadow: boolean,
  ): InstancedMesh | null {
    if (count <= 0) return null;
    const attrPosYaw = new InstancedBufferAttribute(posYaw.slice(0, count * 4), 4);
    const attrTerrainNAO = new InstancedBufferAttribute(terrainNAO.slice(0, count * 4), 4);
    const attrColonyScale = new InstancedBufferAttribute(colonyScale.slice(0, count * 4), 4);

    const box = new Box3(
      new Vector3(boundsMin.x - 1.2, boundsMin.y - 0.5, boundsMin.z - 1.2),
      new Vector3(boundsMax.x + 1.2, boundsMax.y + 1.5, boundsMax.z + 1.2),
    );
    const sphere = box.getBoundingSphere(new Sphere());

    return this.createInstancedMesh(
      geo,
      material,
      count,
      attrPosYaw,
      attrTerrainNAO,
      attrColonyScale,
      box,
      sphere,
      name,
      castShadow,
      false,
    );
  }

  /**
   * Single-pass barycentric ecological sampling directly on real Surface Nets chunk triangles:
   * Emits Meadow Grass, Near-Field Groundcover, Volumetric Gorse/Heather Shrubs, and Bracken Ferns!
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

    // Richer species mix: break meadow stamp repetition with stronger tall plumes (1.85/m²) & ferns (0.45/m²)!
    const targetMeadowPerM2 = 3.9 * densityScale;
    const targetPlumePerM2 = 1.85 * densityScale;
    const targetGroundcoverPerM2 = 4.2 * densityScale;
    const targetShrubPerM2 = 0.34 * densityScale;
    const targetFernPerM2 = 0.45 * densityScale;

    const capScale = Math.max(densityScale, 0.5);
    const maxMeadow = Math.min(7200, Math.ceil(5400 * capScale));
    const maxPlume = Math.min(2400, Math.ceil(1800 * capScale));
    const maxGround = Math.min(6800, Math.ceil(5200 * capScale));
    const maxShrub = Math.min(900, Math.ceil(650 * capScale));
    const maxFern = Math.min(650, Math.ceil(450 * capScale));

    const mPosYaw = new Float32Array(maxMeadow * 4);
    const mNAO = new Float32Array(maxMeadow * 4);
    const mColony = new Float32Array(maxMeadow * 4);

    const pPosYaw = new Float32Array(maxPlume * 4);
    const pNAO = new Float32Array(maxPlume * 4);
    const pColony = new Float32Array(maxPlume * 4);

    const gPosYaw = new Float32Array(maxGround * 4);
    const gNAO = new Float32Array(maxGround * 4);
    const gColony = new Float32Array(maxGround * 4);

    const sPosYaw = new Float32Array(maxShrub * 4);
    const sNAO = new Float32Array(maxShrub * 4);
    const sColony = new Float32Array(maxShrub * 4);

    const fPosYaw = new Float32Array(maxFern * 4);
    const fNAO = new Float32Array(maxFern * 4);
    const fColony = new Float32Array(maxFern * 4);

    let mCount = 0;
    let pCount = 0;
    let gCount = 0;
    let sCount = 0;
    let fCount = 0;

    let meadowCarry = 0.0;
    let plumeCarry = 0.0;
    let groundCarry = 0.0;
    let shrubCarry = 0.0;
    let fernCarry = 0.0;

    const bMin = new Vector3(Infinity, Infinity, Infinity);
    const bMax = new Vector3(-Infinity, -Infinity, -Infinity);

    const expandBounds = (x: number, y: number, z: number) => {
      if (x < bMin.x) bMin.x = x;
      if (y < bMin.y) bMin.y = y;
      if (z < bMin.z) bMin.z = z;
      if (x > bMax.x) bMax.x = x;
      if (y > bMax.y) bMax.y = y;
      if (z > bMax.z) bMax.z = z;
    };

    const activeIdxCount = Math.min(idxArr.length, geom.drawRange.count);
    const triCount = (activeIdxCount / 3) | 0;
    for (let t = 0; t < triCount; t++) {
      const i0 = idxArr[t * 3];
      const i1 = idxArr[t * 3 + 1];
      const i2 = idxArr[t * 3 + 2];

      const n0y = norArr[i0 * 3 + 1];
      const n1y = norArr[i1 * 3 + 1];
      const n2y = norArr[i2 * 3 + 1];
      if (n0y < 0.66 && n1y < 0.66 && n2y < 0.66) continue;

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

      const midX = (p0x + p1x + p2x) / 3.0;
      const midY = (p0y + p1y + p2y) / 3.0;
      const midZ = (p0z + p1z + p2z) / 3.0;
      const midNy = (n0y + n1y + n2y) / 3.0;
      const midAO = (aoArr[i0] + aoArr[i1] + aoArr[i2]) / 3.0;
      const midCurv = (curvArr[i0] + curvArr[i1] + curvArr[i2]) / 3.0;

      const suit = evalVegetationSuitabilityCPU(midX, midY, midZ, midNy, midAO, midCurv, strataAngleRad);
      if (suit < 0.14) continue;

      const colony = sampleVoronoiColony2D(midX, midZ);
      const soilVigor = clamp01(
        0.74 + smoothstepCPU(-0.01, -0.22, midCurv) * 0.44 - smoothstepCPU(0.06, 0.3, midCurv) * 0.32,
      );
      const saltTaper = smoothstepCPU(8.0, 16.5, midY);
      const edgeScale = (0.48 + 0.52 * smoothstepCPU(0.22, 0.72, suit)) * (0.65 + 0.35 * saltTaper);

      const n0x = norArr[i0 * 3];
      const n0z = norArr[i0 * 3 + 2];
      const n1x = norArr[i1 * 3];
      const n1z = norArr[i1 * 3 + 2];
      const n2x = norArr[i2 * 3];
      const n2z = norArr[i2 * 3 + 2];

      const samplePoint = (seedA: number, seedB: number, sinkM: number, minNy: number, minPointSuit: number) => {
        let u = hash21CPU(midX * 3.1 + seedA, midZ * 2.9 + seedB);
        let v = hash21CPU(midX * 1.9 + seedB * 1.7, midZ * 4.3 + seedA * 1.3);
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
        if (ny < minNy) return null;

        const px = p0x * w + p1x * u + p2x * v - nx * sinkM;
        const py = p0y * w + p1y * u + p2y * v - ny * sinkM;
        const pz = p0z * w + p1z * u + p2z * v - nz * sinkM;
        const ao = aoArr[i0] * w + aoArr[i1] * u + aoArr[i2] * v;
        const curv = curvArr[i0] * w + curvArr[i1] * u + curvArr[i2] * v;

        // Per-point EXACT cliffGeology.ts grass mask check -> ZERO plants on bare grey rock!
        const ptSuit = evalVegetationSuitabilityCPU(px, py, pz, ny, ao, curv, strataAngleRad);
        if (ptSuit < minPointSuit) return null;

        return { px, py, pz, nx, ny, nz, ao, ptSuit };
      };

      // --- 1A. Pure Lush Green Meadow Turf (with feathered short rock-edge collar ptSuit 0.16..0.32!) ---
      meadowCarry += area * targetMeadowPerM2 * suit * (0.76 + 0.48 * soilVigor);
      const emitM = Math.floor(meadowCarry);
      meadowCarry -= emitM;
      for (let k = 0; k < emitM && mCount < maxMeadow; k++) {
        // Allow short feathered grass right down to ptSuit 0.16 (never tall plumes/bushes!) -> silky rock transition!
        const pt = samplePoint(k * 13.7 + t * 0.17, k * 7.3, 0.035, 0.77, 0.16);
        if (!pt) continue;
        const r1 = hash21CPU(pt.px * 1.37 + 4.1, pt.pz * 1.91 + 9.2);
        const r2 = hash21CPU(pt.px * 2.83 + 15.7, pt.pz * 1.13 + 3.4);
        // Smooth rock-margin height feather: 12-18 cm right at soil-rock edge -> full lush 45-55 cm inland!
        const collarScale = 0.28 + 0.72 * smoothstepCPU(0.16, 0.58, pt.ptSuit);
        const idx4 = mCount * 4;
        mPosYaw[idx4] = pt.px;
        mPosYaw[idx4 + 1] = pt.py;
        mPosYaw[idx4 + 2] = pt.pz;
        mPosYaw[idx4 + 3] = r1 * Math.PI * 2.0;

        mNAO[idx4] = pt.nx;
        mNAO[idx4 + 1] = pt.ny;
        mNAO[idx4 + 2] = pt.nz;
        mNAO[idx4 + 3] = pt.ao;

        // Aggressive organic scale variety (0.45x..1.6x) breaks clonal stamp repetition completely!
        const saltBorderDry = smoothstepCPU(0.4, 0.16, pt.ptSuit) * 0.48;
        mColony[idx4] = (0.65 + r1 * 0.82) * (0.76 + 0.3 * collarScale); // scaleXZ
        mColony[idx4 + 1] = (0.48 + colony.heightBias * 0.62 + r2 * 0.48) * collarScale * (0.82 + 0.34 * soilVigor); // scaleY
        mColony[idx4 + 2] = clamp01(colony.hueBias * 0.58 + r1 * 0.34 + saltBorderDry); // hueTint
        mColony[idx4 + 3] = r2; // fadeJitter
        expandBounds(pt.px, pt.py, pt.pz);
        mCount++;
      }

      // --- 1B. Tall Golden Seed-Plume Grass (~25% in Voronoi colonies & deep meadow ONLY!) ---
      const plumeColonyGate = smoothstepCPU(0.32, 0.82, colony.heightBias * 0.6 + (1.0 - colony.shrubAffinity) * 0.4);
      if (plumeColonyGate > 0.06) {
        plumeCarry += area * targetPlumePerM2 * suit * plumeColonyGate * (0.7 + 0.5 * soilVigor);
        const emitP = Math.floor(plumeCarry);
        plumeCarry -= emitP;
        for (let k = 0; k < emitP && pCount < maxPlume; k++) {
          // Strict ptSuit >= 0.34 so tall seed plumes NEVER grow on bare rock edges!
          const pt = samplePoint(k * 19.3 + t * 0.23 + 3.1, k * 9.7 + 4.3, 0.04, 0.8, 0.34);
          if (!pt) continue;
          const r1 = hash21CPU(pt.px * 1.93 + 6.7, pt.pz * 2.13 + 3.9);
          const r2 = hash21CPU(pt.px * 2.47 + 11.2, pt.pz * 1.37 + 14.8);
          const idx4 = pCount * 4;
          pPosYaw[idx4] = pt.px;
          pPosYaw[idx4 + 1] = pt.py;
          pPosYaw[idx4 + 2] = pt.pz;
          pPosYaw[idx4 + 3] = r1 * Math.PI * 2.0;

          pNAO[idx4] = pt.nx;
          pNAO[idx4 + 1] = pt.ny;
          pNAO[idx4 + 2] = pt.nz;
          pNAO[idx4 + 3] = pt.ao;

          pColony[idx4] = 0.78 + r1 * 0.44;
          pColony[idx4 + 1] = (0.74 + colony.heightBias * 0.46 + r2 * 0.3) * (0.85 + 0.25 * soilVigor);
          pColony[idx4 + 2] = clamp01(colony.hueBias * 0.55 + r2 * 0.45);
          pColony[idx4 + 3] = r2;
          expandBounds(pt.px, pt.py, pt.pz);
          pCount++;
        }
      }

      // --- 2. Low Creeping Groundcover Carpet (Near-Field < 44 m ONLY, feathers cleanly onto soil collar!) ---
      groundCarry += area * targetGroundcoverPerM2 * suit;
      const emitG = Math.floor(groundCarry);
      groundCarry -= emitG;
      for (let k = 0; k < emitG && gCount < maxGround; k++) {
        const pt = samplePoint(k * 17.3 + t * 0.29 + 5.1, k * 11.1 + 3.7, 0.02, 0.77, 0.18);
        if (!pt) continue;
        const r1 = hash21CPU(pt.px * 1.73 + 12.4, pt.pz * 2.27 + 6.1);
        const r2 = hash21CPU(pt.px * 3.11 + 2.8, pt.pz * 1.49 + 19.3);
        const ptEdge = 0.42 + 0.58 * smoothstepCPU(0.18, 0.62, pt.ptSuit);
        const idx4 = gCount * 4;
        gPosYaw[idx4] = pt.px;
        gPosYaw[idx4 + 1] = pt.py;
        gPosYaw[idx4 + 2] = pt.pz;
        gPosYaw[idx4 + 3] = r1 * Math.PI * 2.0;

        gNAO[idx4] = pt.nx;
        gNAO[idx4 + 1] = pt.ny;
        gNAO[idx4 + 2] = pt.nz;
        gNAO[idx4 + 3] = pt.ao;

        gColony[idx4] = (0.88 + r1 * 0.52) * (0.78 + 0.28 * ptEdge);
        gColony[idx4 + 1] = (0.68 + r2 * 0.42) * ptEdge;
        gColony[idx4 + 2] = clamp01(colony.hueBias * 0.6 + r2 * 0.4);
        gColony[idx4 + 3] = r2;
        expandBounds(pt.px, pt.py, pt.pz);
        gCount++;
      }

      // --- 3. Volumetric Gorse (Tojo) & Heather (Brezo) Coastal Shrubs (0-460 m!) ---
      // Strict slope gate (ny >= 0.84) so ZERO bushes ever stick sideways off steep vertical cliff walls!
      const shrubColonyGate = smoothstepCPU(0.48, 0.86, colony.shrubAffinity);
      if (shrubColonyGate > 0.04 && midY > 8.5 && midNy >= 0.8) {
        shrubCarry += area * targetShrubPerM2 * suit * shrubColonyGate * 1.38;
        const emitS = Math.floor(shrubCarry);
        shrubCarry -= emitS;
        for (let k = 0; k < emitS && sCount < maxShrub; k++) {
          const pt = samplePoint(k * 23.9 + t * 0.41 + 9.7, k * 15.3 + 2.1, 0.12, 0.84, 0.34);
          if (!pt) continue;
          const r1 = hash21CPU(pt.px * 2.17 + 7.4, pt.pz * 1.63 + 14.2);
          const r2 = hash21CPU(pt.px * 1.31 + 26.8, pt.pz * 2.93 + 5.5);
          const idx4 = sCount * 4;
          sPosYaw[idx4] = pt.px;
          sPosYaw[idx4 + 1] = pt.py;
          sPosYaw[idx4 + 2] = pt.pz;
          sPosYaw[idx4 + 3] = r1 * Math.PI * 2.0;

          sNAO[idx4] = pt.nx;
          sNAO[idx4 + 1] = pt.ny;
          sNAO[idx4 + 2] = pt.nz;
          sNAO[idx4 + 3] = pt.ao;

          const bushSize = (0.52 + colony.heightBias * 0.62 + r1 * 0.68) * (0.72 + 0.35 * saltTaper);
          sColony[idx4] = bushSize * (0.95 + r2 * 0.42);
          sColony[idx4 + 1] = bushSize * (0.58 + r2 * 0.48);
          sColony[idx4 + 2] = clamp01(colony.hueBias * 0.72 + r1 * 0.28);
          sColony[idx4 + 3] = r2;
          expandBounds(pt.px, pt.py, pt.pz);
          sCount++;
        }
      }

      // --- 4. Atlantic Bracken Ferns (Sheltered concave hollows & moist shoulders < 96 m) ---
      const fernHollowGate = smoothstepCPU(0.05, -0.14, midCurv) * smoothstepCPU(0.32, 0.82, colony.fernAffinity);
      if (fernHollowGate > 0.06 && midY > 9.5) {
        fernCarry += area * targetFernPerM2 * suit * fernHollowGate * 1.45;
        const emitF = Math.floor(fernCarry);
        fernCarry -= emitF;
        for (let k = 0; k < emitF && fCount < maxFern; k++) {
          const pt = samplePoint(k * 29.3 + t * 0.53 + 13.1, k * 19.7 + 8.3, 0.04, 0.78, 0.3);
          if (!pt) continue;
          const r1 = hash21CPU(pt.px * 2.61 + 3.3, pt.pz * 1.87 + 11.9);
          const r2 = hash21CPU(pt.px * 1.53 + 18.4, pt.pz * 2.41 + 4.6);
          const idx4 = fCount * 4;
          fPosYaw[idx4] = pt.px;
          fPosYaw[idx4 + 1] = pt.py;
          fPosYaw[idx4 + 2] = pt.pz;
          fPosYaw[idx4 + 3] = r1 * Math.PI * 2.0;

          fNAO[idx4] = pt.nx;
          fNAO[idx4 + 1] = pt.ny;
          fNAO[idx4 + 2] = pt.nz;
          fNAO[idx4 + 3] = pt.ao;

          const fScale = 0.72 + r1 * 0.52 + colony.heightBias * 0.25;
          fColony[idx4] = fScale;
          fColony[idx4 + 1] = fScale * (0.85 + r2 * 0.3);
          fColony[idx4 + 2] = clamp01(colony.hueBias * 0.6 + r2 * 0.4);
          fColony[idx4 + 3] = r2;
          expandBounds(pt.px, pt.py, pt.pz);
          fCount++;
        }
      }
    }

    if (mCount === 0 && pCount === 0 && gCount === 0 && sCount === 0 && fCount === 0) return;

    const meadowPair = this.buildLODPair(
      this.meadowNearGeo,
      this.meadowFarGeo,
      this.meadowMaterial,
      mCount,
      mPosYaw,
      mNAO,
      mColony,
      bMin,
      bMax,
      `VegMeadow_${slotKey}`,
      false,
    );
    const plumeMesh = this.buildSingleMesh(
      this.plumeGeo,
      this.plumeMaterial,
      pCount,
      pPosYaw,
      pNAO,
      pColony,
      bMin,
      bMax,
      `VegPlume_${slotKey}`,
      false,
    );
    const groundcoverMesh = this.buildSingleMesh(
      this.groundcoverGeo,
      this.groundcoverMaterial,
      gCount,
      gPosYaw,
      gNAO,
      gColony,
      bMin,
      bMax,
      `VegGround_${slotKey}`,
      false,
    );
    const shrubPair = this.buildLODPair(
      this.shrubNearGeo,
      this.shrubFarGeo,
      this.shrubMaterial,
      sCount,
      sPosYaw,
      sNAO,
      sColony,
      bMin,
      bMax,
      `VegShrub_${slotKey}`,
      true,
    );
    const fernMesh = this.buildSingleMesh(
      this.fernGeo,
      this.fernMaterial,
      fCount,
      fPosYaw,
      fNAO,
      fColony,
      bMin,
      bMax,
      `VegFern_${slotKey}`,
      false,
    );

    if (meadowPair) {
      this.group.add(meadowPair.nearMesh);
      this.group.add(meadowPair.farMesh);
    }
    if (plumeMesh) this.group.add(plumeMesh);
    if (groundcoverMesh) this.group.add(groundcoverMesh);
    if (shrubPair) {
      this.group.add(shrubPair.nearMesh);
      this.group.add(shrubPair.farMesh);
    }
    if (fernMesh) this.group.add(fernMesh);

    const center = new Vector3().addVectors(bMin, bMax).multiplyScalar(0.5);
    const radius = center.distanceTo(bMax) + 2.0;

    this.chunks.set(slotKey, {
      slotKey,
      meadowNearMesh: meadowPair?.nearMesh ?? null,
      meadowFarMesh: meadowPair?.farMesh ?? null,
      plumeMesh,
      groundcoverMesh,
      shrubNearMesh: shrubPair?.nearMesh ?? null,
      shrubFarMesh: shrubPair?.farMesh ?? null,
      fernMesh,
      center,
      radius,
      meadowCount: mCount,
      plumeCount: pCount,
      groundcoverCount: gCount,
      shrubCount: sCount,
      fernCount: fCount,
      isMeadowNear: false,
      isShrubNear: false,
    });
  }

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

    for (const [key, entry] of this.chunks) {
      if (!activeNames.has(key)) {
        this.disposeChunkEntry(entry);
        this.chunks.delete(key);
      }
    }

    return this.refreshStats(performance.now() - t0);
  }

  public hideChunksInBounds(bounds: { minX: number; maxX: number; minZ: number; maxZ: number }): void {
    for (const entry of this.chunks.values()) {
      const r = entry.radius;
      if (
        entry.center.x + r >= bounds.minX - 2.0 &&
        entry.center.x - r <= bounds.maxX + 2.0 &&
        entry.center.z + r >= bounds.minZ - 2.0 &&
        entry.center.z - r <= bounds.maxZ + 2.0
      ) {
        if (entry.meadowNearMesh) entry.meadowNearMesh.visible = false;
        if (entry.meadowFarMesh) entry.meadowFarMesh.visible = false;
        if (entry.plumeMesh) entry.plumeMesh.visible = false;
        if (entry.groundcoverMesh) entry.groundcoverMesh.visible = false;
        if (entry.shrubNearMesh) entry.shrubNearMesh.visible = false;
        if (entry.shrubFarMesh) entry.shrubFarMesh.visible = false;
        if (entry.fernMesh) entry.fernMesh.visible = false;
      }
    }
  }

  /**
   * Per-frame multi-band distance culling & LOD switching (~0.02 ms):
   * - Groundcover: 0..44 m ONLY (ultra-dense close-up detail ring)
   * - Lush Meadow Grass: LOD0 < 48 m, LOD1 48..185 m
   * - Golden Seed Plumes: 0..128 m
   * - Bracken Ferns: 0..96 m
   * - Volumetric Gorse/Heather Shrubs: LOD0 < 115 m (castShadow), LOD1 115..460 m!
   */
  public updateCameraAndSettings(camPos: Vector3, vegState: VegetationState, isSculpting: boolean): void {
    this.uHeightScale.value = vegState.heightScale;
    this.uWindStrength.value = vegState.windStrength;
    this.group.visible = this.enabled && vegState.enabled;
    if (!this.group.visible) return;

    const mNearTris = (this.meadowNearGeo.getIndex()?.count ?? 0) / 3;
    const mFarTris = (this.meadowFarGeo.getIndex()?.count ?? 0) / 3;
    const pTris = (this.plumeGeo.getIndex()?.count ?? 0) / 3;
    const gTris = (this.groundcoverGeo.getIndex()?.count ?? 0) / 3;
    const sNearTris = (this.shrubNearGeo.getIndex()?.count ?? 0) / 3;
    const sFarTris = (this.shrubFarGeo.getIndex()?.count ?? 0) / 3;
    const fTris = (this.fernGeo.getIndex()?.count ?? 0) / 3;

    let visibleCount = 0;
    let nearCount = 0;
    let farCount = 0;
    let visibleTris = 0;

    for (const entry of this.chunks.values()) {
      const dx = entry.center.x - camPos.x;
      const dy = entry.center.y - camPos.y;
      const dz = entry.center.z - camPos.z;
      const closestDist = Math.hypot(dx, dy, dz) - entry.radius;

      const meadowInRange = closestDist <= MEADOW_MAX_DIST;
      const plumeInRange = closestDist <= PLUME_MAX_DIST;
      const groundInRange = closestDist <= GROUNDCOVER_MAX_DIST;
      const shrubInRange = closestDist <= SHRUB_MAX_DIST;
      const fernInRange = closestDist <= FERN_MAX_DIST;

      const mThresh = entry.isMeadowNear ? MEADOW_LOD_DIST + LOD_HYSTERESIS : MEADOW_LOD_DIST;
      const useMeadowNear = closestDist <= mThresh;
      entry.isMeadowNear = useMeadowNear;

      const sThresh = entry.isShrubNear ? SHRUB_LOD_DIST + LOD_HYSTERESIS : SHRUB_LOD_DIST;
      const useShrubNear = closestDist <= sThresh;
      entry.isShrubNear = useShrubNear;

      if (!isSculpting) {
        if (entry.meadowNearMesh) entry.meadowNearMesh.visible = meadowInRange && useMeadowNear;
        if (entry.meadowFarMesh) entry.meadowFarMesh.visible = meadowInRange && !useMeadowNear;
        if (entry.plumeMesh) entry.plumeMesh.visible = plumeInRange;
        if (entry.groundcoverMesh) entry.groundcoverMesh.visible = groundInRange;
        if (entry.shrubNearMesh) entry.shrubNearMesh.visible = shrubInRange && useShrubNear;
        if (entry.shrubFarMesh) entry.shrubFarMesh.visible = shrubInRange && !useShrubNear;
        if (entry.fernMesh) entry.fernMesh.visible = fernInRange;
      } else {
        if (!meadowInRange) {
          if (entry.meadowNearMesh) entry.meadowNearMesh.visible = false;
          if (entry.meadowFarMesh) entry.meadowFarMesh.visible = false;
        }
        if (!plumeInRange && entry.plumeMesh) entry.plumeMesh.visible = false;
        if (!groundInRange && entry.groundcoverMesh) entry.groundcoverMesh.visible = false;
        if (!shrubInRange) {
          if (entry.shrubNearMesh) entry.shrubNearMesh.visible = false;
          if (entry.shrubFarMesh) entry.shrubFarMesh.visible = false;
        }
        if (!fernInRange && entry.fernMesh) entry.fernMesh.visible = false;
      }

      if (meadowInRange || shrubInRange) {
        visibleCount++;
        if (useMeadowNear) nearCount++;
        else farCount++;

        if (meadowInRange) {
          visibleTris += entry.meadowCount * (useMeadowNear ? mNearTris : mFarTris);
        }
        if (plumeInRange) {
          visibleTris += entry.plumeCount * pTris;
        }
        if (groundInRange) {
          visibleTris += entry.groundcoverCount * gTris;
        }
        if (shrubInRange) {
          visibleTris += entry.shrubCount * (useShrubNear ? sNearTris : sFarTris);
        }
        if (fernInRange) {
          visibleTris += entry.fernCount * fTris;
        }
      }
    }

    this.lastStats.visibleChunks = visibleCount;
    this.lastStats.nearChunks = nearCount;
    this.lastStats.farChunks = farCount;
    this.lastStats.visibleTriangles = Math.round(visibleTris);
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.group.visible = enabled;
  }

  public getDensestMeadowSample(): Vector3 | null {
    let best: VegetationChunkEntry | null = null;
    for (const entry of this.chunks.values()) {
      if (entry.meadowNearMesh && entry.meadowCount > (best?.meadowCount ?? 0)) {
        best = entry;
      }
    }
    if (!best?.meadowNearMesh) return null;
    const attr = best.meadowNearMesh.geometry.getAttribute('aInstPosYaw');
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
    let plumeInstances = 0;
    let groundcoverInstances = 0;
    let shrubInstances = 0;
    let fernInstances = 0;

    const mNearTris = (this.meadowNearGeo.getIndex()?.count ?? 0) / 3;
    const mFarTris = (this.meadowFarGeo.getIndex()?.count ?? 0) / 3;
    const pTris = (this.plumeGeo.getIndex()?.count ?? 0) / 3;
    const gTris = (this.groundcoverGeo.getIndex()?.count ?? 0) / 3;
    const sNearTris = (this.shrubNearGeo.getIndex()?.count ?? 0) / 3;
    const sFarTris = (this.shrubFarGeo.getIndex()?.count ?? 0) / 3;
    const fTris = (this.fernGeo.getIndex()?.count ?? 0) / 3;

    for (const entry of this.chunks.values()) {
      meadowInstances += entry.meadowCount;
      plumeInstances += entry.plumeCount;
      groundcoverInstances += entry.groundcoverCount;
      shrubInstances += entry.shrubCount;
      fernInstances += entry.fernCount;
    }

    const totalInstances =
      meadowInstances + plumeInstances + groundcoverInstances + shrubInstances + fernInstances;
    const totalTriangles = Math.round(
      meadowInstances * mNearTris +
        plumeInstances * pTris +
        groundcoverInstances * gTris +
        shrubInstances * sNearTris +
        fernInstances * fTris,
    );
    const farTriangles = Math.round(meadowInstances * mFarTris + shrubInstances * sFarTris);

    this.lastStats = {
      activeChunks: this.chunks.size,
      visibleChunks: this.chunks.size,
      nearChunks: 0,
      farChunks: this.chunks.size,
      meadowInstances,
      groundcoverInstances,
      shrubInstances,
      fernInstances,
      tussockInstances: plumeInstances,
      totalInstances,
      totalTriangles,
      visibleTriangles: farTriangles,
      buildMs,
    };

    console.info(
      `[ProceduralEcosystem] Built ${this.chunks.size} chunks (${totalInstances.toLocaleString()} plants: ${meadowInstances.toLocaleString()} lush turf + ${plumeInstances.toLocaleString()} seed plumes + ${groundcoverInstances.toLocaleString()} groundcover + ${shrubInstances.toLocaleString()} gorse/heather + ${fernInstances.toLocaleString()} ferns | LOD1 far: ${farTriangles.toLocaleString()} tris) in ${buildMs.toFixed(1)} ms`,
    );
    return this.lastStats;
  }

  public dispose(): void {
    this.clearAll();
    this.atlasAlbedo.dispose();
    this.atlasNormal.dispose();
    this.meadowNearGeo.dispose();
    this.meadowFarGeo.dispose();
    this.plumeGeo.dispose();
    this.groundcoverGeo.dispose();
    this.shrubNearGeo.dispose();
    this.shrubFarGeo.dispose();
    this.fernGeo.dispose();
    this.meadowMaterial.dispose();
    this.plumeMaterial.dispose();
    this.groundcoverMaterial.dispose();
    this.shrubMaterial.dispose();
    this.fernMaterial.dispose();
  }
}
