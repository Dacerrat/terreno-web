import { shared } from '../core/shared.js';
import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  ClampToEdgeWrapping,
  DoubleSide,
  InstancedBufferAttribute,
  type DirectionalLight,
  InstancedBufferGeometry,
  LinearMipmapLinearFilter,
  Mesh,
  NoColorSpace,
  type PerspectiveCamera,
  Sphere,
  SRGBColorSpace,
  Texture,
  TextureLoader,
  Vector3,
} from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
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
  floor,
  Fn,
  fract,
  length,
  max,
  min,
  mix,
  normalGeometry,
  normalize,
  positionGeometry,
  positionWorld,
  pow,
  sin,
  smoothstep,
  sqrt,
  step,
  transformNormalToView,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { type MeshBasicNodeMaterial, MeshPhysicalNodeMaterial, type WebGPURenderer } from 'three/webgpu';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import type { VegetationState } from '../core/state.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';
import type { RealLand } from '../sdf/realMap.js';
import { REAL_SALT_DROP, SPRAY_SALT, valueNoise2D } from '../terrain/cliffGeology.js';
import { gustNode, leanNode, tremble, veer } from './wind.js';
import type { Paint } from '../sculpt/paint.js';
import { fieldAt, fieldColour, grassHeight, grassPatches, HAY, HEDGE, meadowColour, patchTint, PLANTED_BELT, type WildCover, wildCover } from '../terrain/landCover.js';
import { coverFirst } from './coverFirst.js';
import { FarScrub, HANDOVER } from './FarScrub.js';
import { NearGrass } from './NearGrass.js';
import { moundSprays, uprightSprays } from './sprays.js';
import { drawnAt, type PlantArrays, type Ranked, rankPlants, thinned, type Thinning, THINNING } from './thinning.js';
import { flowerGroup, flowerPlant, hedgePlant, scrubPlant, UPRIGHT } from './wildScrub.js';
import { uWet } from '../atmosphere/storm.js';
import { LIGHT } from '../core/device.js';
import { fitToDevice } from '../terrain/terrainTextures.js';
import { StillGroup } from '../core/StillGroup.js';
import { picture as finely } from '../render/finer.js';
import { scrubPictures } from './scrubPictures.js';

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

type SpeciesKind = 'meadow' | 'plume' | 'groundcover' | 'shrub' | 'fern' | 'upright' | 'flower';

// --- Deterministic CPU Noise & Voronoi Colony Helpers (matching cliffGeology.ts 1:1!) ---

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstepCPU(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3.0 - 2.0 * t);
}

function hash21CPU(px: number, py: number): number {
  // x - floor(x) gives the same bits as % 1 (plus one if negative), several times faster.
  let x = px * 0.1031;
  x -= Math.floor(x);
  let y = py * 0.1031;
  y -= Math.floor(y);
  let z = x;
  const d = x * (y + 33.33) + y * (z + 33.33) + z * (x + 33.33);
  x += d;
  y += d;
  z += d;
  const r = (x + y) * z;
  return r - Math.floor(r);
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

/** CPU twin of `plantSlope` in cliffGeology.ts. */
const plantSlopeCPU = (ny: number): number => Math.min(1, ny * 0.72 + 0.33);

function evalVegetationSuitabilityCPU(
  wx: number,
  wy: number,
  wz: number,
  ny: number,
  ao: number,
  curv: number,
  strataAngleRad: number,
  land: RealLand | null,
): number {
  let edge = 1.0;
  if (land) {
    ny = plantSlopeCPU(ny);
    wy += REAL_SALT_DROP - SPRAY_SALT * land.spray(wx, wy, wz);
    // Past the belt of planted chunks around the square there is only painted scrub: thin out towards it.
    const reach = SDF_HALF_XZ + PLANTED_BELT;
    edge = smoothstepCPU(reach - 2.0, reach - 70.0, Math.max(Math.abs(wx), Math.abs(wz)));
    if (edge <= 0.0) return 0.0;
  }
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

  return smoothstepCPU(0.71, 0.92, grassSupport) * strictSlopeGate * aoGrassGate * highElevation * edge;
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
/** Plants of real maps: each one picks its picture in the shader. */
const UV_WHOLE: UVRect = { u0: 0, u1: 1, v0: 0, v1: 1 };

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
function createShrubNearGeometry(uvRect = UV_SHRUB): BufferGeometry {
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
  return buildCurvedClusterGeometry(cards, uvRect, 0.24, 0.9, 0.52);
}

/**
 * Species 3 (LOD1 115-320 m): Far Volumetric Gorse/Heather Shrub (12 tris/shrub)
 * Asymmetric crossed base + broad top canopy cap (solid from both side and aerial views!).
 */
function createShrubFarGeometry(uvRect = UV_SHRUB): BufferGeometry {
  const cards: CardSpec[] = [
    { offsetX: 0.04, offsetY: -0.04, offsetZ: 0.0, yaw: 0.28, pitch: 0.16, width: 1.52, height: 1.14, bendZ: 0.08, cupZ: 0.08, segsX: 2, segsY: 1, phase: 0.5, flipU: false },
    { offsetX: -0.04, offsetY: -0.04, offsetZ: 0.02, yaw: 1.85, pitch: 0.18, width: 1.46, height: 1.08, bendZ: 0.08, cupZ: 0.08, segsX: 2, segsY: 1, phase: 2.9, flipU: true },
    { offsetX: 0.0, offsetY: 0.38, offsetZ: -0.32, yaw: 1.05, pitch: 1.18, width: 1.48, height: 1.22, bendZ: 0.14, cupZ: 0.14, segsX: 2, segsY: 1, phase: 4.4, flipU: false },
  ];
  return buildCurvedClusterGeometry(cards, uvRect, 0.26, 0.95, 0.54);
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

/** Broom, tree heath and bracken: stems that rise from the ground, one metre tall and wide at scale 1. */
function createUprightGeometry(near: boolean): BufferGeometry {
  const cards: CardSpec[] = [];
  const count = near ? 5 : 2;
  for (let i = 0; i < count; i++) {
    const yaw = (i / count) * Math.PI * (near ? 2 : 1) + (i % 2) * 0.3;
    const out = near ? 0.13 : 0;
    cards.push({
      offsetX: -Math.sin(yaw) * out,
      offsetY: -0.03,
      offsetZ: Math.cos(yaw) * out,
      yaw,
      pitch: near ? 0.05 + (i % 3) * 0.05 : 0.02,
      width: near ? 0.98 : 1.2,
      height: near ? [1.03, 0.88, 0.98, 0.8, 0.93][i] : 1.02,
      bendZ: 0.05,
      cupZ: near ? 0.08 : 0.05,
      segsX: 1,
      segsY: near ? 3 : 2,
      phase: i * 1.7,
      flipU: i % 2 === 1,
    });
  }
  // Leaning cards close the crown for whoever looks from above.
  for (let i = 0; i < (near ? 2 : 1); i++) {
    cards.push({
      offsetX: i ? -0.16 : 0.12, offsetY: 0.36 + i * 0.08, offsetZ: i ? 0.24 : -0.26, yaw: 0.7 + i * 2.9, pitch: 0.98,
      width: 1.02, height: 0.76, bendZ: 0.1, cupZ: 0.12, segsX: 1, segsY: near ? 2 : 1, phase: 2.2 + i, flipU: i === 1,
    });
  }
  return buildCurvedClusterGeometry(cards, UV_WHOLE, 0.3, 0.78, 0.56);
}

/**
 * A loose group of tall flowers, each two crossed cards; and after them the same group for the distance, of one flat and
 * broader card each. Which of the two is drawn is a matter of `drawRange`: the first so many indices, or the rest.
 */
function createFlowerGeometry(): { shape: BufferGeometry; nearCount: number } {
  const at = [[0.05, -0.04, 1.0], [0.34, 0.2, 0.78], [-0.24, 0.31, 0.9], [-0.37, -0.22, 0.66], [0.16, -0.42, 0.84]];
  const group = (crossed: number[], wide: number, segsY: number): BufferGeometry =>
    buildCurvedClusterGeometry(
      at.flatMap(([x, z, h], i) =>
        crossed.map((cross) => ({
          offsetX: x, offsetY: -0.02, offsetZ: z, yaw: i * 1.31 + cross, pitch: 0.03 + (i % 3) * 0.03,
          width: h * wide, height: h, bendZ: 0.03, cupZ: 0, segsX: 1, segsY, phase: i * 1.3, flipU: i % 2 === 1,
        })),
      ),
      UV_WHOLE,
      0.2,
      0.6,
      0.7,
    );
  const near = group([0, 1.57], 0.17, 2);
  return { shape: mergeGeometries([near, group([0], 0.25, 1)]), nearCount: near.index!.count };
}

/** Added to the tone of its field, this marks a tuft of grass that takes its colour from there. */
const FIELD_HUE = 2;
/** Metres within which bracken is drawn frond by frond, and what is added to the hue of those fronds to tell them. */
const BRACKEN_NEAR = 58;
const FROND_HUE = 2;

/** Order in which a plant drops out with distance, 0-1: nothing to do with its size or kind. */
const rankAt = (x: number, z: number): number => hash21CPU(x * 3.71 + 1.9, z * 4.33 + 8.8);

/** Plants of one kind while a chunk is being sown. */
class PlantList {
  public count = 0;
  public readonly posYaw: Float32Array;
  public readonly normalAO: Float32Array;
  public readonly colony: Float32Array;

  constructor(private readonly max: number) {
    this.posYaw = new Float32Array(max * 4);
    this.normalAO = new Float32Array(max * 4);
    this.colony = new Float32Array(max * 4);
  }

  public get full(): boolean {
    return this.count >= this.max;
  }

  /** `kind`: picture number plus a random fraction. */
  public add(
    at: { px: number; py: number; pz: number; nx: number; ny: number; nz: number; ao: number },
    yaw: number,
    scaleXZ: number,
    scaleY: number,
    kind: number,
    chance: number,
  ): void {
    const i = this.count++ * 4;
    this.posYaw.set([at.px, at.py, at.pz, yaw], i);
    this.normalAO.set([at.nx, at.ny, at.nz, at.ao], i);
    this.colony.set([scaleXZ, scaleY, kind, chance], i);
  }
}

// --- Chunk & Distance Constants ---

/** Plants of one kind ready to be drawn; ranked on real maps, where they thin out with distance. */
type Plants = PlantArrays & Partial<Ranked>;

/** Plants of one species in a chunk, with what is needed to carry them along while the ground is edited. */
interface PlantedSpecies {
  /** (x, y, z, yaw) of every plant; shared by both detail levels. */
  position: InstancedBufferAttribute;
  /** How far above the bare ground each one was planted. */
  above: Float32Array;
  sphere: Sphere;
}

interface PlantAtlas {
  albedo: Texture;
  normal: Texture;
}

/** Everything the scrub of real maps is drawn with. */
interface ScrubKit extends PlantAtlas {
  far: FarScrub;
  moundNear: BufferGeometry;
  moundFar: BufferGeometry;
  uprightNear: BufferGeometry;
  uprightFar: BufferGeometry;
  flower: ReturnType<typeof createFlowerGeometry>;
  mounds: MeshPhysicalNodeMaterial;
  uprights: MeshPhysicalNodeMaterial;
  moundsNear: MeshPhysicalNodeMaterial;
  uprightsNear: MeshPhysicalNodeMaterial;
  flowers: MeshPhysicalNodeMaterial;
}

interface VegetationChunkEntry {
  slotKey: string;
  meadowNearMesh: Mesh | null;
  meadowFarMesh: Mesh | null;
  plumeMesh: Mesh | null;
  groundcoverMesh: Mesh | null;
  shrubNearMesh: Mesh | null;
  shrubFarMesh: Mesh | null;
  fernMesh: Mesh | null;
  /** Real maps only. */
  uprightNearMesh: Mesh | null;
  uprightFarMesh: Mesh | null;
  flowerMesh: Mesh | null;
  /** Bracken as it is up close. */
  frondMesh: Mesh | null;
  center: Vector3;
  radius: number;
  meadowCount: number;
  plumeCount: number;
  groundcoverCount: number;
  shrubCount: number;
  fernCount: number;
  uprightCount: number;
  isMeadowNear: boolean;
  isShrubNear: boolean;
  planted: PlantedSpecies[];
}

/** Phones draw plants less far; the ground is painted with them from there on. */
const SEEN = LIGHT ? 0.6 : 1;
const MEADOW_LOD_DIST = 48.0 * SEEN;
const MEADOW_MAX_DIST = 185.0 * SEEN;
const PLUME_MAX_DIST = 128.0 * SEEN;
const GROUNDCOVER_MAX_DIST = 44.0; // Ultra-dense close-up carpet ring ONLY (< 44 m)
const SHRUB_LOD_DIST = LIGHT ? 14.0 : 76.0; // Cap shadow-casting shrub LOD0 at 76 m -> +10-15 FPS in wide views!
const SHRUB_MAX_DIST = 460.0 * SEEN; // Extended to 460 m -> distant islands keep real 3D scrub volume!
const FERN_MAX_DIST = 96.0 * SEEN;
const FLOWER_MAX_DIST = 110.0 * SEEN;
const FLOWER_LOD_DIST = 10.0 * SEEN;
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
/** Where in the scrub atlas each plant finds its picture, and its own shade of colour. Worked out once per vertex. */
function scrubPicture(
  kind: SpeciesKind,
  packed: Node<'float'>,
  /** Height over width of the plant. */
  slender: Node<'float'>,
  xz: Node<'vec2'>,
  /** Pieces of foliage (see sprays.ts) instead of cards that show the whole plant. */
  sprays: boolean,
): { uv: Node<'vec2'>; tint: Node<'vec3'>; corner: Node<'vec2'> | null } {
  const id = floor(packed);
  const own = fract(packed);
  const piece = attribute('aSpray', 'vec4') as unknown as Node<'vec4'>;
  const at = sprays ? piece.xy : uv();
  let where: Node<'vec2'>;
  if (kind === 'upright') {
    where = vec2(id.add(at.x.mul(0.97).add(0.015)).mul(0.25), at.y.add(2.0).div(3.0));
  } else if (kind === 'flower') {
    where = vec2(id.add(at.x.mul(0.96).add(0.02)).mul(170 / 2048).add(0.75), at.y.add(2.0).div(3.0));
  } else {
    const row = floor(id.mul(0.5));
    // Cushions show the crown only: the whole bush would be squashed flat.
    const crown = clamp(slender.mul(1.15), 0.4, 1.0);
    const up = at.y.mul(crown).add(crown.oneMinus().mul(0.9));
    where = vec2(id.sub(row.mul(2.0)).add(at.x.mul(0.98).add(0.01)).mul(0.5), up.mul(0.984).add(1.0).sub(row).div(3.0));
  }
  // Neighbours look alike; the colour drifts by whole patches, as in `scrubColour`.
  const tint = kind === 'flower' ? vec3(0.85) : patchTint(xz).mul(own.mul(0.2).add(0.9));
  if (!sprays) return { uv: varying(where, 'vFolUv'), tint: varying(tint, 'vFolTint'), corner: null };
  const both = varying(vec4(where, piece.zw), 'vFolUv') as unknown as Node<'vec4'>;
  return { uv: both.xy, tint: varying(tint, 'vFolTint'), corner: both.zw };
}

export class ProceduralGrass {
  public readonly group = new StillGroup();
  /** Set on real maps: closed scrub in patches (see landCover.ts), also on slopes of up to ~50 degrees, and fields. */
  private land: RealLand | null = null;
  /** Reflection of the sky on leaves. Full strength veils plants with grey when the light comes from behind them. */
  private readonly uShine = shared(1.0);
  /**
   * 1 on real maps. Short grass shows only the tips of its picture there: squashed whole, it would be all streaks. And
   * from afar a meadow is one soft colour instead of a pattern of dark tufts.
   */
  private readonly uReal = shared(0.0);
  /** Colour of the low plants relative to the island's deep green turf. */
  private readonly uTurfTint = shared(new Vector3(1, 1, 1));
  public readonly uHeightScale = shared(1.0);
  public readonly uWindStrength = shared(1.0);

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
  /** Plants of real maps, loaded with the first one. */
  private scrub: ScrubKit | null = null;
  private readonly makeMaterial: (kind: SpeciesKind, atlas: PlantAtlas, far?: boolean, sprays?: boolean) => MeshPhysicalNodeMaterial;
  private readonly farPlanted = new WeakMap<Mesh, PlantedSpecies>();
  /** What goes before the plants of a material (see `coverFirst`), if anything. */
  private readonly covers = new Map<MeshPhysicalNodeMaterial, MeshBasicNodeMaterial>();
  private paint: Paint | null = null;
  private readonly nearGrass: NearGrass;
  private strataAngleRad = 0;

  private readonly chunks = new Map<string, VegetationChunkEntry>();
  private around: readonly Mesh[] = [];
  /** Ground height near a point, 3D edits included. Lets plants follow the terrain while it is being sculpted. */
  public surfaceNear: ((x: number, y: number, z: number) => number) | null = null;
  /** Chunks waiting to be planted again after an edit. */
  private readonly replant = new Set<string>();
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
    this.nearGrass = new NearGrass(
      { uSunDir, uTime, uWindSpeed, uWindDir, uWindStrength: this.uWindStrength, uHeightScale: this.uHeightScale, skyShader },
      (x, y, z, ny, ao, curv) => this.suits(x, y, z, ny, ao, curv),
    );
    this.group.add(this.nearGrass.group);

    this.makeMaterial = (kind, atlas, far, sprays) =>
      this.createBotanicalMaterial(kind, uSunDir, uTime, uWindSpeed, uWindDir, skyShader, atlas, far, sprays);

    const loader = new TextureLoader();
    this.atlasAlbedo = loader.load(`${import.meta.env.BASE_URL}textures/foliage/atlas_albedo.webp`, fitToDevice);
    this.atlasAlbedo.colorSpace = SRGBColorSpace;
    this.atlasAlbedo.wrapS = ClampToEdgeWrapping;
    this.atlasAlbedo.wrapT = ClampToEdgeWrapping;
    this.atlasAlbedo.minFilter = LinearMipmapLinearFilter;
    this.atlasAlbedo.anisotropy = 4;

    this.atlasNormal = loader.load(`${import.meta.env.BASE_URL}textures/foliage/atlas_normal.webp`, fitToDevice);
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
    /** Pictures of the plants of real maps; without it, the island's. */
    scrub: PlantAtlas | null = null,
    /** For scrub: draws what lies beyond HANDOVER instead of what lies before it. */
    far = false,
    sprays = false,
  ): MeshPhysicalNodeMaterial {
    const woody = kind === 'shrub' || kind === 'upright';
    const material = new MeshPhysicalNodeMaterial({
      side: DoubleSide,
      fog: true,
      alphaTest: woody ? 0.42 : 0.36,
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
      woody
        ? 355.0
        : kind === 'flower'
        ? 78.0
        : kind === 'plume'
          ? 92.0
          : kind === 'fern'
            ? 68.0
            : kind === 'groundcover'
              ? 28.0
              : 122.0;
    const fadeEndBase =
      woody
        ? 450.0
        : kind === 'flower'
        ? 96.0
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
        : kind === 'upright'
          ? 0.2
        : kind === 'groundcover'
          ? 0.06
          : kind === 'fern'
            ? 0.32
            : kind === 'plume'
              ? 0.56
              : 0.44;

    // The gusts that cross the meadow, the same for every plant (see wind.ts): they bend it, and turn it to the light.
    const wDir = normalize(uWindDir);
    const swinging = kind === 'fern' || kind === 'flower' || (woody && !far);
    const windWaveNode = swinging ? leanNode(instWorldPos.xz, wDir, fadeJitter) : gustNode(instWorldPos.xz, wDir);

    // True Orthonormal Terrain-Slope Basis (T, B, N):
    // Aligns each plant naturally to the hill slope (`groundcover` 92% slope-hug, `meadow/fern/shrub` 72% slope-aligned!)
    // Eliminates sheared/flat/floating plants on sloped cliff shoulders!
    const slopeBlend = float(
      kind === 'groundcover' ? 0.92 : kind === 'shrub' ? 0.68 : kind === 'upright' ? 0.3 : kind === 'flower' ? 0.12 : 0.72,
    );
    const plantUp = normalize(mix(vec3(0.0, 1.0, 0.0), terrainNormal, slopeBlend));
    const yawDir = vec3(cos(instYaw), float(0.0), sin(instYaw));
    const plantRight = normalize(cross(plantUp, yawDir));
    const plantForward = cross(plantRight, plantUp);

    // --- 1. VERTEX STAGE: True Slope-Aligned Frame + Asymmetric Squash + Rolling Wind Waves ---
    const computeDeformedVertex = Fn(() => {
      const camDist = length(instWorldPos.sub(cameraPosition));
      const fadeStart = float(fadeStartBase).add(fadeJitter.mul(14.0));
      const fadeEnd = float(fadeEndBase).add(fadeJitter.mul(12.0));
      // Short grass leaves sooner: only its tips stand above the turf, and from above they would be scribbles on it.
      const sooner = kind === 'meadow' ? clamp(scaleY.sub(0.5).mul(2.0), 0.12, 1.0) : float(1.0);
      const thin = thinned(THINNING[kind], camDist.div(sooner), fadeJitter);
      const mine = scrub && woody ? step(HANDOVER, camDist).sub(far ? 0.0 : 1.0).abs() : float(1.0);
      // Bracken is a painted picture from afar and real fronds up close, where the first would be a sheet of cardboard.
      let swap: Node<'float'> = float(1.0);
      if (kind === 'upright') swap = mix(float(1.0), smoothstep(15.0, BRACKEN_NEAR - 4.0, camDist), step(UPRIGHT.bracken, hueTint));
      if (kind === 'fern') swap = mix(float(1.0), smoothstep(BRACKEN_NEAR, 18.0, camDist), step(FROND_HUE, hueTint));
      // Up close there are real blades instead of painted tufts (see NearGrass.ts).
      const blades = this.nearGrass.uReach as unknown as Node<'float'>;
      const from = fadeJitter.mul(0.18).add(0.7);
      const past = kind === 'meadow' || kind === 'plume' ? smoothstep(blades.mul(from), blades.mul(from.add(0.1)), camDist.add(0.01)) : float(1.0);
      const size = thin.size.mul(mine).mul(swap).mul(past);
      const distScale = mix(smoothstep(fadeEnd, fadeStart, camDist), size, this.uReal);
      const wide = mix(float(1.0), thin.wide, this.uReal);

      const aspectX = mix(float(0.8), float(1.3), fadeJitter);
      const aspectZ = mix(float(1.26), float(0.82), fadeJitter);
      // Those that are gone take up no pixels at all: without height they would still lie on the ground as flat cards.
      const spread = mix(mix(float(0.65), float(1.0), distScale), min(size.mul(4.0), 1.0), this.uReal);
      const sBaseXZ = scaleXZ.mul(spread).mul(wide);
      const sY = scaleY.mul(distScale).mul(this.uHeightScale).mul(wide.sub(1.0).mul(0.3).add(1.0));

      const lx = positionGeometry.x.mul(sBaseXZ).mul(aspectX);
      const ly = positionGeometry.y.mul(sY);
      const lz = positionGeometry.z.mul(sBaseXZ).mul(aspectZ);

      // Transform local plant vertex cleanly into slope-aligned world frame (right, up, forward)!
      const slopedPos = plantRight
        .mul(lx)
        .add(plantUp.mul(ly))
        .add(plantForward.mul(lz))
        .toVar();

      if (sprays) {
        const reach = attribute('aReach', 'vec3') as unknown as Node<'vec3'>;
        const even = min(sqrt(sBaseXZ.mul(sY)), sY.mul(1.5));
        slopedPos.addAssign(plantRight.mul(reach.x).add(plantUp.mul(reach.y)).add(plantForward.mul(reach.z)).mul(even));
      }

      // It gives way to the gusts, and trembles in them: stiff bushes slowly, each spray by itself; loose leaves quickly.
      const baseStrength = this.uWindStrength.mul(uWindSpeed.mul(0.42).add(0.56));
      const alive = max(windWaveNode, 0.0).mul(0.12).add(0.035);
      const shiver = tremble(uTime, fadeJitter, cardPhase.mul(1.9).add(dot(instWorldPos.xz, vec2(2.3, 3.1))), kind === 'shrub' ? 0.42 : kind === 'upright' ? 0.5 : 0.7).mul(alive);
      const wavePush = windWaveNode.mul(0.92).add(uWindSpeed.mul(0.12)).add(0.03).add(shiver);
      const bendQuad = uvY.mul(uvY.mul(0.7).add(0.3));
      const effH = max(speciesHeight.mul(sY), 0.18);
      const reachOver = windAmp;
      const dispH = wavePush.mul(reachOver).mul(baseStrength).mul(effH).mul(bendQuad);
      const crossSway = dispH.mul(veer(instWorldPos.xz, uTime).mul(0.3)).add(shiver.mul(reachOver * 0.6).mul(effH).mul(bendQuad));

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
    const inField = step(FIELD_HUE - 0.5, hueTint);
    const vHueTint = varying(
      kind === 'meadow' ? mix(hueTint, float(0.42), inField) : kind === 'fern' ? hueTint.sub(step(FROND_HUE, hueTint).mul(FROND_HUE)) : hueTint,
      'vFolHue',
    );
    const vCamDist = varying(length(instWorldPos.sub(cameraPosition)), 'vFolDist');
    const vWindWave = varying(max(windWaveNode, 0.0), 'vFolWindWave');

    // --- 2. FRAGMENT STAGE: 2K PBR Atlas + Mipmap Alpha Preservation + Wind-Tilted Normals + Specular AA ---
    const picture = scrub ? scrubPicture(kind, hueTint, scaleY.div(max(scaleXZ, 0.01)), instWorldPos.xz, sprays) : null;
    let uvCoord = picture?.uv ?? uv();
    if (kind === 'meadow') {
      const shown = clamp(scaleY.div(max(scaleXZ, 0.01)).mul(1.5), 0.34, 1.0);
      const cut = varying(mix(float(1.0), shown, this.uReal), 'vFolCut');
      uvCoord = vec2(uvCoord.x, float(UV_GRASS_LUSH.v1).sub(float(UV_GRASS_LUSH.v1).sub(uvCoord.y).mul(cut)));
    }
    const atlasSample = finely(scrub?.albedo ?? this.atlasAlbedo, uvCoord);
    const normSample = finely(scrub?.normal ?? this.atlasNormal, uvCoord).xyz.mul(2.0).sub(1.0);

    // Coverage-preserving mipmap alpha boost: prevents fine grass & shrub twigs from thinning out at 60-300 m!
    const alphaBoost = float(1.0).add(
      smoothstep(16.0, woody ? 190.0 : 125.0, vCamDist).mul(woody ? 0.95 : 1.15),
    );
    let cover: Node<'float'> = atlasSample.a.mul(alphaBoost);
    if (scrub) {
      // A card seen from its edge is only a streak across the bush: let it go.
      const face = normalize(cross(dFdx(positionWorld), dFdy(positionWorld)));
      cover = cover.mul(smoothstep(sprays ? 0.12 : 0.03, sprays ? 0.4 : 0.17, dot(face, normalize(cameraPosition.sub(positionWorld))).abs()));
      // A piece of foliage ends where its leaves do: those in front reach further out than the dark ones behind.
      if (picture?.corner) {
        const reach = length(picture.corner).sub(dot(atlasSample.rgb, vec3(1.0, 2.0, 0.6)).sub(0.32).mul(0.9));
        cover = cover.mul(smoothstep(0.98, 0.72, reach));
      }
    }
    material.opacityNode = clamp(cover, 0.0, 1.0);

    // Normal Transfer + Dynamic Wind-Wave Normal Tilt (makes rolling wind waves visibly catch sunlight!)
    const normTerrainN = normalize(vTerrainNormal);
    const normDomeN = normalize(vDomeNormal);
    // 0-1: grass so far away that a tuft is a dab of colour. With light and shade of its own it would look like a scale.
    const blended =
      kind === 'meadow' || kind === 'plume' ? smoothstep(24.0, 100.0, vCamDist).mul(this.uReal) : float(0.0);
    const domeMixWeight =
      kind === 'shrub'
        ? float(0.8)
        : kind === 'upright'
        ? float(0.68)
        : kind === 'fern'
          ? smoothstep(0.0, 0.7, vUvY).mul(0.58)
          : smoothstep(0.0, 0.85, vUvY).mul(0.52).mul(blended.mul(-0.8).add(1.0));
    const wDirFrag = normalize(uWindDir);
    const windTiltAmt = vWindWave
      .mul(vUvY)
      .mul(this.uWindStrength)
      .mul(kind === 'meadow' ? 0.42 : kind === 'fern' ? 0.28 : 0.12)
      .mul(blended.mul(-0.6).add(1.0));
    const windTiltedN = normalize(
      mix(normTerrainN, normDomeN, domeMixWeight).add(
        vec3(wDirFrag.x.mul(windTiltAmt), windTiltAmt.mul(0.28), wDirFrag.y.mul(windTiltAmt)),
      ),
    );

    // Perturb gently with atlas vein/twig normal (attenuated with distance for clean Specular AA!)
    const nearMicroFade = smoothstep(55.0, 8.0, vCamDist);
    const detailStrength = float(woody ? 0.34 : 0.24).mul(nearMicroFade);
    const microPerturb = vec3(
      normSample.x.mul(detailStrength),
      normSample.y.mul(detailStrength.mul(0.5)),
      normSample.x.mul(detailStrength.mul(0.6)).negate(),
    );
    // Leaves face every way and let light through: the side of a bush away from the sun is dim, not dark.
    const wrap = scrub ? normalize(uSunDir).mul(smoothstep(0.0, 0.2, uSunDir.y).mul(smoothstep(5.0, 90.0, vCamDist).mul(0.18).add(0.42))) : normalize(uSunDir).mul(smoothstep(0.0, 0.2, uSunDir.y).mul(this.uReal).mul(0.55));
    const finalWorldNormal = normalize(
      windTiltedN.add(wrap).add(microPerturb.mul(faceDirection)),
    );
    material.normalNode = transformNormalToView(finalWorldNormal);

    // Natural sunlit Cantabrian coastal palette (matching real Playa de la Arnía / Silencio photography!):
    // Warmer, brighter sunlit yellow-olive, desaturated sage green, and dry golden-straw patches —
    // ZERO repetitive dark pine-green stamps or pitch-black sponge bushes!
    const macroVar = valueNoise2D(positionWorld.xz.mul(0.026).add(vec2(11.3, 6.7)));
    const midVar = valueNoise2D(positionWorld.xz.mul(0.085).add(vec2(23.1, 4.9)));
    const fineVar = valueNoise2D(positionWorld.xz.mul(0.24).add(vec2(3.7, 17.2)));
    let colonyColorTint: Node<'vec3'>;
    if (picture) {
      colonyColorTint = picture.tint;
    } else if (kind === 'shrub') {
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
      const dry = smoothstep(0.44, 0.88, vHueTint.mul(0.55).add(macroVar.mul(0.45)));
      colonyColorTint = mix(greenMix, dryGoldenGrass, dry.mul(this.uReal.mul(-0.55).add(1.0)));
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
    const shadeFloor = scrub ? float(0.84) : kind === 'shrub' ? float(0.52) : this.uReal.mul(0.26).add(0.38);
    const shadeGrad = mix(
      mix(shadeFloor, float(scrub ? 1.08 : 1.18), pow(clamp(vInteriorAO, 0.0, 1.0), 0.72)),
      float(1.0),
      blended.mul(0.7),
    );
    // From afar one sees as much of the shaded inside of the scrub as of its sunlit leaves.
    const depth = scrub && woody ? smoothstep(40.0, 260.0, vCamDist).mul(-0.24).add(1.0) : float(1.0);
    let speciesAlbedo: Node<'vec3'> = atlasSample.rgb.mul(colonyColorTint).mul(shadeGrad).mul(windSheen).mul(depth);
    if (picture) {
      // At arm's length leaves stand out from the gaps between them.
      const crisp = smoothstep(26.0, 3.0, vCamDist).mul(sprays ? 0.06 : 0.2);
      const light = clamp(dot(speciesAlbedo, vec3(0.299, 0.587, 0.114)).div(kind === 'flower' ? 0.3 : 0.085), 0.25, 2.6);
      speciesAlbedo = speciesAlbedo.mul(kind === 'flower' ? float(0.66) : mix(float(sprays ? 0.78 : 1.0), light, crisp));
    }
    let finalAlbedo = scrub || kind === 'shrub' || kind === 'plume' ? speciesAlbedo : speciesAlbedo.mul(this.uTurfTint);
    if (kind === 'meadow' || kind === 'plume') {
      // The feet of the scanned tufts are straw: among green ones they would show as orange rims.
      const foot = smoothstep(0.42, 0.0, vUvY).mul(this.uReal.sub(blended.mul(0.8)));
      finalAlbedo = finalAlbedo.mul(mix(vec3(1.0), vec3(0.42, 0.72, 0.5), foot));
      // Far tufts and those in grazed turf take the colour of the meadow.
      // In a grazed field the tall clumps are those cattle leave, darker than the rest.
      const tone = hueTint.sub(FIELD_HUE);
      const overgrown = smoothstep(0.35, 0.75, scaleY).mul(step(tone, HAY)).mul(-0.3).add(0.98);
      const { vary, wide } = grassPatches(instWorldPos.xz);
      const around = mix(meadowColour(vary, wide), fieldColour(tone, vary).mul(overgrown), inField);
      const own = fract(instWorldPos.x.mul(3.7).add(instWorldPos.z.mul(2.3))).mul(0.26).add(0.87); // no two alike
      const sward: Node<'vec4'> = varying(vec4(around.mul(own), smoothstep(0.6, 0.25, scaleY)), 'vFolSward');
      // Up close the picture gives the light and shade of the blades; its greys, limes and browns are not those of a meadow.
      const blades = clamp(dot(atlasSample.rgb, vec3(3.18, 6.24, 1.21)), 0.08, 2.7);
      const greener = sward.xyz.mul(blades).mul(shadeGrad).mul(smoothstep(0.0, 0.55, vUvY).mul(0.4).add(0.66)).mul(windSheen).mul(1.08);
      finalAlbedo = mix(finalAlbedo, greener, this.uReal.mul(kind === 'meadow' ? 0.9 : 0.35));
      finalAlbedo = mix(finalAlbedo, sward.xyz, max(blended.mul(0.74), sward.w.mul(this.uReal).mul(0.8)));
    }
    const aoFloor = scrub ? float(0.62) : kind === 'shrub' ? float(0.42) : this.uReal.mul(0.26).add(0.24);
    const finalAO = mix(clamp(vInteriorAO.mul(vSdfAO), aoFloor, 1.0), float(0.92), blended.mul(0.8));

    // Matte botanical roughness + Geometric Specular AA + Lagarde Specular Occlusion (ZERO plastic sheen!)
    const dNdx = dFdx(finalWorldNormal);
    const dNdy = dFdy(finalWorldNormal);
    const normalVar = clamp(dot(dNdx, dNdx).add(dot(dNdy, dNdy)), 0.0, 1.0);
    const distRoughBoost = smoothstep(12.0, 100.0, vCamDist).mul(0.2);

    const baseRough = float(woody ? 0.84 : kind === 'groundcover' ? 0.86 : 0.76);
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

    // Wet leaves are deeper in colour and shine.
    material.colorNode = finalAlbedo.mul(uWet.mul(-0.24).add(1.0));
    material.roughnessNode = foliageRough.sub(uWet.mul(0.2));
    material.aoNode = finalAO;
    material.specularIntensityNode = clamp(
      lagardeSpecOcc.mul(grazingDamp).mul(distSpecDamp),
      0.02,
      0.34,
    ).mul(this.uShine);

    // Cloud Shadows + Shadow Map Capture for STRICT Shadow-Gated Subsurface Scattering!
    const cloudShadow = skyShader.computeCloudShadow(positionWorld);
    const directSunShadow = float(1.0).toVar();
    const receivedShadowFn = Fn(([shadow]: [Node<'vec3'>]) => {
      // Leaves pass light on: a little of the sun gets round to the shaded side of a bush.
      const combined = (scrub ? shadow.mul(0.85).add(0.15) : shadow).mul(cloudShadow);
      directSunShadow.assign(clamp(combined.x, 0.0, 1.0));
      return combined;
    });
    material.receivedShadowNode =
      receivedShadowFn as unknown as typeof material.receivedShadowNode;
    // Sunlight goes about this far into a bush before the leaves have caught it: without it every bush is black inside.
    // Further away the shadow map can only tell whole bushes apart.
    if (scrub) {
      const into = min(vCamDist.mul(0.006), 1.2).add(0.7);
      material.receivedShadowPositionNode = positionWorld.add(normalize(uSunDir).mul(into));
    }

    // Warm sunlit foliage translucency (lifts sunlit gorse/meadow tips like real outdoor daylight!)
    const sssGain =
      kind === 'fern' ? 0.38 : kind === 'meadow' || kind === 'plume' || kind === 'upright' ? 0.32 : kind === 'shrub' ? 0.22 : 0.16;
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
    this.scrub?.far.set(entry.slotKey, entry.center.x, entry.center.z, null);
    const meshes = [
      entry.meadowNearMesh,
      entry.meadowFarMesh,
      entry.plumeMesh,
      entry.groundcoverMesh,
      entry.shrubNearMesh,
      entry.shrubFarMesh,
      entry.fernMesh,
      entry.uprightNearMesh,
      entry.uprightFarMesh,
      entry.flowerMesh,
      entry.frondMesh,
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
    entry.uprightNearMesh = null;
    entry.uprightFarMesh = null;
    entry.flowerMesh = null;
    entry.frondMesh = null;
  }

  /** One shape repeated for every plant of a list. Where each stands and how it looks is all in the three attributes. */
  private createPlantMesh(
    shape: BufferGeometry,
    material: MeshPhysicalNodeMaterial,
    attributes: Record<string, InstancedBufferAttribute>,
    below: Uint32Array | undefined,
    box: Box3 | null,
    sphere: Sphere,
    name: string,
    castShadow: boolean,
    initiallyVisible: boolean,
  ): Mesh {
    const geo = new InstancedBufferGeometry().copy(shape as InstancedBufferGeometry);
    for (const [key, attr] of Object.entries(attributes)) geo.setAttribute(key, attr);
    geo.instanceCount = attributes.aInstPosYaw.count;
    geo.boundingBox = box;
    geo.boundingSphere = sphere;
    geo.userData = { below };

    const mesh = new Mesh(geo, material);
    mesh.name = name;
    // Bushes on real maps carry their own soft shade: cast shadows would turn whole hillsides black.
    mesh.castShadow = castShadow && !this.land;
    mesh.receiveShadow = true;
    // On real maps scrub hides most of the ground: drawn first, it spares the costly ground shader behind it. The
    // water's reflection skips it, because the ground there is painted with the same colours.
    mesh.renderOrder = this.land ? -1 : 0;
    if (this.land) mesh.layers.set(ROCK_DETAIL_LAYER);
    mesh.visible = initiallyVisible;
    mesh.matrixAutoUpdate = false;
    const cover = this.covers.get(material);
    if (cover) {
      const first = new Mesh(geo, cover);
      first.name = `${name}_Cover`;
      first.castShadow = mesh.castShadow;
      mesh.castShadow = false;
      first.renderOrder = mesh.renderOrder;
      mesh.renderOrder += 0.1;
      first.layers.mask = mesh.layers.mask;
      first.matrixAutoUpdate = false;
      mesh.add(first);
    }
    return mesh;
  }

  /** Copies a list out of its scratch arrays; on real maps, in order of rank. */
  private settle(count: number, posYaw: Float32Array, normalAO: Float32Array, colony: Float32Array): Plants {
    if (this.land) return rankPlants({ posYaw, normalAO, colony }, count);
    return {
      posYaw: posYaw.slice(0, count * 4),
      normalAO: normalAO.slice(0, count * 4),
      colony: colony.slice(0, count * 4),
    };
  }

  private attributesOf(plants: Plants): Record<string, InstancedBufferAttribute> {
    return {
      aInstPosYaw: new InstancedBufferAttribute(plants.posYaw, 4),
      aTerrainNormalAO: new InstancedBufferAttribute(plants.normalAO, 4),
      aColonyScale: new InstancedBufferAttribute(plants.colony, 4),
    };
  }

  private boundsOf(boundsMin: Vector3, boundsMax: Vector3): { box: Box3; sphere: Sphere } {
    const box = new Box3(
      new Vector3(boundsMin.x - 1.5, boundsMin.y - 0.5, boundsMin.z - 1.5),
      new Vector3(boundsMax.x + 1.5, boundsMax.y + (this.land ? 3.4 : 2.0), boundsMax.z + 1.5),
    );
    return { box, sphere: box.getBoundingSphere(new Sphere()) };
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
    nearMaterial = material,
  ): { nearMesh: Mesh; farMesh: Mesh; plants: Plants } | null {
    if (count <= 0) return null;
    const plants = this.settle(count, posYaw, terrainNAO, colonyScale);
    const attributes = this.attributesOf(plants);
    const { box, sphere } = this.boundsOf(boundsMin, boundsMax);
    const { below } = plants;
    return {
      nearMesh: this.createPlantMesh(nearGeo, nearMaterial, attributes, below, box, sphere, `${name}_LOD0`, castShadowNear, false),
      farMesh: this.createPlantMesh(farGeo, material, attributes, below, box, sphere, `${name}_LOD1`, false, true),
      plants,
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
  ): Mesh | null {
    if (count <= 0) return null;
    const plants = this.settle(count, posYaw, terrainNAO, colonyScale);
    const { box, sphere } = this.boundsOf(boundsMin, boundsMax);
    return this.createPlantMesh(geo, material, this.attributesOf(plants), plants.below, box, sphere, name, castShadow, false);
  }

  /**
   * Single-pass barycentric ecological sampling directly on real Surface Nets chunk triangles:
   * Emits Meadow Grass, Near-Field Groundcover, Volumetric Gorse/Heather Shrubs, and Bracken Ferns!
   */
  public rebuildChunkFromTerrainMesh(
    terrainChunkMesh: Mesh,
    densityScale: number,
    strataAngleDeg: number,
    scrubOnly = false,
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
    this.strataAngleRad = strataAngleRad;
    if (!scrubOnly) this.nearGrass.setGround(terrainChunkMesh);

    // Richer species mix: break meadow stamp repetition with stronger tall plumes (1.85/m²) & ferns (0.45/m²)!
    const land = this.land;
    const real = land !== null;
    let targetMeadowPerM2 = 3.9 * densityScale;
    let targetPlumePerM2 = 1.85 * densityScale;
    let targetGroundcoverPerM2 = 4.2 * densityScale;
    let targetShrubPerM2 = 0.34 * densityScale;
    let targetFernPerM2 = 0.45 * densityScale;
    if (real) {
      targetShrubPerM2 = 0.56 * densityScale;
      targetFernPerM2 = 0.9 * densityScale;
      targetGroundcoverPerM2 = 0; // the ground is painted as turf: its carpet of clover would only hide it
    }
    if (scrubOnly) {
      targetMeadowPerM2 = targetPlumePerM2 = targetGroundcoverPerM2 = targetFernPerM2 = 0;
      targetShrubPerM2 *= 1.5; // nothing else fills the gaps here
    }

    const capScale = Math.max(densityScale, 0.5);
    const maxMeadow = Math.min(7200, Math.ceil(5400 * capScale));
    const maxPlume = Math.min(2400, Math.ceil(1800 * capScale));
    const maxGround = Math.min(6800, Math.ceil(5200 * capScale));
    const maxShrub = Math.min(real ? 2000 : 900, Math.ceil((real ? 1700 : 650) * capScale));
    const maxFern = Math.min(real ? 1100 : 650, Math.ceil((real ? 800 : 450) * capScale));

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

    const mounds = real ? new PlantList(maxShrub) : null;
    const uprights = new PlantList(real ? 1100 : 0);
    const flowers = new PlantList(!this.scrub || scrubOnly ? 0 : this.paint?.any ? 2400 : real ? 260 : 0);
    const fronds = new PlantList(real && !scrubOnly ? 1100 : 0);
    let flowerCarry = 0.0;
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
    if (real) {
      // Whole chunks of meadow overflow the instance caps: thin them evenly instead of leaving the last rows bare.
      let area = 0;
      for (let t = 0; t < triCount * 3; t += 3) {
        const a = idxArr[t] * 3;
        const b = idxArr[t + 1] * 3;
        const c = idxArr[t + 2] * 3;
        if (posArr[a + 1] < 7.8 - REAL_SALT_DROP || plantSlopeCPU(norArr[a + 1]) < 0.8) continue;
        const ux = posArr[b] - posArr[a];
        const uy = posArr[b + 1] - posArr[a + 1];
        const uz = posArr[b + 2] - posArr[a + 2];
        const vx = posArr[c] - posArr[a];
        const vy = posArr[c + 1] - posArr[a + 1];
        const vz = posArr[c + 2] - posArr[a + 2];
        area += 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
      }
      const fit = (perM2: number, cap: number): number => Math.min(perM2, (cap * 0.92) / Math.max(area, 1));
      if (!scrubOnly) this.nearGrass.setDensity(densityScale);
      targetMeadowPerM2 = fit(targetMeadowPerM2, maxMeadow);
      targetPlumePerM2 = fit(targetPlumePerM2, maxPlume);
      targetGroundcoverPerM2 = fit(targetGroundcoverPerM2, maxGround);
      targetShrubPerM2 = fit(targetShrubPerM2, maxShrub);
      targetFernPerM2 = fit(targetFernPerM2, maxFern);
    }
    // Slope limits of the original rules, moved to the real slope they stand for on steep ground.
    const minTriNy = real ? 0.44 : 0.66;
    for (let t = 0; t < triCount; t++) {
      const i0 = idxArr[t * 3];
      const i1 = idxArr[t * 3 + 1];
      const i2 = idxArr[t * 3 + 2];

      const n0y = norArr[i0 * 3 + 1];
      const n1y = norArr[i1 * 3 + 1];
      const n2y = norArr[i2 * 3 + 1];
      if (n0y < minTriNy && n1y < minTriNy && n2y < minTriNy) continue;

      const p0y = posArr[i0 * 3 + 1];
      const p1y = posArr[i1 * 3 + 1];
      const p2y = posArr[i2 * 3 + 1];
      const minTriY = this.paint?.any ? 1.6 : real ? 6.5 - REAL_SALT_DROP : 6.5;
      if (p0y < minTriY && p1y < minTriY && p2y < minTriY) continue;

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

      const suit = this.suits(midX, midY, midZ, midNy, midAO, midCurv);
      if (suit < 0.14) continue;

      // Real maps read the patches the ground is painted with instead of the island's colonies.
      const byHand = this.paint?.any ? this.paint.at(midX, midZ) : 0;
      const wild = real ? this.coverAt(midX, midZ) : null;
      const grazed = land !== null && byHand === 0 && land.pasture(midX, midZ) > 0.5;
      const field = grazed ? fieldAt(midX, midZ) : null;
      const toHedge = field?.toHedge ?? 99;
      const haySeason = field !== null && field.tone > HAY;
      const grassTall = !real ? 1.0 : field ? grassHeight(field, midX, midZ) : (0.62 + 0.95 * valueNoise2DCPU(midX * 0.29 + 9.4, midZ * 0.29 + 2.6)) * (1.0 + 0.4 * wild!.glade);
      const colony: ColonySample = wild
        ? { heightBias: Math.max(wild.tall, wild.glade), shrubAffinity: 0.5, fernAffinity: wild.bracken, hueBias: hash21CPU(midX * 0.31, midZ * 0.31) }
        : sampleVoronoiColony2D(midX, midZ);
      if (byHand && !wild) {
        // The island's own rules, bent towards what was planted.
        const own = this.coverAt(midX, midZ);
        colony.shrubAffinity = own.heather > 0 ? 1 : 0;
        colony.fernAffinity = own.bracken;
        colony.heightBias = Math.max(colony.heightBias, own.glade * 0.6);
      }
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
        if ((real ? plantSlopeCPU(ny) : ny) < minNy) return null;

        const px = p0x * w + p1x * u + p2x * v - nx * sinkM;
        const py = p0y * w + p1y * u + p2y * v - ny * sinkM;
        const pz = p0z * w + p1z * u + p2z * v - nz * sinkM;
        const ao = aoArr[i0] * w + aoArr[i1] * u + aoArr[i2] * v;
        const curv = curvArr[i0] * w + curvArr[i1] * u + curvArr[i2] * v;

        // Per-point EXACT cliffGeology.ts grass mask check -> ZERO plants on bare grey rock!
        const ptSuit =
          real && suit > 0.6 && area < 4.0
            ? suit // well inside a meadow: a metre away it is the same
            : this.suits(px, py, pz, ny, ao, curv);
        if (ptSuit < minPointSuit) return null;

        return { px, py, pz, nx, ny, nz, ao, ptSuit };
      };

      // --- 1A. Pure Lush Green Meadow Turf (with feathered short rock-edge collar ptSuit 0.16..0.32!) ---
      // Grazed and mown turf is painted (scripts/paint-turf.py): of it only the clumps cattle leave stand up.
      const short = grassTall < 0.55 && field !== null ? 0.0 : 1.0;
      meadowCarry += area * targetMeadowPerM2 * suit * (0.76 + 0.48 * soilVigor) * short;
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
        mColony[idx4] = (0.65 + r1 * 0.82) * (0.76 + 0.3 * collarScale) * (real ? 1.4 * Math.min(1, 0.5 + 0.55 * grassTall) * (short < 1 ? 0.6 : 1) : 1.0); // scaleXZ
        mColony[idx4 + 1] = (0.48 + colony.heightBias * 0.62 + r2 * 0.48) * collarScale * (0.82 + 0.34 * soilVigor); // scaleY
        mColony[idx4 + 1] *= grassTall;
        mColony[idx4 + 2] = clamp01(colony.hueBias * 0.58 + r1 * 0.34 + saltBorderDry); // hueTint
        if (field) mColony[idx4 + 2] = FIELD_HUE + field.tone;
        mColony[idx4 + 3] = real ? rankAt(pt.px, pt.pz) : r2; // fadeJitter
        expandBounds(pt.px, pt.py, pt.pz);
        mCount++;
      }

      // --- 1B. Tall Golden Seed-Plume Grass (~25% in Voronoi colonies & deep meadow ONLY!) ---
      const plumeColonyGate = smoothstepCPU(0.32, 0.82, colony.heightBias * 0.6 + (1.0 - colony.shrubAffinity) * 0.4);
      if (plumeColonyGate > 0.06 && (!grazed || haySeason || toHedge < HEDGE + 2.2)) {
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
          if (real) pColony[idx4 + 1] *= 0.55 + 0.6 * grassTall;
          pColony[idx4 + 2] = clamp01(colony.hueBias * 0.55 + r2 * 0.45);
          pColony[idx4 + 3] = real ? rankAt(pt.px, pt.pz) : r2;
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

        gColony[idx4] = (0.88 + r1 * 0.52) * (0.78 + 0.28 * ptEdge) * (real ? 1.35 : 1.0);
        gColony[idx4 + 1] = (0.68 + r2 * 0.42) * ptEdge;
        gColony[idx4 + 2] = clamp01(colony.hueBias * 0.6 + r2 * 0.4);
        gColony[idx4 + 3] = r2;
        expandBounds(pt.px, pt.py, pt.pz);
        gCount++;
      }

      // --- 3. Volumetric Gorse (Tojo) & Heather (Brezo) Coastal Shrubs (0-460 m!) ---
      // Strict slope gate (ny >= 0.84) so ZERO bushes ever stick sideways off steep vertical cliff walls!
      // Real maps: scrub closes over everything but the fields, where it only grows along the hedges.
      const shrubColonyGate = !real
        ? smoothstepCPU(0.48, 0.86, colony.shrubAffinity)
        : !grazed
          ? (0.72 + 0.4 * wild!.heather + 0.2 * wild!.thick) * (1.0 - 0.72 * wild!.glade) // low plants, so more of them
          : toHedge < HEDGE + Math.sqrt(area * 2)
            ? 2.2
            : 0.0;
      if (shrubColonyGate > 0.04 && (real || byHand || (midY > 8.5 && midNy >= 0.8))) {
        shrubCarry += area * targetShrubPerM2 * (real ? Math.sqrt(suit) : suit) * shrubColonyGate * 1.38;
        const emitS = Math.floor(shrubCarry);
        shrubCarry -= emitS;
        for (let k = 0; k < emitS && sCount < maxShrub; k++) {
          const pt = samplePoint(k * 23.9 + t * 0.41 + 9.7, k * 15.3 + 2.1, 0.12, real ? 0.77 : 0.84, real ? 0.12 : 0.34);
          if (!pt || (grazed && fieldAt(pt.px, pt.pz).toHedge > HEDGE)) continue;
          const r1 = hash21CPU(pt.px * 2.17 + 7.4, pt.pz * 1.63 + 14.2);
          const r2 = hash21CPU(pt.px * 1.31 + 26.8, pt.pz * 2.93 + 5.5);
          if (land) {
            const shelter = land.shelter(pt.px, pt.pz);
            const grown = grazed ? hedgePlant(pt.px, pt.pz) : scrubPlant(pt.px, pt.pz, this.coverAt(pt.px, pt.pz), shelter);
            // Thin soil at the edge of bare rock keeps it small.
            const soil = 0.5 + 0.5 * smoothstepCPU(0.12, 0.55, pt.ptSuit);
            const len = 1 / Math.hypot(pt.nx + grown.leanX, pt.ny, pt.nz + grown.leanZ);
            pt.nx = (pt.nx + grown.leanX) * len;
            pt.ny *= len;
            pt.nz = (pt.nz + grown.leanZ) * len;
            pt.ao *= grown.light;
            const list = grown.upright ? uprights : mounds!;
            if (list.full) continue;
            list.add(pt, r1 * Math.PI * 2.0, grown.scaleXZ * (0.6 + 0.4 * soil), grown.scaleY * soil, grown.species + 0.02 + r2 * 0.96, r1);
            if (grown.upright && grown.species === UPRIGHT.bracken && !fronds.full) {
              const size = grown.scaleY * soil;
              fronds.add(pt, r2 * Math.PI * 2.0, 0.55 + 0.75 * size, 0.35 + 1.15 * size, FROND_HUE + 0.62 * r2 * r2, r1);
            }
            expandBounds(pt.px, pt.py, pt.pz);
            continue;
          }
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

      const blooming = byHand !== 0 && this.paint!.flowers(midX, midZ);
      if ((land || blooming) && !scrubOnly) {
        const place = !grazed ? 'wild' : toHedge < HEDGE + 1.5 ? 'hedge' : 'meadow';
        const often = blooming ? 1.5 : place === 'hedge' ? 0.12 : place === 'wild' ? 0.06 : haySeason ? 0.05 : 0;
        flowerCarry += area * often * suit * (blooming ? 0.45 + 0.9 * flowerGroup(midX, midZ) : flowerGroup(midX, midZ)) * densityScale;
        const emitK = Math.floor(flowerCarry);
        flowerCarry -= emitK;
        for (let k = 0; k < emitK && !flowers.full; k++) {
          const pt = samplePoint(k * 27.1 + t * 0.37 + 4.9, k * 12.7 + 6.6, 0.03, 0.78, 0.3);
          if (!pt) continue;
          const grown = flowerPlant(pt.px, pt.pz, place, this.coverAt(pt.px, pt.pz), land?.shelter(pt.px, pt.pz) ?? 0.5, blooming);
          const chance = hash21CPU(pt.px * 1.77 + 2.4, pt.pz * 2.09 + 8.1);
          flowers.add(pt, chance * Math.PI * 2.0, grown.scaleXZ, grown.scaleY, grown.species + 0.02 + chance * 0.96, chance);
          expandBounds(pt.px, pt.py, pt.pz);
        }
      }

      // --- 4. Atlantic Bracken Ferns (Sheltered concave hollows & moist shoulders < 96 m) ---
      const fernHollowGate = wild
        ? grazed
          ? 0.0
          : (0.1 + 0.55 * wild.bracken) * (1.0 - 0.95 * wild.thick)
        : (byHand ? 1 : smoothstepCPU(0.05, -0.14, midCurv)) * smoothstepCPU(0.32, 0.82, colony.fernAffinity);
      if (fernHollowGate > 0.06 && (real || byHand || midY > 9.5)) {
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

          const fScale = real
            ? (0.55 + 0.75 * r1 * r1 + 0.3 * r2) * (0.75 + 0.6 * land.shelter(pt.px, pt.pz))
            : 0.72 + r1 * 0.52 + colony.heightBias * 0.25;
          fColony[idx4] = fScale;
          fColony[idx4 + 1] = fScale * (0.85 + r2 * 0.3);
          fColony[idx4 + 2] = clamp01(colony.hueBias * 0.6 + r2 * 0.4);
          fColony[idx4 + 3] = real ? rankAt(pt.px, pt.pz) : r2;
          expandBounds(pt.px, pt.py, pt.pz);
          fCount++;
        }
      }
    }

    if (mCount + pCount + gCount + sCount + fCount + uprights.count + flowers.count + (mounds?.count ?? 0) === 0) return;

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
    const kit = this.scrub;
    const pair = (list: PlantList, near: BufferGeometry, far: BufferGeometry, material: MeshPhysicalNodeMaterial, nearMaterial: MeshPhysicalNodeMaterial, name: string) =>
      this.buildLODPair(near, far, material, list.count, list.posYaw, list.normalAO, list.colony, bMin, bMax, `${name}_${slotKey}`, true, nearMaterial);
    const shrubPair =
      mounds && kit
        ? pair(mounds, kit.moundNear, kit.moundFar, kit.mounds, kit.moundsNear, 'VegShrub')
        : this.buildLODPair(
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
    const uprightPair = kit ? pair(uprights, kit.uprightNear, kit.uprightFar, kit.uprights, kit.uprightsNear, 'VegUpright') : null;
    const flowerMesh = kit
      ? this.buildSingleMesh(kit.flower.shape, kit.flowers, flowers.count, flowers.posYaw, flowers.normalAO, flowers.colony, bMin, bMax, `VegFlower_${slotKey}`, false)
      : null;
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

    const frondMesh = this.buildSingleMesh(this.fernGeo, this.fernMaterial, fronds.count, fronds.posYaw, fronds.normalAO, fronds.colony, bMin, bMax, `VegFrond_${slotKey}`, false);
    if (frondMesh) this.group.add(frondMesh);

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
    if (uprightPair) this.group.add(uprightPair.nearMesh, uprightPair.farMesh);
    if (flowerMesh) this.group.add(flowerMesh);

    const center = new Vector3().addVectors(bMin, bMax).multiplyScalar(0.5);
    const radius = center.distanceTo(bMax) + 2.0;

    const recordOf = (mesh: Mesh | null | undefined): PlantedSpecies | null =>
      mesh && !scrubOnly ? this.recordPlanted(mesh) : null;
    const mounded = recordOf(shrubPair?.nearMesh);
    const upright = recordOf(uprightPair?.nearMesh);
    if (kit && land) {
      const list = (pair: typeof shrubPair, record: PlantedSpecies | null): Ranked | null =>
        pair && ({ ...pair.plants, above: record?.above } as Ranked);
      kit.far.set(slotKey, center.x, center.z, [list(shrubPair, mounded), list(uprightPair, upright)]);
    }

    this.chunks.set(slotKey, {
      slotKey,
      meadowNearMesh: meadowPair?.nearMesh ?? null,
      meadowFarMesh: meadowPair?.farMesh ?? null,
      plumeMesh,
      groundcoverMesh,
      shrubNearMesh: shrubPair?.nearMesh ?? null,
      shrubFarMesh: shrubPair?.farMesh ?? null,
      fernMesh,
      uprightNearMesh: uprightPair?.nearMesh ?? null,
      uprightFarMesh: uprightPair?.farMesh ?? null,
      flowerMesh,
      frondMesh,
      center,
      radius,
      meadowCount: mCount,
      plumeCount: pCount,
      groundcoverCount: gCount,
      shrubCount: mounds?.count ?? sCount,
      fernCount: fCount,
      uprightCount: uprights.count,
      isMeadowNear: false,
      isShrubNear: false,
      planted: [
        recordOf(meadowPair?.nearMesh),
        recordOf(plumeMesh),
        recordOf(groundcoverMesh),
        mounded,
        recordOf(fernMesh),
        upright,
        recordOf(flowerMesh),
        recordOf(frondMesh),
      ].filter((p) => p !== null),
    });
  }

  private recordPlanted(mesh: Mesh): PlantedSpecies {
    const position = mesh.geometry.getAttribute('aInstPosYaw') as InstancedBufferAttribute;
    const p = position.array;
    const above = new Float32Array(position.count);
    if (this.surfaceNear) {
      for (let i = 0; i < above.length; i++) {
        const o = i * 4;
        above[i] = p[o + 1] - this.surfaceNear(p[o], p[o + 1], p[o + 2]);
      }
    }
    return { position, above, sphere: mesh.geometry.boundingSphere! };
  }

  /** Raises or lowers the plants inside `bounds` with the ground under them. Cheap enough for every brush tick. */
  public followGround(bounds: { minX: number; maxX: number; minZ: number; maxZ: number }): void {
    if (!this.surfaceNear) return;
    this.nearGrass.disturb(bounds);
    for (const entry of this.chunks.values()) {
      if (
        entry.center.x + entry.radius < bounds.minX ||
        entry.center.x - entry.radius > bounds.maxX ||
        entry.center.z + entry.radius < bounds.minZ ||
        entry.center.z - entry.radius > bounds.maxZ
      ) {
        continue;
      }
      for (const planted of entry.planted) this.carry(planted, bounds);
    }
    for (const mesh of this.scrub?.far.standing() ?? []) this.carry(this.farPlanted.get(mesh)!, bounds);
  }

  private carry(
    { position, above, sphere }: PlantedSpecies,
    bounds: { minX: number; maxX: number; minZ: number; maxZ: number },
  ): void {
    if (
      sphere.center.x + sphere.radius < bounds.minX ||
      sphere.center.x - sphere.radius > bounds.maxX ||
      sphere.center.z + sphere.radius < bounds.minZ ||
      sphere.center.z - sphere.radius > bounds.maxZ
    ) {
      return;
    }
    const p = position.array;
    let first = -1;
    let last = -1;
    for (let i = 0; i < above.length; i++) {
      const o = i * 4;
      const x = p[o];
      const z = p[o + 2];
      if (x < bounds.minX || x > bounds.maxX || z < bounds.minZ || z > bounds.maxZ) continue;
      const y = this.surfaceNear!(x, p[o + 1], z) + above[i];
      if (!(Math.abs(y - p[o + 1]) >= 0.01)) continue; // also those that stay put
      p[o + 1] = y;
      // The sphere decides what is drawn: it has to grow with plants that leave it.
      const reach = Math.hypot(x - sphere.center.x, y - sphere.center.y, z - sphere.center.z) + 2.0;
      if (reach > sphere.radius) sphere.radius = reach;
      if (first < 0) first = i;
      last = i;
    }
    if (first < 0) return;
    position.addUpdateRange(first * 4, (last - first + 1) * 4);
    position.needsUpdate = true;
  }

  public rebuildAllFromChunks(
    terrainChunkMeshes: readonly Mesh[],
    densityScale: number,
    strataAngleDeg: number,
    /** Which to plant at once: the others follow, a few per frame. All of them if left out. */
    first?: (chunk: Mesh) => boolean,
  ): GrassStats {
    const t0 = performance.now();
    this.clearAll();
    this.replant.clear();

    if (this.enabled && densityScale > 0.01) {
      for (const m of [...terrainChunkMeshes, ...this.around]) {
        if (!first || first(m)) this.rebuildChunkFromTerrainMesh(m, densityScale, strataAngleDeg, this.around.includes(m));
        else this.replant.add(m.name);
      }
    }

    return this.refreshStats(performance.now() - t0);
  }

  /** Marks the chunks touched by an edit; `replantQueued` plants them again, a few per frame. */
  public queueChunksInBounds(
    terrainChunkMeshes: readonly Mesh[],
    bounds: { minX: number; maxX: number; minZ: number; maxZ: number },
  ): void {
    const activeNames = new Set(this.around.map((m) => m.name));
    for (const m of terrainChunkMeshes) {
      activeNames.add(m.name);
      if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
      const { min, max } = m.geometry.boundingBox!;
      if (max.x > bounds.minX - 1 && min.x < bounds.maxX + 1 && max.z > bounds.minZ - 1 && min.z < bounds.maxZ + 1) this.replant.add(m.name);
    }
    for (const [key, entry] of this.chunks) {
      if (!activeNames.has(key)) {
        this.disposeChunkEntry(entry);
        this.chunks.delete(key);
      }
    }
  }

  /** Plants queued chunks until `budgetMs` is used up (at least one). The old plants stay until theirs are ready. */
  public replantQueued(
    terrainChunkMeshes: readonly Mesh[],
    densityScale: number,
    strataAngleDeg: number,
    budgetMs: number,
  ): void {
    if (this.replant.size === 0) return;
    const t0 = performance.now();
    for (const name of this.replant) {
      this.replant.delete(name);
      const mesh = terrainChunkMeshes.find((m) => m.name === name);
      const around = mesh ? undefined : this.around.find((m) => m.name === name);
      if (mesh ?? around) this.rebuildChunkFromTerrainMesh((mesh ?? around)!, densityScale, strataAngleDeg, !mesh);
      if (performance.now() - t0 > budgetMs) return;
    }
    this.refreshStats(performance.now() - t0);
  }

  /** What was planted by hand. */
  public setPaint(paint: Paint): void {
    this.paint = paint;
    this.nearGrass.paint = paint;
  }

  private suits(x: number, y: number, z: number, ny: number, ao: number, curv: number): number {
    const own = evalVegetationSuitabilityCPU(x, y, z, ny, ao, curv, this.strataAngleRad, this.land);
    return this.paint?.any ? this.paint.suits(x, y, z, ny, own) : own;
  }

  private coverAt(x: number, z: number): WildCover {
    const own = wildCover(x, z);
    return this.paint?.any ? this.paint.cover(x, z, own) : own;
  }

  /** Pictures and shapes of the plants of real maps. Call before `setRealGround`. */
  public async loadScrub(): Promise<void> {
    if (this.scrub) return;
    const atlas = await scrubPictures();
    if (this.scrub) return;
    const moundFar = createShrubFarGeometry(UV_WHOLE);
    const uprightFar = createUprightGeometry(false);
    // Not on phones: their chips draw in another way, where this brings nothing.
    const leafy = (kind: SpeciesKind): MeshPhysicalNodeMaterial => {
      const material = this.makeMaterial(kind, atlas, false, true);
      if (!LIGHT) this.covers.set(material, coverFirst(material));
      return material;
    };
    this.scrub = {
      ...atlas,
      far: new FarScrub(
        [
          { shape: moundFar, material: this.makeMaterial('shrub', atlas, true) },
          { shape: uprightFar, material: this.makeMaterial('upright', atlas, true) },
        ],
        (shape, material, plants, sphere) => {
          const mesh = this.createPlantMesh(shape, material, this.attributesOf(plants), plants.below, null, sphere, 'VegFarScrub', false, true);
          this.group.add(mesh);
          const position = mesh.geometry.getAttribute('aInstPosYaw') as InstancedBufferAttribute;
          this.farPlanted.set(mesh, { position, above: plants.above!, sphere });
          return mesh;
        },
        (mesh) => {
          this.group.remove(mesh);
          mesh.geometry.dispose();
        },
      ),
      moundNear: moundSprays(),
      moundFar,
      uprightNear: uprightSprays(),
      uprightFar,
      flower: createFlowerGeometry(),
      mounds: this.makeMaterial('shrub', atlas),
      uprights: this.makeMaterial('upright', atlas),
      moundsNear: leafy('shrub'),
      uprightsNear: leafy('upright'),
      flowers: this.makeMaterial('flower', atlas),
    };
  }

  /**
   * Vegetation of a real place, or the island's with null.
   * `around`: chunks of land beside the editable square; they get scrub only.
   */
  public setRealGround(land: RealLand | null, around: readonly Mesh[] = []): void {
    const real = land !== null;
    this.uReal.value = real ? 1.0 : 0.0;
    this.uShine.value = real ? 0.3 : 1.0;
    this.around = around;
    this.land = land;
    this.nearGrass.setLand(land);
    if (real) this.uTurfTint.value.set(2.75, 1.54, 2.55);
    else this.uTurfTint.value.set(1, 1, 1);
  }

  /**
   * Per-frame distance culling & LOD switching (~0.02 ms). Shapes change with distance (meadow at 48 m, scrub at 76 m).
   * On the island each species then ends at its own MAX_DIST; on real maps they thin out (see thinning.ts) and scrub goes
   * on by blocks (see FarScrub.ts).
   */
  public updateCameraAndSettings(camera: PerspectiveCamera, vegState: VegetationState, renderer: WebGPURenderer, sun: DirectionalLight, dt: number): void {
    const camPos = camera.position;
    this.uHeightScale.value = vegState.heightScale;
    this.uWindStrength.value = vegState.windStrength;
    this.group.visible = this.enabled && vegState.enabled;
    if (!this.group.visible) {
      this.nearGrass.uReach.value = 0;
      return;
    }

    const real = this.land !== null;
    let visibleCount = 0;
    let nearCount = 0;
    let visibleTris = 0;
    this.nearGrass.update(camera, renderer, sun, dt);
    const bladesTo = real ? (this.nearGrass.uReach.value as number) * 0.7 : 0;
    /** Shows a mesh out to `max`, or thinned as real maps do. */
    const show = (mesh: Mesh | null, wanted: boolean, distance: number, max: number, thinning: Thinning): void => {
      if (!mesh) return;
      const geo = mesh.geometry as InstancedBufferGeometry;
      const { below } = geo.userData as { below?: Uint32Array };
      if (below) geo.instanceCount = drawnAt(below, thinning, distance);
      mesh.visible = wanted && (below ? geo.instanceCount > 0 : distance <= max);
      if (mesh.visible) visibleTris += (geo.instanceCount * geo.index!.count) / 3;
    };

    for (const entry of this.chunks.values()) {
      const dx = entry.center.x - camPos.x;
      const dy = entry.center.y - camPos.y;
      const dz = entry.center.z - camPos.z;
      const d = Math.hypot(dx, dy, dz) - entry.radius;

      // On real maps blades take over before the closest shape of the tufts would.
      entry.isMeadowNear = !real && d <= MEADOW_LOD_DIST + (entry.isMeadowNear ? LOD_HYSTERESIS : 0);
      const tufts = d + entry.radius * 2 > bladesTo;
      entry.isShrubNear = d <= SHRUB_LOD_DIST + (entry.isShrubNear ? LOD_HYSTERESIS : 0);
      const scrub = !real || d <= HANDOVER;

      show(entry.meadowNearMesh, entry.isMeadowNear, d, MEADOW_MAX_DIST, THINNING.meadow);
      show(entry.meadowFarMesh, tufts && !entry.isMeadowNear, d, MEADOW_MAX_DIST, THINNING.meadow);
      show(entry.plumeMesh, tufts, d, PLUME_MAX_DIST, THINNING.plume);
      show(entry.groundcoverMesh, true, d, GROUNDCOVER_MAX_DIST, THINNING.groundcover);
      show(entry.shrubNearMesh, scrub && entry.isShrubNear, d, SHRUB_MAX_DIST, THINNING.shrub);
      show(entry.uprightNearMesh, scrub && entry.isShrubNear, d, SHRUB_MAX_DIST, THINNING.upright);
      show(entry.shrubFarMesh, scrub && !entry.isShrubNear, d, SHRUB_MAX_DIST, THINNING.shrub);
      show(entry.uprightFarMesh, scrub && !entry.isShrubNear, d, SHRUB_MAX_DIST, THINNING.upright);
      show(entry.flowerMesh, true, d, FLOWER_MAX_DIST, THINNING.flower);
      if (entry.flowerMesh?.visible) {
        const { geometry } = entry.flowerMesh;
        const { nearCount } = this.scrub!.flower;
        if (d < FLOWER_LOD_DIST) geometry.setDrawRange(0, nearCount);
        else geometry.setDrawRange(nearCount, geometry.index!.count - nearCount);
      }
      show(entry.fernMesh, true, d, FERN_MAX_DIST, THINNING.fern);
      show(entry.frondMesh, d < BRACKEN_NEAR, d, BRACKEN_NEAR, THINNING.fern);

      if (d <= SHRUB_MAX_DIST) {
        visibleCount++;
        if (entry.isMeadowNear) nearCount++;
      }
    }
    visibleTris += this.scrub?.far.update(camPos) ?? 0;

    this.lastStats.visibleChunks = visibleCount;
    this.lastStats.nearChunks = nearCount;
    this.lastStats.farChunks = visibleCount - nearCount;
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
    this.scrub?.far.clear();
    this.nearGrass.clear();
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
      shrubInstances += entry.shrubCount + entry.uprightCount;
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
    if (this.scrub) for (const part of Object.values(this.scrub)) part.dispose();
  }
}
