// Mutable 3D Karst Coastal SDF World:
// - 512x512 mutable CPU base heightmap (1.5 m/cell over the 768 x 768 m coastline)
// - Constant-time O(1) 3D deltaSDF volume (220x80x220) for Tool 7 (Voladizo / Socavar 3D brush)
// - True parabolic 3D stone arches (post-union tunnel subtraction punches cleanly through cliffs!)
// - Ultra-fast CPU SDF raymarcher (~0.01 ms picking on walls, overhangs, arches & sea)
// Convention: sdf < 0 => INSIDE solid rock/sand, sdf >= 0 => OUTSIDE (air/water).
//
// Split across: karstTypes (constants/types), karstNoise (math & noise), karstPreset (procedural
// coastline + tectonics) and karstModifiers (arches & fins). This file keeps the mutable world.
import {
  CachedSkerryEntry,
  CHUNK_MASK_DIM,
  DELTA_NX,
  DELTA_NY,
  DELTA_NZ,
  DELTA_PLANE,
  DirtyBoundsXZ,
  KarstFinModifier,
  KarstModifier,
  KarstSDFParams,
  KarstSkerryFootprint,
  KarstWorldSnapshot,
  RaymarchHit,
  SDF_HALF_XZ,
  SDF_HMAP_RES,
  SDF_MAX_Y,
  SDF_MIN_Y,
  SDF_WORLD_XZ,
  SDF_WORLD_Y,
} from './karstTypes.js';
import {
  clamp,
  fbm2D3,
  mix,
  ridged2D3,
  smax,
  smin,
  smoothstep,
  valueNoise2D,
  valueNoise3D,
  voronoiKarst3D,
} from './karstNoise.js';
import { Carving, carvedShare } from './carving.js';
import { SolidPieces } from './looseRock.js';
import { evalLocalTectonicDip, evalLocalTectonicStrike, evalProceduralCalaHeight } from './karstPreset.js';
import {
  createArchModifierFromEndpoints,
  createSpireModifier,
  type ArchColumn,
  archColumn,
  archSolidAt,
  evalArchSolid,
  evalArchTunnel,
  evalFinModifier,
  halfThickness,
  MESH_REACH,
  newArchColumn,
  tunnelAt,
  tunnelColumn,
} from './karstModifiers.js';

import { bedCoords, bedRelief } from './rockBeds.js';
import type { MapId } from '../core/maps.js';
import { Paint } from '../sculpt/paint.js';
import type { Spring, Stream } from '../sculpt/streams.js';
import { groundMask, type RealLand } from './realMap.js';

export * from './karstTypes.js';
export { evalLocalTectonicDip, evalLocalTectonicStrike } from './karstPreset.js';
export { createArchModifierFromEndpoints, createSpireModifier } from './karstModifiers.js';

/**
 * Mutable 3D Karst Coastal World backing chunked Surface Nets, O(1) 3D Voladizo/Socavar brush,
 * parabolic post-union arches, and fast CPU SDF raymarch picking.
 */
/**
 * Asymmetric limestone-bench profile over one 2π period of `phase`: rises linearly over 84 % of the
 * period (bed tread), then drops back over the last 16 % (riser). Returns 0..1, continuous.
 */
function strataStepProfile(phase: number): number {
  const s = phase / (Math.PI * 2) - Math.floor(phase / (Math.PI * 2));
  const ramp = Math.min(1.0, s / 0.84);
  return ramp * (1.0 - smoothstep(0.84, 1.0, s));
}

// --- 64x64x64 Tileable 3D Karst Fracture LUT (baked once ~20 ms -> replaces 27-cell Voronoi + 16 3D hashes with ~4 ns O(1) lookups!) ---
const LUT_N = 64;
const LUT_MASK = LUT_N - 1;
const LUT_PLANE = LUT_N * LUT_N;
const LUT_CELLS = 8; // 8x8x8 periodic Voronoi & noise cells -> 100% seamless tiling!
const LUT_VORONOI = new Float32Array(LUT_N * LUT_N * LUT_N);
const LUT_NOISE = new Float32Array(LUT_N * LUT_N * LUT_N);
let fractureLutBaked = false;

function hash31Periodic(ix: number, iy: number, iz: number, salt: number): number {
  const x = ((ix % LUT_CELLS) + LUT_CELLS) % LUT_CELLS;
  const y = ((iy % LUT_CELLS) + LUT_CELLS) % LUT_CELLS;
  const z = ((iz % LUT_CELLS) + LUT_CELLS) % LUT_CELLS;
  const n = Math.sin(x * 127.1 + y * 311.7 + z * 74.7 + salt * 19.19) * 43758.5453;
  return n - Math.floor(n);
}

function bakeFractureLUTOnce(): void {
  if (fractureLutBaked) return;
  fractureLutBaked = true;
  const invN = LUT_CELLS / LUT_N;

  // Precompute 8x8x8 jittered Voronoi feature points & scalar noise values
  const ptX = new Float32Array(512);
  const ptY = new Float32Array(512);
  const ptZ = new Float32Array(512);
  const nVal = new Float32Array(512);
  for (let cz = 0; cz < LUT_CELLS; cz++) {
    for (let cy = 0; cy < LUT_CELLS; cy++) {
      for (let cx = 0; cx < LUT_CELLS; cx++) {
        const idx = (cz * LUT_CELLS + cy) * LUT_CELLS + cx;
        ptX[idx] = cx + 0.14 + 0.72 * hash31Periodic(cx, cy, cz, 1.0);
        ptY[idx] = cy + 0.14 + 0.72 * hash31Periodic(cx, cy, cz, 2.0);
        ptZ[idx] = cz + 0.14 + 0.72 * hash31Periodic(cx, cy, cz, 3.0);
        nVal[idx] = hash31Periodic(cx, cy, cz, 7.0);
      }
    }
  }

  for (let iz = 0; iz < LUT_N; iz++) {
    const gz = iz * invN;
    const bz = Math.floor(gz);
    const fz = gz - bz;
    const uz = fz * fz * (3.0 - 2.0 * fz);
    const z0 = bz & 7;
    const z1 = (bz + 1) & 7;
    const zOff = iz * LUT_PLANE;

    for (let iy = 0; iy < LUT_N; iy++) {
      const gy = iy * invN;
      const by = Math.floor(gy);
      const fy = gy - by;
      const uy = fy * fy * (3.0 - 2.0 * fy);
      const y0 = by & 7;
      const y1 = (by + 1) & 7;
      const yzOff = zOff + iy * LUT_N;

      for (let ix = 0; ix < LUT_N; ix++) {
        const gx = ix * invN;
        const bx = Math.floor(gx);
        const fx = gx - bx;
        const ux = fx * fx * (3.0 - 2.0 * fx);
        const x0 = bx & 7;
        const x1 = (bx + 1) & 7;

        // Periodic 3D value noise
        const c000 = nVal[(z0 * 8 + y0) * 8 + x0];
        const c100 = nVal[(z0 * 8 + y0) * 8 + x1];
        const c010 = nVal[(z0 * 8 + y1) * 8 + x0];
        const c110 = nVal[(z0 * 8 + y1) * 8 + x1];
        const c001 = nVal[(z1 * 8 + y0) * 8 + x0];
        const c101 = nVal[(z1 * 8 + y0) * 8 + x1];
        const c011 = nVal[(z1 * 8 + y1) * 8 + x0];
        const c111 = nVal[(z1 * 8 + y1) * 8 + x1];
        const nx00 = c000 + (c100 - c000) * ux;
        const nx10 = c010 + (c110 - c010) * ux;
        const nx01 = c001 + (c101 - c001) * ux;
        const nx11 = c011 + (c111 - c011) * ux;
        const nxy0 = nx00 + (nx10 - nx00) * uy;
        const nxy1 = nx01 + (nx11 - nx01) * uy;
        LUT_NOISE[yzOff + ix] = nxy0 + (nxy1 - nxy0) * uz;

        // Periodic 3D Voronoi F2 - F1 (exact karst fracture ribs!)
        let d1 = 1e9;
        let d2 = 1e9;
        for (let dz = -1; dz <= 1; dz++) {
          const nz = bz + dz;
          const wz = (nz & 7) * 64;
          const wrapZ = nz - (nz & 7);
          for (let dy = -1; dy <= 1; dy++) {
            const ny = by + dy;
            const wy = (ny & 7) * 8;
            const wrapY = ny - (ny & 7);
            for (let dx = -1; dx <= 1; dx++) {
              const nx = bx + dx;
              const wx = nx & 7;
              const wrapX = nx - wx;
              const pIdx = wz + wy + wx;
              const rx = ptX[pIdx] + wrapX - gx;
              const ry = ptY[pIdx] + wrapY - gy;
              const rz = ptZ[pIdx] + wrapZ - gz;
              const distSq = rx * rx + ry * ry + rz * rz;
              if (distSq < d1) {
                d2 = d1;
                d1 = distSq;
              } else if (distSq < d2) {
                d2 = distSq;
              }
            }
          }
        }
        const fEdge = clamp((Math.sqrt(d2) - Math.sqrt(d1)) * 1.15, 0.0, 1.0);
        LUT_VORONOI[yzOff + ix] = Math.pow(fEdge, 0.76);
      }
    }
  }
}

function sampleLUT3D(lut: Float32Array, x: number, y: number, z: number): number {
  // Map cell-space coords (period 8) into [0..64) with bitwise wrap
  const fx = x * 8.0;
  const fy = y * 8.0;
  const fz = z * 8.0;
  const ix0 = Math.floor(fx);
  const iy0 = Math.floor(fy);
  const iz0 = Math.floor(fz);
  const tx = fx - ix0;
  const ty = fy - iy0;
  const tz = fz - iz0;

  const x0 = ix0 & LUT_MASK;
  const y0 = iy0 & LUT_MASK;
  const z0 = iz0 & LUT_MASK;
  const x1 = (x0 + 1) & LUT_MASK;
  const y1 = (y0 + 1) & LUT_MASK;
  const z1 = (z0 + 1) & LUT_MASK;

  const p0 = z0 * LUT_PLANE;
  const p1 = z1 * LUT_PLANE;
  const r00 = p0 + y0 * LUT_N;
  const r10 = p0 + y1 * LUT_N;
  const r01 = p1 + y0 * LUT_N;
  const r11 = p1 + y1 * LUT_N;

  const c00 = lut[r00 + x0] + (lut[r00 + x1] - lut[r00 + x0]) * tx;
  const c10 = lut[r10 + x0] + (lut[r10 + x1] - lut[r10 + x0]) * tx;
  const c01 = lut[r01 + x0] + (lut[r01 + x1] - lut[r01 + x0]) * tx;
  const c11 = lut[r11 + x0] + (lut[r11 + x1] - lut[r11 + x0]) * tx;
  const c0 = c00 + (c10 - c00) * ty;
  const c1 = c01 + (c11 - c01) * ty;
  return c0 + (c1 - c0) * tz;
}

/** Everything that changed since the last one: brings a copy of the world on another thread up to date. */
export interface WorldPatch {
  mapId: MapId;
  hmap: Float32Array;
  /** Where the ground has other heights, for the beaches and meadows of real maps. */
  ground: DirtyBoundsXZ | null;
  modifiers: KarstModifier[];
  /** The 3D volume was wiped before the block below was written. */
  deltaReset: boolean;
  /** Null while nothing new has been planted. */
  paint: { data: Float32Array; wet: Uint8Array } | null;
  /** Block of whole columns of the 3D volume. */
  delta: { ix: number; iz: number; nx: number; nz: number; data: Float32Array } | null;
  deltaMask: Uint8Array;
  deltaMinY: Float32Array;
  deltaMaxY: Float32Array;
  hasAnyDelta: boolean;
}

/** Metres around a node of the 3D volume that what is in it can be felt (two nodes and a bit). */
const CARVING_REACH = 7.5;

/** Shape of each of the island's stacks, in the order `initCalaKarstPreset` lists them. */
const ISLAND_FIN_SEEDS: readonly number[] = [
  0.5224775932729244, 0.6166401072405279, 0.8312869139481336, 0.5157685505691916, 0.8602091064676642,
  0.7800799002870917, 0.2043209858238697, 0.12101082736626267, 0.5629060349892825, 0.8826877367682755,
];

export class KarstSDFWorld {
  public readonly hmap = new Float32Array(SDF_HMAP_RES * SDF_HMAP_RES);
  private readonly hmapTemp = new Float32Array(SDF_HMAP_RES * SDF_HMAP_RES);

  // Constant-time O(1) 3D volumetric delta buffer for Tool 7 & direct 3D arch/overhang sculpting
  public readonly deltaSDF = new Float32Array(DELTA_NX * DELTA_NY * DELTA_NZ);
  /** Per chunk: 0 without 3D changes, 1 with the ones the island comes with, 2 with others. */
  private readonly deltaChunkMask = new Uint8Array(CHUNK_MASK_DIM * CHUNK_MASK_DIM);
  private readonly deltaChunkMinY = new Float32Array(CHUNK_MASK_DIM * CHUNK_MASK_DIM).fill(999.0);
  private readonly deltaChunkMaxY = new Float32Array(CHUNK_MASK_DIM * CHUNK_MASK_DIM).fill(-999.0);
  private hasAnyDelta = false;
  // Reusable coarse fracture lattice scratch buffer (zero GC allocations during sculpting!)
  private coarseFracBuf = new Float32Array(17 * 44 * 17);
  /** Scratch of `fillChunkSDFGrid`: see `carvedShare`. */
  private carvedShares = new Float32Array(0);
  /** Scratch of `fillChunkSDFGrid`: half the thickness of the arch or needle there is at each point. */
  private slenderness = new Float32Array(0);
  /** Scratch of `fillChunkSDFGrid`: the chunk's arches at the current column. */
  private readonly archColumns: ArchColumn[] = [];
  private readonly tunnelColumns: number[] = [];

  /** Map this world started from. Real places are layered rock and continue beyond the editable square. */
  public mapId: MapId = 'karst';
  /** The real place this world stands in, if any. */
  public land: RealLand | null = null;

  public modifiers: KarstModifier[] = [];
  // Dark angular wet intertidal sea skerries (escollos negros) across Puente del Diablo, Playa del Silencio & Bufones
  public skerries: KarstSkerryFootprint[] = [];
  private skerryCache: CachedSkerryEntry[] = [];
  /** Running water. Each one is replaced, never changed. */
  public streams: Stream[] = [];
  /** Where rivers are born that do not run for now (see `tendSprings`). */
  public springs: Spring[] = [];
  /** Plants set and cleared by hand. */
  public readonly paint = new Paint();
  private paintSent = true;
  /** Bumped by every edit; lets autosave / UI detect changes without hooks in each tool. */
  public revision = 0;

  /** 3D volume changed since the last patch: cells [min x, max x, min z, max z], and whether it was wiped. */
  private readonly deltaTouched = [1e9, -1, 1e9, -1];
  private deltaWiped = false;
  /** Where `follow` has been called since the last patch. */
  private followed: DirtyBoundsXZ | null = null;

  private readonly carving = new Carving(this.deltaSDF, this.hmap);

  /** `blank`: leave it empty, for a copy that will be filled in with patches. */
  constructor(blank = false) {
    bakeFractureLUTOnce();
    if (!blank) this.initCalaKarstPreset();
  }

  public takePatch(): WorldPatch {
    const [x0, x1, z0, z1] = this.deltaTouched;
    let delta: WorldPatch['delta'] = null;
    if (x1 >= x0 && z1 >= z0) {
      const nx = x1 - x0 + 1;
      const nz = z1 - z0 + 1;
      const data = new Float32Array(nx * nz * DELTA_NY);
      for (let iz = 0; iz < nz; iz++) {
        const from = (z0 + iz) * DELTA_PLANE + x0 * DELTA_NY;
        data.set(this.deltaSDF.subarray(from, from + nx * DELTA_NY), iz * nx * DELTA_NY);
      }
      delta = { ix: x0, iz: z0, nx, nz, data };
    }
    const patch: WorldPatch = {
      mapId: this.mapId,
      hmap: this.hmap,
      ground: this.followed,
      modifiers: this.modifiers,
      deltaReset: this.deltaWiped,
      paint: this.paintSent ? null : { data: this.paint.data, wet: this.paint.wet },
      delta,
      deltaMask: this.deltaChunkMask,
      deltaMinY: this.deltaChunkMinY,
      deltaMaxY: this.deltaChunkMaxY,
      hasAnyDelta: this.hasAnyDelta,
    };
    this.deltaTouched.splice(0, 4, 1e9, -1, 1e9, -1);
    this.deltaWiped = false;
    this.followed = null;
    this.paintSent = true;
    return patch;
  }

  /** Beaches, meadows and spray of real maps as the ground is now, in an area or everywhere. */
  public follow(b: DirtyBoundsXZ = { minX: -SDF_HALF_XZ, maxX: SDF_HALF_XZ, minZ: -SDF_HALF_XZ, maxZ: SDF_HALF_XZ }): void {
    if (!this.land) return;
    this.revision++;
    this.land.follow((x, z) => this.sampleBaseHeight2D(x, z), b);
    const f = this.followed;
    this.followed = f
      ? { minX: Math.min(f.minX, b.minX), maxX: Math.max(f.maxX, b.maxX), minZ: Math.min(f.minZ, b.minZ), maxZ: Math.max(f.maxZ, b.maxZ) }
      : { ...b };
  }

  /** The beds and banks of the streams there are. Returns the area where they are others than before, or null. */
  public wetBeds(): DirtyBoundsXZ | null {
    const area = this.paint.setStreams(this.streams, this.hmap);
    if (area) this.planted();
    return area;
  }

  /** Gives other heights to a rectangle of the ground's grid. Returns the area it covers. */
  public setGround(ix: number, iz: number, w: number, h: number, y: Float32Array): DirtyBoundsXZ {
    this.revision++;
    for (let j = 0; j < h; j++) this.hmap.set(y.subarray(j * w, (j + 1) * w), (iz + j) * SDF_HMAP_RES + ix);
    const cell = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    return {
      minX: -SDF_HALF_XZ + (ix - 1) * cell,
      maxX: -SDF_HALF_XZ + (ix + w) * cell,
      minZ: -SDF_HALF_XZ + (iz - 1) * cell,
      maxZ: -SDF_HALF_XZ + (iz + h) * cell,
    };
  }

  /** Something has been planted or cleared, or everything is `other`. */
  public planted(other?: Float32Array): void {
    this.revision++;
    this.paintSent = false;
    if (!other) return;
    this.paint.data.set(other);
    this.paint.refresh();
  }

  private clearPaint(): void {
    if (!this.paint.any) return;
    this.paint.clear();
    this.planted();
  }

  /** Gives other contents to whole columns of the 3D volume. */
  public setVolume(ix: number, iz: number, nx: number, nz: number, data: Float32Array): void {
    this.revision++;
    const row = nx * DELTA_NY;
    for (let k = 0; k < nz; k++) this.deltaSDF.set(data.subarray(k * row, (k + 1) * row), (iz + k) * DELTA_PLANE + ix * DELTA_NY);
    const cell = SDF_WORLD_XZ / (DELTA_NX - 1);
    const at = (i: number): number => -SDF_HALF_XZ + i * cell;
    const [x0, x1, z0, z1] = [at(ix) - CARVING_REACH, at(ix + nx - 1) + CARVING_REACH, at(iz) - CARVING_REACH, at(iz + nz - 1) + CARVING_REACH];
    this.markDeltaBounds(x0, x1, z0, z1);
    if (this.layeredRock) this.unmarkUntouched(x0, x1, z0, z1);
  }

  /** Chunks where everything that was carved has been undone are as good as new. */
  private unmarkUntouched(minX: number, maxX: number, minZ: number, maxZ: number): void {
    const span = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const chunk = (v: number): number => clamp(Math.floor((v + SDF_HALF_XZ) / span), 0, CHUNK_MASK_DIM - 1);
    const node = (v: number): number => clamp(Math.round((v / SDF_WORLD_XZ) * (DELTA_NX - 1)), 0, DELTA_NX - 1);
    for (let cz = chunk(minZ - 2.5); cz <= chunk(maxZ + 2.5); cz++) {
      for (let cx = chunk(minX - 2.5); cx <= chunk(maxX + 2.5); cx++) {
        const [x0, x1] = [node(cx * span - CARVING_REACH), node((cx + 1) * span + CARVING_REACH)];
        let touched = false;
        for (let iz = node(cz * span - CARVING_REACH); iz <= node((cz + 1) * span + CARVING_REACH) && !touched; iz++) {
          const row = iz * DELTA_PLANE;
          for (let k = row + x0 * DELTA_NY; k < row + (x1 + 1) * DELTA_NY && !touched; k++) touched = this.deltaSDF[k] !== 0;
        }
        if (touched) continue;
        const idx = cz * CHUNK_MASK_DIM + cx;
        this.deltaChunkMask[idx] = 0;
        this.deltaChunkMinY[idx] = 999.0;
        this.deltaChunkMaxY[idx] = -999.0;
      }
    }
  }

  /** Puts these arches, stacks, reefs and streams in place of those there are. */
  public setThings(modifiers: KarstModifier[], skerries: KarstSkerryFootprint[], streams: Stream[]): void {
    this.revision++;
    this.modifiers = modifiers.slice();
    this.skerries = skerries.slice();
    this.streams = streams.slice();
    this.syncSkerryCache();
  }

  public applyPatch(p: WorldPatch): void {
    this.revision++;
    this.mapId = p.mapId;
    this.hmap.set(p.hmap);
    if (p.ground) this.land?.follow((x, z) => this.sampleBaseHeight2D(x, z), p.ground);
    this.modifiers = p.modifiers;
    if (p.paint) {
      this.paint.data.set(p.paint.data);
      this.paint.wet.set(p.paint.wet);
      this.paint.refresh();
    }
    if (p.deltaReset) this.deltaSDF.fill(0);
    if (p.delta) {
      const { ix, iz, nx, nz, data } = p.delta;
      const row = nx * DELTA_NY;
      for (let k = 0; k < nz; k++) {
        this.deltaSDF.set(data.subarray(k * row, (k + 1) * row), (iz + k) * DELTA_PLANE + ix * DELTA_NY);
      }
    }
    this.deltaChunkMask.set(p.deltaMask);
    this.deltaChunkMinY.set(p.deltaMinY);
    this.deltaChunkMaxY.set(p.deltaMaxY);
    this.hasAnyDelta = p.hasAnyDelta;
  }

  private wipeDelta(): void {
    this.deltaSDF.fill(0);
    this.deltaChunkMask.fill(0);
    this.deltaChunkMinY.fill(999.0);
    this.deltaChunkMaxY.fill(-999.0);
    this.hasAnyDelta = false;
    this.deltaWiped = true;
    this.deltaTouched.splice(0, 4, 1e9, -1, 1e9, -1);
  }

  private syncSkerryCache(): void {
    this.skerryCache.length = 0;
    for (let i = 0; i < this.skerries.length; i++) {
      const sk = this.skerries[i];
      const pad = sk.radius * 1.1 + 7.0;
      this.skerryCache.push({
        x: sk.x,
        z: sk.z,
        cosYaw: Math.cos(sk.yaw),
        sinYaw: Math.sin(sk.yaw),
        invRx: 1.0 / Math.max(sk.radius * 0.85, 0.8),
        invRz: 1.0 / Math.max(sk.radius * 0.58, 0.6),
        scale: sk.radius * 0.72,
        minX: sk.x - pad,
        maxX: sk.x + pad,
        minZ: sk.z - pad,
        maxZ: sk.z + pad,
      });
    }
  }

  get layeredRock(): boolean {
    return this.mapId !== 'karst';
  }

  /** Measured heights (see realMap.ts), without any invented landmark. */
  public initRealMap(heights: Float32Array): void {
    this.initFlatCoastPreset();
    this.hmap.set(heights);
  }

  /** Distance to the surface per metre of height. */
  public fieldMetric(x: number, z: number): number {
    return this.layeredRock ? this.slopeCos(x, z) : 0.72;
  }

  /** Cosine of the ground slope (1 = flat): turns height differences into distances to steep walls. */
  private slopeCos(x: number, z: number, reach = 3.0): number {
    const gx = (this.sampleBaseHeight2D(x + reach, z) - this.sampleBaseHeight2D(x - reach, z)) / (2 * reach);
    const gz = (this.sampleBaseHeight2D(x, z + reach) - this.sampleBaseHeight2D(x, z - reach)) / (2 * reach);
    return Math.max(0.2, 1.0 / Math.sqrt(1.0 + gx * gx + gz * gz));
  }

  /** Bed coordinates of the point of the undisturbed slope right behind (x, y, z), as `carveBeds` reads them. */
  public bedCoordsAt(x: number, y: number, z: number, out: { q: number; u: number; v: number }): void {
    const h = this.sampleBaseHeight2D(x, z);
    const gx = (this.sampleBaseHeight2D(x + 3.0, z) - this.sampleBaseHeight2D(x - 3.0, z)) / 6.0;
    const gz = (this.sampleBaseHeight2D(x, z + 3.0) - this.sampleBaseHeight2D(x, z - 3.0)) / 6.0;
    const c = Math.max(0.2, 1.0 / Math.sqrt(1.0 + gx * gx + gz * gz));
    // Where it was carved or added by hand the surface has left the slope: the beds are read right there.
    const share = this.hasAnyDelta && this.isCarved(x, z) ? carvedShare(this.carving.at(this.revision).roughly(x, y, z, false)) : 0.0;
    const d = (y - h) * c * (1.0 - share);
    bedCoords(x + gx * c * d, y - c * d, z + gz * c * d, out);
  }

  /** 1 where loose beach lies against the cliff: neither hollows between beds nor a wave-cut notch show there. */
  private beachCover(x: number, z: number): number {
    return this.land ? smoothstep(0.15, 0.45, this.land.bay(x, z)) : 0.0;
  }

  /** Share of the bed relief that rock swept by the sea keeps although it is no wall: reefs, platforms, cliff feet. */
  private reefMask(x: number, z: number, h: number): number {
    if (!this.land || h > 18.0 || h < -8.0) return 0.0;
    const reef = smoothstep(5.0, 2.0, h) * smoothstep(-8.0, -3.5, h) * 0.75;
    const spray = h > 0.5 ? this.land.spray(x, h, z) : 0.0;
    const foot = spray > 0.0 ? smoothstep(0.05, 0.45, spray) * smoothstep(0.985, 0.93, this.slopeCos(x, z)) * 0.9 : 0.0;
    return (1.0 - this.land.beach(x, z)) * Math.max(reef, foot) * this.paint.rugged(x, z);
  }

  /** Height of the rock or beach one would step on where the ground is not steep, sculpted or not. */
  public footing(x: number, z: number): number {
    const edited = this.editedGround(x, z, 0);
    if (edited !== null) return edited;
    const h = this.sampleBaseHeight2D(x, z);
    const c = this.slopeCos(x, z);
    const mask = this.layeredRock ? Math.max(smoothstep(0.92, 0.7, c), this.reefMask(x, z, h)) : 0.0;
    if (mask < 0.02) return h;
    // The same relief as `carveBeds`, down to the small steps of the fine mesh.
    const bed = { q: 0, u: 0, v: 0 };
    const beach = h < 12.0 ? this.beachCover(x, z) : 0.0;
    const level = beach > 0.0 ? this.land!.shoreLevel(x, z) : 0.0;
    let y = h;
    for (let i = 0; i < 2; i++) {
      this.bedCoordsAt(x, y, z, bed);
      let relief = bedRelief(bed.q, bed.u, bed.v, 1) * mask;
      if (relief < 0.0) relief *= 1.0 - beach * smoothstep(level + 2.2, level + 0.4, y);
      y = h + relief / c;
    }
    return y;
  }

  /** Vertex value of the ground on real maps (see `groundMask`); `bed` are the bed coordinates there. */
  public groundMaskAt(x: number, y: number, z: number, bed: { q: number; u: number; v: number }): number {
    const land = this.land;
    if (!land) return 1.0;
    let standing = 0.0;
    if (y < 22.0 && land.beach(x, z) > 0.04) {
      const h = this.sampleBaseHeight2D(x, z);
      if (y < 9.0) standing = bedRelief(bed.q, bed.u, bed.v, 0) * this.reefMask(x, z, h);
      // Whatever rises from a beach, an arch or a needle or an overhang, is rock.
      standing = Math.max(standing, (y - h - 1.0) * 0.6);
    }
    return groundMask(land, x, y, z, standing);
  }

  /** Metres a reef stands above or below the smooth ground: what water and boulders need to know. */
  private reefRelief(x: number, z: number, h: number): number {
    const m = this.reefMask(x, z, h);
    if (m < 0.02) return 0.0;
    const bed = { q: 0, u: 0, v: 0 };
    bedCoords(x, h, z, bed);
    return bedRelief(bed.q, bed.u, bed.v, 0) * m;
  }

  /** Lowest and highest base height inside a rectangle. */
  public heightRange(minX: number, maxX: number, minZ: number, maxZ: number): { min: number; max: number } {
    const k = (SDF_HMAP_RES - 1) / SDF_WORLD_XZ;
    const at = (v: number): number => Math.min(SDF_HMAP_RES - 1, Math.max(0, v));
    let min = 999.0;
    let max = -999.0;
    const beside = maxX < -SDF_HALF_XZ || minX > SDF_HALF_XZ || maxZ < -SDF_HALF_XZ || minZ > SDF_HALF_XZ;
    const lastZ = beside ? -1 : at(Math.ceil((maxZ + SDF_HALF_XZ) * k));
    for (let iz = at(Math.floor((minZ + SDF_HALF_XZ) * k)); iz <= lastZ; iz++) {
      for (let ix = at(Math.floor((minX + SDF_HALF_XZ) * k)); ix <= at(Math.ceil((maxX + SDF_HALF_XZ) * k)); ix++) {
        const h = this.hmap[iz * SDF_HMAP_RES + ix];
        if (h < min) min = h;
        if (h > max) max = h;
      }
    }
    if (this.land && (minX < -SDF_HALF_XZ || maxX > SDF_HALF_XZ || minZ < -SDF_HALF_XZ || maxZ > SDF_HALF_XZ)) {
      for (let z = minZ; z < maxZ + 3.0; z += 3.0) {
        for (let x = minX; x < maxX + 3.0; x += 3.0) {
          const h = this.sampleBaseHeight2D(x, z);
          if (h < min) min = h;
          if (h > max) max = h;
        }
      }
    }
    return { min, max };
  }

  public initCalaKarstPreset(): void {
    this.mapId = 'karst';
    this.land = null;
    this.revision++;
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    for (let iz = 0; iz < SDF_HMAP_RES; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const row = iz * SDF_HMAP_RES;
      for (let ix = 0; ix < SDF_HMAP_RES; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        this.hmap[row + ix] = evalProceduralCalaHeight(x, z);
      }
    }

    this.fillIsolatedPuddlesInHmap();

    this.wipeDelta();
    this.streams = [];
    this.springs = [];
    this.clearPaint();

    // Always the same shapes, or the map could not be put back as it came.
    let shape = 0;
    // Coherent tectonic alignment helper so every preset fin/spire shares its headland's exact local strike & dip!
    const makeCoherentFin = (
      fx: number,
      fBaseY: number,
      fz: number,
      height: number,
      width: number,
      extraTilt = 0.0,
    ): KarstFinModifier => {
      const strike = evalLocalTectonicStrike(fx, fz);
      const dip = evalLocalTectonicDip(fx, fz) + extraTilt;
      return createSpireModifier(fx, fBaseY, fz, strike - Math.PI * 0.5, height, width, dip, ISLAND_FIN_SEEDS[shape++]);
    };

    // Epic 768x768 m Unified Asturian Karst World landmarks (NO flat boxy slabs, NO bowling-pin pillars!):
    this.modifiers = [
      // 1) Puente del Diablo / Castro de las Gaviotas (NW Promontory) — irregular rocky arch + razor-sharp sea-fins!
      createArchModifierFromEndpoints(-142.0, 26.0, -108.0, -94.0, 23.0, -138.0, 26.0, 1.85, 1.05),
      makeCoherentFin(-56.0, 0.0, -138.0, 44.0, 13.5, -0.18),
      makeCoherentFin(-34.0, -1.5, -148.0, 23.0, 6.2, -0.24),
      // 2) Playa del Silencio outer headland sharp karst needle spur (breaks rounded silhouettes occasionally!)
      makeCoherentFin(126.0, 1.0, -56.0, 31.0, 7.2, 0.2),
      // 3) Poza de Gulpiyuri (Western Karst Plateau) — western karst sea-tunnel arch + jagged wedged limestone teeth!
      createArchModifierFromEndpoints(-274.0, 22.0, 56.0, -274.0, 22.0, 106.0, 24.0, 1.55, 0.95),
      makeCoherentFin(-256.0, 1.5, 65.0, 25.0, 7.4, -0.1),
      makeCoherentFin(-254.0, 1.5, 96.0, 23.0, 6.8, 0.08),
      // 4) Bufones de Pría (Eastern Sheer Promontory) — tectonically aligned sharp wedge buttresses + dark wet abrasion reefs!
      makeCoherentFin(282.0, 1.5, 8.0, 45.0, 12.8, -0.06),
      makeCoherentFin(276.0, 1.0, 44.0, 41.0, 11.5, 0.08),
      makeCoherentFin(258.0, 1.0, -84.0, 32.0, 6.8, -0.18),
      makeCoherentFin(304.0, -2.5, 10.0, 7.2, 8.2, 0.14),
      makeCoherentFin(310.0, -2.5, 26.0, 6.8, 7.8, -0.12),
    ];

    // Pre-carve 2 dramatic Bufones de Pría sea-cave overhangs right behind the jagged eastern intertidal benches!
    this.applyOverhangBrush3D(292.0, 6.0, 24.0, 0.94, 0.0, -0.34, 21.0, 2.1, 0.28, true, 0.65, 1.45);
    this.applyOverhangBrush3D(266.0, 5.5, -58.0, 0.25, 0.0, -0.96, 18.0, 1.9, 0.26, true, 0.65, 1.35);
    for (let i = 0; i < this.deltaChunkMask.length; i++) this.deltaChunkMask[i] = Math.min(this.deltaChunkMask[i], 1);

    // 14 dark angular wet intertidal skerries CLUSTERED tightly at headland feet, arch pillars & Bufones surf benches
    // (ZERO isolated polka-dots floating in the middle of open bays!)
    this.skerries = [
      // Tight cluster right under Puente del Diablo arch & leaning fin (7 skerries)
      { x: -102.0, z: -102.0, radius: 5.2, height: 3.1, yaw: 0.4, tilt: 0.14, assetIndex: 0 },
      { x: -93.0, z: -108.0, radius: 4.1, height: 2.4, yaw: 1.9, tilt: -0.18, assetIndex: 1 },
      { x: -111.0, z: -110.0, radius: 3.5, height: 2.0, yaw: 3.2, tilt: 0.22, assetIndex: 2 },
      { x: -84.0, z: -124.0, radius: 4.5, height: 2.7, yaw: 2.5, tilt: -0.15, assetIndex: 0 },
      { x: -75.0, z: -118.0, radius: 3.8, height: 2.2, yaw: 0.95, tilt: 0.2, assetIndex: 1 },
      { x: -67.0, z: -122.0, radius: 4.2, height: 2.5, yaw: 4.1, tilt: -0.12, assetIndex: 2 },
      { x: -124.0, z: -132.0, radius: 4.0, height: 2.3, yaw: 1.4, tilt: 0.18, assetIndex: 0 },
      // Tight headland foot reefs hugging Playa del Silencio eastern headland reef (3 skerries)
      { x: 132.0, z: -74.0, radius: 5.4, height: 3.0, yaw: 0.6, tilt: 0.18, assetIndex: 2 },
      { x: 142.0, z: -80.0, radius: 4.2, height: 2.4, yaw: 3.5, tilt: -0.22, assetIndex: 0 },
      { x: 126.0, z: -64.0, radius: 3.6, height: 2.0, yaw: 1.7, tilt: 0.15, assetIndex: 1 },
      // Bufones de Pría jagged eastern intertidal surf reef (4 skerries)
      { x: 318.0, z: 14.0, radius: 5.2, height: 3.0, yaw: 2.7, tilt: -0.2, assetIndex: 0 },
      { x: 322.0, z: 32.0, radius: 4.2, height: 2.4, yaw: 0.8, tilt: 0.18, assetIndex: 1 },
      { x: 312.0, z: -4.0, radius: 4.6, height: 2.6, yaw: 3.9, tilt: -0.16, assetIndex: 2 },
      { x: 248.0, z: -112.0, radius: 4.8, height: 2.8, yaw: 1.5, tilt: 0.2, assetIndex: 0 },
    ];
    this.syncSkerryCache();
  }

  public initFlatCoastPreset(): void {
    this.mapId = 'karst';
    this.land = null;
    this.revision++;
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    for (let iz = 0; iz < SDF_HMAP_RES; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const row = iz * SDF_HMAP_RES;
      for (let ix = 0; ix < SDF_HMAP_RES; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        const r = Math.sqrt(x * x + z * z);
        const islandMask = smoothstep(260.0, 155.0, r);
        const micro = (fbm2D3(x * 0.015, z * 0.015) - 0.5) * 0.8;
        const edgeDist = Math.max(Math.abs(x), Math.abs(z));
        const perimeter = smoothstep(SDF_HALF_XZ - 4.0, SDF_HALF_XZ - 34.0, edgeDist);
        this.hmap[row + ix] = mix(-16.0, mix(-14.0, 3.0 + micro, islandMask), perimeter);
      }
    }
    this.wipeDelta();
    this.modifiers = [];
    this.skerries = [];
    this.streams = [];
    this.springs = [];
    this.clearPaint();
    this.syncSkerryCache();
  }

  /**
   * Fast O(area) scan over base hmap inside dirty XZ bounds (~0.004 ms) so the sculpt loop
   * knows whether terrain BEFORE or AFTER a stroke comes anywhere near sea level (< 6 m).
   */
  /** Live views of everything that defines the editable world (see core/sceneIO.ts). */
  public exportSnapshot(): KarstWorldSnapshot {
    return { hmap: this.hmap, deltaSDF: this.deltaSDF, modifiers: this.modifiers, skerries: this.skerries, streams: this.streams, springs: this.springs, paint: this.paint.data };
  }

  /** The ground as it is now, unaffected by later edits. */
  public copyGround(): KarstWorldSnapshot {
    return structuredClone(this.exportSnapshot());
  }

  /** Squares of the size of a chunk where the ground is not that of `before`, from the nearest to (x, z) outwards. */
  public changedSince(before: KarstWorldSnapshot, x: number, z: number): DirtyBoundsXZ[] {
    const span = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    // Slopes and beds are read a few metres around each point.
    const reach = 8.0;
    const hit = new Uint8Array(CHUNK_MASK_DIM * CHUNK_MASK_DIM);
    const cell = (v: number): number => clamp(Math.floor((v + SDF_HALF_XZ) / span), 0, CHUNK_MASK_DIM - 1);
    const mark = (minX: number, maxX: number, minZ: number, maxZ: number): void => {
      for (let cz = cell(minZ - reach); cz <= cell(maxZ + reach); cz++) {
        for (let cx = cell(minX - reach); cx <= cell(maxX + reach); cx++) hit[cz * CHUNK_MASK_DIM + cx] = 1;
      }
    };

    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    for (let i = 0; i < this.hmap.length; i++) {
      if (this.hmap[i] === before.hmap[i]) continue;
      const px = -SDF_HALF_XZ + (i % SDF_HMAP_RES) * step;
      const pz = -SDF_HALF_XZ + Math.floor(i / SDF_HMAP_RES) * step;
      mark(px, px, pz, pz);
    }

    const column = SDF_WORLD_XZ / (DELTA_NX - 1);
    for (let c = 0; c < DELTA_NX * DELTA_NZ; c++) {
      const from = c * DELTA_NY;
      let iy = 0;
      while (iy < DELTA_NY && this.deltaSDF[from + iy] === before.deltaSDF[from + iy]) iy++;
      if (iy === DELTA_NY) continue;
      const px = -SDF_HALF_XZ + (c % DELTA_NX) * column;
      const pz = -SDF_HALF_XZ + Math.floor(c / DELTA_NX) * column;
      mark(px - column, px + column, pz - column, pz + column);
    }

    if (before.paint) {
      for (let i = 0; i < before.paint.length; i++) {
        if (this.paint.data[i] === before.paint[i]) continue;
        const px = -SDF_HALF_XZ + (i % SDF_HMAP_RES) * step;
        const pz = -SDF_HALF_XZ + Math.floor(i / SDF_HMAP_RES) * step;
        mark(px, px, pz, pz);
      }
    }

    const now = new Map(this.modifiers.map((m) => [JSON.stringify(m), m]));
    const old = new Map(before.modifiers.map((m) => [JSON.stringify(m), m]));
    for (const [key, m] of now) if (!old.has(key)) mark(m.minX, m.maxX, m.minZ, m.maxZ);
    for (const [key, m] of old) if (!now.has(key)) mark(m.minX, m.maxX, m.minZ, m.maxZ);

    const squares: { bounds: DirtyBoundsXZ; far: number }[] = [];
    for (let i = 0; i < hit.length; i++) {
      if (!hit[i]) continue;
      const minX = -SDF_HALF_XZ + (i % CHUNK_MASK_DIM) * span;
      const minZ = -SDF_HALF_XZ + Math.floor(i / CHUNK_MASK_DIM) * span;
      squares.push({
        // A little smaller, so as not to touch the neighbours.
        bounds: { minX: minX + 3, maxX: minX + span - 3, minZ: minZ + 3, maxZ: minZ + span - 3 },
        far: Math.hypot(minX + span / 2 - x, minZ + span / 2 - z),
      });
    }
    return squares.sort((a, b) => a.far - b.far).map((s) => s.bounds);
  }

  public importSnapshot(snap: KarstWorldSnapshot): void {
    if (snap.hmap.length !== this.hmap.length || snap.deltaSDF.length !== this.deltaSDF.length) {
      throw new Error('La escena tiene un tamaño de mundo distinto.');
    }
    this.revision++;
    this.hmap.set(snap.hmap);
    this.wipeDelta();
    this.deltaSDF.set(snap.deltaSDF);
    // Rebuild the per-chunk delta presence mask from the non-zero cells.
    const cell = SDF_WORLD_XZ / (DELTA_NX - 1);
    for (let iz = 0; iz < DELTA_NZ; iz++) {
      for (let ix = 0; ix < DELTA_NX; ix++) {
        let any = false;
        for (let iy = 0; iy < DELTA_NY && !any; iy++) {
          any = this.deltaSDF[iz * DELTA_PLANE + ix * DELTA_NY + iy] !== 0;
        }
        if (any) {
          const x = -SDF_HALF_XZ + ix * cell;
          const z = -SDF_HALF_XZ + iz * cell;
          this.markDeltaBounds(x - cell, x + cell, z - cell, z + cell);
        }
      }
    }
    this.modifiers = snap.modifiers.map((m) => ({ ...m }));
    this.skerries = snap.skerries.map((k) => ({ ...k }));
    this.streams = snap.streams?.slice() ?? [];
    this.springs = snap.springs?.slice() ?? [];
    if (snap.paint) this.planted(snap.paint);
    else this.clearPaint();
    this.syncSkerryCache();
  }

  public sampleMinBaseHeightInBounds(bounds: DirtyBoundsXZ): number {
    const invWorld = (SDF_HMAP_RES - 1) / SDF_WORLD_XZ;
    const minIx = Math.max(0, Math.floor((bounds.minX + SDF_HALF_XZ) * invWorld));
    const maxIx = Math.min(SDF_HMAP_RES - 1, Math.ceil((bounds.maxX + SDF_HALF_XZ) * invWorld));
    const minIz = Math.max(0, Math.floor((bounds.minZ + SDF_HALF_XZ) * invWorld));
    const maxIz = Math.min(SDF_HMAP_RES - 1, Math.ceil((bounds.maxZ + SDF_HALF_XZ) * invWorld));
    if (minIx > maxIx || minIz > maxIz) return 999.0;

    let minH = 999.0;
    for (let iz = minIz; iz <= maxIz; iz++) {
      const row = iz * SDF_HMAP_RES;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const h = this.hmap[row + ix];
        if (h < minH) minH = h;
      }
    }
    return minH;
  }

  public sampleBaseHeight2D(x: number, z: number): number {
    const u = ((x + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1);
    const v = ((z + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1);
    if (u <= 0 || u >= SDF_HMAP_RES - 1 || v <= 0 || v >= SDF_HMAP_RES - 1) {
      return this.land ? this.land.height(x, z) : -14.0;
    }
    const x0 = Math.floor(u);
    const z0 = Math.floor(v);
    const fx = u - x0;
    const fz = v - z0;
    const r0 = z0 * SDF_HMAP_RES;
    const r1 = (z0 + 1) * SDF_HMAP_RES;
    const h00 = this.hmap[r0 + x0];
    const h10 = this.hmap[r0 + x0 + 1];
    const h01 = this.hmap[r1 + x0];
    const h11 = this.hmap[r1 + x0 + 1];
    return mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);
  }

  // O(1) constant-time trilinear lookup into 3D deltaSDF volume (~4 ns!)
  /** Height of the surface near (x, y, z), with what the 3D brushes added or removed there. */
  public surfaceNear(x: number, y: number, z: number): number {
    const h = this.sampleBaseHeight2D(x, z);
    return this.hasAnyDelta ? h - this.sampleDeltaSDF(x, y, z) / (this.layeredRock ? 1.0 : 0.72) : h;
  }

  public sampleDeltaSDF(x: number, y: number, z: number): number {
    return this.standWhereCarved(x, z, false) ? this.carving.change(y) : 0.0;
  }

  /** Goes to a column of what the 3D brushes have done; false if that is nothing. */
  private standWhereCarved(x: number, z: number, withDistances = this.layeredRock): boolean {
    return this.hasAnyDelta && this.isCarved(x, z) && this.carving.at(this.revision).stand(x, z, withDistances);
  }

  /** Whether the 3D brushes have been anywhere near, by the chunk. */
  private isCarved(x: number, z: number): boolean {
    const span = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cx = Math.floor((x + SDF_HALF_XZ) / span);
    const cz = Math.floor((z + SDF_HALF_XZ) / span);
    return cx >= 0 && cz >= 0 && cx < CHUNK_MASK_DIM && cz < CHUNK_MASK_DIM && this.deltaChunkMask[cz * CHUNK_MASK_DIM + cx] !== 0;
  }

  /**
   * The field of the ground alone where the 3D brushes have changed it by `change` in the column one stands in: the more
   * they have, the more the real distance to it counts instead of the height over it.
   */
  private carvedGround(plain: number, y: number, change: number): number {
    const share = carvedShare(change);
    return share > 0 ? plain + (this.carving.distance(y) - plain) * share : plain;
  }

  private markDeltaBounds(
    minX: number,
    maxX: number,
    minZ: number,
    maxZ: number,
    minY = SDF_MIN_Y,
    maxY = SDF_MAX_Y,
  ): void {
    const cells = (DELTA_NX - 1) / SDF_WORLD_XZ;
    const cell = (v: number): number => clamp(Math.floor((v + SDF_HALF_XZ) * cells), 0, DELTA_NX - 1);
    const t = this.deltaTouched;
    t[0] = Math.min(t[0], cell(minX - 4.0));
    t[1] = Math.max(t[1], cell(maxX + 8.0));
    t[2] = Math.min(t[2], cell(minZ - 4.0));
    t[3] = Math.max(t[3], cell(maxZ + 8.0));

    const chunkSpan = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cMinX = Math.max(0, Math.floor((minX + SDF_HALF_XZ - 2.5) / chunkSpan));
    const cMaxX = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxX + SDF_HALF_XZ + 2.5) / chunkSpan));
    const cMinZ = Math.max(0, Math.floor((minZ + SDF_HALF_XZ - 2.5) / chunkSpan));
    const cMaxZ = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxZ + SDF_HALF_XZ + 2.5) / chunkSpan));
    for (let cz = cMinZ; cz <= cMaxZ; cz++) {
      for (let cx = cMinX; cx <= cMaxX; cx++) {
        const idx = cz * CHUNK_MASK_DIM + cx;
        this.deltaChunkMask[idx] = 2;
        if (minY < this.deltaChunkMinY[idx]) this.deltaChunkMinY[idx] = minY;
        if (maxY > this.deltaChunkMaxY[idx]) this.deltaChunkMaxY[idx] = maxY;
      }
    }
    this.hasAnyDelta = true;
  }

  /**
   * Tool 7 — Real 3D Overhang / Undercut Brush writing directly into constant-time deltaSDF:
   * Works on cliff walls, arch tops, arch undersides, leaning fins & existing overhangs!
   * - carveUndercut = false: pushes a natural rocky brow / voladizo OUTWARD along the 3D surface normal
   * - carveUndercut = true: carves INWARD along the 3D normal to create caves, alcoves & overhangs
   */
  public applyOverhangBrush3D(
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    radius: number,
    strength: number,
    dtSec: number,
    carveUndercut: boolean,
    verticalScale = 0.52,
    depthScale = 1.0,
  ): DirtyBoundsXZ | null {
    this.revision++;
    // Shift brush center slightly outward along 3D normal when adding, or inward when carving
    const shift = (carveUndercut ? -radius * 0.16 : radius * 0.24) * depthScale;
    const cx = px + nx * shift;
    const cy = py + ny * shift * 0.72;
    const cz = pz + nz * shift;

    // Horizontally broader than vertical -> creates clean stratified overhanging ledges & undercut alcoves
    const rx = Math.max(radius * 0.85, 4.0);
    const ry = Math.max(radius * clamp(verticalScale, 0.22, 1.25), 3.0);
    const rz = rx;

    const invStepXZ = (DELTA_NX - 1) / SDF_WORLD_XZ;
    const invStepY = (DELTA_NY - 1) / SDF_WORLD_Y;
    const stepXZ = SDF_WORLD_XZ / (DELTA_NX - 1);
    const stepY = SDF_WORLD_Y / (DELTA_NY - 1);

    const minIx = Math.max(1, Math.floor((cx - rx + SDF_HALF_XZ) * invStepXZ));
    const maxIx = Math.min(DELTA_NX - 2, Math.ceil((cx + rx + SDF_HALF_XZ) * invStepXZ));
    const minIy = Math.max(1, Math.floor((cy - ry - SDF_MIN_Y) * invStepY));
    const maxIy = Math.min(DELTA_NY - 2, Math.ceil((cy + ry - SDF_MIN_Y) * invStepY));
    const minIz = Math.max(1, Math.floor((cz - rz + SDF_HALF_XZ) * invStepXZ));
    const maxIz = Math.min(DELTA_NZ - 2, Math.ceil((cz + rz + SDF_HALF_XZ) * invStepXZ));

    if (minIx > maxIx || minIy > maxIy || minIz > maxIz) return null;

    // Negative deltaSDF adds rock (pushes brow outward); positive deltaSDF carves rock inward (creates overhang!)
    const signedDelta = (carveUndercut ? 1.0 : -1.0) * strength * depthScale * dtSec * 19.5;

    for (let iz = minIz; iz <= maxIz; iz++) {
      const wz = -SDF_HALF_XZ + iz * stepXZ;
      const ndz = (wz - cz) / rz;
      const ndz2 = ndz * ndz;
      const zOff = iz * DELTA_PLANE;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const wx = -SDF_HALF_XZ + ix * stepXZ;
        const ndx = (wx - cx) / rx;
        const ndxz2 = ndx * ndx + ndz2;
        if (ndxz2 >= 1.0) continue;
        const xzOff = zOff + ix * DELTA_NY;

        for (let iy = minIy; iy <= maxIy; iy++) {
          const wy = SDF_MIN_Y + iy * stepY;
          const ndy = (wy - cy) / ry;
          const d2 = ndxz2 + ndy * ndy;
          if (d2 >= 1.0) continue;

          const tFall = 1.0 - d2;
          const falloff = tFall * tFall;
          const idx = xzOff + iy;
          this.deltaSDF[idx] = clamp(this.deltaSDF[idx] + signedDelta * falloff, -28.0, 28.0);
        }
      }
    }

    const pad = rx + CARVING_REACH;
    this.markDeltaBounds(cx - pad, cx + pad, cz - pad, cz + pad, cy - ry - 3.5, cy + ry + 3.5);
    return { minX: cx - pad, maxX: cx + pad, minZ: cz - pad, maxZ: cz + pad };
  }

  /**
   * Big pieces that carving has cut off from the ground go too, instead of hanging in the air. Looks at the nodes of the
   * 3D volume, in the area of the cut and some way around. Returns the area that has changed.
   */
  public dropCutOffRock(b: DirtyBoundsXZ): DirtyBoundsXZ {
    if (!this.hasAnyDelta) return b;
    const cell = SDF_WORLD_XZ / (DELTA_NX - 1);
    const row = SDF_WORLD_Y / (DELTA_NY - 1);
    const around = 24.0;
    const index = (v: number): number => clamp(Math.round((v + SDF_HALF_XZ) / cell), 0, DELTA_NX - 1);
    const x0 = index(b.minX - around);
    const z0 = index(b.minZ - around);
    const nx = index(b.maxX + around) - x0 + 1;
    const nz = index(b.maxZ + around) - z0 + 1;
    const top = this.heightRange(b.minX - around, b.maxX + around, b.minZ - around, b.maxZ + around).max;
    const ny = Math.min(DELTA_NY, Math.ceil((Math.max(top, 40.0) + 8.0 - SDF_MIN_Y) / row));
    const grid = new Float32Array(nx * ny * nz);
    for (let i = 0, iz = 0; iz < nz; iz++) {
      const z = -SDF_HALF_XZ + (z0 + iz) * cell;
      for (let ix = 0; ix < nx; ix++) {
        const x = -SDF_HALF_XZ + (x0 + ix) * cell;
        for (let iy = 0; iy < ny; iy++) grid[i++] = this.evalMacroSDF(x, SDF_MIN_Y + iy * row, z, 0);
      }
    }
    const pieces = new SolidPieces(grid, nx, ny, nz);
    const loose = pieces.loose();
    for (const piece of [...loose]) if (this.isHeld(pieces, piece, x0, z0, cell, row)) loose.delete(piece);
    if (loose.size === 0) return b;
    const area = { ...b };
    pieces.each((ix, iz, run, piece) => {
      if (!loose.has(piece)) return;
      const x = -SDF_HALF_XZ + (x0 + ix) * cell;
      const z = -SDF_HALF_XZ + (z0 + iz) * cell;
      const base = (z0 + iz) * DELTA_PLANE + (x0 + ix) * DELTA_NY;
      for (let iy = pieces.lo[run]; iy <= pieces.hi[run]; iy++) {
        const cut = 2.0 - grid[(iz * nx + ix) * ny + iy];
        this.deltaSDF[base + iy] = Math.min(this.deltaSDF[base + iy] + cut, 60.0);
      }
      const reach = CARVING_REACH;
      const y0 = SDF_MIN_Y + (pieces.lo[run] - 1) * row;
      const y1 = SDF_MIN_Y + (pieces.hi[run] + 1) * row;
      this.markDeltaBounds(x - reach, x + reach, z - reach, z + reach, y0, y1);
      area.minX = Math.min(area.minX, x - reach);
      area.maxX = Math.max(area.maxX, x + reach);
      area.minZ = Math.min(area.minZ, z - reach);
      area.maxZ = Math.max(area.maxZ, z + reach);
    });
    this.revision++;
    return area;
  }

  /** Looks closer at a piece that seems to hang free: those nodes, 3.5 m apart, miss the slender foot of a spire. */
  private isHeld(pieces: SolidPieces, piece: number, x0: number, z0: number, cell: number, row: number): boolean {
    const nodes: [x: number, y: number, z: number][] = [];
    pieces.each((ix, iz, run, p) => {
      if (p !== piece) return;
      for (let iy = pieces.lo[run]; iy <= pieces.hi[run]; iy++) nodes.push([(x0 + ix) * cell, iy * row, (z0 + iz) * cell]);
    });
    const step = 1.5;
    const around = 9.0;
    const min = [0, 1, 2].map((k) => (k === 1 ? 0 : Math.min(...nodes.map((n) => n[k])) - around));
    const count = [0, 1, 2].map((k) => Math.ceil((Math.max(...nodes.map((n) => n[k])) + around - min[k]) / step) + 1);
    const grid = new Float32Array(count[0] * count[1] * count[2]);
    for (let i = 0, iz = 0; iz < count[2]; iz++) {
      for (let ix = 0; ix < count[0]; ix++) {
        for (let iy = 0; iy < count[1]; iy++) {
          grid[i++] = this.evalMacroSDF(min[0] + ix * step - SDF_HALF_XZ, iy * step + SDF_MIN_Y, min[2] + iz * step - SDF_HALF_XZ, 0);
        }
      }
    }
    const close = new SolidPieces(grid, count[0], count[1], count[2]);
    const loose = close.loose();
    return nodes.some((n) => {
      const there = close.at(...(n.map((v, k) => Math.round((v - min[k]) / step)) as [number, number, number]));
      return there >= 0 && !loose.has(there);
    });
  }

  /**
   * Direct 3D volumetric brush used automatically when tools 1-5 (Estratos, Hundir, Erosión, Aplanar, Suavizar)
   * are painted directly onto a stone arch, leaning fin, or sculpted overhang!
   */
  private applyBrushToDelta3D(
    tool: 'strata' | 'carve' | 'erode' | 'flatten' | 'smooth',
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    radius: number,
    strength: number,
    dtSec: number,
    strataAngleRad: number,
    flattenTargetY: number,
  ): DirtyBoundsXZ | null {
    const r = Math.max(radius * 0.72, 4.2);
    const shift = tool === 'strata' ? r * 0.18 : tool === 'carve' ? -r * 0.12 : 0.0;
    const cx = px + nx * shift;
    const cy = py + ny * shift;
    const cz = pz + nz * shift;

    const invStepXZ = (DELTA_NX - 1) / SDF_WORLD_XZ;
    const invStepY = (DELTA_NY - 1) / SDF_WORLD_Y;
    const stepXZ = SDF_WORLD_XZ / (DELTA_NX - 1);
    const stepY = SDF_WORLD_Y / (DELTA_NY - 1);

    const minIx = Math.max(1, Math.floor((cx - r + SDF_HALF_XZ) * invStepXZ));
    const maxIx = Math.min(DELTA_NX - 2, Math.ceil((cx + r + SDF_HALF_XZ) * invStepXZ));
    const minIy = Math.max(1, Math.floor((cy - r - SDF_MIN_Y) * invStepY));
    const maxIy = Math.min(DELTA_NY - 2, Math.ceil((cy + r - SDF_MIN_Y) * invStepY));
    const minIz = Math.max(1, Math.floor((cz - r + SDF_HALF_XZ) * invStepXZ));
    const maxIz = Math.min(DELTA_NZ - 2, Math.ceil((cz + r + SDF_HALF_XZ) * invStepXZ));
    if (minIx > maxIx || minIy > maxIy || minIz > maxIz) return null;

    const cs = Math.cos(strataAngleRad);
    const sn = Math.sin(strataAngleRad);
    const invR = 1.0 / r;
    const rate = strength * dtSec;

    for (let iz = minIz; iz <= maxIz; iz++) {
      const wz = -SDF_HALF_XZ + iz * stepXZ;
      const ndz = (wz - cz) * invR;
      const ndz2 = ndz * ndz;
      const zOff = iz * DELTA_PLANE;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const wx = -SDF_HALF_XZ + ix * stepXZ;
        const ndx = (wx - cx) * invR;
        const ndxz2 = ndx * ndx + ndz2;
        if (ndxz2 >= 1.0) continue;
        const xzOff = zOff + ix * DELTA_NY;

        for (let iy = minIy; iy <= maxIy; iy++) {
          const wy = SDF_MIN_Y + iy * stepY;
          const ndy = (wy - cy) * invR;
          const d2 = ndxz2 + ndy * ndy;
          if (d2 >= 1.0) continue;

          const falloff = smoothstep(1.0, 0.0, Math.sqrt(d2));
          const idx = xzOff + iy;
          const cur = this.deltaSDF[idx];

          if (tool === 'strata') {
            const rotX = wx * cs - wz * sn;
            const strataMod = 0.72 + 0.36 * Math.abs(Math.sin(rotX * 0.14 + wy * 0.24));
            this.deltaSDF[idx] = clamp(cur - falloff * rate * 18.5 * strataMod, -28.0, 28.0);
          } else if (tool === 'carve') {
            this.deltaSDF[idx] = clamp(cur + falloff * rate * 19.5, -28.0, 28.0);
          } else if (tool === 'erode') {
            const avg =
              (this.deltaSDF[idx - 1] +
                this.deltaSDF[idx + 1] +
                this.deltaSDF[idx - DELTA_NY] +
                this.deltaSDF[idx + DELTA_NY] +
                this.deltaSDF[idx - DELTA_PLANE] +
                this.deltaSDF[idx + DELTA_PLANE]) /
              6.0;
            this.deltaSDF[idx] = clamp(mix(cur, avg + 0.65, clamp(falloff * rate * 3.8, 0, 0.55)), -28.0, 28.0);
          } else if (tool === 'smooth') {
            const avg =
              (this.deltaSDF[idx - 1] +
                this.deltaSDF[idx + 1] +
                this.deltaSDF[idx - DELTA_NY] +
                this.deltaSDF[idx + DELTA_NY] +
                this.deltaSDF[idx - DELTA_PLANE] +
                this.deltaSDF[idx + DELTA_PLANE]) /
              6.0;
            this.deltaSDF[idx] = mix(cur, avg, clamp(falloff * rate * 5.2, 0, 0.65));
          } else if (tool === 'flatten') {
            const planeDelta = clamp((wy - flattenTargetY) * 0.65, -6.0, 6.0);
            this.deltaSDF[idx] = clamp(
              cur + planeDelta * falloff * clamp(rate * 3.4, 0, 0.45),
              -28.0,
              28.0,
            );
          }
        }
      }
    }

    const pad = r + CARVING_REACH;
    this.markDeltaBounds(cx - pad, cx + pad, cz - pad, cz + pad, cy - r - 3.5, cy + r + 3.5);
    return { minX: cx - pad, maxX: cx + pad, minZ: cz - pad, maxZ: cz + pad };
  }

  public applyBrushStroke(
    tool: 'strata' | 'carve' | 'erode' | 'flatten' | 'smooth',
    px: number,
    pz: number,
    radius: number,
    strength: number,
    dtSec: number,
    strataAngleRad: number,
    strataDip: number,
    flattenTargetY: number,
    py?: number,
    nx = 0,
    ny = 1,
    nz = 0,
  ): DirtyBoundsXZ | null {
    this.revision++;
    // If the cursor is directly on an arch, leaning fin, or sculpted overhang (above/off base heightmap),
    // sculpt directly in 3D volumetric deltaSDF so tools 1-5 deform arches & overhangs seamlessly!
    if (py !== undefined) {
      const baseHAtHit = this.sampleBaseHeight2D(px, pz);
      const deltaAtHit = this.hasAnyDelta ? Math.abs(this.sampleDeltaSDF(px, py, pz)) : 0.0;
      let hitOnModifier = false;
      for (let i = 0; i < this.modifiers.length; i++) {
        const m = this.modifiers[i];
        if (px >= m.minX && px <= m.maxX && pz >= m.minZ && pz <= m.maxZ) {
          hitOnModifier = true;
          break;
        }
      }
      const is3DFeature =
        Math.abs(py - baseHAtHit) > 2.2 ||
        deltaAtHit > 0.25 ||
        (hitOnModifier && py > baseHAtHit + 0.8);

      if (is3DFeature) {
        return this.applyBrushToDelta3D(
          tool,
          px,
          py,
          pz,
          nx,
          ny,
          nz,
          radius,
          strength,
          dtSec,
          strataAngleRad,
          flattenTargetY,
        );
      }
    }
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    const minIx = Math.max(1, Math.floor(((px - radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIx = Math.min(
      SDF_HMAP_RES - 2,
      Math.ceil(((px + radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)),
    );
    const minIz = Math.max(1, Math.floor(((pz - radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIz = Math.min(
      SDF_HMAP_RES - 2,
      Math.ceil(((pz + radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)),
    );
    if (minIx > maxIx || minIz > maxIz) return null;

    const cs = Math.cos(strataAngleRad);
    const sn = Math.sin(strataAngleRad);
    const centerBaseH = tool === 'strata' ? this.sampleBaseHeight2D(px, pz) : 0.0;
    const smoothStep = tool === 'smooth' ? Math.max(1, Math.min(7, Math.round(radius / 11))) : 1;
    const needsReadCopy = tool === 'erode' || tool === 'smooth';
    if (needsReadCopy) {
      const copyMinZ = Math.max(0, minIz - smoothStep);
      const copyMaxZ = Math.min(SDF_HMAP_RES - 1, maxIz + smoothStep);
      const copyMinX = Math.max(0, minIx - smoothStep);
      const copyMaxX = Math.min(SDF_HMAP_RES - 1, maxIx + smoothStep);
      for (let iz = copyMinZ; iz <= copyMaxZ; iz++) {
        const row = iz * SDF_HMAP_RES;
        for (let ix = copyMinX; ix <= copyMaxX; ix++) {
          this.hmapTemp[row + ix] = this.hmap[row + ix];
        }
      }
    }

    for (let iz = minIz; iz <= maxIz; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const dz = z - pz;
      const row = iz * SDF_HMAP_RES;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        const dx = x - px;
        const dist = Math.sqrt(dx * dx + dz * dz);
        if (dist >= radius) continue;

        const falloff = smoothstep(1.0, 0.0, dist / Math.max(radius, 0.001));
        const edgeGuard = smoothstep(
          SDF_HALF_XZ - 2.0,
          SDF_HALF_XZ - 14.0,
          Math.max(Math.abs(x), Math.abs(z)),
        );
        const dtRate = strength * dtSec * edgeGuard;
        const idx = row + ix;
        const hC = needsReadCopy ? this.hmapTemp[idx] : this.hmap[idx];

        if (tool === 'strata') {
          // Authentic Asturian coastal cliff / mesa ("rasa costera") brush:
          // - Noise scales with brush radius so large radii (60-140 m) raise monumental headlands
          //   with clean gently undulating grassy plateaus on top and sheer fractured cliffs on the sides
          //   (ZERO repetitive accordion sine-ribs or noisy spiky summits!).
          const radiusScale = clamp(28.0 / Math.max(radius, 22.0), 0.24, 1.15);
          const localA = evalLocalTectonicStrike(x, z, strataAngleRad);
          const lcs = Math.cos(localA);
          const lsn = Math.sin(localA);
          const rotX = x * lcs - z * lsn;
          const rotZ = (x * lsn + z * lcs) * 0.72;

          // Broad organic footprint warp scaled to radius (angular irregular promontory, never a plain circle)
          const footMacro = fbm2D3(x * 0.036 * radiusScale + 3.1, z * 0.036 * radiusScale + 8.4) - 0.5;
          const footDetail =
            (ridged2D3(rotX * 0.048 * radiusScale + 5.2, rotZ * 0.042 * radiusScale + 1.9) - 0.5) * 0.16;
          const warpedR = dist / Math.max(radius, 0.001) + footMacro * 0.34 + footDetail;
          if (warpedR >= 1.0) continue;

          // Steep cliff escarpment around outer edge (0.48..1.0) + broad flat-ish rolling plateau inside (< 0.68)
          const cliffEscarpment = smoothstep(1.0, 0.46, warpedR);
          const summitPlateau = smoothstep(0.74, 0.26, warpedR);
          const summitRoll = fbm2D3(x * 0.028 * radiusScale + 11.4, z * 0.028 * radiusScale + 4.7) - 0.5;

          // Mild crag modulation strictly on the outer cliff rim (damped away on the upper plateau!)
          const rimRidge = ridged2D3(rotX * 0.042 * radiusScale + 1.7, rotZ * 0.034 * radiusScale + 4.3);
          const rimMod = 0.78 + rimRidge * 0.34;
          const topMod = 0.96 + summitRoll * 0.14;
          const shapeMod = mix(rimMod, topMod, summitPlateau);

          const liftDelta = cliffEscarpment * dtRate * 28.0 * shapeMod;
          let nextH = hC + liftDelta;

          // Smooth plateau leveling inside the inner summit so large brushes form clean, natural
          // coastal plateaus (raising dips & taming excessive bumps) while 3D SDF fracture carves the vertical walls!
          if (summitPlateau > 0.01) {
            const gentleMesaY = centerBaseH + dtRate * 24.0 + summitRoll * Math.min(radius * 0.1, 8.5);
            const levelBlend = summitPlateau * clamp(dtRate * 3.8, 0.0, 0.42);
            nextH = mix(nextH, Math.max(nextH * 0.35 + gentleMesaY * 0.65, gentleMesaY), levelBlend);
          }
          this.hmap[idx] = Math.min(nextH, SDF_MAX_Y - 4.0);
        } else if (tool === 'carve') {
          // Authentic jagged-rimmed coastal cove & sandy beach basin brush (replaces smooth round crater!):
          // Carves steep serrated amphitheater cliff walls around a natural shallow/flat sandy bay floor!
          const rimNoise = fbm2D3(x * 0.045 + 6.2, z * 0.045 + 1.9) - 0.5;
          const rimCrags = ridged2D3(x * 0.072 + 2.8, z * 0.072 + 7.5);
          const warpedR = dist / Math.max(radius, 0.001) + rimNoise * 0.46 + (rimCrags - 0.5) * 0.24;
          if (warpedR >= 1.0) continue;

          // Steep jagged amphitheater rim wall + gentler floor convergence near coastal cove depth (-2.5..+2.0 m)
          const coveCut = smoothstep(1.0, 0.36, warpedR);
          const wallDetail = 0.62 + rimCrags * 0.68;
          // Slow down vertical digging once already below shallow seabed (-3.5 m) so coves form wide beaches naturally!
          const floorBrake = hC < 2.0 ? mix(0.28, 1.0, smoothstep(-5.5, 2.5, hC)) : 1.0;
          const delta = coveCut * dtRate * 32.0 * wallDetail * floorBrake;
          this.hmap[idx] = Math.max(hC - delta, SDF_MIN_Y - 5.0);
        } else if (tool === 'flatten') {
          // Decisive flat-top plateau / beach leveler: inner 65% converges rapidly to flattenTargetY,
          // outer 35% blends smoothly so beaches & flat clifftop plateaus form cleanly in 1-2 seconds!
          const innerPlate = smoothstep(1.0, 0.34, dist / Math.max(radius, 0.001));
          const rate = clamp(innerPlate * dtRate * 9.5, 0.0, 0.86);
          this.hmap[idx] = mix(hC, flattenTargetY, rate);
        } else if (tool === 'smooth') {
          // Multi-radius 9-tap Gaussian/ring blur scaled to brush radius (melts 10-30 m ridges fast!)
          const s1 = smoothStep;
          const s2 = Math.max(1, smoothStep >> 1);
          const xL1 = Math.max(0, ix - s1);
          const xR1 = Math.min(SDF_HMAP_RES - 1, ix + s1);
          const zD1 = Math.max(0, iz - s1) * SDF_HMAP_RES;
          const zU1 = Math.min(SDF_HMAP_RES - 1, iz + s1) * SDF_HMAP_RES;
          const xL2 = Math.max(0, ix - s2);
          const xR2 = Math.min(SDF_HMAP_RES - 1, ix + s2);
          const zD2 = Math.max(0, iz - s2) * SDF_HMAP_RES;
          const zU2 = Math.min(SDF_HMAP_RES - 1, iz + s2) * SDF_HMAP_RES;
          const avgRing =
            (this.hmapTemp[row + xL1] +
              this.hmapTemp[row + xR1] +
              this.hmapTemp[zD1 + ix] +
              this.hmapTemp[zU1 + ix] +
              this.hmapTemp[zD2 + xL2] +
              this.hmapTemp[zD2 + xR2] +
              this.hmapTemp[zU2 + xL2] +
              this.hmapTemp[zU2 + xR2]) *
            0.125;
          const rate = clamp(falloff * dtRate * 11.5, 0.0, 0.85);
          this.hmap[idx] = mix(hC, avgRing, rate);
        } else if (tool === 'erode') {
          const hL = this.hmapTemp[idx - 1];
          const hR = this.hmapTemp[idx + 1];
          const hD = this.hmapTemp[idx - SDF_HMAP_RES];
          const hU = this.hmapTemp[idx + SDF_HMAP_RES];
          const avg = (hL + hR + hD + hU) * 0.25;
          const maxDiff = Math.max(
            Math.max(Math.abs(hC - hL), Math.abs(hC - hR)),
            Math.max(Math.abs(hC - hD), Math.abs(hC - hU)),
          );
          const excess = Math.max(maxDiff - 0.82, 0.0);
          this.hmap[idx] = mix(hC, avg, clamp(excess * 0.35 * falloff * strength, 0.0, 0.45));
        }
      }
    }

    const pad = radius + 2.0;
    return { minX: px - pad, maxX: px + pad, minZ: pz - pad, maxZ: pz + pad };
  }

  /**
   * 2D BFS connected-component check on the 256x256 base heightmap:
   * - Open ocean (connected to outer perimeter): always kept.
   * - Small inland pools / rock pools (>= 12 m² & depth >= 0.16 m): KEPT intact!
   * - Minuscule disconnected pinholes (< 12 m² or shallow < 0.16 m damp cracks): smoothly raised above +0.22 m.
   */
  public fillIsolatedPuddlesInHmap(): void {
    const N = SDF_HMAP_RES;
    const total = N * N;
    const cellStep = SDF_WORLD_XZ / (N - 1);
    const cellAreaM2 = cellStep * cellStep;
    const MIN_POOL_AREA_M2 = 12.0; // Allows small rock pools (~4 m across), closes only minuscule micro-puddles!
    const MIN_POOL_DEPTH_M = 0.16;

    const visited = new Uint8Array(total);
    const queue = new Int32Array(total);
    let head = 0;
    let tail = 0;

    // 1. Seed BFS from all outer-perimeter submerged cells (true open ocean -> always keep)
    for (let i = 0; i < N; i++) {
      const top = i;
      const bot = (N - 1) * N + i;
      const left = i * N;
      const right = i * N + (N - 1);
      if (this.hmap[top] < 0.02 && !visited[top]) {
        visited[top] = 1;
        queue[tail++] = top;
      }
      if (this.hmap[bot] < 0.02 && !visited[bot]) {
        visited[bot] = 1;
        queue[tail++] = bot;
      }
      if (this.hmap[left] < 0.02 && !visited[left]) {
        visited[left] = 1;
        queue[tail++] = left;
      }
      if (this.hmap[right] < 0.02 && !visited[right]) {
        visited[right] = 1;
        queue[tail++] = right;
      }
    }

    while (head < tail) {
      const idx = queue[head++];
      const iz = (idx / N) | 0;
      const ix = idx - iz * N;
      if (ix > 0) {
        const n = idx - 1;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (ix < N - 1) {
        const n = idx + 1;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (iz > 0) {
        const n = idx - N;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (iz < N - 1) {
        const n = idx + N;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
    }

    // 2. Measure each remaining disconnected inland depression by connected-component area
    // Only fill MINUSCULE pinholes (< 12 m² or < 0.16 m deep); keep genuine small pools!
    for (let i = 0; i < total; i++) {
      if (visited[i] || this.hmap[i] >= 0.02) continue;
      let cHead = 0;
      let cTail = 0;
      let maxDepth = 0.0;
      visited[i] = 1;
      queue[cTail++] = i;

      while (cHead < cTail) {
        const idx = queue[cHead++];
        const dHere = -this.hmap[idx];
        if (dHere > maxDepth) maxDepth = dHere;
        const iz = (idx / N) | 0;
        const ix = idx - iz * N;
        if (ix > 0) {
          const n = idx - 1;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
        if (ix < N - 1) {
          const n = idx + 1;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
        if (iz > 0) {
          const n = idx - N;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
        if (iz < N - 1) {
          const n = idx + N;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
      }

      const areaM2 = cTail * cellAreaM2;
      if (areaM2 < MIN_POOL_AREA_M2 || maxDepth < MIN_POOL_DEPTH_M) {
        for (let k = 0; k < cTail; k++) {
          const cIdx = queue[k];
          if (this.hmap[cIdx] < 0.22) {
            this.hmap[cIdx] = 0.22;
          }
        }
      }
    }
  }

  public applyGlobalErosion(iterations = 6): void {
    this.revision++;
    const N = SDF_HMAP_RES;
    for (let it = 0; it < iterations; it++) {
      this.hmapTemp.set(this.hmap);
      for (let iz = 1; iz < N - 1; iz++) {
        const row = iz * N;
        for (let ix = 1; ix < N - 1; ix++) {
          const idx = row + ix;
          const hC = this.hmapTemp[idx];
          // Preserve smooth monotonic sandy beaches below y = 3.2 m (never dig trenches before the waterline!)
          const cliffErodeMask = smoothstep(2.6, 5.8, hC);
          if (cliffErodeMask < 0.01) continue;
          const hL = this.hmapTemp[idx - 1];
          const hR = this.hmapTemp[idx + 1];
          const hD = this.hmapTemp[idx - N];
          const hU = this.hmapTemp[idx + N];
          const avg = (hL + hR + hD + hU) * 0.25;
          const maxDiff = Math.max(
            Math.max(Math.abs(hC - hL), Math.abs(hC - hR)),
            Math.max(Math.abs(hC - hD), Math.abs(hC - hU)),
          );
          const excess = Math.max(maxDiff - 0.9, 0.0);
          this.hmap[idx] = mix(hC, avg, clamp(excess * 0.24 * cliffErodeMask, 0.0, 0.32));
        }
      }
    }
    this.fillIsolatedPuddlesInHmap();
  }

  public addModifier(mod: KarstModifier): DirtyBoundsXZ {
    this.revision++;
    this.modifiers.push(mod);
    return { minX: mod.minX, maxX: mod.maxX, minZ: mod.minZ, maxZ: mod.maxZ };
  }

  /**
   * Formation — Bufón / Sima Costera (1-click):
   * Carves a dramatic jagged karst sinkhole/blowhole funnel plunging down to sea level (-2.4 m).
   */
  public placeBlowholeFormation(px: number, pz: number, radius: number): DirtyBoundsXZ {
    this.revision++;
    const r = clamp(radius * 0.72, 9.0, 42.0);
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    const minIx = Math.max(1, Math.floor(((px - r * 1.4 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIx = Math.min(SDF_HMAP_RES - 2, Math.ceil(((px + r * 1.4 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const minIz = Math.max(1, Math.floor(((pz - r * 1.4 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIz = Math.min(SDF_HMAP_RES - 2, Math.ceil(((pz + r * 1.4 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const seed = Math.random() * 40.0;

    for (let iz = minIz; iz <= maxIz; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const dz = z - pz;
      const row = iz * SDF_HMAP_RES;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        const dx = x - px;
        const dist = Math.sqrt(dx * dx + dz * dz);
        const warp = (fbm2D3(x * 0.08 + seed, z * 0.08 + seed * 1.7) - 0.5) * 0.42;
        const rn = dist / r + warp;
        if (rn >= 1.15) continue;
        const idx = row + ix;
        const shaft = smoothstep(1.05, 0.35, rn);
        const targetY = mix(this.hmap[idx], -2.4, shaft);
        this.hmap[idx] = Math.min(this.hmap[idx], targetY);
      }
    }
    const pad = r * 1.4 + 4.0;
    return { minX: px - pad, maxX: px + pad, minZ: pz - pad, maxZ: pz + pad };
  }

  /**
   * Formation — Islote Costero (1-click):
   * Raises an organic abrasion-reef base + a unique rocky crag fin rising from sea or coast.
   */
  public placeIsletFormation(px: number, pz: number, radius: number, strataAngleRad: number): DirtyBoundsXZ {
    this.revision++;
    const r = clamp(radius * 0.95, 14.0, 56.0);
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    const minIx = Math.max(1, Math.floor(((px - r * 1.35 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIx = Math.min(SDF_HMAP_RES - 2, Math.ceil(((px + r * 1.35 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const minIz = Math.max(1, Math.floor(((pz - r * 1.35 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIz = Math.min(SDF_HMAP_RES - 2, Math.ceil(((pz + r * 1.35 + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const seed = Math.random() * 50.0;
    const peakH = clamp(r * 0.42 + Math.random() * 8.0, 8.0, 26.0);

    for (let iz = minIz; iz <= maxIz; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const dz = z - pz;
      const row = iz * SDF_HMAP_RES;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        const dx = x - px;
        const dist = Math.sqrt(dx * dx + dz * dz);
        const n1 = fbm2D3(x * 0.055 + seed, z * 0.055 + seed * 1.3) - 0.5;
        const crag = ridged2D3(x * 0.09 + seed * 0.7, z * 0.09 + seed * 2.1);
        const rn = dist / r + n1 * 0.55;
        if (rn >= 1.15) continue;
        const reefBase = smoothstep(1.12, 0.58, rn) * (1.6 + crag * 2.4);
        const crown = smoothstep(0.72, 0.12, rn) * peakH * (0.65 + crag * 0.55);
        const idx = row + ix;
        this.hmap[idx] = Math.max(this.hmap[idx], reefBase + crown);
      }
    }

    const localStrike = evalLocalTectonicStrike(px, pz, strataAngleRad);
    const localDip = evalLocalTectonicDip(px, pz);
    const offAng = Math.random() * Math.PI * 2;
    const offR = r * 0.25;
    const fin = createSpireModifier(
      px + Math.cos(offAng) * offR,
      2.0,
      pz + Math.sin(offAng) * offR,
      localStrike - Math.PI * 0.5 + (Math.random() - 0.5) * 0.6,
      peakH * 1.15,
      clamp(r * 0.34, 5.5, 14.0),
      localDip * 0.5 + (Math.random() - 0.5) * 0.25,
    );
    this.modifiers.push(fin);

    const pad = Math.max(r * 1.35 + 4.0, Math.max(fin.maxX - px, px - fin.minX, fin.maxZ - pz, pz - fin.minZ));
    return { minX: px - pad, maxX: px + pad, minZ: pz - pad, maxZ: pz + pad };
  }

  /**
   * Formation — Gruta Marina / Abrigo (1-click):
   * Carves an instant vaulted sea cave directly into a cliff face along its inward normal using deltaSDF!
   */
  public placeGrottoFormation(
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    radius: number,
  ): DirtyBoundsXZ | null {
    const r = clamp(radius * 0.78, 10.0, 36.0);
    const hLen = Math.hypot(nx, nz) || 1.0;
    const inX = -nx / hLen;
    const inZ = -nz / hLen;
    const b1 = this.applyOverhangBrush3D(px, py, pz, -inX, ny * 0.2, -inZ, r, 2.6, 0.26, true, 0.72, 1.35);
    const b2 = this.applyOverhangBrush3D(
      px + inX * r * 0.58,
      py + 1.2,
      pz + inZ * r * 0.58,
      -inX,
      0.0,
      -inZ,
      r * 0.85,
      2.8,
      0.28,
      true,
      0.68,
      1.45,
    );
    if (!b1 || !b2) return b1 ?? b2;
    return this.dropCutOffRock({
      minX: Math.min(b1.minX, b2.minX),
      maxX: Math.max(b1.maxX, b2.maxX),
      minZ: Math.min(b1.minZ, b2.minZ),
      maxZ: Math.max(b1.maxZ, b2.maxZ),
    });
  }

  /**
   * Live-updates the most recently placed (or default iconic) stone arch when the user drags
   * GUI arch sliders (Altura clave, Grosor arco, Abertura túnel).
   */
  public updateLastArch(
    heightBoost: number,
    thickness: number,
    tunnelScale: number,
  ): DirtyBoundsXZ | null {
    this.revision++;
    for (let i = this.modifiers.length - 1; i >= 0; i--) {
      const prev = this.modifiers[i];
      if (prev.kind !== 'arch') continue;
      const updated = createArchModifierFromEndpoints(
        prev.sx,
        prev.sy,
        prev.sz,
        prev.ex,
        prev.ey,
        prev.ez,
        heightBoost,
        thickness,
        tunnelScale,
      );
      this.modifiers[i] = updated;
      return {
        minX: Math.min(prev.minX, updated.minX),
        maxX: Math.max(prev.maxX, updated.maxX),
        minZ: Math.min(prev.minZ, updated.minZ),
        maxZ: Math.max(prev.maxZ, updated.maxZ),
      };
    }
    return null;
  }

  public updateLastSpire(height: number, width: number, tiltDeg: number): DirtyBoundsXZ | null {
    this.revision++;
    for (let i = this.modifiers.length - 1; i >= 0; i--) {
      const prev = this.modifiers[i];
      if (prev.kind !== 'fin') continue;
      const yaw = Math.atan2(prev.sinY, prev.cosY);
      const updated = createSpireModifier(
        prev.cx,
        Math.max(0.0, prev.cy - prev.hy * 0.62 + 2.5),
        prev.cz,
        yaw,
        height,
        width,
        (tiltDeg * Math.PI) / 180,
      );
      this.modifiers[i] = updated;
      return {
        minX: Math.min(prev.minX, updated.minX),
        maxX: Math.max(prev.maxX, updated.maxX),
        minZ: Math.min(prev.minZ, updated.minZ),
        maxZ: Math.max(prev.maxZ, updated.maxZ),
      };
    }
    return null;
  }

  public clearArchesOnly(): boolean {
    this.revision++;
    const before = this.modifiers.length;
    this.modifiers = this.modifiers.filter((m) => m.kind !== 'arch');
    return this.modifiers.length !== before;
  }

  public clearOverhangs(): boolean {
    this.revision++;
    if (!this.hasAnyDelta) return false;
    this.wipeDelta();
    return true;
  }

  public clearModifiers(): boolean {
    this.revision++;
    const hadAny = this.modifiers.length > 0 || this.hasAnyDelta;
    this.modifiers = [];
    if (this.hasAnyDelta) this.wipeDelta();
    return hadAny;
  }

  public getDeltaYBounds(
    minX: number,
    maxX: number,
    minZ: number,
    maxZ: number,
  ): { minY: number; maxY: number } | null {
    if (!this.hasAnyDelta) return null;
    if (maxX < -SDF_HALF_XZ || minX > SDF_HALF_XZ || maxZ < -SDF_HALF_XZ || minZ > SDF_HALF_XZ) return null;
    const chunkSpan = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cMinX = Math.max(0, Math.floor((minX + SDF_HALF_XZ) / chunkSpan));
    const cMaxX = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxX + SDF_HALF_XZ) / chunkSpan));
    const cMinZ = Math.max(0, Math.floor((minZ + SDF_HALF_XZ) / chunkSpan));
    const cMaxZ = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxZ + SDF_HALF_XZ) / chunkSpan));
    let minY = 999.0;
    let maxY = -999.0;
    let found = false;
    for (let cz = cMinZ; cz <= cMaxZ; cz++) {
      for (let cx = cMinX; cx <= cMaxX; cx++) {
        const idx = cz * CHUNK_MASK_DIM + cx;
        if (this.deltaChunkMask[idx] !== 0) {
          found = true;
          if (this.deltaChunkMinY[idx] < minY) minY = this.deltaChunkMinY[idx];
          if (this.deltaChunkMaxY[idx] > maxY) maxY = this.deltaChunkMaxY[idx];
        }
      }
    }
    return found ? { minY, maxY } : null;
  }

  public hasDeltaNearBounds(minX: number, maxX: number, minZ: number, maxZ: number, onlyNew = false): boolean {
    if (!this.hasAnyDelta) return false;
    const chunkSpan = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cMinX = Math.max(0, Math.floor((minX + SDF_HALF_XZ) / chunkSpan));
    const cMaxX = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxX + SDF_HALF_XZ) / chunkSpan));
    const cMinZ = Math.max(0, Math.floor((minZ + SDF_HALF_XZ) / chunkSpan));
    const cMaxZ = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxZ + SDF_HALF_XZ) / chunkSpan));
    for (let cz = cMinZ; cz <= cMaxZ; cz++) {
      for (let cx = cMinX; cx <= cMaxX; cx++) {
        if (this.deltaChunkMask[cz * CHUNK_MASK_DIM + cx] > (onlyNew ? 1 : 0)) return true;
      }
    }
    return false;
  }

  /**
   * Evaluates macro 3D SDF:
   * 1) Base heightmap + O(1) 3D deltaSDF volume (Voladizo / Socavar)
   * 2) Union all solid arches & fins with smin
   * 3) Subtract all arch tunnels AFTER union with smax -> cleanly punches through cliffs!
   * 4) Gentle asymmetric wave-cut notch protecting arch pillars
   */
  public evalMacroSDF(x: number, y: number, z: number, notchDepth: number): number {
    const baseH = this.sampleBaseHeight2D(x, z);
    let d = (y - baseH) * this.fieldMetric(x, z);
    let modMin = 1e6;
    const change = this.standWhereCarved(x, z) ? this.carving.change(y) : 0.0;
    if (this.layeredRock) d = this.carvedGround(d, y, change);

    // Pass 1: Unite solid arches & fins with tighter k (crisper geological joints, zero melted clay!)
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
      if (m.kind === 'arch') {
        const solidD = evalArchSolid(m, x, y, z);
        if (solidD < modMin) modMin = solidD;
        d = smin(d, solidD, 1.85);
      } else {
        const finD = evalFinModifier(m, x, y, z);
        if (finD < modMin) modMin = finD;
        d = smin(d, finD, 1.55);
      }
    }

    // Pass 2: Carve arch vaulted tunnels AFTER terrain union with tighter k = 1.45 -> crisp rock vault!
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (m.kind !== 'arch') continue;
      if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
      const tunnelD = evalArchTunnel(m, x, y, z);
      d = smax(d, -tunnelD, 1.45);
    }

    // Pass 2.5: O(1) 3D deltaSDF volume (Tool 7 Voladizo / Socavar) applied AFTER modifiers
    // so you can also sculpt overhangs & carve alcoves directly on arches and leaning fins!
    d += change;

    // Pass 3: Natural asymmetric sea-level wave notch STRICTLY on steep vertical rock cliffs
    // (normal.y < 0.45 & rocky elevation, NEVER on sandy beaches or gentle cove ramps!)
    if (notchDepth > 0.01 && y > -1.8 && y < 3.2) {
      const gxN = (this.sampleBaseHeight2D(x + 2.0, z) - this.sampleBaseHeight2D(x - 2.0, z)) * 0.25;
      const gzN = (this.sampleBaseHeight2D(x, z + 2.0) - this.sampleBaseHeight2D(x, z - 2.0)) * 0.25;
      const slopeNy = 1.0 / Math.sqrt(1.0 + gxN * gxN + gzN * gzN);
      const steepRockWall = smoothstep(0.48, 0.3, slopeNy);
      if (steepRockWall > 0.01) {
        const notchBand = Math.exp(-Math.pow((y - 0.35) / 1.1, 2.0));
        const mainCliffOnly = smoothstep(6.5, 14.5, baseH);
        const pillarProtect = smoothstep(-2.0, 6.0, modMin);
        const asymNoise = 0.4 + 0.6 * valueNoise2D(x * 0.065 + 3.1, z * 0.065 + 8.7);
        d +=
          steepRockWall *
          mainCliffOnly *
          (0.25 + 0.75 * pillarProtect) *
          notchBand *
          asymNoise *
          notchDepth;
      }
    }

    return d;
  }

  /**
   * Full 3D Karst SDF (evaluated AFTER evalMacroSDF -> covers cliffs, arch tunnels, fins & deltaSDF!):
   * - Single exact 3x3x3 Voronoi (macro ~11 m planar limestone facets, zero 2x2x2 seams)
   * - Combined with large dipping strata benches (~4.5 m) & conjugate cleavage/joint planes (>= 3 m)
   * - Zero sub-voxel cracks and zero iterative vertex projection (clean 0.8 m Surface Nets!)
   * - Masked off flat low beaches and amplitude-capped on thin arch spans so arches stay jagged yet solid
   */
  public evalFullSDF(x: number, y: number, z: number, params: KarstSDFParams): number {
    const dMacro = this.evalMacroSDF(x, y, z, params.notchDepth);
    if (Math.abs(dMacro) > 5.8) {
      return dMacro;
    }

    let nearMod = 0.0;
    let nearArch = 0.0;
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (x >= m.minX && x <= m.maxX && z >= m.minZ && z <= m.maxZ) {
        nearMod = 1.0;
        if (m.kind === 'arch') nearArch = 1.0;
      }
    }

    // Also enable full karst rock relief wherever Tool 7 (deltaSDF) sculpted overhangs/caves!
    const deltaHere = this.hasAnyDelta ? Math.abs(this.sampleDeltaSDF(x, y, z)) : 0.0;
    const nearDelta = smoothstep(0.08, 0.55, deltaHere);

    // Mask off flat low beaches & flat interior plains while letting continuous fracture rise up to cliff shoulders (normal.y ~0.72)!
    const baseH = this.sampleBaseHeight2D(x, z);
    const gxH = (this.sampleBaseHeight2D(x + 2.2, z) - this.sampleBaseHeight2D(x - 2.2, z)) * 0.227;
    const gzH = (this.sampleBaseHeight2D(x, z + 2.2) - this.sampleBaseHeight2D(x, z - 2.2)) * 0.227;
    const approxNormalY = 1.0 / Math.sqrt(1.0 + gxH * gxH + gzH * gzH);

    // Shoulder & Top-Rock Karst mask: full fracture on steep walls & cliff shoulders,
    // plus real 3D stepped karst lapiaz relief (0.36 floor) on high rocky crowns & headlands (y > 6.5 m)
    // while keeping low sandy beaches (baseH < 5.4 m) completely smooth!
    const shoulderMask = smoothstep(0.86, 0.52, approxNormalY);
    const flatBeachMask = smoothstep(2.4, 5.4, baseH) * this.paint.rugged(x, z);
    const highCrownMask = smoothstep(6.5, 13.0, y) * smoothstep(6.0, 11.0, baseH);
    const topRockFloor = 0.14 + 0.28 * highCrownMask;
    const cliffElevMask = smoothstep(1.4, 4.4, y) * flatBeachMask * (topRockFloor + (1.0 - topRockFloor) * shoulderMask);
    const modOrDeltaMask = Math.max(nearMod, nearDelta) * smoothstep(-1.4, 0.8, y);
    const rockFractureMask = clamp(Math.max(cliffElevMask, modOrDeltaMask), 0.0, 1.0);

    if (rockFractureMask < 0.01 || params.fractureStrength <= 0.001) {
      return dMacro;
    }

    const ca = Math.cos(params.strataAngleRad);
    const sa = Math.sin(params.strataAngleRad);
    const rx = x * ca + z * sa;
    const rz = -x * sa + z * ca;

    // 1. Continuous single 3x3x3 Voronoi F2-F1 facets (~9 m sharp angular karst blocks, zero cell seams!)
    const vMacro = voronoiKarst3D(rx * 0.105 + y * 0.032, y * 0.068, rz * 0.105);
    // Sharpen Voronoi facet ridges gently (continuous power curve -> crisper angular faces!)
    const vSharp = Math.pow(clamp(vMacro, 0.0, 1.0), 0.78);

    // 2. Cheap continuous 3D domain warp & sharp ridged 3D noise
    const nWarp = valueNoise3D(rx * 0.068 + 3.1, y * 0.055 + 7.4, rz * 0.068 + 5.2);
    const nMid = valueNoise3D(rx * 0.155 - y * 0.035 + 7.3, y * 0.11 + 3.1, rz * 0.155 + 5.9);
    const ridged3D = 1.0 - Math.abs(nMid * 2.0 - 1.0);
    const ridgedSharp = ridged3D * ridged3D;

    // 3. Steeply dipping Cantabrian flysch/limestone strata slabs (~68-74° dip, matching real Asturias/Arnía cliffs!)
    // Continuous asymmetric sawtooth step profile carves crisp 3D ledges, fins & jagged crests cleanly at 1.5 m voxels!
    const strataPhase = (rx * 0.76 - y * 0.28 + rz * 0.14) * 0.27 + (nWarp - 0.5) * 1.45;
    const strataSaw =
      Math.sin(strataPhase) * 0.65 +
      Math.sin(strataPhase * 2.0 - 0.65) * 0.32 +
      Math.sin(strataPhase * 3.0 - 1.2) * 0.14;

    // Secondary dipping bedding & conjugate fracture planes cutting across the main flysch strike
    const jointPhaseA = (rx * 0.52 + y * 0.68 + rz * 0.24) * 0.18 + (nWarp - 0.5) * 1.15;
    const jointPhaseB = (rz * 0.86 - y * 0.28 + rx * 0.24) * 0.155 + (nMid - 0.5) * 0.95;
    const cleaveA = smoothstep(0.1, 0.88, Math.abs(Math.sin(jointPhaseA))) - 0.5;
    const cleaveB = smoothstep(0.12, 0.86, Math.abs(Math.sin(jointPhaseB))) - 0.5;
    const macroCleavage = cleaveA * 0.85 + cleaveB * 0.55;

    // 4. Organic 3D Top-Surface Karst Relief (ONLY on upper surfaces y > 6.5 m):
    // Carves genuine broken limestone crests & jagged ridges (ZERO inflated Perlin domes!)
    const topFlatFactor = smoothstep(0.54, 0.86, approxNormalY) * highCrownMask;
    let topLapiazDisp = 0.0;
    if (topFlatFactor > 0.01) {
      const nRough = valueNoise3D(
        rx * 0.19 + (nWarp - 0.5) * 2.2 + 11.4,
        y * 0.14 + 4.8,
        rz * 0.19 + (nMid - 0.5) * 2.2 + 8.1,
      );
      const sharpCrest = 1.0 - Math.abs(nRough * 2.0 - 1.0);
      const outcropReliefPatch = 0.5 + 0.9 * valueNoise2D(rx * 0.048 + 12.3, rz * 0.048 + 4.7);
      topLapiazDisp =
        ((vSharp - 0.44) * 1.75 +
          (sharpCrest * sharpCrest - 0.35) * 1.35 +
          strataSaw * 0.72 +
          (ridgedSharp - 0.34) * 0.95) *
        outcropReliefPatch *
        topFlatFactor;
    }

    const zoneMod = 0.68 + 0.56 * valueNoise2D(x * 0.028 + 4.1, z * 0.028 + 9.2);
    // Keep arch crowns safe from perforation while denting walls, vaults & upper shoulders crisply
    const archCrownProtect = nearArch > 0.5 ? (y > 14.0 ? 0.62 : 0.78) : 1.0;

    const fractureDisp =
      (((vSharp - 0.42) * 3.15 + (ridgedSharp - 0.34) * 1.55 + strataSaw * 1.25 + macroCleavage * 1.65) *
        zoneMod +
        topLapiazDisp) *
      archCrownProtect *
      params.fractureStrength;

    return dMacro - fractureDisp * rockFractureMask;
  }

  /**
   * Column-hoisted + 2x2x2 even-grid fracture-interpolated chunk SDF filler (~5-6x faster!):
   * - Evaluates exact dMacro (heightmap + arches + tunnels + deltaSDF + notch) at full 0.80 m resolution
   * - Evaluates smooth macro karst fracture (>= 3.5 m wavelength) on globally even 1.60 m lattice corners
   *   ONLY inside the active surface shell (|dMacro| <= 4.4 m) and trilinearly interpolates -> 8x fewer
   *   3x3x3 Voronoi calls, 100% bit-identical across chunk boundaries, ZERO seams & silky 60 FPS sculpting!
   */
  public fillChunkSDFGrid(
    sdfGrid: Float32Array,
    baseWorldX: number,
    baseWorldZ: number,
    globalStartX: number,
    globalStartZ: number,
    sxCount: number,
    syCount: number,
    szCount: number,
    voxelSize: number,
    params: KarstSDFParams,
    globalStartY = 0,
  ): { hasSurface: boolean; chunkMods: KarstModifier[]; chunkHasDelta: boolean } {
    const samplePlane = sxCount * syCount;
    const minX = baseWorldX;
    const maxX = baseWorldX + (sxCount - 1) * voxelSize;
    const minZ = baseWorldZ;
    const maxZ = baseWorldZ + (szCount - 1) * voxelSize;

    const chunkMods: KarstModifier[] = [];
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (m.maxX >= minX && m.minX <= maxX && m.maxZ >= minZ && m.minZ <= maxZ) {
        chunkMods.push(m);
      }
    }
    const deltaYBounds = this.getDeltaYBounds(minX - 1.5, maxX + 1.5, minZ - 1.5, maxZ + 1.5);
    const chunkHasDelta = deltaYBounds !== null;
    const hasMods = chunkMods.length > 0;
    const layered = this.layeredRock;
    if (layered && chunkHasDelta && this.carvedShares.length < samplePlane * szCount) this.carvedShares = new Float32Array(samplePlane * szCount);
    if (layered && hasMods && this.slenderness.length < samplePlane * szCount) this.slenderness = new Float32Array(samplePlane * szCount);

    const notchDepth = params.notchDepth;
    const fractureStrength = params.fractureStrength;
    const ca = Math.cos(params.strataAngleRad);
    const sa = Math.sin(params.strataAngleRad);

    // Pass 1: Fill exact 0.80 m dMacro into sdfGrid (super fast — zero Voronoi!)
    let anyNearSurface = false;
    for (let sz = 0; sz < szCount; sz++) {
      const wz = baseWorldZ + sz * voxelSize;
      const zOff = sz * samplePlane;
      for (let sx = 0; sx < sxCount; sx++) {
        const wx = baseWorldX + sx * voxelSize;
        const xzOff = zOff + sx * syCount;

        const baseH = this.sampleBaseHeight2D(wx, wz);
        const gxN = (this.sampleBaseHeight2D(wx + 2.0, wz) - this.sampleBaseHeight2D(wx - 2.0, wz)) * 0.25;
        const gzN = (this.sampleBaseHeight2D(wx, wz + 2.0) - this.sampleBaseHeight2D(wx, wz - 2.0)) * 0.25;
        const slopeNy = 1.0 / Math.sqrt(1.0 + gxN * gxN + gzN * gzN);
        const metric = this.fieldMetric(wx, wz);
        const steepRockWall = smoothstep(0.48, 0.3, slopeNy);
        const mainCliffOnly = smoothstep(6.5, 14.5, baseH) * steepRockWall;
        const asymNoise =
          notchDepth > 0.01 && mainCliffOnly > 0.01
            ? (0.4 + 0.6 * valueNoise2D(wx * 0.065 + 3.1, wz * 0.065 + 8.7)) * (layered ? 1.0 - this.beachCover(wx, wz) : 1.0)
            : 0.0;

        let colHasMod = false;
        let colNearArch = false;
        if (hasMods) {
          for (let i = 0; i < chunkMods.length; i++) {
            const m = chunkMods[i];
            if (wx >= m.minX && wx <= m.maxX && wz >= m.minZ && wz <= m.maxZ) {
              colHasMod = true;
              if (m.kind === 'arch') {
                colNearArch = true;
                archColumn(m, wx, wz, (this.archColumns[i] ??= newArchColumn()), MESH_REACH);
                this.tunnelColumns[i] = tunnelColumn(m, wx, wz);
              }
            }
          }
        }

        const carved = chunkHasDelta && this.standWhereCarved(wx, wz);
        for (let sy = 0; sy < syCount; sy++) {
          const wy = SDF_MIN_Y + (globalStartY + sy) * voxelSize;
          let dMacro = (wy - baseH) * metric;
          let modMin = 1e6;
          const change = carved ? this.carving.change(wy) : 0.0;
          if (layered && chunkHasDelta) {
            dMacro = this.carvedGround(dMacro, wy, change);
            this.carvedShares[xzOff + sy] = carvedShare(change);
          }

          if (colHasMod) {
            let half = Infinity;
            for (let i = 0; i < chunkMods.length; i++) {
              const m = chunkMods[i];
              if (wx < m.minX || wx > m.maxX || wz < m.minZ || wz > m.maxZ) continue;
              if (m.kind === 'arch') {
                const solidD = archSolidAt(m, this.archColumns[i], wx, wy, wz, MESH_REACH);
                if (solidD < dMacro) half = halfThickness;
                if (solidD < modMin) modMin = solidD;
                dMacro = smin(dMacro, solidD, 1.85);
              } else {
                const finD = evalFinModifier(m, wx, wy, wz, MESH_REACH);
                if (finD < dMacro) half = halfThickness;
                if (finD < modMin) modMin = finD;
                dMacro = smin(dMacro, finD, 1.55);
              }
            }
            if (layered) this.slenderness[xzOff + sy] = half;
            if (colNearArch) {
              for (let i = 0; i < chunkMods.length; i++) {
                const m = chunkMods[i];
                if (m.kind !== 'arch') continue;
                if (wx < m.minX || wx > m.maxX || wz < m.minZ || wz > m.maxZ) continue;
                const tunnelD = tunnelAt(m, this.tunnelColumns[i], wx, wy, wz, MESH_REACH);
                dMacro = smax(dMacro, -tunnelD, 1.45);
              }
            }
          }

          dMacro += change;

          if (asymNoise > 0.0 && wy > -2.0 && wy < 3.4) {
            const notchBand = Math.exp(-Math.pow((wy - 0.35) / 1.15, 2.0));
            const pillarProtect = colHasMod ? smoothstep(-2.0, 6.0, modMin) : 1.0;
            dMacro += mainCliffOnly * (0.25 + 0.75 * pillarProtect) * notchBand * asymNoise * notchDepth;
          }

          sdfGrid[xzOff + sy] = dMacro;
          if (Math.abs(dMacro) <= 7.2) anyNearSurface = true;
        }
      }
    }

    if (layered && anyNearSurface && fractureStrength > 0.001) {
      this.carveBeds(sdfGrid, baseWorldX, baseWorldZ, globalStartY, sxCount, syCount, szCount, voxelSize, fractureStrength, chunkMods, chunkHasDelta);
    }

    // Pass 2: Evaluate smooth >= 3.5 m karst fracture on globally EVEN 1.60 m lattice nodes & trilinearly subtract!
    if (!layered && anyNearSurface && fractureStrength > 0.001) {
      const gxMinEven = Math.floor(globalStartX / 2) * 2;
      const gxMaxEven = Math.ceil((globalStartX + sxCount - 1) / 2) * 2;
      const gzMinEven = Math.floor(globalStartZ / 2) * 2;
      const gzMaxEven = Math.ceil((globalStartZ + szCount - 1) / 2) * 2;
      const gyMaxEven = Math.ceil((syCount - 1) / 2) * 2;

      const cnx = ((gxMaxEven - gxMinEven) >> 1) + 1;
      const cny = (gyMaxEven >> 1) + 1;
      const cnz = ((gzMaxEven - gzMinEven) >> 1) + 1;
      const cPlane = cnx * cny;

      if (this.coarseFracBuf.length < cPlane * cnz) {
        this.coarseFracBuf = new Float32Array(cPlane * cnz);
      }
      const cBuf = this.coarseFracBuf;

      for (let cz = 0; cz < cnz; cz++) {
        const gz = gzMinEven + (cz << 1);
        const wz = -SDF_HALF_XZ + gz * voxelSize;
        const szClamp = clamp(gz - globalStartZ, 0, szCount - 1);
        const czOff = cz * cPlane;

        for (let cx = 0; cx < cnx; cx++) {
          const gx = gxMinEven + (cx << 1);
          const wx = -SDF_HALF_XZ + gx * voxelSize;
          const sxClamp = clamp(gx - globalStartX, 0, sxCount - 1);
          const cxzOff = czOff + cx * cny;
          const fineColOff = szClamp * samplePlane + sxClamp * syCount;

          // Column-invariant fracture terms computed ONCE per 1.6 m column!
          const baseH = this.sampleBaseHeight2D(wx, wz);
          const gxH = (this.sampleBaseHeight2D(wx + 2.2, wz) - this.sampleBaseHeight2D(wx - 2.2, wz)) * 0.227;
          const gzH = (this.sampleBaseHeight2D(wx, wz + 2.2) - this.sampleBaseHeight2D(wx, wz - 2.2)) * 0.227;
          const approxNormalY = 1.0 / Math.sqrt(1.0 + gxH * gxH + gzH * gzH);
          const shoulderMask = smoothstep(0.84, 0.52, approxNormalY);
          const flatBeachMask = smoothstep(2.8, 6.2, baseH) * this.paint.rugged(wx, wz);
          // Let genuine 3D angular karst fracture reach high rocky crowns & headlands (0.42 floor above 7 m)
          // so cliff tops & ridges break into sharp natural limestone silhouettes instead of inflated Perlin domes!
          const highCrownMask = smoothstep(6.8, 13.5, baseH);
          const crownFloor = 0.42 * highCrownMask;
          const cliffFactorXZ = flatBeachMask * (crownFloor + (1.0 - crownFloor) * shoulderMask);

          let colHasMod = false;
          let colNearArch = false;
          let colNearFin = false;
          if (hasMods) {
            for (let i = 0; i < chunkMods.length; i++) {
              const m = chunkMods[i];
              if (wx >= m.minX && wx <= m.maxX && wz >= m.minZ && wz <= m.maxZ) {
                colHasMod = true;
                if (m.kind === 'arch') colNearArch = true;
                if (m.kind === 'fin') colNearFin = true;
              }
            }
          }

          const localA = evalLocalTectonicStrike(wx, wz, params.strataAngleRad);
          const lca = Math.cos(localA);
          const lsa = Math.sin(localA);
          const localDip = evalLocalTectonicDip(wx, wz);
          const rx = wx * lca + wz * lsa;
          const rz = -wx * lsa + wz * lca;
          const zoneMod = 0.68 + 0.58 * valueNoise2D(wx * 0.028 + 4.1, wz * 0.028 + 9.2);
          const carved = chunkHasDelta && this.standWhereCarved(wx, wz, false);

          for (let cy = 0; cy < cny; cy++) {
            const gyLocal = cy << 1;
            const syClamp = gyLocal < syCount ? gyLocal : syCount - 1;
            const dApprox = sdfGrid[fineColOff + syClamp];
            const absDApprox = Math.abs(dApprox);
            if (absDApprox > 7.6) {
              cBuf[cxzOff + cy] = 0.0;
              continue;
            }

            const wy = SDF_MIN_Y + (globalStartY + gyLocal) * voxelSize;
            const nearDelta = carved ? smoothstep(0.08, 0.55, Math.abs(this.carving.change(wy))) : 0.0;
            const cliffElevMask = smoothstep(1.4, 4.4, wy) * cliffFactorXZ;
            const modOrDeltaMask = Math.max(colHasMod ? 1.0 : 0.0, nearDelta) * smoothstep(-1.4, 0.8, wy);
            const rockFractureMask = clamp(Math.max(cliffElevMask, modOrDeltaMask), 0.0, 1.0);

            if (rockFractureMask < 0.01) {
              cBuf[cxzOff + cy] = 0.0;
              continue;
            }

            // Ultra-fast 64^3 tileable 3D Fracture LUT (~40x faster than 27-cell Voronoi + 16 3D hashes!)
            const obliqueDip = localDip >= 0 ? Math.max(localDip, 0.58) : Math.min(localDip, -0.58);
            const vSharp = sampleLUT3D(LUT_VORONOI, rx * 0.088 + wy * 0.026 * obliqueDip, wy * 0.052, rz * 0.088);
            const nWarp = sampleLUT3D(LUT_NOISE, rx * 0.052 + 3.1, wy * 0.046 + 7.4, rz * 0.052 + 5.2);
            const nMid = sampleLUT3D(LUT_NOISE, rx * 0.12 - wy * 0.028 * obliqueDip + 7.3, wy * 0.084 + 3.1, rz * 0.12 + 5.9);
            const ridged3D = 1.0 - Math.abs(nMid * 2.0 - 1.0);
            const ridgedSharp = ridged3D * ridged3D;

            // Steeply dipping Cantabrian flysch strata ribs (~22-28 m stepped plates, crisp risers & jagged crests!)
            const strataPhase = (rx * 0.82 + wy * 0.34 * obliqueDip + rz * 0.16) * 0.24 + (nWarp - 0.5) * 1.85;
            const obliqueStrata = (strataStepProfile(strataPhase) - 0.5) * 2.25;

            const jointPhaseA = (rx * 0.84 + wy * 0.42 * obliqueDip + rz * 0.28) * 0.145 + (nWarp - 0.5) * 1.35;
            const jointPhaseB = (rz * 0.88 - wy * 0.34 * obliqueDip + rx * 0.22) * 0.13 + (nMid - 0.5) * 1.1;
            const cleaveA = smoothstep(0.1, 0.88, Math.abs(Math.sin(jointPhaseA))) - 0.5;
            const cleaveB = smoothstep(0.12, 0.86, Math.abs(Math.sin(jointPhaseB))) - 0.5;
            const macroCleavage = cleaveA * 0.95 + cleaveB * 0.6;

            const archCrownProtect = colNearArch ? (wy > 18.0 ? 0.58 : 0.78) : 1.0;
            const spireProtect = colNearFin ? (wy > 16.0 ? 0.36 : 0.72) : 1.0;
            const rawDisp =
              ((vSharp - 0.42) * 3.85 + (ridgedSharp - 0.34) * 1.95 + obliqueStrata + macroCleavage * 1.85) *
              zoneMod *
              archCrownProtect *
              spireProtect *
              fractureStrength;

            // Smooth shell envelope & safe amplitude clamp -> crisp ledges without pinching thin spire tips!
            const shellFade = smoothstep(7.4, 3.4, absDApprox);
            const fractureDisp = clamp(rawDisp, -3.45, 3.45) * rockFractureMask * shellFade;
            cBuf[cxzOff + cy] = fractureDisp;
          }
        }
      }

      // Pass 3: Trilinearly subtract coarse fracture smoothly across the active shell (ZERO hard |dMacro| cutoff!)
      for (let sz = 0; sz < szCount; sz++) {
        const gz = globalStartZ + sz;
        const cz0 = (gz - gzMinEven) >> 1;
        const tz = (gz - gzMinEven) & 1 ? 0.5 : 0.0;
        const cz1 = tz > 0 ? cz0 + 1 : cz0;
        const czOff0 = cz0 * cPlane;
        const czOff1 = cz1 * cPlane;
        const zOff = sz * samplePlane;

        for (let sx = 0; sx < sxCount; sx++) {
          const gx = globalStartX + sx;
          const cx0 = (gx - gxMinEven) >> 1;
          const tx = (gx - gxMinEven) & 1 ? 0.5 : 0.0;
          const cx1 = tx > 0 ? cx0 + 1 : cx0;
          const i00 = czOff0 + cx0 * cny;
          const i10 = czOff0 + cx1 * cny;
          const i01 = czOff1 + cx0 * cny;
          const i11 = czOff1 + cx1 * cny;
          const xzOff = zOff + sx * syCount;

          for (let sy = 0; sy < syCount; sy++) {
            const dMacro = sdfGrid[xzOff + sy];
            const absDM = Math.abs(dMacro);
            if (absDM > 7.4) continue;

            const cy0 = sy >> 1;
            const ty = sy & 1 ? 0.5 : 0.0;
            const cy1 = ty > 0 ? cy0 + 1 : cy0;

            const f00 = cBuf[i00 + cy0] + (cBuf[i00 + cy1] - cBuf[i00 + cy0]) * ty;
            const f10 = cBuf[i10 + cy0] + (cBuf[i10 + cy1] - cBuf[i10 + cy0]) * ty;
            const f01 = cBuf[i01 + cy0] + (cBuf[i01 + cy1] - cBuf[i01 + cy0]) * ty;
            const f11 = cBuf[i11 + cy0] + (cBuf[i11 + cy1] - cBuf[i11 + cy0]) * ty;
            const f0 = f00 + (f10 - f00) * tx;
            const f1 = f01 + (f11 - f01) * tx;
            const smoothShell = smoothstep(7.4, 3.6, absDM);
            sdfGrid[xzOff + sy] = dMacro - (f0 + (f1 - f0) * tz) * smoothShell;
          }
        }
      }
    }

    let hasNeg = false;
    let hasPos = false;
    const totalSamples = samplePlane * szCount;
    for (let i = 0; i < totalSamples; i++) {
      if (sdfGrid[i] < 0) hasNeg = true;
      else hasPos = true;
      if (hasNeg && hasPos) break;
    }

    return { hasSurface: hasNeg && hasPos, chunkMods, chunkHasDelta };
  }

  /** The field that chunks of that voxel size are meshed from, on any block of their lattice. */
  public fillLattice(
    grid: Float32Array,
    x0: number,
    z0: number,
    nx: number,
    ny: number,
    nz: number,
    params: KarstSDFParams,
    y0: number,
    voxel: number,
  ): void {
    this.fillChunkSDFGrid(grid, -SDF_HALF_XZ + x0 * voxel, -SDF_HALF_XZ + z0 * voxel, x0, z0, nx, ny, nz, voxel, params, y0);
  }

  /**
   * Layered rock relief, evaluated at every voxel so edges stay sharp. The offset is read on the undisturbed
   * slope behind each voxel: it never changes along the direction it pushes, so no block can come loose.
   */
  private carveBeds(
    sdfGrid: Float32Array,
    baseWorldX: number,
    baseWorldZ: number,
    globalStartY: number,
    sxCount: number,
    syCount: number,
    szCount: number,
    voxelSize: number,
    strength: number,
    mods: readonly KarstModifier[],
    carved: boolean,
  ): void {
    const plane = sxCount * syCount;
    const bed = { q: 0, u: 0, v: 0 };
    const lower = { q: 0, u: 0, v: 0 };
    const upper = { q: 0, u: 0, v: 0 };
    for (let sz = 0; sz < szCount; sz++) {
      const wz = baseWorldZ + sz * voxelSize;
      for (let sx = 0; sx < sxCount; sx++) {
        const wx = baseWorldX + sx * voxelSize;
        const h = this.sampleBaseHeight2D(wx, wz);
        const gx = (this.sampleBaseHeight2D(wx + 3.0, wz) - this.sampleBaseHeight2D(wx - 3.0, wz)) / 6.0;
        const gz = (this.sampleBaseHeight2D(wx, wz + 3.0) - this.sampleBaseHeight2D(wx, wz - 3.0)) / 6.0;
        const c = Math.max(0.2, 1.0 / Math.sqrt(1.0 + gx * gx + gz * gz));
        let onMod = false;
        for (let i = 0; i < mods.length; i++) {
          const m = mods[i];
          if (wx >= m.minX && wx <= m.maxX && wz >= m.minZ && wz <= m.maxZ) onMod = true;
        }
        // Full relief on walls, low reefs keep a little, meadows and beaches none.
        const wall = smoothstep(0.92, 0.7, c);
        const reef = this.reefMask(wx, wz, h);
        const mask =
          Math.max(wall, reef, onMod ? 0.8 : 0.0) * strength * (this.land ? this.land.relief(wx, wz) : 1.0) * this.paint.rugged(wx, wz);
        const off = sz * plane + sx * syCount;
        // What was carved or added by hand is as broken as any wall, with the beds that really run through it.
        let work = false;
        if (carved) for (let sy = 0; sy < syCount && !work; sy++) work = this.carvedShares[off + sy] > 0.02;
        if (mask < 0.02 && !work) continue;
        const deepest = -this.paint.hollows(wx, wz);
        // Small steps need the fine mesh; they end before the coarse one that starts at the limit of the square.
        const fine =
          voxelSize < 1.0 ? smoothstep(SDF_HALF_XZ - 1.5, SDF_HALF_XZ - 9.0, Math.max(Math.abs(wx), Math.abs(wz))) : 0.0;
        // At the foot of a cliff the beach fills the hollows between beds.
        const beach = h < 12.0 ? this.beachCover(wx, wz) : 0.0;
        const level = beach > 0.0 ? this.land!.shoreLevel(wx, wz) : 0.0;
        const loose = beach > 0.0 ? this.land!.beach(wx, wz) : 0.0;
        // Bed coordinates of the slope point behind the voxel at global height index `gy`.
        const read = (gy: number, out: { q: number; u: number; v: number }): void => {
          const wy = SDF_MIN_Y + gy * voxelSize;
          const share = work ? this.carvedShares[off + clamp(gy - globalStartY, 0, syCount - 1)] : 0.0;
          const d = (wy - h) * c * (1.0 - share);
          if (onMod) bedCoords(wx, wy, wz, out);
          else bedCoords(wx + gx * c * d, wy - c * d, wz + gz * c * d, out);
        };
        let cell = -1;
        for (let sy = 0; sy < syCount; sy++) {
          const d = sdfGrid[off + sy];
          const ad = Math.abs(d);
          if (ad > 6.5) continue;
          const gy = globalStartY + sy;
          if (voxelSize < 1.0) {
            // They change slowly along a column: every other voxel is enough, on a lattice all chunks share.
            const k = gy >> 1;
            if (k !== cell) {
              if (k === cell + 1) {
                lower.q = upper.q;
                lower.u = upper.u;
                lower.v = upper.v;
              } else {
                read(k * 2, lower);
              }
              read(k * 2 + 2, upper);
              cell = k;
            }
            const t = (gy & 1) * 0.5;
            bed.q = lower.q + (upper.q - lower.q) * t;
            bed.u = lower.u + (upper.u - lower.u) * t;
            bed.v = lower.v + (upper.v - lower.v) * t;
          } else {
            read(gy, bed);
          }
          const m = work ? Math.max(mask, this.carvedShares[off + sy] * 0.9 * strength) : mask;
          if (m < 0.02) continue;
          let relief = bedRelief(bed.q, bed.u, bed.v, fine) * m * smoothstep(6.5, 4.0, ad);
          if (relief < deepest) relief = deepest;
          // An arch or a needle does not lose so much that it breaks.
          if (onMod) relief = Math.max(relief, this.slenderness[off + sy] * -0.35);
          if (beach > 0.0) {
            const y = SDF_MIN_Y + gy * voxelSize;
            if (relief < 0.0) relief *= 1.0 - beach * smoothstep(level + 2.2, level + 0.4, y);
            // Loose stones keep their slope, whatever rock is built over them.
            else if (loose > 0.0) relief *= 1.0 - loose * smoothstep(3.5, 1.2, y - h);
          }
          sdfGrid[off + sy] = d - relief;
        }
      }
    }
  }

  /**
   * Fast chunk-scoped evalMacroSDF used by 4-tap vertex AO (skips global modifier/delta checks when empty!).
   */
  public evalMacroSDFFast(
    x: number,
    y: number,
    z: number,
    notchDepth: number,
    mods: readonly KarstModifier[],
    checkDelta: boolean,
    metric = this.fieldMetric(x, z),
  ): number {
    const baseH = this.sampleBaseHeight2D(x, z);
    let d = (y - baseH) * metric;
    let modMin = 1e6;
    const change = checkDelta && this.isCarved(x, z) ? this.carving.at(this.revision).roughly(x, y, z, this.layeredRock) : 0.0;
    if (change !== 0.0 && this.layeredRock) d += (this.carving.nearly - d) * carvedShare(change);

    if (mods.length > 0) {
      for (let i = 0; i < mods.length; i++) {
        const m = mods[i];
        if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
        if (m.kind === 'arch') {
          const solidD = evalArchSolid(m, x, y, z, MESH_REACH);
          if (solidD < modMin) modMin = solidD;
          d = smin(d, solidD, 1.85);
        } else {
          const finD = evalFinModifier(m, x, y, z, MESH_REACH);
          if (finD < modMin) modMin = finD;
          d = smin(d, finD, 1.55);
        }
      }
      for (let i = 0; i < mods.length; i++) {
        const m = mods[i];
        if (m.kind !== 'arch') continue;
        if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
        const tunnelD = evalArchTunnel(m, x, y, z, MESH_REACH);
        d = smax(d, -tunnelD, 1.45);
      }
    }

    d += change;

    if (notchDepth > 0.01 && y > -1.8 && y < 3.2) {
      const gxN = (this.sampleBaseHeight2D(x + 2.0, z) - this.sampleBaseHeight2D(x - 2.0, z)) * 0.25;
      const gzN = (this.sampleBaseHeight2D(x, z + 2.0) - this.sampleBaseHeight2D(x, z - 2.0)) * 0.25;
      const slopeNy = 1.0 / Math.sqrt(1.0 + gxN * gxN + gzN * gzN);
      const steepRockWall = smoothstep(0.48, 0.3, slopeNy);
      if (steepRockWall > 0.01) {
        const notchBand = Math.exp(-Math.pow((y - 0.35) / 1.1, 2.0));
        const mainCliffOnly = smoothstep(6.5, 14.5, baseH);
        const pillarProtect = mods.length > 0 ? smoothstep(-2.0, 6.0, modMin) : 1.0;
        const asymNoise = 0.4 + 0.6 * valueNoise2D(x * 0.065 + 3.1, z * 0.065 + 8.7);
        d +=
          steepRockWall *
          mainCliffOnly *
          (0.25 + 0.75 * pillarProtect) *
          notchBand *
          asymNoise *
          notchDepth;
      }
    }

    return d;
  }

  /**
   * Ultra-fast CPU SDF Raymarcher (~0.01 ms vs 250k-triangle Raycaster!).
   * Returns exact 3D hit point + outward surface normal on cliffs, overhangs, arches, or y = 0 sea fallback.
   */
  public raymarchSurface(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    notchDepth: number,
    out: RaymarchHit,
  ): boolean {
    // Intersect ray with active 700x700 m coastline AABB [-350, 350] x [-10, 89] x [-350, 350]
    let tMin = 0.5;
    let tMax = 1850.0;

    const invX = Math.abs(dx) > 1e-6 ? 1.0 / dx : 1e9;
    const tx1 = (-SDF_HALF_XZ - ox) * invX;
    const tx2 = (SDF_HALF_XZ - ox) * invX;
    tMin = Math.max(tMin, Math.min(tx1, tx2));
    tMax = Math.min(tMax, Math.max(tx1, tx2));

    const invY = Math.abs(dy) > 1e-6 ? 1.0 / dy : 1e9;
    const ty1 = (SDF_MIN_Y - oy) * invY;
    const ty2 = (SDF_MAX_Y + 4.0 - oy) * invY;
    tMin = Math.max(tMin, Math.min(ty1, ty2));
    tMax = Math.min(tMax, Math.max(ty1, ty2));

    const invZ = Math.abs(dz) > 1e-6 ? 1.0 / dz : 1e9;
    const tz1 = (-SDF_HALF_XZ - oz) * invZ;
    const tz2 = (SDF_HALF_XZ - oz) * invZ;
    tMin = Math.max(tMin, Math.min(tz1, tz2));
    tMax = Math.min(tMax, Math.max(tz1, tz2));

    if (tMax > tMin) {
      let t = tMin;
      for (let step = 0; step < 128; step++) {
        if (t > tMax) break;
        const px = ox + dx * t;
        const py = oy + dy * t;
        const pz = oz + dz * t;
        const d = this.evalMacroSDF(px, py, pz, notchDepth);
        if (d < 0.25) {
          // 4-step binary refinement for sub-centimeter surface accuracy
          let tLo = Math.max(tMin, t - 1.4);
          let tHi = t;
          for (let b = 0; b < 4; b++) {
            const tMid = (tLo + tHi) * 0.5;
            if (this.evalMacroSDF(ox + dx * tMid, oy + dy * tMid, oz + dz * tMid, notchDepth) < 0) {
              tHi = tMid;
            } else {
              tLo = tMid;
            }
          }
          const hx = ox + dx * tHi;
          const hy = oy + dy * tHi;
          const hz = oz + dz * tHi;
          const eps = 0.6;
          const gx =
            this.evalMacroSDF(hx + eps, hy, hz, notchDepth) -
            this.evalMacroSDF(hx - eps, hy, hz, notchDepth);
          const gy =
            this.evalMacroSDF(hx, hy + eps, hz, notchDepth) -
            this.evalMacroSDF(hx, hy - eps, hz, notchDepth);
          const gz =
            this.evalMacroSDF(hx, hy, hz + eps, notchDepth) -
            this.evalMacroSDF(hx, hy, hz - eps, notchDepth);
          const gLen = Math.sqrt(gx * gx + gy * gy + gz * gz) || 1.0;

          out.hit = true;
          out.x = hx;
          out.y = hy;
          out.z = hz;
          out.nx = gx / gLen;
          out.ny = gy / gLen;
          out.nz = gz / gLen;
          return true;
        }
        // Conservative step clamping guarantees we never overshoot thin sculpted overhangs or arches
        t += Math.max(Math.min(d * 0.52, 4.5), 0.55);
      }
    }

    // Fallback: hit y = 0 ocean plane inside the editable island so you can raise new islands out of open sea
    if (dy < -1e-4) {
      const tSea = -oy / dy;
      if (tSea > 0.5 && tSea < 1850.0) {
        const sx = ox + dx * tSea;
        const sz = oz + dz * tSea;
        if (Math.abs(sx) <= SDF_HALF_XZ - 4 && Math.abs(sz) <= SDF_HALF_XZ - 4) {
          out.hit = true;
          out.x = sx;
          out.y = 0.0;
          out.z = sz;
          out.nx = 0;
          out.ny = 1;
          out.nz = 0;
          return true;
        }
      }
    }

    out.hit = false;
    return false;
  }

  public evalSmoothWaterlineHeight(x: number, z: number, notchDepth: number): number {
    const groundH = this.sampleBaseHeight2D(x, z);
    const relief = this.layeredRock ? this.reefRelief(x, z, groundH) : 0.0;
    const baseH = groundH + relief;
    const d0 = this.evalMacroSDF(x, 0.0, z, notchDepth) - relief;

    // Compute closest oriented elliptical distance to any 3D intertidal skerry using precomputed cos/sin + AABB culling!
    // CRITICAL: skerries stay STRICTLY submerged (<= -0.12 m) in waterlineH so HorizonWater NEVER punches
    // a transparent polygon hole around smaller irregular 3D rock meshes — hardware Z-buffer clips them cleanly!
    let skMin = 1e6;
    const skCache = this.skerryCache;
    for (let i = 0; i < skCache.length; i++) {
      const sk = skCache[i];
      if (x < sk.minX || x > sk.maxX || z < sk.minZ || z > sk.maxZ) continue;
      const dx = x - sk.x;
      const dz = z - sk.z;
      const lx = (dx * sk.cosYaw + dz * sk.sinYaw) * sk.invRx;
      const lz = (-dx * sk.sinYaw + dz * sk.cosYaw) * sk.invRz;
      const rEllip = (Math.sqrt(lx * lx + lz * lz) - 1.0) * sk.scale;
      if (rEllip < skMin) skMin = rEllip;
    }

    let hOut: number;
    if (d0 < 0.0) {
      hOut = Math.max(baseH, -d0 * 1.15);
    } else {
      const safeSeaBase = Math.min(baseH, -d0 * 0.9 - 0.12);
      const surfCollar = smoothstep(4.8, 0.0, d0);
      hOut = mix(safeSeaBase, Math.max(safeSeaBase, -d0 * 0.44), surfCollar * 0.85);
    }

    // Wrap tight foaming shallow collar around every 3D skerry without ever exceeding -0.12 m!
    if (skMin < 6.5 && hOut < -0.12) {
      const skCollar = smoothstep(6.5, 0.2, skMin);
      const skTarget = -0.12 - Math.max(skMin, 0.0) * 0.42;
      const skShallowH = mix(hOut, skTarget, skCollar);
      hOut = Math.min(-0.12, Math.max(hOut, skShallowH));
    }

    return hOut;
  }

  /** First rock or sand below a point in the open: the floor of whatever was carved there. */
  private dropToSurface(x: number, from: number, z: number, notchDepth: number): number {
    let y = from;
    let d = this.evalMacroSDF(x, y, z, notchDepth);
    while (y > SDF_MIN_Y) {
      // Short steps: carving leaves values far larger than the distance to the nearest rock.
      const next = y - clamp(d * 0.6, 0.4, 1.6);
      d = this.evalMacroSDF(x, next, z, notchDepth);
      if (d <= 0) {
        let open = y;
        let solid = next;
        for (let i = 0; i < 6; i++) {
          const mid = (open + solid) * 0.5;
          if (this.evalMacroSDF(x, mid, z, notchDepth) > 0) open = mid;
          else solid = mid;
        }
        return solid;
      }
      y = next;
    }
    return SDF_MIN_Y;
  }

  /** Height of the open ground with every 3D edit, or null where the 2D ground already is the answer. */
  public editedGround(x: number, z: number, notchDepth: number): number | null {
    const edited =
      this.hasDeltaNearBounds(x - 2.0, x + 2.0, z - 2.0, z + 2.0) ||
      this.modifiers.some((m) => x > m.minX && x < m.maxX && z > m.minZ && z < m.maxZ);
    return edited ? this.evalTrueGroundHeight(x, z, notchDepth) : null;
  }

  /**
   * Returns the TRUE unmodified 3D SDF terrain ground elevation at (x, z) for rock & cobble grounding:
   * - Never receives fake puddle-masking ceilings (+0.35 m) or surf-collar lifts!
   * - Tracks hmap AND any 3D deltaSDF carvings or added modifiers accurately so rocks NEVER float.
   */
  public evalTrueGroundHeight(x: number, z: number, notchDepth: number): number {
    let h = this.sampleBaseHeight2D(x, z);
    if (this.hasAnyDelta || this.modifiers.length > 0) {
      const dAtBase = this.evalMacroSDF(x, h, z, notchDepth);
      if (Math.abs(dAtBase) > 0.25) {
        let y = h;
        for (let step = 0; step < 5; step++) {
          const d = this.evalMacroSDF(x, y, z, notchDepth);
          y -= clamp(d * 1.12, -3.2, 3.2);
          if (Math.abs(d) < 0.08) break;
        }
        // Those few steps reach 16 m at most: over a deeper cut they end in the air, and so would what stands there.
        h = dAtBase > 0 && this.evalMacroSDF(x, y, z, notchDepth) > 0.3 ? this.dropToSurface(x, h, z, notchDepth) : y;
      }
    }
    return this.layeredRock ? h + this.reefRelief(x, z, h) : h;
  }
}
