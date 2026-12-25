// Shared constants & types for the mutable 3D karst SDF world.
import type { Spring, Stream } from '../sculpt/streams.js';

export const SDF_HALF_XZ = 384.0; // 768 x 768 m epic Asturian karst coastline (~11.8x larger area!)
export const SDF_WORLD_XZ = SDF_HALF_XZ * 2.0;
export const SDF_MIN_Y = -10.0;
export const SDF_MAX_Y = 240.0; // 250 m vertical headroom (virtually uncapped height; estimateChunkYRange keeps low chunks fast!)
export const SDF_WORLD_Y = SDF_MAX_Y - SDF_MIN_Y;
export const SDF_HMAP_RES = 512; // 1.50 m per base heightmap cell across the entire 768 m coastline!

// Sparse-active O(1) 3D deltaSDF grid for unlimited 3D Voladizo / Socavar brush strokes across 768x768 m
export const DELTA_NX = 220; // ~3.5 m resolution in X/Z
export const DELTA_NY = 80; // ~3.1 m resolution in Y across 250 m vertical range
export const DELTA_NZ = 220;
export const DELTA_PLANE = DELTA_NX * DELTA_NY;
export const CHUNK_MASK_DIM = 16; // Matches CHUNK_COUNT_XZ = 16 in SurfaceNetsMesher.ts

export interface KarstSDFParams {
  strataAngleRad: number;
  fractureStrength: number;
  notchDepth: number;
}

export interface KarstArchModifier {
  kind: 'arch';
  // Start & end anchor points (world space)
  sx: number;
  sy: number;
  sz: number;
  ex: number;
  ey: number;
  ez: number;
  // Parabolic arch crown point & radius
  crownY: number;
  bridgeRadius: number;
  // Vaulted tunnel endpoints (oriented perpendicular to arch span, carved AFTER terrain union!)
  tax: number;
  taz: number;
  tbx: number;
  tbz: number;
  tunnelLowY: number;
  tunnelHighY: number;
  tunnelRadLow: number;
  tunnelRadHigh: number;
  // Source parameters (allows live editing via GUI sliders!)
  heightBoost: number;
  thickness: number;
  tunnelScale: number;
  // Spatial bounding box in XZ
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface KarstFinModifier {
  kind: 'fin';
  cx: number;
  cy: number;
  cz: number;
  hx: number;
  hy: number;
  hz: number;
  cosY: number;
  sinY: number;
  cosTilt: number;
  sinTilt: number;
  sax: number;
  say: number;
  saz: number;
  sbx: number;
  sby: number;
  sbz: number;
  sRad: number;
  // Procedural variation (optional for backwards compatibility with presets & saved scenes!)
  seed?: number;
  archetype?: number; // 0 = sharp needle, 1 = stepped pillar, 2 = twin spire, 3 = wide leaning blade
  taperX?: number;
  taperZ?: number;
  slantSign?: number;
  twist?: number;
  /** Metres that its top goes up and down; needles from older scenes end in a straight edge. */
  broken?: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export type KarstModifier = KarstArchModifier | KarstFinModifier;

export interface KarstSkerryFootprint {
  x: number;
  z: number;
  radius: number;
  height: number;
  yaw: number;
  tilt: number;
  assetIndex: number;
}

export interface CachedSkerryEntry {
  x: number;
  z: number;
  cosYaw: number;
  sinYaw: number;
  invRx: number;
  invRz: number;
  scale: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface DirtyBoundsXZ {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface RaymarchHit {
  hit: boolean;
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
}

export interface KarstWorldSnapshot {
  hmap: Float32Array;
  deltaSDF: Float32Array;
  modifiers: KarstModifier[];
  skerries: KarstSkerryFootprint[];
  /** Running water. Absent in scenes saved before there were any. */
  streams?: Stream[];
  /** Where rivers are born that do not run for now. */
  springs?: Spring[];
  /** What was planted by hand (see `Paint`). */
  paint?: Float32Array;
}

/** Scrub also grows on the land around the editable square, this far out, metres. */
export const PLANTED_BELT = 192;
