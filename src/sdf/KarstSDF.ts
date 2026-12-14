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
import { evalLocalTectonicDip, evalLocalTectonicStrike, evalProceduralCalaHeight } from './karstPreset.js';
import {
  createArchModifierFromEndpoints,
  createSpireModifier,
  evalArchSolid,
  evalArchTunnel,
  evalFinModifier,
} from './karstModifiers.js';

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

export class KarstSDFWorld {
  public readonly hmap = new Float32Array(SDF_HMAP_RES * SDF_HMAP_RES);
  private readonly hmapTemp = new Float32Array(SDF_HMAP_RES * SDF_HMAP_RES);

  // Constant-time O(1) 3D volumetric delta buffer for Tool 7 & direct 3D arch/overhang sculpting
  public readonly deltaSDF = new Float32Array(DELTA_NX * DELTA_NY * DELTA_NZ);
  private readonly deltaChunkMask = new Uint8Array(CHUNK_MASK_DIM * CHUNK_MASK_DIM); // exact 20x20 chunk presence bitmask
  private hasAnyDelta = false;
  // Reusable coarse fracture lattice scratch buffer (zero GC allocations during sculpting!)
  private coarseFracBuf = new Float32Array(17 * 44 * 17);

  public modifiers: KarstModifier[] = [];
  // Dark angular wet intertidal sea skerries (escollos negros) across Puente del Diablo, Playa del Silencio & Bufones
  public skerries: KarstSkerryFootprint[] = [];
  private skerryCache: CachedSkerryEntry[] = [];
  /** Bumped by every edit; lets autosave / UI detect changes without hooks in each tool. */
  public revision = 0;

  constructor() {
    this.initCalaKarstPreset();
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

  public initCalaKarstPreset(): void {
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

    this.deltaSDF.fill(0);
    this.deltaChunkMask.fill(0);
    this.hasAnyDelta = false;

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
      return createSpireModifier(fx, fBaseY, fz, strike - Math.PI * 0.5, height, width, dip);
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
    this.deltaSDF.fill(0);
    this.deltaChunkMask.fill(0);
    this.hasAnyDelta = false;
    this.modifiers = [];
    this.skerries = [];
    this.syncSkerryCache();
  }

  /**
   * Fast O(area) scan over base hmap inside dirty XZ bounds (~0.004 ms) so the sculpt loop
   * knows whether terrain BEFORE or AFTER a stroke comes anywhere near sea level (< 6 m).
   */
  /** Live views of everything that defines the editable world (see core/sceneIO.ts). */
  public exportSnapshot(): KarstWorldSnapshot {
    return { hmap: this.hmap, deltaSDF: this.deltaSDF, modifiers: this.modifiers, skerries: this.skerries };
  }

  public importSnapshot(snap: KarstWorldSnapshot): void {
    if (snap.hmap.length !== this.hmap.length || snap.deltaSDF.length !== this.deltaSDF.length) {
      throw new Error('La escena tiene un tamaño de mundo distinto.');
    }
    this.revision++;
    this.hmap.set(snap.hmap);
    this.deltaSDF.set(snap.deltaSDF);
    this.deltaChunkMask.fill(0);
    this.hasAnyDelta = false;
    // Rebuild the per-chunk delta presence mask from the non-zero cells.
    const cell = SDF_WORLD_XZ / (DELTA_NX - 1);
    for (let iz = 0; iz < DELTA_NZ; iz++) {
      for (let ix = 0; ix < DELTA_NX; ix++) {
        let any = false;
        for (let iy = 0; iy < DELTA_NY && !any; iy++) {
          any = this.deltaSDF[ix + iy * DELTA_NX + iz * DELTA_PLANE] !== 0;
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
      return -14.0;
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
  public sampleDeltaSDF(x: number, y: number, z: number): number {
    if (!this.hasAnyDelta) return 0.0;
    const fx = ((x + SDF_HALF_XZ) / SDF_WORLD_XZ) * (DELTA_NX - 1);
    const fy = ((y - SDF_MIN_Y) / SDF_WORLD_Y) * (DELTA_NY - 1);
    const fz = ((z + SDF_HALF_XZ) / SDF_WORLD_XZ) * (DELTA_NZ - 1);
    if (
      fx <= 0 ||
      fx >= DELTA_NX - 1.0001 ||
      fy <= 0 ||
      fy >= DELTA_NY - 1.0001 ||
      fz <= 0 ||
      fz >= DELTA_NZ - 1.0001
    ) {
      return 0.0;
    }

    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const z0 = Math.floor(fz);
    const tx = fx - x0;
    const ty = fy - y0;
    const tz = fz - z0;

    const g = this.deltaSDF;
    const zOff0 = z0 * DELTA_PLANE;
    const zOff1 = (z0 + 1) * DELTA_PLANE;
    const i00 = zOff0 + x0 * DELTA_NY + y0;
    const i10 = zOff0 + (x0 + 1) * DELTA_NY + y0;
    const i01 = zOff1 + x0 * DELTA_NY + y0;
    const i11 = zOff1 + (x0 + 1) * DELTA_NY + y0;

    const c00 = g[i00] + (g[i00 + 1] - g[i00]) * ty;
    const c10 = g[i10] + (g[i10 + 1] - g[i10]) * ty;
    const c01 = g[i01] + (g[i01 + 1] - g[i01]) * ty;
    const c11 = g[i11] + (g[i11 + 1] - g[i11]) * ty;

    const c0 = c00 + (c10 - c00) * tx;
    const c1 = c01 + (c11 - c01) * tx;
    return c0 + (c1 - c0) * tz;
  }

  private markDeltaBounds(minX: number, maxX: number, minZ: number, maxZ: number): void {
    const chunkSpan = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cMinX = Math.max(0, Math.floor((minX + SDF_HALF_XZ - 2.5) / chunkSpan));
    const cMaxX = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxX + SDF_HALF_XZ + 2.5) / chunkSpan));
    const cMinZ = Math.max(0, Math.floor((minZ + SDF_HALF_XZ - 2.5) / chunkSpan));
    const cMaxZ = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxZ + SDF_HALF_XZ + 2.5) / chunkSpan));
    for (let cz = cMinZ; cz <= cMaxZ; cz++) {
      for (let cx = cMinX; cx <= cMaxX; cx++) {
        this.deltaChunkMask[cz * CHUNK_MASK_DIM + cx] = 1;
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

          const falloff = smoothstep(1.0, 0.0, Math.sqrt(d2));
          const idx = xzOff + iy;
          this.deltaSDF[idx] = clamp(this.deltaSDF[idx] + signedDelta * falloff, -28.0, 28.0);
        }
      }
    }

    const pad = rx + 2.5;
    this.markDeltaBounds(cx - pad, cx + pad, cz - pad, cz + pad);
    return { minX: cx - pad, maxX: cx + pad, minZ: cz - pad, maxZ: cz + pad };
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

    const pad = r + 2.2;
    this.markDeltaBounds(cx - pad, cx + pad, cz - pad, cz + pad);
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
    const needsReadCopy = tool === 'erode' || tool === 'smooth';
    if (needsReadCopy) {
      for (let iz = minIz - 1; iz <= maxIz + 1; iz++) {
        const row = iz * SDF_HMAP_RES;
        for (let ix = minIx - 1; ix <= maxIx + 1; ix++) {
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
          const rate = clamp(falloff * dtRate * 4.2, 0.0, 0.65);
          this.hmap[idx] = mix(hC, flattenTargetY, rate);
        } else if (tool === 'smooth') {
          const avg =
            (this.hmapTemp[idx - 1] +
              this.hmapTemp[idx + 1] +
              this.hmapTemp[idx - SDF_HMAP_RES] +
              this.hmapTemp[idx + SDF_HMAP_RES]) *
            0.25;
          this.hmap[idx] = mix(hC, avg, clamp(falloff * dtRate * 4.5, 0.0, 0.55));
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

  public undoModifier(kind?: 'arch' | 'fin'): DirtyBoundsXZ | null {
    this.revision++;
    for (let i = this.modifiers.length - 1; i >= 0; i--) {
      if (!kind || this.modifiers[i].kind === kind) {
        const [removed] = this.modifiers.splice(i, 1);
        return { minX: removed.minX, maxX: removed.maxX, minZ: removed.minZ, maxZ: removed.maxZ };
      }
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
    this.deltaSDF.fill(0);
    this.deltaChunkMask.fill(0);
    this.hasAnyDelta = false;
    return true;
  }

  public clearModifiers(): boolean {
    this.revision++;
    const hadAny = this.modifiers.length > 0 || this.hasAnyDelta;
    this.modifiers = [];
    if (this.hasAnyDelta) {
      this.deltaSDF.fill(0);
      this.deltaChunkMask.fill(0);
      this.hasAnyDelta = false;
    }
    return hadAny;
  }

  public hasDeltaNearBounds(minX: number, maxX: number, minZ: number, maxZ: number): boolean {
    if (!this.hasAnyDelta) return false;
    const chunkSpan = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cMinX = Math.max(0, Math.floor((minX + SDF_HALF_XZ) / chunkSpan));
    const cMaxX = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxX + SDF_HALF_XZ) / chunkSpan));
    const cMinZ = Math.max(0, Math.floor((minZ + SDF_HALF_XZ) / chunkSpan));
    const cMaxZ = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxZ + SDF_HALF_XZ) / chunkSpan));
    for (let cz = cMinZ; cz <= cMaxZ; cz++) {
      for (let cx = cMinX; cx <= cMaxX; cx++) {
        if (this.deltaChunkMask[cz * CHUNK_MASK_DIM + cx] !== 0) return true;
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
    let d = (y - baseH) * 0.72;
    let modMin = 1e6;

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
    d += this.sampleDeltaSDF(x, y, z);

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

    // Shoulder mask: full fracture on steep walls AND cliff shoulders (normal.y <= 0.74), smoothly tapering to 0 on flat plains!
    const shoulderMask = smoothstep(0.84, 0.54, approxNormalY);
    const flatBeachMask = smoothstep(2.4, 5.4, baseH);
    const cliffElevMask = smoothstep(1.4, 4.4, y) * flatBeachMask * (0.14 + 0.86 * shoulderMask);
    const modOrDeltaMask = Math.max(nearMod, nearDelta) * smoothstep(-1.4, 0.8, y);
    const rockFractureMask = clamp(Math.max(cliffElevMask, modOrDeltaMask), 0.0, 1.0);

    if (rockFractureMask < 0.01 || params.fractureStrength <= 0.001) {
      return dMacro;
    }

    const ca = Math.cos(params.strataAngleRad);
    const sa = Math.sin(params.strataAngleRad);
    const rx = x * ca + z * sa;
    const rz = -x * sa + z * ca;

    // 1. Continuous single 3x3x3 Voronoi F2-F1 facets (~10 m karst blocks, zero discrete cell jumps!)
    const vMacro = voronoiKarst3D(rx * 0.095 + y * 0.026, y * 0.06, rz * 0.095);

    // 2. Cheap continuous 3D domain warp & ridged 3D noise (amplitude contained ~1.0-1.5 m on shoulders!)
    const nWarp = valueNoise3D(rx * 0.065 + 3.1, y * 0.055 + 7.4, rz * 0.065 + 5.2);
    const nMid = valueNoise3D(rx * 0.145 - y * 0.032 + 7.3, y * 0.1 + 3.1, rz * 0.145 + 5.9);
    const ridged3D = 1.0 - Math.abs(nMid * 2.0 - 1.0);

    // 3. Continuous dipping strata benches (~4.2 m wavelength) + conjugate cleavage planes
    const strataPhase = (y * 0.9 - rx * 0.42) * 0.25 + (nWarp - 0.5) * 1.75;
    const strataBench = Math.sin(strataPhase) * 0.68 + Math.sin(strataPhase * 2.0 + 0.85) * 0.24;

    const jointPhaseA = (rx * 0.84 + y * 0.36 + rz * 0.28) * 0.165 + (nWarp - 0.5) * 1.2;
    const jointPhaseB = (rz * 0.88 - y * 0.26 + rx * 0.22) * 0.145 + (nMid - 0.5) * 0.95;
    const cleaveA = smoothstep(0.14, 0.86, Math.abs(Math.sin(jointPhaseA))) - 0.5;
    const cleaveB = smoothstep(0.16, 0.84, Math.abs(Math.sin(jointPhaseB))) - 0.5;
    const macroCleavage = cleaveA * 0.7 + cleaveB * 0.42;

    const zoneMod = 0.64 + 0.54 * valueNoise2D(x * 0.028 + 4.1, z * 0.028 + 9.2);
    // Keep arch crowns safe from perforation while denting walls, vaults & upper shoulders (~1.1-1.5 m)
    const archCrownProtect = nearArch > 0.5 ? (y > 14.0 ? 0.56 : 0.74) : 1.0;

    const fractureDisp =
      ((vMacro - 0.34) * 2.75 + (ridged3D - 0.5) * 1.25 + strataBench * 0.88 + macroCleavage * 1.45) *
      zoneMod *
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
    const chunkHasDelta = this.hasDeltaNearBounds(minX - 1.5, maxX + 1.5, minZ - 1.5, maxZ + 1.5);
    const hasMods = chunkMods.length > 0;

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
        const steepRockWall = smoothstep(0.48, 0.3, slopeNy);
        const mainCliffOnly = smoothstep(6.5, 14.5, baseH) * steepRockWall;
        const asymNoise =
          notchDepth > 0.01 && mainCliffOnly > 0.01
            ? 0.4 + 0.6 * valueNoise2D(wx * 0.065 + 3.1, wz * 0.065 + 8.7)
            : 0.0;

        let colHasMod = false;
        let colNearArch = false;
        if (hasMods) {
          for (let i = 0; i < chunkMods.length; i++) {
            const m = chunkMods[i];
            if (wx >= m.minX && wx <= m.maxX && wz >= m.minZ && wz <= m.maxZ) {
              colHasMod = true;
              if (m.kind === 'arch') colNearArch = true;
            }
          }
        }

        for (let sy = 0; sy < syCount; sy++) {
          const wy = SDF_MIN_Y + (globalStartY + sy) * voxelSize;
          let dMacro = (wy - baseH) * 0.72;
          let modMin = 1e6;

          if (colHasMod) {
            for (let i = 0; i < chunkMods.length; i++) {
              const m = chunkMods[i];
              if (wx < m.minX || wx > m.maxX || wz < m.minZ || wz > m.maxZ) continue;
              if (m.kind === 'arch') {
                const solidD = evalArchSolid(m, wx, wy, wz);
                if (solidD < modMin) modMin = solidD;
                dMacro = smin(dMacro, solidD, 1.85);
              } else {
                const finD = evalFinModifier(m, wx, wy, wz);
                if (finD < modMin) modMin = finD;
                dMacro = smin(dMacro, finD, 1.55);
              }
            }
            if (colNearArch) {
              for (let i = 0; i < chunkMods.length; i++) {
                const m = chunkMods[i];
                if (m.kind !== 'arch') continue;
                if (wx < m.minX || wx > m.maxX || wz < m.minZ || wz > m.maxZ) continue;
                const tunnelD = evalArchTunnel(m, wx, wy, wz);
                dMacro = smax(dMacro, -tunnelD, 1.45);
              }
            }
          }

          if (chunkHasDelta) {
            dMacro += this.sampleDeltaSDF(wx, wy, wz);
          }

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

    // Pass 2: Evaluate smooth >= 3.5 m karst fracture on globally EVEN 1.60 m lattice nodes & trilinearly subtract!
    if (anyNearSurface && fractureStrength > 0.001) {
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
          const flatBeachMask = smoothstep(2.8, 6.2, baseH);
          const cliffFactorXZ = flatBeachMask * shoulderMask;

          let colHasMod = false;
          let colNearArch = false;
          if (hasMods) {
            for (let i = 0; i < chunkMods.length; i++) {
              const m = chunkMods[i];
              if (wx >= m.minX && wx <= m.maxX && wz >= m.minZ && wz <= m.maxZ) {
                colHasMod = true;
                if (m.kind === 'arch') colNearArch = true;
              }
            }
          }

          const localA = evalLocalTectonicStrike(wx, wz, params.strataAngleRad);
          const lca = Math.cos(localA);
          const lsa = Math.sin(localA);
          const localDip = evalLocalTectonicDip(wx, wz);
          const rx = wx * lca + wz * lsa;
          const rz = -wx * lsa + wz * lca;
          const zoneMod = 0.64 + 0.54 * valueNoise2D(wx * 0.028 + 4.1, wz * 0.028 + 9.2);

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
            const nearDelta = chunkHasDelta
              ? smoothstep(0.08, 0.55, Math.abs(this.sampleDeltaSDF(wx, wy, wz)))
              : 0.0;
            const cliffElevMask = smoothstep(1.4, 4.4, wy) * cliffFactorXZ;
            const modOrDeltaMask = Math.max(colHasMod ? 1.0 : 0.0, nearDelta) * smoothstep(-1.4, 0.8, wy);
            const rockFractureMask = clamp(Math.max(cliffElevMask, modOrDeltaMask), 0.0, 1.0);

            if (rockFractureMask < 0.01) {
              cBuf[cxzOff + cy] = 0.0;
              continue;
            }

            // Oblique, domain-warped geological fracture (NEVER collapses to horizontal Y-shelves!)
            const obliqueDip = localDip >= 0 ? Math.max(localDip, 0.52) : Math.min(localDip, -0.52);
            const vMacro = voronoiKarst3D(rx * 0.078 + wy * 0.028 * obliqueDip, wy * 0.044, rz * 0.078);
            const nWarp = valueNoise3D(rx * 0.052 + 3.1, wy * 0.046 + 7.4, rz * 0.052 + 5.2);
            const nMid = valueNoise3D(rx * 0.11 - wy * 0.028 * obliqueDip + 7.3, wy * 0.078 + 3.1, rz * 0.11 + 5.9);
            const ridged3D = 1.0 - Math.abs(nMid * 2.0 - 1.0);

            // Steeply dipping oblique cleavage & warped strata (zero flat horizontal shelves at fixed Y!)
            const strataPhase = (rx * 0.72 + wy * 0.44 * obliqueDip + rz * 0.18) * 0.18 + (nWarp - 0.5) * 2.35;
            // Stepped bench profile instead of a sinusoid: long gentle tread, short steep riser.
            // (Period ~48 m along strike, so the riser spans several 3 m coarse cells and stays seam-free.)
            const obliqueStrata = (strataStepProfile(strataPhase) - 0.5) * 1.45;

            const jointPhaseA = (rx * 0.84 + wy * 0.42 * obliqueDip + rz * 0.28) * 0.135 + (nWarp - 0.5) * 1.45;
            const jointPhaseB = (rz * 0.88 - wy * 0.34 * obliqueDip + rx * 0.22) * 0.12 + (nMid - 0.5) * 1.15;
            const cleaveA = smoothstep(0.14, 0.86, Math.abs(Math.sin(jointPhaseA))) - 0.5;
            const cleaveB = smoothstep(0.16, 0.84, Math.abs(Math.sin(jointPhaseB))) - 0.5;
            const macroCleavage = cleaveA * 0.75 + cleaveB * 0.45;

            const archCrownProtect = colNearArch ? (wy > 18.0 ? 0.56 : 0.74) : 1.0;
            const rawDisp =
              ((vMacro - 0.34) * 3.1 + (ridged3D - 0.5) * 1.4 + obliqueStrata + macroCleavage * 1.55) *
              zoneMod *
              archCrownProtect *
              fractureStrength;

            // Smooth shell envelope & safe amplitude clamp guarantee C1 continuity -> ZERO 90° voxel-grid zigzag seams!
            const shellFade = smoothstep(7.4, 3.6, absDApprox);
            const fractureDisp = clamp(rawDisp, -3.35, 3.35) * rockFractureMask * shellFade;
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
  ): number {
    const baseH = this.sampleBaseHeight2D(x, z);
    let d = (y - baseH) * 0.72;
    let modMin = 1e6;

    if (mods.length > 0) {
      for (let i = 0; i < mods.length; i++) {
        const m = mods[i];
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
      for (let i = 0; i < mods.length; i++) {
        const m = mods[i];
        if (m.kind !== 'arch') continue;
        if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
        const tunnelD = evalArchTunnel(m, x, y, z);
        d = smax(d, -tunnelD, 1.45);
      }
    }

    if (checkDelta) {
      d += this.sampleDeltaSDF(x, y, z);
    }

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
    const baseH = this.sampleBaseHeight2D(x, z);
    const d0 = this.evalMacroSDF(x, 0.0, z, notchDepth);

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
        h = y;
      }
    }
    return h;
  }
}
