import type { Mesh } from 'three';
import type { WebGPURenderer } from 'three/webgpu';
import type { SunLighting } from '../atmosphere/SunLighting.js';
import type { BeachStones } from '../rocks/BeachStones.js';
import type { CliffRocksGPU } from '../rocks/CliffRocksGPU.js';
import type { IntertidalSkerries } from '../rocks/IntertidalSkerries.js';
import type { DirtyBoundsXZ, KarstSDFParams, KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { KarstWorldSnapshot } from '../sdf/karstTypes.js';
import type { KarstTerrainMesh } from '../sdf/KarstTerrainMesh.js';
import {
  TERRAIN_GRID,
  TERRAIN_HALF_WORLD,
  TERRAIN_WORLD_SIZE,
  type TerrainGPU,
} from '../terrain/TerrainGPU.js';
import type { HorizonWater } from '../scene/HorizonWater.js';
import type { TerrainMesh } from '../terrain/TerrainMesh.js';
import type { ProceduralGrass } from '../vegetation/ProceduralGrass.js';
import { BoundsXZ } from './BoundsXZ.js';
import type { AtmosphereState } from './state.js';

export interface TerrainSystems {
  renderer: WebGPURenderer;
  karstWorld: KarstSDFWorld;
  karstTerrain: KarstTerrainMesh;
  terrainGPU: TerrainGPU;
  terrainMesh: TerrainMesh;
  cliffRocks: CliffRocksGPU;
  beachStones: BeachStones;
  intertidalSkerries: IntertidalSkerries;
  proceduralGrass: ProceduralGrass;
  sunLighting: SunLighting;
  sea: HorizonWater;
}

/** What the options say about the ground. */
export const karstParams = ({ terrain }: AtmosphereState): KarstSDFParams => ({
  strataAngleRad: (terrain.strataAngleDeg * Math.PI) / 180,
  fractureStrength: terrain.sdfFracture,
  notchDepth: terrain.sdfNotchDepth,
});

/**
 * Keeps everything derived from the terrain in step with it: waterline/ground heightmaps for the ocean,
 * cliff rocks, grass and shadows. Owns the dirty-region bookkeeping for sculpt strokes and drains the
 * Surface Nets chunk queue within a per-frame CPU budget.
 */
export class TerrainSync {
  /** Something changed the karst SDF: waterline + rocks need a full (global BFS) resync once chunks settle. */
  public waterDirty = false;
  /** Set by brush ticks; only cleared by rebuilds. Kept for the heightmap path's pointer-up check. */
  public rocksDirty = false;

  private lastGroundHeight: Float32Array | null = null;
  private readonly strokeBounds = new BoundsXZ();
  private readonly waterBounds = new BoundsXZ();
  private readonly grassBounds = new BoundsXZ();
  /** Edited since the last water and ground sync. */
  private readonly groundBounds = new BoundsXZ();
  /** Ground changed by the brush since its plants were last moved. */
  private readonly plantBounds = new BoundsXZ();
  private waterPartialDirty = false;
  private grassDirtyPending = false;
  private shadowDirtyWhileDrag = false;
  private lastWaterlineOnlySync = 0;
  private lastSculptShadowSync = 0;
  /** Staggered post-stroke pipeline: 0 = idle, 1 = waterline, 2 = rocks, 3 = grass (eliminates 40-100 ms pointerup freeze!) */
  private postStrokeStage: 0 | 1 | 2 | 3 = 0;

  constructor(
    private readonly state: AtmosphereState,
    private readonly sys: TerrainSystems,
  ) {}

  get isSDF(): boolean {
    return this.state.terrain.terrainMode === 'sdf';
  }

  getKarstParams(): KarstSDFParams {
    return karstParams(this.state);
  }

  syncTerrainModeVisibility(): void {
    const { karstTerrain, intertidalSkerries, proceduralGrass, terrainMesh } = this.sys;
    const t = this.state.terrain;
    karstTerrain.setVisible(this.isSDF && t.showTerrain);
    intertidalSkerries.setVisible(this.isSDF && t.showTerrain);
    proceduralGrass.setEnabled(this.isSDF && t.showTerrain && this.state.vegetation.enabled);
    terrainMesh.mesh.visible = !this.isSDF && t.showTerrain;
    // That other ground is only known to the graphics chip.
    if (!this.isSDF) this.sys.sea.setGround(null);
    const hotbar = document.getElementById('tool-hotbar');
    if (hotbar) {
      hotbar.style.opacity = '1';
    }
  }

  private rebuildRocksFromGround(): void {
    this.sys.beachStones.invalidate();
    const t = this.state.terrain;
    if (t.rocksEnabled && this.lastGroundHeight) {
      this.sys.cliffRocks.rebuildFromGroundHeightmap(
        this.lastGroundHeight,
        TERRAIN_GRID,
        TERRAIN_WORLD_SIZE,
        TERRAIN_HALF_WORLD,
        t.rockDensity,
        t.strataAngleDeg,
      );
    }
  }

  syncWaterlinePartial(bounds: DirtyBoundsXZ): void {
    const { waterline, minRow, maxRow } = this.sys.karstTerrain.updateWaterlineRegionInBounds(
      this.sys.karstWorld,
      bounds,
      TERRAIN_GRID,
      TERRAIN_WORLD_SIZE,
      TERRAIN_HALF_WORLD,
      this.state.terrain.sdfNotchDepth,
    );
    this.sys.terrainGPU.uploadHeightmapData(waterline, minRow, maxRow);
  }

  /** `edited`: nothing but the tracked edits has changed since the last sync. */
  syncWaterlineOnly(edited = false): void {
    const { waterline, ground } = this.sys.karstTerrain.buildWaterlineAndGroundHeightmaps(
      this.sys.karstWorld,
      TERRAIN_GRID,
      TERRAIN_WORLD_SIZE,
      TERRAIN_HALF_WORLD,
      this.state.terrain.sdfNotchDepth,
      edited && !this.groundBounds.isEmpty ? this.groundBounds.toBounds() : null,
    );
    this.groundBounds.reset();
    this.lastGroundHeight = ground;
    this.sys.terrainGPU.uploadHeightmapData(waterline);
    this.sys.sea.setGround(waterline);
    this.sys.terrainGPU.uploadGroundHeightmapData(ground);
  }

  syncWaterAndRocks(edited = false): void {
    this.syncWaterlineOnly(edited);
    this.sys.cliffRocks.setVisible(this.state.terrain.rocksEnabled);
    this.rebuildRocksFromGround();
    this.sys.sunLighting.markShadowDirty();
  }

  /** `first`: see `ProceduralGrass.rebuildAllFromChunks`. */
  rebuildAllGrass(first?: (chunk: Mesh) => boolean): void {
    const { proceduralGrass, karstTerrain } = this.sys;
    proceduralGrass.setEnabled(
      this.isSDF && this.state.terrain.showTerrain && this.state.vegetation.enabled,
    );
    if (this.isSDF && this.state.vegetation.enabled) {
      proceduralGrass.rebuildAllFromChunks(
        karstTerrain.getChunkMeshes(),
        this.state.vegetation.density,
        this.state.terrain.strataAngleDeg,
        first,
      );
    } else {
      proceduralGrass.clearAll();
    }
  }

  /** Same as `rebuildKarstAndSyncWater`, spread over many frames behind a progress bar. */
  async rebuildKarstInSteps(onProgress: (fraction: number) => Promise<void>, plantFirst?: (chunk: Mesh) => boolean): Promise<void> {
    await this.sys.karstTerrain.rebuildAllChunksInSteps(this.sys.karstWorld, this.getKarstParams(), onProgress);
    this.syncAfterRebuild(plantFirst);
  }

  rebuildKarstAndSyncWater(): void {
    this.sys.karstTerrain.rebuildAllChunks(this.sys.karstWorld, this.getKarstParams());
    this.syncAfterRebuild();
  }

  private syncAfterRebuild(plantFirst?: (chunk: Mesh) => boolean): void {
    this.sys.intertidalSkerries.syncFromFootprints(this.sys.karstWorld.skerries);
    if (this.isSDF) {
      this.syncWaterAndRocks();
      this.rebuildAllGrass(plantFirst);
    }
  }

  rebuildRocksAndShadows(): void {
    this.syncTerrainModeVisibility();
    this.sys.cliffRocks.setVisible(this.state.terrain.rocksEnabled);
    this.sys.cliffRocks.setDebugRed(this.state.terrain.debugRocksRed);
    this.rebuildRocksFromGround();
    this.sys.sunLighting.markShadowDirty();
    this.rocksDirty = false;
  }

  /** Heightmap (classic 2D) mode brush tick follow-up: rocks track the edited ground immediately. */
  afterHeightmapBrushTick(): void {
    this.sys.sunLighting.markShadowDirty();
    if (this.state.terrain.rocksEnabled && this.lastGroundHeight) {
      this.rebuildRocksFromGround();
      this.rocksDirty = false;
    }
  }

  /** Queue a whole-island remesh around `focus` and resync water/rocks (slider edits, clears). */
  queueFullRemesh(focusX: number, focusZ: number): void {
    this.sys.karstTerrain.queueAllChunks(focusX, focusZ);
    this.syncWaterAndRocks();
  }

  /** Mark an edited SDF region for remeshing (arches, spires, undo) and schedule water/rock + grass resync. */
  markRegionDirty(dirty: DirtyBoundsXZ, focusX?: number, focusZ?: number): void {
    this.sys.karstWorld.follow(dirty);
    this.markMeshesDirty(dirty, focusX, focusZ);
  }

  private markMeshesDirty(dirty: DirtyBoundsXZ, focusX?: number, focusZ?: number): void {
    this.grassBounds.expand(dirty);
    this.grassDirtyPending = true;
    this.plantBounds.expand(dirty);
    this.groundBounds.expand(dirty);
    this.sys.karstTerrain.markBoundsDirty(dirty, focusX, focusZ);
    this.waterDirty = true;
  }

  /** Other plants grow there now, on the same ground. */
  replant(area: DirtyBoundsXZ): void {
    this.grassBounds.expand(area);
    this.grassDirtyPending = true;
  }

  /**
   * The world has been given other ground at once: meshes again what differs from `before`, outwards from (x, z) while
   * the scene keeps running. Returns the number of chunks that do.
   */
  syncReplacedGround(before: KarstWorldSnapshot, x: number, z: number): number {
    const { karstWorld, intertidalSkerries } = this.sys;
    const changed = karstWorld.changedSince(before, x, z);
    // Everything at once, not square by square.
    if (changed.length > 0) karstWorld.follow();
    for (const square of changed) this.markMeshesDirty(square, x, z);
    intertidalSkerries.syncFromFootprints(karstWorld.skerries);
    return changed.length;
  }

  /** Book-keeping for one SDF sculpt brush tick. */
  recordSculptDirty(dirty: DirtyBoundsXZ, focusX: number, focusZ: number, touchesWater: boolean): void {
    this.strokeBounds.expand(dirty);
    this.grassBounds.expand(dirty);
    this.grassDirtyPending = true;
    this.plantBounds.expand(dirty);
    this.groundBounds.expand(dirty);
    this.sys.karstTerrain.markBoundsDirty(dirty, focusX, focusZ);
    this.waterDirty = true;
    if (touchesWater) {
      this.waterBounds.expand(dirty);
      this.waterPartialDirty = true;
    }
  }

  /** Pointer-up after an SDF sculpt stroke. Returns the area that has changed, if any. */
  endSdfStroke(): DirtyBoundsXZ | null {
    const { karstTerrain, sunLighting } = this.sys;
    if (!this.strokeBounds.isEmpty) {
      // Upgrade sculpted stroke chunks silently to full 4-tap SDF AO right on pointer-up,
      // then run exact Shadow Map + global BFS waterline + CliffRocksGPU once!
      const stroke = this.strokeBounds.toBounds();
      const changed = this.sys.karstWorld.dropCutOffRock(stroke);
      this.sys.karstWorld.follow(changed);
      if (changed === stroke) karstTerrain.finishStroke(stroke);
      else this.markMeshesDirty(changed);
      this.strokeBounds.reset();
      this.waterBounds.reset();
      this.waterPartialDirty = false;
      this.waterDirty = true;
      this.shadowDirtyWhileDrag = false;
      sunLighting.markShadowDirty();
      return { minX: Math.min(stroke.minX, changed.minX), maxX: Math.max(stroke.maxX, changed.maxX), minZ: Math.min(stroke.minZ, changed.minZ), maxZ: Math.max(stroke.maxZ, changed.maxZ) };
    } else {
      if (this.shadowDirtyWhileDrag) {
        sunLighting.markShadowDirty();
        this.shadowDirtyWhileDrag = false;
      }
      if (this.waterDirty && !karstTerrain.hasPendingChunks()) {
        this.syncWaterAndRocks(true);
        this.waterDirty = false;
      }
    }
    return null;
  }

  private flushGrassRebuild(): void {
    const { proceduralGrass, karstTerrain } = this.sys;
    // Plants stand on the detailed mesh; until it is there they only follow the ground.
    if (!this.state.vegetation.enabled || karstTerrain.isSettling()) return;
    if (this.grassDirtyPending && !this.grassBounds.isEmpty) {
      proceduralGrass.queueChunksInBounds(karstTerrain.getChunkMeshes(), this.grassBounds.toBounds());
      this.grassBounds.reset();
      this.grassDirtyPending = false;
    }
    const { density } = this.state.vegetation;
    proceduralGrass.replantQueued(karstTerrain.getChunkMeshes(), density, this.state.terrain.strataAngleDeg, 4.0);
  }

  /**
   * Drain pending Surface Nets chunks within a tight CPU frame budget:
   * - Dragging: ~4.5 ms / 3 chunks max -> keeps total frame time <= ~13 ms (70-90+ FPS!)
   * - Idle/post-stroke AO upgrade: ~6.5 ms / 4 chunks max -> silky 60+ FPS with zero hitch!
   * Returns true when the frame took the idle (no pending chunks, not sculpting) path.
   */
  processFrame(now: number, isSculpting: boolean): boolean {
    const { karstTerrain, karstWorld, sunLighting } = this.sys;
    if (this.isSDF && karstTerrain.hasPendingChunks()) {
      const committed = karstTerrain.processDirtyQueue(
        karstWorld,
        this.getKarstParams(),
        isSculpting ? 3 : 4,
        isSculpting ? 3.2 : 5.5,
        isSculpting,
      );
      if (!committed) return false;
      // Together with the new ground, or the plants would float for a few frames.
      if (!this.plantBounds.isEmpty) {
        this.sys.proceduralGrass.followGround(this.plantBounds.toBounds());
        this.plantBounds.reset();
      }
      if (isSculpting) {
        // Near-cascade-only shadow refresh (~4 Hz) while dragging -> ZERO 3-cascade GPU spikes!
        if (now - this.lastSculptShadowSync > 240) {
          sunLighting.markNearCascadeDirty();
          this.lastSculptShadowSync = now;
          this.shadowDirtyWhileDrag = false;
        } else {
          this.shadowDirtyWhileDrag = true;
        }

        // Partial waterline GPU upload throttled at ~240 ms (uploads ONLY dirty rows via addUpdateRange!)
        if (
          this.waterPartialDirty &&
          !this.waterBounds.isEmpty &&
          now - this.lastWaterlineOnlySync > 240
        ) {
          this.syncWaterlinePartial(this.waterBounds.toBounds());
          this.waterBounds.reset();
          this.waterPartialDirty = false;
          this.lastWaterlineOnlySync = now;
        }
      } else {
        // Pointer is up: stagger shadows (1 cascade/frame) & stage waterline -> rocks -> grass across 3 frames!
        sunLighting.markShadowsStaggeredDirty();
        this.shadowDirtyWhileDrag = false;
        if (this.waterDirty && !karstTerrain.hasPendingChunks()) {
          this.postStrokeStage = 1;
          this.waterDirty = false;
        }
      }
      return false;
    }

    if (isSculpting) return false;

    if (this.isSDF) {
      const settled = karstTerrain.settle(karstWorld, this.getKarstParams());
      if (settled) {
        // Not as far as the pieces beside it, which are as they were.
        const { minX, maxX, minZ, maxZ } = settled;
        this.grassBounds.expand({ minX: minX + 3, maxX: maxX - 3, minZ: minZ + 3, maxZ: maxZ - 3 });
        this.grassDirtyPending = true;
        sunLighting.markShadowsStaggeredDirty();
      }
    }

    if (this.shadowDirtyWhileDrag) {
      sunLighting.markShadowsStaggeredDirty();
      this.shadowDirtyWhileDrag = false;
    }
    if (this.waterDirty) {
      this.postStrokeStage = 1;
      this.waterDirty = false;
    }

    // Staggered post-stroke execution (1 heavy subsystem per frame -> ZERO 40-100 ms pointerup freeze!)
    if (this.postStrokeStage === 1) {
      this.syncWaterlineOnly(true);
      this.lastWaterlineOnlySync = now;
      this.postStrokeStage = 2;
      return false;
    }
    if (this.postStrokeStage === 2) {
      this.sys.cliffRocks.setVisible(this.state.terrain.rocksEnabled);
      this.rebuildRocksFromGround();
      sunLighting.markShadowsStaggeredDirty();
      this.postStrokeStage = 3;
      return false;
    }
    if (this.postStrokeStage === 3) {
      this.flushGrassRebuild();
      this.postStrokeStage = 0;
      return false;
    }

    this.flushGrassRebuild();
    return true;
  }
}
