import { MOUSE, type PerspectiveCamera, Raycaster, Vector2, Vector3 } from 'three';
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { WebGPURenderer } from 'three/webgpu';
import type { SunLighting } from '../atmosphere/SunLighting.js';
import type { StoneArchManager } from '../rocks/StoneArchManager.js';
import {
  createArchModifierFromEndpoints,
  createSpireModifier,
  type DirtyBoundsXZ,
  evalLocalTectonicDip,
  evalLocalTectonicStrike,
  type KarstSDFWorld,
  type RaymarchHit,
} from '../sdf/KarstSDF.js';
import type { KarstTerrainMesh } from '../sdf/KarstTerrainMesh.js';
import type { TerrainGPU } from '../terrain/TerrainGPU.js';
import type { TerrainMesh } from '../terrain/TerrainMesh.js';
import type { AtmosphereState } from './state.js';
import type { TerrainSync } from './TerrainSync.js';

export interface SculptInteractionDeps {
  state: AtmosphereState;
  camera: PerspectiveCamera;
  renderer: WebGPURenderer;
  getOrbit: () => OrbitControls;
  karstWorld: KarstSDFWorld;
  karstTerrain: KarstTerrainMesh;
  terrainGPU: TerrainGPU;
  terrainMesh: TerrainMesh;
  stoneArches: StoneArchManager;
  sunLighting: SunLighting;
  sync: TerrainSync;
}

/**
 * Pointer handling for every terrain tool: CPU SDF picking, 2-click stone arches, spires (farallones),
 * 3D overhang brush and heightfield brushes, plus the classic heightmap-mode GPU picking path.
 */
export class SculptInteraction {
  /** Re-run the cursor pick on the next frame (camera moved, pointer moved, resize...). */
  public rayPickDirty = true;
  public isSculpting = false;

  private isDrawingArch = false;
  private archStartPoint: Vector3 | null = null;
  private archEndPoint: Vector3 | null = null;
  private archReadInFlight = false;
  private lastArchPreviewRead = 0;
  private rightDownX = 0;
  private rightDownY = 0;

  private readonly raycaster = new Raycaster();
  private readonly pointerNDC = new Vector2();
  private readonly karstHit: RaymarchHit = { hit: false, x: 0, y: 0, z: 0, nx: 0, ny: 1, nz: 0 };
  private readonly lastKarstPickPoint = new Vector3();
  private lastKarstPickHit = false;
  private karstFlattenTargetY = 0;
  private karstCarveUndercut = false;
  private karstSculptAccumDt = 0;
  private pointerInside = false;
  private captureStrokePending = false;
  private cursorPressedSmooth = 0.0;

  constructor(private readonly d: SculptInteractionDeps) {}

  private get isSDF(): boolean {
    return this.d.state.terrain.terrainMode === 'sdf';
  }

  cancelArchPlacement(): void {
    this.isDrawingArch = false;
    this.archStartPoint = null;
    this.archEndPoint = null;
    this.d.stoneArches.hidePreview();
  }

  resetSculptAccumulator(): void {
    this.karstSculptAccumDt = 0;
  }

  attach(): void {
    const domEl = this.d.renderer.domElement;
    domEl.addEventListener('contextmenu', (e) => e.preventDefault());
    window.addEventListener('keydown', (e: KeyboardEvent) => {
      if (e.key === 'Escape' && this.isDrawingArch) {
        this.cancelArchPlacement();
      }
    });
    // Fingers come through `touchControls.ts`, which knows whether they are looking around or sculpting.
    const mouse = (f: (e: PointerEvent) => void) => (e: PointerEvent): void => {
      if (e.pointerType !== 'touch') f(e);
    };
    domEl.addEventListener('pointermove', mouse((e) => this.aim(e.clientX, e.clientY, e.shiftKey)));
    domEl.addEventListener('pointerleave', mouse(() => this.leave()));
    domEl.addEventListener('pointerdown', mouse((e) => this.onPointerDown(e)));
    window.addEventListener('pointerup', mouse((e) => this.onPointerUp(e)));
  }

  /** Nothing is being pointed at any more. */
  leave(): void {
    this.pointerInside = false;
    this.rayPickDirty = true;
    this.d.karstTerrain.uPickActive.value = 0.0;
    this.isSculpting = false;
    this.captureStrokePending = false;
  }

  private updatePointerNDC(clientX: number, clientY: number): void {
    const rect = this.d.renderer.domElement.getBoundingClientRect();
    this.pointerNDC.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNDC.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  }

  /**
   * ~0.01 ms CPU SDF raymarch picker (replaces 250k-triangle Raycaster):
   * returns exact 3D hit point + surface normal on cliffs, overhangs, arches & y = 0 sea fallback!
   */
  private pickKarstSurface(): boolean {
    const { karstTerrain, karstWorld, state, camera } = this.d;
    if (!this.pointerInside) {
      this.lastKarstPickHit = false;
      karstTerrain.uPickActive.value = 0.0;
      return false;
    }
    this.raycaster.setFromCamera(this.pointerNDC, camera);
    const o = this.raycaster.ray.origin;
    const dir = this.raycaster.ray.direction;
    if (
      karstWorld.raymarchSurface(o.x, o.y, o.z, dir.x, dir.y, dir.z, state.terrain.sdfNotchDepth, this.karstHit)
    ) {
      this.lastKarstPickPoint.set(this.karstHit.x, this.karstHit.y, this.karstHit.z);
      this.lastKarstPickHit = true;
      karstTerrain.uPickPos.value.copy(this.lastKarstPickPoint);
      karstTerrain.uPickActive.value = 1.0;
      return true;
    }
    this.lastKarstPickHit = false;
    karstTerrain.uPickActive.value = 0.0;
    return false;
  }

  private async sampleArchEndpointAsync(isStart: boolean): Promise<void> {
    if (this.archReadInFlight) return;
    this.archReadInFlight = true;
    try {
      const { renderer, terrainGPU, camera, stoneArches, state } = this.d;
      this.raycaster.setFromCamera(this.pointerNDC, camera);
      terrainGPU.updateRayPick(renderer, this.raycaster.ray.origin, this.raycaster.ray.direction, true);
      const res = await terrainGPU.readLatestPickPoint(renderer);
      if (!res.hit) return;

      if (isStart) {
        if (this.isDrawingArch) {
          this.archStartPoint = res.point.clone();
          this.archEndPoint = res.point.clone();
        }
      } else if (this.isDrawingArch && this.archStartPoint) {
        this.archEndPoint = res.point.clone();
        stoneArches.updatePreview(this.archStartPoint, this.archEndPoint, state.terrain.archHeight);
      }
    } finally {
      this.archReadInFlight = false;
    }
  }

  /** Shows where the tool would work. `other`: the second thing it does (Shift). */
  aim(x: number, y: number, other = this.karstCarveUndercut): void {
    this.pointerInside = true;
    this.rayPickDirty = true;
    this.karstCarveUndercut = other;
    this.updatePointerNDC(x, y);

    if (this.isDrawingArch && this.archStartPoint) {
      if (this.isSDF) {
        if (this.pickKarstSurface()) {
          this.archEndPoint = this.lastKarstPickPoint.clone();
          this.d.stoneArches.updateDirectPreview(
            this.archStartPoint,
            this.archEndPoint,
            this.d.state.terrain.archHeight,
          );
        }
      } else {
        const now = performance.now();
        if (now - this.lastArchPreviewRead > 55) {
          this.lastArchPreviewRead = now;
          void this.sampleArchEndpointAsync(false);
        }
      }
    }
  }

  private onPointerDown(e: PointerEvent): void {
    const orbit = this.d.getOrbit();
    if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }

    // Track right-click position so a quick right-click cancels an in-progress 2-click arch (while dragging still orbits!)
    if (e.button === 2) {
      this.rightDownX = e.clientX;
      this.rightDownY = e.clientY;
      return;
    }

    if (e.button === 0 && e.altKey) {
      orbit.mouseButtons.LEFT = MOUSE.ROTATE;
      return;
    }
    orbit.mouseButtons.LEFT = null;

    if (e.button === 0) this.press(e.clientX, e.clientY, e.shiftKey);
  }

  /** Uses the tool: one that sculpts goes on until `release`. */
  press(x: number, y: number, other: boolean): void {
    this.pointerInside = true;
    this.rayPickDirty = true;
    this.karstCarveUndercut = other;
    this.updatePointerNDC(x, y);

    const tool = this.d.state.terrain.tool;
    if (this.isSDF) {
      const hit = this.pickKarstSurface();
      if (tool === 'formation') {
        if (hit) this.handleSdfFormationClick();
      } else if (tool === 'arch') {
        if (hit) this.handleSdfArchClick();
      } else if (tool === 'spire') {
        if (hit) this.placeSdfSpire();
      } else {
        this.isSculpting = true;
        // Tool 4 (Aplanar): Shift+Click snaps directly to flat sandy beach level (+0.65 m)!
        if (tool === 'flatten' && other) {
          this.karstFlattenTargetY = 0.65;
        } else {
          this.karstFlattenTargetY = hit ? this.lastKarstPickPoint.y : 2.0;
        }
      }
    } else if (tool === 'arch' || (tool === 'formation' && this.d.state.terrain.formationKind === 'arch')) {
      this.handleHeightmapArchClick();
    } else {
      this.isSculpting = true;
      this.captureStrokePending = true;
    }
  }

  private handleSdfFormationClick(): void {
    const { state, karstWorld, sync } = this.d;
    const kind = state.terrain.formationKind;
    const h = this.karstHit;
    if (kind === 'arch') {
      this.handleSdfArchClick();
    } else if (kind === 'spire') {
      this.placeSdfSpire();
    } else if (kind === 'blowhole') {
      const dirty = karstWorld.placeBlowholeFormation(h.x, h.z, state.terrain.radius);
      sync.markRegionDirty(dirty, h.x, h.z);
    } else if (kind === 'islet') {
      const dirty = karstWorld.placeIsletFormation(
        h.x,
        h.z,
        state.terrain.radius,
        (state.terrain.strataAngleDeg * Math.PI) / 180,
      );
      sync.markRegionDirty(dirty, h.x, h.z);
    } else if (kind === 'grotto') {
      const dirty = karstWorld.placeGrottoFormation(h.x, h.y, h.z, h.nx, h.ny, h.nz, state.terrain.radius);
      if (dirty) sync.markRegionDirty(dirty, h.x, h.z);
    }
  }

  private handleSdfArchClick(): void {
    const { state, karstWorld, sync } = this.d;
    if (!this.isDrawingArch) {
      // Click 1: anchor start point A and start showing live preview line
      this.isDrawingArch = true;
      this.archStartPoint = this.lastKarstPickPoint.clone();
      this.archEndPoint = this.lastKarstPickPoint.clone();
      return;
    }
    if (!this.archStartPoint) return;

    // Click 2: commit natural karst bridge connecting A <-> B!
    const startSnap = this.archStartPoint.clone();
    const endPt = this.lastKarstPickPoint.clone();
    this.cancelArchPlacement();
    if (startSnap.distanceTo(endPt) < 8.0) return;

    const mod = createArchModifierFromEndpoints(
      startSnap.x,
      startSnap.y,
      startSnap.z,
      endPt.x,
      endPt.y,
      endPt.z,
      state.terrain.archHeight,
      state.terrain.archThickness,
      state.terrain.archTunnelScale,
    );
    const dirty = karstWorld.addModifier(mod);
    sync.markRegionDirty(dirty, (startSnap.x + endPt.x) * 0.5, (startSnap.z + endPt.z) * 0.5);
  }

  private placeSdfSpire(): void {
    const { state, karstWorld, sync } = this.d;
    const h = this.karstHit;
    // Tool 6 (Farallón / Aguja): aligns coherently to local tectonic strike & dip with subtle per-click variation!
    const localStrike = evalLocalTectonicStrike(h.x, h.z, (state.terrain.strataAngleDeg * Math.PI) / 180);
    const localDip = evalLocalTectonicDip(h.x, h.z);
    const jitter = (Math.random() - 0.5) * 0.42;
    const userTiltRad = (state.terrain.spireTiltDeg * Math.PI) / 180;
    const coherentTilt = localDip * 0.55 + userTiltRad * 0.55 + (Math.random() - 0.5) * 0.14;
    const spire = createSpireModifier(
      h.x,
      h.y,
      h.z,
      localStrike - Math.PI * 0.5 + jitter,
      state.terrain.spireHeight * (0.92 + Math.random() * 0.16),
      state.terrain.spireWidth * (0.92 + Math.random() * 0.16),
      coherentTilt,
    );
    sync.markRegionDirty(karstWorld.addModifier(spire), h.x, h.z);
  }

  private handleHeightmapArchClick(): void {
    if (!this.isDrawingArch) {
      this.isDrawingArch = true;
      this.archStartPoint = null;
      this.archEndPoint = null;
      void this.sampleArchEndpointAsync(true);
      return;
    }
    if (!this.archStartPoint) return;

    const { renderer, terrainGPU, camera, stoneArches, sunLighting, state } = this.d;
    const startSnap = this.archStartPoint.clone();
    const endSnap = this.archEndPoint?.clone() ?? null;
    this.cancelArchPlacement();
    void (async () => {
      this.raycaster.setFromCamera(this.pointerNDC, camera);
      terrainGPU.updateRayPick(renderer, this.raycaster.ray.origin, this.raycaster.ray.direction, true);
      const finalPick = await terrainGPU.readLatestPickPoint(renderer);
      const endPt = finalPick.hit ? finalPick.point : endSnap;
      if (endPt) {
        const created = stoneArches.addArch(
          startSnap,
          endPt,
          state.terrain.archHeight,
          state.terrain.archThickness,
        );
        if (created) {
          sunLighting.markShadowDirty();
        }
      }
    })();
  }

  private onPointerUp(e: PointerEvent): void {
    // Quick right-click (< 6 px drag) cancels an active 2-click arch placement
    if (e.button === 2 && this.isDrawingArch) {
      const moved = Math.hypot(e.clientX - this.rightDownX, e.clientY - this.rightDownY);
      if (moved < 6) {
        this.cancelArchPlacement();
      }
      return;
    }
    if (e.button === 0) this.release();
  }

  release(): void {
    if (this.isSculpting) {
      this.isSculpting = false;
      this.captureStrokePending = false;
      if (this.isSDF) {
        this.karstSculptAccumDt = 0;
        this.d.sync.endSdfStroke();
      } else if (this.d.sync.rocksDirty) {
        this.d.sync.rebuildRocksAndShadows();
      }
    }
    this.d.getOrbit().mouseButtons.LEFT = null;
  }

  /** Smoothly animated "pressed" cursor ring. Call once per frame before rendering. */
  updateCursor(dtSec: number): void {
    const target = this.isSculpting || this.isDrawingArch ? 1.0 : 0.0;
    this.cursorPressedSmooth += (target - this.cursorPressedSmooth) * Math.min(1.0, dtSec * 18.0);
    this.d.karstTerrain.uCursorPressed.value = this.cursorPressedSmooth;
    this.d.terrainMesh.uCursorPressed.value = this.cursorPressedSmooth;
  }

  /** Cursor picking + one brush tick. Call once per frame after camera controls have updated. */
  update(dtSec: number): void {
    const { renderer, terrainGPU, camera } = this.d;
    let pickedThisFrame = false;
    if (this.rayPickDirty) {
      if (this.isSDF) {
        this.pickKarstSurface();
        pickedThisFrame = true;
      } else if (this.pointerInside) {
        this.raycaster.setFromCamera(this.pointerNDC, camera);
        terrainGPU.updateRayPick(renderer, this.raycaster.ray.origin, this.raycaster.ray.direction, true);
      } else {
        terrainGPU.updateRayPick(renderer, camera.position, this.raycaster.ray.direction, false);
      }
      this.rayPickDirty = false;
    }

    if (this.captureStrokePending) {
      terrainGPU.captureStrokeTarget(renderer);
      this.captureStrokePending = false;
    }

    if (!this.isSculpting) return;

    if (this.isSDF) {
      this.sdfBrushTick(dtSec, pickedThisFrame);
    } else {
      terrainGPU.applyBrush(renderer, this.d.state.terrain, dtSec);
      this.d.sync.afterHeightmapBrushTick();
      if (this.pointerInside) {
        this.raycaster.setFromCamera(this.pointerNDC, camera);
        terrainGPU.updateRayPick(renderer, this.raycaster.ray.origin, this.raycaster.ray.direction, true);
      }
    }
  }

  private sdfBrushTick(dtSec: number, alreadyPicked = false): void {
    const { state, karstWorld, karstTerrain, sync } = this.d;
    this.karstSculptAccumDt = Math.min(this.karstSculptAccumDt + dtSec, 0.085);
    // Apply next SDF brush tick ONLY once the current atomic chunk batch has committed
    // -> guarantees all adjacent chunks share the exact same SDF snapshot (ZERO chunk seams while dragging!)
    if (karstTerrain.hasPendingChunks()) return;
    if (!alreadyPicked && !this.pickKarstSurface()) return;
    if (!this.lastKarstPickHit) return;

    const stepDt = this.karstSculptAccumDt;
    this.karstSculptAccumDt = 0;
    const t = state.terrain.tool;
    const h = this.karstHit;
    const estPad = state.terrain.radius + 4.0;
    const minYBefore = karstWorld.sampleMinBaseHeightInBounds({
      minX: h.x - estPad,
      maxX: h.x + estPad,
      minZ: h.z - estPad,
      maxZ: h.z + estPad,
    });

    let dirty: DirtyBoundsXZ | null = null;
    if (t === 'overhang') {
      // GUI dropdown sets default push/carve mode; holding Shift flips it dynamically!
      const effectiveCarve =
        state.terrain.overhangMode === 'carve' ? !this.karstCarveUndercut : this.karstCarveUndercut;
      dirty = karstWorld.applyOverhangBrush3D(
        h.x,
        h.y,
        h.z,
        h.nx,
        h.ny,
        h.nz,
        state.terrain.radius,
        state.terrain.strength,
        stepDt,
        effectiveCarve,
        state.terrain.overhangVerticalScale,
        state.terrain.overhangDepth,
      );
    } else if (t === 'strata' || t === 'carve' || t === 'erode' || t === 'flatten' || t === 'smooth') {
      // Effortless Shift modifiers: 1+Shift carves, 2+Shift raises, 3+Shift flattens!
      const shift = this.karstCarveUndercut;
      const effectiveTool =
        t === 'strata' && shift ? 'carve' : t === 'carve' && shift ? 'strata' : t === 'smooth' && shift ? 'flatten' : t;
      dirty = karstWorld.applyBrushStroke(
        effectiveTool,
        h.x,
        h.z,
        state.terrain.radius,
        state.terrain.strength,
        stepDt,
        (state.terrain.strataAngleDeg * Math.PI) / 180,
        state.terrain.strataDip,
        this.karstFlattenTargetY,
        h.y,
        h.nx,
        h.ny,
        h.nz,
      );
    }
    if (!dirty) return;

    // Check min height BEFORE and AFTER stroke so carving high cliffs down to sea level ALWAYS updates water,
    // without wasting waterline rebuilds when sculpting caves/overhangs high up on a cliff!
    const minYAfter = karstWorld.sampleMinBaseHeightInBounds(dirty);
    const touchesWater =
      minYBefore < 6.0 ||
      minYAfter < 6.0 ||
      h.y < 6.5 ||
      (t === 'overhang' && h.y - state.terrain.radius * 0.85 < 6.0);
    sync.recordSculptDirty(dirty, this.lastKarstPickPoint.x, this.lastKarstPickPoint.z, touchesWater);
  }
}
