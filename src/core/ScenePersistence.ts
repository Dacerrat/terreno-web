import type { PerspectiveCamera } from 'three';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { KarstTerrainMesh } from '../sdf/KarstTerrainMesh.js';
import type { SceneControls } from './controls.js';
import {
  applySettings,
  autosaveStore,
  deserializeScene,
  downloadBlob,
  exportTerrainGLB,
  type LoadedScene,
  pickFile,
  pickSettings,
  serializeScene,
  timestampedName,
} from './sceneIO.js';
import { createInitialState, type AtmosphereState } from './state.js';
import { L } from './i18n.js';
import type { TerrainSync } from './TerrainSync.js';

/** Small transient message in the bottom-right corner, with an optional action button. */
export function showToast(text: string, action?: { label: string; run: () => void }, ms = 6000): void {
  let el = document.getElementById('toast');
  if (!el) {
    el = document.createElement('div');
    el.id = 'toast';
    el.setAttribute('role', 'status');
    document.body.appendChild(el);
  }
  el.replaceChildren(document.createTextNode(text));
  if (action) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = action.label;
    btn.addEventListener('click', () => {
      el?.classList.remove('visible');
      action.run();
    });
    el.appendChild(btn);
  }
  el.classList.add('visible');
  const stamp = String(Date.now());
  el.dataset.stamp = stamp;
  setTimeout(() => {
    if (el?.dataset.stamp === stamp) el.classList.remove('visible');
  }, ms);
}

/** Reads the last autosave (if any). Errors are swallowed: a bad autosave must never block startup. */
export async function loadAutosave(): Promise<LoadedScene | null> {
  try {
    const blob = await autosaveStore.load();
    return blob ? await deserializeScene(blob) : null;
  } catch (err) {
    console.warn('[TerrenoWeb] Autoguardado ignorado:', err);
    return null;
  }
}

export function importIntoWorld(world: KarstSDFWorld, scene: LoadedScene): void {
  world.importSnapshot({
    hmap: scene.hmap,
    deltaSDF: scene.deltaSDF,
    modifiers: scene.header.modifiers,
    skerries: scene.header.skerries,
  });
}

interface PersistenceDeps {
  state: AtmosphereState;
  camera: PerspectiveCamera;
  controls: SceneControls;
  karstWorld: KarstSDFWorld;
  karstTerrain: KarstTerrainMesh;
  sync: TerrainSync;
  isBusy: () => boolean;
  /** Re-applies everything derived from `state` (GUI, exposure, brush cursor...). */
  onSettingsApplied: () => void;
}

/**
 * Autosaves the scene to IndexedDB after edits, and adds the "Escena" GUI folder:
 * save/load .terreno files, export the terrain as .glb, start over. Also accepts dropped .terreno files.
 */
export class ScenePersistence {
  private savedKey = '';
  private pendingKey = '';
  private pendingSince = 0;
  private saving = false;

  constructor(private readonly d: PersistenceDeps) {
    this.savedKey = this.currentKey();
  }

  private currentKey(): string {
    return `${this.d.karstWorld.revision}|${JSON.stringify(pickSettings(this.d.state))}`;
  }

  private cameraView() {
    return { pos: this.d.camera.position, target: this.d.controls.orbit.target };
  }

  start(): void {
    setInterval(() => void this.autosaveTick(), 1000);
    this.buildGui();
    this.enableDrop();
  }

  private async autosaveTick(): Promise<void> {
    if (this.saving || this.d.isBusy()) return;
    const key = this.currentKey();
    if (key === this.savedKey) return;
    // Wait until edits have settled for ~1.5 s so long strokes don't trigger repeated saves.
    const now = performance.now();
    if (key !== this.pendingKey) {
      this.pendingKey = key;
      this.pendingSince = now;
      return;
    }
    if (now - this.pendingSince < 1500) return;
    this.saving = true;
    try {
      await autosaveStore.save(await serializeScene(this.d.karstWorld, this.d.state, this.cameraView()));
      this.savedKey = key;
    } catch (err) {
      console.warn('[TerrenoWeb] No se pudo autoguardar:', err);
    } finally {
      this.saving = false;
    }
  }

  applyLoadedScene(scene: LoadedScene): void {
    const { state, karstWorld, sync, camera, controls } = this.d;
    applySettings(state, scene.header.settings);
    this.d.onSettingsApplied();
    importIntoWorld(karstWorld, scene);
    sync.syncTerrainModeVisibility();
    sync.rebuildKarstAndSyncWater();
    const cam = scene.header.camera;
    if (cam) {
      camera.position.fromArray(cam.pos);
      controls.orbit.target.fromArray(cam.target);
      controls.syncFromCamera(controls.orbit.target.clone());
    }
  }

  /** Back to the default coastline and settings, and forget the autosave. */
  startOver(): void {
    const { state, karstWorld, sync } = this.d;
    applySettings(state, pickSettings(createInitialState()));
    this.d.onSettingsApplied();
    karstWorld.initCalaKarstPreset();
    sync.syncTerrainModeVisibility();
    sync.rebuildKarstAndSyncWater();
    void autosaveStore.clear().catch(() => undefined);
    this.savedKey = this.currentKey();
  }

  private async loadFile(file: File): Promise<void> {
    try {
      this.applyLoadedScene(await deserializeScene(file));
      this.savedKey = '';
      showToast(L(`Scene loaded: ${file.name}`, `Escena cargada: ${file.name}`));
    } catch (err) {
      showToast(err instanceof Error ? err.message : L('Could not load scene.', 'No se pudo cargar la escena.'));
    }
  }

  private buildGui(): void {
    const folder = this.d.controls.gui.addFolder('Escena (guardar / exportar)');
    const actions = {
      save: async () => {
        const blob = await serializeScene(this.d.karstWorld, this.d.state, this.cameraView());
        downloadBlob(blob, timestampedName('terreno'));
        showToast(L(`Scene saved (${(blob.size / 1024 / 1024).toFixed(1)} MB)`, `Escena guardada (${(blob.size / 1024 / 1024).toFixed(1)} MB)`));
      },
      load: async () => {
        const file = await pickFile('.terreno');
        if (file) await this.loadFile(file);
      },
      exportGlb: async () => {
        if (this.d.karstTerrain.hasPendingChunks()) {
          showToast(L('Wait for terrain rebuild to finish and try again.', 'Espera a que termine de reconstruirse el terreno y vuelve a probar.'));
          return;
        }
        try {
          const blob = await exportTerrainGLB(this.d.karstTerrain.getChunkMeshes());
          downloadBlob(blob, timestampedName('glb'));
          showToast(L(`Mesh exported (${(blob.size / 1024 / 1024).toFixed(1)} MB)`, `Malla exportada (${(blob.size / 1024 / 1024).toFixed(1)} MB)`));
        } catch (err) {
          showToast(err instanceof Error ? err.message : L('Could not export mesh.', 'No se pudo exportar la malla.'));
        }
      },
      startOver: () => {
        if (confirm(L('Reset to initial coastline? Unsaved changes will be lost.', '¿Volver a la costa inicial? Se perderán los cambios no guardados en archivo.'))) {
          this.startOver();
        }
      },
    };
    folder.add(actions, 'save').name('save');
    folder.add(actions, 'load').name('load');
    folder.add(actions, 'exportGlb').name('exportGlb');
    folder.add(actions, 'startOver').name('startOver');
    folder.close();
  }

  private enableDrop(): void {
    window.addEventListener('dragover', (e) => {
      if (e.dataTransfer?.types.includes('Files')) e.preventDefault();
    });
    window.addEventListener('drop', (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      e.preventDefault();
      if (file.name.endsWith('.terreno')) {
        void this.loadFile(file);
      } else {
        showToast(L('Drop a .terreno file to load a scene.', 'Arrastra un archivo .terreno para cargar una escena.'));
      }
    });
  }
}
