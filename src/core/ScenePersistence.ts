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
import type { AtmosphereState } from './state.js';
import { L } from './i18n.js';
import { hasLand, type MapId, rememberMap } from './maps.js';
import { tendSprings } from '../sculpt/springs.js';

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

/** Whatever it offered to do no longer applies. */
export function hideToast(): void {
  document.getElementById('toast')?.classList.remove('visible');
}

/** Reads a map's autosave (if any). Errors are swallowed: a bad autosave must never block startup. */
export async function loadAutosave(map: MapId): Promise<LoadedScene | null> {
  try {
    const blob = await autosaveStore.load(map);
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
    streams: scene.header.streams,
    springs: scene.header.springs,
  });
  if (scene.header.paint) {
    world.paint.unpack(scene.header.paint);
    world.planted();
  }
  // On real maps that is up to `prepareGround`, which knows how the ground was before.
  if (!hasLand(scene.header.map)) tendSprings(world, null);
  // The ground is meshed with the beds of its streams.
  world.paint.setStreams(world.streams, world.hmap);
}

interface PersistenceDeps {
  state: AtmosphereState;
  camera: PerspectiveCamera;
  controls: SceneControls;
  karstWorld: KarstSDFWorld;
  karstTerrain: KarstTerrainMesh;
  /** Opens a map with the ground and camera of `scene`, or as it comes. */
  openMap: (id: MapId, scene: LoadedScene | null) => Promise<void>;
  /** The open map without anything sculpted on it. */
  resetGround: () => Promise<unknown>;
  /** Every option as it comes, and the scene with them. */
  resetOptions: () => void;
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
    const settings = pickSettings(this.d.state);
    // While the day goes by on its own the sun never settles, and nothing would ever be saved.
    if (this.d.state.dayCycle.enabled) Object.assign(settings, { timeOfDay: 0, sunElevation: 0, sunAzimuth: 0 });
    return `${this.d.karstWorld.revision}|${JSON.stringify(settings)}`;
  }

  private cameraView() {
    return { pos: this.d.camera.position, target: this.d.controls.orbit.target };
  }

  start(): void {
    setInterval(() => void this.autosaveTick(), 1000);
    // A phone may close the page for good once one looks at something else.
    document.addEventListener('visibilitychange', () => {
      if (document.hidden && !this.d.isBusy()) void this.flush();
    });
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
    await this.save(key);
  }

  /** Saves pending edits at once. Call it before leaving a map. */
  async flush(): Promise<void> {
    const key = this.currentKey();
    if (!this.saving && key !== this.savedKey) await this.save(key);
  }

  private async save(key: string): Promise<void> {
    const map = this.d.karstWorld.mapId;
    this.saving = true;
    try {
      await autosaveStore.save(await serializeScene(this.d.karstWorld, this.d.state, this.cameraView()), map);
      rememberMap(map);
      this.savedKey = key;
    } catch (err) {
      console.warn('[TerrenoWeb] No se pudo autoguardar:', err);
    } finally {
      this.saving = false;
    }
  }

  async applyLoadedScene(scene: LoadedScene): Promise<void> {
    applySettings(this.d.state, scene.header.settings);
    this.d.onSettingsApplied();
    await this.d.openMap(scene.header.map ?? 'karst', scene);
  }

  /** The current map and the settings as they come, and forget its autosave. */
  async startOver(): Promise<void> {
    const { karstWorld, resetGround, resetOptions } = this.d;
    resetOptions();
    await resetGround();
    void autosaveStore.clear(karstWorld.mapId).catch(() => undefined);
    this.savedKey = this.currentKey();
  }

  private async loadFile(file: File): Promise<void> {
    try {
      await this.applyLoadedScene(await deserializeScene(file));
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
        if (this.d.karstTerrain.hasPendingChunks() || this.d.karstTerrain.isSettling()) {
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
        if (confirm(L('Put the map and every setting back as they came? Changes not saved to a file will be lost.', '¿Dejar el mapa y todos los ajustes como venían? Se perderá lo que no hayas guardado en un archivo.'))) {
          void this.startOver();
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
