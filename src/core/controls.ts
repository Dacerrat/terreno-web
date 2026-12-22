import { Euler, MOUSE, PerspectiveCamera, Vector3 } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { AtmosphereState, BrushTool, FormationKind, PresetName } from './state.js';
import {
  applyPresetToState,
  applyTimeOfDay,
  CAMERA_MODE_LABELS,
  FORMATION_KIND_LABELS,
  OVERHANG_MODE_LABELS,
  PRESET_NAMES,
  TONE_MAPPING_LABELS,
} from './state.js';

/** Minimal adapter compatible with ScenePersistence.ts (`gui.addFolder().add().name()`). */
export interface GuiFolderAdapter {
  add: (obj: Record<string, () => unknown>, key: string) => { name: (label: string) => void };
  close: () => void;
}
export interface GuiAdapter {
  addFolder: (title: string) => GuiFolderAdapter;
  hide: () => void;
  destroy: () => void;
}

export interface SceneControls {
  orbit: OrbitControls;
  gui: GuiAdapter;
  refreshGUI: () => void;
  update: (dtSec: number) => boolean;
  syncFromCamera: (lookTarget?: Vector3) => void;
  dispose: () => void;
}

export type WorldViewId = 'diablo' | 'silencio' | 'gulpiyuri' | 'bufones' | 'pradera';

export interface TerrainActions {
  onTerrainModeChange: () => void;
  onSDFRebuild: () => void;
  onPresetCala: () => void;
  onPresetFlat: () => void;
  onErodeBurst: () => void;
  onBrushSettingsChange: () => void;
  onRocksSettingsChange: () => void;
  onVegetationRebuild: () => void;
  onLiveArchChange: () => void;
  onUndoArch: () => void;
  onClearArches: () => void;
  onLiveSpireChange: () => void;
  onUndoSpire: () => void;
  onClearOverhangs: () => void;
  onJumpView: (view: WorldViewId) => void;
  onPerformanceChange: () => void;
}

type TabId = 'terrain' | 'formations' | 'atmo' | 'water' | 'optics' | 'system';

type MenuItem =
  | { kind: 'section'; title: string }
  | {
      kind: 'range';
      label: string;
      get: () => number;
      set: (v: number) => void;
      min: number;
      max: number;
      step: number;
      unit?: string;
      decimals?: number;
      onCommit?: () => void;
    }
  | {
      kind: 'toggle';
      label: string;
      get: () => boolean;
      set: (v: boolean) => void;
    }
  | {
      kind: 'select';
      label: string;
      options: Array<{ label: string; value: string | number }>;
      get: () => string | number;
      set: (v: string | number) => void;
    }
  | {
      kind: 'action';
      label: string;
      btn: string;
      run: () => void;
    };

const TOOL_ORDER: BrushTool[] = [
  'strata',
  'carve',
  'smooth',
  'flatten',
  'overhang',
  'formation',
];

const TAB_ORDER: TabId[] = ['terrain', 'formations', 'atmo', 'water', 'optics', 'system'];
const TAB_TITLES: Record<TabId, string> = {
  terrain: 'Terreno y Pincel',
  formations: 'Formaciones y Cuevas',
  atmo: 'Atmósfera y Sol',
  water: 'Opciones de Mar',
  optics: 'Cámara y Óptica',
  system: 'Vistas y Sistema',
};

function recordToOptions<T extends string | number>(rec: Record<string, T>): Array<{ label: string; value: T }> {
  return Object.entries(rec).map(([label, value]) => ({ label, value }));
}

export function createSceneControls(
  camera: PerspectiveCamera,
  domElement: HTMLElement,
  state: AtmosphereState,
  onCameraOrExposureChange: () => void,
  terrainActions: TerrainActions,
): SceneControls {
  const orbit = new OrbitControls(camera, domElement);
  orbit.enableDamping = false;
  orbit.minDistance = 14;
  orbit.maxDistance = 1550;
  orbit.minPolarAngle = 0.05;
  orbit.maxPolarAngle = Math.PI * 0.85;
  orbit.mouseButtons = {
    LEFT: null,
    MIDDLE: MOUSE.DOLLY,
    RIGHT: MOUSE.ROTATE,
  };
  orbit.target.set(8, 18, 8);
  orbit.update();

  // Free-fly WASD + Right-Mouse Look camera controller (default) with seamless switch to Orbit mode
  const flyEuler = new Euler(0, 0, 0, 'YXZ');
  const flyFwd = new Vector3();
  const flyRight = new Vector3();
  const flyMove = new Vector3();
  const pressedKeys = new Set<string>();
  let isRightLooking = false;
  let lastLookX = 0;
  let lastLookY = 0;
  let rightDragMoved = false;

  const syncFromCamera = (lookTarget?: Vector3): void => {
    if (lookTarget) {
      orbit.target.copy(lookTarget);
      camera.lookAt(lookTarget);
    }
    flyEuler.setFromQuaternion(camera.quaternion, 'YXZ');
    flyEuler.z = 0;
    orbit.enabled = state.cameraMode === 'orbit';
    if (orbit.enabled) {
      orbit.update();
    }
  };

  const syncOrbitTargetAhead = (): void => {
    camera.getWorldDirection(flyFwd);
    orbit.target.copy(camera.position).addScaledVector(flyFwd, 80.0);
  };

  const onCanvasPointerDown = (e: PointerEvent): void => {
    if (state.cameraMode !== 'wasd' || e.button !== 2) return;
    isRightLooking = true;
    rightDragMoved = false;
    lastLookX = e.clientX;
    lastLookY = e.clientY;
    flyEuler.setFromQuaternion(camera.quaternion, 'YXZ');
  };

  const onWindowPointerMove = (e: PointerEvent): void => {
    if (!isRightLooking || state.cameraMode !== 'wasd') return;
    const dx = e.clientX - lastLookX;
    const dy = e.clientY - lastLookY;
    lastLookX = e.clientX;
    lastLookY = e.clientY;
    if (Math.abs(dx) + Math.abs(dy) > 0) {
      rightDragMoved = true;
    }
    const sensitivity = 0.0034;
    flyEuler.y -= dx * sensitivity;
    flyEuler.x = Math.max(-1.42, Math.min(1.42, flyEuler.x - dy * sensitivity));
    flyEuler.z = 0;
    camera.quaternion.setFromEuler(flyEuler);
    syncOrbitTargetAhead();
  };

  const onWindowPointerUp = (e: PointerEvent): void => {
    if (e.button === 2) {
      isRightLooking = false;
    }
  };

  const onCanvasWheel = (e: WheelEvent): void => {
    if (state.cameraMode !== 'wasd') return;
    e.preventDefault();
    camera.getWorldDirection(flyFwd);
    const step = -Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY) * 0.14, 24.0);
    camera.position.addScaledVector(flyFwd, step);
    if (camera.position.y < 2.5) camera.position.y = 2.5;
    syncOrbitTargetAhead();
  };

  const onWindowBlur = (): void => {
    pressedKeys.clear();
    isRightLooking = false;
  };

  domElement.addEventListener('pointerdown', onCanvasPointerDown);
  domElement.addEventListener('wheel', onCanvasWheel, { passive: false });
  window.addEventListener('pointermove', onWindowPointerMove);
  window.addEventListener('pointerup', onWindowPointerUp);
  window.addEventListener('blur', onWindowBlur);

  const updateControls = (dtSec: number): boolean => {
    if (state.cameraMode === 'orbit') {
      orbit.enabled = true;
      orbit.update();
      return false;
    }
    orbit.enabled = false;
    if (pressedKeys.size === 0) {
      return rightDragMoved && isRightLooking;
    }

    camera.getWorldDirection(flyFwd);
    flyRight.crossVectors(flyFwd, camera.up).normalize();
    flyMove.set(0, 0, 0);

    if (pressedKeys.has('KeyW') || pressedKeys.has('ArrowUp')) flyMove.add(flyFwd);
    if (pressedKeys.has('KeyS') || pressedKeys.has('ArrowDown')) flyMove.sub(flyFwd);
    if (pressedKeys.has('KeyD') || pressedKeys.has('ArrowRight')) flyMove.add(flyRight);
    if (pressedKeys.has('KeyA') || pressedKeys.has('ArrowLeft')) flyMove.sub(flyRight);
    if (pressedKeys.has('KeyE') || pressedKeys.has('Space')) flyMove.y += 1.0;
    if (pressedKeys.has('KeyQ') || pressedKeys.has('KeyC')) flyMove.y -= 1.0;

    if (flyMove.lengthSq() > 1e-6) {
      flyMove.normalize();
      const boost = pressedKeys.has('ShiftLeft') || pressedKeys.has('ShiftRight') ? 2.1 : 1.0;
      camera.position.addScaledVector(flyMove, state.moveSpeed * boost * dtSec);
      if (camera.position.y < 2.5) camera.position.y = 2.5;
      syncOrbitTargetAhead();
      return true;
    }
    return false;
  };

  syncFromCamera();

  // ---- DOM Elements ----
  const toolButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#tool-hotbar .tool-btn'),
  );
  const formationSubbar = document.getElementById('formation-subbar');
  const formationButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#formation-subbar .sub-btn'),
  );
  const menuToggleBtn = document.getElementById('menu-toggle-btn') as HTMLButtonElement | null;
  const menuEl = document.getElementById('cam-menu');
  const menuTitleEl = document.getElementById('cam-menu-title');
  const menuPageEl = document.getElementById('cam-menu-page');
  const menuContentEl = document.getElementById('cam-menu-content');
  const tabButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#cam-menu-tabs .tab-btn'),
  );

  // Auto-hide menu in headless benchmark capture mode (?bench=...)
  const isBenchMode = window.location.search.includes('bench=');
  if (isBenchMode) {
    menuEl?.classList.add('hidden');
    menuToggleBtn?.classList.add('hidden');
  }

  const syncToolHotbar = (): void => {
    for (const btn of toolButtons) {
      btn.classList.toggle('active', btn.dataset.tool === state.terrain.tool);
    }
    if (formationSubbar) {
      formationSubbar.classList.toggle('hidden', state.terrain.tool !== 'formation');
    }
    for (const btn of formationButtons) {
      btn.classList.toggle('active', btn.dataset.formation === state.terrain.formationKind);
    }
  };

  // Dynamic external system actions registered via `gui.addFolder()` (e.g. ScenePersistence Save/Load/Export!)
  const extraSystemItems: MenuItem[] = [];

  const buildTabItems = (tab: TabId): MenuItem[] => {
    switch (tab) {
      case 'terrain':
        return [
          {
            kind: 'range',
            label: 'Radio pincel',
            min: 6,
            max: 140,
            step: 2,
            unit: 'm',
            get: () => state.terrain.radius,
            set: (v) => {
              state.terrain.radius = v;
              terrainActions.onBrushSettingsChange();
            },
          },
          {
            kind: 'range',
            label: 'Fuerza',
            min: 0.1,
            max: 2.0,
            step: 0.05,
            decimals: 2,
            get: () => state.terrain.strength,
            set: (v) => {
              state.terrain.strength = v;
            },
          },
          {
            kind: 'range',
            label: 'Ángulo estratos',
            min: 0,
            max: 180,
            step: 2,
            unit: '°',
            get: () => state.terrain.strataAngleDeg,
            set: (v) => {
              state.terrain.strataAngleDeg = v;
              terrainActions.onBrushSettingsChange();
              terrainActions.onRocksSettingsChange();
            },
          },
          {
            kind: 'range',
            label: 'Fractura roca 3D',
            min: 0,
            max: 1.8,
            step: 0.05,
            decimals: 2,
            get: () => state.terrain.sdfFracture,
            set: (v) => {
              state.terrain.sdfFracture = v;
            },
            onCommit: () => terrainActions.onSDFRebuild(),
          },
          {
            kind: 'range',
            label: 'Socavón oleaje',
            min: 0,
            max: 2.4,
            step: 0.1,
            decimals: 1,
            unit: 'm',
            get: () => state.terrain.sdfNotchDepth,
            set: (v) => {
              state.terrain.sdfNotchDepth = v;
            },
            onCommit: () => terrainActions.onSDFRebuild(),
          },
          {
            kind: 'toggle',
            label: 'Mostrar cursor 3D',
            get: () => state.terrain.showCursor,
            set: (v) => {
              state.terrain.showCursor = v;
              terrainActions.onBrushSettingsChange();
            },
          },
          { kind: 'section', title: 'Vegetación y Rocas' },
          {
            kind: 'toggle',
            label: 'Vegetación 3D',
            get: () => state.vegetation.enabled,
            set: (v) => {
              state.vegetation.enabled = v;
              terrainActions.onVegetationRebuild();
            },
          },
          {
            kind: 'range',
            label: 'Densidad vegetación',
            min: 0.2,
            max: 1.8,
            step: 0.05,
            decimals: 2,
            get: () => state.vegetation.density,
            set: (v) => {
              state.vegetation.density = v;
            },
            onCommit: () => terrainActions.onVegetationRebuild(),
          },
          {
            kind: 'range',
            label: 'Altura hierba',
            min: 0.5,
            max: 1.8,
            step: 0.05,
            decimals: 2,
            get: () => state.vegetation.heightScale,
            set: (v) => {
              state.vegetation.heightScale = v;
            },
          },
          {
            kind: 'range',
            label: 'Viento vegetación',
            min: 0,
            max: 2.2,
            step: 0.05,
            decimals: 2,
            get: () => state.vegetation.windStrength,
            set: (v) => {
              state.vegetation.windStrength = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Rocas 3D orilla',
            get: () => state.terrain.rocksEnabled,
            set: (v) => {
              state.terrain.rocksEnabled = v;
              terrainActions.onRocksSettingsChange();
            },
          },
          {
            kind: 'range',
            label: 'Densidad rocas',
            min: 0.15,
            max: 1.0,
            step: 0.05,
            decimals: 2,
            get: () => state.terrain.rockDensity,
            set: (v) => {
              state.terrain.rockDensity = v;
              terrainActions.onRocksSettingsChange();
            },
          },
          { kind: 'section', title: 'Presets de Mapa' },
          {
            kind: 'action',
            label: 'Costa Asturiana',
            btn: 'Cargar',
            run: () => terrainActions.onPresetCala(),
          },
          {
            kind: 'action',
            label: 'Plano desde cero',
            btn: 'Reset',
            run: () => terrainActions.onPresetFlat(),
          },
        ];

      case 'formations':
        return [
          {
            kind: 'select',
            label: 'Formación activa',
            options: recordToOptions(FORMATION_KIND_LABELS),
            get: () => state.terrain.formationKind,
            set: (v) => {
              state.terrain.formationKind = v as FormationKind;
              state.terrain.tool = 'formation';
              syncToolHotbar();
              terrainActions.onBrushSettingsChange();
            },
          },
          { kind: 'section', title: 'Arcos de Piedra' },
          {
            kind: 'range',
            label: 'Altura clave arco',
            min: 4,
            max: 46,
            step: 1,
            unit: 'm',
            get: () => state.terrain.archHeight,
            set: (v) => {
              state.terrain.archHeight = v;
              terrainActions.onLiveArchChange();
            },
          },
          {
            kind: 'range',
            label: 'Grosor arco',
            min: 0.55,
            max: 2.1,
            step: 0.05,
            decimals: 2,
            get: () => state.terrain.archThickness,
            set: (v) => {
              state.terrain.archThickness = v;
              terrainActions.onLiveArchChange();
            },
          },
          {
            kind: 'range',
            label: 'Abertura túnel',
            min: 0.45,
            max: 1.55,
            step: 0.05,
            decimals: 2,
            get: () => state.terrain.archTunnelScale,
            set: (v) => {
              state.terrain.archTunnelScale = v;
              terrainActions.onLiveArchChange();
            },
          },
          {
            kind: 'action',
            label: 'Último arco',
            btn: 'Deshacer',
            run: () => terrainActions.onUndoArch(),
          },
          {
            kind: 'action',
            label: 'Todos los arcos',
            btn: 'Borrar',
            run: () => terrainActions.onClearArches(),
          },
          { kind: 'section', title: 'Farallones Procedurales' },
          {
            kind: 'range',
            label: 'Altura farallón',
            min: 8,
            max: 64,
            step: 2,
            unit: 'm',
            get: () => state.terrain.spireHeight,
            set: (v) => {
              state.terrain.spireHeight = v;
              terrainActions.onLiveSpireChange();
            },
          },
          {
            kind: 'range',
            label: 'Ancho farallón',
            min: 4,
            max: 24,
            step: 0.5,
            decimals: 1,
            unit: 'm',
            get: () => state.terrain.spireWidth,
            set: (v) => {
              state.terrain.spireWidth = v;
              terrainActions.onLiveSpireChange();
            },
          },
          {
            kind: 'range',
            label: 'Inclinación',
            min: -35,
            max: 35,
            step: 2,
            unit: '°',
            get: () => state.terrain.spireTiltDeg,
            set: (v) => {
              state.terrain.spireTiltDeg = v;
              terrainActions.onLiveSpireChange();
            },
          },
          {
            kind: 'action',
            label: 'Último farallón',
            btn: 'Deshacer',
            run: () => terrainActions.onUndoSpire(),
          },
          { kind: 'section', title: 'Cuevas y Salientes 3D' },
          {
            kind: 'select',
            label: 'Modo 3D',
            options: recordToOptions(OVERHANG_MODE_LABELS),
            get: () => state.terrain.overhangMode,
            set: (v) => {
              state.terrain.overhangMode = v as 'push' | 'carve';
            },
          },
          {
            kind: 'range',
            label: 'Altura vertical',
            min: 0.25,
            max: 1.15,
            step: 0.05,
            decimals: 2,
            get: () => state.terrain.overhangVerticalScale,
            set: (v) => {
              state.terrain.overhangVerticalScale = v;
            },
          },
          {
            kind: 'range',
            label: 'Alcance empuje',
            min: 0.4,
            max: 2.2,
            step: 0.05,
            decimals: 2,
            get: () => state.terrain.overhangDepth,
            set: (v) => {
              state.terrain.overhangDepth = v;
            },
          },
          {
            kind: 'action',
            label: 'Cuevas y salientes',
            btn: 'Limpiar',
            run: () => terrainActions.onClearOverhangs(),
          },
        ];

      case 'atmo':
        return [
          {
            kind: 'select',
            label: 'Preset clima',
            options: PRESET_NAMES.map((p) => ({ label: p, value: p })),
            get: () => state.preset,
            set: (v) => {
              applyPresetToState(state, v as PresetName);
              onCameraOrExposureChange();
              renderActiveTab();
            },
          },
          {
            kind: 'select',
            label: 'Tone Mapping',
            options: recordToOptions(TONE_MAPPING_LABELS),
            get: () => state.toneMapping,
            set: (v) => {
              state.toneMapping = v as 'aces' | 'agx';
              onCameraOrExposureChange();
            },
          },
          {
            kind: 'range',
            label: 'Exposición',
            min: 0.4,
            max: 2.2,
            step: 0.04,
            decimals: 2,
            get: () => state.exposure,
            set: (v) => {
              state.exposure = v;
              onCameraOrExposureChange();
            },
          },
          {
            kind: 'range',
            label: 'Elevación solar',
            min: -4,
            max: 85,
            step: 1,
            unit: '°',
            get: () => state.sunElevation,
            set: (v) => {
              state.sunElevation = v;
            },
          },
          {
            kind: 'range',
            label: 'Azimut solar',
            min: 0,
            max: 360,
            step: 5,
            unit: '°',
            get: () => state.sunAzimuth,
            set: (v) => {
              state.sunAzimuth = v;
            },
          },
          {
            kind: 'range',
            label: 'Cobertura nubes',
            min: 0,
            max: 1,
            step: 0.04,
            decimals: 2,
            get: () => state.cloudCoverage,
            set: (v) => {
              state.cloudCoverage = v;
            },
          },
          {
            kind: 'range',
            label: 'Viento nubes',
            min: 0,
            max: 3,
            step: 0.1,
            decimals: 1,
            get: () => state.cloudWindSpeed,
            set: (v) => {
              state.cloudWindSpeed = v;
            },
          },
          {
            kind: 'range',
            label: 'Niebla marina',
            min: 0,
            max: 1,
            step: 0.04,
            decimals: 2,
            get: () => state.seaMist,
            set: (v) => {
              state.seaMist = v;
            },
          },
          {
            kind: 'range',
            label: 'Altura niebla',
            min: 4,
            max: 60,
            step: 2,
            unit: 'm',
            get: () => state.seaMistHeight,
            set: (v) => {
              state.seaMistHeight = v;
            },
          },
          {
            kind: 'range',
            label: 'Calima lejana',
            min: 0.15,
            max: 3.5,
            step: 0.1,
            decimals: 2,
            get: () => state.haze,
            set: (v) => {
              state.haze = v;
            },
          },
          { kind: 'section', title: 'Ciclo Día / Noche y Lente' },
          {
            kind: 'toggle',
            label: 'Ciclo día activo',
            get: () => state.dayCycle.enabled,
            set: (v) => {
              state.dayCycle.enabled = v;
            },
          },
          {
            kind: 'range',
            label: 'Hora solar',
            min: 0,
            max: 24,
            step: 0.25,
            decimals: 1,
            unit: 'h',
            get: () => state.dayCycle.timeOfDay,
            set: (v) => {
              state.dayCycle.timeOfDay = v;
              applyTimeOfDay(state);
              renderActiveTab();
            },
          },
          {
            kind: 'range',
            label: 'FOV lente',
            min: 24,
            max: 75,
            step: 1,
            unit: '°',
            get: () => state.fov,
            set: (v) => {
              state.fov = v;
              onCameraOrExposureChange();
            },
          },
        ];

      case 'water':
        return [
          {
            kind: 'toggle',
            label: 'Olas FFT (GPU)',
            get: () => state.water.fftEnabled,
            set: (v) => {
              state.water.fftEnabled = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Reflejo planar',
            get: () => state.water.planarReflections,
            set: (v) => {
              state.water.planarReflections = v;
            },
          },
          {
            kind: 'range',
            label: 'Altura oleaje',
            min: 0.3,
            max: 1.8,
            step: 0.05,
            decimals: 2,
            get: () => state.water.waveHeight,
            set: (v) => {
              state.water.waveHeight = v;
            },
          },
          {
            kind: 'range',
            label: 'Afilado crestas',
            min: 0.25,
            max: 1.8,
            step: 0.05,
            decimals: 2,
            get: () => state.water.choppiness,
            set: (v) => {
              state.water.choppiness = v;
            },
          },
          {
            kind: 'range',
            label: 'Dirección oleaje',
            min: 0,
            max: 360,
            step: 5,
            unit: '°',
            get: () => state.water.windAngleDeg,
            set: (v) => {
              state.water.windAngleDeg = v;
            },
          },
          {
            kind: 'range',
            label: 'Intensidad espuma',
            min: 0.3,
            max: 1.6,
            step: 0.05,
            decimals: 2,
            get: () => state.water.foamIntensity,
            set: (v) => {
              state.water.foamIntensity = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Salpicaduras rocas',
            get: () => state.water.spray,
            set: (v) => {
              state.water.spray = v;
            },
          },
        ];

      case 'optics':
        return [
          {
            kind: 'toggle',
            label: 'Postproceso activo',
            get: () => state.postfx.enabled,
            set: (v) => {
              state.postfx.enabled = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Oclusión GTAO',
            get: () => state.postfx.ao,
            set: (v) => {
              state.postfx.ao = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Antialiasing SMAA',
            get: () => state.postfx.smaa,
            set: (v) => {
              state.postfx.smaa = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Bloom HDR',
            get: () => state.postfx.bloom,
            set: (v) => {
              state.postfx.bloom = v;
            },
          },
          {
            kind: 'range',
            label: 'Intensidad bloom',
            min: 0,
            max: 0.6,
            step: 0.02,
            decimals: 2,
            get: () => state.postfx.bloomStrength,
            set: (v) => {
              state.postfx.bloomStrength = v;
            },
          },
          {
            kind: 'range',
            label: 'Saturación',
            min: 0.5,
            max: 1.3,
            step: 0.02,
            decimals: 2,
            get: () => state.postfx.saturation,
            set: (v) => {
              state.postfx.saturation = v;
            },
          },
          { kind: 'section', title: 'Óptica y Sensor Fotográfico' },
          {
            kind: 'toggle',
            label: 'Contraste AgX Punchy',
            get: () => state.postfx.agxPunchy,
            set: (v) => {
              state.postfx.agxPunchy = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Auto-exposición cuevas',
            get: () => state.postfx.autoExposure,
            set: (v) => {
              state.postfx.autoExposure = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Halation físico',
            get: () => state.postfx.halation,
            set: (v) => {
              state.postfx.halation = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Velo solar (glare)',
            get: () => state.postfx.veilingGlare,
            set: (v) => {
              state.postfx.veilingGlare = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Viñeteo óptico cos⁴',
            get: () => state.postfx.vignette,
            set: (v) => {
              state.postfx.vignette = v;
            },
          },
          {
            kind: 'range',
            label: 'Intensidad viñeteo',
            min: 0,
            max: 1,
            step: 0.04,
            decimals: 2,
            get: () => state.postfx.vignetteStrength,
            set: (v) => {
              state.postfx.vignetteStrength = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Nitidez RCAS',
            get: () => state.postfx.sharpen,
            set: (v) => {
              state.postfx.sharpen = v;
            },
          },
          {
            kind: 'range',
            label: 'Fuerza nitidez',
            min: 0,
            max: 0.6,
            step: 0.02,
            decimals: 2,
            get: () => state.postfx.sharpenStrength,
            set: (v) => {
              state.postfx.sharpenStrength = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Distorsión de barril',
            get: () => state.postfx.lensDistortion,
            set: (v) => {
              state.postfx.lensDistortion = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Aberración cromática',
            get: () => state.postfx.chromaticAberration,
            set: (v) => {
              state.postfx.chromaticAberration = v;
            },
          },
          {
            kind: 'toggle',
            label: 'Grano sensor + dither',
            get: () => state.postfx.sensorGrain,
            set: (v) => {
              state.postfx.sensorGrain = v;
            },
          },
          {
            kind: 'range',
            label: 'Intensidad grano',
            min: 0,
            max: 0.04,
            step: 0.002,
            decimals: 3,
            get: () => state.postfx.grainStrength,
            set: (v) => {
              state.postfx.grainStrength = v;
            },
          },
        ];

      case 'system':
        return [
          { kind: 'section', title: 'Vistas del Mundo' },
          { kind: 'action', label: 'Puente del Diablo', btn: 'Ir', run: () => terrainActions.onJumpView('diablo') },
          { kind: 'action', label: 'Playa del Silencio', btn: 'Ir', run: () => terrainActions.onJumpView('silencio') },
          { kind: 'action', label: 'Poza de Gulpiyuri', btn: 'Ir', run: () => terrainActions.onJumpView('gulpiyuri') },
          { kind: 'action', label: 'Bufones de Pría', btn: 'Ir', run: () => terrainActions.onJumpView('bufones') },
          { kind: 'action', label: 'Costa de Llanes', btn: 'Ir', run: () => terrainActions.onJumpView('pradera') },
          { kind: 'section', title: 'Cámara y Rendimiento' },
          {
            kind: 'select',
            label: 'Modo cámara',
            options: recordToOptions(CAMERA_MODE_LABELS),
            get: () => state.cameraMode,
            set: (v) => {
              state.cameraMode = v as 'wasd' | 'orbit';
              pressedKeys.clear();
              syncFromCamera();
              const hint = document.getElementById('controls-hint');
              if (hint) {
                hint.textContent =
                  state.cameraMode === 'wasd'
                    ? 'WASD + Q/E: Mover cámara · Clic der: Mirar · Clic izq: Esculpir / Formaciones · Shift: Invertir / Nivel playa'
                    : 'Clic izq: Esculpir / Formaciones · Shift: Invertir · Clic der: Orbitar · Rueda: Zoom';
              }
            },
          },
          {
            kind: 'range',
            label: 'Velocidad WASD',
            min: 20,
            max: 260,
            step: 10,
            get: () => state.moveSpeed,
            set: (v) => {
              state.moveSpeed = v;
            },
          },
          {
            kind: 'select',
            label: 'Escala DPR',
            options: [
              { label: '1.0 (Máx FPS)', value: 1.0 },
              { label: '1.5 (Equilibrado)', value: 1.5 },
              { label: '2.0 (Nativo)', value: 2.0 },
            ],
            get: () => state.performance.maxPixelRatio,
            set: (v) => {
              state.performance.maxPixelRatio = Number(v);
              terrainActions.onPerformanceChange();
            },
          },
          {
            kind: 'select',
            label: 'Resolución render',
            options: [
              { label: 'Auto (< 60 FPS)', value: 'auto' },
              { label: '100 %', value: 1 },
              { label: '85 %', value: 0.85 },
              { label: '70 %', value: 0.7 },
              { label: '50 %', value: 0.5 },
            ],
            get: () => state.performance.renderScale,
            set: (v) => {
              state.performance.renderScale = v === 'auto' ? 'auto' : Number(v);
              terrainActions.onPerformanceChange();
            },
          },
          {
            kind: 'toggle',
            label: 'Sombras CSM',
            get: () => state.performance.shadowsEnabled,
            set: (v) => {
              state.performance.shadowsEnabled = v;
              terrainActions.onPerformanceChange();
            },
          },
          ...(extraSystemItems.length > 0 ? [{ kind: 'section' as const, title: 'Escena (Archivo)' }, ...extraSystemItems] : []),
        ];
    }
  };

  let activeTab: TabId = 'terrain';

  const renderActiveTab = (): void => {
    if (!menuContentEl) return;
    if (menuTitleEl) menuTitleEl.textContent = TAB_TITLES[activeTab];
    if (menuPageEl) menuPageEl.textContent = `${TAB_ORDER.indexOf(activeTab) + 1} / ${TAB_ORDER.length}`;

    menuContentEl.innerHTML = '';
    const items = buildTabItems(activeTab);

    items.forEach((item, idx) => {
      if (item.kind === 'section') {
        const sec = document.createElement('div');
        sec.className = 'lcd-section';
        sec.textContent = item.title;
        menuContentEl.appendChild(sec);
        return;
      }

      const row = document.createElement('div');
      row.className = 'lcd-row' + (idx === 0 ? ' selected' : '');

      const label = document.createElement('span');
      label.className = 'lcd-label';
      label.textContent = item.label;
      row.appendChild(label);

      if (item.kind === 'toggle') {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'cam-btn';
        btn.style.padding = '2px 11px';
        btn.style.fontSize = '11.5px';
        const sync = () => {
          const on = item.get();
          btn.textContent = on ? 'ON' : 'OFF';
          btn.classList.toggle('active', on);
        };
        sync();
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          item.set(!item.get());
          sync();
          btn.blur();
        });
        row.appendChild(btn);
      } else if (item.kind === 'range') {
        const wrap = document.createElement('div');
        wrap.className = 'seg-wrap';

        const btnPrev = document.createElement('button');
        btnPrev.type = 'button';
        btnPrev.className = 'seg-arrow';
        btnPrev.textContent = '◀';

        const bar = document.createElement('div');
        bar.className = 'seg-bar';

        const btnNext = document.createElement('button');
        btnNext.type = 'button';
        btnNext.className = 'seg-arrow';
        btnNext.textContent = '▶';

        const valSpan = document.createElement('span');
        valSpan.className = 'seg-val';

        const cells: HTMLSpanElement[] = [];
        for (let i = 0; i < 8; i++) {
          const c = document.createElement('span');
          c.className = 'seg-cell';
          bar.appendChild(c);
          cells.push(c);
        }

        const draw = () => {
          const cur = item.get();
          const pct = Math.max(0, Math.min(1, (cur - item.min) / Math.max(item.max - item.min, 1e-6)));
          const lit = Math.round(pct * 8);
          for (let i = 0; i < 8; i++) cells[i].classList.toggle('on', i < lit);
          const dec = item.decimals ?? 0;
          valSpan.textContent = (dec > 0 ? cur.toFixed(dec) : String(Math.round(cur))) + (item.unit ?? '');
        };
        draw();

        const snapVal = (raw: number): number => {
          const clamped = Math.max(item.min, Math.min(item.max, raw));
          return Math.round(clamped / item.step) * item.step;
        };

        btnPrev.addEventListener('click', (e) => {
          e.stopPropagation();
          item.set(snapVal(item.get() - item.step));
          item.onCommit?.();
          draw();
          btnPrev.blur();
        });
        btnNext.addEventListener('click', (e) => {
          e.stopPropagation();
          item.set(snapVal(item.get() + item.step));
          item.onCommit?.();
          draw();
          btnNext.blur();
        });

        const setFromPointer = (ev: PointerEvent) => {
          const rect = bar.getBoundingClientRect();
          const p = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
          item.set(snapVal(item.min + p * (item.max - item.min)));
          draw();
        };
        bar.addEventListener('pointerdown', (ev) => {
          ev.stopPropagation();
          setFromPointer(ev);
          const onMove = (m: PointerEvent) => setFromPointer(m);
          const onUp = () => {
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
            item.onCommit?.();
          };
          window.addEventListener('pointermove', onMove);
          window.addEventListener('pointerup', onUp);
        });

        wrap.appendChild(btnPrev);
        wrap.appendChild(bar);
        wrap.appendChild(btnNext);
        wrap.appendChild(valSpan);
        row.appendChild(wrap);
      } else if (item.kind === 'select') {
        const sel = document.createElement('select');
        sel.className = 'lcd-select';
        const curVal = String(item.get());
        for (const opt of item.options) {
          const o = document.createElement('option');
          o.value = String(opt.value);
          o.textContent = opt.label;
          if (o.value === curVal) o.selected = true;
          sel.appendChild(o);
        }
        sel.addEventListener('click', (e) => e.stopPropagation());
        sel.addEventListener('change', () => {
          const match = item.options.find((o) => String(o.value) === sel.value);
          if (match) item.set(match.value);
          sel.blur();
        });
        row.appendChild(sel);
      } else if (item.kind === 'action') {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'cam-btn';
        btn.style.padding = '3px 11px';
        btn.style.fontSize = '11.5px';
        btn.textContent = item.btn;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          item.run();
          btn.blur();
        });
        row.appendChild(btn);
      }

      row.addEventListener('click', () => {
        menuContentEl.querySelectorAll('.lcd-row').forEach((r) => r.classList.remove('selected'));
        row.classList.add('selected');
      });

      menuContentEl.appendChild(row);
    });
  };

  for (const btn of tabButtons) {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab as TabId | undefined;
      if (!tab) return;
      activeTab = tab;
      for (const b of tabButtons) b.classList.toggle('tab-active', b === btn);
      renderActiveTab();
      btn.blur();
    });
  }

  menuToggleBtn?.addEventListener('click', () => {
    if (!menuEl || !menuToggleBtn) return;
    const hidden = menuEl.classList.toggle('hidden');
    menuToggleBtn.textContent = hidden ? '▸ MENU' : '■ MENU';
    menuToggleBtn.classList.toggle('active', !hidden);
    menuToggleBtn.setAttribute('aria-expanded', String(!hidden));
    menuToggleBtn.blur();
  });

  const refreshGUI = (): void => {
    syncToolHotbar();
    renderActiveTab();
  };

  const selectTool = (tool: BrushTool): void => {
    state.terrain.tool = tool;
    terrainActions.onBrushSettingsChange();
    syncToolHotbar();
  };

  for (const btn of toolButtons) {
    btn.addEventListener('click', () => {
      const tool = btn.dataset.tool as BrushTool | undefined;
      if (tool && TOOL_ORDER.includes(tool)) {
        selectTool(tool);
      }
      btn.blur();
    });
  }
  for (const btn of formationButtons) {
    btn.addEventListener('click', () => {
      const kind = btn.dataset.formation as FormationKind | undefined;
      if (kind) {
        state.terrain.formationKind = kind;
        state.terrain.tool = 'formation';
        terrainActions.onBrushSettingsChange();
        syncToolHotbar();
        if (activeTab === 'formations') renderActiveTab();
      }
      btn.blur();
    });
  }

  const guiAdapter: GuiAdapter = {
    addFolder: () => ({
      add: (obj, key) => ({
        name: (rawLabel: string) => {
          const clean = rawLabel.replace(/^[^\p{L}\p{N}]+/u, '').trim();
          extraSystemItems.push({
            kind: 'action',
            label: clean,
            btn: 'Abrir',
            run: () => {
              obj[key]?.();
            },
          });
          if (activeTab === 'system') renderActiveTab();
        },
      }),
      close: () => {},
    }),
    hide: () => {
      menuEl?.classList.add('hidden');
      menuToggleBtn?.classList.add('hidden');
    },
    destroy: () => {
      menuEl?.classList.add('hidden');
    },
  };

  syncToolHotbar();
  renderActiveTab();

  // Keyboard shortcuts: WASD movement + Digit1..6 (silent hotkeys) + brush radius '[' / ']'
  const MOVE_CODES = new Set([
    'KeyW',
    'KeyA',
    'KeyS',
    'KeyD',
    'KeyQ',
    'KeyE',
    'KeyC',
    'Space',
    'ArrowUp',
    'ArrowDown',
    'ArrowLeft',
    'ArrowRight',
    'ShiftLeft',
    'ShiftRight',
  ]);

  const onKeyDown = (e: KeyboardEvent): void => {
    if (
      (e.target instanceof HTMLInputElement &&
        e.target.type !== 'checkbox' &&
        e.target.type !== 'range') ||
      e.target instanceof HTMLTextAreaElement ||
      e.target instanceof HTMLSelectElement
    ) {
      return;
    }

    if (state.cameraMode === 'wasd' && MOVE_CODES.has(e.code)) {
      pressedKeys.add(e.code);
      if (e.code === 'Space' || e.code.startsWith('Arrow')) {
        e.preventDefault();
      }
      return;
    }

    let toolIdx = -1;
    if (e.code.startsWith('Digit') || e.code.startsWith('Numpad')) {
      const n = Number(e.code.slice(-1));
      if (n >= 1 && n <= TOOL_ORDER.length) {
        toolIdx = n - 1;
      }
    } else if (e.key >= '1' && e.key <= String(TOOL_ORDER.length)) {
      toolIdx = Number(e.key) - 1;
    }

    if (toolIdx >= 0) {
      e.preventDefault();
      if (document.activeElement instanceof HTMLElement) {
        document.activeElement.blur();
      }
      selectTool(TOOL_ORDER[toolIdx]);
    } else if (e.key === '[' || e.code === 'BracketLeft') {
      e.preventDefault();
      state.terrain.radius = Math.max(6, state.terrain.radius - 4);
      terrainActions.onBrushSettingsChange();
      if (activeTab === 'terrain') renderActiveTab();
    } else if (e.key === ']' || e.code === 'BracketRight') {
      e.preventDefault();
      state.terrain.radius = Math.min(140, state.terrain.radius + 4);
      terrainActions.onBrushSettingsChange();
      if (activeTab === 'terrain') renderActiveTab();
    }
  };

  const onKeyUp = (e: KeyboardEvent): void => {
    pressedKeys.delete(e.code);
  };

  window.addEventListener('keydown', onKeyDown, true);
  window.addEventListener('keyup', onKeyUp, true);

  return {
    orbit,
    gui: guiAdapter,
    refreshGUI,
    update: updateControls,
    syncFromCamera,
    dispose: () => {
      domElement.removeEventListener('pointerdown', onCanvasPointerDown);
      domElement.removeEventListener('wheel', onCanvasWheel);
      window.removeEventListener('pointermove', onWindowPointerMove);
      window.removeEventListener('pointerup', onWindowPointerUp);
      window.removeEventListener('blur', onWindowBlur);
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('keyup', onKeyUp, true);
      orbit.dispose();
    },
  };
}
