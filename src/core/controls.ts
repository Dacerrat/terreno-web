import GUI from 'lil-gui';
import { Euler, MOUSE, PerspectiveCamera, Vector3 } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { AtmosphereState, BrushTool, PresetName } from './state.js';
import {
  applyPresetToState,
  applyTimeOfDay,
  BRUSH_TOOL_LABELS,
  CAMERA_MODE_LABELS,
  OVERHANG_MODE_LABELS,
  PRESET_NAMES,
  TERRAIN_MODE_LABELS,
  TONE_MAPPING_LABELS,
} from './state.js';

export interface SceneControls {
  orbit: OrbitControls;
  gui: GUI;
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

const TOOL_ORDER: BrushTool[] = [
  'strata',
  'carve',
  'smooth',
  'erode',
  'arch',
  'spire',
  'overhang',
];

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

  const toolButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#tool-hotbar .tool-btn'),
  );

  const syncToolHotbar = (): void => {
    for (const btn of toolButtons) {
      btn.classList.toggle('active', btn.dataset.tool === state.terrain.tool);
    }
  };

  const gui = new GUI({ title: 'TerrenoWeb — Editor', width: 300 });

  // 0. Motor SDF 3D Kárstico (Surface Nets en CPU por chunks)
  const sdfFolder = gui.addFolder('Geología SDF 3D');
  sdfFolder
    .add(state.terrain, 'terrainMode', TERRAIN_MODE_LABELS)
    .name('Modo terreno')
    .onChange(() => terrainActions.onTerrainModeChange());
  sdfFolder
    .add(state.terrain, 'sdfFracture', 0.0, 1.8, 0.05)
    .name('Fractura Voronoi 3D')
    .onFinishChange(() => terrainActions.onSDFRebuild());
  sdfFolder
    .add(state.terrain, 'sdfNotchDepth', 0.0, 2.4, 0.1)
    .name('Socavón oleaje (m)')
    .onFinishChange(() => terrainActions.onSDFRebuild());

  // 1. Terreno & Pincel (Heightmap 2D)
  const terrainFolder = gui.addFolder('Terreno & Pincel');
  terrainFolder
    .add(state.terrain, 'tool', BRUSH_TOOL_LABELS)
    .name('Herramienta')
    .onChange(() => {
      syncToolHotbar();
      terrainActions.onBrushSettingsChange();
    });
  terrainFolder
    .add(state.terrain, 'radius', 6, 140, 1)
    .name('Radio (m)')
    .onChange(() => terrainActions.onBrushSettingsChange());
  terrainFolder.add(state.terrain, 'strength', 0.1, 2.0, 0.05).name('Fuerza');
  terrainFolder
    .add(state.terrain, 'strataAngleDeg', 0, 180, 1)
    .name('Ángulo estratos (°)')
    .onChange(() => {
      terrainActions.onBrushSettingsChange();
      terrainActions.onRocksSettingsChange();
    });
  terrainFolder.add(state.terrain, 'strataDip', 0.3, 2.5, 0.05).name('Inclinación estratos');
  terrainFolder
    .add(state.terrain, 'showCursor')
    .name('Mostrar cursor 3D')
    .onChange(() => terrainActions.onBrushSettingsChange());

  const actionsProxy = {
    viewDiablo: () => terrainActions.onJumpView('diablo'),
    viewSilencio: () => terrainActions.onJumpView('silencio'),
    viewGulpiyuri: () => terrainActions.onJumpView('gulpiyuri'),
    viewBufones: () => terrainActions.onJumpView('bufones'),
    viewPradera: () => terrainActions.onJumpView('pradera'),
    presetCala: terrainActions.onPresetCala,
    presetFlat: terrainActions.onPresetFlat,
    erodeBurst: terrainActions.onErodeBurst,
    undoArch: terrainActions.onUndoArch,
    clearArches: terrainActions.onClearArches,
    undoSpire: terrainActions.onUndoSpire,
    clearOverhangs: terrainActions.onClearOverhangs,
  };

  // 0b. Vistas Postales del Mundo Asturiano
  const viewsFolder = gui.addFolder('Vistas del Mundo');
  viewsFolder.add(actionsProxy, 'viewDiablo').name('1 · Puente del Diablo (Arco)');
  viewsFolder.add(actionsProxy, 'viewSilencio').name('2 · Playa del Silencio (Cala)');
  viewsFolder.add(actionsProxy, 'viewGulpiyuri').name('3 · Poza de Gulpiyuri');
  viewsFolder.add(actionsProxy, 'viewBufones').name('4 · Bufones de Pría');
  viewsFolder.add(actionsProxy, 'viewPradera').name('5 · Costa de Llanes (Islote)');

  terrainFolder.add(actionsProxy, 'erodeBurst').name('Erosionar Costa (E)');
  terrainFolder.add(actionsProxy, 'presetCala').name('Preset: Costa Asturiana');
  terrainFolder.add(actionsProxy, 'presetFlat').name('Plano (Desde cero)');
  sdfFolder.close();

  // 2. Arcos (5), Farallones (6) & Cuevas/Voladizos (7) — edición en vivo!
  const archOverhangFolder = gui.addFolder('Arcos, Farallones & Cuevas');
  archOverhangFolder
    .add(state.terrain, 'archHeight', 4, 46, 0.5)
    .name('Altura clave arco (m)')
    .onChange(() => terrainActions.onLiveArchChange());
  archOverhangFolder
    .add(state.terrain, 'archThickness', 0.55, 2.1, 0.05)
    .name('Grosor arco')
    .onChange(() => terrainActions.onLiveArchChange());
  archOverhangFolder
    .add(state.terrain, 'archTunnelScale', 0.45, 1.55, 0.05)
    .name('Abertura túnel')
    .onChange(() => terrainActions.onLiveArchChange());
  archOverhangFolder.add(actionsProxy, 'undoArch').name('Deshacer último arco');
  archOverhangFolder.add(actionsProxy, 'clearArches').name('Borrar todos los arcos');
  archOverhangFolder
    .add(state.terrain, 'spireHeight', 8, 64, 1)
    .name('Altura farallón (6)')
    .onChange(() => terrainActions.onLiveSpireChange());
  archOverhangFolder
    .add(state.terrain, 'spireWidth', 4, 24, 0.5)
    .name('Ancho farallón (6)')
    .onChange(() => terrainActions.onLiveSpireChange());
  archOverhangFolder
    .add(state.terrain, 'spireTiltDeg', -35, 35, 1)
    .name('Inclinación farallón (°)')
    .onChange(() => terrainActions.onLiveSpireChange());
  archOverhangFolder.add(actionsProxy, 'undoSpire').name('Deshacer último farallón');
  archOverhangFolder
    .add(state.terrain, 'overhangMode', OVERHANG_MODE_LABELS)
    .name('Modo cueva/vol. (7)');
  archOverhangFolder
    .add(state.terrain, 'overhangVerticalScale', 0.25, 1.15, 0.05)
    .name('Altura vertical (7)');
  archOverhangFolder
    .add(state.terrain, 'overhangDepth', 0.4, 2.2, 0.05)
    .name('Alcance empuje (7)');
  archOverhangFolder.add(actionsProxy, 'clearOverhangs').name('Limpiar cuevas/voladizos');

  // 3. Rocas de Orilla & Depuración
  const rocksFolder = gui.addFolder('Rocas Orilla & Vista');
  rocksFolder
    .add(state.terrain, 'rocksEnabled')
    .name('Rocas 3D Orilla')
    .onChange(() => terrainActions.onRocksSettingsChange());
  rocksFolder
    .add(state.terrain, 'rockDensity', 0.15, 1.0, 0.05)
    .name('Densidad rocas')
    .onChange(() => terrainActions.onRocksSettingsChange());
  rocksFolder
    .add(state.terrain, 'debugRocksRed')
    .name('Debug: Rocas en rojo')
    .onChange(() => terrainActions.onRocksSettingsChange());
  rocksFolder
    .add(state.terrain, 'showTerrain')
    .name('Mostrar terreno')
    .onChange(() => terrainActions.onRocksSettingsChange());
  rocksFolder.close();

  // 3b. Vegetación 3D Procedural (Fase 4 · Paso 1: Pradera y Hierba Cantábrica)
  const vegFolder = gui.addFolder('Vegetación');
  vegFolder
    .add(state.vegetation, 'enabled')
    .name('Hierba 3D')
    .onChange(() => terrainActions.onVegetationRebuild());
  vegFolder
    .add(state.vegetation, 'density', 0.2, 1.8, 0.05)
    .name('Densidad')
    .onFinishChange(() => terrainActions.onVegetationRebuild());
  vegFolder
    .add(state.vegetation, 'heightScale', 0.5, 1.8, 0.05)
    .name('Escala de altura');
  vegFolder
    .add(state.vegetation, 'windStrength', 0.0, 2.2, 0.05)
    .name('Intensidad viento');
  vegFolder.close();

  // 3. Atmósfera & Cielo (collapsed by default)
  const atmoRoot = gui.addFolder('Atmósfera & Cielo');
  atmoRoot
    .add(state, 'preset', PRESET_NAMES)
    .name('Preset')
    .onChange((preset: PresetName) => {
      applyPresetToState(state, preset);
      onCameraOrExposureChange();
      refreshGUI();
    });

  atmoRoot
    .add(state, 'toneMapping', TONE_MAPPING_LABELS)
    .name('Tone Mapping')
    .onChange(onCameraOrExposureChange);
  atmoRoot
    .add(state, 'exposure', 0.4, 2.2, 0.02)
    .name('Exposición')
    .onChange(onCameraOrExposureChange);
  atmoRoot.add(state, 'cloudCoverage', 0.0, 1.0, 0.02).name('Cobertura de nubes');
  atmoRoot.add(state, 'cloudWindSpeed', 0.0, 3.0, 0.05).name('Velocidad viento nubes');
  const cycleFolder = atmoRoot.addFolder('Ciclo día/noche');
  cycleFolder.add(state.dayCycle, 'enabled').name('Ciclo activo');
  cycleFolder
    .add(state.dayCycle, 'timeOfDay', 0, 24, 0.05)
    .name('Hora del día (solar)')
    .listen()
    .onChange(() => {
      applyTimeOfDay(state);
      refreshGUI();
    });
  cycleFolder.add(state.dayCycle, 'dayLengthMin', 1, 30, 0.5).name('Duración del día (min)');

  atmoRoot.add(state, 'sunElevation', -4, 85, 0.2).name('Elevación solar (°)').listen();
  atmoRoot.add(state, 'sunAzimuth', 0, 360, 1).name('Azimut solar (°)').listen();
  atmoRoot.add(state, 'seaMist', 0, 1, 0.01).name('Niebla marina baja');
  atmoRoot.add(state, 'seaMistHeight', 4, 60, 1).name('Altura niebla (m)');
  atmoRoot.add(state, 'haze', 0.15, 3.5, 0.05).name('Calima lejana (aerosoles)');

  const extraAtmoFolder = atmoRoot.addFolder('Cirros, Ozono & Cámara');
  extraAtmoFolder.add(state, 'cirrusCoverage', 0.0, 1.0, 0.02).name('Cobertura cirros');
  extraAtmoFolder.add(state, 'cirrusDensity', 0.0, 1.5, 0.02).name('Densidad cirros');
  extraAtmoFolder.add(state, 'ozone', 0.0, 2.0, 0.05).name('Ozono');
  extraAtmoFolder.add(state, 'windSpeed', 0.0, 3.0, 0.05).name('Viento oleaje');
  extraAtmoFolder
    .add(state, 'fov', 24, 75, 1)
    .name('FOV (°)')
    .onChange(onCameraOrExposureChange);
  extraAtmoFolder.close();

  atmoRoot.close();

  // 4. Opciones de Mar (Paso 1 Óptico + conmutador Paso 2 FFT Espectral GPU)
  const waterFolder = gui.addFolder('Opciones de Mar');
  waterFolder
    .add(state.water, 'fftEnabled')
    .name('Paso 2: Olas FFT (GPU)');
  waterFolder
    .add(state.water, 'planarReflections')
    .name('Reflejo planar');
  waterFolder
    .add(state.water, 'langmuirStreaks')
    .name('Estelas Langmuir (sutil)');
  waterFolder
    .add(state.water, 'waveHeight', 0.3, 1.8, 0.05)
    .name('Altura oleaje');
  waterFolder
    .add(state.water, 'choppiness', 0.25, 1.8, 0.05)
    .name('Afilado crestas (FFT)');
  waterFolder
    .add(state.water, 'windAngleDeg', 0, 360, 2)
    .name('Dirección oleaje (°)');
  waterFolder
    .add(state.water, 'foamIntensity', 0.3, 1.6, 0.05)
    .name('Intensidad espuma');
  waterFolder.add(state.water, 'spray').name('Salpicaduras en rocas');
  waterFolder.close();

  // 4b. Postproceso (realismo)
  const postFolder = gui.addFolder('Postproceso (realismo)');
  postFolder.add(state.postfx, 'enabled').name('Activado');
  postFolder.add(state.postfx, 'ao').name('Oclusión ambiental (GTAO)');
  postFolder.add(state.postfx, 'aoIntensity', 0, 1, 0.05).name('Intensidad oclusión');
  postFolder.add(state.postfx, 'smaa').name('Antialiasing (SMAA)');
  postFolder.add(state.postfx, 'bloom').name('Bloom');
  postFolder.add(state.postfx, 'bloomStrength', 0, 0.6, 0.01).name('Intensidad bloom');
  postFolder.add(state.postfx, 'saturation', 0.5, 1.3, 0.01).name('Saturación');
  postFolder.add(state.postfx, 'warmth', 0, 1, 0.05).name('Tono cálido/frío');
  postFolder.close();

  // 4c. Cámara & Óptica Fotográfica (activar/desactivar cada efecto individualmente)
  const cameraFxFolder = gui.addFolder('Cámara & Óptica');
  cameraFxFolder.add(state.postfx, 'agxPunchy').name('Contraste AgX Punchy');
  cameraFxFolder.add(state.postfx, 'autoExposure').name('Auto-exposición (cuevas)');
  cameraFxFolder.add(state.postfx, 'autoExposureStrength', 0, 1, 0.05).name('Fuerza auto-exposición');
  cameraFxFolder.add(state.postfx, 'halation').name('Halation físico (bloom)');
  cameraFxFolder.add(state.postfx, 'veilingGlare').name('Velo solar (glare)');
  cameraFxFolder.add(state.postfx, 'glareStrength', 0, 0.8, 0.02).name('Intensidad velo solar');
  cameraFxFolder.add(state.postfx, 'vignette').name('Viñeteo óptico (cos⁴)');
  cameraFxFolder.add(state.postfx, 'vignetteStrength', 0, 1.0, 0.02).name('Intensidad viñeteo');
  cameraFxFolder.add(state.postfx, 'sharpen').name('Nitidez RCAS');
  cameraFxFolder.add(state.postfx, 'sharpenStrength', 0, 0.6, 0.02).name('Fuerza nitidez');
  cameraFxFolder.add(state.postfx, 'lensDistortion').name('Distorsión de barril');
  cameraFxFolder.add(state.postfx, 'barrelStrength', 0, 0.05, 0.002).name('Curvatura lente');
  cameraFxFolder.add(state.postfx, 'chromaticAberration').name('Aberración cromática');
  cameraFxFolder.add(state.postfx, 'caStrength', 0, 0.004, 0.0002).name('Fuerza aberración');
  cameraFxFolder.add(state.postfx, 'sensorGrain').name('Grano sensor + dither');
  cameraFxFolder.add(state.postfx, 'grainStrength', 0, 0.04, 0.001).name('Intensidad grano');
  cameraFxFolder.close();

  // 5. Cámara & Rendimiento
  const perfFolder = gui.addFolder('Cámara y Rendimiento');
  perfFolder
    .add(state, 'cameraMode', CAMERA_MODE_LABELS)
    .name('Modo cámara')
    .onChange(() => {
      pressedKeys.clear();
      syncFromCamera();
      const hint = document.getElementById('controls-hint');
      if (hint) {
        hint.textContent =
          state.cameraMode === 'wasd'
            ? 'WASD + Q/E: Mover cámara · Clic der: Mirar · Clic izq: Esculpir / Farallón / Arco · Shift: Invertir · 1–7: Pincel'
            : 'Clic izq: Esculpir / Farallón (1 clic) / Arco (2 clics) · Shift: Invertir · Clic der: Orbitar · Rueda: Zoom · 1–7: Pincel';
      }
    });
  perfFolder.add(state, 'moveSpeed', 20, 260, 5).name('Velocidad WASD');
  perfFolder
    .add(state.performance, 'maxPixelRatio', {
      '1.0 (Máx FPS)': 1.0,
      '1.5 (Equilibrado)': 1.5,
      '2.0 (Nativo)': 2.0,
    })
    .name('Escala DPR')
    .onChange(() => terrainActions.onPerformanceChange());
  perfFolder
    .add(state.performance, 'renderScale', {
      'Auto (baja si < 60 FPS)': 'auto',
      '100 %': 1,
      '85 %': 0.85,
      '70 %': 0.7,
      '50 %': 0.5,
    })
    .name('Resolución de render')
    .onChange(() => terrainActions.onPerformanceChange());
  perfFolder
    .add(state.performance, 'shadowsEnabled')
    .name('Sombras')
    .onChange(() => terrainActions.onPerformanceChange());
  perfFolder.close();

  const refreshGUI = (): void => {
    syncToolHotbar();
    for (const controller of gui.controllersRecursive()) {
      controller.updateDisplay();
    }
  };

  const selectTool = (tool: BrushTool): void => {
    state.terrain.tool = tool;
    terrainActions.onBrushSettingsChange();
    refreshGUI();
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
  syncToolHotbar();

  // Keyboard shortcuts: WASD movement + Digit1..7 + brush radius '[' / ']' + G erode burst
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
      e.target instanceof HTMLTextAreaElement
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
      if (n >= 1 && n <= 7) {
        toolIdx = n - 1;
      }
    } else if (e.key >= '1' && e.key <= '7') {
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
      refreshGUI();
    } else if (e.key === ']' || e.code === 'BracketRight') {
      e.preventDefault();
      state.terrain.radius = Math.min(140, state.terrain.radius + 4);
      terrainActions.onBrushSettingsChange();
      refreshGUI();
    } else if (
      (state.cameraMode === 'orbit' && (e.key === 'e' || e.key === 'E' || e.code === 'KeyE')) ||
      e.code === 'KeyG'
    ) {
      e.preventDefault();
      terrainActions.onErodeBurst();
    }
  };

  const onKeyUp = (e: KeyboardEvent): void => {
    pressedKeys.delete(e.code);
  };

  window.addEventListener('keydown', onKeyDown, true);
  window.addEventListener('keyup', onKeyUp, true);

  return {
    orbit,
    gui,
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
      gui.destroy();
    },
  };
}
