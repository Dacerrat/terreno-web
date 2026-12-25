import { Euler, MOUSE, PerspectiveCamera, TOUCH, Vector3 } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { AtmosphereState, BrushTool,} from './state.js';
import { getQuality, isHandheld, type Quality, setQuality } from './device.js';
import { RIVERS } from './features.js';
import { getControlsHint, getLang, getTouchHint, L, onLangChange, setLang, type Lang } from './i18n.js';
import { type CameraView, type LandId, LANDS, type MapId, nameOf, placesOf } from './maps.js';
import { type Brush, TouchControls } from './touchControls.js';
import type { SoundSettings } from '../audio/soundSettings.js';
import type { History } from '../sculpt/History.js';
import { makeRange, type RangeItem } from './rangeControl.js';
import { SkyPanel } from './SkyPanel.js';
import type { CameraRoom } from './CameraRoom.js';
import { ToolStrip, type ToolStripDeps } from './ToolStrip.js';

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
  /** What a finger holds when it is not looking around. */
  setBrush: (brush: Brush) => void;
  syncFromCamera: (lookTarget?: Vector3) => void;
  dispose: () => void;
}

export interface TerrainActions {
  onTerrainModeChange: () => void;
  onSDFRebuild: () => void;
  onOpenMap: (id: MapId) => void;
  onPresetFlat: () => void;
  /** Something was sculpted once on the first island. */
  hasFirstIsland: () => boolean;
  /** The open map without anything sculpted on it. */
  onResetMap: () => void;
  /** Every option as it comes; the ground stays. */
  onResetOptions: () => void;
  currentMap: () => MapId;
  /** Changed in place; `onSoundChange` makes it heard. */
  sound: SoundSettings;
  onSoundChange: () => void;
  onErodeBurst: () => void;
  onBrushSettingsChange: () => void;
  onRocksSettingsChange: () => void;
  onVegetationRebuild: () => void;
  history: History;
  onUndo: () => void;
  onRedo: () => void;
  landform: ToolStripDeps['landform'];
  /** The tool in hand places something with a click, instead of working for as long as it is held. */
  placesThings: () => boolean;
  onLiveArchChange: () => void;
  onClearArches: () => void;
  onLiveSpireChange: () => void;
  onClearOverhangs: () => void;
  onJumpView: (view: CameraView) => void;
  onPerformanceChange: () => void;
  /** Keeps the camera out of the ground. */
  room: CameraRoom;
  /** The scene stands still, or goes on; the camera and the tools always work. */
  onPauseChange: (paused: boolean) => void;
  /** Nothing but the picture on screen, and no tool in hand. */
  onCinemaChange: (on: boolean) => void;
  /** Saves the scene and loads the page again. */
  onReload: () => void;
}

type TabId = 'terrain' | 'map' | 'atmo' | 'water' | 'sound' | 'optics' | 'system';

type MenuItem =
  | { kind: 'section'; title: string }
  | RangeItem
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
      /** Already the case: lit, and nothing to press. */
      current?: boolean;
    }
  /** One of a few, all in view. */
  | {
      kind: 'choice';
      options: Array<{ label: string; value: string | number }>;
      isOn: (v: string | number) => boolean;
      set: (v: string | number) => void;
    }
  /** The main thing to do on a page. */
  | {
      kind: 'button';
      label: string;
      note: string;
      run: () => void;
    };

const TOOLS: BrushTool[] = ['strata', 'carve', 'smooth', 'flatten', 'overhang', 'formation', 'shape', 'landform', 'water', 'plants'];
/** In the order of the keys that pick them: 1 to 9, and 0 for the tenth. */
const TOOL_ORDER = TOOLS.filter((tool) => RIVERS || tool !== 'water');
const keyOf = (tool: BrushTool): number => (TOOL_ORDER.indexOf(tool) + 1) % 10;

const TAB_ORDER: TabId[] = ['terrain', 'map', 'atmo', 'water', 'sound', 'optics', 'system'];

function getTabTitle(tab: TabId): string {
  switch (tab) {
    case 'terrain': return L('Terrain & Plants', 'Terreno y Plantas');
    case 'map': return L('Map', 'Mapa');
    case 'atmo': return L('Sky & Light', 'Cielo y Luz');
    case 'water': return L('Sea Options', 'Opciones de Mar');
    case 'sound': return L('Sound', 'Sonido');
    case 'optics': return L('Camera & Optics', 'Cámara y Óptica');
    case 'system': return L('Views & System', 'Vistas y Sistema');
  }
}

function getTabShortLabel(tab: TabId): string {
  switch (tab) {
    case 'terrain': return L('LAND', 'SUELO');
    case 'map': return L('MAP', 'MAPA');
    case 'atmo': return L('SKY', 'CIELO');
    case 'water': return L('SEA', 'MAR');
    case 'sound': return L('SOUND', 'SONIDO');
    case 'optics': return L('OPT', 'ÓPT');
    case 'system': return 'SYS';
  }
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
    lastAt.copy(camera.position);
  };

  const syncOrbitTargetAhead = (): void => {
    camera.getWorldDirection(flyFwd);
    orbit.target.copy(camera.position).addScaledVector(flyFwd, 80.0);
  };

  /** Goes along the ground instead of through it. */
  const flyBy = (step: Vector3): void => {
    terrainActions.room.move(camera.position, step);
    syncOrbitTargetAhead();
  };

  /** Nothing but the picture on screen: the camera glides, as if it had weight. */
  let cinema = false;
  const glide = new Vector3();
  const owed = { right: 0, down: 0 };
  /** Where the camera was after the last frame: an orbit goes round what it would run into. */
  const lastAt = new Vector3();

  const steer = (right: number, down: number): void => {
    if (!cinema) {
      turn(right, down);
      return;
    }
    owed.right += right;
    owed.down += down;
  };

  const turn = (right: number, down: number): void => {
    flyEuler.setFromQuaternion(camera.quaternion, 'YXZ');
    flyEuler.y -= right;
    flyEuler.x = Math.max(-1.42, Math.min(1.42, flyEuler.x - down));
    flyEuler.z = 0;
    camera.quaternion.setFromEuler(flyEuler);
    syncOrbitTargetAhead();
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
    steer(dx * 0.0034, dy * 0.0034);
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
    flyBy(flyMove.copy(flyFwd).multiplyScalar(-Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY) * 0.14, 24.0)));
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

  // ---- Fingers ----
  /** Fingers look around until a tool is taken. */
  let lookingAround = true;
  let turned = false;
  const touch = new TouchControls({
    scene: domElement,
    flying: () => state.cameraMode === 'wasd',
    holding: () => (lookingAround || cinema ? 'nothing' : terrainActions.placesThings() ? 'stamp' : 'brush'),
    other: () => false,
    turn: (dx, dy) => {
      // The same swipe turns as much on any screen.
      const k = 2.3 / Math.max(420, Math.min(window.innerWidth, 900));
      steer(dx * k, dy * k);
      turned = true;
    },
    advance: (px) => {
      camera.getWorldDirection(flyFwd);
      flyBy(flyMove.copy(flyFwd).multiplyScalar(px * state.moveSpeed * 0.0034));
      turned = true;
    },
  });
  const syncTouchMode = (): void => {
    const on = document.body.classList.contains('touch');
    const free = lookingAround || cinema;
    touch.padVisible = on && state.cameraMode === 'wasd' && !cinema;
    orbit.touches = { ONE: free ? TOUCH.ROTATE : null, TWO: free ? TOUCH.DOLLY_PAN : TOUCH.DOLLY_ROTATE };
  };
  // Laptops with a touch screen change from one way to the other.
  window.addEventListener(
    'pointerdown',
    (e) => {
      const on = e.pointerType === 'touch';
      if (e.pointerType === 'pen' || document.body.classList.contains('touch') === on) return;
      document.body.classList.toggle('touch', on);
      refreshGUI();
    },
    { capture: true },
  );
  document.body.classList.toggle('touch', isHandheld);

  let sinceSync = 0;
  const updateControls = (dtSec: number): boolean => {
    // The hour, and what hangs from it, moves on by itself.
    sinceSync += dtSec;
    if (sinceSync > 0.2) {
      sinceSync = 0;
      sky.sync();
      if (activeTab === 'atmo' && !menuEl?.classList.contains('hidden')) syncRows();
    }
    if (state.cameraMode === 'orbit') {
      orbit.enabled = true;
      orbit.update();
      flyMove.subVectors(camera.position, lastAt);
      if (flyMove.lengthSq() > 1e-8) {
        camera.position.copy(lastAt);
        terrainActions.room.move(camera.position, flyMove);
        camera.lookAt(orbit.target);
        lastAt.copy(camera.position);
      }
      return false;
    }
    orbit.enabled = false;
    const looked = turned || Math.abs(owed.right) + Math.abs(owed.down) > 1e-5;
    turned = false;
    if (Math.abs(owed.right) + Math.abs(owed.down) > 1e-5) {
      const share = 1 - Math.exp(-dtSec / 0.2);
      turn(owed.right * share, owed.down * share);
      owed.right -= owed.right * share;
      owed.down -= owed.down * share;
    }
    if (touch.moving) {
      camera.getWorldDirection(flyFwd);
      flyRight.crossVectors(flyFwd, camera.up).normalize();
      // Barely pushed it creeps, all the way it flies.
      const push = Math.hypot(touch.stick.x, touch.stick.y);
      const speed = state.moveSpeed * dtSec;
      flyMove.set(0, touch.lift * 0.45 * speed, 0);
      flyMove.addScaledVector(flyFwd, touch.stick.y * push * speed).addScaledVector(flyRight, touch.stick.x * push * speed);
      flyBy(flyMove);
      return true;
    }
    if (pressedKeys.size === 0 && glide.lengthSq() < 0.01) {
      return looked || (rightDragMoved && isRightLooking);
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

    if (flyMove.lengthSq() > 1e-6) flyMove.normalize();
    const boost = pressedKeys.has('ShiftLeft') || pressedKeys.has('ShiftRight') ? 2.1 : 1.0;
    flyMove.multiplyScalar(state.moveSpeed * boost * (cinema ? 0.4 : 1));
    if (cinema) flyMove.copy(glide.lerp(flyMove, 1 - Math.exp(-dtSec / 0.6)));
    if (flyMove.lengthSq() < 1e-4) return looked;
    flyBy(flyMove.multiplyScalar(dtSec));
    return true;
  };

  syncFromCamera();

  // ---- DOM Elements ----
  if (!RIVERS) document.querySelector('#tool-hotbar [data-tool="water"]')?.remove();
  const toolButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#tool-hotbar .tool-btn'),
  );
  const lookButton = document.getElementById('look-btn') as HTMLButtonElement | null;
  lookButton?.addEventListener('click', () => {
    lookButton.blur();
    lookingAround = true;
    terrainActions.onBrushSettingsChange();
    syncToolHotbar();
  });
  const topRightControls = document.getElementById('top-right-controls');
  const langButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#lang-switch .lang-btn'),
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
    topRightControls?.classList.add('hidden');
  }

  let hintTimer = 0;
  let hintShown = '';
  /** What fingers do now. It is said once, and goes away by itself. */
  const syncTouchHint = (): void => {
    const hint = document.getElementById('controls-hint');
    if (!hint) return;
    if (!onTouch()) {
      hint.classList.remove('gone');
      return;
    }
    const text = getTouchHint(state.cameraMode, lookingAround ? null : state.terrain.tool, state.terrain.formationKind);
    hint.textContent = text;
    if (text === hintShown) return;
    hintShown = text;
    hint.classList.remove('gone');
    window.clearTimeout(hintTimer);
    hintTimer = window.setTimeout(() => hint.classList.add('gone'), 6000);
  };

  const syncStaticLabels = (): void => {
    const lang = getLang();
    document.documentElement.lang = lang;
    document.title = L('TerrenoWeb — WebGPU Coastal Sculptor', 'TerrenoWeb — Editor Costero WebGPU');

    for (const btn of langButtons) {
      btn.classList.toggle('active', btn.dataset.lang === lang);
    }

    for (const btn of tabButtons) {
      const tab = btn.dataset.tab as TabId | undefined;
      if (!tab) continue;
      btn.textContent = getTabShortLabel(tab);
      btn.title = getTabTitle(tab);
    }

    const footLeft = document.getElementById('cam-foot-left');
    const footRight = document.getElementById('cam-foot-right');
    if (footLeft) footLeft.textContent = L('[ [ ] ] Radius · Shift: Invert', '[ [ ] ] Radio · Shift: Invertir');
    if (footRight) footRight.textContent = L('WASD: Fly', 'WASD: Volar');

    const toolLabels: Partial<Record<BrushTool, [string, string]>> = {
      strata: [L('Raise', 'Alzar'), L('Add mass · Raise cliffs (Shift: Dig)', 'Dar masa · Levantar acantilados (Shift: Excavar)')],
      carve: [L('Dig', 'Excavar'), L('Remove mass · Carve coves & beaches (Shift: Raise)', 'Quitar masa · Tajar calas y playas (Shift: Alzar)')],
      smooth: [L('Smooth', 'Suavizar'), L('Fast multi-radius smoothing', 'Suavizado rápido multi-radio')],
      flatten: [L('Flatten', 'Aplanar'), L('Flatten plateaus or beaches (Shift: Beach level)', 'Aplanar mesetas o playas (Shift: Nivel playa)')],
      overhang: [L('Caves / 3D', 'Cuevas / 3D'), L('Sculpt 3D overhangs (Shift: Carve cave)', 'Esculpir voladizos 3D (Shift: Excavar cueva)')],
      formation: [L('Rocks ▸', 'Rocas ▸'), L('Arches, stacks, sea caves… (6)', 'Arcos, farallones, grutas… (6)')],
      shape: [L('Shape ▸', 'Modelar ▸'), L('Erosion, terraces, crags and drag (7)', 'Erosión, bancales, riscos y arrastrar (7)')],
      landform: [L('Landforms ▸', 'Relieves ▸'), L('Draw ranges, headlands, coves, islands and valleys (8)', 'Dibuja cordilleras, cabos, calas, islas y valles (8)')],
      water: [L('Stream', 'Arroyo'), L(`A spring whose water finds its way to the sea (${keyOf('water')})`, `Un manantial cuya agua busca su camino al mar (${keyOf('water')})`)],
      plants: [L('Plants ▸', 'Plantas ▸'), L(`Paint flowers, meadows, heather and ferns (${keyOf('plants')})`, `Pinta flores, prados, brezo y helechos (${keyOf('plants')})`)],
    };
    for (const btn of toolButtons) {
      const tool = btn.dataset.tool as BrushTool | undefined;
      if (tool && toolLabels[tool]) {
        const [name, title] = toolLabels[tool];
        const face = btn.querySelector('.tool-name');
        if (face) face.textContent = name;
        btn.dataset.name = name.replace(' ▸', '');
        btn.setAttribute('aria-label', btn.dataset.name);
        btn.title = title;
      }
    }
    if (lookButton) {
      const name = L('Look', 'Mirar');
      const face = lookButton.querySelector('.tool-name');
      if (face) face.textContent = name;
      lookButton.setAttribute('aria-label', name);
    }

    const hint = document.getElementById('controls-hint');
    if (hint) {
      hint.textContent = getControlsHint(state.cameraMode);
    }
    syncTouchHint();
  };

  for (const btn of langButtons) {
    btn.addEventListener('click', () => {
      const lang = btn.dataset.lang as Lang | undefined;
      if (lang) setLang(lang);
      btn.blur();
    });
  }

  const soundButton = document.getElementById('sound-btn') as HTMLButtonElement | null;
  const syncSoundButton = (): void => {
    if (!soundButton) return;
    const { on } = terrainActions.sound;
    soundButton.classList.toggle('active', on);
    soundButton.setAttribute('aria-pressed', String(on));
    soundButton.title = on ? L('Mute (M)', 'Silenciar (M)') : L('Turn the sound on (M)', 'Activar el sonido (M)');
  };
  const setSound = (on: boolean): void => {
    terrainActions.sound.on = on;
    terrainActions.onSoundChange();
    syncSoundButton();
    syncRows();
  };
  soundButton?.addEventListener('click', () => {
    soundButton.blur();
    setSound(!terrainActions.sound.on);
  });

  const pauseButton = document.getElementById('pause-btn') as HTMLButtonElement | null;
  let paused = false;
  const syncPauseButton = (): void => {
    if (!pauseButton) return;
    pauseButton.classList.toggle('active', paused);
    pauseButton.setAttribute('aria-pressed', String(paused));
    pauseButton.title = paused ? L('Go on (P)', 'Reanudar (P)') : L('Pause (P)', 'Pausar (P)');
  };
  const setPaused = (on: boolean): void => {
    paused = on;
    terrainActions.onPauseChange(on);
    syncPauseButton();
  };
  pauseButton?.addEventListener('click', () => {
    pauseButton.blur();
    setPaused(!paused);
  });

  const onTouch = (): boolean => document.body.classList.contains('touch');

  const sky = new SkyPanel(state);
  document.getElementById('hud')?.after(sky.el);
  const skyButton = document.getElementById('sky-btn') as HTMLButtonElement | null;
  const syncSkyButton = (): void => {
    if (!skyButton) return;
    skyButton.classList.toggle('active', sky.open);
    skyButton.setAttribute('aria-expanded', String(sky.open));
    skyButton.title = L('Weather, hour and sea', 'Tiempo, hora y oleaje');
  };
  const showSky = (on: boolean): void => {
    sky.open = on;
    sky.sync();
    syncSkyButton();
  };
  skyButton?.addEventListener('click', () => {
    skyButton.blur();
    // On a phone there is room for one of the two.
    if (onTouch() && !sky.open) showMenu(false);
    showSky(!sky.open);
  });

  const cineButton = document.getElementById('cine-btn') as HTMLButtonElement | null;
  const cineNote = document.createElement('div');
  cineNote.id = 'cine-note';
  document.body.appendChild(cineNote);
  let noteTimer = 0;
  const syncCineButton = (): void => {
    if (cineButton) cineButton.title = L('Cinema mode: only the picture (H)', 'Modo cine: solo la imagen (H)');
  };
  const sayWayOut = (): void => {
    cineNote.textContent = onTouch() ? L('Tap to bring the controls back', 'Toca para volver a los controles') : L('H or Esc brings the controls back', 'H o Esc para volver a los controles');
    cineNote.classList.add('visible');
    window.clearTimeout(noteTimer);
    noteTimer = window.setTimeout(() => cineNote.classList.remove('visible'), 2600);
  };
  const setCinema = (on: boolean): void => {
    if (cinema === on) return;
    cinema = on;
    glide.set(0, 0, 0);
    owed.right = owed.down = 0;
    document.body.classList.toggle('cinema', on);
    terrainActions.onCinemaChange(on);
    if (on) sayWayOut();
    else cineNote.classList.remove('visible');
    syncToolHotbar();
  };
  cineButton?.addEventListener('click', () => {
    cineButton.blur();
    setCinema(true);
  });
  // A click has nothing to work on now: it tells how to go back. A finger that taps does go back.
  let tap = { x: 0, y: 0, at: 0, fingers: 0 };
  domElement.addEventListener('pointerdown', (e) => {
    if (!cinema) return;
    if (e.pointerType !== 'touch') {
      if (e.button === 0) sayWayOut();
      return;
    }
    tap = { x: e.clientX, y: e.clientY, at: performance.now(), fingers: e.isPrimary ? 1 : tap.fingers + 1 };
  });
  domElement.addEventListener('pointerup', (e) => {
    if (cinema && e.pointerType === 'touch' && tap.fingers === 1 && performance.now() - tap.at < 260 && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 10) setCinema(false);
  });

  const strip = new ToolStrip({
    state,
    onBrushChange: () => {
      terrainActions.onBrushSettingsChange();
      syncToolHotbar();
      if (activeTab === 'terrain') syncRows();
    },
    onLiveArch: terrainActions.onLiveArchChange,
    onLiveSpire: terrainActions.onLiveSpireChange,
    landform: terrainActions.landform,
  });
  document.getElementById('tool-hotbar')?.before(strip.el);

  const undoButton = document.getElementById('undo-btn') as HTMLButtonElement | null;
  const redoButton = document.getElementById('redo-btn') as HTMLButtonElement | null;
  const syncHistory = (): void => {
    const { canUndo, canRedo } = terrainActions.history;
    if (undoButton) undoButton.disabled = !canUndo;
    if (redoButton) redoButton.disabled = !canRedo;
    strip.sync();
  };
  undoButton?.addEventListener('click', () => {
    undoButton.blur();
    terrainActions.onUndo();
  });
  redoButton?.addEventListener('click', () => {
    redoButton.blur();
    terrainActions.onRedo();
  });
  terrainActions.history.onChange = syncHistory;

  let shownTool = '';
  const syncToolHotbar = (): void => {
    const resting = onTouch() && lookingAround;
    const { tool, formationKind, landform, shapingBrush } = state.terrain;
    lookButton?.classList.toggle('active', resting);
    for (const btn of toolButtons) btn.classList.toggle('active', !resting && btn.dataset.tool === tool);
    strip.show(!resting && !isBenchMode && !cinema);
    const shown = [tool, formationKind, landform, shapingBrush, getLang()].join();
    if (shown === shownTool) strip.sync();
    else strip.render();
    shownTool = shown;
    syncTouchMode();
    syncTouchHint();
  };

  // Dynamic external system actions registered via `gui.addFolder()` (e.g. ScenePersistence Save/Load/Export!)
  const extraSystemActions: Array<{ id: string; run: () => void }> = [];

  const getExtraSystemItems = (): MenuItem[] =>
    extraSystemActions.map(({ id, run }) => {
      switch (id) {
        case 'save':
          return { kind: 'action', label: L('Save scene (.terreno)', 'Guardar escena (.terreno)'), btn: L('Save', 'Guardar'), run };
        case 'load':
          return { kind: 'action', label: L('Load scene…', 'Cargar escena…'), btn: L('Open', 'Abrir'), run };
        case 'exportGlb':
          return { kind: 'action', label: L('Export mesh (.glb)', 'Exportar malla (.glb)'), btn: L('Export', 'Exportar'), run };
        case 'startOver':
          return { kind: 'action', label: L('Everything as new (map + settings)', 'Todo como nuevo (mapa y ajustes)'), btn: L('Reset', 'Restaurar'), run };
        default:
          return { kind: 'action', label: id, btn: L('Run', 'Abrir'), run };
      }
    });

  const buildTabItems = (tab: TabId): MenuItem[] => {
    switch (tab) {
      case 'terrain':
        return [
          {
            kind: 'range',
            label: L('Strata angle', 'Ángulo estratos'),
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
            label: L('3D rock fracture', 'Fractura roca 3D'),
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
            label: L('Wave undercut', 'Socavón oleaje'),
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
            label: L('Show 3D cursor', 'Mostrar cursor 3D'),
            get: () => state.terrain.showCursor,
            set: (v) => {
              state.terrain.showCursor = v;
              terrainActions.onBrushSettingsChange();
            },
          },
          { kind: 'section', title: L('Arches, caves & overhangs', 'Arcos, cuevas y salientes') },
          {
            kind: 'range',
            label: L('Vertical height', 'Altura vertical'),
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
            label: L('Push reach', 'Alcance empuje'),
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
            label: L('Stone arches', 'Arcos de piedra'),
            btn: L('Clear', 'Limpiar'),
            run: () => terrainActions.onClearArches(),
          },
          {
            kind: 'action',
            label: L('Caves & overhangs', 'Cuevas y salientes'),
            btn: L('Clear', 'Limpiar'),
            run: () => terrainActions.onClearOverhangs(),
          },
          { kind: 'section', title: L('Vegetation & Rocks', 'Vegetación y Rocas') },
          {
            kind: 'toggle',
            label: L('3D vegetation', 'Vegetación 3D'),
            get: () => state.vegetation.enabled,
            set: (v) => {
              state.vegetation.enabled = v;
              terrainActions.onVegetationRebuild();
            },
          },
          {
            kind: 'range',
            label: L('Grass density', 'Densidad vegetación'),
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
            label: L('Grass height', 'Altura hierba'),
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
            label: L('Grass wind', 'Viento vegetación'),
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
            label: L('Shoreline 3D rocks', 'Rocas 3D orilla'),
            get: () => state.terrain.rocksEnabled,
            set: (v) => {
              state.terrain.rocksEnabled = v;
              terrainActions.onRocksSettingsChange();
            },
          },
          {
            kind: 'range',
            label: L('Rock density', 'Densidad rocas'),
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
        ];

      case 'map': {
        const open = terrainActions.currentMap();
        const here = nameOf(open);
        const load = (id: MapId, label: string, run: () => void): MenuItem => ({
          kind: 'action',
          label,
          btn: open === id ? L('Open', 'Abierto') : L('Load', 'Cargar'),
          current: open === id,
          run,
        });
        return [
          {
            kind: 'button',
            label: L('Restore the original map', 'Volver al mapa original'),
            note: L(
              `Removes everything sculpted on “${here}”. The weather and your other settings stay as they are.`,
              `Quita todo lo esculpido en «${here}». El tiempo y los demás ajustes se quedan como están.`,
            ),
            run: () => terrainActions.onResetMap(),
          },
          {
            kind: 'button',
            label: L('Restore the options', 'Restaurar las opciones'),
            note: L(
              'Weather, sea, camera, performance and brushes as they came. The ground is left alone.',
              'Tiempo, mar, cámara, rendimiento y pinceles como venían. El terreno no se toca.',
            ),
            run: () => terrainActions.onResetOptions(),
          },
          { kind: 'section', title: L('Change map', 'Cambiar de mapa') },
          ...(Object.keys(LANDS) as LandId[]).map((id) => load(id, `${LANDS[id].name()} (${LANDS[id].about()})`, () => terrainActions.onOpenMap(id))),
          ...(open === 'karst' || terrainActions.hasFirstIsland() ? [load('karst', nameOf('karst'), () => terrainActions.onOpenMap('karst'))] : []),
          {
            kind: 'action',
            label: L('Flat from scratch', 'Plano desde cero'),
            btn: L('Load', 'Cargar'),
            run: () => terrainActions.onPresetFlat(),
          },
        ];
      }

      case 'atmo':
        return [
          {
            kind: 'range',
            label: L('Length of a day', 'Duración del día'),
            min: 1,
            max: 30,
            step: 1,
            unit: ' min',
            get: () => state.dayCycle.dayLengthMin,
            set: (v) => {
              state.dayCycle.dayLengthMin = v;
            },
          },
          {
            kind: 'range',
            label: L('Exposure', 'Exposición'),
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
            label: L('Cloud coverage', 'Cobertura nubes'),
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
            label: L('Cloud wind', 'Viento nubes'),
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
            label: L('Sea mist', 'Niebla marina'),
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
            label: L('Mist height', 'Altura niebla'),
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
            label: L('Distance haze', 'Calima lejana'),
            min: 0.15,
            max: 3.5,
            step: 0.1,
            decimals: 2,
            get: () => state.haze,
            set: (v) => {
              state.haze = v;
            },
          },
          {
            kind: 'range',
            label: L('Sun elevation', 'Elevación solar'),
            min: -11,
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
            label: L('Sun azimuth', 'Azimut solar'),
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
            kind: 'select',
            label: 'Tone Mapping',
            options: [
              { label: L('ACES Filmic (Contrast)', 'ACES Filmic (Contraste)'), value: 'aces' },
              { label: L('AgX (Neutral)', 'AgX (Neutro)'), value: 'agx' },
            ],
            get: () => state.toneMapping,
            set: (v) => {
              state.toneMapping = v as 'aces' | 'agx';
              onCameraOrExposureChange();
            },
          },
          {
            kind: 'range',
            label: L('Lens FOV', 'FOV lente'),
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
            label: L('FFT waves (GPU)', 'Olas FFT (GPU)'),
            get: () => state.water.fftEnabled,
            set: (v) => {
              state.water.fftEnabled = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Planar reflections', 'Reflejo planar'),
            get: () => state.water.planarReflections,
            set: (v) => {
              state.water.planarReflections = v;
            },
          },
          {
            kind: 'range',
            label: L('Crest choppiness', 'Afilado crestas'),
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
            label: L('Swell direction', 'Dirección oleaje'),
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
            label: L('Foam intensity', 'Intensidad espuma'),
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
            label: L('Rock sea spray', 'Salpicaduras rocas'),
            get: () => state.water.spray,
            set: (v) => {
              state.water.spray = v;
            },
          },
        ];

      case 'sound': {
        const { sound } = terrainActions;
        const part = (label: string, key: 'volume' | 'sea' | 'wind' | 'animals' | 'storm'): MenuItem => ({
          kind: 'range',
          label,
          min: 0,
          max: 100,
          step: 5,
          unit: '%',
          get: () => sound[key] * 100,
          set: (v) => {
            sound[key] = v / 100;
            terrainActions.onSoundChange();
          },
        });
        return [
          {
            kind: 'toggle',
            label: L('Sound (M)', 'Sonido (M)'),
            get: () => sound.on,
            set: (v) => setSound(v),
          },
          part(L('Volume', 'Volumen'), 'volume'),
          { kind: 'section', title: L('What is heard', 'Qué se oye') },
          part(L('Sea', 'Mar'), 'sea'),
          part(L('Wind & plants', 'Viento y plantas'), 'wind'),
          part(L('Animals', 'Animales'), 'animals'),
          part(L('Rain and thunder', 'Lluvia y truenos'), 'storm'),
        ];
      }

      case 'optics':
        return [
          {
            kind: 'toggle',
            label: L('Post-processing', 'Postproceso activo'),
            get: () => state.postfx.enabled,
            set: (v) => {
              state.postfx.enabled = v;
            },
          },
          {
            kind: 'toggle',
            label: L('GTAO occlusion', 'Oclusión GTAO'),
            get: () => state.postfx.ao,
            set: (v) => {
              state.postfx.ao = v;
            },
          },
          {
            kind: 'select',
            label: L('Antialiasing', 'Antialiasing'),
            options: [
              { label: 'Temporal', value: 'temporal' },
              { label: 'SMAA', value: 'smaa' },
              { label: L('None', 'Ninguno'), value: 'none' },
            ],
            get: () => state.postfx.antialias,
            set: (v) => {
              state.postfx.antialias = v as AtmosphereState['postfx']['antialias'];
            },
          },
          {
            kind: 'toggle',
            label: 'HDR Bloom',
            get: () => state.postfx.bloom,
            set: (v) => {
              state.postfx.bloom = v;
            },
          },
          {
            kind: 'range',
            label: L('Bloom strength', 'Intensidad bloom'),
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
            label: L('Saturation', 'Saturación'),
            min: 0.5,
            max: 1.3,
            step: 0.02,
            decimals: 2,
            get: () => state.postfx.saturation,
            set: (v) => {
              state.postfx.saturation = v;
            },
          },
          { kind: 'section', title: L('Camera Optics & Sensor', 'Óptica y Sensor Fotográfico') },
          {
            kind: 'toggle',
            label: L('AgX Punchy contrast', 'Contraste AgX Punchy'),
            get: () => state.postfx.agxPunchy,
            set: (v) => {
              state.postfx.agxPunchy = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Cave auto-exposure', 'Auto-exposición cuevas'),
            get: () => state.postfx.autoExposure,
            set: (v) => {
              state.postfx.autoExposure = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Physical halation', 'Halation físico'),
            get: () => state.postfx.halation,
            set: (v) => {
              state.postfx.halation = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Sun veiling glare', 'Velo solar (glare)'),
            get: () => state.postfx.veilingGlare,
            set: (v) => {
              state.postfx.veilingGlare = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Optical cos⁴ vignette', 'Viñeteo óptico cos⁴'),
            get: () => state.postfx.vignette,
            set: (v) => {
              state.postfx.vignette = v;
            },
          },
          {
            kind: 'range',
            label: L('Vignette strength', 'Intensidad viñeteo'),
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
            kind: 'select',
            label: L('Sharpness', 'Nitidez'),
            options: [
              { label: L('None', 'Ninguna'), value: 'none' },
              { label: L('Fine', 'Fina'), value: 'fine' },
              { label: L('Adaptive', 'Adaptativa'), value: 'adaptive' },
              { label: L('Classic', 'Clásica'), value: 'classic' },
              { label: L('Clarity', 'Claridad'), value: 'clarity' },
              { label: L('Adaptive + clarity', 'Adaptativa + claridad'), value: 'both' },
            ],
            get: () => state.postfx.sharpness,
            set: (v) => {
              state.postfx.sharpness = v as AtmosphereState['postfx']['sharpness'];
            },
          },
          {
            kind: 'range',
            label: L('Sharpen strength', 'Fuerza nitidez'),
            min: 0,
            max: 1,
            step: 0.05,
            decimals: 2,
            get: () => state.postfx.sharpenStrength,
            set: (v) => {
              state.postfx.sharpenStrength = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Barrel distortion', 'Distorsión de barril'),
            get: () => state.postfx.lensDistortion,
            set: (v) => {
              state.postfx.lensDistortion = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Chromatic aberration', 'Aberración cromática'),
            get: () => state.postfx.chromaticAberration,
            set: (v) => {
              state.postfx.chromaticAberration = v;
            },
          },
          {
            kind: 'toggle',
            label: L('Sensor grain + dither', 'Grano sensor + dither'),
            get: () => state.postfx.sensorGrain,
            set: (v) => {
              state.postfx.sensorGrain = v;
            },
          },
          {
            kind: 'range',
            label: L('Grain strength', 'Intensidad grano'),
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
          {
            kind: 'select',
            label: L('Language', 'Idioma'),
            options: [
              { label: 'English (EN)', value: 'en' },
              { label: 'Español (ES)', value: 'es' },
            ],
            get: () => getLang(),
            set: (v) => {
              setLang(v as Lang);
            },
          },
          { kind: 'section', title: L('World Views', 'Vistas del Mundo') },
          ...placesOf(terrainActions.currentMap()).map((p): MenuItem => ({ kind: 'action', label: p.name(), btn: L('Go', 'Ir'), run: () => terrainActions.onJumpView(p.view) })),
          { kind: 'section', title: L('Camera & Performance', 'Cámara y Rendimiento') },
          {
            kind: 'select',
            label: L('Camera mode', 'Modo cámara'),
            options: [
              { label: onTouch() ? L('Free flight', 'Vuelo libre') : L('WASD Free-fly (Right-click look)', 'WASD Libre (Clic der: mirar)'), value: 'wasd' },
              { label: onTouch() ? L('Orbit', 'Órbita') : L('Classic Orbit (Right-click)', 'Órbita clásica (Clic der)'), value: 'orbit' },
            ],
            get: () => state.cameraMode,
            set: (v) => {
              state.cameraMode = v as 'wasd' | 'orbit';
              pressedKeys.clear();
              syncFromCamera();
              syncStaticLabels();
              syncTouchMode();
            },
          },
          {
            kind: 'range',
            label: L('Flight speed', 'Velocidad de vuelo'),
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
            label: L('Quality (reloads)', 'Calidad (recarga)'),
            options: [
              { label: L('Automatic', 'Automática'), value: 'auto' },
              { label: L('High', 'Alta'), value: 'full' },
              { label: L('Light (phones)', 'Ligera (móviles)'), value: 'light' },
            ],
            get: () => getQuality(),
            set: (v) => {
              setQuality(v as Quality);
              terrainActions.onReload();
            },
          },
          {
            kind: 'select',
            label: L('DPR scale', 'Escala DPR'),
            options: [
              { label: L('1.0 (Max FPS)', '1.0 (Máx FPS)'), value: 1.0 },
              { label: L('1.25 (Phones)', '1.25 (Móviles)'), value: 1.25 },
              { label: L('1.5 (Balanced)', '1.5 (Equilibrado)'), value: 1.5 },
              { label: L('2.0 (Native)', '2.0 (Nativo)'), value: 2.0 },
            ],
            get: () => state.performance.maxPixelRatio,
            set: (v) => {
              state.performance.maxPixelRatio = Number(v);
              terrainActions.onPerformanceChange();
            },
          },
          {
            kind: 'select',
            label: L('Render scale', 'Resolución render'),
            options: [
              { label: L('Automatic', 'Automática'), value: 'auto' },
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
            label: L('CSM shadows', 'Sombras CSM'),
            get: () => state.performance.shadowsEnabled,
            set: (v) => {
              state.performance.shadowsEnabled = v;
              terrainActions.onPerformanceChange();
            },
          },
          ...(extraSystemActions.length > 0
            ? [{ kind: 'section' as const, title: L('Scene File', 'Escena (Archivo)') }, ...getExtraSystemItems()]
            : []),
        ];
    }
  };

  let activeTab: TabId = 'terrain';
  /** Bring each control on show up to date with a value that changed elsewhere. */
  let rowSyncs: Array<() => void> = [];
  const syncRows = (): void => {
    for (const sync of rowSyncs) sync();
  };

  const renderActiveTab = (): void => {
    if (!menuContentEl) return;
    rowSyncs = [];
    if (menuTitleEl) menuTitleEl.textContent = getTabTitle(activeTab);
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

      if (item.kind === 'button') {
        const box = document.createElement('div');
        box.className = 'lcd-main';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'cam-btn';
        btn.textContent = item.label;
        btn.addEventListener('click', () => {
          btn.blur();
          item.run();
        });
        const note = document.createElement('p');
        note.textContent = item.note;
        box.append(btn, note);
        menuContentEl.appendChild(box);
        return;
      }

      if (item.kind === 'choice') {
        const box = document.createElement('div');
        box.className = 'lcd-choice';
        for (const opt of item.options) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'cam-btn';
          btn.textContent = opt.label;
          const sync = (): void => {
            const on = item.isOn(opt.value);
            btn.classList.toggle('active', on);
            btn.setAttribute('aria-pressed', String(on));
          };
          sync();
          rowSyncs.push(sync);
          btn.addEventListener('click', () => {
            btn.blur();
            item.set(opt.value);
            syncRows();
          });
          box.appendChild(btn);
        }
        menuContentEl.appendChild(box);
        return;
      }

      const row = document.createElement('div');
      row.className = `lcd-row ${item.kind}${idx === 0 ? ' selected' : ''}`;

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
        rowSyncs.push(sync);
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          item.set(!item.get());
          sync();
          btn.blur();
        });
        row.appendChild(btn);
      } else if (item.kind === 'range') {
        const { el, draw } = makeRange(item);
        rowSyncs.push(draw);
        row.appendChild(el);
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
        btn.classList.toggle('active', !!item.current);
        btn.disabled = !!item.current;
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

  const showMenu = (on: boolean): void => {
    if (!menuEl || !menuToggleBtn) return;
    menuEl.classList.toggle('hidden', !on);
    document.body.classList.toggle('menu-open', on);
    menuToggleBtn.textContent = on ? '■ MENU' : '▸ MENU';
    menuToggleBtn.classList.toggle('active', on);
    menuToggleBtn.setAttribute('aria-expanded', String(on));
  };
  menuToggleBtn?.addEventListener('click', () => {
    if (onTouch()) showSky(false);
    showMenu(!!menuEl?.classList.contains('hidden'));
    menuToggleBtn.blur();
  });
  if (!isBenchMode) showMenu(!isHandheld);
  showSky(!isBenchMode && !isHandheld);

  const fullButton = document.getElementById('full-btn') as HTMLButtonElement | null;
  if (fullButton) {
    // iPhones have no full screen for pages: added to the home screen, it opens without bars.
    fullButton.hidden = !document.fullscreenEnabled;
    fullButton.addEventListener('click', () => {
      fullButton.blur();
      const done = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen({ navigationUI: 'hide' });
      void done.catch(() => undefined);
    });
    document.addEventListener('fullscreenchange', () => fullButton.classList.toggle('active', !!document.fullscreenElement));
  }

  const refreshGUI = (): void => {
    syncStaticLabels();
    syncToolHotbar();
    sky.sync();
    renderActiveTab();
  };

  const selectTool = (tool: BrushTool): void => {
    // On a phone, the tool in hand is put away by touching it again.
    lookingAround = onTouch() && !lookingAround && state.terrain.tool === tool;
    state.terrain.brushInvert = false;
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
  const guiAdapter: GuiAdapter = {
    addFolder: () => ({
      add: (obj, key) => ({
        name: (rawLabel: string) => {
          extraSystemActions.push({
            id: rawLabel.replace(/^[^\p{L}\p{N}]+/u, '').trim() || key,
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
      topRightControls?.classList.add('hidden');
      sky.open = false;
    },
    destroy: () => {
      menuEl?.classList.add('hidden');
    },
  };

  const unsubLang = onLangChange(() => {
    syncStaticLabels();
    syncSoundButton();
    syncPauseButton();
    syncSkyButton();
    syncCineButton();
    sky.render();
    syncToolHotbar();
    renderActiveTab();
  });

  syncStaticLabels();
  syncSoundButton();
  syncPauseButton();
  syncCineButton();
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

    if ((e.ctrlKey || e.metaKey) && !e.altKey && (e.key.toLowerCase() === 'z' || e.key.toLowerCase() === 'y')) {
      e.preventDefault();
      if (e.key.toLowerCase() === 'y' || e.shiftKey) terrainActions.onRedo();
      else terrainActions.onUndo();
      return;
    }
    if (e.ctrlKey || e.metaKey) return;

    if (state.cameraMode === 'wasd' && MOVE_CODES.has(e.code)) {
      pressedKeys.add(e.code);
      if (e.code === 'Space' || e.code.startsWith('Arrow')) {
        e.preventDefault();
      }
      return;
    }

    if (e.code === 'KeyM' && !e.repeat && !e.altKey) {
      setSound(!terrainActions.sound.on);
      return;
    }
    if (e.code === 'KeyP' && !e.repeat && !e.altKey) {
      setPaused(!paused);
      return;
    }
    if (((e.code === 'KeyH' && !e.repeat) || (e.code === 'Escape' && cinema)) && !e.altKey) {
      setCinema(!cinema);
      return;
    }
    if (cinema) return;

    let toolIdx = -1;
    if (e.code.startsWith('Digit') || e.code.startsWith('Numpad')) {
      toolIdx = (Number(e.code.slice(-1)) + 9) % 10;
    } else if (/^[0-9]$/.test(e.key)) {
      toolIdx = (Number(e.key) + 9) % 10;
    }

    if (toolIdx >= 0 && toolIdx < TOOL_ORDER.length) {
      e.preventDefault();
      if (document.activeElement instanceof HTMLElement) {
        document.activeElement.blur();
      }
      selectTool(TOOL_ORDER[toolIdx]);
    } else if (e.key === '[' || e.key === ']' || e.code === 'BracketLeft' || e.code === 'BracketRight') {
      e.preventDefault();
      const way = e.key === ']' || e.code === 'BracketRight' ? 1 : -1;
      const t = state.terrain;
      if (t.tool === 'landform') {
        t.formSize = Math.max(25, Math.min(240, t.formSize + way * 10));
        if (terrainActions.landform.inHand()) terrainActions.landform.change({ size: t.formSize });
      } else {
        t.radius = Math.max(6, Math.min(140, t.radius + way * 4));
      }
      terrainActions.onBrushSettingsChange();
      strip.sync();
      if (activeTab === 'terrain') syncRows();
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
    setBrush: (brush) => {
      touch.brush = brush;
    },
    syncFromCamera,
    dispose: () => {
      unsubLang();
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
