import { Euler, MOUSE, PerspectiveCamera, TOUCH, Vector3 } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { formatHour } from '../atmosphere/solarPosition.js';
import type { AtmosphereState, BrushTool, FormationKind, WeatherName } from './state.js';
import { applyGale, applyStorm, applyTimeOfDay, applyWeather, WEATHER_NAMES } from './state.js';
import { getQuality, isHandheld, type Quality, setQuality } from './device.js';
import { getControlsHint, getLang, getTouchHint, L, onLangChange, setLang, type Lang } from './i18n.js';
import { isRealMap, type MapId, REAL_MAPS, type RealMapId } from './maps.js';
import { type Brush, TouchControls } from './touchControls.js';
import type { SoundSettings } from '../audio/soundSettings.js';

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

export type WorldViewId = 'diablo' | 'silencio' | 'gulpiyuri' | 'bufones' | 'pradera';

export interface TerrainActions {
  onTerrainModeChange: () => void;
  onSDFRebuild: () => void;
  onPresetCala: () => void;
  onPresetFlat: () => void;
  onPresetReal: (id: RealMapId) => void;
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
  onLiveArchChange: () => void;
  onUndoArch: () => void;
  onClearArches: () => void;
  onLiveSpireChange: () => void;
  onUndoSpire: () => void;
  onClearOverhangs: () => void;
  onJumpView: (view: WorldViewId) => void;
  onPerformanceChange: () => void;
  /** Distance from a point to the ground, below zero inside it. */
  distanceToGround: (x: number, y: number, z: number) => number;
  /** Saves the scene and loads the page again. */
  /** The scene stands still, or goes on; the camera and the tools always work. */
  onPauseChange: (paused: boolean) => void;
  onReload: () => void;
}

type TabId = 'terrain' | 'formations' | 'map' | 'atmo' | 'water' | 'sound' | 'optics' | 'system';

interface RangeItem {
  kind: 'range';
  label: string;
  get: () => number;
  set: (v: number) => void;
  min: number;
  max: number;
  step: number;
  unit?: string;
  decimals?: number;
  format?: (v: number) => string;
  onCommit?: () => void;
}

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

const TOOL_ORDER: BrushTool[] = [
  'strata',
  'carve',
  'smooth',
  'flatten',
  'overhang',
  'formation',
];

const TAB_ORDER: TabId[] = ['terrain', 'formations', 'map', 'atmo', 'water', 'sound', 'optics', 'system'];

function getTabTitle(tab: TabId): string {
  switch (tab) {
    case 'terrain': return L('Terrain & Brush', 'Terreno y Pincel');
    case 'formations': return L('Formations & Caves', 'Formaciones y Cuevas');
    case 'map': return L('Map', 'Mapa');
    case 'atmo': return L('Weather & Time of Day', 'Tiempo y Hora');
    case 'water': return L('Sea Options', 'Opciones de Mar');
    case 'sound': return L('Sound', 'Sonido');
    case 'optics': return L('Camera & Optics', 'Cámara y Óptica');
    case 'system': return L('Views & System', 'Vistas y Sistema');
  }
}

function getTabShortLabel(tab: TabId): string {
  switch (tab) {
    case 'terrain': return L('BRSH', 'PINC');
    case 'formations': return 'FORM';
    case 'map': return L('MAP', 'MAPA');
    case 'atmo': return L('SKY', 'TIEMPO');
    case 'water': return L('SEA', 'MAR');
    case 'sound': return L('SOUND', 'SONIDO');
    case 'optics': return L('OPT', 'ÓPT');
    case 'system': return 'SYS';
  }
}

function getWeatherLabel(w: WeatherName): string {
  switch (w) {
    case 'clear': return L('Clear', 'Despejado');
    case 'fair': return L('Fair', 'Nubes y claros');
    case 'overcast': return L('Overcast', 'Nublado');
    case 'fog': return L('Fog', 'Niebla');
    case 'gale': return L('Gale', 'Temporal');
    case 'storm': return L('Thunderstorm', 'Tormenta');
  }
}

/** Solar hours worth jumping to (sunrise is at 4:48, sunset at 19:12). */
const getMoments = (): Array<{ label: string; value: number }> => [
  { label: L('Dawn', 'Amanecer'), value: 5.25 },
  { label: L('Morning', 'Mañana'), value: 8.5 },
  { label: L('Noon', 'Mediodía'), value: 12.5 },
  { label: L('Afternoon', 'Tarde'), value: 16.5 },
  { label: L('Sunset', 'Atardecer'), value: 18.5 },
  { label: L('Dusk', 'Anochecer'), value: 19.25 },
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
    turn(dx * 0.0034, dy * 0.0034);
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

  // ---- Fingers ----
  /** Room kept between the camera and the ground, metres. */
  const ROOM = 1.6;
  const away = new Vector3();
  /** Goes along the ground instead of through it: the stick is steered by eye, and it is easy to go too low. */
  const flyBy = (step: Vector3): void => {
    const p = camera.position;
    const gap = terrainActions.distanceToGround;
    const was = gap(p.x, p.y, p.z);
    p.add(step);
    if (p.y < 2.5) p.y = 2.5;
    const now = gap(p.x, p.y, p.z);
    // One who is already inside the rock is let out, not held in.
    if (now < ROOM && was > -0.5) {
      const e = 0.6;
      away.set(
        gap(p.x + e, p.y, p.z) - gap(p.x - e, p.y, p.z),
        gap(p.x, p.y + e, p.z) - gap(p.x, p.y - e, p.z),
        gap(p.x, p.y, p.z + e) - gap(p.x, p.y, p.z - e),
      );
      if (away.lengthSq() > 1e-6) p.addScaledVector(away.normalize(), ROOM - now);
      if (gap(p.x, p.y, p.z) < 0) p.sub(step).addScaledVector(away, ROOM - now);
    }
    syncOrbitTargetAhead();
  };

  /** Fingers look around until a tool is taken. */
  let lookingAround = true;
  let turned = false;
  /** Second thing that the tool in hand does. */
  let other = false;
  const touch = new TouchControls({
    scene: domElement,
    flying: () => state.cameraMode === 'wasd',
    holding: () => (lookingAround ? 'nothing' : ['formation', 'arch', 'spire'].includes(state.terrain.tool) ? 'stamp' : 'brush'),
    other: () => other,
    turn: (dx, dy) => {
      // The same swipe turns as much on any screen.
      const k = 2.3 / Math.max(420, Math.min(window.innerWidth, 900));
      turn(dx * k, dy * k);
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
    touch.padVisible = on && state.cameraMode === 'wasd';
    orbit.touches = { ONE: lookingAround ? TOUCH.ROTATE : null, TWO: lookingAround ? TOUCH.DOLLY_PAN : TOUCH.DOLLY_ROTATE };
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
      if (activeTab === 'atmo' && !menuEl?.classList.contains('hidden')) syncRows();
    }
    if (state.cameraMode === 'orbit') {
      orbit.enabled = true;
      orbit.update();
      return false;
    }
    orbit.enabled = false;
    const looked = turned;
    turned = false;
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
    if (pressedKeys.size === 0) {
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
  const lookButton = document.getElementById('look-btn') as HTMLButtonElement | null;
  lookButton?.addEventListener('click', () => {
    lookButton.blur();
    lookingAround = true;
    terrainActions.onBrushSettingsChange();
    syncToolHotbar();
  });
  const formationSubbar = document.getElementById('formation-subbar');
  const formationButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('#formation-subbar .sub-btn'),
  );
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

    const subbarLabel = document.getElementById('subbar-label');
    if (subbarLabel) subbarLabel.textContent = L('Type:', 'Tipo:');

    const toolLabels: Partial<Record<BrushTool, [string, string]>> = {
      strata: [L('Raise', 'Alzar'), L('Add mass · Raise cliffs (Shift: Dig)', 'Dar masa · Levantar acantilados (Shift: Excavar)')],
      carve: [L('Dig', 'Excavar'), L('Remove mass · Carve coves & beaches (Shift: Raise)', 'Quitar masa · Tajar calas y playas (Shift: Alzar)')],
      smooth: [L('Smooth', 'Suavizar'), L('Fast multi-radius smoothing', 'Suavizado rápido multi-radio')],
      flatten: [L('Flatten', 'Aplanar'), L('Flatten plateaus or beaches (Shift: Beach level)', 'Aplanar mesetas o playas (Shift: Nivel playa)')],
      overhang: [L('Caves / 3D', 'Cuevas / 3D'), L('Sculpt 3D overhangs (Shift: Carve cave)', 'Esculpir voladizos 3D (Shift: Excavar cueva)')],
      formation: [L('Formations ▸', 'Formaciones ▸'), L('Place geological formations', 'Colocar formaciones geológicas')],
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

    const formationLabels: Record<FormationKind, string> = {
      arch: onTouch() ? L('Arch', 'Arco') : L('Arch (2 clicks)', 'Arco (2 clics)'),
      spire: L('Sea Stack', 'Farallón'),
      blowhole: onTouch() ? L('Blowhole', 'Bufón') : L('Blowhole', 'Bufón / Sima'),
      islet: L('Islet', 'Islote'),
      grotto: L('Sea Cave', 'Gruta'),
    };
    for (const btn of formationButtons) {
      const kind = btn.dataset.formation as FormationKind | undefined;
      if (kind && formationLabels[kind]) {
        btn.textContent = formationLabels[kind];
      }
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

  /** Arrows, bar and value of something that goes from least to most. */
  const makeRange = (item: RangeItem): { el: HTMLElement; draw: () => void } => {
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
      valSpan.textContent = item.format?.(cur) ?? (dec > 0 ? cur.toFixed(dec) : String(Math.round(cur))) + (item.unit ?? '');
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
      // A finger may be about to scroll the list: it counts once it goes sideways, or when it is lifted.
      let sure = ev.pointerType !== 'touch';
      const startX = ev.clientX;
      if (sure) setFromPointer(ev);
      const onMove = (m: PointerEvent) => {
        if (m.pointerId !== ev.pointerId) return;
        sure ||= Math.abs(m.clientX - startX) > 5;
        if (sure) setFromPointer(m);
      };
      const done = (m: PointerEvent) => {
        if (m.pointerId !== ev.pointerId) return;
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', done);
        window.removeEventListener('pointercancel', done);
        if (m.type === 'pointerup' && !sure) setFromPointer(m);
        if (m.type === 'pointerup' || sure) item.onCommit?.();
      };
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', done);
      window.addEventListener('pointercancel', done);
    });

    wrap.appendChild(btnPrev);
    wrap.appendChild(bar);
    wrap.appendChild(btnNext);
    wrap.appendChild(valSpan);
    return { el: wrap, draw };
  };

  const onTouch = (): boolean => document.body.classList.contains('touch');

  // The size of the brush and what else it does, within reach of the thumb.
  const brushBar = document.createElement('div');
  brushBar.id = 'brush-bar';
  brushBar.className = 'worn-chassis hidden';
  const brushName = document.createElement('span');
  brushName.className = 'subbar-label';
  const brushRadius = makeRange({
    kind: 'range',
    label: '',
    min: 6,
    max: 140,
    step: 2,
    unit: ' m',
    get: () => state.terrain.radius,
    set: (v) => {
      state.terrain.radius = v;
      terrainActions.onBrushSettingsChange();
      if (activeTab === 'terrain') syncRows();
    },
  });
  const brushOther = document.createElement('button');
  brushOther.type = 'button';
  brushOther.className = 'cam-btn';
  brushOther.addEventListener('click', () => {
    brushOther.blur();
    if (state.terrain.tool === 'overhang') state.terrain.overhangMode = state.terrain.overhangMode === 'carve' ? 'push' : 'carve';
    else other = !other;
    syncToolHotbar();
    syncRows();
  });
  brushBar.append(brushName, brushRadius.el, brushOther);
  document.getElementById('tool-hotbar')?.before(brushBar);

  const syncToolHotbar = (): void => {
    const fingers = onTouch();
    const resting = fingers && lookingAround;
    const { tool } = state.terrain;
    lookButton?.classList.toggle('active', resting);
    for (const btn of toolButtons) {
      btn.classList.toggle('active', !resting && btn.dataset.tool === tool);
    }
    if (formationSubbar) {
      formationSubbar.classList.toggle('hidden', resting || tool !== 'formation');
    }
    brushBar.classList.toggle('hidden', !fingers || resting || tool === 'formation');
    brushName.textContent = toolButtons.find((b) => b.dataset.tool === tool)?.dataset.name ?? '';
    brushRadius.draw();
    brushOther.style.display = tool === 'overhang' || tool === 'flatten' ? '' : 'none';
    if (tool === 'overhang') {
      const carving = state.terrain.overhangMode === 'carve';
      brushOther.textContent = carving ? L('Carving', 'Excavando') : L('Adding', 'Añadiendo');
      brushOther.classList.toggle('active', carving);
    } else {
      brushOther.textContent = L('Beach level', 'Nivel de playa');
      brushOther.classList.toggle('active', other);
    }
    syncTouchMode();
    syncTouchHint();
    for (const btn of formationButtons) {
      btn.classList.toggle('active', btn.dataset.formation === state.terrain.formationKind);
    }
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
            label: L('Brush radius', 'Radio pincel'),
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
            label: L('Strength', 'Fuerza'),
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

      case 'formations':
        return [
          {
            kind: 'select',
            label: L('Active formation', 'Formación activa'),
            options: [
              { label: L('Stone Arch (2 clicks)', 'Arco de piedra (2 clics)'), value: 'arch' },
              { label: L('Procedural Sea Stack', 'Farallón procedural'), value: 'spire' },
              { label: L('Blowhole / Sinkhole', 'Bufón / Sima'), value: 'blowhole' },
              { label: L('Coastal Islet', 'Islote costero'), value: 'islet' },
              { label: L('Sea Cave / Grotto', 'Gruta marina'), value: 'grotto' },
            ],
            get: () => state.terrain.formationKind,
            set: (v) => {
              state.terrain.formationKind = v as FormationKind;
              state.terrain.tool = 'formation';
              syncToolHotbar();
              terrainActions.onBrushSettingsChange();
            },
          },
          { kind: 'section', title: L('Stone Arches', 'Arcos de Piedra') },
          {
            kind: 'range',
            label: L('Arch keystone height', 'Altura clave arco'),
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
            label: L('Arch thickness', 'Grosor arco'),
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
            label: L('Tunnel opening', 'Abertura túnel'),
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
            label: L('Last arch', 'Último arco'),
            btn: L('Undo', 'Deshacer'),
            run: () => terrainActions.onUndoArch(),
          },
          {
            kind: 'action',
            label: L('All arches', 'Todos los arcos'),
            btn: L('Clear', 'Borrar'),
            run: () => terrainActions.onClearArches(),
          },
          { kind: 'section', title: L('Procedural Sea Stacks', 'Farallones Procedurales') },
          {
            kind: 'range',
            label: L('Stack height', 'Altura farallón'),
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
            label: L('Stack width', 'Ancho farallón'),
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
            label: L('Tilt angle', 'Inclinación'),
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
            label: L('Last sea stack', 'Último farallón'),
            btn: L('Undo', 'Deshacer'),
            run: () => terrainActions.onUndoSpire(),
          },
          { kind: 'section', title: L('3D Caves & Overhangs', 'Cuevas y Salientes 3D') },
          {
            kind: 'select',
            label: L('3D mode', 'Modo 3D'),
            options: [
              { label: L('Push overhang', 'Empujar cornisa (Voladizo)'), value: 'push' },
              { label: L('Carve cave / shelter', 'Socavar cueva / Abrigo'), value: 'carve' },
            ],
            get: () => state.terrain.overhangMode,
            set: (v) => {
              state.terrain.overhangMode = v as 'push' | 'carve';
            },
          },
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
            label: L('Caves & overhangs', 'Cuevas y salientes'),
            btn: L('Clear', 'Limpiar'),
            run: () => terrainActions.onClearOverhangs(),
          },
        ];

      case 'map': {
        const open = terrainActions.currentMap();
        const here = isRealMap(open) ? REAL_MAPS[open].name : L('Asturian Coast', 'Costa Asturiana');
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
          load('karst', L('Asturian Coast', 'Costa Asturiana'), () => terrainActions.onPresetCala()),
          ...(Object.keys(REAL_MAPS) as RealMapId[]).map((id) =>
            load(id, L(`${REAL_MAPS[id].name} (real)`, `${REAL_MAPS[id].name} (real)`), () =>
              terrainActions.onPresetReal(id),
            ),
          ),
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
          { kind: 'section', title: L('Weather', 'Tiempo') },
          {
            kind: 'choice',
            options: WEATHER_NAMES.map((w) => ({ label: getWeatherLabel(w), value: w })),
            isOn: (v) => state.weather === v,
            set: (v) => applyWeather(state, v as WeatherName),
          },
          {
            kind: 'range',
            label: L('Gale (wind & sea)', 'Temporal (mar)'),
            min: 0,
            max: 100,
            step: 5,
            unit: '%',
            get: () => state.gale * 100,
            set: (v) => applyGale(state, v / 100),
          },
          {
            kind: 'range',
            label: L('Storm (rain, lightning)', 'Tormenta (lluvia, rayos)'),
            min: 0,
            max: 100,
            step: 5,
            unit: '%',
            get: () => state.storm * 100,
            set: (v) => applyStorm(state, v / 100),
          },
          { kind: 'section', title: L('Time of day', 'Hora del día') },
          {
            kind: 'choice',
            options: getMoments(),
            isOn: (v) => Math.abs((state.dayCycle.heading ?? state.dayCycle.timeOfDay) - Number(v)) < 0.12,
            set: (v) => {
              state.dayCycle.heading = Number(v);
            },
          },
          {
            kind: 'range',
            label: L('Solar hour', 'Hora solar'),
            min: 0,
            max: 24,
            step: 0.25,
            format: formatHour,
            get: () => state.dayCycle.timeOfDay,
            set: (v) => {
              state.dayCycle.heading = null;
              state.dayCycle.timeOfDay = v;
              applyTimeOfDay(state);
            },
          },
          {
            kind: 'toggle',
            label: L('Time goes by', 'El día avanza solo'),
            get: () => state.dayCycle.enabled,
            set: (v) => {
              state.dayCycle.enabled = v;
            },
          },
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
          { kind: 'section', title: L('Fine tuning', 'Ajuste fino') },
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
            label: L('Wave height', 'Altura oleaje'),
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
            kind: 'toggle',
            label: L('SMAA antialiasing', 'Antialiasing SMAA'),
            get: () => state.postfx.smaa,
            set: (v) => {
              state.postfx.smaa = v;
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
            kind: 'toggle',
            label: L('RCAS sharpening', 'Nitidez RCAS'),
            get: () => state.postfx.sharpen,
            set: (v) => {
              state.postfx.sharpen = v;
            },
          },
          {
            kind: 'range',
            label: L('Sharpen strength', 'Fuerza nitidez'),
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
          { kind: 'action', label: 'Puente del Diablo', btn: L('Go', 'Ir'), run: () => terrainActions.onJumpView('diablo') },
          { kind: 'action', label: 'Playa del Silencio', btn: L('Go', 'Ir'), run: () => terrainActions.onJumpView('silencio') },
          { kind: 'action', label: 'Poza de Gulpiyuri', btn: L('Go', 'Ir'), run: () => terrainActions.onJumpView('gulpiyuri') },
          { kind: 'action', label: 'Bufones de Pría', btn: L('Go', 'Ir'), run: () => terrainActions.onJumpView('bufones') },
          { kind: 'action', label: 'Costa de Llanes', btn: L('Go', 'Ir'), run: () => terrainActions.onJumpView('pradera') },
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
    showMenu(!!menuEl?.classList.contains('hidden'));
    menuToggleBtn.blur();
  });
  if (!isBenchMode) showMenu(!isHandheld);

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
    renderActiveTab();
  };

  const selectTool = (tool: BrushTool): void => {
    // On a phone, the tool in hand is put away by touching it again.
    lookingAround = onTouch() && !lookingAround && state.terrain.tool === tool;
    other = false;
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
        lookingAround = false;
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
    },
    destroy: () => {
      menuEl?.classList.add('hidden');
    },
  };

  const unsubLang = onLangChange(() => {
    syncStaticLabels();
    syncSoundButton();
    syncPauseButton();
    renderActiveTab();
  });

  syncStaticLabels();
  syncSoundButton();
  syncPauseButton();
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

    if (e.code === 'KeyM' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) {
      setSound(!terrainActions.sound.on);
      return;
    }
    if (e.code === 'KeyP' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) {
      setPaused(!paused);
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
