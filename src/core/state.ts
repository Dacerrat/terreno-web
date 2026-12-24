import { LIGHT } from './device.js';
import { Vector3 } from 'three';
import { DEFAULT_POSTFX, type PostFXSettings } from '../render/PostFX.js';
import type { ShapingBrush } from '../sculpt/brushes.js';
import type { LandformKind } from '../sculpt/landforms.js';
import { DARKEST_DEG, DEFAULT_TIME_OF_DAY, NIGHT_FLOOR_DEG, solarAnglesForHour } from '../atmosphere/solarPosition.js';

/** Kinds of weather. The hour goes apart: any of them can be had at any time of day. */
export type WeatherName = 'clear' | 'fair' | 'overcast' | 'fog' | 'gale' | 'storm';

/** The sky of a kind of weather. Each value can still be changed on its own afterwards. */
export interface SkyValues {
  haze: number;
  cloudCoverage: number;
  cloudWindSpeed: number;
  cirrusCoverage: number;
  cirrusDensity: number;
  /** Low sea fog density, 0-1 (thickest at sea level). */
  seaMist: number;
  /** Scale height of the sea fog, metres. */
  seaMistHeight: number;
}

/** What a kind of weather sets: its sky, and how far it takes the two sliders. */
export interface WeatherValues extends SkyValues {
  /** 0-1: from a light breeze to a violent gale, with the sea that goes with it. */
  gale: number;
  /** 0-1: no rain, showers, a downpour, and from two thirds on lightning. */
  storm: number;
}

export type BrushTool =
  | 'strata'
  | 'carve'
  | 'erode'
  | 'flatten'
  | 'smooth'
  | 'arch'
  | 'spire'
  | 'overhang'
  | 'formation'
  | 'shape'
  | 'landform'
  | 'water'
  | 'plants';
export type FormationKind = 'arch' | 'spire' | 'blowhole' | 'islet' | 'grotto';
/** What is painted over what grows by itself. `natural` takes the paint off. */
export type PlantKind = 'meadow' | 'flowers' | 'heath' | 'fern' | 'bare' | 'natural';
export type TerrainMode = 'sdf' | 'heightmap';
export type OverhangMode = 'push' | 'carve';
export type CameraControlMode = 'wasd' | 'orbit';
export type ToneMappingMode = 'aces' | 'agx';

export const TONE_MAPPING_LABELS: Record<string, ToneMappingMode> = {
  'ACES Filmic (Contraste)': 'aces',
  'AgX (Suave)': 'agx',
};

export const CAMERA_MODE_LABELS: Record<string, CameraControlMode> = {
  'Libre (WASD + Ratón der.)': 'wasd',
  'Órbita clásica (Ratón)': 'orbit',
};

export const OVERHANG_MODE_LABELS: Record<string, OverhangMode> = {
  'Empujar cornisa (Voladizo)': 'push',
  'Socavar cueva / abrigo': 'carve',
};

export const TERRAIN_MODE_LABELS: Record<string, TerrainMode> = {
  'SDF 3D Kárstico': 'sdf',
  'Heightmap 2D (Clásico)': 'heightmap',
};

export const BRUSH_TOOL_LABELS: Record<string, BrushTool> = {
  '1 · Alzar (Dar masa · Shift: Excavar)': 'strata',
  '2 · Excavar (Quitar masa · Shift: Alzar)': 'carve',
  '3 · Suavizar (Multi-radio)': 'smooth',
  '4 · Aplanar (Shift: Nivel playa)': 'flatten',
  '5 · Cuevas / Salientes 3D (Shift)': 'overhang',
  '6 · Formaciones (Arco, Farallón...)': 'formation',
};

export const FORMATION_KIND_LABELS: Record<string, FormationKind> = {
  'Arco de Piedra (2 clics)': 'arch',
  'Farallón Procedural (1 clic)': 'spire',
  'Bufón / Sima (1 clic)': 'blowhole',
  'Islote Costero (1 clic)': 'islet',
  'Gruta Marina (1 clic)': 'grotto',
};

export interface TerrainBrushState {
  terrainMode: TerrainMode;
  sdfFracture: number;
  sdfNotchDepth: number;
  tool: BrushTool;
  formationKind: FormationKind;
  radius: number;
  strength: number;
  strataAngleDeg: number;
  strataDip: number;
  showCursor: boolean;
  rocksEnabled: boolean;
  rockDensity: number;
  debugRocksRed: boolean;
  showTerrain: boolean;
  archHeight: number;
  archThickness: number;
  archTunnelScale: number;
  spireHeight: number;
  spireWidth: number;
  spireTiltDeg: number;
  overhangMode: OverhangMode;
  overhangVerticalScale: number;
  overhangDepth: number;
  /** The brush does its other thing, as while Shift is held. */
  brushInvert: boolean;
  shapingBrush: ShapingBrush;
  /** Metres from one terrace to the next. */
  terraceStep: number;
  landform: LandformKind;
  /** Metres from the middle to the foot of a landform, and how high it is. */
  formSize: number;
  formHeight: number;
  /** 0-1: from soft hills to bare crags. */
  formRough: number;
  /** Metres that a stream is wide where it reaches the sea. */
  streamWidth: number;
  plant: PlantKind;
}

/** Sizes that suit each landform: they are set when it is picked. */
export const LANDFORM_SIZES: Record<LandformKind, { size: number; height: number; rough: number }> = {
  range: { size: 115, height: 95, rough: 0.55 },
  mountain: { size: 170, height: 110, rough: 0.45 },
  headland: { size: 70, height: 45, rough: 0.5 },
  island: { size: 105, height: 40, rough: 0.5 },
  cove: { size: 55, height: 40, rough: 0.5 },
  valley: { size: 80, height: 34, rough: 0.35 },
};

export interface PerformanceState {
  maxPixelRatio: number;
  shadowsEnabled: boolean;
  /** Render resolution as a fraction of native, or 'auto' (lowered only while under 60 FPS). */
  renderScale: 'auto' | number;
}

export interface WaterSettingsState {
  fftEnabled: boolean;
  planarReflections: boolean;
  langmuirStreaks: boolean;
  waveHeight: number;
  choppiness: number;
  windAngleDeg: number;
  foamIntensity: number;
  /** Wave-impact spray against rock walls. */
  spray: boolean;
}

export interface VegetationState {
  enabled: boolean;
  density: number;
  heightScale: number;
  windStrength: number;
}

export interface DayCycleState {
  /** Animate the sun through the day. Always starts off. */
  enabled: boolean;
  /** Local solar time, 0-24 h. */
  timeOfDay: number;
  /** Hour the sun is on its way to since a button was pressed, or null. */
  heading: number | null;
  /** Real minutes for a full 24 h day (nights pass 6x faster). */
  dayLengthMin: number;
}

export interface AtmosphereState extends WeatherValues {
  /** Last kind of weather picked. */
  weather: WeatherName;
  /** Wind near the ground: waves, plants and spray. Follows from the gale, like the next two. */
  windSpeed: number;
  /** Times the height and the foam that the sea settings give the waves. */
  swell: number;
  whitecaps: number;
  sunElevation: number;
  sunAzimuth: number;
  ozone: number;
  fov: number;
  /** On top of what the lens opens by itself as the light fades (see `lensFor`). */
  exposure: number;
  dayCycle: DayCycleState;
  toneMapping: ToneMappingMode;
  cameraMode: CameraControlMode;
  moveSpeed: number;
  terrain: TerrainBrushState;
  water: WaterSettingsState;
  vegetation: VegetationState;
  performance: PerformanceState;
  postfx: PostFXSettings;
}

const AFTERNOON_SUN = solarAnglesForHour(DEFAULT_TIME_OF_DAY);

export const WEATHERS: Record<WeatherName, WeatherValues> = {
  clear: {
    haze: 0.36,
    cloudCoverage: 0.2,
    cloudWindSpeed: 0.8,
    cirrusCoverage: 0.12,
    cirrusDensity: 0.3,
    seaMist: 0.2,
    seaMistHeight: 18,
    gale: 0.06,
    storm: 0,
  },
  fair: {
    haze: 0.5,
    cloudCoverage: 0.5,
    cloudWindSpeed: 1.0,
    cirrusCoverage: 0.3,
    cirrusDensity: 0.4,
    seaMist: 0.35,
    seaMistHeight: 18,
    gale: 0.15,
    storm: 0,
  },
  overcast: {
    haze: 1.35,
    cloudCoverage: 0.86,
    cloudWindSpeed: 1.4,
    cirrusCoverage: 0.65,
    cirrusDensity: 0.75,
    seaMist: 0.45,
    seaMistHeight: 22,
    gale: 0.3,
    storm: 0,
  },
  fog: {
    haze: 1.2,
    cloudCoverage: 0.4,
    cloudWindSpeed: 0.5,
    cirrusCoverage: 0.4,
    cirrusDensity: 0.5,
    seaMist: 1.0,
    seaMistHeight: 60,
    gale: 0.03,
    storm: 0,
  },
  gale: {
    haze: 1.6,
    cloudCoverage: 0.93,
    cloudWindSpeed: 2.4,
    cirrusCoverage: 0.6,
    cirrusDensity: 0.7,
    seaMist: 0.55,
    seaMistHeight: 30,
    gale: 0.75,
    storm: 0,
  },
  storm: {
    haze: 1.7,
    cloudCoverage: 0.95,
    cloudWindSpeed: 2.2,
    cirrusCoverage: 0.6,
    cirrusDensity: 0.7,
    seaMist: 0.5,
    seaMistHeight: 30,
    gale: 0.45,
    storm: 0.85,
  },
};

export const WEATHER_NAMES = Object.keys(WEATHERS) as WeatherName[];

export function createInitialState(): AtmosphereState {
  return {
    weather: 'fair',
    ...WEATHERS.fair,
    windSpeed: 0.75,
    swell: 1.0,
    whitecaps: 1.0,
    sunElevation: Math.round(AFTERNOON_SUN.elevation * 10) / 10,
    sunAzimuth: Math.round(AFTERNOON_SUN.azimuth),
    ozone: 1.4,
    fov: 48,
    exposure: 1.02,
    toneMapping: 'aces',
    dayCycle: { enabled: false, timeOfDay: DEFAULT_TIME_OF_DAY, heading: null, dayLengthMin: 6 },
    cameraMode: 'wasd',
    moveSpeed: 95,
    terrain: {
      terrainMode: 'sdf',
      sdfFracture: 1.0,
      sdfNotchDepth: 1.1,
      tool: 'strata',
      formationKind: 'arch',
      radius: 32,
      strength: 0.9,
      strataAngleDeg: 68,
      strataDip: 1.25,
      showCursor: true,
      rocksEnabled: true,
      rockDensity: 0.75,
      debugRocksRed: false,
      showTerrain: true,
      archHeight: 24,
      archThickness: 1.65,
      archTunnelScale: 1.0,
      spireHeight: 28,
      spireWidth: 9.5,
      spireTiltDeg: -18,
      overhangMode: 'push',
      overhangVerticalScale: 0.52,
      overhangDepth: 1.0,
      brushInvert: false,
      shapingBrush: 'erosion',
      terraceStep: 5,
      landform: 'range',
      formSize: LANDFORM_SIZES.range.size,
      formHeight: LANDFORM_SIZES.range.height,
      formRough: LANDFORM_SIZES.range.rough,
      streamWidth: 4,
      plant: 'flowers',
    },
    water: {
      fftEnabled: true,
      planarReflections: true,
      langmuirStreaks: false,
      waveHeight: 1.0,
      choppiness: 1.05,
      windAngleDeg: 28,
      foamIntensity: 1.0,
      spray: true,
    },
    vegetation: {
      enabled: true,
      density: 1.0,
      heightScale: 1.0,
      windStrength: 1.0,
    },
    performance: {
      maxPixelRatio: 1.5,
      shadowsEnabled: true,
      renderScale: 'auto',
    },
    // On the small screen of a phone, drawn with few pixels, crisper does more than anything else for its cost.
    postfx: { ...DEFAULT_POSTFX, ao: !LIGHT, bloom: !LIGHT, ...(LIGHT ? { sharpness: 'both', sharpenStrength: 0.8 } : null) },
  };
}

/** Gives `to` every option of `from`, inside the very objects that the rest of the app holds on to. */
export function copyOptions(from: AtmosphereState, to: AtmosphereState): void {
  const own = to as unknown as Record<string, unknown>;
  for (const [key, value] of Object.entries(from)) {
    if (value !== null && typeof value === 'object') Object.assign(own[key] as object, structuredClone(value));
    else own[key] = value;
  }
}

/** The sea settings with what the weather makes of them. */
export function seaSettings({ water, swell, whitecaps }: AtmosphereState): WaterSettingsState {
  return { ...water, waveHeight: Math.min(2.4, water.waveHeight * swell), foamIntensity: water.foamIntensity * whitecaps };
}

/** Puts the sun where it is at `state.dayCycle.timeOfDay`. */
export function applyTimeOfDay(state: AtmosphereState): void {
  const { elevation, azimuth } = solarAnglesForHour(state.dayCycle.timeOfDay);
  state.sunElevation = Math.max(DARKEST_DEG, elevation);
  state.sunAzimuth = azimuth;
}

/** Advances the day/night cycle; nights pass 6x faster. An hour just picked comes first: the sun sweeps over to it. */
export function advanceDayCycle(state: AtmosphereState, dtSec: number): void {
  const c = state.dayCycle;
  if (c.heading !== null) {
    // The short way round, slowing down on arrival.
    const left = ((c.heading - c.timeOfDay + 36) % 24) - 12;
    const step = (0.8 + 1.6 * Math.abs(left)) * dtSec;
    const there = step >= Math.abs(left);
    c.timeOfDay = there ? c.heading : (c.timeOfDay + Math.sign(left) * step + 24) % 24;
    if (there) c.heading = null;
    applyTimeOfDay(state);
    return;
  }
  if (!c.enabled) return;
  const hoursPerSec = 24 / (Math.max(0.5, c.dayLengthMin) * 60);
  const nightBoost = state.sunElevation <= 0 ? 6 : 1;
  c.timeOfDay = (c.timeOfDay + dtSec * hoursPerSec * nightBoost) % 24;
  applyTimeOfDay(state);
}

export function applyWeather(state: AtmosphereState, weather: WeatherName): void {
  state.weather = weather;
  const { gale, storm, ...sky } = WEATHERS[weather];
  Object.assign(state, sky);
  applyGale(state, gale);
  applyStorm(state, storm);
}

/** The gale there is when the sea lies like a lake. */
export const CALMEST = -0.25;

/** Wind and sea, from a breeze (0) to a violent gale (1), or down to a dead calm (`CALMEST`). The sky stays as it is. */
export function applyGale(state: AtmosphereState, gale: number): void {
  state.gale = gale;
  const still = Math.max(0, gale / CALMEST);
  state.windSpeed = gale > 0 ? 0.5 + 1.667 * gale : 0.5 - 0.34 * still;
  const rough = Math.max(0, (gale - 0.3) / 0.7);
  state.swell = 1 + 1.3 * rough - 0.7 * still;
  state.whitecaps = 1 + rough;
}

/** Rain and thunder (0-1), under clouds that close and darken with them. At 0 the sky of the weather is back. */
export function applyStorm(state: AtmosphereState, storm: number): void {
  const { gale: _wind, storm: _own, ...sky } = WEATHERS[state.weather];
  Object.assign(state, sky);
  state.storm = storm;
  if (storm <= 0) return;
  const near = Math.min(1, storm / 0.45);
  const at = (own: number, there: number): number => Math.max(own, own + (there - own) * near);
  state.cloudCoverage = Math.max(sky.cloudCoverage, 0.8 + 0.2 * Math.min(1, storm / 0.75));
  state.cloudWindSpeed = at(sky.cloudWindSpeed, 1.2 + 1.6 * storm);
  state.haze = at(sky.haze, 1.4 + 0.5 * storm);
  state.seaMist = at(sky.seaMist, 0.5);
}

/** 0-1: from the first drops to a downpour. */
export function rainFor(storm: number): number {
  return Math.min(1, Math.max(0, (storm - 0.04) / 0.86));
}

/**
 * Converts elevation (degrees above horizon) and azimuth (degrees clockwise from -Z north)
 * into a normalized world-space direction vector pointing toward the sun. It goes no lower than the sky model knows.
 */
export function sunDirectionFromAngles(
  elevationDeg: number,
  azimuthDeg: number,
  target: Vector3 = new Vector3(),
): Vector3 {
  const elevRad = (Math.max(elevationDeg, NIGHT_FLOOR_DEG) * Math.PI) / 180;
  const azimRad = (azimuthDeg * Math.PI) / 180;
  const cosElev = Math.cos(elevRad);

  target.set(
    Math.sin(azimRad) * cosElev,
    Math.sin(elevRad),
    -Math.cos(azimRad) * cosElev,
  );

  return target.normalize();
}
