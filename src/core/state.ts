import { Vector3 } from 'three';
import { DEFAULT_POSTFX, type PostFXSettings } from '../render/PostFX.js';
import { DEFAULT_TIME_OF_DAY, NIGHT_FLOOR_DEG, solarAnglesForHour } from '../atmosphere/solarPosition.js';

/** Kinds of weather. The hour goes apart: any of them can be had at any time of day. */
export type WeatherName = 'clear' | 'fair' | 'overcast' | 'fog' | 'storm';

/** What a kind of weather sets. Each value can still be changed on its own afterwards. */
export interface WeatherValues {
  haze: number;
  cloudCoverage: number;
  cloudWindSpeed: number;
  cirrusCoverage: number;
  cirrusDensity: number;
  /** Wind near the ground: waves, plants and spray. */
  windSpeed: number;
  /** Times the height and the foam that the sea settings give the waves. */
  swell: number;
  whitecaps: number;
  /** Low sea fog density, 0-1 (thickest at sea level). */
  seaMist: number;
  /** Scale height of the sea fog, metres. */
  seaMistHeight: number;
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
  | 'formation';
export type FormationKind = 'arch' | 'spire' | 'blowhole' | 'islet' | 'grotto';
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
}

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
    windSpeed: 0.6,
    swell: 1.0,
    whitecaps: 1.0,
    seaMist: 0.2,
    seaMistHeight: 18,
  },
  fair: {
    haze: 0.5,
    cloudCoverage: 0.5,
    cloudWindSpeed: 1.0,
    cirrusCoverage: 0.3,
    cirrusDensity: 0.4,
    windSpeed: 0.75,
    swell: 1.0,
    whitecaps: 1.0,
    seaMist: 0.35,
    seaMistHeight: 18,
  },
  overcast: {
    haze: 1.35,
    cloudCoverage: 0.86,
    cloudWindSpeed: 1.4,
    cirrusCoverage: 0.65,
    cirrusDensity: 0.75,
    windSpeed: 1.0,
    swell: 1.0,
    whitecaps: 1.0,
    seaMist: 0.45,
    seaMistHeight: 22,
  },
  fog: {
    haze: 2.0,
    cloudCoverage: 0.8,
    cloudWindSpeed: 0.5,
    cirrusCoverage: 0.6,
    cirrusDensity: 0.7,
    windSpeed: 0.55,
    swell: 1.0,
    whitecaps: 1.0,
    seaMist: 1.0,
    seaMistHeight: 110,
  },
  storm: {
    haze: 1.7,
    cloudCoverage: 1.0,
    cloudWindSpeed: 2.6,
    cirrusCoverage: 0.6,
    cirrusDensity: 0.7,
    windSpeed: 1.65,
    swell: 1.7,
    whitecaps: 1.5,
    seaMist: 0.6,
    seaMistHeight: 34,
  },
};

export const WEATHER_NAMES = Object.keys(WEATHERS) as WeatherName[];

export function createInitialState(): AtmosphereState {
  return {
    weather: 'fair',
    ...WEATHERS.fair,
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
    postfx: { ...DEFAULT_POSTFX },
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
  state.sunElevation = Math.max(NIGHT_FLOOR_DEG, elevation);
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
  Object.assign(state, WEATHERS[weather]);
}

/**
 * Converts elevation (degrees above horizon) and azimuth (degrees clockwise from -Z north)
 * into a normalized world-space direction vector pointing toward the sun.
 */
export function sunDirectionFromAngles(
  elevationDeg: number,
  azimuthDeg: number,
  target: Vector3 = new Vector3(),
): Vector3 {
  const elevRad = (elevationDeg * Math.PI) / 180;
  const azimRad = (azimuthDeg * Math.PI) / 180;
  const cosElev = Math.cos(elevRad);

  target.set(
    Math.sin(azimRad) * cosElev,
    Math.sin(elevRad),
    -Math.cos(azimRad) * cosElev,
  );

  return target.normalize();
}
