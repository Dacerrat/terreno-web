import { Vector3 } from 'three';
import { DEFAULT_POSTFX, type PostFXSettings } from '../render/PostFX.js';
import { DEFAULT_TIME_OF_DAY, NIGHT_FLOOR_DEG, solarAnglesForHour } from '../atmosphere/solarPosition.js';

export type PresetName =
  | 'Tarde Cantábrica'
  | 'Costa Cantábrica (Mediodía)'
  | 'Hora Dorada Atlántica'
  | 'Nublado Costero'
  | 'Crepúsculo';

export interface AtmospherePresetValues {
  sunElevation: number;
  sunAzimuth: number;
  haze: number;
  ozone: number;
  cloudCoverage: number;
  cloudWindSpeed: number;
  cirrusCoverage: number;
  cirrusDensity: number;
  windSpeed: number;
  fov: number;
  exposure: number;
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
  /** Real minutes for a full 24 h day (nights pass 6x faster). */
  dayLengthMin: number;
}

export interface AtmosphereState extends AtmospherePresetValues {
  preset: PresetName;
  /** Low sea fog density, 0-1 (thickest at sea level). */
  seaMist: number;
  /** Scale height of the sea fog, metres. */
  seaMistHeight: number;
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

export const ATMOSPHERE_PRESETS: Record<PresetName, AtmospherePresetValues> = {
  'Tarde Cantábrica': {
    sunElevation: Math.round(AFTERNOON_SUN.elevation * 10) / 10,
    sunAzimuth: Math.round(AFTERNOON_SUN.azimuth),
    haze: 0.5,
    ozone: 1.4,
    cloudCoverage: 0.5,
    cloudWindSpeed: 1.0,
    cirrusCoverage: 0.3,
    cirrusDensity: 0.4,
    windSpeed: 0.75,
    fov: 48,
    exposure: 1.02,
  },
  'Costa Cantábrica (Mediodía)': {
    sunElevation: 50,
    sunAzimuth: 242,
    haze: 0.36,
    ozone: 1.4,
    cloudCoverage: 0.55,
    cloudWindSpeed: 1.0,
    cirrusCoverage: 0.24,
    cirrusDensity: 0.34,
    windSpeed: 0.72,
    fov: 48,
    exposure: 0.98,
  },
  'Hora Dorada Atlántica': {
    sunElevation: 8.5,
    sunAzimuth: 308,
    haze: 0.95,
    ozone: 1.35,
    cloudCoverage: 0.48,
    cloudWindSpeed: 0.9,
    cirrusCoverage: 0.45,
    cirrusDensity: 0.65,
    windSpeed: 0.8,
    fov: 45,
    exposure: 1.12,
  },
  'Nublado Costero': {
    sunElevation: 32,
    sunAzimuth: 195,
    haze: 1.35,
    ozone: 1.05,
    cloudCoverage: 0.86,
    cloudWindSpeed: 1.4,
    cirrusCoverage: 0.65,
    cirrusDensity: 0.75,
    windSpeed: 1.25,
    fov: 48,
    exposure: 1.14,
  },
  Crepúsculo: {
    sunElevation: 1.2,
    sunAzimuth: 336,
    haze: 0.85,
    ozone: 1.75,
    cloudCoverage: 0.52,
    cloudWindSpeed: 0.65,
    cirrusCoverage: 0.5,
    cirrusDensity: 0.7,
    windSpeed: 0.55,
    fov: 45,
    exposure: 1.18,
  },
};

export const PRESET_NAMES = Object.keys(ATMOSPHERE_PRESETS) as PresetName[];

export function createInitialState(): AtmosphereState {
  const defaultPreset: PresetName = 'Tarde Cantábrica';
  return {
    preset: defaultPreset,
    toneMapping: 'aces',
    ...ATMOSPHERE_PRESETS[defaultPreset],
    seaMist: 0.35,
    seaMistHeight: 18,
    dayCycle: { enabled: false, timeOfDay: DEFAULT_TIME_OF_DAY, dayLengthMin: 6 },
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

/** Puts the sun where it is at `state.dayCycle.timeOfDay`. */
export function applyTimeOfDay(state: AtmosphereState): void {
  const { elevation, azimuth } = solarAnglesForHour(state.dayCycle.timeOfDay);
  state.sunElevation = Math.max(NIGHT_FLOOR_DEG, elevation);
  state.sunAzimuth = azimuth;
}

/** Advances the day/night cycle; nights pass 6x faster. */
export function advanceDayCycle(state: AtmosphereState, dtSec: number): void {
  const c = state.dayCycle;
  if (!c.enabled) return;
  const hoursPerSec = 24 / (Math.max(0.5, c.dayLengthMin) * 60);
  const nightBoost = state.sunElevation <= 0 ? 6 : 1;
  c.timeOfDay = (c.timeOfDay + dtSec * hoursPerSec * nightBoost) % 24;
  applyTimeOfDay(state);
}

export function applyPresetToState(state: AtmosphereState, preset: PresetName): void {
  const values = ATMOSPHERE_PRESETS[preset];
  state.preset = preset;
  state.sunElevation = values.sunElevation;
  state.sunAzimuth = values.sunAzimuth;
  state.haze = values.haze;
  state.ozone = values.ozone;
  state.cloudCoverage = values.cloudCoverage;
  state.cloudWindSpeed = values.cloudWindSpeed;
  state.cirrusCoverage = values.cirrusCoverage;
  state.cirrusDensity = values.cirrusDensity;
  state.windSpeed = values.windSpeed;
  state.fov = values.fov;
  state.exposure = values.exposure;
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
