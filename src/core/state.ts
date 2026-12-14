import { Vector3 } from 'three';

export type PresetName =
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
  | 'overhang';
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
  '1 · Acantilado (Shift: Hundir)': 'strata',
  '2 · Cala / Playa (Shift: Subir)': 'carve',
  '3 · Suavizar (Shift: Aplanar)': 'smooth',
  '4 · Erosión Térmica': 'erode',
  '5 · Arco de Piedra (2 clics)': 'arch',
  '6 · Farallón / Aguja (1 clic)': 'spire',
  '7 · Cueva / Voladizo (Shift)': 'overhang',
};

export interface TerrainBrushState {
  terrainMode: TerrainMode;
  sdfFracture: number;
  sdfNotchDepth: number;
  tool: BrushTool;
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
}

export interface WaterSettingsState {
  fftEnabled: boolean;
  planarReflections: boolean;
  langmuirStreaks: boolean;
  waveHeight: number;
  choppiness: number;
  windAngleDeg: number;
  foamIntensity: number;
}

export interface VegetationState {
  enabled: boolean;
  density: number;
  heightScale: number;
  windStrength: number;
}

export interface AtmosphereState extends AtmospherePresetValues {
  preset: PresetName;
  toneMapping: ToneMappingMode;
  cameraMode: CameraControlMode;
  moveSpeed: number;
  terrain: TerrainBrushState;
  water: WaterSettingsState;
  vegetation: VegetationState;
  performance: PerformanceState;
}

export const ATMOSPHERE_PRESETS: Record<PresetName, AtmospherePresetValues> = {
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
  const defaultPreset: PresetName = 'Costa Cantábrica (Mediodía)';
  return {
    preset: defaultPreset,
    toneMapping: 'aces',
    ...ATMOSPHERE_PRESETS[defaultPreset],
    cameraMode: 'wasd',
    moveSpeed: 95,
    terrain: {
      terrainMode: 'sdf',
      sdfFracture: 1.0,
      sdfNotchDepth: 1.1,
      tool: 'strata',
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
    },
  };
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
