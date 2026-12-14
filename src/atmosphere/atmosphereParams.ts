import { Color, Vector3 } from 'three';
import { uniform } from 'three/tsl';
import type { AtmosphereState } from '../core/state.js';
import { sunDirectionFromAngles } from '../core/state.js';

export const ATMO_CONSTANTS = {
  earthRadius: 6360000,
  atmoRadius: 6460000,
  hRayleigh: 8000,
  hMie: 1200,
  betaRayleigh: [5.5e-6, 13.0e-6, 22.4e-6] as const,
  betaMieBase: 3.0e-6,
  betaOzoneBase: [0.65e-6, 1.881e-6, 0.085e-6] as const,
  mieG: 0.8,
  cirrusAltitude: 8500,
};

export function createAtmosphereUniforms(initialState: AtmosphereState) {
  const sunDir = sunDirectionFromAngles(initialState.sunElevation, initialState.sunAzimuth);
  return {
    uSunDir: uniform(sunDir),
    uSunElevationRad: uniform((initialState.sunElevation * Math.PI) / 180),
    uHaze: uniform(initialState.haze),
    uSeaMist: uniform(initialState.seaMist),
    uSeaMistHeight: uniform(initialState.seaMistHeight),
    uOzone: uniform(initialState.ozone),
    uCloudCoverage: uniform(initialState.cloudCoverage),
    uCloudWindSpeed: uniform(initialState.cloudWindSpeed),
    uCirrusCoverage: uniform(initialState.cirrusCoverage),
    uCirrusDensity: uniform(initialState.cirrusDensity),
    uWindSpeed: uniform(initialState.windSpeed),
    uTime: uniform(0),
  };
}

export type AtmosphereUniforms = ReturnType<typeof createAtmosphereUniforms>;

const _tmpSunDir = new Vector3();

export function syncAtmosphereUniforms(
  uniforms: AtmosphereUniforms,
  state: AtmosphereState,
  elapsedTime: number,
): void {
  sunDirectionFromAngles(state.sunElevation, state.sunAzimuth, _tmpSunDir);
  uniforms.uSunDir.value.copy(_tmpSunDir);
  uniforms.uSunElevationRad.value = (state.sunElevation * Math.PI) / 180;
  uniforms.uHaze.value = state.haze;
  uniforms.uSeaMist.value = state.seaMist;
  uniforms.uSeaMistHeight.value = state.seaMistHeight;
  uniforms.uOzone.value = state.ozone;
  uniforms.uCloudCoverage.value = state.cloudCoverage;
  uniforms.uCloudWindSpeed.value = state.cloudWindSpeed;
  uniforms.uCirrusCoverage.value = state.cirrusCoverage;
  uniforms.uCirrusDensity.value = state.cirrusDensity;
  uniforms.uWindSpeed.value = state.windSpeed;
  uniforms.uTime.value = elapsedTime;
}

/**
 * Smooth Kasten-Young style airmass approximation for grazing angles.
 * Avoids singularities near or slightly below the horizon.
 */
function computeAirmass(sunDirY: number, scaleFactor = 1.0): number {
  const clampedY = Math.max(sunDirY, -0.04);
  const effectiveY = Math.max(clampedY + 0.045, 0.012);
  const denom = effectiveY + 0.15 * Math.pow(effectiveY + 0.068, -1.253) * 0.08;
  return Math.min(40.0, (1.0 / Math.max(denom, 0.025)) * scaleFactor);
}

/**
 * Computes direct sun transmittance in linear RGB using the same scattering coefficients as TSL.
 */
export function computeSunTransmittanceCPU(
  sunDirY: number,
  haze: number,
  ozone: number,
  target: Color = new Color(),
): Color {
  const horizonFade = Math.min(1.0, Math.max(0.0, (sunDirY + 0.035) / 0.08));
  const airmassR = computeAirmass(sunDirY, ATMO_CONSTANTS.hRayleigh);
  const airmassM = computeAirmass(sunDirY, ATMO_CONSTANTS.hMie * 1.15);
  const airmassO = computeAirmass(sunDirY, 15000);

  const [bRr, bRg, bRb] = ATMO_CONSTANTS.betaRayleigh;
  const bM = ATMO_CONSTANTS.betaMieBase * haze;
  const [bOr, bOg, bOb] = ATMO_CONSTANTS.betaOzoneBase;

  const tauR = bRr * airmassR + bM * airmassM + bOr * ozone * airmassO;
  const tauG = bRg * airmassR + bM * airmassM + bOg * ozone * airmassO;
  const tauB = bRb * airmassR + bM * airmassM + bOb * ozone * airmassO;

  target.setRGB(
    Math.exp(-tauR) * horizonFade,
    Math.exp(-tauG) * horizonFade,
    Math.exp(-tauB) * horizonFade,
  );
  return target;
}

/**
 * Computes hemisphere sky/ground ambient colors directly from solar elevation & turbidity
 * without requiring PMREM re-baking.
 */
export function computeSkyAmbientCPU(
  sunDirY: number,
  haze: number,
  ozone: number,
  skyTarget: Color = new Color(),
  groundTarget: Color = new Color(),
): { skyIntensity: number } {
  const dayFactor = Math.min(1.0, Math.max(0.0, (sunDirY + 0.08) / 0.45));
  const twilightFactor = Math.exp(-Math.pow((sunDirY - 0.02) / 0.14, 2));
  const hazeMix = Math.min(0.65, (haze - 0.5) * 0.18);

  // Clear sky zenith-to-horizon average tint (linear space)
  const clearR = 0.18 + 0.25 * hazeMix + 0.12 * twilightFactor * (1.0 - dayFactor * 0.5);
  const clearG = 0.42 + 0.2 * hazeMix + 0.03 * twilightFactor;
  const clearB = 0.88 - 0.15 * hazeMix + 0.06 * (ozone - 1.0);

  skyTarget.setRGB(
    Math.max(0.02, clearR * (0.15 + 0.85 * dayFactor)),
    Math.max(0.03, clearG * (0.12 + 0.88 * dayFactor)),
    Math.max(0.06, clearB * (0.2 + 0.8 * dayFactor)),
  );

  // Atlantic ocean / wet coastal rock bounce tint
  groundTarget.setRGB(
    0.04 + 0.07 * dayFactor + 0.04 * twilightFactor,
    0.09 + 0.13 * dayFactor,
    0.13 + 0.17 * dayFactor,
  );

  const skyIntensity = 0.35 + 0.65 * dayFactor;
  return { skyIntensity };
}
