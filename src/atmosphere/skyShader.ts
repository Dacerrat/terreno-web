import type { Camera, Material } from 'three';
import {
  min,
  vec2,
  atan,
  abs,
  asin,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  degrees,
  dot,
  exp,
  float,
  Fn,
  If,
  length,
  Loop,
  max,
  mix,
  normalize,
  output,
  positionWorld,
  pow,
  smoothstep,
  sqrt,
  step,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type { WebGPURenderer } from 'three/webgpu';
import { BANK_HEIGHT, BANK_MEAN, uAirOn, uAirReach, uAirSky, uAirSun, uBanks } from './air.js';
import type { AtmosphereUniforms } from './atmosphereParams.js';
import { ClearSky } from './ClearSky.js';
import { CloudMap } from './CloudMap.js';
import { nightGlow, starsAt, uDark } from './night.js';
import { rainThickness, uFlash, uFlashDir, uRain, uRainTime } from './storm.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import {
  CLOUD_EARTH_RADIUS_KM,
  createVolumetricClouds,
  gloomAt,
  overcastAt,
  type VolumetricCloudsNodes,
} from './VolumetricClouds.js';

/** Light of the air towards the horizon and around the sun, of the mist, of its banks and of the rain. */
export type AirColours = Record<'horizon' | 'sun' | 'mist' | 'bank' | 'rain', Node<'vec3'>>;

export interface SkyShaderNodes {
  clouds: VolumetricCloudsNodes;
  cloudMap: CloudMap;
  /**
   * Once per frame, before anything that shows the sky. `key` changes when someone picks another weather. `camera`: who
   * looks at it, or null to have all of it ready.
   */
  updateClouds: (renderer: WebGPURenderer, time: number, key: string, camera: Camera | null) => void;
  /** The next `updateClouds` draws the whole sky again. */
  startOver: () => void;
  computeAtmosphereScattering: (rayDir: Node<'vec3'>) => Node<'vec3'>;
  computeSkyRadiance: (
    rayDir: Node<'vec3'>,
    includeSun?: boolean,
    includeClouds?: boolean,
  ) => Node<'vec3'>;
  /** `computeSkyRadiance` without sun nor clouds but for a glimpse of them, and with one texture less. */
  computeSkyOnTheSpot: (rayDir: Node<'vec3'>) => Node<'vec3'>;
  computeSkyRadianceForIBL: (rayDir: Node<'vec3'>) => Node<'vec3'>;
  computeCloudShadow: (worldPos: Node<'vec3'>) => Node<'float'>;
  applyAerialPerspective: (
    baseColor: Node<'vec3'>,
    worldPos: Node<'vec3'>,
    camPos: Node<'vec3'>,
  ) => Node<'vec3'>;
  createAerialFogNode: (solidToo: boolean) => Node<'vec4'>;
  airColours: (dir: Node<'vec3'>) => AirColours;
  /** What gets through the air between two points, and the light the air itself adds. */
  airOver: (worldPos: Node<'vec3'>, camPos: Node<'vec3'>, colours?: AirColours) => { transmittance: Node<'vec3'>; inScatter: Node<'vec3'> };
  /** What a direction of view gets from the whole sky through what floats in the air: fog, and falling rain. */
  airLight: (viewDir: Node<'vec3'>) => { fog: Node<'vec3'>; rain: Node<'vec3'> };
  /** Blends the low sea fog into a sky colour seen along `viewDir` from the camera. */
  applySeaMistToSky: (skyColor: Node<'vec3'>, viewDir: Node<'vec3'>) => Node<'vec3'>;
}

const PI = 3.14159265359;

const henyeyGreenstein = Fn(([cosTheta, g]: [Node<'float'>, Node<'float'>]) => {
  const g2 = g.mul(g);
  const denom = max(float(1.0).add(g2).sub(g.mul(2.0).mul(cosTheta)), 0.0025);
  return float(1.0 / (4.0 * PI)).mul(float(1.0).sub(g2)).div(pow(denom, 1.5));
});

export function createSkyShader(uniforms: AtmosphereUniforms): SkyShaderNodes {
  const { uSunDir, uHaze, uOzone, uCloudCoverage, uSeaMist, uSeaMistHeight } = uniforms;
  const overcast = overcastAt(uCloudCoverage);
  const gloom = gloomAt(uCloudCoverage);

  // Physical Earth + Atmosphere constants in kilometers (exact IEEE f32 arithmetic)
  const R_EARTH = CLOUD_EARTH_RADIUS_KM;
  const R_ATMO = 6451.0;
  const H_RAYLEIGH = 8.0;
  const H_MIE = 1.2;
  const SUN_INTENSITY = 14.8;

  // True physical Earth Rayleigh + Ozone Chappuis absorption + clean maritime Mie
  const betaRayleigh = vec3(5.5e-3, 13.0e-3, 24.5e-3);
  const betaMieBase = float(2.4e-3);
  const betaOzoneBase = vec3(0.75e-3, 2.05e-3, 0.085e-3);

  /**
   * Computes solar optical transmittance at altitude `altKm` and local sun cosine `sunMu`.
   */
  const computeLightTransmittance = Fn(([altKm, sunMu]: [Node<'float'>, Node<'float'>]) => {
    // Kasten and Young (1989): 1 air mass overhead, 6.5 with the sun at 8.5 degrees, 38 on the horizon.
    const elevation = degrees(asin(clamp(sunMu, -0.02, 1.0)));
    const airmass = float(1.0).div(max(sunMu, 0.0).add(float(0.50572).mul(pow(elevation.add(6.07995), -1.6364))));

    const dR = exp(altKm.negate().div(H_RAYLEIGH)).mul(H_RAYLEIGH);
    const dM = exp(altKm.negate().div(H_MIE)).mul(H_MIE);
    const dO = max(0.0, float(1.0).sub(abs(altKm.sub(25.0)).div(15.0))).mul(12.0);

    const betaM = vec3(betaMieBase.mul(uHaze));
    const betaO = betaOzoneBase.mul(uOzone);

    const tau = betaRayleigh
      .mul(dR.mul(airmass))
      .add(betaM.mul(1.11).mul(dM.mul(airmass)))
      .add(betaO.mul(dO.mul(airmass)));

    const shadowFade = smoothstep(-0.08, 0.02, sunMu);
    return exp(tau.negate()).mul(shadowFade);
  });

  /** 0-1: how much of the sky, on the sun's side (1) or across from it (0), a direction belongs to. */
  const towardsSun = (rd: Node<'vec3'>): Node<'float'> =>
    dot(rd.xz.div(max(length(rd.xz), 0.001)), uSunDir.xz.div(max(length(uSunDir.xz), 0.001))).mul(0.5).add(0.5);

  /** Light the haze over the sea adds near the horizon: blue by day, amber around a low sun and pink across from it. */
  const horizonTint = (rd: Node<'vec3'>, dayClear: Node<'float'>): Node<'vec3'> => {
    const towards = towardsSun(rd);
    const low = mix(vec3(0.3, 0.24, 0.3), vec3(0.95, 0.5, 0.2), towards.mul(towards));
    return mix(low, vec3(0.18, 0.44, 0.72), dayClear);
  };

  /** What eight steps of single scattering miss while the sun goes down: the whole lower sky turns to gold. */
  const goldenHour = (rd: Node<'vec3'>): Node<'vec3'> => {
    const low = smoothstep(0.34, 0.1, uSunDir.y).mul(smoothstep(-0.12, 0.03, uSunDir.y));
    const towards = towardsSun(rd);
    const near = pow(clamp(rd.y.oneMinus(), 0.0, 1.0), 3.2).mul(towards.mul(towards).mul(0.72).add(0.28));
    return mix(vec3(1.0), mix(vec3(1.06, 0.9, 0.86), vec3(1.16, 0.8, 0.42), towards), near.mul(low));
  };

  /**
   * 8-step physical atmospheric scattering (Rayleigh + Ozone + dual-lobe Mie HG + multi-scattering):
   * Deep rich cobalt-azure zenith transitioning smoothly to a bright luminous marine horizon.
   */
  const computeAtmosphereScattering = Fn(([rayDirRaw]: [Node<'vec3'>]) => {
    const rd = normalize(vec3(rayDirRaw.x, max(rayDirRaw.y, 0.008), rayDirRaw.z));
    const p0 = vec3(0.0, R_EARTH + 0.05, 0.0);

    const b = dot(p0, rd);
    const c = (R_EARTH + 0.05) * (R_EARTH + 0.05) - R_ATMO * R_ATMO;
    const disc = max(b.mul(b).sub(c), 0.0);
    const rayLen = max(b.negate().add(sqrt(disc)), 0.1);

    const STEPS = 8;
    const dt = rayLen.div(float(STEPS));

    const odR = float(0.0).toVar();
    const odM = float(0.0).toVar();
    const odO = float(0.0).toVar();
    const scatterR = vec3(0.0, 0.0, 0.0).toVar();
    const scatterM = vec3(0.0, 0.0, 0.0).toVar();
    const multiScatter = vec3(0.0, 0.0, 0.0).toVar();

    const betaM = vec3(betaMieBase.mul(uHaze));
    const betaO = betaOzoneBase.mul(uOzone);
    const sunDay = smoothstep(-0.08, 0.28, uSunDir.y);

    Loop({ start: 0, end: STEPS, type: 'int' }, ({ i }) => {
      const t = float(i).add(0.5).mul(dt);
      const pos = p0.add(rd.mul(t));
      const r = length(pos);
      const h = max(r.sub(R_EARTH), 0.0);

      const dR = exp(h.negate().div(H_RAYLEIGH));
      const dM = exp(h.negate().div(H_MIE));
      const dO = max(0.0, float(1.0).sub(abs(h.sub(25.0)).div(15.0)));

      odR.addAssign(dR.mul(dt));
      odM.addAssign(dM.mul(dt));
      odO.addAssign(dO.mul(dt));

      const viewTau = betaRayleigh
        .mul(odR)
        .add(betaM.mul(1.11).mul(odM))
        .add(betaO.mul(odO));
      const viewTrans = exp(viewTau.negate());

      const sunMu = dot(pos.div(max(r, 0.001)), uSunDir);
      const sunTrans = computeLightTransmittance(h, sunMu);
      const totalTrans = viewTrans.mul(sunTrans);

      scatterR.addAssign(dR.mul(totalTrans).mul(dt));
      scatterM.addAssign(dM.mul(totalTrans).mul(dt));

      // Pure deep azure multi-scattering lift (keeps zenith deeply saturated & horizon crisp)
      const msTint = mix(vec3(0.004, 0.009, 0.028), vec3(0.006, 0.022, 0.078), sunDay);
      multiScatter.addAssign(dR.mul(viewTrans).mul(msTint).mul(dt));
    });

    const cosTheta = dot(rd, uSunDir);
    const phaseR = float(3.0 / (16.0 * PI)).mul(float(1.0).add(cosTheta.mul(cosTheta)));

    // Smooth physical Mie aureole (melts into solar disc with ZERO pasted ring halo!)
    const phaseM = henyeyGreenstein(cosTheta, float(0.72))
      .mul(0.84)
      .add(henyeyGreenstein(cosTheta, float(0.88)).mul(0.16));

    // Crisp cool Atlantic marine horizon (ZERO warm beige/cream washout -> fresh pale cyan #b8d4e3!)
    const horizonGlow = pow(clamp(float(1.0).sub(rd.y), 0.0, 1.0), 7.5);
    const dayClear = smoothstep(0.04, 0.34, uSunDir.y);
    const marineHorizonLift = horizonTint(rd, dayClear)
      .mul(horizonGlow)
      .mul(float(0.28).add(uHaze.mul(0.14)))
      .mul(sunDay);

    const skyColor = scatterR
      .mul(betaRayleigh)
      .mul(phaseR)
      .add(scatterM.mul(betaM).mul(phaseM).mul(vec3(0.78, 0.88, 1.02)))
      .add(multiScatter.mul(float(0.024).add(uHaze.mul(0.004))))
      .mul(SUN_INTENSITY)
      .add(marineHorizonLift);

    // Fresh clean Cantabrian sky blue gradient (cool pale cyan horizon -> crisp azure zenith)
    const upperZenith = smoothstep(0.04, 0.58, rd.y).mul(dayClear);
    return skyColor.mul(mix(vec3(0.92, 0.98, 1.04), vec3(0.64, 0.85, 1.18), upperZenith)).mul(goldenHour(rd));
  });

  /**
   * 0-loop analytic horizon radiance matching computeAtmosphereScattering 1:1.
   */
  const computeFastHorizonColor = Fn(([dirRaw]: [Node<'vec3'>]) => {
    const rd = normalize(vec3(dirRaw.x, max(dirRaw.y, 0.01), dirRaw.z));
    const sunTrans = computeLightTransmittance(float(0.05), uSunDir.y);

    const cosTheta = dot(rd, uSunDir);
    const phaseR = float(3.0 / (16.0 * PI)).mul(float(1.0).add(cosTheta.mul(cosTheta)));
    const phaseM = henyeyGreenstein(cosTheta, float(0.72))
      .mul(0.84)
      .add(henyeyGreenstein(cosTheta, float(0.88)).mul(0.16));

    const sunDay = smoothstep(-0.08, 0.28, uSunDir.y);
    const dayClear = smoothstep(0.04, 0.34, uSunDir.y);
    const msTint = mix(vec3(0.004, 0.009, 0.028), vec3(0.006, 0.022, 0.078), sunDay);
    const betaM = vec3(betaMieBase.mul(uHaze));

    const rayTerm = betaRayleigh.mul(phaseR).mul(16.0).mul(sunTrans);
    const mieTerm = betaM.mul(phaseM).mul(8.2).mul(sunTrans);
    const msTerm = msTint.mul(float(0.024).add(uHaze.mul(0.005))).mul(17.0);
    const marineHorizonLift = horizonTint(rd, dayClear)
      .mul(float(0.36).add(uHaze.mul(0.24)))
      .mul(sunDay);

    const overcastHorizon = mix(vec3(0.036, 0.042, 0.052), vec3(0.345, 0.37, 0.395), sunDay).mul(gloom.mul(0.5).oneMinus());
    const clearHorizon = rayTerm.add(mieTerm).add(msTerm).mul(SUN_INTENSITY).add(marineHorizonLift);
    return mix(mix(clearHorizon.mul(goldenHour(rd)), overcastHorizon, overcast), nightGlow(rd, overcast), uDark);
  });

  const clouds = createVolumetricClouds(uniforms, computeLightTransmittance);
  const cloudMap = new CloudMap(clouds.computeClouds, clouds.wind, clouds.height, clouds.beginSky);

  /** Behind a closed deck there is no blue to show through. */
  const clearSkyAlong = (dir: Node<'vec3'>): Node<'vec3'> =>
    mix(mix(computeAtmosphereScattering(dir), computeFastHorizonColor(dir), overcast), nightGlow(dir, overcast), uDark);
  const clearSky = new ClearSky(clearSkyAlong, uSunDir, () =>
    [...uSunDir.value.toArray(), uHaze.value, uOzone.value, uCloudCoverage.value, uDark.value].join(),
  );

  /** `mapped`: read from `ClearSky` instead of worked out on the spot, for whoever has room for one more texture. */
  const baseSkyWithSun = (mapped: boolean) => Fn(
    ([rd, includeSunFlag, sunPeakEnergy]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
      const upperDir = normalize(vec3(rd.x, max(rd.y, 0.006), rd.z));
      const sky = (mapped ? clearSky.sample(upperDir) : clearSkyAlong(upperDir)).toVar();

      // True 0.53° angular-radius solar disk seamlessly melted into physical Mie aureole (ZERO sticker ring!)
      const cosSun = dot(rd, uSunDir);
      const sunCore = pow(smoothstep(0.999985, 0.999995, cosSun), 0.65);
      const sunTrans = computeLightTransmittance(float(0.05), uSunDir.y);
      const horizonMask = smoothstep(-0.006, 0.012, rd.y);
      const sunDisc = sunTrans
        .mul(sunCore.mul(sunPeakEnergy).mul(overcast.oneMinus()))
        .mul(horizonMask)
        .mul(includeSunFlag);

      sky.addAssign(sunDisc);
      return sky;
    },
  );
  const computeBaseSkyWithSun = baseSkyWithSun(true);
  const computeBaseSkyOnTheSpot = baseSkyWithSun(false);

  /** Light of the clouds in front of the sky. In the dead of night they are shapes that hide the stars. */
  const cloudLight = (dir: Node<'vec3'>, seen: Node<'vec4'>): Node<'vec3'> =>
    mix(seen.xyz, nightGlow(dir, overcast).mul(seen.w.oneMinus()).mul(0.72), uDark);

  /** Lightning lights the clouds around it from within: their thick parts stay dark against the thin ones. */
  const flashInClouds = (dir: Node<'vec3'>, seen: Node<'vec4'>): Node<'vec3'> => {
    const off = dot(dir, uFlashDir).sub(1.0);
    const relief = clamp(dot(seen.xyz, vec3(0.33)).div(max(uSunDir.y.add(0.12), 0.05)).mul(2.2), 0.45, 1.9);
    return uFlash.mul(exp(off.mul(26.0)).mul(0.9).add(exp(off.mul(5.0)).mul(0.3)).add(0.025)).mul(relief).mul(seen.w.oneMinus());
  };

  /**
   * Full physical sky + the clouds of `CloudMap`
   * (used by SkyDome and reflected automatically by HorizonWater's planar reflector()!).
   */
  const computeSkyRadianceFull = Fn(
    ([rayDir, includeSunFlag, sunPeakEnergy]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
      const rd = normalize(rayDir);
      const upperDir = normalize(vec3(rd.x, max(rd.y, 0.006), rd.z));
      const sky = computeBaseSkyWithSun(rd, includeSunFlag, sunPeakEnergy).toVar();

      const seen = cloudMap.sample(upperDir);
      If(uDark.greaterThan(0.2), () => {
        sky.addAssign(starsAt(rd).mul(smoothstep(0.2, 1.0, uDark)).mul(overcast.oneMinus()));
      });
      const withClouds = sky.mul(seen.w).add(cloudLight(upperDir, seen)).add(flashInClouds(upperDir, seen));

      // Under the horizon, only the haze that the sea ends in: from high up one looks beyond its last waves (35 km away at
      // the corners).
      const reach = max(cameraPosition.y.div(35000.0), 0.012);
      return mix(computeFastHorizonColor(vec3(rd.x, 0.01, rd.z)), withClouds, smoothstep(reach.negate(), 0.0, rd.y));
    },
  );

  /**
   * Fast sky + 1-tap analytic cloud reflection (used for far ocean fallback & wet-sand mirror Fresnel!).
   */
  const skyRadianceClear = (mapped: boolean) => Fn(([rayDir, includeSunFlag]: [Node<'vec3'>, Node<'float'>]) => {
    const rd = normalize(rayDir);
    const sky = (mapped ? computeBaseSkyWithSun : computeBaseSkyOnTheSpot)(rd, includeSunFlag, float(18.0));
    const fastCloud = clouds.computeFastCloudReflection(rd);
    const withFastCloud = mix(sky, mix(vec3(fastCloud.x, fastCloud.y, fastCloud.z), nightGlow(rd, overcast).mul(0.72), uDark), fastCloud.w);
    const belowTint = withFastCloud.mul(vec3(0.45, 0.58, 0.72));
    const belowMix = smoothstep(-0.12, -0.005, rd.y);

    return mix(belowTint, withFastCloud, belowMix);
  });
  const computeSkyRadianceClear = skyRadianceClear(true);
  const computeSkyOnTheSpot = skyRadianceClear(false);

  const computeSkyRadiance = (
    rayDir: Node<'vec3'>,
    includeSun = true,
    includeClouds = true,
  ): Node<'vec3'> => {
    const sunFlag = float(includeSun ? 1.0 : 0.0);
    return includeClouds
      ? computeSkyRadianceFull(rayDir, sunFlag, float(44.0))
      : computeSkyRadianceClear(rayDir, sunFlag);
  };

  /**
   * Ultra-fast (< 1 ms) calibrated sky + clouds for PMREMGenerator IBL:
   * Faithfully captures deep cobalt zenith, warm sunlit cloud tops, cool cloud undersides & dark Atlantic ocean bounce!
   */
  const computeSkyRadianceIBLImpl = Fn(([rayDir]: [Node<'vec3'>]) => {
    const rd = normalize(rayDir);
    const upperDir = normalize(vec3(rd.x, max(rd.y, 0.006), rd.z));
    const sky = computeBaseSkyWithSun(rd, float(1.0), float(4.0));
    const seen = cloudMap.sample(upperDir);
    const withClouds = sky.mul(seen.w).add(cloudLight(upperDir, seen));

    const sunDay = smoothstep(-0.08, 0.35, uSunDir.y);
    // Under a grey sky the sea is grey as well, and in the rain it hardly differs from it.
    const greySea = computeFastHorizonColor(vec3(rd.x, 0.02, rd.z)).mul(uRain.mul(0.3).add(0.3));
    const abyssOcean = mix(mix(vec3(0.005, 0.014, 0.026), vec3(0.018, 0.05, 0.082), sunDay), greySea, overcast);
    const belowMix = smoothstep(-0.08, 0.01, rd.y);
    return mix(abyssOcean, withClouds, belowMix);
  });

  const computeSkyRadianceForIBL = (rayDir: Node<'vec3'>): Node<'vec3'> => {
    return computeSkyRadianceIBLImpl(rayDir);
  };

  /**
   * Physically-based Aerial Perspective expressed as exact RGB Transmittance (T) & In-Scattering (L_in):
   *   finalColor = sceneColor * T + L_in
   * - Delays & thins extinction inside the first 210-250 m so foreground cliff cracks, overhangs,
   *   and dark intertidal rock keep 100% crisp deep blacks (ZERO milky fog wash!).
   * - Beyond ~220 m, wavelength-dependent Rayleigh + sea-level coastal Mie separates distant headlands & horizon.
   */
  /** Light that has bounced about in the fog has lost most of its colour. */
  const pale = (colour: Node<'vec3'>, most: number): Node<'vec3'> => mix(colour, vec3(dot(colour, vec3(0.2126, 0.7152, 0.0722))).mul(vec3(0.985, 1.0, 1.025)), most);

  const horizonAlong = (dir: Node<'vec3'>): Node<'vec3'> => computeFastHorizonColor(normalize(vec3(dir.x, max(dir.y, 0.02), dir.z)));

  /** Light of the whole sky, and of a flash, in the middle of a bank of fog: nearly the same from everywhere. */
  const skyInFog = (dir: Node<'vec3'>): Node<'vec3'> =>
    pale(mix(horizonAlong(dir), uAirSky, 0.62), 0.6).mul(0.95).add(uFlash.mul(exp(dot(dir, uFlashDir).sub(1.0).mul(4.0)).mul(0.4).add(0.1)));

  /** A thick bank as seen from outside, with the light of the sun that `AirVolume` finds in it on average. */
  const bankLight = (dir: Node<'vec3'>): Node<'vec3'> => {
    const c = dot(dir, uSunDir);
    return skyInFog(dir)
      .mul(0.8)
      .add(uAirSun.mul(henyeyGreenstein(c, float(0.76)).mul(0.2).add(henyeyGreenstein(c, float(0.42)).mul(0.3)).add(henyeyGreenstein(c, float(0.12)).mul(0.36))));
  };

  /** Metres along a ray to where the volume of air ends, 0 when there is none: nor does the mirror of the sea have one. */
  const airEnd = (dir: Node<'vec3'>, camPos: Node<'vec3'>): Node<'float'> => {
    const ahead = max(cameraViewMatrix.mul(vec4(dir, 0.0)).z.negate(), 0.2);
    return uAirReach.div(ahead).mul(uAirOn).mul(step(0.01, camPos.y));
  };

  /**
   * Low sea fog ("bruma marina"): exponential height fog, density rho0 * exp(-h / H) with H a few tens
   * of metres, integrated analytically along the ray from the camera. Returns (share of it that is banks, transmittance).
   * The first ~25 m stay clear so close-up rock keeps its contrast. Where the air is drawn as a volume (`AirVolume`) this is
   * only what lies beyond it: `from` metres. The same goes for banks of fog, of which only their mean is left here.
   */
  const mistOnTheWay = Fn(
    ([dy, rayLen, camY, from]: [Node<'float'>, Node<'float'>, Node<'float'>, Node<'float'>]) => {
      const H = max(uSeaMistHeight, 1.0);
      // Balanced maritime mist for soft natural horizon transition without washing out deep navy sea
      const rho0 = uSeaMist.mul(0.0021);
      const L = max(rayLen.sub(max(from, 25.0)), 0.0);
      const height = max(camY.add(from.mul(dy)), 0.0);
      // ∫0^L exp(-(h0 + t dy)/H) dt  (limit L when the ray is horizontal), as the difference between its two ends: with
      // the first taken out as a factor it is nothing times infinity from a kilometre up.
      const along = (h: Node<'float'>): Node<'float'> => {
        const k = L.mul(dy).div(h);
        const start = exp(height.negate().div(h));
        const end = exp(max(height.add(L.mul(dy)), 0.0).negate().div(h));
        return abs(k).lessThan(1e-3).select(L.mul(start), h.mul(start.sub(end)).div(dy));
      };
      const thin = rho0.mul(along(H));
      const banks = uBanks.mul(BANK_MEAN).mul(along(float(BANK_HEIGHT)));
      const tau = thin.add(banks);
      return vec2(banks.div(max(tau, 0.000001)), exp(tau.negate()));
    },
  );

  /** The horizon sky that the mist scatters, brightened toward the sun (forward Mie). */
  const mistLight = (dir: Node<'vec3'>): Node<'vec3'> => {
    const horizon = computeFastHorizonColor(normalize(vec3(dir.x, 0.02, dir.z)));
    const forward = henyeyGreenstein(dot(dir, uSunDir), float(0.6)).mul(0.9);
    return horizon.mul(0.92).add(computeLightTransmittance(float(0.05), uSunDir.y).mul(forward).mul(0.35));
  };

  const computeSeaMist = Fn(
    ([dir, rayLen, camY, from]: [Node<'vec3'>, Node<'float'>, Node<'float'>, Node<'float'>]) => {
      const seen = mistOnTheWay(dir.y, rayLen, camY, from);
      return vec4(mix(mistLight(dir), bankLight(dir), seen.x), seen.y);
    },
  );

  /** What falling rain scatters: the grey of the sky, and the light of a flash, more towards it. */
  const rainLight = (dir: Node<'vec3'>, horizon: Node<'vec3'>): Node<'vec3'> =>
    horizon.mul(0.9).add(uFlash.mul(exp(dot(dir, uFlashDir).sub(1.0).mul(5.0)).mul(0.34).add(0.05)));

  /** The colours air takes along a direction of view: all that is costly in it, and smooth from one direction to the next. */
  const airColours = (dir: Node<'vec3'>): AirColours => {
    const sky = normalize(vec3(dir.x, max(dir.y, 0.01), dir.z));
    // Physically matched horizon & directional solar Mie in-scattering (L_in)
    const horizon = computeFastHorizonColor(sky);
    const sun = computeLightTransmittance(float(0.05), uSunDir.y)
      .mul(henyeyGreenstein(dot(dir, uSunDir), float(0.72)))
      .mul(float(0.22).add(uHaze.mul(0.32)))
      .mul(overcast.mul(-0.85).add(1.0)); // through a closed sky it does not get
    return { horizon, sun, mist: mistLight(dir), bank: bankLight(dir), rain: rainLight(sky, horizon) };
  };

  const airOver = (wPos: Node<'vec3'>, cPos: Node<'vec3'>, colours?: AirColours): { transmittance: Node<'vec3'>; inScatter: Node<'vec3'> } => {
    const toWorld = wPos.sub(cPos);
    const dist = length(toWorld);
    const dir = toWorld.div(max(dist, 0.0001));

    // Zero extinction/in-scatter in the first ~380 m -> foreground cliffs, arches & sea stacks keep 100% pure blacks!
    // Blue coastal aerial perspective separates only far background ridges (> 500 m) and the distant ocean horizon.
    const onset = smoothstep(350.0, 560.0, dist);
    const effDistKm = max(dist.sub(360.0), 0.0).mul(0.001).mul(onset);

    // Height-integrated maritime atmospheric density (sea-spray Mie concentrated near y = 0)
    const hAvg = max(cPos.y.add(wPos.y).mul(0.5), 0.0);
    const rhoR = exp(hAvg.negate().div(8000.0));
    const rhoM = float(0.24).add(exp(hAvg.negate().div(44.0)).mul(0.76));

    // Crisp Atlantic horizon: minimal Mie washout so distant sea cuts a sharp blue line against pale cyan sky!
    const tauR = betaRayleigh.mul(effDistKm.mul(1.8).mul(rhoR));
    const tauM = vec3(betaMieBase.mul(uHaze)).mul(effDistKm.mul(2.4).mul(rhoM));
    // Salt and damp in the air set each headland apart from the one behind. The sea keeps its deep blue: it gets a third.
    const damp = exp(hAvg.div(-140.0)).mul(0.65).add(0.35);
    const land = smoothstep(1.0, 9.0, wPos.y).mul(0.7).add(0.3);
    const tauDamp = uHaze.mul(0.2).mul(damp).mul(land).mul(effDistKm);
    const tauTotal = tauR.add(tauM.mul(1.05)).add(tauDamp);

    const farFade = smoothstep(16000.0, 26000.0, dist);
    const transmittance = exp(tauTotal.negate()).mul(float(1.0).sub(farFade));

    // Sea mist sits between the camera and the aerial-perspective haze.
    const from = airEnd(dir, cPos);
    const mist = mistOnTheWay(dir.y, dist, cPos.y, from).toVar();
    // And the rain in front of it all: less than a kilometre of view in a downpour.
    const rainT = exp(rainThickness().mul(max(dist.sub(max(from, 18.0)), 0.0)).negate());
    const mistT = mist.y.mul(rainT);

    const c = colours ?? airColours(dir);
    const inScatter = vec3(1.0)
      .sub(transmittance)
      .mul(c.horizon.add(c.sun.mul(farFade.oneMinus())))
      .mul(mistT)
      .add(mix(c.mist, c.bank, mist.x).mul(mist.y.oneMinus()).mul(rainT))
      .add(c.rain.mul(rainT.oneMinus()));

    return { transmittance: transmittance.mul(mistT), inScatter };
  };

  const applyAerialPerspectiveImpl = Fn(
    ([colorIn, wPos, cPos]: [Node<'vec3'>, Node<'vec3'>, Node<'vec3'>]) => {
      const { transmittance, inScatter } = airOver(wPos, cPos);
      return colorIn.mul(transmittance).add(inScatter);
    },
  );

  const applyAerialPerspective = (
    baseColor: Node<'vec3'>,
    worldPos: Node<'vec3'>,
    camPos: Node<'vec3'>,
  ): Node<'vec3'> => {
    return applyAerialPerspectiveImpl(baseColor, worldPos, camPos);
  };

  /**
   * Scene-level physical aerial perspective node: finalColor = output.rgb * T + L_in (preserves output.a!).
   * `solidToo`: false leaves out what is solid, which gets it afterwards from `Haze`.
   */
  const createAerialFogNode = (solidToo: boolean): Node<'vec4'> =>
    (Fn as unknown as (f: (builder: { material: Material }) => Node<'vec4'>) => () => Node<'vec4'>)((builder) => {
      if (!solidToo && !builder.material.transparent) return output;
      const { transmittance, inScatter } = airOver(positionWorld, cameraPosition);
      return vec4(output.rgb.mul(transmittance).add(inScatter), output.a);
    })();

  const applySeaMistToSky = (skyColor: Node<'vec3'>, viewDir: Node<'vec3'>): Node<'vec3'> => {
    const from = airEnd(viewDir, cameraPosition);
    const mist = computeSeaMist(viewDir, float(12000.0), cameraPosition.y, from);
    const seen = mix(mist.xyz, skyColor, mist.w);
    // It falls from some nine hundred metres up, and thicker here than there: curtains, leaning with the wind.
    const up = max(viewDir.y, 0.0);
    const around = atan(viewDir.z, viewDir.x).mul(12 / Math.PI);
    const lean = around.add(up.mul(5.0)).add(uRainTime.mul(0.012));
    const broad = valueNoise2D(vec2(lean.mul(0.5).add(3.7), uRainTime.mul(0.01)));
    const strands = valueNoise2D(vec2(lean.mul(5.0), up.mul(1.7).sub(uRainTime.mul(0.05))));
    const curtains = broad.mul(1.9).add(strands.mul(0.7)).mul(smoothstep(0.42, 0.06, up)).add(0.3);
    const path = max(min(float(900.0).div(up.add(0.045)), 9000.0).sub(from), 0.0);
    const rainT = exp(uRain.mul(path).mul(curtains).mul(-0.00036));
    const horizon = computeFastHorizonColor(normalize(vec3(viewDir.x, max(viewDir.y, 0.01), viewDir.z)));
    return seen.mul(rainT).add(rainLight(viewDir, horizon).mul(rainT.oneMinus()));
  };

  return {
    airLight: (viewDir) => ({ fog: skyInFog(viewDir), rain: rainLight(viewDir, horizonAlong(viewDir)) }),
    applySeaMistToSky,
    clouds,
    cloudMap,
    updateClouds: (renderer, time, key, camera) => {
      clearSky.update(renderer);
      cloudMap.update(renderer, time, key, uSunDir.value.y, camera);
      clouds.updateShade(renderer, key);
    },
    startOver: () => {
      clearSky.startOver();
      cloudMap.startOver();
      clouds.shadeAgain();
    },
    computeAtmosphereScattering,
    computeSkyRadiance,
    computeSkyOnTheSpot: (dir) => computeSkyOnTheSpot(dir, float(0.0)),
    computeSkyRadianceForIBL,
    computeCloudShadow: clouds.computeCloudShadow,
    applyAerialPerspective,
    createAerialFogNode,
    airColours,
    airOver,
  };
}
