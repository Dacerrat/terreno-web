import {
  abs,
  cameraPosition,
  clamp,
  dot,
  exp,
  float,
  Fn,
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
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type { AtmosphereUniforms } from './atmosphereParams.js';
import {
  CLOUD_EARTH_RADIUS_KM,
  createVolumetricClouds,
  type VolumetricCloudsNodes,
} from './VolumetricClouds.js';

export interface SkyShaderNodes {
  clouds: VolumetricCloudsNodes;
  computeAtmosphereScattering: (rayDir: Node<'vec3'>) => Node<'vec3'>;
  computeCirrusLayer: (rayDir: Node<'vec3'>) => Node<'vec4'>;
  computeSkyRadiance: (
    rayDir: Node<'vec3'>,
    includeSun?: boolean,
    includeClouds?: boolean,
  ) => Node<'vec3'>;
  computeSkyRadianceForIBL: (rayDir: Node<'vec3'>) => Node<'vec3'>;
  computeCloudShadow: (worldPos: Node<'vec3'>) => Node<'float'>;
  applyAerialPerspective: (
    baseColor: Node<'vec3'>,
    worldPos: Node<'vec3'>,
    camPos: Node<'vec3'>,
  ) => Node<'vec3'>;
  createAerialFogNode: () => Node<'vec4'>;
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
    const clampedMu = max(sunMu, -0.1);
    const effMu = max(clampedMu.add(0.062), 0.022);
    const airmass = clamp(
      float(1.0).div(effMu.add(float(0.015).mul(pow(max(effMu.add(0.085), 0.03), -1.253)))),
      0.5,
      36.0,
    );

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
    const marineHorizonLift = mix(vec3(0.14, 0.17, 0.24), vec3(0.18, 0.44, 0.72), dayClear)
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
    return skyColor.mul(mix(vec3(0.92, 0.98, 1.04), vec3(0.64, 0.85, 1.18), upperZenith));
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
    const marineHorizonLift = mix(vec3(0.14, 0.16, 0.22), vec3(0.24, 0.45, 0.74), dayClear)
      .mul(float(0.36).add(uHaze.mul(0.24)))
      .mul(sunDay);

    const overcastHorizon = mix(vec3(0.1, 0.13, 0.18), vec3(0.4, 0.48, 0.58), sunDay);
    const clearHorizon = rayTerm.add(mieTerm).add(msTerm).mul(SUN_INTENSITY).add(marineHorizonLift);
    return mix(clearHorizon, overcastHorizon, smoothstep(0.68, 1.0, uCloudCoverage).mul(0.45));
  });

  // Dedicated Nubis-style Volumetric Clouds module (Base 64^3 + Detail 32^3 + Weather 512^2)
  const clouds = createVolumetricClouds(uniforms, computeLightTransmittance, computeFastHorizonColor);

  const computeBaseSkyWithSun = Fn(
    ([rd, includeSunFlag, sunPeakEnergy]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
      const upperDir = normalize(vec3(rd.x, max(rd.y, 0.006), rd.z));
      const sky = computeAtmosphereScattering(upperDir).toVar();

      // True 0.53° angular-radius solar disk seamlessly melted into physical Mie aureole (ZERO sticker ring!)
      const cosSun = dot(rd, uSunDir);
      const sunCore = pow(smoothstep(0.999985, 0.999995, cosSun), 0.65);
      const sunTrans = computeLightTransmittance(float(0.05), uSunDir.y);
      const horizonMask = smoothstep(-0.006, 0.012, rd.y);
      const sunDisc = sunTrans
        .mul(sunCore.mul(sunPeakEnergy))
        .mul(horizonMask)
        .mul(includeSunFlag);

      sky.addAssign(sunDisc);
      return sky;
    },
  );

  /**
   * Full physical sky + 1-tap high cirrus + adaptive Nubis 3D volumetric clouds
   * (used by SkyDome and reflected automatically by HorizonWater's planar reflector()!).
   */
  const computeSkyRadianceFull = Fn(
    ([rayDir, includeSunFlag, sunPeakEnergy]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
      const rd = normalize(rayDir);
      const upperDir = normalize(vec3(rd.x, max(rd.y, 0.006), rd.z));
      const sky = computeBaseSkyWithSun(rd, includeSunFlag, sunPeakEnergy);

      const cirrus = clouds.computeCirrusLayer(upperDir);
      const skyWithCirrus = mix(sky, vec3(cirrus.x, cirrus.y, cirrus.z), cirrus.w);

      const volCloud = clouds.computeVolumetricClouds(upperDir);
      const withClouds = skyWithCirrus.mul(volCloud.w).add(vec3(volCloud.x, volCloud.y, volCloud.z));

      const sunDay = smoothstep(-0.08, 0.35, uSunDir.y);
      const abyssOcean = mix(vec3(0.005, 0.014, 0.026), vec3(0.016, 0.044, 0.072), sunDay);
      const belowMix = smoothstep(-0.05, 0.0, rd.y);

      return mix(abyssOcean, withClouds, belowMix);
    },
  );

  /**
   * Fast sky + 1-tap analytic cloud reflection (used for far ocean fallback & wet-sand mirror Fresnel!).
   */
  const computeSkyRadianceClear = Fn(([rayDir, includeSunFlag]: [Node<'vec3'>, Node<'float'>]) => {
    const rd = normalize(rayDir);
    const sky = computeBaseSkyWithSun(rd, includeSunFlag, float(18.0));
    const fastCloud = clouds.computeFastCloudReflection(rd);
    const withFastCloud = mix(sky, vec3(fastCloud.x, fastCloud.y, fastCloud.z), fastCloud.w);
    const belowTint = withFastCloud.mul(vec3(0.45, 0.58, 0.72));
    const belowMix = smoothstep(-0.12, -0.005, rd.y);

    return mix(belowTint, withFastCloud, belowMix);
  });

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
    const cirrus = clouds.computeCirrusLayer(upperDir);
    const withCirrus = mix(sky, vec3(cirrus.x, cirrus.y, cirrus.z), cirrus.w);
    const fastCloud = clouds.computeFastCloudReflection(upperDir);
    const withClouds = mix(withCirrus, vec3(fastCloud.x, fastCloud.y, fastCloud.z), fastCloud.w);

    const sunDay = smoothstep(-0.08, 0.35, uSunDir.y);
    const abyssOcean = mix(vec3(0.005, 0.014, 0.026), vec3(0.018, 0.05, 0.082), sunDay);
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
  /**
   * Low sea fog ("bruma marina"): exponential height fog, density rho0 * exp(-h / H) with H a few tens
   * of metres, integrated analytically along the ray from the camera. Returns (fog colour, transmittance).
   * The first ~25 m stay clear so close-up rock keeps its contrast.
   */
  const computeSeaMist = Fn(
    ([dir, rayLen, camY]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
      const H = max(uSeaMistHeight, 1.0);
      // Balanced maritime mist for soft natural horizon transition without washing out deep navy sea
      const rho0 = uSeaMist.mul(0.0021);
      const L = max(rayLen.sub(25.0), 0.0);
      const dy = dir.y;
      const k = L.mul(dy).div(H);
      // ∫0^L exp(-(h0 + t dy)/H) dt  (limit L when the ray is horizontal)
      const pathIntegral = abs(k)
        .lessThan(1e-3)
        .select(L, H.mul(float(1.0).sub(exp(k.negate()))).div(dy));
      const tau = rho0.mul(exp(max(camY, 0.0).negate().div(H))).mul(pathIntegral);
      const transmittance = exp(tau.negate());

      // Mist colour: the horizon sky it scatters, brightened toward the sun (forward Mie).
      const horizon = computeFastHorizonColor(normalize(vec3(dir.x, 0.02, dir.z)));
      const sunTrans = computeLightTransmittance(float(0.05), uSunDir.y);
      const forward = henyeyGreenstein(dot(dir, uSunDir), float(0.6)).mul(0.9);
      const mistColor = horizon.mul(0.92).add(sunTrans.mul(forward).mul(0.35));
      return vec4(mistColor, transmittance);
    },
  );

  const computeAerialTransmittanceAndInScatter = (wPos: Node<'vec3'>, cPos: Node<'vec3'>) => {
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
    const tauTotal = tauR.add(tauM.mul(1.05));

    const farFade = smoothstep(16000.0, 26000.0, dist);
    const transmittance = exp(tauTotal.negate()).mul(float(1.0).sub(farFade));

    // Physically matched horizon & directional solar Mie in-scattering (L_in)
    const skySampleDir = normalize(vec3(dir.x, max(dir.y, 0.01), dir.z));
    const baseInScatterColor = computeFastHorizonColor(skySampleDir);
    const sunTrans = computeLightTransmittance(float(0.05), uSunDir.y);
    const miePhaseDir = henyeyGreenstein(dot(dir, uSunDir), float(0.72));
    const sunInScatterBoost = sunTrans
      .mul(miePhaseDir)
      .mul(float(0.22).add(uHaze.mul(0.32)))
      .mul(float(1.0).sub(farFade));

    const aerialInScatter = vec3(1.0, 1.0, 1.0)
      .sub(transmittance)
      .mul(baseInScatterColor.add(sunInScatterBoost));

    // Sea mist sits between the camera and the aerial-perspective haze.
    const mist = computeSeaMist(dir, dist, cPos.y);
    const mistT = mist.w;
    const transmittanceWithMist = transmittance.mul(mistT);
    const inScatter = aerialInScatter.mul(mistT).add(mist.xyz.mul(float(1.0).sub(mistT)));

    return { transmittance: transmittanceWithMist, inScatter };
  };

  const applyAerialPerspectiveImpl = Fn(
    ([colorIn, wPos, cPos]: [Node<'vec3'>, Node<'vec3'>, Node<'vec3'>]) => {
      const { transmittance, inScatter } = computeAerialTransmittanceAndInScatter(wPos, cPos);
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
   */
  const createAerialFogNode = (): Node<'vec4'> => {
    const { transmittance, inScatter } = computeAerialTransmittanceAndInScatter(
      positionWorld,
      cameraPosition,
    );
    const finalRGB = output.rgb.mul(transmittance).add(inScatter);
    return vec4(finalRGB.x, finalRGB.y, finalRGB.z, output.a);
  };

  const applySeaMistToSky = (skyColor: Node<'vec3'>, viewDir: Node<'vec3'>): Node<'vec3'> => {
    const mist = computeSeaMist(viewDir, float(12000.0), cameraPosition.y);
    return mix(mist.xyz, skyColor, mist.w);
  };

  return {
    applySeaMistToSky,
    clouds,
    computeAtmosphereScattering,
    computeCirrusLayer: clouds.computeCirrusLayer,
    computeSkyRadiance,
    computeSkyRadianceForIBL,
    computeCloudShadow: clouds.computeCloudShadow,
    applyAerialPerspective,
    createAerialFogNode,
  };
}
