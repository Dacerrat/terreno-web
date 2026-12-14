// Tectonic fold field and the procedural 768x768 m Asturian coastline heightfield.
import { SDF_HALF_XZ } from './karstTypes.js';
import {
  clamp,
  fbm2D3,
  mix,
  ridged2D3,
  smoothstep,
  valueNoise2D,
} from './karstNoise.js';

/**
 * Local geological tectonic fold field (~280 m wavelength across the 768 m coastline):
 * Ensures every headland, arch, sea-fin & nearby offshore castro shares the EXACT SAME local strike
 * and dip (like broken fragments of one rock formation), while gently folding across the coast
 * so the world never looks rigidly combed in one single direction!
 */
export function evalLocalTectonicStrike(x: number, z: number, baseAngleRad = (68 * Math.PI) / 180): number {
  const fold = (fbm2D3(x * 0.0034 + 1.9, z * 0.0034 + 4.2) - 0.5) * 0.92;
  return baseAngleRad + fold;
}

export function evalLocalTectonicDip(x: number, z: number): number {
  // Smooth anticline/syncline dip variation (-0.42 to +0.42 rad -> natural leaning strata folds!)
  return (fbm2D3(x * 0.0036 + 8.3, z * 0.0036 + 2.7) - 0.5) * 0.84;
}

/**
 * Epic 768x768 m Unified Asturian Karst Coastline (v12):
 * - Extended far inland (South +Z, away from aerial camera) with asymmetric rocky capes, jagged inlets,
 *   erosion gullies/ravines (cárcavas), stepped strata terraces & sharp angular ridges (zero "bread loaf"!)
 * - Jagged wave-cut abrasion platforms (y in [-0.5, +1.8 m]) around cliffs & offshore castros
 * - Sloping talus scree aprons where towering cliffs meet Playa del Silencio & Gulpiyuri beaches
 * - All 4 offshore castros aligned strictly to the local tectonic strike with sharp wedged crests
 */
export function evalProceduralCalaHeight(x: number, z: number): number {
  // Multi-scale geological domain warping (160 m macro + 56 m mid + 22 m rocky spur detail)
  const wMacroX = (fbm2D3(x * 0.0056 + 2.1, z * 0.0056 + 5.3) - 0.5) * 78.0;
  const wMacroZ = (fbm2D3(x * 0.0056 + 9.4, z * 0.0056 + 1.7) - 0.5) * 78.0;
  const wMidX = (fbm2D3(x * 0.017 + 13.2, z * 0.017 + 4.8) - 0.5) * 28.0;
  const wMidZ = (fbm2D3(x * 0.017 + 6.7, z * 0.017 + 18.1) - 0.5) * 28.0;
  const wFineX = (valueNoise2D(x * 0.042 + 3.4, z * 0.042 + 8.1) - 0.5) * 8.5;
  const wFineZ = (valueNoise2D(x * 0.042 + 11.9, z * 0.042 + 2.6) - 0.5) * 8.5;

  const wx = x + wMacroX + wMidX + wFineX;
  const wz = z + wMacroZ + wMidZ + wFineZ;

  // Local tectonic strike coordinates for coherent geological orientation across cape, cliffs & castros!
  const localStrike = evalLocalTectonicStrike(x, z);
  const stC = Math.cos(localStrike);
  const stS = Math.sin(localStrike);
  const strikeU = x * stC + z * stS;
  const strikeV = -x * stS + z * stC;

  const evalLobe = (
    cx: number,
    cz: number,
    rx: number,
    rz: number,
    rotRad: number,
    edgeOuter = 1.15,
    edgeInner = 0.3,
  ): number => {
    const dx = wx - cx;
    const dz = wz - cz;
    const c = Math.cos(rotRad);
    const s = Math.sin(rotRad);
    const lx = (dx * c + dz * s) / rx;
    const lz = (-dx * s + dz * c) / rz;
    const r = Math.sqrt(lx * lx + lz * lz);
    return smoothstep(edgeOuter, edgeInner, r);
  };

  // 1. EXPANDED ASYMMETRIC MAINLAND & DEEP INLAND SIERRA (extends far South +Z to +335 m, ZERO oval loaf!)
  const centralMassif = evalLobe(18.0, 215.0, 255.0, 155.0, -0.14, 1.18, 0.32);
  const southWestPeninsula = evalLobe(-195.0, 210.0, 168.0, 138.0, 0.36, 1.16, 0.32);
  const southEastPeninsula = evalLobe(205.0, 198.0, 165.0, 132.0, -0.4, 1.16, 0.32);
  // Extra dramatic southern inland promontories jutting far away from the aerial camera (breaks oval back!)
  const farSouthCapeW = evalLobe(-105.0, 305.0, 108.0, 74.0, 0.42, 1.14, 0.28) * 0.94;
  const farSouthCapeE = evalLobe(118.0, 302.0, 118.0, 78.0, -0.34, 1.14, 0.28) * 0.96;

  // Deep asymmetric bays & rocky inlets incising the back & flanks so every edge is dramatic and jagged!
  const southDeepRia = evalLobe(8.0, 338.0, 92.0, 88.0, 0.18, 1.1, 0.34);
  const southWestInlet = evalLobe(-295.0, 265.0, 96.0, 72.0, -0.35, 1.1, 0.34);
  const southEastInlet = evalLobe(295.0, 252.0, 98.0, 68.0, 0.3, 1.1, 0.34);

  // 2. DRAMATIC COASTAL HEADLANDS JUTTING INTO THE CANTABRIAN SEA
  // (a) Puente del Diablo / Castro de las Gaviotas NW headland
  const diabloHeadland = evalLobe(-148.0, -72.0, 54.0, 96.0, 0.22, 1.14, 0.3) * 0.96;
  const diabloForeSpur = evalLobe(-96.0, -34.0, 42.0, 46.0, -0.12, 1.12, 0.3) * 0.88;

  // (b) Western Gulpiyuri karst plateau promontory
  const westPlateau = evalLobe(-245.0, 76.0, 92.0, 108.0, -0.16, 1.16, 0.32) * 0.95;

  // (c) Playa del Silencio dramatic diagonal Eastern knife-ridge headland
  const silencioEastSpur = evalLobe(124.0, -14.0, 36.0, 92.0, 0.52, 1.14, 0.26) * 0.96;

  // (d) Bufones de Pría massive Eastern sheer promontory
  const bufonesHeadland = evalLobe(252.0, 14.0, 78.0, 122.0, -0.14, 1.16, 0.28) * 0.98;
  const bufonesNorthCape = evalLobe(218.0, -88.0, 44.0, 56.0, 0.28, 1.12, 0.28) * 0.92;

  // 3. GRAND INCISED BAYS & VERTICAL SEA-CHASMS
  const bayDx = wx - 36.0;
  const bayDz = wz - 14.0;
  const bayR = Math.sqrt((bayDx / 92.0) * (bayDx / 92.0) + (bayDz / 82.0) * (bayDz / 82.0));
  const silencioBayCarve = smoothstep(1.12, 0.34, bayR);
  const northBayOpen = smoothstep(26.0, -78.0, wz) * smoothstep(155.0, 32.0, Math.abs(wx - 20.0));
  const diabloChannelCut = evalLobe(-88.0, -118.0, 48.0, 58.0, 0.1, 1.1, 0.38);

  const bufChasmA =
    smoothstep(24.0, 6.5, Math.abs(wz + 12.0 - (wx - 255.0) * 0.22)) * smoothstep(218.0, 274.0, wx);
  const bufChasmB =
    smoothstep(22.0, 6.0, Math.abs(wx - 178.0 + (wz + 42.0) * 0.3)) * smoothstep(-10.0, -72.0, wz);

  const rawLand = Math.max(
    centralMassif,
    Math.max(
      southWestPeninsula,
      Math.max(
        southEastPeninsula,
        Math.max(
          farSouthCapeW,
          Math.max(
            farSouthCapeE,
            Math.max(
              diabloHeadland,
              Math.max(
                diabloForeSpur,
                Math.max(
                  westPlateau,
                  Math.max(silencioEastSpur, Math.max(bufonesHeadland, bufonesNorthCape)),
                ),
              ),
            ),
          ),
        ),
      ),
    ),
  );
  const totalCarve = Math.max(
    silencioBayCarve * 0.94,
    Math.max(
      northBayOpen * 0.88,
      Math.max(
        diabloChannelCut * 0.9,
        Math.max(
          bufChasmA * 0.82,
          Math.max(
            bufChasmB * 0.86,
            Math.max(southDeepRia * 0.9, Math.max(southWestInlet * 0.88, southEastInlet * 0.88)),
          ),
        ),
      ),
    ),
  );
  const landMask = clamp(rawLand * (1.0 - totalCarve), 0.0, 1.0);

  // 4. MACRO GEOLOGICAL RELIEF (>= 6-15 m features -> clean at 1.5 m voxels, breaks "bread loaf" domes!):
  const macroHills = fbm2D3(x * 0.0044 + 1.3, z * 0.0044 + 6.7);
  const midRoll = fbm2D3(x * 0.011 + 8.4, z * 0.011 + 2.9);

  // Sharp angular coastal sierra ridges (tectonically aligned macro crests >= 25 m wavelength!)
  const sierraCrests = ridged2D3(strikeU * 0.012 + 3.1, strikeV * 0.0065 + 7.2);
  const headlandSpines = ridged2D3(strikeU * 0.022 + 5.7, strikeV * 0.011 + 2.4);

  // Erosion gullies & ravines (cárcavas / barrancos >= 14 m wide) draining down from inland hills toward the coast!
  const gullyWarp = (fbm2D3(x * 0.014 + 4.2, z * 0.014 + 9.8) - 0.5) * 16.0;
  const gullyDrain = ridged2D3((x + gullyWarp) * 0.019 + 1.5, (z + gullyWarp) * 0.011 + 6.3);
  const gullyCarve = smoothstep(0.66, 0.96, gullyDrain) * smoothstep(0.32, 0.82, landMask) * 14.5;

  // Inland sierra elevation rising away from the north coast (+Z) with macro skyline undulation (±10 m)
  // and 3 wide natural coastal saddles/vaguadas so the distant horizon rolls organically (ZERO shaved-flat ceiling!)
  const inlandMask = smoothstep(0.42, 0.88, landMask);
  const skylineRoll =
    (fbm2D3(x * 0.0052 + 12.4, z * 0.0046 + 3.8) - 0.5) * 21.0 +
    Math.sin(x * 0.0155 + z * 0.006 + 0.9) * 5.8;
  // 3 broad natural coastal dry valleys / saddles dipping 12-18 m across the back skyline
  const saddleWest =
    Math.exp(-Math.pow((x + 155.0 - z * 0.14) / 48.0, 2.0)) * smoothstep(35.0, 175.0, z) * 15.5;
  const saddleCenter =
    Math.exp(-Math.pow((x - 18.0 + z * 0.11) / 56.0, 2.0)) * smoothstep(55.0, 195.0, z) * 17.5;
  const saddleEast =
    Math.exp(-Math.pow((x - 188.0 - z * 0.12) / 52.0, 2.0)) * smoothstep(25.0, 165.0, z) * 14.0;
  const skylineSaddles = (saddleWest + saddleCenter + saddleEast) * inlandMask;

  const southSierraRise = smoothstep(55.0, 315.0, z) * (15.5 + sierraCrests * 23.0) * inlandMask;
  const midSierraRidge =
    evalLobe(-55.0, 228.0, 165.0, 88.0, 0.22, 1.15, 0.2) * (11.5 + sierraCrests * 15.5) +
    evalLobe(135.0, 238.0, 155.0, 86.0, -0.26, 1.15, 0.2) * (13.0 + sierraCrests * 17.0);

  // Serrated vertical cliff ribs aligned to local tectonic strike on steep coastal walls
  const cliffBand = smoothstep(0.1, 0.38, landMask) * smoothstep(0.86, 0.52, landMask);
  const steepLand = Math.pow(landMask, 1.18);

  const cliffBaseH =
    steepLand * (23.0 + macroHills * 11.0 + midRoll * 6.5 + (headlandSpines - 0.35) * 13.5) +
    southSierraRise +
    midSierraRidge * inlandMask +
    skylineRoll * inlandMask -
    skylineSaddles -
    gullyCarve +
    (headlandSpines - 0.38) * 13.5 * cliffBand;

  // 5. WAVE-CUT ABRASION PLATFORMS (plataformas de abrasión / lajas dentadas entre y = -0.5 y +1.8 m)
  const shelfNoise = fbm2D3(strikeU * 0.045 + 4.1, strikeV * 0.028 + 9.2);
  const shelfFingers = ridged2D3(strikeU * 0.055 + 1.3, strikeV * 0.032 + 7.4);
  const shelfBand = smoothstep(0.035, 0.14, landMask) * smoothstep(0.36, 0.17, landMask);
  const shelfBreakup = smoothstep(0.32, 0.72, shelfNoise * 0.65 + shelfFingers * 0.35);
  const notInsideMainBeach = smoothstep(0.45, 0.92, bayR);
  const abrasionMask = shelfBand * shelfBreakup * notInsideMainBeach;
  const abrasionH = mix(-0.45, 1.75, clamp(shelfFingers * 0.75 + shelfNoise * 0.35, 0.0, 1.0));

  // 6. DEEP ATLANTIC SEABED + WIDE MONOTONIC PLAYA DEL SILENCIO CRESCENT BEACH + CLIFF-FOOT TALUS APRONS!
  const seaFloor =
    mix(-18.0, -3.6, smoothstep(1.45, 0.45, bayR)) +
    (fbm2D3(x * 0.02, z * 0.02) - 0.5) * 0.85;

  const bAxis = (z - 72.0) * 0.92 + (x - 42.0) * 0.38;
  const bCross = (x - 42.0) * 0.92 - (z - 72.0) * 0.38;
  const monotonicBeach = mix(-4.4, 4.8, smoothstep(-58.0, 42.0, bAxis));
  const beachRipple = (fbm2D3(x * 0.038, z * 0.038) - 0.5) * 0.16;
  const beachMask =
    smoothstep(94.0, 34.0, Math.abs(bCross)) *
    smoothstep(-74.0, -28.0, bAxis) *
    smoothstep(140.0, 68.0, bAxis);

  // Sloping talus scree aprons (conos de derrubios) ramping naturally where sheer cliffs meet the beach edge!
  const talusZone = smoothstep(0.16, 0.46, landMask) * smoothstep(0.68, 0.36, landMask) * beachMask;
  const talusFan = ridged2D3(x * 0.048 + 3.2, z * 0.048 + 8.7);
  const talusApronH = mix(1.2, 9.5, clamp(talusFan * 0.65 + landMask * 0.55, 0.0, 1.0));

  const coveFloor = mix(seaFloor, Math.max(seaFloor, monotonicBeach + beachRipple), beachMask);

  let cliffBody = cliffBaseH - 15.5 * (1.0 - steepLand);
  if (abrasionMask > 0.01) {
    cliffBody = Math.max(cliffBody, mix(seaFloor, abrasionH, abrasionMask));
  }
  if (talusZone > 0.01) {
    cliffBody = Math.max(cliffBody, mix(coveFloor, talusApronH, talusZone * 0.85));
  }
  let combined = Math.max(coveFloor, cliffBody);

  // 7. POZA DE GULPIYURI — hidden inland emerald sea-pool & golden crescent beach at (-230, +82)
  const gdx = x + 230.0;
  const gdz = z - 82.0;
  const gR = Math.sqrt((gdx / 40.0) * (gdx / 40.0) + (gdz / 36.0) * (gdz / 36.0));
  const gBasinMask = smoothstep(1.12, 0.48, gR);
  const gBeachH = mix(-3.2, 3.2, smoothstep(-30.0, 28.0, gdx)) + beachRipple * 0.7;
  const gChannelMask =
    smoothstep(18.0, 7.5, Math.abs(z - 81.0)) * smoothstep(-222.0, -256.0, x);
  const gChannelH = -4.2;
  if (gBasinMask > 0.001) {
    combined = mix(combined, Math.min(combined, gBeachH), gBasinMask);
  }
  if (gChannelMask > 0.001) {
    combined = mix(combined, Math.min(combined, gChannelH), gChannelMask);
  }

  // 8. 4 OFFSHORE CASTROS ALIGNED TO THE LOCAL TECTONIC STRIKE + WEDGED CRESTS + ABRASION SHELVES!
  const addCoherentCastro = (
    cx: number,
    cz: number,
    len: number,
    width: number,
    peakH: number,
    hasSecondarySpur: boolean,
  ): void => {
    const dx = wx - cx;
    const dz = wz - cz;
    const rot = evalLocalTectonicStrike(cx, cz) - Math.PI * 0.5;
    const c = Math.cos(rot);
    const s = Math.sin(rot);
    const lx = dx * c + dz * s;
    const lz = -dx * s + dz * c;
    if (Math.abs(lx) > len * 1.65 || Math.abs(lz) > width * 2.5) return;

    const asymAlong = clamp(0.55 + (lx / len) * 0.58, 0.14, 1.18);
    const asymCross = clamp(0.86 - (lz / width) * 0.32, 0.4, 1.15);
    const mainR = Math.sqrt((lx / len) * (lx / len) + (lz / width) * (lz / width));
    let mask = smoothstep(1.1, 0.2, mainR);

    if (hasSecondarySpur) {
      const sx = (lx + len * 0.54) / (len * 0.65);
      const sz = (lz - width * 0.4) / (width * 0.72);
      const spurR = Math.sqrt(sx * sx + sz * sz);
      mask = Math.max(mask, smoothstep(1.06, 0.24, spurR) * 0.68);
    }

    const castroShelfR = Math.sqrt(
      (lx / (len * 1.38)) * (lx / (len * 1.38)) + (lz / (width * 1.55)) * (lz / (width * 1.55)),
    );
    const castroShelfMask =
      smoothstep(1.12, 0.72, castroShelfR) *
      smoothstep(0.32, 0.72, shelfNoise * 0.6 + shelfFingers * 0.4);
    if (castroShelfMask > 0.01) {
      const cShelfH = mix(-0.4, 1.45, shelfFingers);
      combined = Math.max(combined, mix(-16.0, cShelfH, castroShelfMask));
    }

    if (mask < 0.005) return;
    const crag = (ridged2D3(x * 0.034 + cx * 0.05, z * 0.034 + cz * 0.05) - 0.38) * 11.5;
    const h = mix(-17.0, peakH * asymAlong * asymCross + crag + macroHills * 3.5, Math.pow(mask, 1.18));
    if (h > combined) combined = h;
  };

  addCoherentCastro(218.0, -218.0, 88.0, 26.0, 35.0, true);
  addCoherentCastro(-238.0, -210.0, 76.0, 24.0, 31.0, true);
  addCoherentCastro(62.0, -168.0, 44.0, 14.5, 28.0, false);
  addCoherentCastro(312.0, -138.0, 48.0, 16.5, 25.0, true);

  const edgeDist = Math.max(Math.abs(x), Math.abs(z));
  const perimeter = smoothstep(SDF_HALF_XZ - 4.0, SDF_HALF_XZ - 36.0, edgeDist);
  return mix(-18.0, combined, perimeter);
}
