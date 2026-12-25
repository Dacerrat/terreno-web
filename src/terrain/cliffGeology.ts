import { Texture } from 'three';
import {
  abs,
  cameraPosition,
  clamp,
  cos,
  dot,
  float,
  floor,
  Fn,
  fract,
  If,
  int,
  ivec2,
  length,
  max,
  mix,
  normalize,
  pow,
  sin,
  step,
  smoothstep,
  texture,
  textureLoad,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { NOISE_LATTICE_SIZE, noiseLatticeTexture } from './noiseLattice.js';
import { waveSize } from '../scene/CoastalWaves.js';
import { DETAIL } from '../core/device.js';
import { picture } from '../render/finer.js';
import { eitherWay } from './onlyWhere.js';

export const hash21 = Fn(([p]: [Node<'vec2'>]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

/** Value noise on the precomputed lattice: identical to hashing the corners, one fetch instead. */
export const valueNoise2D = Fn(([p]: [Node<'vec2'>]) => {
  const i = floor(p);
  const f = p.sub(i);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const cell = ivec2(int(i.x).bitAnd(NOISE_LATTICE_SIZE - 1), int(i.y).bitAnd(NOISE_LATTICE_SIZE - 1));
  const h = textureLoad(noiseLatticeTexture, cell) as unknown as Node<'vec4'>;
  return mix(mix(h.x, h.y, u.x), mix(h.z, h.w, u.x), u.y);
});

// Fast 3D world-space value noise via smoothly blended Y slices (used for mid-frequency strata domain warping!)
export const valueNoise3D = Fn(([p]: [Node<'vec3'>]) => {
  const iy = floor(p.y);
  const fy = fract(p.y);
  const uy = fy.mul(fy).mul(float(3.0).sub(fy.mul(2.0)));
  const off0 = vec2(iy.mul(17.31), iy.mul(31.73));
  const off1 = vec2(iy.add(1.0).mul(17.31), iy.add(1.0).mul(31.73));
  const n0 = valueNoise2D(p.xz.add(off0));
  const n1 = valueNoise2D(p.xz.add(off1));
  return mix(n0, n1, uy);
});

export const rotateUV2D = (uv: Node<'vec2'>, c: Node<'float'>, s: Node<'float'>): Node<'vec2'> =>
  vec2(uv.x.mul(c).sub(uv.y.mul(s)), uv.x.mul(s).add(uv.y.mul(c)));

/**
 * WGSL-uniform 5-tap Steep Parallax Occlusion Mapping (POM) with exact linear intersection refinement.
 * All 5 textureSample() calls execute in uniform control flow (keeping hardware mipmaps + anisotropy 8x).
 * Returns vec3(displacedU, displacedV, rockHeight01).
 */
export function computeParallaxUV5Tap(
  dispTex: Texture,
  baseUV: Node<'vec2'>,
  parDir: Node<'vec2'>,
): Node<'vec3'> {
  const d0 = float(1.0).sub(texture(dispTex, baseUV).x);
  const d1 = float(1.0).sub(texture(dispTex, baseUV.sub(parDir.mul(0.25))).x);
  const d2 = float(1.0).sub(texture(dispTex, baseUV.sub(parDir.mul(0.5))).x);
  const d3 = float(1.0).sub(texture(dispTex, baseUV.sub(parDir.mul(0.75))).x);
  const d4 = float(1.0).sub(texture(dispTex, baseUV.sub(parDir)).x);

  const refine = Fn(
    ([uvIn, dirIn, h0, h1, h2, h3, h4]: [
      Node<'vec2'>,
      Node<'vec2'>,
      Node<'float'>,
      Node<'float'>,
      Node<'float'>,
      Node<'float'>,
      Node<'float'>,
    ]) => {
      const hitDepth = float(1.0).toVar();

      If(h1.lessThanEqual(0.25), () => {
        const before = h0;
        const after = float(0.25).sub(h1);
        const frac = before.div(max(before.add(after), 0.0001));
        hitDepth.assign(frac.mul(0.25));
      })
        .ElseIf(h2.lessThanEqual(0.5), () => {
          const before = h1.sub(0.25);
          const after = float(0.5).sub(h2);
          const frac = before.div(max(before.add(after), 0.0001));
          hitDepth.assign(float(0.25).add(frac.mul(0.25)));
        })
        .ElseIf(h3.lessThanEqual(0.75), () => {
          const before = h2.sub(0.5);
          const after = float(0.75).sub(h3);
          const frac = before.div(max(before.add(after), 0.0001));
          hitDepth.assign(float(0.5).add(frac.mul(0.25)));
        })
        .Else(() => {
          const before = max(h3.sub(0.75), 0.0);
          const after = max(float(1.0).sub(h4), 0.0);
          const frac = before.div(max(before.add(after), 0.0001));
          hitDepth.assign(float(0.75).add(frac.mul(0.25)));
        });

      const outUV = uvIn.sub(dirIn.mul(hitDepth));
      return vec3(outUV.x, outUV.y, float(1.0).sub(hitDepth));
    },
  );

  return refine(baseUV, parDir, d0, d1, d2, d3, d4);
}

/**
 * Triplanar sampler whose wall UVs rotate by angleRad so rock bedding/flutes
 * follow the geological dip angle cleanly across X, Y, and Z cliff faces.
 */
export function sampleRotatedTriplanar(
  tex: Texture,
  wPos: Node<'vec3'>,
  weights: Node<'vec3'>,
  scale: number | Node<'float'>,
  angleRad: Node<'float'>,
): Node<'vec3'> {
  const c = cos(angleRad);
  const s = sin(angleRad);
  const tx = picture(tex, rotateUV2D(wPos.zy.mul(scale), c, s)).xyz;
  const ty = picture(tex, rotateUV2D(wPos.xz.mul(scale), c, s)).xyz;
  const tz = picture(tex, rotateUV2D(wPos.xy.mul(scale), c, s)).xyz;
  return tx.mul(weights.x).add(ty.mul(weights.y)).add(tz.mul(weights.z));
}

/**
 * Rotated triplanar normal-map sampler accepting pre-computed (optionally POM-displaced) wall UVs.
 */
export function samplePrecomputedTriplanarNormalOffset(
  norTex: Texture,
  uvX: Node<'vec2'>,
  uvY: Node<'vec2'>,
  uvZ: Node<'vec2'>,
  weights: Node<'vec3'>,
  c: Node<'float'>,
  s: Node<'float'>,
): Node<'vec3'> {
  const nxSample = picture(norTex, uvX).xyz.mul(2.0).sub(1.0);
  const nySample = picture(norTex, uvY).xyz.mul(2.0).sub(1.0);
  const nzSample = picture(norTex, uvZ).xyz.mul(2.0).sub(1.0);

  const offX = vec3(
    float(0.0),
    nxSample.x.negate().mul(s).add(nxSample.y.mul(c)),
    nxSample.x.mul(c).add(nxSample.y.mul(s)),
  );
  const offY = vec3(
    nySample.x.mul(c).add(nySample.y.mul(s)),
    float(0.0),
    nySample.x.negate().mul(s).add(nySample.y.mul(c)),
  );
  const offZ = vec3(
    nzSample.x.mul(c).add(nzSample.y.mul(s)),
    nzSample.x.negate().mul(s).add(nzSample.y.mul(c)),
    float(0.0),
  );

  return offX.mul(weights.x).add(offY.mul(weights.y)).add(offZ.mul(weights.z));
}

/**
 * AAA Height-Based Texture Blending (Height-Lerp):
 * material B fills low crevices of material A first while high ridges of A poke crisply through B.
 */
export function heightLerpWeight(
  heightA: Node<'float'>,
  heightB: Node<'float'>,
  macroBlendB: Node<'float'>,
  contrastWidth: number,
): Node<'float'> {
  const aVal = heightA.add(float(1.0).sub(macroBlendB));
  const bVal = heightB.add(macroBlendB);
  const ma = max(aVal, bVal).sub(contrastWidth);
  const wA = max(aVal.sub(ma), 0.0);
  const wB = max(bVal.sub(ma), 0.0);
  return wB.div(max(wA.add(wB), 0.0001));
}

const steepMaskForJoints = (normalY: Node<'float'>): Node<'float'> => smoothstep(0.62, 0.25, normalY);

export interface CliffGeologyResult {
  albedo: Node<'vec3'>;
  roughOffset: Node<'float'>;
  roughTarget: Node<'float'>;
  strataBump: Node<'vec3'>;
  cliffLuma: Node<'float'>;
  rockMix: Node<'float'>;
}

/**
 * Dual-texture Cantabrian coastal limestone geology:
 * - Large-scale 15-25 m warm ivory/ochre vs cool slate-grey mineral variation
 * - Vertex curvature bleaching on convex ridges (dry 0.88-0.95 roughness) & darkening in concave cracks (0.55-0.70)
 * - World-space vertical water runoff streaks (escorrentias oscuras) below ledges & rims
 * - Cheap 1-tap directional sun crevice self-shadowing (creviceSunShadow)
 * - Optional AO-to-albedo flag (false in SDF mode where 4-tap SDF AO drives material.aoNode cleanly!)
 */
export function evaluateCliffGeology(
  cliffPaleRaw: Node<'vec3'>,
  cliffSlateRaw: Node<'vec3'>,
  wPos: Node<'vec3'>,
  surfaceNormal: Node<'vec3'>,
  uStrataAngleRad: Node<'float'>,
  cavityFactor: Node<'float'>,
  curvature?: Node<'float'>,
  creviceSunShadow?: Node<'float'>,
  applyCavityToAlbedo = true,
): CliffGeologyResult {
  const curv = curvature ?? float(0.0);
  const sunCrack = creviceSunShadow ?? float(1.0);

  // Smooth regional tectonic fold modulation so bedding dips bend naturally across the 768 m coast!
  const foldSwing = valueNoise2D(wPos.xz.mul(0.0055).add(vec2(2.3, 6.1))).sub(0.5).mul(1.65);
  const ca = cos(uStrataAngleRad);
  const sa = sin(uStrataAngleRad);
  const strikePerpXZ = wPos.x.mul(0.78).add(wPos.z.mul(0.62));
  const strikeAlongXZ = wPos.z.mul(0.78).sub(wPos.x.mul(0.62));

  // Strong 3D mid-frequency domain warping + irregular per-zone phase offset
  const warp3DLow = valueNoise3D(wPos.mul(0.042).add(vec3(3.1, 7.4, 5.2))).sub(0.5).mul(6.8);
  const warp3DMid = valueNoise3D(wPos.mul(0.115).add(vec3(11.7, 2.9, 17.3))).sub(0.5).mul(3.4);
  const zoneShift = valueNoise2D(wPos.xz.mul(0.032).add(vec2(9.1, 4.7))).mul(5.8);
  const strataPhase = wPos.y
    .mul(ca)
    .sub(strikePerpXZ.mul(sa).mul(foldSwing))
    .add(strikeAlongXZ.mul(0.12))
    .mul(0.19)
    .add(warp3DLow)
    .add(warp3DMid)
    .add(zoneShift);

  const bandBroad = sin(strataPhase.mul(0.78)).mul(0.5).add(0.5);
  const bandFine = sin(strataPhase.mul(1.85).add(warp3DMid.mul(1.4))).mul(0.5).add(0.5);
  const strataBlend = smoothstep(0.16, 0.84, bandBroad.mul(0.58).add(bandFine.mul(0.42)));

  // Large-scale 35-95 m mineral variation (warm ivory/ochre dry limestone vs cool slate-grey damp karst)
  // Plus ultra-macro 120 m geological variation so zero tiling shows across the 700 m coastline!
  const mineralMacro = valueNoise2D(wPos.xz.mul(0.014).add(vec2(5.4, 21.8)));
  const mineralZone = valueNoise2D(wPos.xz.mul(0.045).add(vec2(13.7, 5.2)));
  const mineralVert = valueNoise3D(wPos.mul(0.075).add(vec3(4.3, 9.8, 2.1)));
  const warmCoolMix = smoothstep(
    0.2,
    0.8,
    mineralMacro.mul(0.36).add(mineralZone.mul(0.38)).add(mineralVert.mul(0.26)),
  );

  const rockMix = smoothstep(
    0.26,
    0.74,
    mineralZone.mul(0.45).add(strataBlend.mul(0.32)).add(mineralVert.mul(0.23)),
  );

  // Bright, warm, sun-bleached Cantabrian limestone albedos (matching real Playa de la Arnía / Silencio photography!):
  // Sunlit cream/buff/warm light-grey limestone (~0.24-0.44 linear) instead of dark lead-grey!
  const paleLuma = dot(cliffPaleRaw, vec3(0.299, 0.587, 0.114));
  const paleGraded = mix(vec3(paleLuma, paleLuma, paleLuma), cliffPaleRaw, 0.55).mul(
    vec3(0.84, 0.79, 0.71),
  );

  const slateLuma = dot(cliffSlateRaw, vec3(0.299, 0.587, 0.114));
  const slateGraded = mix(vec3(slateLuma, slateLuma, slateLuma), cliffSlateRaw, 0.48).mul(
    vec3(0.62, 0.61, 0.58),
  );

  const dualRockBase = mix(paleGraded, slateGraded, rockMix.mul(0.75));
  const cliffLuma = mix(paleLuma, slateLuma, rockMix);

  // Warm weathered cream/ochre/iron-oxide limestone beds vs pale bleached bone-white karst (matching real Cantabrian flysch!)
  const wallBeddingMask = smoothstep(0.88, 0.42, surfaceNormal.y);
  const softStrata = mix(float(0.5), strataBlend, wallBeddingMask);
  const warmIvoryOchre = mix(
    vec3(1.18, 1.08, 0.9),
    vec3(1.26, 0.95, 0.64),
    bandFine.mul(0.62).mul(wallBeddingMask).add(mineralVert.mul(0.38)),
  );
  const coolSlateGrey = mix(vec3(0.74, 0.79, 0.86), vec3(1.02, 1.0, 0.95), softStrata);
  const mineralTint = mix(coolSlateGrey, warmIvoryOchre, warmCoolMix.mul(0.76).add(0.22));

  // --- Bedding planes & joints (relief the 1.5 m voxel mesh can't hold) ---
  // Limestone beds ~3-5 m thick: each bed is a near-flat tread ending in a short steep riser, with a
  // dark undercut seam where the softer marl between beds has weathered back. Drawn as a normal
  // perturbation (so ledges catch the sun) plus an albedo seam, both faded with distance (anti-aliasing).
  const camDistGeo = length(wPos.sub(cameraPosition)).div(DETAIL);
  const reliefFade = smoothstep(320.0, 70.0, camDistGeo);
  const seamFade = smoothstep(220.0, 45.0, camDistGeo);
  // Direction across the beds (strata-plane normal, tilted by the regional fold).
  const bedAxis = normalize(vec3(sa.mul(foldSwing).mul(-0.78), ca, sa.mul(foldSwing).mul(-0.62)));
  // Beds stay nearly parallel: only a fraction of the colour-band warp, plus a slow thickness wobble.
  const bedPhase = wPos.y
    .mul(ca)
    .sub(strikePerpXZ.mul(sa).mul(foldSwing))
    .add(strikeAlongXZ.mul(0.12))
    .mul(0.19)
    .add(warp3DLow.mul(0.16))
    .add(zoneShift.mul(0.2));
  const bedCoord = bedPhase.mul(1.32);
  const bedP = fract(bedCoord);
  const riser = smoothstep(0.86, 0.97, bedP);
  // d(height)/d(bedCoord): steep at the riser, slightly negative on the tread (beds dip outward).
  const riserSlope = riser.mul(float(1.0).sub(riser)).mul(4.0).mul(2.6).sub(0.18);
  const tangentBed = bedAxis.sub(surfaceNormal.mul(dot(bedAxis, surfaceNormal)));
  const seam = smoothstep(0.94, 0.96, bedP).mul(smoothstep(0.99, 0.975, bedP));
  // Seams come and go (marl only weathers back in places): never a continuous ring around a stack.
  // Each seam is cut into ~11 m stretches along strike, ~60 % kept, with soft ends: one cheap hash
  // instead of a noise lookup on every rock pixel.
  const bedIdx = floor(bedCoord);
  const segCoord = strikeAlongXZ.mul(0.09).add(bedIdx.mul(0.37));
  const segT = fract(segCoord);
  const segKeep = step(0.4, fract(sin(floor(segCoord).mul(12.9898).add(bedIdx.mul(78.233))).mul(43758.5453)));
  const seamPresence = segKeep.mul(smoothstep(0.0, 0.15, segT)).mul(smoothstep(1.0, 0.85, segT));
  // Ledge relief only on true walls and only where the seam is open: on rounded stacks a continuous
  // riser band reads as a dark ring painted around the rock.
  const steepWall = smoothstep(0.6, 0.25, surfaceNormal.y);
  const bedBump = tangentBed
    .mul(riserSlope.mul(-0.22))
    .mul(mix(float(0.25), float(1.0), seamPresence))
    .mul(steepWall)
    .mul(reliefFade);
  const seamDark = seam.mul(seamPresence).mul(wallBeddingMask).mul(steepMaskForJoints(surfaceNormal.y)).mul(seamFade);

  // Vertical joints (diaclasas) ~6-9 m apart along strike, broken up so they don't run forever.
  const jointWarp = valueNoise3D(wPos.mul(0.06).add(vec3(1.3, 8.2, 4.4))).sub(0.5).mul(1.4);
  const jointCoord = strikeAlongXZ.mul(0.135).add(jointWarp);
  const jointP = fract(jointCoord);
  const jointLine = smoothstep(0.0, 0.025, jointP).mul(smoothstep(0.075, 0.03, jointP));
  const jointPresence = smoothstep(0.42, 0.62, valueNoise3D(wPos.mul(0.045).add(vec3(7.0, 2.0, 9.0))));
  const jointMask = jointLine.mul(jointPresence).mul(steepMaskForJoints(surfaceNormal.y)).mul(seamFade);
  const strikeDir = normalize(vec3(-0.62, 0.0, 0.78));
  const jointBump = strikeDir
    .sub(surfaceNormal.mul(dot(strikeDir, surfaceNormal)))
    .mul(smoothstep(0.0, 0.03, jointP).sub(smoothstep(0.03, 0.075, jointP)).mul(-0.5))
    .mul(jointPresence)
    .mul(steepMaskForJoints(surfaceNormal.y))
    .mul(reliefFade);

  // --- Organic Top-Surface Karst Fracture Relief (normal.y > 0.42, y > 3.5 m) ---
  // Pure domain-warped organic ridged noise (ZERO fract() / orthogonal tile grids!)
  // Computes finite-difference gradient of organic broken limestone cracks for natural 3D relief!
  const topKarstMask = smoothstep(0.42, 0.78, surfaceNormal.y)
    .mul(smoothstep(3.5, 8.5, wPos.y))
    .mul(reliefFade);

  // Strong multi-scale domain warp so fractures meander organically like real weathered karst rock
  const wA = valueNoise2D(wPos.xz.mul(0.11).add(vec2(5.4, 11.2))).sub(0.5).mul(5.2);
  const wB = valueNoise2D(wPos.xz.mul(0.13).add(vec2(19.7, 3.1))).sub(0.5).mul(5.2);
  const wFineA = valueNoise2D(wPos.xz.mul(0.42).add(vec2(8.3, 14.9))).sub(0.5).mul(1.3);
  const wFineB = valueNoise2D(wPos.xz.mul(0.47).add(vec2(23.6, 6.2))).sub(0.5).mul(1.3);

  const karstP = wPos.xz.add(vec2(wA, wB)).add(vec2(wFineA, wFineB));
  // Non-orthogonal rotated coordinates for 2 organic ridged fracture octaves
  const kCoord1 = vec2(karstP.x.mul(0.28).add(karstP.y.mul(0.14)), karstP.y.mul(0.31).sub(karstP.x.mul(0.12)));
  const kCoord2 = vec2(karstP.x.mul(0.68).sub(karstP.y.mul(0.38)), karstP.y.mul(0.62).add(karstP.x.mul(0.41)));

  const nK1 = valueNoise2D(kCoord1);
  const nK2 = valueNoise2D(kCoord2);
  // Sharp meandering crevices where noise crosses 0.5 -> pow(1 - |2n-1|, 5)
  const ridge1 = pow(float(1.0).sub(abs(nK1.mul(2.0).sub(1.0))), 5.0);
  const ridge2 = pow(float(1.0).sub(abs(nK2.mul(2.0).sub(1.0))), 4.0);
  const karstOrganicCrack = clamp(ridge1.mul(0.75).add(ridge2.mul(0.48)), 0.0, 1.0).mul(topKarstMask);

  // Organic 2-tap directional height gradient + crisp fine rock micro-bump on top & shoulder limestone!
  const eps = float(0.2);
  const nK1X = valueNoise2D(kCoord1.add(vec2(eps, 0.0)));
  const nK1Z = valueNoise2D(kCoord1.add(vec2(0.0, eps)));
  const nK2X = valueNoise2D(kCoord2.add(vec2(eps.mul(1.5), 0.0)));
  const nK2Z = valueNoise2D(kCoord2.add(vec2(0.0, eps.mul(1.5))));
  const hCenter = nK1.mul(0.58).add(nK2.mul(0.42)).sub(karstOrganicCrack.mul(0.55));
  const hDx = nK1X.mul(0.58).add(nK2X.mul(0.42)).sub(hCenter);
  const hDz = nK1Z.mul(0.58).add(nK2Z.mul(0.42)).sub(hCenter);

  const topOrganicBump = vec3(hDx.mul(-3.4), float(0.0), hDz.mul(-3.4)).mul(topKarstMask);

  // Stronger sub-vertical flysch bedding bump on steep walls for sharp Cantabrian slab shadows!
  const strataBump = bedBump.mul(1.55).add(jointBump.mul(1.45)).add(topOrganicBump);

  // World-space vertical rainwater / cyanobacteria runoff streaks (escorrentías oscuras)
  // Strongly stretched along Y, concentrated in recessed fissures & below ledges/overhangs!
  const horizA = wPos.x.mul(0.81).add(wPos.z.mul(0.59));
  const horizB = wPos.x.mul(0.53).sub(wPos.z.mul(0.85));
  const streakMacro = valueNoise2D(vec2(horizA.mul(0.3), wPos.y.mul(0.015)));
  const streakMid = valueNoise2D(vec2(horizB.mul(0.72), wPos.y.mul(0.032)));
  const streakFine = valueNoise2D(vec2(horizA.mul(1.45), wPos.y.mul(0.06)));
  const steepMask = smoothstep(0.76, 0.24, surfaceNormal.y);
  const creviceStreakBias = float(0.55).add(smoothstep(0.18, -0.32, curv).mul(0.65));
  const underLedgeBoost = smoothstep(1.6, 6.5, wPos.y).mul(creviceStreakBias);
  const streakMask = clamp(
    smoothstep(
      0.42,
      0.78,
      streakMacro.mul(0.45).add(streakMid.mul(0.35)).add(streakFine.mul(0.2)),
    )
      .mul(steepMask)
      .mul(underLedgeBoost),
    0.0,
    1.0,
  );

  // Vertex Curvature / Convexity: bleach exposed arrises up to ~0.32 linear, carve deep dark joints in concavities
  const convexEdge = smoothstep(0.06, 0.48, curv);
  const concaveCrevice = smoothstep(-0.03, -0.42, curv);

  const macroPatch = valueNoise2D(wPos.xz.mul(0.038).add(vec2(2.1, 17.3)));
  const macroVar = mix(0.82, 1.16, macroPatch);

  // Crisp 1-tap directional sun crevice shadow + strong fissure cavity contrast
  const crackShade = mix(vec3(0.22, 0.26, 0.34), vec3(1.0, 1.0, 1.0), sunCrack);

  let rockAlbedo = dualRockBase
    .mul(mineralTint)
    .mul(macroVar)
    .mul(crackShade);

  // Deep charcoal/slate cyanobacteria vertical runoff streaks contrasting against sunlit limestone
  const charcoalStreakCol = vec3(0.032, 0.038, 0.046);
  rockAlbedo = mix(rockAlbedo, charcoalStreakCol, streakMask.mul(0.76));

  // Bleached convex limestone ridges (~0.28-0.33 linear max) & deeply darkened concave cracks
  const bleachedChalk = rockAlbedo.mul(vec3(1.36, 1.33, 1.26)).add(vec3(0.032, 0.03, 0.026));
  rockAlbedo = mix(rockAlbedo, bleachedChalk, convexEdge.mul(0.56).mul(float(1.0).sub(streakMask.mul(0.6))));
  rockAlbedo = rockAlbedo.mul(
    mix(vec3(1.0, 1.0, 1.0), vec3(0.34, 0.4, 0.5), concaveCrevice.mul(0.76)),
  );

  // Only multiply cavityFactor into albedo for legacy 2D heightmap / 3D rocks (SDF mode routes AO strictly to aoNode!)
  if (applyCavityToAlbedo) {
    const cavitySharp = pow(clamp(cavityFactor, 0.04, 1.0), 1.55);
    const cavityTint = mix(vec3(0.3, 0.39, 0.56), vec3(1.09, 1.07, 1.02), cavitySharp);
    rockAlbedo = rockAlbedo.mul(cavityTint);
  }

  const pocketNoise = valueNoise2D(wPos.xz.mul(0.09).add(vec2(wPos.y.mul(0.05), 9.1)));
  // Strictly gentle sunlit ledges (normal.y > 0.76 + open AO) -> ZERO green blotches on steep vertical cliff walls!
  const olivePocket = smoothstep(0.76, 0.9, surfaceNormal.y)
    .mul(smoothstep(0.46, 0.82, cavityFactor))
    .mul(smoothstep(9.0, 16.0, wPos.y))
    .mul(smoothstep(0.56, 0.82, pocketNoise))
    .mul(float(1.0).sub(convexEdge.mul(0.8)));
  rockAlbedo = mix(rockAlbedo, vec3(0.21, 0.29, 0.14), olivePocket.mul(0.58));

  // Crisp high-frequency coastal crustose lichen (replaces old soft yellow polka-dots!):
  // Fine dry chalky-grey lichen flecks on sunlit upper limestone ridges + subtle fine ochre crust near salt-spray!
  const lichenMacro = valueNoise2D(wPos.xz.mul(0.22).add(vec2(4.3, wPos.y.mul(0.18))));
  const lichenFine = valueNoise2D(wPos.xz.mul(1.45).add(vec2(wPos.y.mul(1.15), 11.7)));
  const lichenSpeck = valueNoise2D(wPos.xz.mul(3.8).add(vec2(19.3, wPos.y.mul(2.9))));
  const fineCrustLichen = smoothstep(0.62, 0.84, lichenMacro.mul(0.42).add(lichenFine.mul(0.36)).add(lichenSpeck.mul(0.22)))
    .mul(smoothstep(8.0, 16.0, wPos.y))
    .mul(smoothstep(0.25, 0.72, surfaceNormal.y));
  rockAlbedo = mix(rockAlbedo, vec3(0.34, 0.35, 0.31), fineCrustLichen.mul(0.32));

  // Richer micro-crevice darkening & bone-white bleached limestone ridges (kills uniform "wet cement" look!)
  const karstCrackColor = vec3(0.032, 0.03, 0.025);
  rockAlbedo = mix(rockAlbedo, karstCrackColor, karstOrganicCrack.mul(0.82));
  rockAlbedo = rockAlbedo.mul(mix(float(0.88), float(1.18), smoothstep(0.22, 0.78, nK1).mul(topKarstMask)));

  // Undercut bedding seams & open joints read as crisp dark fractures.
  rockAlbedo = rockAlbedo.mul(float(1.0).sub(seamDark.mul(0.42)).sub(jointMask.mul(0.42)));
  // Tread tops of each bed weather paler than the risers.
  rockAlbedo = rockAlbedo.mul(mix(float(1.0), float(1.08), smoothstep(0.1, 0.6, bedP).mul(wallBeddingMask).mul(seamFade)));

  // Completely matte dry coastal limestone (0.88-0.98) -> kills any rubbery/plastic rock sheen!
  const dryWashedRough = mix(float(0.84), float(0.96), warmCoolMix);
  const ridgeDryRough = mix(dryWashedRough, float(0.98), convexEdge.mul(0.7));
  const dampFactor = clamp(streakMask.mul(0.55).add(concaveCrevice.mul(0.4)).add(karstOrganicCrack.mul(0.25)), 0.0, 1.0);
  const roughTarget = clamp(mix(ridgeDryRough, float(0.72), dampFactor), 0.72, 0.98);

  const roughOffset = streakMask.mul(-0.18).add(convexEdge.mul(0.08));

  return {
    albedo: rockAlbedo,
    roughOffset,
    roughTarget,
    strataBump,
    cliffLuma,
    rockMix,
  };
}

/**
 * On real maps heath and grass hold on to slopes of up to ~50 degrees, as they do on this coast. Maps the true
 * slope (cosine) to the one the planting rules were written for. Same numbers in ProceduralGrass.
 */
export const plantSlope = (ny: Node<'float'>): Node<'float'> => clamp(ny.mul(0.72).add(0.33), 0.0, 1.0);
/** Metres the salt line (no plants below) comes down on real maps, whose coves are sheltered... */
export const REAL_SALT_DROP = 3.5;
/** ...and goes up again where the waves of a storm reach (see `RealLand.spray`). */
export const SPRAY_SALT = 8;

export interface CoastalSurfaceBlend {
  grassAlbedo: Node<'vec3'>;
  sandAlbedo: Node<'vec3'>;
  rimDirtAlbedo: Node<'vec3'>;
  wGrass: Node<'float'>;
  wSand: Node<'float'>;
  wRimDirt: Node<'float'>;
  wCliff: Node<'float'>;
  clumpTuft: Node<'float'>;
  gravelMask: Node<'float'>;
}

/**
 * AAA Height-Lerp coastal surface blending:
 * - Zero mossy green line between beach sand and cliff rock (removed coast_sand_rocks_02 seam)
 * - Sand physically fills low cracks of limestone first while high rock ridges cut cleanly through sand
 * - Clumpy coastal scrub breaks cleanly against upper cliff rock via real height maps
 */
export function evaluateCoastalSurfaceBlend(
  grassRaw: Node<'vec3'>,
  sandRaw: Node<'vec3'>,
  wPos: Node<'vec3'>,
  surfaceNormalY: Node<'float'>,
  rockHeight: Node<'float'>,
  sandHeight: Node<'float'>,
  grassHeight: Node<'float'>,
  curvature?: Node<'float'>,
  uStrataAngleRad?: Node<'float'>,
  sdfAO?: Node<'float'>,
  /** Slope as the plants see it, when it differs from the real one (see `plantSlope`). */
  grassNormalY?: Node<'float'>,
  saltDrop?: Node<'float'>,
): CoastalSurfaceBlend {
  const grassNy = grassNormalY ?? surfaceNormalY;
  const curv = curvature ?? float(0.0);
  const aoVal = sdfAO ?? float(1.0);
  const strataAngle = uStrataAngleRad ?? float(1.18);
  const ca = cos(strataAngle);
  const sa = sin(strataAngle);

  // Domain-warped multi-scale coordinates so top-down borders NEVER look like a smooth painted fairway
  const warpX = valueNoise2D(wPos.xz.mul(0.052).add(vec2(3.7, 9.2))).sub(0.5).mul(8.0);
  const warpZ = valueNoise2D(wPos.xz.mul(0.052).add(vec2(14.1, 2.3))).sub(0.5).mul(8.0);
  const wx = wPos.x.add(warpX);
  const wz = wPos.z.add(warpZ);

  // 1. Physically calibrated Cantabrian coastal meadow & heath (~0.03-0.08 linear — ZERO flat khaki!):
  // Deep Atlantic forest greens, rich olive gorse & warm brown heather patches contrasting against pale rock!
  const meadowMacro = valueNoise2D(vec2(wx, wz).mul(0.016).add(vec2(14.3, 7.9)));
  const clumpMacro = valueNoise2D(vec2(wx, wz).mul(0.068).add(vec2(5.1, 12.7)));
  const clumpMid = valueNoise2D(vec2(wx, wz).mul(0.24).add(vec2(19.4, 3.8)));
  const clumpTuft = valueNoise2D(wPos.xz.mul(0.75).add(vec2(11.2, 27.6)));
  const microTuft = valueNoise2D(wPos.xz.mul(2.15).add(vec2(4.7, 15.3)));
  const dryPatch = valueNoise2D(vec2(wx, wz).mul(0.095).add(vec2(31.2, 8.4)));

  // Synchronized 1:1 with 3D PBR Cantabrian vegetation palette (rich Atlantic green + dark gorse/heather colonies
  // so 3D grass & shrubs fade invisibly into distant island hilltops > 250 m!)
  const darkGorse = grassRaw.mul(vec3(0.075, 0.145, 0.036));
  const asturianPasture = grassRaw.mul(vec3(0.14, 0.27, 0.052));
  const coastalSedge = grassRaw.mul(vec3(0.135, 0.22, 0.048));
  const dryHeather = grassRaw.mul(vec3(0.21, 0.135, 0.058));

  const lushMix = mix(coastalSedge, asturianPasture, smoothstep(0.26, 0.78, meadowMacro));
  let grassAlbedo = mix(darkGorse, lushMix, smoothstep(0.22, 0.78, clumpMacro));
  grassAlbedo = mix(grassAlbedo, dryHeather, smoothstep(0.48, 0.86, dryPatch).mul(0.55));
  // Subtle macro-matorral texture variation so distant hilltops read as rich coastal scrub, not flat paint
  const scrubPatch = smoothstep(0.58, 0.82, clumpMacro.mul(0.6).add(clumpMid.mul(0.4)));
  grassAlbedo = mix(grassAlbedo, darkGorse.mul(0.75), scrubPatch.mul(0.38));
  grassAlbedo = grassAlbedo.mul(
    mix(0.64, 1.18, clumpMid.mul(0.42).add(clumpTuft.mul(0.36)).add(microTuft.mul(0.22))),
  );

  // 2. Luminous sunlit Cantabrian beach sand/gravel (bright warm pale-beige in sun -> crisp contrast vs dark wet swash!)
  const sandMacroA = valueNoise2D(wPos.xz.mul(0.048).add(vec2(7.3, 14.1))); // ~21 m patches
  const sandMacroB = valueNoise2D(wPos.xz.mul(0.11).add(vec2(21.4, 3.8))); // ~9 m patches
  const sandGrit = valueNoise2D(wPos.xz.mul(0.75).add(vec2(4.2, 9.7)));
  const warmDryTone = vec3(1.12, 1.04, 0.92);
  const coolDampTone = vec3(0.86, 0.81, 0.73);
  const sandBaseColor = sandRaw
    .mul(mix(coolDampTone, warmDryTone, smoothstep(0.22, 0.78, sandMacroA.mul(0.65).add(sandMacroB.mul(0.35)))))
    .mul(mix(0.9, 1.09, sandGrit));

  // Coarse limestone scree/shingle STRICTLY at genuine cliff bases & steep rocky outcrops (NEVER on flat mid-beach!)
  const realCliffFootSlope = smoothstep(0.84, 0.62, surfaceNormalY);
  const realCliffFootConcave = smoothstep(-0.09, -0.34, curv).mul(smoothstep(0.93, 0.78, surfaceNormalY));
  const rockFootShingle = clamp(realCliffFootSlope.add(realCliffFootConcave.mul(0.7)), 0.0, 1.0)
    .mul(smoothstep(5.6, 1.2, wPos.y))
    .mul(smoothstep(0.32, 0.76, sandMacroA.mul(0.55).add(sandMacroB.mul(0.45))));
  const gravelMask = heightLerpWeight(sandHeight, rockHeight, rockFootShingle, 0.2).mul(
    smoothstep(0.08, 0.34, rockFootShingle),
  );
  const gravelGrain = mix(0.76, 1.22, microTuft.mul(0.58).add(sandGrit.mul(0.42)));
  const darkShingleAlbedo = vec3(0.16, 0.15, 0.135).mul(gravelGrain);
  const sandAlbedo = mix(sandBaseColor, darkShingleAlbedo, gravelMask.mul(0.72));

  // Rich warm brown/umber coastal topsoil + weathered limestone grit framing meadow-to-rock edges!
  const pebbleMask = smoothstep(0.62, 0.84, microTuft.mul(0.6).add(clumpTuft.mul(0.4)));
  const darkTopsoil = vec3(0.095, 0.068, 0.04).mul(mix(0.72, 1.22, clumpTuft));
  const paleLimestoneGrit = vec3(0.24, 0.22, 0.19);
  const rimDirtAlbedo = mix(darkTopsoil, paleLimestoneGrit, pebbleMask.mul(0.58));

  // 3. Organic Multi-Scale Fractured Karst Outcrops <-> Coastal Heath (zero sine ribbons, zero cookie-cutter!):
  // Anisotropically stretched slightly along geological strata so rock outcrops feel natural without stripes
  const strikeU = wx.mul(ca).add(wz.mul(sa));
  const strikeV = wz.mul(ca).sub(wx.mul(sa));
  const outcropA = valueNoise2D(vec2(strikeU.mul(0.062), strikeV.mul(0.11)).add(vec2(6.3, 1.9)));
  const outcropB = valueNoise2D(vec2(strikeU.mul(0.16), strikeV.mul(0.26)).add(vec2(17.1, 8.4)));
  const outcropC = valueNoise2D(wPos.xz.mul(0.58).add(vec2(2.9, 13.7)));
  const outcropFbm = outcropA.mul(0.54).add(outcropB.mul(0.3).add(outcropC.mul(0.16)));

  // Bias bare karst outcrops toward slopes, ridges & cliff edges so flat meadows stay lush (no soft grey puddles!)
  const slopeOutcropBias = smoothstep(0.985, 0.82, grassNy).mul(0.85).add(0.15);
  const bareRockPatch = smoothstep(0.56, 0.84, outcropFbm).mul(slopeOutcropBias);
  // Modulate transition with high-frequency height/tuft noise so borders NEVER follow polygonal 1.5 m voxel edges!
  const hiFreqBreak = rockHeight
    .sub(0.5)
    .mul(0.18)
    .add(clumpTuft.sub(0.5).mul(0.16))
    .add(microTuft.sub(0.5).mul(0.12));
  const raggedEdge = clumpMid.sub(0.5).mul(0.16).add(hiFreqBreak);
  const highElevation = smoothstep(7.5, 13.5, saltDrop ? wPos.y.add(saltDrop) : wPos.y);

  // Slightly more natural Asturian hillside coverage (grass hugs moderate ~35° slopes while steep walls stay 100% stone!)
  const strictSlopeGate = smoothstep(0.72, 0.85, grassNy.add(hiFreqBreak.mul(0.32)));
  const aoGrassGate = smoothstep(0.46, 0.82, aoVal);

  // Modulated rim exposure: ~50% of cliff rim exposes bare white limestone while ~50% lets grass approach the lip
  const rimRockBreakup = smoothstep(0.28, 0.74, valueNoise2D(vec2(wx, wz).mul(0.085).add(vec2(4.2, 16.8))));
  const convexRockExpose = smoothstep(0.05, 0.38, curv).mul(0.48).mul(rimRockBreakup);
  const grassEdgeSpill = float(1.0).sub(rimRockBreakup).mul(0.09);
  const concaveSoilPocket = smoothstep(-0.04, -0.34, curv).mul(0.12);

  const grassSupport = grassNy
    .add(raggedEdge)
    .add(grassEdgeSpill)
    .sub(convexRockExpose)
    .sub(bareRockPatch.mul(0.46))
    .add(concaveSoilPocket);

  // High-frequency tuft/pebble modulated height-lerp with wider smooth blend width (zero jagged sawtooth!)
  const detailedRockH = clamp(rockHeight.mul(0.58).add(outcropC.mul(0.24)).add(microTuft.mul(0.18)), 0.0, 1.0);
  const detailedGrassH = clamp(grassHeight.mul(0.54).add(clumpTuft.mul(0.26)).add(microTuft.mul(0.2)), 0.0, 1.0);

  const grassMacroT = smoothstep(0.68, 0.9, grassSupport)
    .mul(strictSlopeGate)
    .mul(aoGrassGate)
    .mul(highElevation);
  const wGrass = heightLerpWeight(detailedRockH, detailedGrassH, grassMacroT, 0.28).mul(
    smoothstep(0.02, 0.2, grassMacroT),
  );

  // Subtle earthy topsoil & scree collar strictly on gentle slopes framing grass-to-rock borders
  const dirtSlopeGate = smoothstep(0.68, 0.83, grassNy.add(hiFreqBreak.mul(0.3)));
  const dirtBand = smoothstep(0.56, 0.84, grassSupport.add(clumpTuft.sub(0.5).mul(0.14)))
    .mul(dirtSlopeGate)
    .mul(aoGrassGate)
    .mul(float(1.0).sub(wGrass))
    .mul(highElevation)
    .mul(float(1.0).sub(smoothstep(0.18, 0.44, curv).mul(rimRockBreakup)));
  const wRimDirt = clamp(
    heightLerpWeight(detailedRockH, grassHeight.mul(0.5).add(clumpTuft.mul(0.5)), dirtBand, 0.26).mul(
      smoothstep(0.03, 0.24, dirtBand),
    ),
    0.0,
    0.72,
  );

  // Subtle dark root-shadow along sparse grass fringes so turf sits grounded on soil & limestone
  grassAlbedo = grassAlbedo.mul(mix(0.78, 1.0, smoothstep(0.08, 0.65, wGrass)));

  // 4. Smooth Height-Lerp Rock <-> Beach Sand (below y = 5.8 m):
  // On low beach elevations (y < ~3.5 m), require a genuine steep cliff slope (normal.y < 0.65-0.70)
  // before bare rock breaks through, and attenuate rock height-lerp dominance on flat sand so small
  // rounded sand mounds stay 100% clean beach sand without isolated grey rock patches (0 extra fragment reads!).
  const lowSandZone = smoothstep(4.2, 2.0, wPos.y);
  const beachElevBreak = wPos.y
    .add(outcropB.sub(0.5).mul(mix(float(1.4), float(0.45), lowSandZone)))
    .add(rockHeight.sub(0.5).mul(mix(float(0.8), float(0.2), lowSandZone)));
  const lowBeachElev = smoothstep(5.8, 1.8, beachElevBreak);

  const sandSlopeLo = mix(float(0.66), float(0.55), lowSandZone);
  const sandSlopeHi = mix(float(0.88), float(0.70), lowSandZone);
  const sandSlopeGate = smoothstep(
    sandSlopeLo,
    sandSlopeHi,
    surfaceNormalY.add(hiFreqBreak.mul(mix(float(0.32), float(0.12), lowSandZone))),
  );

  // Only allow convex/abrasion rock exposure on genuinely sloped rock faces (NEVER on flat sandbars!)
  const steepBeachRockGate = smoothstep(0.74, 0.56, surfaceNormalY);
  const convexBenchRock = smoothstep(0.14, 0.40, curv).mul(steepBeachRockGate);
  const abrasionRockNoise = smoothstep(0.48, 0.80, outcropA.mul(0.65).add(outcropC.mul(0.35)));
  const abrasionBenchMask = smoothstep(2.1, 0.15, wPos.y)
    .mul(steepBeachRockGate)
    .mul(abrasionRockNoise);

  const sandMacroT = sandSlopeGate
    .mul(lowBeachElev)
    .mul(float(1.0).sub(wGrass))
    .mul(float(1.0).sub(convexBenchRock.mul(0.78)))
    .mul(float(1.0).sub(abrasionBenchMask.mul(0.72)));

  // Attenuate rock relief in height-lerp when surface is practically flat in the beach zone
  const flatBeachDominance = smoothstep(0.74, 0.88, surfaceNormalY).mul(lowSandZone);
  const sandBlendRockH = mix(detailedRockH, float(0.0), flatBeachDominance.mul(0.9));
  const sandBlendSandH = mix(sandHeight, float(1.0), flatBeachDominance.mul(0.9));
  const wSand = heightLerpWeight(sandBlendRockH, sandBlendSandH, sandMacroT, 0.24).mul(
    smoothstep(0.02, 0.16, sandMacroT),
  );

  const wCliff = max(float(1.0).sub(wGrass).sub(wRimDirt).sub(wSand), 0.0);

  return {
    grassAlbedo,
    sandAlbedo,
    rimDirtAlbedo,
    wGrass,
    wSand,
    wRimDirt,
    wCliff,
    clumpTuft,
    gravelMask,
  };
}

export interface IntertidalResult {
  albedo: Node<'vec3'>;
  roughness: Node<'float'>;
  ao: Node<'float'>;
  swashSmoothMask: Node<'float'>;
  dampZoneMask: Node<'float'>;
  wetMirrorMask: Node<'float'>;
  wetDryProgress: Node<'float'>;
  tidalWetRock: Node<'float'>;
}

/** Clock of the waves on the beach, the same as in HorizonWater. */
const shoreClock = (time: Node<'float'>, wind: Node<'float'>): Node<'float'> => time.mul(float(0.52).add(wind.mul(0.42)));

function foamOnSand(foam: Texture, wPos: Node<'vec3'>, time: Node<'float'>, wind: Node<'float'>): [Node<'vec4'>, Node<'vec4'>] {
  const t = shoreClock(time, wind);
  return [
    picture(foam, wPos.xz.mul(0.11).add(vec2(t.mul(0.045), t.mul(-0.03)))),
    picture(foam, wPos.xz.mul(0.24).add(vec2(t.mul(-0.065), t.mul(0.048)))),
  ];
}

/** Metres above the sea where nothing of the tide or its spray is left. */
const DRY = 6.4;

/** `applyIntertidalZone` for real maps, worked out only down where the sea reaches. */
export function tideOn(o: {
  albedo: Node<'vec3'>;
  rough: Node<'float'>;
  ao: Node<'float'>;
  wPos: Node<'vec3'>;
  sand: Node<'float'>;
  normal: Node<'vec3'>;
  time: Node<'float'>;
  wind: Node<'float'>;
  windDir: Node<'vec2'>;
  foam: Texture;
  clock: Node<'vec2'>;
}): IntertidalResult {
  const [a, b, c] = eitherWay(
    o.wPos.y.lessThan(DRY),
    () => {
      const [f1, f2] = foamOnSand(o.foam, o.wPos, o.time, o.wind);
      return { albedo: o.albedo.toVar(), rough: o.rough.toVar(), ao: o.ao.toVar(), sand: o.sand.toVar(), normal: o.normal.toVar(), clock: o.clock.toVar(), foam: [f1.toVar(), f2.toVar()] as const };
    },
    (r) => {
      const n = r.normal;
      const t = applyIntertidalZone(r.albedo, r.rough, r.ao, o.wPos, r.sand, n.y, o.time, o.wind, vec2(n.x, n.z), o.windDir, o.foam, r.clock, 0, r.foam);
      return [vec4(t.albedo, t.roughness), vec4(t.ao, t.swashSmoothMask, t.dampZoneMask, t.wetMirrorMask), vec4(t.wetDryProgress, t.tidalWetRock, 0.0, 0.0), vec4(0.0)];
    },
    (r) => [vec4(r.albedo, clamp(mix(r.rough, float(0.9), r.sand), 0.055, 0.96)), vec4(clamp(r.ao, 0.12, 1.0), 0.0, 0.0, 0.0), vec4(0.0), vec4(0.0)],
  );
  return { albedo: a.xyz, roughness: a.w, ao: b.x, swashSmoothMask: b.y, dampZoneMask: b.z, wetMirrorMask: b.w, wetDryProgress: c.x, tidalWetRock: c.y };
}

/**
 * Physical Atlantic Intertidal + Continuous Connected Beach Swash Sheet & Mirror-Wet Sand:
 * - Covers the ENTIRE sheet from y = 0 up to y <= swashReach with glossy thin water + continuous
 *   organic frothy lace connected directly to HorizonWater (ZERO disconnected white arcs on sand!).
 * - Concentrates crisp white lace on the advancing leading edge and fades smoothly on retreat.
 * - Exposes `wetMirrorMask` + `wetDryProgress` for physical clearcoat/PMREM sky+cloud reflection on wet sand!
 * - On vertical cliffs & skerries (normal.y < 0.62): dark soaked intertidal belt + windward wet splash band!
 */
export function applyIntertidalZone(
  baseAlbedo: Node<'vec3'>,
  baseRough: Node<'float'>,
  baseAO: Node<'float'>,
  wPos: Node<'vec3'>,
  wSand: Node<'float'>,
  surfaceNormalY?: Node<'float'>,
  uTime?: Node<'float'>,
  uWindSpeed?: Node<'float'>,
  surfaceNormalXZ?: Node<'vec2'>,
  uWindDir?: Node<'vec2'>,
  foamTex?: Texture,
  /** Arrival of real waves at this beach (see CoastalWaves): vec2(phase in waves, energy). */
  swashClock?: Node<'vec2'>,
  /** Share of the lichens to paint: real maps have their own (see `seaWorn` in layeredRock.ts). */
  lichens = 1,
  /** The two looks at `foamTex`, taken beforehand: inside a branch the GPU cannot (see `foamOnSand`). */
  foamSeen?: readonly [Node<'vec4'>, Node<'vec4'>],
): IntertidalResult {
  const nY = surfaceNormalY ?? float(1.0);
  const tNow = uTime ?? float(0.0);
  const wSpd = uWindSpeed ?? float(0.65);

  // Windward exposure on vertical rock walls (more spray/splash on windward cliffs & skerries!)
  let windwardRock: Node<'float'> = float(0.5);
  if (surfaceNormalXZ && uWindDir) {
    const nLen = max(surfaceNormalXZ.x.mul(surfaceNormalXZ.x).add(surfaceNormalXZ.y.mul(surfaceNormalXZ.y)), 0.001);
    const invLen = float(1.0).div(pow(nLen, 0.5));
    const nHoriz = surfaceNormalXZ.mul(invLen);
    windwardRock = clamp(
      nHoriz.x.mul(uWindDir.x.negate()).add(nHoriz.y.mul(uWindDir.y.negate())).mul(0.5).add(0.5),
      0.0,
      1.0,
    );
  }

  // Organic wavy tide mark so cliff wet lines follow swell & rock grain
  const tideNoise = valueNoise2D(wPos.xz.mul(0.24)).sub(0.5).mul(0.68);
  const fineBio = valueNoise2D(wPos.xz.mul(0.85).add(vec2(wPos.y.mul(0.9), 4.1)));
  const yTide = wPos.y.add(tideNoise);

  // --- 1. CONTINUOUS CONNECTED BEACH SWASH SHEET (y in [0, swashReach]) + 3-ZONE CANTABRIAN SAND ---
  // Exact same shoreTime clock as HorizonWater.ts so advancing waves flow straight onto the beach!
  const shoreTime = shoreClock(tNow, wSpd);
  const gentleBeachMask = smoothstep(0.82, 0.92, nY).mul(wSand);

  // Smooth low-frequency noise shapes broad organic swash tongues along the beach
  const tongueNoiseA = valueNoise2D(wPos.xz.mul(0.055).add(vec2(2.4, 8.9)));
  const tongueNoiseB = valueNoise2D(wPos.xz.mul(0.16).add(vec2(14.1, 3.7)));
  const tongueReach = mix(float(0.7), float(1.65), tongueNoiseA.mul(0.6).add(tongueNoiseB.mul(0.4)));
  // Bigger waves run further up; sheltered coves only lap.
  const maxTongueY = swashClock
    ? tongueReach
        .mul(
          // The previous wave's wet mark hands over to the new one while that one runs up, never in one frame.
          mix(
            waveSize(wPos.xz, floor(swashClock.x).sub(1.0)),
            waveSize(wPos.xz, floor(swashClock.x)),
            smoothstep(0.0, 0.3, fract(swashClock.x)),
          )
            .mul(0.5)
            .add(0.5),
        )
        .mul(mix(float(0.55), float(1.15), swashClock.y))
    : tongueReach;

  // Smooth asymmetric swash cycle (~5.2 s): energetic surge up (0 -> 0.38), graceful glossy sheet retreat (0.38 -> 1.0)
  const cyclePhase = swashClock
    ? fract(swashClock.x)
    : fract(shoreTime.mul(0.19).add(tongueNoiseA.mul(0.24)).add(tongueNoiseB.mul(0.08)));
  const surgeUp = smoothstep(0.0, 0.38, cyclePhase);
  const slowRetreat = float(1.0).sub(smoothstep(0.38, 1.0, cyclePhase));
  // Minimum 0.22 base reach ensures swash stays continuously welded to y = 0 waterline!
  const waveRunup = mix(float(0.22), float(1.0), surgeUp.mul(slowRetreat));
  const swashReachY = waveRunup.mul(maxTongueY);
  const advancingMask = smoothstep(0.46, 0.18, cyclePhase);

  // Continuous active water sheet covering ALL sand from y = -0.15 up to y <= swashReachY!
  const seaConnected = smoothstep(-0.22, -0.02, wPos.y);
  const inSwashSheet = smoothstep(swashReachY.add(0.045), swashReachY.sub(0.04), wPos.y)
    .mul(seaConnected)
    .mul(gentleBeachMask);

  // Normalized distance from sea waterline (0) to advancing swash edge (1)
  const sheetPos01 = clamp(max(wPos.y, 0.0).div(max(swashReachY, 0.05)), 0.0, 1.0);

  // Sample organic FBM lace foam texture (exact same texture as HorizonWater!) or fallback procedural noise
  let laceTex: Node<'float'>;
  let frothTex: Node<'float'>;
  if (foamTex) {
    const [f1, f2] = foamSeen ?? foamOnSand(foamTex, wPos, tNow, wSpd);
    // Same net of old foam as the water, only its strongest strands.
    laceTex = smoothstep(0.45, 0.95, f1.w.mul(0.6).add(f2.w.mul(0.4)));
    frothTex = clamp(f1.y.mul(0.65).add(f2.y.mul(0.5)), 0.0, 1.0);
  } else {
    laceTex = valueNoise2D(wPos.xz.mul(1.25).add(vec2(shoreTime.mul(0.2), shoreTime.mul(-0.14))));
    frothTex = valueNoise2D(wPos.xz.mul(2.4));
  }

  // (a) Continuous frothy lacy veil spanning the ENTIRE water sheet from y = 0 up to swashReachY
  //     (stronger near the sea & while advancing; thins softly to delicate disappearing lace during retreat!)
  const seaEdgeWash = smoothstep(0.55, 0.0, sheetPos01).mul(0.62);
  const sheetFrothBase = mix(float(0.24), float(0.55), advancingMask).add(seaEdgeWash.mul(mix(float(0.45), float(1.0), advancingMask)));
  const continuousSheetFoam = inSwashSheet
    .mul(sheetFrothBase)
    .mul(smoothstep(0.18, 0.78, laceTex.mul(0.65).add(frothTex.mul(0.35))));

  // (b) Crisp advancing white foam lip right at the leading edge of the continuous sheet (never detached!)
  const leadingLipZone = smoothstep(0.66, 0.96, sheetPos01).mul(inSwashSheet);
  const advancingLipFoam = leadingLipZone
    .mul(mix(float(0.75), float(1.0), advancingMask))
    .mul(smoothstep(0.22, 0.72, frothTex.mul(0.7).add(laceTex.mul(0.3))))
    .mul(0.84);

  // (c) The line of bubbles each wave leaves at its highest point.
  const strandLine = smoothstep(0.1, 0.0, wPos.y.sub(maxTongueY.sub(0.05)).abs())
    .mul(gentleBeachMask)
    .mul(smoothstep(0.3, 0.42, cyclePhase))
    .mul(smoothstep(1.0, 0.45, cyclePhase))
    .mul(smoothstep(0.3, 0.7, frothTex.mul(0.6).add(laceTex.mul(0.4))))
    .mul(0.6);
  const totalSwashFoam = clamp(max(max(continuousSheetFoam, advancingLipFoam), strandLine), 0.0, 0.88);

  // Asymmetric mirror-wet drying memory:
  // - Inside active swash sheet: 100% glossy water film (roughness 0.055, clearcoat 1.0)
  // - Freshly washed receding band (y <= maxTongueY): immediately soaked dark (-44%), glassy mirror
  //   reflecting sky & clouds (roughness 0.065 -> 0.125), drying gradually until the next wave arrives!
  const inFreshWetZone = smoothstep(maxTongueY.add(0.16), maxTongueY.sub(0.06), wPos.y)
    .mul(seaConnected)
    .mul(gentleBeachMask);
  // Dries after the run-up and stays dry until the next one gets there (no jump when the phase wraps).
  const dryingProgress = max(smoothstep(0.42, 0.98, cyclePhase), smoothstep(0.42, 0.3, cyclePhase)).mul(
    float(1.0).sub(inSwashSheet),
  );
  const freshWetStrength = max(inSwashSheet, inFreshWetZone.mul(mix(float(1.0), float(0.76), dryingProgress)));

  // Zone 2: Intermediate damp sand (maxTongueY .. ~1.75 m) with soft organic noise border (ZERO hard cutoff!)
  const dampBorderY = maxTongueY.add(mix(float(0.62), float(1.18), tongueNoiseA));
  const dampZoneMask = smoothstep(dampBorderY.add(0.48), maxTongueY.add(0.04), wPos.y)
    .mul(seaConnected)
    .mul(wSand)
    .mul(float(1.0).sub(freshWetStrength));

  // Zone 3: Dry upper beach sand (roughness 0.86-0.95, natural matte Cantabrian sand)
  const drySandRough = mix(float(0.86), float(0.95), fineBio);

  // --- 2. CANTABRIAN INTERTIDAL & MARINE SPLASH CHROMATIC WEATHERING (y = 0 .. ~4.8 m on rock) ---
  const isRock = float(1.0).sub(wSand.mul(0.92));
  const verticalRockMask = smoothstep(0.72, 0.4, nY).mul(isRock);

  // Vertical-stretched splash noise breaks the upper ochre/rust/olive stain edge organically along fissures!
  const splashStreakN = valueNoise2D(vec2(wPos.x.mul(0.36).add(wPos.z.mul(0.28)), wPos.y.mul(0.08)));
  const splashBioN = valueNoise2D(wPos.xz.mul(0.18).add(vec2(6.4, 11.2)));
  const splashTopY = mix(float(3.4), float(4.8), windwardRock)
    .add(splashStreakN.sub(0.5).mul(1.9))
    .add(tideNoise.mul(0.8));

  // Ochre / rust-brown / dark Atlantic olive marine mineral staining between y ~ 1.0 m and ~4.6 m on rock walls
  const ochreBandMask = smoothstep(splashTopY, splashTopY.sub(2.1), wPos.y)
    .mul(smoothstep(-0.2, 0.85, wPos.y))
    .mul(isRock)
    .mul(mix(float(0.52), float(1.0), verticalRockMask));
  const rustOchre = vec3(0.145, 0.082, 0.034);
  const umberBrown = vec3(0.095, 0.056, 0.028);
  const marineOlive = vec3(0.044, 0.058, 0.026);
  const stainHue = mix(
    mix(umberBrown, rustOchre, smoothstep(0.28, 0.78, splashBioN)),
    marineOlive,
    smoothstep(0.52, 0.86, fineBio).mul(0.58),
  );

  const windwardSplashHeight = mix(float(2.6), float(4.2), windwardRock);
  const splashWet = smoothstep(windwardSplashHeight, 0.45, yTide).mul(isRock);
  // Cantabrian tides span ~4-5 m: the dark intertidal belt reaches ~2.4-3.4 m, higher on windward faces.
  const tidalTopY = mix(float(2.4), float(3.4), windwardRock);
  const tidalBlack = smoothstep(tidalTopY, tidalTopY.sub(1.6), yTide).mul(isRock);

  // Soaked brown-black wet rock base along the waterline, carpeted with seaweed:
  // brown wrack (Fucus) through the belt, bright green sea lettuce (Ulva) in the lowest metre on gentler
  // ledges, and a pale grey barnacle fringe just under the top of the belt.
  const algaeN = valueNoise2D(wPos.xz.mul(0.7).add(vec2(wPos.y.mul(1.3), 2.7)));
  const algaeN2 = valueNoise2D(wPos.xz.mul(2.3).add(vec2(9.1, wPos.y.mul(2.1))));
  // Tufts, sprigs and the strands they are made of, each as long as it is large enough to be seen: weed that is only
  // a colour looks like paint.
  const eyeAway = length(wPos.sub(cameraPosition));
  const finer = (at: Node<'vec2'>, from: number, to: number): Node<'float'> => mix(float(0.5), valueNoise2D(at), smoothstep(from, to, eyeAway));
  const tuft = finer(vec2(wPos.x.mul(4.7).add(wPos.y.mul(3.3)).add(wPos.z.mul(2.1)), wPos.z.mul(4.7).sub(wPos.x.mul(2.1)).add(wPos.y.mul(1.7))), 95.0, 30.0);
  const sprig = finer(vec2(wPos.x.mul(11.3).sub(wPos.z.mul(6.7)).add(wPos.y.mul(7.1)), wPos.z.mul(11.3).add(wPos.x.mul(6.7)).sub(wPos.y.mul(4.9))), 40.0, 12.0);
  const lie = algaeN.mul(5.0).add(tuft.mul(1.6));
  const strand = finer(vec2(wPos.x.add(wPos.y.mul(0.6)).mul(cos(lie)).sub(wPos.z.mul(sin(lie))).mul(58.0), wPos.x.add(wPos.y.mul(0.6)).mul(sin(lie)).add(wPos.z.mul(cos(lie))).mul(9.0)), 14.0, 4.0);
  const ragged = tuft.sub(0.5).mul(0.42).add(sprig.sub(0.5).mul(0.34));
  const wrackMask = smoothstep(0.44, 0.58, algaeN.mul(0.66).add(algaeN2.mul(0.34)).add(ragged.mul(0.8)))
    .mul(smoothstep(tidalTopY.sub(0.5), 0.6, yTide));
  const ulvaMask = smoothstep(0.58, 0.7, algaeN2.mul(0.55).add(fineBio.mul(0.45)).add(ragged))
    .mul(smoothstep(1.3, 0.2, yTide.add(ragged)))
    .mul(smoothstep(0.15, 0.55, nY));
  /** Dark between the strands, light on their tips. */
  const weedLight = sprig.mul(0.55).add(strand.mul(0.6)).add(tuft.mul(0.35)).add(0.25);
  // Wet rock keeps its grain.
  const grain = clamp(dot(baseAlbedo, vec3(0.299, 0.587, 0.114)).div(0.17), 0.45, 1.75);
  const kelpCharcoal = mix(vec3(0.016, 0.017, 0.014), vec3(0.04, 0.036, 0.026), fineBio).mul(grain);
  const barnacleMask = smoothstep(tidalTopY.sub(1.1), tidalTopY.sub(0.45), yTide)
    .mul(smoothstep(tidalTopY.add(0.15), tidalTopY.sub(0.3), yTide))
    .mul(smoothstep(0.35, 0.65, splashBioN));
  const wrack = mix(vec3(0.026, 0.02, 0.009), vec3(0.068, 0.051, 0.018), algaeN2.mul(0.5).add(tuft.mul(0.5))).mul(weedLight);
  const ulva = mix(vec3(0.034, 0.056, 0.014), vec3(0.082, 0.118, 0.03), fineBio.mul(0.4).add(tuft.mul(0.6))).mul(weedLight);
  // Crusts of them, one by one.
  const barnacle = mix(vec3(0.06, 0.058, 0.05), vec3(0.27, 0.265, 0.24), smoothstep(0.44, 0.62, sprig.mul(0.6).add(strand.mul(0.4))));
  const tidalBelt = mix(
    mix(mix(kelpCharcoal, wrack, wrackMask.mul(0.85)), ulva, ulvaMask.mul(0.9)),
    barnacle,
    barnacleMask.mul(0.6),
  );
  const rockDampMul = mix(float(1.0), float(0.48), splashWet);

  // Lichens above the spray zone: yellow-orange Xanthoria/Caloplaca rosettes and broad grey crusts.
  const lichenBase = splashTopY.add(1.2);
  // Only on bare rock faces: not on meadow (baseAlbedo is already grass-blended here, grass reads green)
  // nor on flat tops where turf grows.
  const notGrass = smoothstep(0.03, 0.006, baseAlbedo.g.sub(baseAlbedo.r));
  const lichenZone = smoothstep(lichenBase, lichenBase.add(2.5), wPos.y)
    .mul(isRock)
    .mul(notGrass)
    .mul(smoothstep(-0.1, 0.35, nY))
    .mul(smoothstep(0.9, 0.65, nY));
  // 3D noise so patches stay round on vertical walls too (2D xz noise smears into vertical streaks).
  // Small rosettes (~10-40 cm) in loose colonies, with ragged edges, not paint blobs.
  // Three 3D noises per pixel are expensive (this runs for every terrain and rock pixel): only evaluate
  // them where lichen can actually show, near the camera on bare rock; farther away a flat tint.
  const lichenNear = smoothstep(70.0, 25.0, length(wPos.sub(cameraPosition)));
  // Colonies reuse the grey-crust noise (computed anyway): one extra 3D noise per near pixel, not three.
  const crustN = valueNoise3D(wPos.mul(0.28).add(vec3(5.0, 0.0, 2.0)));
  const lichenFn = Fn(([p, zone, near, colony]: [Node<'vec3'>, Node<'float'>, Node<'float'>, Node<'float'>]) => {
    const amount = zone.mul(float(1.0).sub(near)).mul(0.03).toVar();
    const tone = float(0.5).toVar();
    If(zone.mul(near).greaterThan(0.002), () => {
      const nA = valueNoise3D(p.mul(3.1).add(vec3(17.0, 3.0, 0.0)));
      tone.assign(fract(nA.mul(7.31)));
      amount.addAssign(
        smoothstep(0.72, 0.82, nA)
          .mul(smoothstep(0.3, 0.5, colony))
          .mul(zone)
          .mul(near),
      );
    });
    return vec2(amount, tone);
  });
  const lichenOut = lichenFn(wPos, lichenZone, lichenNear, crustN);
  const orangeLichen = lichenOut.x;
  const lichenN2 = lichenOut.y;
  const greyLichen = smoothstep(0.55, 0.72, crustN)
    .mul(lichenZone)
    .mul(0.55);
  const lichenOrange = mix(vec3(0.3, 0.22, 0.07), vec3(0.36, 0.3, 0.12), lichenN2);

  // Sand darkening by moisture zone: -52% soaked mirror-wet swash, -28% intermediate damp, 0% upper dry
  const sandMoistureDarken = float(1.0)
    .sub(freshWetStrength.mul(0.6))
    .sub(dampZoneMask.mul(0.28));
  // Subtle Atlantic shallow-water tint across the continuous thin swash water sheet
  const swashWaterTint = mix(vec3(1.0, 1.0, 1.0), vec3(0.94, 0.95, 0.9), inSwashSheet);

  const lichenRock = lichens
    ? mix(mix(baseAlbedo, baseAlbedo.mul(vec3(1.25, 1.24, 1.18)).add(0.035), greyLichen), lichenOrange, orangeLichen.mul(0.6))
    : baseAlbedo;
  const stainedRockBase = mix(lichenRock, stainHue, ochreBandMask.mul(0.68));
  const dampAlbedo = stainedRockBase.mul(rockDampMul).mul(sandMoistureDarken).mul(swashWaterTint);
  const rockAndSandAlbedo = mix(dampAlbedo, tidalBelt, tidalBlack.mul(0.92));
  const finalAlbedo = mix(rockAndSandAlbedo, vec3(0.86, 0.89, 0.92), totalSwashFoam);

  // Physical roughness by zone:
  // - Active continuous swash sheet: 0.055 (glassy mirror reflecting PMREM sky+clouds!)
  // - Freshly wet receding sand: 0.065 -> 0.12 as it dries asymmetrically
  // - Intermediate damp sand: 0.34 -> 0.64
  // - Upper dry sand: 0.86 -> 0.95 (matte!)
  // - Windward vertical rock splash: ~0.16-0.28
  const freshWetRough = mix(float(0.06), float(0.12), dryingProgress);
  const dampSandRough = mix(float(0.34), float(0.64), smoothstep(maxTongueY, dampBorderY.add(0.3), wPos.y));
  const sandTargetRough = mix(
    mix(drySandRough, dampSandRough, dampZoneMask),
    freshWetRough,
    freshWetStrength,
  );

  const rockSplashRough = mix(baseRough, mix(float(0.32), float(0.16), verticalRockMask.mul(windwardRock)), splashWet);
  const combinedRough = mix(rockSplashRough, sandTargetRough, wSand);
  // Wet weed is glossy, strand by strand; barnacles stay matte.
  const weedRough = float(0.62).sub(strand.mul(0.34)).sub(sprig.mul(0.08));
  const withTidalRough = mix(combinedRough, mix(mix(float(0.42).sub(grain.mul(0.1)), weedRough, max(wrackMask, ulvaMask)), float(0.7), barnacleMask), tidalBlack);
  const finalRough = clamp(mix(withTidalRough, float(0.84), totalSwashFoam), 0.055, 0.96);

  // Tight waterline contact occlusion welds rock pillars seamlessly into the waves
  const waterlineContact = smoothstep(1.75, -0.1, yTide).mul(isRock);
  const finalAO = clamp(mix(baseAO, float(0.16), waterlineContact.mul(0.86)), 0.12, 1.0);

  // Wet mirror clearcoat mask: full mirror on swash/freshly-wet sand (suppressed under opaque foam!),
  // softly tapering through lower damp zone so sky+cloud reflections glide naturally off the wet beach!
  const wetMirrorMask = clamp(
    freshWetStrength.add(dampZoneMask.mul(0.28)).mul(float(1.0).sub(totalSwashFoam.mul(0.92))),
    0.0,
    1.0,
  );

  return {
    albedo: finalAlbedo,
    roughness: finalRough,
    ao: finalAO,
    swashSmoothMask: clamp(freshWetStrength, 0.0, 1.0),
    dampZoneMask: clamp(dampZoneMask, 0.0, 1.0),
    wetMirrorMask,
    wetDryProgress: clamp(dryingProgress, 0.0, 1.0),
    tidalWetRock: clamp(max(tidalBlack, splashWet.mul(0.55)), 0.0, 1.0),
  };
}
