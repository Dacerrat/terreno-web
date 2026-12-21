import { BufferAttribute, BufferGeometry, type Camera, Mesh, Vector2 } from 'three';
import {
  abs,
  cameraFar,
  cameraNear,
  cameraPosition,
  clamp,
  cos,
  dFdx,
  dFdy,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  If,
  length,
  linearDepth,
  max,
  min,
  mix,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  reflector,
  screenUV,
  sin,
  smoothstep,
  sqrt,
  texture,
  transformNormalToView,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
  viewportSharedTexture,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial, type WebGPURenderer } from 'three/webgpu';
import type { AtmosphereUniforms } from '../atmosphere/atmosphereParams.js';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import type { WaterSettingsState } from '../core/state.js';
import { TERRAIN_HALF_WORLD, TerrainGPU } from '../terrain/TerrainGPU.js';
import { createCellularFoamTexture } from './foamTexture.js';
import { FFT_CASCADE_LENGTHS, SpectralOceanFFT } from './SpectralOceanFFT.js';

import { seaSkyVisibilityAt, seaSunVisibilityAt } from '../lighting/skyVisibility.js';
const hash21 = Fn(([p]: [Node<'vec2'>]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, vec3(p3.y, p3.z, p3.x).add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

const valueNoise2D = Fn(([p]: [Node<'vec2'>]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  return mix(
    mix(hash21(i), hash21(i.add(vec2(1.0, 0.0))), u.x),
    mix(hash21(i.add(vec2(0.0, 1.0))), hash21(i.add(vec2(1.0, 1.0))), u.x),
    u.y,
  );
});

/**
 * Seamless nested-density ocean mesh (180x180 -> 64.8k triangles, 0 T-junctions):
 * - Dense coastal core (|u| <= 0.72 -> ±460 m at ~3.5 m vertex spacing) for crisp trochoidal swells
 * - Cubic outer horizon skirt expanding smoothly from 460 m out to 13,000 m (26 km horizon diameter)
 */
function createNestedOceanGeometry(segments = 180): BufferGeometry {
  const vertsPerSide = segments + 1;
  const vertCount = vertsPerSide * vertsPerSide;
  const positions = new Float32Array(vertCount * 3);
  const normals = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);

  const mapAxis = (u: number): number => {
    const s = u < 0 ? -1.0 : 1.0;
    const a = Math.abs(u);
    const coreBreak = 0.72;
    const coreHalfM = 460.0;
    const farHalfM = 13000.0;
    if (a <= coreBreak) {
      return s * (a / coreBreak) * coreHalfM;
    }
    const t = (a - coreBreak) / (1.0 - coreBreak);
    return s * (coreHalfM + Math.pow(t, 3.0) * (farHalfM - coreHalfM));
  };

  let pIdx = 0;
  let uvIdx = 0;
  for (let iz = 0; iz <= segments; iz++) {
    const vz = (iz / segments) * 2.0 - 1.0;
    const wz = mapAxis(vz);
    for (let ix = 0; ix <= segments; ix++) {
      const ux = (ix / segments) * 2.0 - 1.0;
      const wx = mapAxis(ux);
      positions[pIdx] = wx;
      positions[pIdx + 1] = 0.0;
      positions[pIdx + 2] = wz;

      normals[pIdx] = 0.0;
      normals[pIdx + 1] = 1.0;
      normals[pIdx + 2] = 0.0;
      pIdx += 3;

      uvs[uvIdx] = ix / segments;
      uvs[uvIdx + 1] = iz / segments;
      uvIdx += 2;
    }
  }

  const indices = new Uint32Array(segments * segments * 6);
  let iIdx = 0;
  for (let iz = 0; iz < segments; iz++) {
    const row0 = iz * vertsPerSide;
    const row1 = (iz + 1) * vertsPerSide;
    for (let ix = 0; ix < segments; ix++) {
      const a = row0 + ix;
      const b = row0 + ix + 1;
      const c = row1 + ix;
      const d = row1 + ix + 1;
      indices[iIdx++] = a;
      indices[iIdx++] = c;
      indices[iIdx++] = b;
      indices[iIdx++] = b;
      indices[iIdx++] = c;
      indices[iIdx++] = d;
    }
  }

  const geom = new BufferGeometry();
  geom.setAttribute('position', new BufferAttribute(positions, 3));
  geom.setAttribute('normal', new BufferAttribute(normals, 3));
  geom.setAttribute('uv', new BufferAttribute(uvs, 2));
  geom.setIndex(new BufferAttribute(indices, 1));
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

/**
 * AAA Cantabrian / Atlantic Ocean Surface (v19):
 * - Paso 1 (always active):
 *   1) Real screen-space refraction (`viewportSharedTexture` + single `viewportDepthTexture` + `linearDepth`)
 *      with depth-rejection, continuous deep seabed closure (< 4.2 m), and soft shoreline fade (< 0.28 m)
 *   2) Realistic low-cyan shallow transmittance showing real wet golden sand & rocks underneath,
 *      dark Cantabrian slate-green deep body + Schlick Fresnel (F0 = 0.02) + planar reflector (0.35x)
 *   3) Dual rotated high-frequency capillary ripple layers (0.25-1.5 m within < 85 m -> crisp water facets!)
 *      + calibrated Toksvig SAA (zero aerial white cotton clouds!)
 *   4) Organic FBM-warped broken seafoam texture (zero Voronoi polygons!), volumetric tilted beach wave lips,
 *      windward/leeward cliff surf modulation, and optional subtle Langmuir streaks (OFF by default!)
 * - Paso 2 (live-toggleable in "Opciones de Mar"):
 *   5) 128x128 3-Cascade GPU Stockham Radix-2 JONSWAP FFT (`160 m / 37 m / 7.5 m`) with trochoidal XYZ
 *      displacement, coupled slopes, and strict-threshold Jacobian crest whitecaps (zero periodic deep dots!)
 */
export class HorizonWater {
  public readonly mesh: Mesh;
  public readonly spectralFFT: SpectralOceanFFT;

  public readonly uUseFFT = uniform(1.0);
  public readonly uPlanarReflEnabled = uniform(1.0);
  public readonly uLangmuirEnabled = uniform(0.0);
  public readonly uWaveHeight = uniform(1.0);
  public readonly uFoamIntensity = uniform(1.0);
  public readonly uWindDir = uniform(new Vector2(Math.cos((28 * Math.PI) / 180), Math.sin((28 * Math.PI) / 180)));

  public readonly foamTex;
  private readonly planarReflection: ReturnType<typeof reflector>;

  constructor(skyShader: SkyShaderNodes, uniforms: AtmosphereUniforms, terrainGPU: TerrainGPU) {
    const geometry = createNestedOceanGeometry(320);
    this.spectralFFT = new SpectralOceanFFT();
    this.foamTex = createCellularFoamTexture(512);

    const planarReflection = reflector({
      resolutionScale: 0.35,
      bounces: false,
      generateMipmaps: false,
    });
    planarReflection.target.rotateX(-Math.PI / 2);
    this.planarReflection = planarReflection;

    const material = new MeshStandardNodeMaterial({
      fog: true,
      transparent: true,
      depthWrite: false,
    });
    material.metalnessNode = float(0.0);

    const waveTime = uniforms.uTime.mul(float(0.62).add(uniforms.uWindSpeed.mul(0.58)));
    const invL0 = 1.0 / FFT_CASCADE_LENGTHS[0];
    const invL1 = 1.0 / FFT_CASCADE_LENGTHS[1];
    const invL2 = 1.0 / FFT_CASCADE_LENGTHS[2];

    // --- 1. VERTEX STAGE: Switchable Paso 2 (128x128 3-Cascade JONSWAP FFT) vs Paso 1 (4-Wave Gerstner) ---
    const evaluateVertexWaves = Fn(([basePos]: [Node<'vec3'>]) => {
      const xz = basePos.xz;
      const edgeDist = max(abs(xz.x), abs(xz.y));
      const insideDomain = smoothstep(TERRAIN_HALF_WORLD - 4.0, TERRAIN_HALF_WORLD - 42.0, edgeDist);
      const depthV = float(22.0).toVar();
      If(insideDomain.greaterThan(0.001), () => {
        const hV = terrainGPU.sampleHeightAtWorldXZ(xz);
        depthV.assign(mix(float(22.0), max(0.0, hV.negate()), insideDomain));
      });

      const shallowDamp = smoothstep(0.18, 1.9, depthV);
      const horizonDamp = smoothstep(440.0, 250.0, edgeDist);
      const ampScale = shallowDamp.mul(horizonDamp);

      // (A) Paso 2: 128x128 3-Cascade GPU Spectral JONSWAP FFT trochoidal XYZ displacement
      const d0 = texture(this.spectralFFT.dispTextures[0], xz.mul(invL0)).level(float(0.0));
      const d1 = texture(this.spectralFFT.dispTextures[1], xz.mul(invL1)).level(float(0.0));
      const d2 = texture(this.spectralFFT.dispTextures[2], xz.mul(invL2)).level(float(0.0));
      const fftDisp = d0.xyz.mul(0.56).add(d1.xyz.mul(0.32)).add(d2.xyz.mul(0.14)).mul(ampScale);

      // (B) Paso 1 fallback: 4 crossed directional Gerstner swells
      const gDispX = float(0.0).toVar();
      const gDispY = float(0.0).toVar();
      const gDispZ = float(0.0).toVar();
      const gAmpScale = ampScale.mul(this.uWaveHeight);

      const addGerstner = (
        dx: number,
        dz: number,
        wavelength: number,
        amp: number,
        steepness: number,
        speedMul: number,
        phaseOff: number,
      ) => {
        const k = (Math.PI * 2.0) / wavelength;
        const speed = Math.sqrt(9.81 * k) * speedMul;
        const effA = float(amp).mul(gAmpScale);
        const phase = xz.x
          .mul(dx * k)
          .add(xz.y.mul(dz * k))
          .sub(waveTime.mul(speed))
          .add(phaseOff);
        const c = cos(phase);
        const s = sin(phase);
        const qa = effA.mul(steepness);
        gDispX.addAssign(qa.mul(dx).mul(c));
        gDispZ.addAssign(qa.mul(dz).mul(c));
        gDispY.addAssign(effA.mul(s));
      };

      addGerstner(0.875, 0.484, 38.0, 0.22, 0.26, 0.72, 0.3);
      addGerstner(-0.422, 0.906, 24.5, 0.14, 0.24, 0.78, 1.9);
      addGerstner(0.574, -0.819, 15.8, 0.085, 0.22, 0.85, 3.7);
      addGerstner(-0.94, -0.342, 10.4, 0.05, 0.2, 0.92, 5.1);

      const gerstnerDisp = vec3(gDispX, gDispY, gDispZ);
      const finalDisp = mix(gerstnerDisp, fftDisp, this.uUseFFT);

      // Shoaling breakers: swell lines that steepen and grow as the seabed rises, then collapse into the
      // swash. Phase matches the fragment's wavePhase1, so the foam lips ride exactly on these crests.
      const shoreTimeV = uniforms.uTime.mul(float(0.52).add(uniforms.uWindSpeed.mul(0.42)));
      const warpV = valueNoise2D(xz.mul(0.11).add(vec2(shoreTimeV.mul(0.07), shoreTimeV.mul(-0.05))))
        .sub(0.5)
        .mul(1.35);
      const phaseV = depthV.mul(2.55).add(shoreTimeV.mul(1.85)).add(warpV.mul(1.4));
      // max(): rounding can leave the base at -1e-8 when sin = -1, and pow(negative) is NaN (holes in the mesh).
      const crestV = pow(max(sin(phaseV).mul(0.5).add(0.5), 0.0), 2.6);
      const shoalV = smoothstep(9.0, 2.0, depthV).mul(smoothstep(0.22, 1.0, depthV)).mul(insideDomain);
      const swellY = crestV
        .mul(shoalV)
        .mul(float(0.38).add(uniforms.uWindSpeed.mul(0.32)))
        .mul(this.uWaveHeight);

      const safeY = clamp(finalDisp.y, -0.8, 0.9).add(swellY);
      return vec4(basePos.x.add(finalDisp.x), basePos.y.add(safeY), basePos.z.add(finalDisp.z), safeY);
    });

    const evaluateGerstnerNormal = Fn(([basePos]: [Node<'vec3'>]) => {
      const xz = basePos.xz;
      const edgeDist = max(abs(xz.x), abs(xz.y));
      const insideDomain = smoothstep(TERRAIN_HALF_WORLD - 4.0, TERRAIN_HALF_WORLD - 42.0, edgeDist);
      const depthV = float(22.0).toVar();
      If(insideDomain.greaterThan(0.001), () => {
        const hV = terrainGPU.sampleHeightAtWorldXZ(xz);
        depthV.assign(mix(float(22.0), max(0.0, hV.negate()), insideDomain));
      });
      const ampScale = smoothstep(0.18, 1.9, depthV)
        .mul(smoothstep(440.0, 250.0, edgeDist))
        .mul(this.uWaveHeight);

      const slopeX = float(0.0).toVar();
      const slopeZ = float(0.0).toVar();
      const addSlope = (
        dx: number,
        dz: number,
        wavelength: number,
        amp: number,
        speedMul: number,
        phaseOff: number,
      ) => {
        const k = (Math.PI * 2.0) / wavelength;
        const speed = Math.sqrt(9.81 * k) * speedMul;
        const phase = xz.x
          .mul(dx * k)
          .add(xz.y.mul(dz * k))
          .sub(waveTime.mul(speed))
          .add(phaseOff);
        const ka = float(amp * k).mul(ampScale).mul(cos(phase));
        slopeX.addAssign(ka.mul(dx));
        slopeZ.addAssign(ka.mul(dz));
      };

      addSlope(0.875, 0.484, 38.0, 0.22, 0.72, 0.3);
      addSlope(-0.422, 0.906, 24.5, 0.14, 0.78, 1.9);
      addSlope(0.574, -0.819, 15.8, 0.085, 0.85, 3.7);
      addSlope(-0.94, -0.342, 10.4, 0.05, 0.92, 5.1);

      return normalize(vec3(slopeX.negate(), float(1.0), slopeZ.negate()));
    });

    // Compute outward shore normal + shoreline steepness ONCE in vertex shader (~32k verts -> 60x faster!)
    // Returns vec3(shoreOutX, shoreOutZ, steepRockShore01)
    const evaluateVertexShoreField = Fn(([basePos]: [Node<'vec3'>]) => {
      const xz = basePos.xz;
      const edgeDist = max(abs(xz.x), abs(xz.y));
      const insideDomain = smoothstep(TERRAIN_HALF_WORLD - 4.0, TERRAIN_HALF_WORLD - 42.0, edgeDist);
      const outVal = vec3(0.0, 1.0, 0.0).toVar();
      If(insideDomain.greaterThan(0.001), () => {
        const hC = terrainGPU.sampleHeightAtWorldXZ(xz);
        If(hC.greaterThan(-6.0), () => {
          const hX = terrainGPU.sampleHeightAtWorldXZ(xz.add(vec2(2.6, 0.0))).sub(hC);
          const hZ = terrainGPU.sampleHeightAtWorldXZ(xz.add(vec2(0.0, 2.6))).sub(hC);
          const gLen = sqrt(hX.mul(hX).add(hZ.mul(hZ)));
          const safeLen = max(gLen, 0.001);
          // Slope across 2.6 m: gentle sandy beach < 0.45; steep rocky cliff/skerry > 0.75
          const steepRock = smoothstep(0.42, 0.95, gLen.div(2.6));
          outVal.assign(vec3(hX.negate().div(safeLen), hZ.negate().div(safeLen), steepRock));
        });
      });
      return outVal;
    });

    const wavePos4 = evaluateVertexWaves(positionLocal);
    material.positionNode = wavePos4.xyz;
    const vWaveCrest = varying(wavePos4.w, 'vWaterCrest');
    const vGerstnerNormal = varying(evaluateGerstnerNormal(positionLocal), 'vWaterGerstnerN');
    const vShoreField = varying(evaluateVertexShoreField(positionLocal), 'vWaterShoreField');

    // --- 2. FRAGMENT STAGE: Single Depth Lookup (ZERO extra gradient StorageBuffer reads per pixel!) ---
    const computeDepthAndDomain = Fn(([wPos]: [Node<'vec3'>]) => {
      const edgeDist = max(abs(wPos.x), abs(wPos.z));
      const insideDomain = smoothstep(TERRAIN_HALF_WORLD - 12.0, TERRAIN_HALF_WORLD - 120.0, edgeDist);
      const depthVal = float(22.0).toVar();
      const terrainHVal = float(-22.0).toVar();

      If(insideDomain.greaterThan(0.001), () => {
        const terrainH = terrainGPU.sampleHeightAtWorldXZ(wPos.xz);
        terrainHVal.assign(mix(float(-22.0), terrainH, insideDomain));
        const rawDepth = max(0.0, terrainH.negate());
        depthVal.assign(mix(float(22.0), rawDepth, insideDomain));
      });

      return vec3(depthVal, insideDomain, terrainHVal);
    });

    const coastalField = computeDepthAndDomain(positionWorld);
    const terrainDepthApprox = coastalField.x;
    const insideDomainMask = coastalField.y;
    const terrainHApprox = coastalField.z;
    // Safe normalize: on perfectly flat seabed the gradient is (0,0) and normalize() would return NaN (black water).
    const shoreOutDir = vShoreField.xy.div(max(length(vShoreField.xy), 1e-4));
    const steepShoreRock = clamp(vShoreField.z, 0.0, 1.0);

    // Precompute marching beach wave-front phase & leading-lip slope so BOTH water normal (volume!)
    // and breaking foam share the exact same advancing wave crests!
    const shoreTime = uniforms.uTime.mul(float(0.52).add(uniforms.uWindSpeed.mul(0.42)));
    const shoreWarpNoise = valueNoise2D(positionWorld.xz.mul(0.11).add(vec2(shoreTime.mul(0.07), shoreTime.mul(-0.05))))
      .sub(0.5)
      .mul(1.35);
    const wavePhase1 = terrainDepthApprox.mul(2.55).add(shoreTime.mul(1.85)).add(shoreWarpNoise.mul(1.4));
    const wavePhase2 = terrainDepthApprox.mul(1.62).add(shoreTime.mul(1.28)).add(shoreWarpNoise.mul(1.8)).add(2.35);
    const waveSin1 = sin(wavePhase1);
    const waveSin2 = sin(wavePhase2);
    // Advancing lip slope (cos(phase) where wave is rising & pushing shoreward)
    const breakerZoneMask = smoothstep(3.1, 0.2, terrainDepthApprox)
      .mul(smoothstep(0.06, 0.35, terrainDepthApprox))
      .mul(insideDomainMask);
    const breakerLipTilt = cos(wavePhase1)
      .mul(smoothstep(-0.2, 0.85, waveSin1))
      .mul(0.26)
      .add(cos(wavePhase2).mul(smoothstep(-0.1, 0.85, waveSin2)).mul(0.15))
      .mul(breakerZoneMask);

    // --- 3. NORMALS: 128x128 FFT (or Gerstner) + 2 Close-Up Capillary Layers (0.25-1.5 m) + Wave Lip Volume ---
    const computeWaterNormalsAndFoam = Fn(
      ([wPos, cPos, gNorm, lipTilt, sOut]: [
        Node<'vec3'>,
        Node<'vec3'>,
        Node<'vec3'>,
        Node<'float'>,
        Node<'vec2'>,
      ]) => {
        const dist = length(wPos.sub(cPos));
        const t = waveTime;

        // Smooth distance attenuation per FFT cascade (zero aliasing in aerial views!)
        const fadeC0 = smoothstep(2600.0, 140.0, dist);
        const fadeC1 = smoothstep(900.0, 60.0, dist);
        const fadeC2 = smoothstep(340.0, 22.0, dist);

        const baseSlopeX = float(0.0).toVar();
        const baseSlopeZ = float(0.0).toVar();
        const fftCrestFold = float(0.0).toVar();

        If(this.uUseFFT.greaterThan(0.5), () => {
          // (A) Paso 2: Coupled 128x128 3-cascade JONSWAP FFT slopes (160 m / 37 m / 7.5 m) + strict Jacobian
          const uv0 = wPos.xz.mul(invL0);
          const uv1 = wPos.xz.mul(invL1);
          const uv2 = wPos.xz.mul(invL2);
          const g0 = texture(this.spectralFFT.gradTextures[0], uv0);
          const g1 = texture(this.spectralFFT.gradTextures[1], uv1);
          const g2 = texture(this.spectralFFT.gradTextures[2], uv2);
          baseSlopeX.assign(
            g0.x.mul(0.76).mul(fadeC0).add(g1.x.mul(0.68).mul(fadeC1)).add(g2.x.mul(0.62).mul(fadeC2)),
          );
          baseSlopeZ.assign(
            g0.y.mul(0.76).mul(fadeC0).add(g1.y.mul(0.68).mul(fadeC1)).add(g2.y.mul(0.62).mul(fadeC2)),
          );
          const f1 = texture(this.spectralFFT.dispTextures[1], uv1).w;
          const f2 = texture(this.spectralFFT.dispTextures[2], uv2).w;
          // Require coherent crest steepness from both mid & short cascades -> ZERO periodic specks!
          fftCrestFold.assign(clamp(f1.mul(0.75).add(f2.mul(0.55)), 0.0, 1.0));
        }).Else(() => {
          const uvA = vec2(wPos.x.mul(0.883).add(wPos.z.mul(0.469)), wPos.z.mul(0.883).sub(wPos.x.mul(0.469)));
          const uvB = vec2(wPos.x.mul(-0.225).add(wPos.z.mul(0.974)), wPos.z.mul(-0.225).sub(wPos.x.mul(0.974)));

          const pA = uvA.mul(vec2(0.17, 0.11)).add(vec2(t.mul(0.38), t.mul(-0.24)));
          const nA0 = valueNoise2D(pA);
          const gAx = valueNoise2D(pA.add(vec2(0.14, 0.0))).sub(nA0).mul(0.52).mul(fadeC1);
          const gAz = valueNoise2D(pA.add(vec2(0.0, 0.14))).sub(nA0).mul(0.52).mul(fadeC1);

          const pB = uvB.mul(vec2(0.52, 0.36)).add(vec2(t.mul(-0.62).add(nA0.mul(0.6)), t.mul(0.46)));
          const nB0 = valueNoise2D(pB);
          const gBx = valueNoise2D(pB.add(vec2(0.16, 0.0))).sub(nB0).mul(0.58).mul(fadeC2);
          const gBz = valueNoise2D(pB.add(vec2(0.0, 0.16))).sub(nB0).mul(0.58).mul(fadeC2);

          baseSlopeX.assign(
            gNorm.x
              .negate()
              .add(gAx.mul(0.883).sub(gAz.mul(0.469)))
              .add(gBx.mul(-0.225).sub(gBz.mul(0.974))),
          );
          baseSlopeZ.assign(
            gNorm.z
              .negate()
              .add(gAx.mul(0.469).add(gAz.mul(0.883)))
              .add(gBx.mul(0.974).add(gBz.mul(-0.225))),
          );
        });

        // (C) TWO rotated high-frequency capillary ripple layers (0.25-1.5 m, crisp within < 85 m!)
        // Breaks planar reflections into real sparkling water facets on close zoom (ZERO oil/wax surface!)
        const wDir = normalize(this.uWindDir);
        const wPerp = vec2(wDir.y.negate(), wDir.x);
        const windU = dot(wPos.xz, wDir);
        const windV = dot(wPos.xz, wPerp);

        const capSlopeX = float(0.0).toVar();
        const capSlopeZ = float(0.0).toVar();

        // Layer 1 (~1.2 m cross-directional wind chop, active out to ~280 m -> breaks horizontal metallic stripes!)
        const fadeCap1 = smoothstep(280.0, 14.0, dist);
        If(fadeCap1.greaterThan(0.005), () => {
          const p1 = vec2(windU.mul(1.35).sub(t.mul(1.65)), windV.mul(1.18).add(t.mul(0.62)));
          const n10 = valueNoise2D(p1);
          const n1u = valueNoise2D(p1.add(vec2(0.16, 0.0))).sub(n10).mul(0.82).mul(fadeCap1);
          const n1v = valueNoise2D(p1.add(vec2(0.0, 0.16))).sub(n10).mul(0.76).mul(fadeCap1);
          capSlopeX.addAssign(n1u.mul(wDir.x).add(n1v.mul(wPerp.x)));
          capSlopeZ.addAssign(n1u.mul(wDir.y).add(n1v.mul(wPerp.y)));
        });

        // Layer 2 (~0.32 m ultra-fine capillary micro-facets rotated 58° off wind, strictly within < 85 m!)
        const fadeCap2 = smoothstep(88.0, 5.0, dist);
        If(fadeCap2.greaterThan(0.005), () => {
          const uv2 = vec2(wPos.x.mul(0.53).add(wPos.z.mul(0.848)), wPos.z.mul(0.53).sub(wPos.x.mul(0.848)));
          const p2 = uv2.mul(vec2(4.4, 3.1)).add(vec2(t.mul(-2.85), t.mul(2.15)));
          const n20 = valueNoise2D(p2);
          const n2x = valueNoise2D(p2.add(vec2(0.18, 0.0))).sub(n20).mul(0.45).mul(fadeCap2);
          const n2z = valueNoise2D(p2.add(vec2(0.0, 0.18))).sub(n20).mul(0.45).mul(fadeCap2);
          capSlopeX.addAssign(n2x.mul(0.53).sub(n2z.mul(0.848)));
          capSlopeZ.addAssign(n2x.mul(0.848).add(n2z.mul(0.53)));
        });

        // Layer 3: near-camera detail from the real spectrum. The 7.5 m FFT tile repeats on an axis-aligned
        // grid (reads as a symmetric pattern up close), so resample it rotated and shrunk twice: same
        // natural wave shapes and speeds, no visible lattice, no blobby value-noise cells.
        If(this.uUseFFT.greaterThan(0.5), () => {
          const fadeD1 = smoothstep(45.0, 3.0, dist);
          const fadeD2 = smoothstep(20.0, 1.5, dist);
          const rotUV = (ang: number, scale: number) => {
            const c = Math.cos(ang) * scale * invL2;
            const sn = Math.sin(ang) * scale * invL2;
            return vec2(wPos.x.mul(c).sub(wPos.z.mul(sn)), wPos.x.mul(sn).add(wPos.z.mul(c)));
          };
          const rotBack = (g: Node<'vec4'>, ang: number, w: Node<'float'>) => {
            const c = Math.cos(ang);
            const sn = Math.sin(ang);
            // Gradient was taken in rotated space: rotate it back to world xz.
            capSlopeX.addAssign(g.x.mul(c).add(g.y.mul(sn)).mul(w));
            capSlopeZ.addAssign(g.y.mul(c).sub(g.x.mul(sn)).mul(w));
          };
          const A1 = 0.65;
          const A2 = -1.12;
          rotBack(texture(this.spectralFFT.gradTextures[2], rotUV(A1, 2.35)), A1, fadeD1.mul(0.34));
          rotBack(texture(this.spectralFFT.gradTextures[2], rotUV(A2, 4.3)), A2, fadeD2.mul(0.22));
        });

        // Add subtle volumetric normal tilt on advancing shore breaker lips (catches sunlight & shades trough!)
        const totalSlopeX = baseSlopeX.add(capSlopeX).add(sOut.x.mul(lipTilt));
        const totalSlopeZ = baseSlopeZ.add(capSlopeZ).add(sOut.y.mul(lipTilt));
        const finalN = normalize(vec3(totalSlopeX.negate(), float(1.0), totalSlopeZ.negate()));

        return vec4(finalN.x, finalN.y, finalN.z, fftCrestFold);
      },
    );

    const waveResult = computeWaterNormalsAndFoam(
      positionWorld,
      cameraPosition,
      vGerstnerNormal,
      breakerLipTilt,
      shoreOutDir,
    );
    const waterNormal = normalize(vec3(waveResult.x, waveResult.y, waveResult.z));
    const fftCrestFold = waveResult.w;

    // --- 4. REAL SCREEN-SPACE REFRACTION + EXACT OPTICAL DEPTH + SOFT SHORELINE FADE ---
    const camDistFrag = length(positionWorld.sub(cameraPosition));
    const waterLinear = linearDepth();
    const depthScaleMeters = cameraFar.sub(cameraNear);

    // Fade refraction cleanly to 0 right at the soft shoreline edge (< 0.35 m) so wet sand blends seamlessly!
    const refrStrength = mix(float(0.024), float(0.005), smoothstep(20.0, 220.0, camDistFrag))
      .mul(smoothstep(0.08, 0.55, terrainDepthApprox));
    const rawRefrUV = clamp(
      screenUV.add(vec2(waterNormal.x.mul(refrStrength), waterNormal.z.mul(refrStrength.mul(0.85)))),
      vec2(0.002, 0.002),
      vec2(0.998, 0.998),
    );

    // Single ViewportDepthTextureNode lookup (0 duplicate depth copy!) with above-water rock rejection
    const sceneLinAtRaw = linearDepth(viewportDepthTexture(rawRefrUV));
    const rawDiff = sceneLinAtRaw.sub(waterLinear);
    const hitAboveWater = rawDiff.lessThan(0.0);
    const safeRefrUV = hitAboveWater.select(screenUV, rawRefrUV);

    const rawThicknessM = max(rawDiff, 0.0).mul(depthScaleMeters);
    const rayThicknessM = hitAboveWater.select(terrainDepthApprox, rawThicknessM);
    const refractedSceneColor = viewportSharedTexture(safeRefrUV).xyz;

    // Clamp effective optical depth strictly inside domain
    const effectiveOpticalDepth = mix(
      float(24.0),
      min(rayThicknessM, terrainDepthApprox.mul(1.75).add(0.12)),
      insideDomainMask,
    );

    // --- 5. ORGANIC BROKEN FBM FOAM: Advancing Beach Lip, Windward/Leeward Cliff Surf, Strict Whitecaps ---
    const computeOrganicFoam = Fn(
      ([wPos, optDepth, crestFold, sOut]: [
        Node<'vec3'>,
        Node<'float'>,
        Node<'float'>,
        Node<'vec2'>,
      ]) => {
        const t = shoreTime;

        // Two rotated scrolling scales of our new 512x512 domain-warped FBM foam texture (ZERO Voronoi!)
        const uvF1 = wPos.xz.mul(0.095).add(vec2(t.mul(0.05), t.mul(-0.036)));
        const uvF2 = vec2(wPos.x.mul(0.19).sub(wPos.z.mul(0.14)), wPos.x.mul(0.14).add(wPos.z.mul(0.19))).add(
          vec2(t.mul(-0.072), t.mul(0.054)),
        );
        const f1 = texture(this.foamTex, uvF1); // R=shredded lace wisps, G=turbulent froth, B=micro-bubbles
        const f2 = texture(this.foamTex, uvF2);
        const laceWisp = clamp(f1.x.mul(0.6).add(f2.x.mul(0.55)), 0.0, 1.0);
        const frothTex = clamp(f1.y.mul(0.62).add(f2.y.mul(0.52)), 0.0, 1.0);
        const bubbleTex = clamp(f1.z.mul(0.55).add(f2.z.mul(0.55)), 0.0, 1.0);

        // Windward vs. leeward modulation + macro coastal variability (breaks uniform rings around rocks!)
        const wDir = normalize(this.uWindDir);
        const windward = clamp(dot(sOut, wDir.negate()).mul(0.5).add(0.5), 0.0, 1.0);
        const windwardBoost = mix(float(0.28), float(1.0), smoothstep(0.15, 0.85, windward));
        const macroCoastPatch = smoothstep(
          0.22,
          0.82,
          valueNoise2D(wPos.xz.mul(0.048).add(vec2(shoreWarpNoise.mul(0.5), t.mul(0.03)))),
        );
        const rockSurfMod = mix(float(0.32), float(1.0), windwardBoost.mul(0.65).add(macroCoastPatch.mul(0.35)));

        // (1) Windward pulsing impact foam against steep cliffs/skerries + soft irregular lap on beaches
        // (NO hard white electrical-tape line along gentle beach sand; pulses strongly on windward rock walls!)
        const shoreFadeOut = smoothstep(0.02, 0.22, optDepth);
        const impactPulse = pow(sin(t.mul(1.45).add(shoreWarpNoise.mul(2.4))).mul(0.5).add(0.5), 2.0);
        const cliffImpactRadius = mix(float(0.65), float(1.45), steepShoreRock.mul(windwardBoost).mul(0.55 + 0.45));
        const shoreContactBand = smoothstep(
          cliffImpactRadius,
          0.12,
          optDepth.add(shoreWarpNoise.mul(0.28)),
        ).mul(shoreFadeOut);
        const rockImpactStrength = mix(
          float(0.65),
          float(0.85).add(impactPulse.mul(0.65).mul(windwardBoost)),
          steepShoreRock,
        );
        const cliffAndRockLap = shoreContactBand
          .mul(rockSurfMod)
          .mul(rockImpactStrength)
          .mul(smoothstep(0.26, 0.76, frothTex.mul(0.68).add(bubbleTex.mul(0.32))));

        // (2) Crisp, narrow photographic white surf breaking line along the beach (NO airbrushed blur!)
        const leadLip1 = pow(smoothstep(0.58, 0.98, waveSin1), 2.2);
        const leadLip2 = pow(smoothstep(0.64, 0.98, waveSin2), 2.4).mul(0.6);
        // Tight shoreline swash lip right where water meets sand (0.04..0.62 m)
        const shoreSwashLip = smoothstep(0.72, 0.14, terrainDepthApprox.add(shoreWarpNoise.mul(0.18)))
          .mul(smoothstep(0.03, 0.16, terrainDepthApprox))
          .mul(insideDomainMask)
          .mul(smoothstep(0.28, 0.56, frothTex.mul(0.6).add(laceWisp.mul(0.4))));
        const beachZone = smoothstep(2.2, 0.12, terrainDepthApprox)
          .mul(insideDomainMask)
          .mul(shoreFadeOut);
        const shallowPeak = smoothstep(1.05, 0.08, terrainDepthApprox);
        const crispFroth = smoothstep(0.32, 0.56, frothTex.mul(0.65).add(laceWisp.mul(0.35)));
        const breakerFoam = max(
          max(leadLip1, leadLip2)
            .mul(beachZone)
            .mul(mix(0.55, 1.0, shallowPeak))
            .mul(mix(0.65, 1.0, macroCoastPatch))
            .mul(crispFroth)
            .mul(1.8),
          shoreSwashLip.mul(1.25),
        );

        // (3) Crisp cellular lace/webbing drift ribbons & curved cove eddies (leaving 75% of bay water crystal-clear!)
        const eddyPhase = terrainDepthApprox.mul(1.15).add(shoreWarpNoise.mul(3.2)).sub(t.mul(0.28));
        const eddyRibbon = pow(smoothstep(0.68, 0.98, sin(eddyPhase).mul(0.5).add(0.5)), 2.8);
        const crispLace = smoothstep(0.54, 0.72, laceWisp);
        const recedeWisps = smoothstep(5.2, 0.25, terrainDepthApprox)
          .mul(insideDomainMask)
          .mul(shoreFadeOut)
          .mul(eddyRibbon)
          .mul(crispLace)
          .mul(0.92);

        // (4) Restrained open-sea whitecaps (only genuinely steep crests -> ZERO repetitive specks in open water!)
        const whitecapPatch = smoothstep(
          0.56,
          0.88,
          valueNoise2D(wPos.xz.mul(0.024).sub(vec2(t.mul(0.05), t.mul(-0.04)))),
        );
        // Keep open-sea whitecaps ultra-sparse so foreground sea stays clean without scattered procedural dots!
        const whitecapMask = smoothstep(0.62, 0.92, crestFold)
          .mul(whitecapPatch)
          .mul(smoothstep(0.52, 0.78, frothTex.mul(0.65).add(bubbleTex.mul(0.35))))
          .mul(smoothstep(2.5, 6.0, terrainDepthApprox))
          .mul(smoothstep(380.0, 90.0, camDistFrag))
          .mul(0.08);

        // (5) Optional ultra-subtle Langmuir wind streaks (OFF by default! Heavily domain-warped, < 0.075 when ON)
        const langmuir = float(0.0).toVar();
        If(this.uLangmuirEnabled.greaterThan(0.5), () => {
          const wPerp = vec2(wDir.y.negate(), wDir.x);
          const alongW = dot(wPos.xz, wDir);
          const acrossW = dot(wPos.xz, wPerp);
          const lWarp = valueNoise2D(vec2(alongW.mul(0.014), acrossW.mul(0.028)))
            .sub(0.5)
            .mul(18.0)
            .add(valueNoise2D(wPos.xz.mul(0.042)).sub(0.5).mul(6.5));
          const band = pow(smoothstep(0.68, 0.98, sin(acrossW.mul(0.11).add(lWarp)).mul(0.5).add(0.5)), 4.0);
          const patch = smoothstep(0.45, 0.84, valueNoise2D(vec2(alongW.mul(0.009).sub(t.mul(0.04)), acrossW.mul(0.02))));
          langmuir.assign(
            band
              .mul(patch)
              .mul(smoothstep(0.48, 0.9, laceWisp))
              .mul(smoothstep(5.0, 14.0, terrainDepthApprox))
              .mul(smoothstep(900.0, 120.0, camDistFrag))
              .mul(0.072),
          );
        });

        const notDryLand = smoothstep(0.72, 0.14, terrainHApprox);
        const coastalFoam = max(cliffAndRockLap, breakerFoam).add(recedeWisps).mul(notDryLand);
        const totalFoam = coastalFoam.add(whitecapMask).add(langmuir).mul(this.uFoamIntensity);
        return clamp(totalFoam, 0.0, 0.94);
      },
    );

    const foamMask = computeOrganicFoam(positionWorld, effectiveOpticalDepth, fftCrestFold, shoreOutDir);

    // Cloud Shadows gliding over the ocean (1 cheap 2D lookup shared with terrain!)
    const cloudShadowWater = skyShader.computeCloudShadow(positionWorld);
    // Terrain occlusion of the water: how much sky it sees (caves, under arches, narrow inlets) and
    // whether the sun reaches it (cliff shadows). The light *inside* the water comes from those, so
    // shaded water loses its glow, caustics and backlit crests instead of looking evenly lit.
    // Per vertex (the water fragment stage is full of textures); the water mesh is dense near the camera.
    const seaSkyVis = varying(seaSkyVisibilityAt(positionWorld));
    const seaSunVis = varying(seaSunVisibilityAt(positionWorld));
    const seaSunLight = seaSunVis.mul(cloudShadowWater);

    // Subtle animated sunlight caustics over sunlit submerged sand & rocks (opticalDepth in [0.08, 2.8 m])
    const computeCaustics = Fn(([wPos, optDepth, foam]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
      const caustics = float(0.0).toVar();
      If(insideDomainMask.greaterThan(0.01).and(optDepth.lessThan(3.0)), () => {
        const t = waveTime.mul(0.8);
        const p1 = wPos.xz.mul(0.62).add(vec2(t.mul(0.42), t.mul(-0.3)));
        const p2 = vec2(wPos.x.mul(0.5).sub(wPos.z.mul(0.42)), wPos.x.mul(0.42).add(wPos.z.mul(0.5))).add(
          vec2(t.mul(-0.34), t.mul(0.4)),
        );
        const n1 = float(1.0).sub(abs(valueNoise2D(p1).mul(2.0).sub(1.0)));
        const n2 = float(1.0).sub(abs(valueNoise2D(p2).mul(2.0).sub(1.0)));
        const net = pow(clamp(n1.mul(n2), 0.0, 1.0), 3.6);

        const depthMask = smoothstep(0.08, 0.36, optDepth).mul(smoothstep(2.9, 0.65, optDepth));
        const sunUp = smoothstep(0.04, 0.36, uniforms.uSunDir.y);
        caustics.assign(net.mul(depthMask).mul(sunUp).mul(float(1.0).sub(foam)).mul(0.36));
      });
      return caustics;
    });
    const causticsMask = computeCaustics(positionWorld, effectiveOpticalDepth, foamMask).mul(seaSunLight);

    // --- 6. PLANAR REFLECTOR UV PERTURBATION ---
    const reflDistort = mix(float(0.07), float(0.022), smoothstep(30.0, 380.0, camDistFrag)).mul(
      float(0.6).add(this.uWaveHeight.mul(0.5)),
    );
    const perturbedReflUV = clamp(
      screenUV.flipX().add(vec2(waterNormal.x.mul(reflDistort), waterNormal.z.mul(reflDistort.mul(0.78)))),
      vec2(0.003, 0.003),
      vec2(0.997, 0.997),
    );
    planarReflection.uvNode = perturbedReflUV;

    // --- 7. DEEP CANTABRIAN NAVY-PETROL OPEN SEA -> TRANSLUCENT OLIVE-EMERALD SHALLOW COVE (< 5.2 m) ---
    const deepSlateBody = vec3(0.0045, 0.024, 0.044);
    // Authentic Cantabrian shallow water shifts toward translucent olive-emerald over submerged rock/sand!
    const shallowAtlanticSlate = vec3(0.022, 0.068, 0.052);
    const realShallowOnly = smoothstep(5.2, 0.25, terrainDepthApprox).mul(insideDomainMask);

    // Beer-Lambert exponential absorption over the REAL refracted seabed (strong red absorption -> olive-emerald!)
    const beerTrans = exp(effectiveOpticalDepth.negate().mul(vec3(0.48, 0.16, 0.15)));
    const seabedVisible = smoothstep(4.8, 1.2, terrainDepthApprox)
      .mul(smoothstep(5.2, 1.8, rayThicknessM))
      .mul(insideDomainMask);
    const refractedWithCaustics = refractedSceneColor.add(vec3(0.14, 0.21, 0.17).mul(causticsMask));
    const refractedUnderWater = refractedWithCaustics.mul(beerTrans).mul(seabedVisible);

    // Subtle shadow shading right in front of an advancing wave lip
    const waveLipShade = float(1.0).sub(clamp(breakerLipTilt.negate(), 0.0, 0.25).mul(0.75));
    const scatterWeight = clamp(float(1.0).sub(beerTrans.y.mul(seabedVisible)), 0.0, 1.0);
    const inScatterBody = mix(
      deepSlateBody,
      shallowAtlanticSlate,
      realShallowOnly.mul(exp(effectiveOpticalDepth.negate().mul(0.35))),
    )
      .mul(waveLipShade)
      .mul(mix(float(0.62), float(1.0), cloudShadowWater))
      // In-scatter is mostly sunlight entering the water, the rest is skylight.
      .mul(mix(float(0.28), float(1.0), seaSunVis).mul(mix(float(0.3), float(1.0), seaSkyVis)));

    const waterAlbedoFn = Fn(([foam]: [Node<'float'>]) => {
      const foamAlbedo = vec3(0.94, 0.96, 0.98);
      return mix(inScatterBody.mul(1.3), foamAlbedo, foam);
    });

    const waterEmissiveFn = Fn(
      ([wPos, cPos, nWorld, crestH, foam]: [
        Node<'vec3'>,
        Node<'vec3'>,
        Node<'vec3'>,
        Node<'float'>,
        Node<'float'>,
      ]) => {
        const toFrag = wPos.sub(cPos);
        const dist = length(toFrag);
        const viewDir = toFrag.div(max(dist, 0.0001));

        const nDotV = clamp(dot(nWorld, viewDir.negate()), 0.0, 1.0);
        const fresnel = float(0.02).add(float(0.98).mul(pow(float(1.0).sub(nDotV), 5.0)));

        const reflDir = reflect(viewDir, nWorld);
        const safeReflDir = normalize(vec3(reflDir.x, max(reflDir.y, 0.015), reflDir.z));
        // Direct linear HDR sky + analytic cloud reflection matching planarReflection seamlessly under AgX!
        // Fallback sky reflection (outside the planar view): a cave roof hides most of that sky.
        const skyRefl = skyShader.computeSkyRadiance(safeReflDir, false, false).mul(0.88).mul(mix(float(0.12), float(1.0), seaSkyVis));

        const uvEdgeDist = min(
          min(perturbedReflUV.x, float(1.0).sub(perturbedReflUV.x)),
          min(perturbedReflUV.y, float(1.0).sub(perturbedReflUV.y)),
        );
        const planarValid = smoothstep(0.005, 0.055, uvEdgeDist)
          .mul(smoothstep(1800.0, 380.0, dist))
          .mul(this.uPlanarReflEnabled);
        // Cap the reflected sun disc: wave-distorted lookups would otherwise fetch it from beyond a rock's
        // silhouette and paint round sun blobs on water the rock is shading. Sun glints come from the
        // lit specular, which the shadow map does occlude.
        const planarCapped = min(planarReflection.xyz, vec3(3.5));
        const combinedRefl = mix(skyRefl, planarCapped.mul(0.92), planarValid);

        const notFoam = float(1.0).sub(foam.mul(0.94));
        const transColor = refractedUnderWater.add(inScatterBody.mul(scatterWeight).mul(0.68));

        // Strict grazing + backlit Subsurface Scattering ONLY (attenuates cleanly to exact 0.0 in aerial views!)
        // Eliminates ALL turquoise crest blotches in deep ocean from overhead cameras!
        const sunUp = smoothstep(-0.05, 0.35, uniforms.uSunDir.y);
        const grazingOnly = smoothstep(0.42, 0.08, abs(viewDir.y));
        const crestFactor = smoothstep(0.14, 0.5, crestH);
        const backLight = pow(clamp(dot(viewDir, uniforms.uSunDir), 0.0, 1.0), 3.8);
        const sssGlow = vec3(0.012, 0.125, 0.11)
          .mul(crestFactor)
          .mul(backLight)
          .mul(grazingOnly)
          .mul(sunUp)
          .mul(seaSunLight)
          .mul(smoothstep(0.5, 2.4, terrainDepthApprox))
          .mul(0.85);

        // Crisp cliff reflections & natural Fresnel horizon sheen (envMapIntensity = 0 prevents double whiteout)
        const horizonFresnelCap = mix(float(0.72), float(0.44), smoothstep(140.0, 1400.0, dist));
        const waterSurface = mix(
          transColor.add(sssGlow),
          combinedRefl.mul(0.95),
          clamp(fresnel.mul(0.88), 0.025, horizonFresnelCap),
        );
        return waterSurface.mul(notFoam);
      },
    );

    // --- 8. REAL SCREEN-SPACE TOKSVIG SPECULAR AA (dFdx/dFdy normal variance -> ZERO white confetti fireflies!) ---
    const dWNdx = dFdx(waterNormal);
    const dWNdy = dFdy(waterNormal);
    const normalVarWater = clamp(dot(dWNdx, dWNdx).add(dot(dWNdy, dWNdy)), 0.0, 1.0);
    const slopeEnergy = abs(waterNormal.x).add(abs(waterNormal.z));
    const subpixelVariance = smoothstep(18.0, 320.0, camDistFrag)
      .mul(0.045)
      .add(smoothstep(320.0, 2000.0, camDistFrag).mul(0.065));
    const baseRough = mix(float(0.075), float(0.12), clamp(slopeEnergy.mul(1.1), 0.0, 1.0));
    const toksvigRough = clamp(
      sqrt(baseRough.mul(baseRough).add(normalVarWater.mul(0.28)).add(subpixelVariance)),
      0.075,
      0.28,
    );
    const waterRoughness = mix(toksvigRough, float(0.86), foamMask);

    // Soft shoreline fade (opticalDepth < 0.25 m) merges cleanly into terrain swash run-up (ZERO clipping!)
    const waterOpacityFn = Fn(([optDepth, foam]: [Node<'float'>, Node<'float'>]) => {
      const maskedPuddleCut = smoothstep(1.25, 0.75, terrainHApprox);
      const softShoreFade = mix(float(1.0), smoothstep(0.0, 0.25, optDepth), insideDomainMask);
      return clamp(max(softShoreFade, foam.mul(0.95)).mul(maskedPuddleCut), 0.0, 1.0);
    });

    // CRITICAL: Disable built-in PBR envMap IBL on water so it NEVER double-reflects the bright sky
    // on top of waterEmissiveFn's planar+sky reflection (eliminates washed-out white/silver horizon!)
    material.envMapIntensity = 0.0;
    material.colorNode = waterAlbedoFn(foamMask);
    material.roughnessNode = waterRoughness;
    material.normalNode = transformNormalToView(waterNormal);
    material.aoNode = seaSkyVis;
    material.emissiveNode = waterEmissiveFn(positionWorld, cameraPosition, waterNormal, vWaveCrest, foamMask);
    material.opacityNode = waterOpacityFn(effectiveOpticalDepth, foamMask);
    const waterCloudShadowFn = Fn(([shadow]: [Node<'vec3'>]) => shadow.mul(cloudShadowWater));
    material.receivedShadowNode = waterCloudShadowFn as unknown as typeof material.receivedShadowNode;

    this.mesh = new Mesh(geometry, material);
    this.mesh.name = 'HorizonWater';
    this.mesh.position.y = 0;
    this.mesh.add(planarReflection.target);
    this.mesh.receiveShadow = true;
    this.mesh.castShadow = false;
    this.mesh.renderOrder = 2;
    this.mesh.frustumCulled = false;
  }

  /** Objects on this camera layer are left out of the water's planar reflection (small rocks, etc.). */
  public excludeLayerFromReflection(camera: Camera, layer: number): void {
    this.planarReflection.reflector.getVirtualCamera(camera).layers.disable(layer);
  }

  public update(
    renderer: WebGPURenderer,
    timeSec: number,
    windSpeedNorm: number,
    waterSettings: WaterSettingsState,
  ): void {
    this.uUseFFT.value = waterSettings.fftEnabled ? 1.0 : 0.0;
    this.uPlanarReflEnabled.value = waterSettings.planarReflections ? 1.0 : 0.0;
    this.uLangmuirEnabled.value = waterSettings.langmuirStreaks ? 1.0 : 0.0;
    this.uWaveHeight.value = waterSettings.waveHeight;
    this.uFoamIntensity.value = waterSettings.foamIntensity;

    const rad = (waterSettings.windAngleDeg * Math.PI) / 180.0;
    this.uWindDir.value.set(Math.cos(rad), Math.sin(rad));

    if (waterSettings.fftEnabled) {
      this.spectralFFT.update(
        renderer,
        timeSec,
        windSpeedNorm,
        waterSettings.windAngleDeg,
        waterSettings.waveHeight,
        waterSettings.choppiness,
      );
    }
  }
}
