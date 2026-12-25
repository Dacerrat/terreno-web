import { type Camera, Color, type DirectionalLight, type Light, Mesh, Vector2 } from 'three';
import {
  abs,
  cameraFar,
  cameraNear,
  cameraPosition,
  cameraProjectionMatrix,
  cameraViewMatrix,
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
  lights,
  linearDepth,
  log2,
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
  textureSize,
  transformNormalToView,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
  viewportSharedTexture,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial, type TextureNode, type WebGPURenderer } from 'three/webgpu';
import { depthSoFar } from '../core/depthSoFar.js';
import type { AtmosphereUniforms } from '../atmosphere/atmosphereParams.js';
import { rainRings, rainSplashes, uRain } from '../atmosphere/storm.js';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import type { WaterSettingsState } from '../core/state.js';
import { hash21, valueNoise2D } from '../terrain/cliffGeology.js';
import { AROUND_HALF } from '../sdf/shallows.js';
import { TERRAIN_HALF_WORLD, type TerrainGPU } from '../terrain/TerrainGPU.js';
import { groundAround, setAround, uAround } from './aroundSea.js';
import { breakerNoise, CoastalWaves, coastalClock, coastalWaveFoam, coastalWaveSurface, sampleCoastalField } from './CoastalWaves.js';
import { createCellularFoamTexture } from './foamTexture.js';
import { FFT_CASCADE_LENGTHS, SpectralOceanFFT } from './SpectralOceanFFT.js';

import { SeaMesh } from './seaMesh.js';
import { seaSkyVisibilityAt, seaSunVisibilityAt } from '../lighting/skyVisibility.js';
import { picture, pictureWhere } from '../render/finer.js';
import { glintsLikeWater } from '../render/waterGlint.js';

/** What the types of three.js do not know about a matrix. */
interface Rows {
  element(column: number): { element(row: number): Node<'float'> };
}

/** Size of the mirrored picture beside the one on screen. */
const MIRROR = 0.35;

/**
 * AAA Cantabrian / Atlantic Ocean Surface (v19):
 * - Paso 1 (always active):
 *   1) Real screen-space refraction (`viewportSharedTexture` + `depthSoFar` + `linearDepth`)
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

  /** Whatever has to be otherwise while the mirrored picture is drawn. */
  public withinMirror: <T>(draw: () => T) => T = (draw) => draw();
  public readonly uUseFFT = uniform(1.0);
  public readonly uPlanarReflEnabled = uniform(1.0);
  public readonly uLangmuirEnabled = uniform(0.0);
  public readonly uWaveHeight = uniform(1.0);
  public readonly uFoamIntensity = uniform(1.0);
  /** Sun colour x intensity at sea level (for light passing through crests). */
  public readonly uSunIrradiance = uniform(new Color(1, 1, 1));
  public readonly coastalWaves = new CoastalWaves();
  public readonly uWindDir = uniform(new Vector2(Math.cos((28 * Math.PI) / 180), Math.sin((28 * Math.PI) / 180)));

  public readonly foamTex;
  private readonly planarReflection: ReturnType<typeof reflector>;
  private readonly sea = new SeaMesh();
  /** See `SkyEnvironmentIBL.skyLight`. To be set before the first picture. */
  public skyLight: (() => Node<'vec3'>) | null = null;

  constructor(skyShader: SkyShaderNodes, uniforms: AtmosphereUniforms, terrainGPU: TerrainGPU) {
    this.spectralFFT = new SpectralOceanFFT();
    this.foamTex = createCellularFoamTexture();

    const planarReflection = reflector({
      resolutionScale: MIRROR,
      bounces: false,
      generateMipmaps: true,
    });
    planarReflection.target.rotateX(-Math.PI / 2);
    this.planarReflection = planarReflection;
    // The mirrored scene is a second picture to draw: not at all while nobody looks at it.
    const mirror = planarReflection.reflector;
    const draw = mirror.updateBefore.bind(mirror);
    mirror.updateBefore = (frame) => ((this.uPlanarReflEnabled.value as number) > 0 ? this.withinMirror(() => draw(frame)) : false);

    const material = new MeshStandardNodeMaterial({
      fog: true,
      transparent: true,
      depthWrite: false,
    });
    material.metalnessNode = float(0.0);
    glintsLikeWater(material);

    const waveTime = uniforms.uTime.mul(float(0.62).add(uniforms.uWindSpeed.mul(0.58)));
    const invL0 = 1.0 / FFT_CASCADE_LENGTHS[0];
    const invL1 = 1.0 / FFT_CASCADE_LENGTHS[1];
    const invL2 = 1.0 / FFT_CASCADE_LENGTHS[2];

    // How far the ground under the sea is known: finely in the square and close to it, and up to a kilometre around it.
    const shareOf = (edge: Node<'float'>, from: number, to: number): Node<'float'> => smoothstep(from, to, edge);
    const aroundShare = (edge: Node<'float'>): Node<'float'> => shareOf(edge, AROUND_HALF - 20.0, AROUND_HALF - 90.0).mul(uAround);

    // --- 1. VERTEX STAGE: Switchable Paso 2 (128x128 3-Cascade JONSWAP FFT) vs Paso 1 (4-Wave Gerstner) ---
    /** x = height of the ground (-22 where nobody knows it), y = 0-1: known. */
    const groundV = Fn(([xz]: [Node<'vec2'>]) => {
      const edge = max(abs(xz.x), abs(xz.y));
      const near = shareOf(edge, TERRAIN_HALF_WORLD - 4.0, TERRAIN_HALF_WORLD - 42.0);
      const wide = aroundShare(edge);
      const h = float(-22.0).toVar();
      If(near.lessThan(0.999).and(wide.greaterThan(0.001)), () => {
        h.assign(mix(float(-22.0), groundAround(xz).x, wide));
      });
      If(near.greaterThan(0.001), () => {
        h.assign(mix(h, terrainGPU.sampleHeightAtWorldXZ(xz), near));
      });
      return vec2(h, max(near, wide));
    });
    const worldXZ = positionLocal.xz.add(this.sea.uMiddle);
    /** 1 close to the camera, 0 where the mesh is too coarse for a wave. */
    const denseMesh = (xz: Node<'vec2'>): Node<'float'> => {
      const away = xz.sub(cameraPosition.xz).abs();
      return smoothstep(420.0, 240.0, max(away.x, away.y));
    };

    const evaluateVertexWaves = Fn(([xz]: [Node<'vec2'>]) => {
      const ground = groundV(xz).toVar();
      const insideDomain = ground.y;
      const depthV = max(0.0, ground.x.negate()).toVar();

      const coast = sampleCoastalField(xz);
      const shallowDamp = smoothstep(0.18, 1.9, depthV);
      const horizonDamp = denseMesh(xz);
      // Long waves don't reach the water behind a headland; short local chop mostly does.
      const shelterV = mix(float(1.0), coast.y, insideDomain);
      const ampScale = shallowDamp.mul(horizonDamp).mul(mix(float(0.42), float(1.0), shelterV));

      // (A) Paso 2: 128x128 3-Cascade GPU Spectral JONSWAP FFT trochoidal XYZ displacement
      const d0 = texture(this.spectralFFT.dispTextures[0], xz.mul(invL0)).level(float(0.0));
      const d1 = texture(this.spectralFFT.dispTextures[1], xz.mul(invL1)).level(float(0.0));
      const d2 = texture(this.spectralFFT.dispTextures[2], xz.mul(invL2)).level(float(0.0));
      const fftDisp = d0.xyz.mul(0.7).add(d1.xyz.mul(0.32)).add(d2.xyz.mul(0.14)).mul(ampScale);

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

      // Swell arriving at this shore: bent, slowed and steepened by the seabed (see CoastalWaves).
      const clockV = coastalClock(xz, coast, uniforms.uTime);
      const swell = coastalWaveSurface(xz, depthV, coast, clockV, uniforms.uWindSpeed, this.uWaveHeight);
      // The roller is a heap of foam riding on the front of the wave: lumpy, thicker in some stretches.
      // Follows the smooth crest, not the foam's edge: that edge is narrower than a triangle and would spike.
      const lumps = valueNoise2D(xz.mul(0.13).add(floor(clockV).mul(3.7)))
        .mul(0.6)
        .add(valueNoise2D(xz.mul(0.27)).mul(0.4));
      const heap = swell.w.mul(lumps).mul(0.45).mul(smoothstep(0.3, 1.2, depthV));
      const swellY = swell.x.add(heap).mul(insideDomain).mul(smoothstep(0.0, 0.25, horizonDamp));

      const safeY = clamp(finalDisp.y, -0.8, 0.9).add(swellY);
      return vec4(xz.x.add(finalDisp.x), safeY, xz.y.add(finalDisp.z), safeY);
    });

    const evaluateGerstnerNormal = Fn(([xz]: [Node<'vec2'>]) => {
      const depthV = max(0.0, groundV(xz).x.negate());
      const ampScale = smoothstep(0.18, 1.9, depthV).mul(denseMesh(xz)).mul(this.uWaveHeight);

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
    // Returns vec4(shoreOutX, shoreOutZ, steepRockShore01, how close rock above water is 0-1)
    const evaluateVertexShoreField = Fn(([xz]: [Node<'vec2'>]) => {
      const edgeDist = max(abs(xz.x), abs(xz.y));
      const insideDomain = smoothstep(TERRAIN_HALF_WORLD - 4.0, TERRAIN_HALF_WORLD - 42.0, edgeDist);
      const outVal = vec4(0.0, 1.0, 0.0, 0.0).toVar();
      If(insideDomain.greaterThan(0.001), () => {
        const hC = terrainGPU.sampleHeightAtWorldXZ(xz);
        If(hC.greaterThan(-11.0), () => {
          const hX = terrainGPU.sampleHeightAtWorldXZ(xz.add(vec2(2.6, 0.0)));
          const hZ = terrainGPU.sampleHeightAtWorldXZ(xz.add(vec2(0.0, 2.6)));
          const hX2 = terrainGPU.sampleHeightAtWorldXZ(xz.add(vec2(-2.6, 0.0)));
          const hZ2 = terrainGPU.sampleHeightAtWorldXZ(xz.add(vec2(0.0, -2.6)));
          const gX = hX.sub(hX2).mul(0.5);
          const gZ = hZ.sub(hZ2).mul(0.5);
          const gLen = sqrt(gX.mul(gX).add(gZ.mul(gZ)));
          const safeLen = max(gLen, 0.001);
          // Slope across 2.6 m: gentle sandy beach < 0.45; steep rocky cliff/skerry > 0.75
          const steepRock = smoothstep(0.42, 0.95, gLen.div(2.6));
          // Steepest neighbour counts too: next to a sheer wall the seabed itself can be flat.
          const top = max(max(hX, hX2), max(hZ, hZ2));
          const wall = smoothstep(0.42, 0.95, top.sub(hC).div(2.6));
          outVal.assign(
            vec4(gX.negate().div(safeLen), gZ.negate().div(safeLen), max(steepRock, wall), wall.mul(smoothstep(-0.8, 0.8, top))),
          );
        });
      });
      return outVal;
    });

    const wavePos4 = evaluateVertexWaves(worldXZ);
    material.positionNode = wavePos4.xyz;
    const vWaveCrest = varying(wavePos4.w, 'vWaterCrest');
    const vGerstnerNormal = varying(evaluateGerstnerNormal(worldXZ), 'vWaterGerstnerN');
    const vShoreField = varying(evaluateVertexShoreField(worldXZ), 'vWaterShoreField');

    // --- 2. FRAGMENT STAGE: Single Depth Lookup (ZERO extra gradient StorageBuffer reads per pixel!) ---
    const edge = max(abs(positionWorld.x), abs(positionWorld.z));
    const nearShare = shareOf(edge, TERRAIN_HALF_WORLD - 12.0, TERRAIN_HALF_WORLD - 120.0).toVar();
    const wideShare = aroundShare(edge).toVar();
    const wideGround = Fn(() => {
      const g = vec4(-22.0, 0.0, 0.0, -22.0).toVar();
      If(nearShare.lessThan(0.999).and(wideShare.greaterThan(0.001)), () => {
        g.assign(groundAround(positionWorld.xz));
      });
      return g;
    })().toVar() as unknown as Node<'vec4'>;
    const nearGround = Fn(() => {
      const h = float(-22.0).toVar();
      If(nearShare.greaterThan(0.001), () => {
        h.assign(terrainGPU.sampleHeightAtWorldXZ(positionWorld.xz));
      });
      return h;
    })();
    const terrainHApprox = mix(mix(float(-22.0), wideGround.x, wideShare), nearGround, nearShare).toVar();
    const terrainDepthApprox = max(0.0, terrainHApprox.negate());
    const insideDomainMask = max(nearShare, wideShare);
    // Out there the points of the mesh are too far apart to look for walls: each pixel sees to it (see `evaluateVertexShoreField`).
    const wideWall = smoothstep(0.42, 0.95, wideGround.w.sub(wideGround.x).div(2.6));
    const wideShore = vec4(
      wideGround.yz.negate(),
      max(smoothstep(0.42, 0.95, length(wideGround.yz)), wideWall),
      wideWall.mul(smoothstep(-0.8, 0.8, wideGround.w)),
    ).mul(wideShare);
    const shoreField = mix(wideShore, vShoreField, nearShare).toVar() as unknown as Node<'vec4'>;
    // Safe normalize: on perfectly flat seabed the gradient is (0,0) and normalize() would return NaN (black water).
    const shoreOutDir = shoreField.xy.div(max(length(shoreField.xy), 1e-4));
    const steepShoreRock = clamp(shoreField.z, 0.0, 1.0);

    // The same swell the vertices ride, per pixel: slope for the normal, breaking for the foam.
    const shoreTime = uniforms.uTime.mul(float(0.52).add(uniforms.uWindSpeed.mul(0.42)));
    const coastField = sampleCoastalField(positionWorld.xz);
    const swellClock = coastalClock(positionWorld.xz, coastField, uniforms.uTime);
    const swellSurface = coastalWaveSurface(
      positionWorld.xz,
      terrainDepthApprox,
      coastField,
      swellClock,
      uniforms.uWindSpeed,
      this.uWaveHeight,
    );
    const ragged = breakerNoise(positionWorld.xz, swellClock, valueNoise2D);
    const swellFoam = coastalWaveFoam(
      positionWorld.xz,
      terrainDepthApprox,
      coastField,
      swellClock,
      uniforms.uWindSpeed,
      this.uWaveHeight,
      ragged,
    );
    const shelter = mix(float(1.0), coastField.y, insideDomainMask);

    // --- 3. NORMALS: every scale comes from the FFT spectrum. Mipmaps drop the waves a pixel can't resolve and
    // their slope variance comes back as roughness, so near water has crisp facets and far water has a broad,
    // stable sun path. No hand-tuned distance fades, no noise ripples.
    const slopeSample = Fn(([wPos, swellSlope, shelterF]: [Node<'vec3'>, Node<'vec2'>, Node<'float'>]) => {
      const slope = vec2(0.0, 0.0).toVar();
      const variance = float(0.0).toVar();
      const fold = float(1.0).toVar();
      // The two lattices of a tiled FFT line up with the axes: extra copies are rotated so nothing repeats.
      // `shift` (m) reads another piece of the map.
      const add = (
        cascade: 0 | 1 | 2,
        ang: number,
        scale: number,
        weight: Node<'float'>,
        folds: boolean,
        shift?: Node<'vec2'>,
      ) => {
        const c = Math.cos(ang);
        const sn = Math.sin(ang);
        const k = scale / FFT_CASCADE_LENGTHS[cascade];
        const q = shift ? wPos.xz.add(shift) : wPos.xz;
        const uv = vec2(q.x.mul(c * k).sub(q.y.mul(sn * k)), q.x.mul(sn * k).add(q.y.mul(c * k)));
        const g = picture(this.spectralFFT.gradTextures[cascade], uv) as unknown as Node<'vec4'>;
        slope.addAssign(vec2(g.x.mul(c).add(g.y.mul(sn)), g.y.mul(c).sub(g.x.mul(sn))).mul(weight));
        variance.addAssign(max(g.w.sub(g.x.mul(g.x)).sub(g.y.mul(g.y)), 0.0).mul(weight).mul(weight));
        if (folds) fold.addAssign(g.z.sub(1.0).mul(weight));
      };
      const longW = mix(float(0.45), float(1.0), shelterF);
      // Gusts: patches of wind-roughened water next to smoother slicks, tens to hundreds of metres wide.
      const drift = vec2(uniforms.uTime.mul(-0.016), uniforms.uTime.mul(-0.009));
      const gust = valueNoise2D(wPos.xz.mul(0.0085).add(drift))
        .mul(0.65)
        .add(valueNoise2D(vec2(wPos.x.add(wPos.z).mul(0.021), wPos.z.sub(wPos.x).mul(0.034)).add(drift)).mul(0.35));
      const chopW = mix(float(0.78), float(1.0), shelterF).mul(mix(float(0.55), float(1.3), smoothstep(0.2, 0.8, gust)));
      // From far away many tiles are in view at once and the eye finds the grid. There the copies that match the
      // moving mesh fade into a patchwork: broad noise regions, each reading a different piece of the same map.
      // Two sets of patches take turns, and each one changes piece only where the other fully covers it.
      const wide = smoothstep(160.0, 420.0, length(wPos.sub(cameraPosition)));
      const near = float(1.0).sub(wide);
      const region = valueNoise2D(wPos.xz.mul(0.0043).add(11.3))
        .mul(0.75)
        .add(valueNoise2D(wPos.xz.mul(0.0117).sub(27.9)).mul(0.25))
        .mul(9.0);
      const turn = smoothstep(0.2, 0.8, abs(fract(region.mul(0.5)).mul(2.0).sub(1.0))); // 1 at even, 0 at odd
      const evenId = floor(region.add(1.0).mul(0.5)).mul(2.0);
      const oddId = floor(region.mul(0.5)).mul(2.0).add(1.0);
      const piece = (id: Node<'float'>) => vec2(hash21(vec2(id, 3.7)), hash21(vec2(id, 19.1))).mul(640.0);
      // Two unrelated wave fields average out where they overlap: keep their joint energy constant.
      const keep = wide.div(sqrt(turn.mul(turn).add(float(1.0).sub(turn).mul(float(1.0).sub(turn)))));
      const evenW = turn.mul(keep);
      const oddW = float(1.0).sub(turn).mul(keep);
      add(0, 0.0, 1.0, longW.mul(0.78).mul(near), true);
      add(0, 0.17, 0.87, longW.mul(0.85).mul(evenW), true, piece(evenId));
      add(0, -0.21, 1.13, longW.mul(0.85).mul(oddW), true, piece(oddId));
      add(0, 0.9, 0.61, longW.mul(0.5).mul(float(1.0).sub(wide.mul(0.65))), false);
      add(1, 0.0, 1.0, chopW.mul(0.8).mul(near), true);
      add(1, 0.31, 0.83, chopW.mul(0.8).mul(evenW), true, piece(evenId));
      add(1, -0.26, 1.09, chopW.mul(0.8).mul(oddW), true, piece(oddId));
      add(2, 0.0, 1.0, chopW.mul(0.75), true);
      // Capillary ripples: the finest spectrum again, 2.7x and 6.1x smaller (down to ~1 cm).
      add(2, 0.65, 2.7, chopW.mul(0.6), false);
      add(2, -1.12, 6.1, chopW.mul(0.42), false);
      // From high up only the broad sheen survives: hand part of the remaining slope over to roughness.
      const far = smoothstep(200.0, 900.0, length(wPos.sub(cameraPosition))).mul(0.8);
      variance.addAssign(dot(slope, slope).mul(far));
      slope.mulAssign(float(1.0).sub(far));
      // Rain: each drop opens its rings, and from a few metres on the pitted surface only looks duller.
      If(uRain.greaterThan(0.004), () => {
        const away = length(wPos.sub(cameraPosition));
        slope.mulAssign(uRain.mul(-0.16).add(1.0));
        variance.addAssign(uRain.mul(smoothstep(3.0, 45.0, away)).mul(0.017));
        If(away.lessThan(30.0), () => {
          slope.addAssign(rainRings(wPos.xz, uRain.mul(0.95)).mul(smoothstep(30.0, 8.0, away)).mul(0.36));
        });
      });
      return vec4(slope.add(swellSlope), variance, fold);
    });
    const slopes = slopeSample(positionWorld, swellSurface.yz.mul(insideDomainMask), shelter).toVar();
    const slopeXZ = this.uUseFFT.greaterThan(0.5).select(
      slopes.xy,
      vGerstnerNormal.xz.negate().add(swellSurface.yz.mul(insideDomainMask)),
    );
    // Without the FFT its maps are empty: assume an even surface instead of reading zeros as breaking crests.
    const slopeVariance = mix(float(0.012), slopes.z, this.uUseFFT);
    const surfaceFold = mix(float(1.0), slopes.w, this.uUseFFT); // < 1 where crests pinch together, > 1 in stretched troughs
    // A facet turned away from the camera can't be what we see: bend it back to grazing (no black specks on crests).
    const viewDirW = normalize(positionWorld.sub(cameraPosition));
    const rawNormal = normalize(vec3(slopeXZ.x.negate(), float(1.0), slopeXZ.y.negate()));
    const waterNormal = normalize(
      rawNormal.add(viewDirW.negate().mul(max(float(0.06).add(dot(rawNormal, viewDirW)), 0.0))),
    );
    // Reflections bend with the longer waves only; the ripples below a pixel or two blur the image instead.
    const longSlope = texture(this.spectralFFT.gradTextures[0], positionWorld.xz.mul(invL0))
      .xy.mul(0.78)
      .add(texture(this.spectralFFT.gradTextures[1], positionWorld.xz.mul(invL1)).xy.mul(0.7))
      .add(texture(this.spectralFFT.gradTextures[2], positionWorld.xz.mul(invL2)).bias(float(1.0)).xy.mul(0.4));
    const reflSlope = this.uUseFFT
      .greaterThan(0.5)
      .select(
        mix(longSlope.mul(mix(float(0.4), float(1.0), shelter)).add(swellSurface.yz.mul(insideDomainMask)), slopeXZ, 0.5),
        slopeXZ,
      );
    const reflTilt = cameraViewMatrix.mul(vec4(reflSlope.x.negate(), 0.0, reflSlope.y.negate(), 0.0));
    // Same normal seen from the camera: +x tilts right on screen, +z towards the viewer.
    const tiltView = cameraViewMatrix.mul(vec4(waterNormal.x, 0.0, waterNormal.z, 0.0));

    // --- 4. REAL SCREEN-SPACE REFRACTION + EXACT OPTICAL DEPTH + SOFT SHORELINE FADE ---
    const camDistFrag = length(positionWorld.sub(cameraPosition));
    const waterLinear = linearDepth();
    const depthScaleMeters = cameraFar.sub(cameraNear);

    // Fade refraction cleanly to 0 right at the soft shoreline edge (< 0.35 m) so wet sand blends seamlessly!
    const refrStrength = mix(float(0.09), float(0.008), smoothstep(4.0, 160.0, camDistFrag))
      .mul(smoothstep(0.08, 0.55, terrainDepthApprox));
    const rawRefrUV = clamp(
      screenUV.add(vec2(tiltView.x.negate().mul(refrStrength), tiltView.z.negate().mul(refrStrength.mul(0.85)))),
      vec2(0.002, 0.002),
      vec2(0.998, 0.998),
    );

    // One look at the depth, turning down rock that stands above the water
    const sceneLinAtRaw = linearDepth(depthSoFar.sample(rawRefrUV));
    const rawDiff = sceneLinAtRaw.sub(waterLinear);
    const hitAboveWater = rawDiff.lessThan(0.0);
    const safeRefrUV = hitAboveWater.select(screenUV, rawRefrUV);

    const rawThicknessM = max(rawDiff, 0.0).mul(depthScaleMeters);
    const rayThicknessM = hitAboveWater.select(terrainDepthApprox, rawThicknessM);
    const refractedSceneColor = viewportSharedTexture(safeRefrUV).xyz;

    // Clamp effective optical depth strictly inside domain. A raised crest is that much more water to look through.
    const localDepth = terrainDepthApprox.add(clamp(vWaveCrest, 0.0, 2.5).mul(smoothstep(0.1, 0.8, terrainDepthApprox)));
    const effectiveOpticalDepth = mix(
      float(24.0),
      min(rayThicknessM, localDepth.mul(1.75).add(0.12)),
      insideDomainMask,
    );

    // --- 5. FOAM: coverage says how much foam there is, the lace texture says where. Thin coverage only keeps
    // the brightest strands of the lace, so fresh breakers are solid white and old foam opens into a net.
    const computeFoam = Fn(
      ([wPos, optDepth, fold, breaker, sOut]: [
        Node<'vec3'>,
        Node<'float'>,
        Node<'float'>,
        Node<'vec2'>,
        Node<'vec2'>,
      ]) => {
        const t = shoreTime;
        // Two rotated scales drifting apart; the crest slope drags them a little so foam rides the waves.
        const drag = slopeXZ.mul(0.35);
        const uvF1 = wPos.xz.add(drag).mul(0.083).add(vec2(t.mul(0.016), t.mul(-0.012)));
        const uvF2 = vec2(wPos.x.mul(0.21).sub(wPos.z.mul(0.15)), wPos.x.mul(0.15).add(wPos.z.mul(0.21))).add(
          vec2(t.mul(-0.024), t.mul(0.018)),
        );
        const [dx1, dy1, dx2, dy2] = [dFdx(uvF1).toVar(), dFdy(uvF1).toVar(), dFdx(uvF2).toVar(), dFdy(uvF2).toVar()];
        const patchy = valueNoise2D(wPos.xz.mul(0.055).add(vec2(t.mul(0.03), t.mul(-0.02))));

        // (1) Breakers and the foam they leave behind.
        // The last centimetres of water carry no solid foam.
        const surf = breaker.x
          .mul(mix(float(0.78), float(1.12), patchy))
          .mul(smoothstep(0.02, 0.22, terrainDepthApprox))
          .mul(insideDomainMask);

        // (2) Surge against rock: each arriving wave whitens the wall, then drains. Exposed faces only.
        const wDir = normalize(this.uWindDir);
        const facing = clamp(dot(sOut, wDir.negate()).mul(0.5).add(0.5), 0.0, 1.0);
        const exposure = shelter.mul(mix(float(0.35), float(1.0), facing));
        const surge = exp(breaker.y.mul(-0.55));
        const reach = mix(float(0.5), float(2.6), surge.mul(exposure)).mul(mix(float(0.6), float(1.25), patchy));
        const wall = max(
          smoothstep(reach, reach.mul(0.15), optDepth).mul(steepShoreRock),
          smoothstep(mix(float(0.95), float(0.25), surge.mul(exposure).mul(patchy.add(0.4))), 1.0, shoreField.w).mul(0.85),
        )
          .mul(mix(float(0.2), float(0.95), surge))
          .mul(mix(float(0.25), float(1.0), exposure))
          .mul(insideDomainMask);

        // (3) Whitecaps where the spectrum itself folds over.
        const caps = smoothstep(0.32, -0.06, fold).mul(smoothstep(4.0, 9.0, terrainDepthApprox)).mul(0.6);

        // (4) Optional wind streaks (off by default).
        const langmuir = float(0.0).toVar();
        If(this.uLangmuirEnabled.greaterThan(0.5), () => {
          const alongW = dot(wPos.xz, wDir);
          const acrossW = dot(wPos.xz, vec2(wDir.y.negate(), wDir.x));
          const warp = valueNoise2D(vec2(alongW.mul(0.014), acrossW.mul(0.028))).sub(0.5).mul(18.0);
          const band = pow(smoothstep(0.68, 0.98, sin(acrossW.mul(0.11).add(warp)).mul(0.5).add(0.5)), 4.0);
          langmuir.assign(band.mul(smoothstep(5.0, 14.0, terrainDepthApprox)).mul(0.3));
        });

        // (5) The lip of foam along the water's edge on sand.
        const rim = smoothstep(0.015, 0.06, terrainDepthApprox)
          .mul(smoothstep(0.26, 0.09, terrainDepthApprox))
          .mul(float(1.0).sub(steepShoreRock))
          .mul(mix(float(0.35), float(0.85), patchy))
          .mul(mix(float(0.4), float(1.0), shelter))
          .mul(insideDomainMask);

        const coverage = clamp(max(max(max(surf, rim), wall), max(caps, langmuir)).mul(this.uFoamIntensity), 0.0, 0.93).toVar();
        const dryCut = smoothstep(0.72, 0.14, terrainHApprox);
        const shade = float(1.0).toVar();
        const solid = float(0.0).toVar();
        // Most of the sea has none.
        If(coverage.greaterThan(0.0004), () => {
          const f1 = pictureWhere(this.foamTex, uvF1, dx1, dy1); // R = lace, G = froth, B = bubbles
          const f2 = pictureWhere(this.foamTex, uvF2, dx2, dy2);
          // Remapped to ranks (roughly even 0-1 distributions, measured on the texture): keeping the top 40% of a
          // pattern then really covers 40% of the water.
          const lace = pow(clamp(f1.x.mul(0.55).add(f2.x.mul(0.5)).div(0.42), 0.0, 1.0), 0.32);
          const froth = smoothstep(0.05, 0.47, f1.y.mul(0.55).add(f2.y.mul(0.45)));
          const bubbles = smoothstep(0.0, 0.5, f1.z.mul(0.5).add(f2.z.mul(0.5)));
          const web = smoothstep(0.12, 0.88, f1.w.mul(0.62).add(f2.w.mul(0.38)));

          // Fresh foam is froth, old foam is lace.
          const fresh = smoothstep(0.45, 0.9, coverage);
          const pattern = mix(web.mul(0.8).add(lace.mul(0.2)), froth.mul(0.5).add(bubbles.mul(0.3)).add(web.mul(0.2)), fresh);
          const edge = float(1.0).sub(coverage);
          // Old foam thins out: softer edges, more water showing through, not white confetti.
          const mask = smoothstep(edge.sub(0.06), edge.add(mix(float(0.42), float(0.24), fresh)), pattern).mul(
            smoothstep(0.0, 0.1, coverage),
          );
          // Single bubbles, a few cm wide, only resolved close up (mipmaps average them out farther away).
          const fizz = pictureWhere(this.foamTex, uvF2.mul(4.3), dx2.mul(4.3), dy2.mul(4.3)).w;
          const opacity = mix(float(0.5), float(0.97), fresh).mul(mix(float(0.62), float(1.18), fizz));
          // Foam is a heap of bubbles, not paint: lit on the side facing the sun, darker behind, and the foot of the
          // roller sits in its own shadow.
          const toSun = uniforms.uSunDir.xz.mul(0.28);
          const uvS = uvF2.add(vec2(toSun.x.mul(0.21).sub(toSun.y.mul(0.15)), toSun.x.mul(0.15).add(toSun.y.mul(0.21))));
          const relief = clamp(f2.y.sub(pictureWhere(this.foamTex, uvS, dx2, dy2).y).mul(1.3).add(1.0), 0.6, 1.25);
          const foot = mix(float(1.0), smoothstep(-0.15, 0.55, breaker.y).mul(0.45).add(0.55), smoothstep(0.1, 0.4, surf));
          shade.assign(clamp(
            mix(float(0.66), float(1.0), froth.mul(0.55).add(bubbles.mul(0.45))).mul(relief).mul(foot),
            0.3,
            1.08,
          ));
          solid.assign(mask.mul(opacity));
        });
        // Air stirred into the water under and around the foam: a pale, milky glow.
        const aerated = smoothstep(0.02, 0.75, max(surf, wall)).mul(0.8);
        return vec3(clamp(solid.mul(dryCut), 0.0, 0.97), shade, aerated.mul(dryCut));
      },
    );

    const foam3 = computeFoam(positionWorld, effectiveOpticalDepth, surfaceFold, swellFoam, shoreOutDir).toVar();
    // A downpour whips up the skin of the sea: pale and dull, and full of white points where the drops burst.
    const whipped = Fn(() => {
      const white = float(0.0).toVar();
      If(uRain.greaterThan(0.02), () => {
        const away = length(positionWorld.sub(cameraPosition));
        const patches = valueNoise2D(positionWorld.xz.mul(0.045).add(uniforms.uTime.mul(0.11))).mul(0.7).add(0.65);
        white.assign(uRain.mul(uRain).mul(0.27).mul(patches).add(rainSplashes(positionWorld, away, uRain).mul(0.75)));
      });
      return white;
    })();
    const whippedToo = whipped.mul(foam3.x.oneMinus()).toVar();
    const foamMask = clamp(foam3.x.add(whippedToo), 0.0, 0.97).toVar();
    // It has none of the lace of foam.
    const foamShade = mix(foam3.y, float(0.9), whippedToo.div(max(foamMask, 0.0001)));

    // Cloud Shadows gliding over the ocean (1 cheap 2D lookup shared with terrain!)
    const cloudShadowWater = skyShader.computeCloudShadow(positionWorld);
    // Terrain occlusion of the water: how much sky it sees (caves, under arches, narrow inlets) and
    // whether the sun reaches it (cliff shadows). The light *inside* the water comes from those, so
    // shaded water loses its glow, caustics and backlit crests instead of looking evenly lit.
    // Per vertex (the water fragment stage is full of textures); the water mesh is dense near the camera.
    const seaSkyVis = varying(seaSkyVisibilityAt(positionWorld));
    const seaSunVis = varying(seaSunVisibilityAt(positionWorld));
    const seaSunLight = seaSunVis.mul(cloudShadowWater);

    // Caustics: crests act as lenses. The FFT already knows where the surface converges (fold < 1), so the light
    // web on the seabed moves with the waves above it. Mipmaps make it fade out with distance.
    const focus = clamp(float(1.0).sub(surfaceFold), -0.6, 1.4);
    const causticsMask = min(exp(focus.mul(5.0)), 5.0)
      .sub(1.35) // about its mean: lenses move light around, they don't add any
      .mul(smoothstep(0.05, 0.5, effectiveOpticalDepth))
      .mul(smoothstep(6.0, 1.0, effectiveOpticalDepth))
      .mul(smoothstep(0.04, 0.36, uniforms.uSunDir.y))
      .mul(seaSunLight)
      .mul(0.3);

    // --- 6. PLANAR REFLECTOR UV PERTURBATION ---
    // A tilt of the surface turns the reflected ray by twice that angle. In the mirrored image that means up the
    // picture when the wave leans to the viewer, sideways when it leans sideways. Vertical smear wins at low
    // angles, which is what stretches reflections of cliffs into streaks.
    const reflDistort = mix(float(0.34), float(0.2), smoothstep(10.0, 260.0, camDistFrag));
    const tiltedReflUV = clamp(
      screenUV.flipX().add(vec2(reflTilt.x.negate().mul(reflDistort.mul(0.55)), reflTilt.z.mul(reflDistort))),
      vec2(-0.9, -0.9),
      vec2(1.9, 1.9),
    );
    // Rays leaving the mirrored picture fold back into it: more of the same cliff, not a patch of open sky.
    const foldUV = (uv: Node<'vec2'>): Node<'vec2'> => vec2(1.0, 1.0).sub(vec2(1.0, 1.0).sub(uv.abs()).abs());
    const perturbedReflUV = foldUV(tiltedReflUV);
    planarReflection.uvNode = perturbedReflUV;
    // Seen from above, each ripple sends the eye to another piece of sky: a cloud becomes a pale stretch of sea, not a
    // picture of itself. Even a dead calm is that rippled. At low angles all of that spread goes up and down (`smear`).
    const facingWater = clamp(viewDirW.y.negate(), 0.0, 1.0);
    /** As a share of the height of the mirrored picture. */
    const scatter = sqrt(slopeVariance.add(0.0045)).mul(facingWater).mul((cameraProjectionMatrix as unknown as Rows).element(1).element(1));
    const scatterPx = scatter.mul(float((textureSize(planarReflection as unknown as TextureNode) as unknown as Node<'uvec2'>).y));
    planarReflection.levelNode = max(
      clamp(sqrt(slopeVariance.add(0.002)).mul(9.0), 0.5, 2.2),
      log2(max(scatterPx, 1.0)).mul(smoothstep(0.05, 0.22, facingWater)),
    );

    // --- 7. WATER BODY. What isn't reflected enters the water: some is absorbed (red first), some scattered back
    // green-blue, and in the shallows some returns from the seabed.
    const absorb = vec3(0.5, 0.2, 0.25); // 1/m, coastal Atlantic: plankton takes some blue
    // Light crosses the water twice: down from the sun, then along the view ray.
    const pathM = effectiveOpticalDepth.add(min(terrainDepthApprox, 24.0).mul(0.75));
    const beerTrans = exp(pathM.negate().mul(absorb));
    // Banks and channels: the edge between shallow and deep water is patchy, never a clean contour.
    const banks = valueNoise2D(positionWorld.xz.mul(0.021).add(7.3))
      .mul(0.65)
      .add(valueNoise2D(positionWorld.xz.mul(0.064)).mul(0.35))
      .sub(0.5);
    const seabedVisible = smoothstep(9.0, 2.4, terrainDepthApprox.add(banks.mul(5.0))).mul(insideDomainMask);
    const refractedUnderWater = refractedSceneColor
      .mul(float(1.0).add(causticsMask))
      .mul(beerTrans)
      .mul(seabedVisible);

    // Reflectance of the water body itself: petrol blue offshore, greener over shallow sand.
    const deepBody = vec3(0.007, 0.03, 0.04);
    const coastBody = vec3(0.018, 0.043, 0.04);
    // Surf keeps sand in suspension: beige-green water where waves break.
    const siltBody = vec3(0.07, 0.078, 0.056);
    const milkBody = vec3(0.17, 0.23, 0.22);
    const silt = smoothstep(2.6, 0.5, terrainDepthApprox.add(banks.mul(1.6)))
      .mul(float(1.0).sub(steepShoreRock))
      .mul(coastField.y)
      .mul(insideDomainMask)
      .mul(0.7);
    const clearBody = mix(
      deepBody,
      coastBody,
      smoothstep(10.0, 0.8, terrainDepthApprox.add(banks.mul(4.0))).mul(insideDomainMask),
    );
    const turbid = clamp(silt.mul(0.6).add(foam3.z.mul(0.75)), 0.0, 0.9);
    // Light spreads under the surface: water in a cliff's shade still receives some from the sunlit sea around it.
    // Raised crests are seen through less water and more bubbles, troughs look darker.
    const spread = mix(float(1.0), mix(float(3.4), float(1.0), smoothstep(0.0, 0.1, seaSunVis)), insideDomainMask).mul(
      clamp(float(1.0).sub(surfaceFold), -0.5, 0.8).mul(0.7).add(1.0),
    );
    const bodyAlbedo = mix(mix(clearBody, siltBody, silt), milkBody, foam3.z.mul(0.6)).mul(spread).mul(
      vec3(1.0, 1.0, 1.0).sub(beerTrans.mul(seabedVisible).mul(float(1.0).sub(turbid))),
    );

    // Mean Fresnel of a rough sea (Bruneton 2010): facets facing the viewer lower it near the horizon. This is
    // what a hand-made cap was imitating, but it depends on the actual waves.
    const nDotV = clamp(dot(waterNormal, viewDirW.negate()), 0.0, 1.0);
    const sigma = sqrt(slopeVariance.add(0.002));
    const fresnel = float(0.02).add(
      float(0.98)
        .mul(pow(float(1.0).sub(nDotV), exp(sigma.mul(-2.69)).mul(5.0)))
        .div(float(1.0).add(pow(sigma, 1.5).mul(22.7))),
    );

    const waterEmissiveFn = Fn(
      ([wPos, vDir, nWorld, crestH, foam]: [
        Node<'vec3'>,
        Node<'vec3'>,
        Node<'vec3'>,
        Node<'float'>,
        Node<'float'>,
      ]) => {
        const reflDir = reflect(vDir, nWorld);
        // Rough water mirrors higher sky on average than a flat mirror would.
        const safeReflDir = normalize(vec3(reflDir.x, max(reflDir.y, 0.015).add(sigma.mul(0.5)), reflDir.z));
        // Sky fallback where the planar view has nothing: a cave roof hides most of that sky.
        const skyRefl = skyShader
          .computeSkyRadiance(safeReflDir, false, false)
          .mul(mix(float(0.12), float(1.0), seaSkyVis));

        const planarValid = smoothstep(2600.0, 700.0, camDistFrag).mul(this.uPlanarReflEnabled);
        // Cap the reflected sun disc: the lit specular already draws the glitter, and it knows about shadows.
        // Waves too small to see smear the image, mostly up and down: three taps along that smear.
        const smear = vec2(0.0, max(clamp(sigma.mul(0.42), 0.015, 0.11), min(scatter.mul(1.5), 0.2)));
        const tap = (uv: Node<'vec2'>) =>
          min((planarReflection.sample(foldUV(uv)) as unknown as Node<'vec4'>).xyz, vec3(3.5));
        const planarCapped = min(planarReflection.xyz, vec3(3.5))
          .mul(0.42)
          .add(tap(tiltedReflUV.add(smear)).mul(0.29))
          .add(tap(tiltedReflUV.sub(smear)).mul(0.29));
        // On a rippled sea some facets always look over the top of the cliff, at open sky.
        const overTop = clamp(sigma.mul(0.9), 0.05, 0.24);
        const mirrored = mix(skyRefl, planarCapped, planarValid.mul(float(1.0).sub(overTop)));

        // Backlit crests glow green: sunlight entering the back of a thin wave and leaving towards the viewer.
        const sunFlat = normalize(vec3(uniforms.uSunDir.x, 0.12, uniforms.uSunDir.z));
        const against = pow(clamp(dot(vDir, sunFlat), 0.0, 1.0), 3.0);
        const thin = smoothstep(0.4, 1.3, crestH);
        const facingUs = clamp(float(0.35).sub(dot(nWorld.xz, vDir.xz)), 0.0, 1.0);
        const sss = vec3(0.01, 0.062, 0.045)
          .mul(this.uSunIrradiance)
          .mul(thin)
          .mul(facingUs)
          .mul(against.mul(0.9).add(0.1))
          .mul(seaSunLight);

        const under = refractedUnderWater.mul(float(1.0).sub(turbid)).add(sss);
        return mix(under, mirrored, fresnel).mul(float(1.0).sub(foam));
      },
    );

    // --- 8. ROUGHNESS from the unresolved slopes: GGX alpha² = total slope variance (alpha = roughness²).
    const alpha2 = slopeVariance.add(0.0012);
    const waterRoughness = mix(clamp(sqrt(sqrt(alpha2)), 0.09, 0.6), float(0.85), foamMask);

    // Soft shoreline fade (opticalDepth < 0.25 m) merges cleanly into terrain swash run-up (ZERO clipping!)
    const waterOpacityFn = Fn(([optDepth, foam]: [Node<'float'>, Node<'float'>]) => {
      const maskedPuddleCut = smoothstep(1.25, 0.75, terrainHApprox);
      const softShoreFade = mix(float(1.0), smoothstep(0.0, 0.25, optDepth), insideDomainMask);
      return clamp(max(softShoreFade, foam.mul(0.95)).mul(maskedPuddleCut), 0.0, 1.0);
    });

    // The emissive term already holds the planar + sky reflection. Without an explicit empty environment the
    // material would add scene.environment on top and mirror the sky twice (envMapIntensity doesn't affect it).
    material.envNode = vec3(0.0);
    // Lit by the scene lights like any surface, so the water body follows sun, clouds, shadows and night.
    material.colorNode = mix(bodyAlbedo.mul(float(1.0).sub(fresnel)), mix(vec3(0.98, 0.86, 0.72), vec3(0.9, 0.88, 0.84), seaSunVis).mul(foamShade), foamMask);
    material.roughnessNode = waterRoughness;
    material.normalNode = transformNormalToView(waterNormal);
    // Water in shade still glows a little: light enters farther out and scatters sideways below the surface.
    material.aoNode = mix(float(0.4), float(1.0), sqrt(clamp(seaSkyVis, 0.0, 1.0)));
    // Under a closed sky foam is lit by all of it, like whatever is white on land; by the sun it hardly shows.
    const greyLight = Fn(() => {
      const sky = this.skyLight ? this.skyLight() : vec3(0.0);
      return sky.mul(skyShader.clouds.overcast).mul(clamp(seaSkyVis, 0.0, 1.0)).mul(foamMask).mul(foamShade).mul(0.85);
    })() as unknown as Node<'vec3'>;
    material.emissiveNode = waterEmissiveFn(positionWorld, viewDirW, waterNormal, vWaveCrest, foamMask).add(greyLight);
    material.opacityNode = waterOpacityFn(effectiveOpticalDepth, foamMask);
    const waterCloudShadowFn = Fn(([shadow]: [Node<'vec3'>]) => shadow.mul(cloudShadowWater));
    material.receivedShadowNode = waterCloudShadowFn as unknown as typeof material.receivedShadowNode;

    this.mesh = this.sea.mesh;
    this.mesh.material = material;
    this.mesh.name = 'HorizonWater';
    this.mesh.position.y = 0;
    this.mesh.add(planarReflection.target);
    this.mesh.receiveShadow = true;
    this.mesh.castShadow = false;
    this.mesh.renderOrder = 2;
  }

  /** Heights of the ground the sea lies on, for the waves that reach the coast; null if they are not known. */
  public setGround(heights: Float32Array | null): void {
    this.sea.setGround(heights);
    if (heights) this.coastalWaves.setHeights(heights);
  }

  /** The ground around the square (see `shallows.ts`), or null where there is none. */
  public setAround(heights: Float32Array | null): void {
    setAround(heights);
    this.coastalWaves.setAround(heights);
  }

  /** Pixels the scene is drawn with for each one on screen, side by side. */
  public setShare(share: number): void {
    this.planarReflection.reflector.resolutionScale = MIRROR * share;
  }

  /** Objects on this camera layer are left out of the water's planar reflection (small rocks, etc.). */
  public excludeLayerFromReflection(camera: Camera, layer: number): void {
    this.planarReflection.reflector.getVirtualCamera(camera).layers.disable(layer);
  }

  /**
   * Lights the water with these lights only. The shadowless fill light that opens up cliff shadows must stay out:
   * on a glossy surface it glints like a second, blue sun.
   */
  public setLights(sceneLights: Light[]): void {
    (this.mesh.material as MeshStandardNodeMaterial).lightsNode = lights(sceneLights);
  }

  public update(
    renderer: WebGPURenderer,
    timeSec: number,
    windSpeedNorm: number,
    waterSettings: WaterSettingsState,
    sun: DirectionalLight,
    camera: Camera,
  ): void {
    this.sea.follow(camera.position);
    this.uSunIrradiance.value.copy(sun.color).multiplyScalar(sun.intensity);
    this.coastalWaves.update(waterSettings.windAngleDeg, performance.now());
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
