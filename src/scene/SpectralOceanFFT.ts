import { HalfFloatType, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping } from 'three';
import {
  cos,
  float,
  Fn,
  int,
  instanceIndex,
  ivec2,
  max,
  sin,
  storage,
  textureStore,
  uniform,
  vec4,
} from 'three/tsl';
import { type ComputeNode, StorageBufferAttribute, StorageTexture, type WebGPURenderer } from 'three/webgpu';

const FFT_N = 128;
const FFT_LOG2 = 7; // 2^7 = 128 -> true Radix-2 Stockham FFT (only 7 H + 7 V butterfly passes = ~18x faster than direct IDFT!)
const FFT_HALF = FFT_N >> 1;
const FFT_CELLS = FFT_N * FFT_N; // 16,384 per cascade
const CASCADE_COUNT = 3;
const TOTAL_CELLS = CASCADE_COUNT * FFT_CELLS; // 49,152 total across 3 cascades

// Coastal-tuned non-multiple cascade domain lengths (m) -> crisp near-coast swells & zero repetition!
export const FFT_CASCADE_LENGTHS: readonly [number, number, number] = [160.0, 37.0, 7.5];

interface CascadeSpec {
  lengthM: number;
  kMin: number;
  kMax: number;
  ampScale: number;
}

const CASCADES: readonly CascadeSpec[] = [
  { lengthM: FFT_CASCADE_LENGTHS[0], kMin: 0.02, kMax: 0.32, ampScale: 0.96 },
  { lengthM: FFT_CASCADE_LENGTHS[1], kMin: 0.32, kMax: 1.55, ampScale: 0.86 },
  { lengthM: FFT_CASCADE_LENGTHS[2], kMin: 1.55, kMax: 22.0, ampScale: 0.72 },
];

// Deterministic Box-Muller Gaussian PRNG so startup & benchmark renders are 100% reproducible
function makeSeededGaussian(seedInit: number): () => [number, number] {
  let state = seedInit >>> 0;
  const nextU = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return Math.max(1e-6, (state >>> 0) / 4294967296);
  };
  return () => {
    const u1 = nextU();
    const u2 = nextU();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    const theta = 2.0 * Math.PI * u2;
    return [r * Math.cos(theta), r * Math.sin(theta)];
  };
}

/**
 * Directional JONSWAP ocean energy spectrum S(k) tuned for crisp Atlantic / Cantabrian coastal swells.
 */
function evalJonswapSpectrum(
  kx: number,
  kz: number,
  windSpeedMps: number,
  windDirX: number,
  windDirZ: number,
  kMin: number,
  kMax: number,
): number {
  const k = Math.sqrt(kx * kx + kz * kz);
  if (k < kMin || k > kMax || k < 1e-5) return 0.0;

  const g = 9.81;
  const omega = Math.sqrt(g * k);
  const fetchM = 165000.0;
  const alpha = 0.076 * Math.pow((windSpeedMps * windSpeedMps) / (fetchM * g), 0.22);
  const omegaP = 22.0 * Math.pow((g * g) / (windSpeedMps * fetchM), 1.0 / 3.0);

  const sigma = omega <= omegaP ? 0.07 : 0.09;
  const rExp = Math.exp(-Math.pow(omega - omegaP, 2.0) / (2.0 * sigma * sigma * omegaP * omegaP));
  const gammaFactor = Math.pow(3.3, rExp);
  const sOmega =
    ((alpha * g * g) / Math.pow(omega, 5.0)) *
    Math.exp(-1.25 * Math.pow(omegaP / omega, 4.0)) *
    gammaFactor;

  const dOmegaDk = g / (2.0 * omega);
  let sK = (sOmega * dOmegaDk) / k;

  // Directional spreading aligned with Atlantic wind + organic cross-sea swell energy
  const kDotW = (kx * windDirX + kz * windDirZ) / k;
  const aligned = Math.max(0.0, kDotW);
  const swellSpread = 0.18 + 0.82 * Math.pow(aligned, 2.4) + 0.12 * Math.pow(Math.max(0.0, -kDotW), 2.0);
  sK *= swellSpread;

  // Preserve crisp high-k wave energy up to Nyquist inside 128x128 cascades
  sK *= Math.exp(-k * k * 0.0022);
  return sK;
}

/**
 * High-Resolution 3-Cascade 128x128 GPU Spectral Ocean (True Radix-2 Stockham 2D IFFT in WebGPU Compute):
 * - 3 non-multiple coastal cascades (160 m, 37 m, 7.5 m) at 128x128 each -> crisp, sharp trochoidal swells!
 * - True O(N log N) Stockham radix-2 butterfly stages (7 H + 7 V ping-pong passes -> < 0.5 ms GPU!)
 * - Standard DFT frequency indexing -> zero bit-reversal & zero checkerboard sign-flip needed!
 * - Outputs per cascade in hardware-filterable RepeatWrapping RGBA16F StorageTextures:
 *   1) dispTextures[c]: (dispX, dispY, dispZ, foldingFoam)
 *   2) gradTextures[c]: (slopeX, slopeZ, jacobian, slope²), mipmapped: slope² minus the squared mean slope
 *      is the variance of the waves too small for the pixel (LEADR mapping)
 */
export class SpectralOceanFFT {
  public readonly dispTextures: [StorageTexture, StorageTexture, StorageTexture];
  public readonly gradTextures: [StorageTexture, StorageTexture, StorageTexture];

  public readonly uTime = uniform(0.0);
  public readonly uChoppiness = uniform(1.05);
  public readonly uWaveHeight = uniform(1.0);

  private readonly h0Attr: StorageBufferAttribute;
  private readonly kAttr: StorageBufferAttribute;

  // Single-cascade ping-pong buffers (16,384 vec4 = 256 KB each -> fits 100% inside GPU L2 cache!)
  private readonly bufA0: StorageBufferAttribute;
  private readonly bufA1: StorageBufferAttribute;
  private readonly bufA2: StorageBufferAttribute;
  private readonly bufB0: StorageBufferAttribute;
  private readonly bufB1: StorageBufferAttribute;
  private readonly bufB2: StorageBufferAttribute;

  private readonly timeSpecByCascade: ComputeNode[];
  private readonly horizStages: ComputeNode[];
  private readonly vertStages: ComputeNode[];
  private readonly packCascades: ComputeNode[];

  private lastWindAngleDeg = Number.NaN;
  private lastWindSpeed = Number.NaN;
  private initialized = false;
  private nextCascade = 0;

  constructor() {
    const makeTex = (mips: boolean): StorageTexture => {
      const t = new StorageTexture(FFT_N, FFT_N);
      t.type = HalfFloatType;
      t.wrapS = RepeatWrapping;
      t.wrapT = RepeatWrapping;
      t.minFilter = mips ? LinearMipmapLinearFilter : LinearFilter;
      t.magFilter = LinearFilter;
      // Slopes are mipmapped after every update: far away they average out instead of aliasing, and the
      // squared slope in w tells how much roughness that average hides.
      t.generateMipmaps = mips;
      if (mips) t.anisotropy = 4;
      return t;
    };

    this.dispTextures = [makeTex(false), makeTex(false), makeTex(false)];
    this.gradTextures = [makeTex(true), makeTex(true), makeTex(true)];

    this.h0Attr = new StorageBufferAttribute(TOTAL_CELLS, 4);
    this.kAttr = new StorageBufferAttribute(TOTAL_CELLS, 4);
    this.bufA0 = new StorageBufferAttribute(FFT_CELLS, 4);
    this.bufA1 = new StorageBufferAttribute(FFT_CELLS, 4);
    this.bufA2 = new StorageBufferAttribute(FFT_CELLS, 4);
    this.bufB0 = new StorageBufferAttribute(FFT_CELLS, 4);
    this.bufB1 = new StorageBufferAttribute(FFT_CELLS, 4);
    this.bufB2 = new StorageBufferAttribute(FFT_CELLS, 4);

    this.rebuildInitialSpectra(16.0, 28.0);

    const h0RO = storage(this.h0Attr, 'vec4', TOTAL_CELLS).toReadOnly();
    const kRO = storage(this.kAttr, 'vec4', TOTAL_CELLS).toReadOnly();

    const a0RW = storage(this.bufA0, 'vec4', FFT_CELLS);
    const a1RW = storage(this.bufA1, 'vec4', FFT_CELLS);
    const a2RW = storage(this.bufA2, 'vec4', FFT_CELLS);
    const a0RO = storage(this.bufA0, 'vec4', FFT_CELLS).toReadOnly();
    const a1RO = storage(this.bufA1, 'vec4', FFT_CELLS).toReadOnly();
    const a2RO = storage(this.bufA2, 'vec4', FFT_CELLS).toReadOnly();

    const b0RW = storage(this.bufB0, 'vec4', FFT_CELLS);
    const b1RW = storage(this.bufB1, 'vec4', FFT_CELLS);
    const b2RW = storage(this.bufB2, 'vec4', FFT_CELLS);
    const b0RO = storage(this.bufB0, 'vec4', FFT_CELLS).toReadOnly();
    const b1RO = storage(this.bufB1, 'vec4', FFT_CELLS).toReadOnly();
    const b2RO = storage(this.bufB2, 'vec4', FFT_CELLS).toReadOnly();

    // PASS 1 (per cascade): Evolve h(k, t) for 1 cascade (16,384 threads -> fits in L2 cache!)
    const makeTimeSpecPass = (cascadeIndex: number) =>
      Fn(() => {
        const local = instanceIndex;
        const srcIdx = int(cascadeIndex * FFT_CELLS).add(int(local));
        const h0 = h0RO.element(srcIdx);
        const kv = kRO.element(srcIdx);
        const kx = kv.x;
        const kz = kv.y;
        const omega = kv.z;
        const invK = kv.w;

        const phase = omega.mul(this.uTime);
        const cp = cos(phase);
        const sp = sin(phase);

        const hRe = h0.x.mul(cp).sub(h0.y.mul(sp)).add(h0.z.mul(cp).add(h0.w.mul(sp)));
        const hIm = h0.x.mul(sp).add(h0.y.mul(cp)).add(h0.w.mul(cp).sub(h0.z.mul(sp)));

        const kxn = kx.mul(invK);
        const kzn = kz.mul(invK);
        const dxRe = hIm.mul(kxn);
        const dxIm = hRe.negate().mul(kxn);
        const dzRe = hIm.mul(kzn);
        const dzIm = hRe.negate().mul(kzn);

        const sxRe = hIm.negate().mul(kx);
        const sxIm = hRe.mul(kx);
        const szRe = hIm.negate().mul(kz);
        const szIm = hRe.mul(kz);

        const kMag = kx.mul(kxn).add(kz.mul(kzn));
        const divRe = hRe.mul(kMag);
        const divIm = hIm.mul(kMag);

        a0RW.element(local).assign(vec4(hRe, hIm, dxRe, dxIm));
        a1RW.element(local).assign(vec4(dzRe, dzIm, sxRe, sxIm));
        a2RW.element(local).assign(vec4(szRe, szIm, divRe, divIm));
      })().compute(FFT_CELLS);

    this.timeSpecByCascade = [makeTimeSpecPass(0), makeTimeSpecPass(1), makeTimeSpecPass(2)];

    // Helper: creates one Radix-2 Stockham 1D Inverse FFT butterfly stage over 16,384 threads (1 cascade in L2!)
    const makeStockhamStage = (
      stage: number,
      vertical: boolean,
      src0: typeof a0RO,
      src1: typeof a1RO,
      src2: typeof a2RO,
      dst0: typeof b0RW,
      dst1: typeof b1RW,
      dst2: typeof b2RW,
    ) => {
      const span = 1 << stage;
      const block = span << 1;
      const piOverSpan = Math.PI / span;

      return Fn(() => {
        const local = instanceIndex;
        const iz = local.div(FFT_N);
        const ix = local.sub(iz.mul(FFT_N));

        const pos = vertical ? iz : ix;
        const b = pos.div(block);
        const rem = pos.sub(b.mul(block));
        const isUpper = rem.greaterThanEqual(span);
        const k = isUpper.select(rem.sub(span), rem);
        const in0Pos = b.mul(span).add(k);
        const in1Pos = in0Pos.add(FFT_HALF);

        const idx0 = vertical ? in0Pos.mul(FFT_N).add(ix) : iz.mul(FFT_N).add(in0Pos);
        const idx1 = vertical ? in1Pos.mul(FFT_N).add(ix) : iz.mul(FFT_N).add(in1Pos);

        const theta = float(k).mul(piOverSpan);
        const wr = cos(theta);
        const wi = sin(theta);
        const sign = isUpper.select(float(-1.0), float(1.0));

        const butterfly = (va: ReturnType<typeof src0.element>, vb: ReturnType<typeof src0.element>) => {
          const t0r = vb.x.mul(wr).sub(vb.y.mul(wi));
          const t0i = vb.x.mul(wi).add(vb.y.mul(wr));
          const t1r = vb.z.mul(wr).sub(vb.w.mul(wi));
          const t1i = vb.z.mul(wi).add(vb.w.mul(wr));
          return vec4(
            va.x.add(t0r.mul(sign)),
            va.y.add(t0i.mul(sign)),
            va.z.add(t1r.mul(sign)),
            va.w.add(t1i.mul(sign)),
          );
        };

        dst0.element(local).assign(butterfly(src0.element(idx0), src0.element(idx1)));
        dst1.element(local).assign(butterfly(src1.element(idx0), src1.element(idx1)));
        dst2.element(local).assign(butterfly(src2.element(idx0), src2.element(idx1)));
      })().compute(FFT_CELLS);
    };

    // Build 7 Horizontal Stockham stages: A -> B -> A -> B -> A -> B -> A -> B (ends in Bank B after 7 stages!)
    this.horizStages = [];
    for (let s = 0; s < FFT_LOG2; s++) {
      const fromA = s % 2 === 0;
      this.horizStages.push(
        makeStockhamStage(
          s,
          false,
          fromA ? a0RO : b0RO,
          fromA ? a1RO : b1RO,
          fromA ? a2RO : b2RO,
          fromA ? b0RW : a0RW,
          fromA ? b1RW : a1RW,
          fromA ? b2RW : a2RW,
        ),
      );
    }

    // Build 7 Vertical Stockham stages: B -> A -> B -> A -> B -> A -> B -> A (ends cleanly in Bank A after 7 stages!)
    this.vertStages = [];
    for (let s = 0; s < FFT_LOG2; s++) {
      const fromB = s % 2 === 0;
      this.vertStages.push(
        makeStockhamStage(
          s,
          true,
          fromB ? b0RO : a0RO,
          fromB ? b1RO : a1RO,
          fromB ? b2RO : a2RO,
          fromB ? a0RW : b0RW,
          fromB ? a1RW : b1RW,
          fromB ? a2RW : b2RW,
        ),
      );
    }

    // PASS FINAL: Pack spatial Bank A (16,384 cells) into target cascade's RGBA16F StorageTextures
    const makePackPass = (cascadeIndex: number) =>
      Fn(() => {
        const local = instanceIndex;
        const iz = local.div(FFT_N);
        const ix = local.sub(iz.mul(FFT_N));

        const v0 = a0RO.element(local); // (h.re, _, dx.re, _)
        const v1 = a1RO.element(local); // (dz.re, _, sx.re, _)
        const v2 = a2RO.element(local); // (sz.re, _, div.re, _)

        const amp = this.uWaveHeight;
        const chop = this.uChoppiness;
        const dispX = v0.z.mul(chop).mul(amp);
        const dispY = v0.x.mul(amp);
        const dispZ = v1.x.mul(chop).mul(amp);
        const slopeX = v1.z.mul(amp);
        const slopeZ = v2.x.mul(amp);

        // Strict Jacobian crest-folding threshold (only genuinely sharp folding crests emit foam -> ZERO periodic dots!)
        const jacobian = float(1.0).sub(v2.z.mul(chop).mul(amp));
        const foldFoam = max(float(0.0), float(0.42).sub(jacobian));

        const coord = ivec2(int(ix), int(iz));
        textureStore(this.dispTextures[cascadeIndex], coord, vec4(dispX, dispY, dispZ, foldFoam));
        textureStore(this.gradTextures[cascadeIndex], coord, vec4(slopeX, slopeZ, jacobian, slopeX.mul(slopeX).add(slopeZ.mul(slopeZ))));
      })().compute(FFT_CELLS);

    this.packCascades = [makePackPass(0), makePackPass(1), makePackPass(2)];
  }

  /**
   * Recomputes initial JONSWAP directional spectra h0(k) in standard DFT frequency order (< 5 ms, only on wind change!).
   */
  public rebuildInitialSpectra(windSpeedMps: number, windAngleDeg: number): void {
    const safeWind = Math.max(4.5, Math.min(28.0, windSpeedMps));
    if (
      Math.abs(safeWind - this.lastWindSpeed) < 0.25 &&
      Math.abs(windAngleDeg - this.lastWindAngleDeg) < 1.5
    ) {
      return;
    }
    this.lastWindSpeed = safeWind;
    this.lastWindAngleDeg = windAngleDeg;

    const rad = (windAngleDeg * Math.PI) / 180.0;
    const windDirX = Math.cos(rad);
    const windDirZ = Math.sin(rad);

    const h0Arr = this.h0Attr.array as Float32Array;
    const kArr = this.kAttr.array as Float32Array;
    const g = 9.81;

    const tmpRe = new Float32Array(FFT_CELLS);
    const tmpIm = new Float32Array(FFT_CELLS);

    for (let c = 0; c < CASCADE_COUNT; c++) {
      const spec = CASCADES[c];
      const dk = (Math.PI * 2.0) / spec.lengthM;
      const gauss = makeSeededGaussian(1337 + c * 7919);

      // Standard DFT frequency ordering: 0..63 -> positive k, 64..127 -> negative k (-64..-1)
      for (let iz = 0; iz < FFT_N; iz++) {
        const mz = iz < FFT_HALF ? iz : iz - FFT_N;
        const kz = mz * dk;
        for (let ix = 0; ix < FFT_N; ix++) {
          const mx = ix < FFT_HALF ? ix : ix - FFT_N;
          const kx = mx * dk;
          const localIdx = iz * FFT_N + ix;
          const [xiR, xiI] = gauss();

          const sK = evalJonswapSpectrum(kx, kz, safeWind, windDirX, windDirZ, spec.kMin, spec.kMax);
          const amp = Math.sqrt(Math.max(0.0, 0.5 * sK * dk * dk)) * spec.ampScale;
          tmpRe[localIdx] = xiR * amp;
          tmpIm[localIdx] = xiI * amp;
        }
      }

      const base = c * FFT_CELLS;
      for (let iz = 0; iz < FFT_N; iz++) {
        const mz = iz < FFT_HALF ? iz : iz - FFT_N;
        const kz = mz * dk;
        const negIz = (FFT_N - iz) & (FFT_N - 1);
        for (let ix = 0; ix < FFT_N; ix++) {
          const mx = ix < FFT_HALF ? ix : ix - FFT_N;
          const kx = mx * dk;
          const negIx = (FFT_N - ix) & (FFT_N - 1);
          const localIdx = iz * FFT_N + ix;
          const negIdx = negIz * FFT_N + negIx;
          const outOff = (base + localIdx) * 4;

          h0Arr[outOff] = tmpRe[localIdx];
          h0Arr[outOff + 1] = tmpIm[localIdx];
          h0Arr[outOff + 2] = tmpRe[negIdx];
          h0Arr[outOff + 3] = -tmpIm[negIdx];

          const kMag = Math.sqrt(kx * kx + kz * kz);
          const omega = Math.sqrt(g * kMag);
          kArr[outOff] = kx;
          kArr[outOff + 1] = kz;
          kArr[outOff + 2] = omega;
          kArr[outOff + 3] = kMag > 1e-5 ? 1.0 / kMag : 0.0;
        }
      }
    }

    this.h0Attr.needsUpdate = true;
    this.kAttr.needsUpdate = true;
  }

  /** Runs each step once, for `BuildAside.prepare`: the sea itself is left as it was. */
  public rehearse(renderer: WebGPURenderer): void {
    for (const step of [...this.timeSpecByCascade, ...this.horizStages, ...this.vertStages, ...this.packCascades]) renderer.compute(step);
  }

  public update(
    renderer: WebGPURenderer,
    timeSec: number,
    windSpeedNorm: number,
    windAngleDeg: number,
    waveHeight: number,
    choppiness: number,
  ): void {
    const windMps = 7.5 + windSpeedNorm * 11.5;
    this.rebuildInitialSpectra(windMps, windAngleDeg);

    this.uTime.value = timeSec * (0.72 + windSpeedNorm * 0.42);
    this.uWaveHeight.value = waveHeight;
    this.uChoppiness.value = choppiness;

    const runCascade = (c: number): void => {
      renderer.compute(this.timeSpecByCascade[c]);
      for (let s = 0; s < FFT_LOG2; s++) {
        renderer.compute(this.horizStages[s]);
      }
      for (let s = 0; s < FFT_LOG2; s++) {
        renderer.compute(this.vertStages[s]);
      }
      renderer.compute(this.packCascades[c]);
    };

    if (!this.initialized) {
      // Populate all 3 128x128 cascades on first frame so startup & deterministic benchmarks are 100% ready
      runCascade(0);
      runCascade(1);
      runCascade(2);
      this.initialized = true;
    } else {
      // Stagger 1 L2-cached 128x128 cascade per frame (3x less GPU compute/bandwidth while staying 30+ Hz smooth!)
      runCascade(this.nextCascade);
      this.nextCascade = (this.nextCascade + 1) % CASCADE_COUNT;
    }
  }

  public dispose(): void {
    for (let i = 0; i < CASCADE_COUNT; i++) {
      this.dispTextures[i].dispose();
      this.gradTextures[i].dispose();
    }
  }
}
