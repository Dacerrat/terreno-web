import { shared } from '../core/shared.js';
import {
  ClampToEdgeWrapping,
  DataTexture,
  DataUtils,
  HalfFloatType,
  LinearFilter,
  type PixelFormat,
  RedFormat,
  RGBAFormat,
  Vector2,
} from 'three';
import {
  cameraPosition,
  clamp,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  If,
  max,
  min,
  mix,
  normalize,
  pow,
  sin,
  smoothstep,
  texture,
  varying,
  vec2,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { AROUND_CELL, AROUND_FROM, AROUND_HALF, AROUND_N } from '../sdf/shallows.js';
import { TERRAIN_GRID, TERRAIN_HALF_WORLD } from '../terrain/TerrainGPU.js';
import { uAround } from './aroundSea.js';

/**
 * Swell that knows the coastline.
 *
 * An FFT ocean assumes infinite, uniform depth: the same waves everywhere. Here the arrival time T(x,z) of the
 * swell is solved once over the real seabed (eikonal equation |grad T| = 1 / c(depth)). Crests are the lines of
 * equal T, so they slow down over shallows, bend until they run parallel to the beach and wrap around headlands.
 * A second pass marches the wave energy along the swell direction to find what is sheltered behind rock.
 *
 * Solving takes a few tens of ms on the CPU, only when the terrain or the wind direction changes. Per frame
 * it costs one small texture lookup, and water, sand and spray all read the same clock, so a crest that
 * breaks offshore is the one that later runs up the beach.
 */

const N = 256;
const G = 9.81;
export const SWELL_PERIOD = 7.5; // s
const OMEGA = (Math.PI * 2) / SWELL_PERIOD;
const DEEP_M = 22;
const FAR = 1e9;

/** Phase speed at a depth for the swell period (Eckart's approximation of the dispersion relation). */
function phaseSpeed(depth: number): number {
  const a = (OMEGA * OMEGA * Math.max(depth, 0.35)) / G;
  const k = (OMEGA * OMEGA) / G / Math.sqrt(Math.tanh(a));
  return OMEGA / k;
}
const DEEP_SPEED = phaseSpeed(DEEP_M);

/** A square of sea in N x N cells. */
interface Stretch {
  /** Metres from its middle to its sides. */
  half: number;
  cell: number;
  /** Where it is in the maps, from the left, in cells. */
  column: number;
  depth: Float32Array;
  time: Float32Array;
  energy: Float32Array;
}
const stretch = (half: number, column: number): Stretch => {
  const values = (): Float32Array => new Float32Array(N * N);
  return { half, cell: (half * 2) / (N - 1), column, depth: values(), time: values(), energy: values() };
};

/** Two maps side by side: the sea of the square, and a wider and coarser one around it. */
function makeMap(format: PixelFormat, channels: number): DataTexture {
  const data = new Uint16Array(N * 2 * N * channels);
  const t = new DataTexture(data, N * 2, N, format, HalfFloatType);
  t.minFilter = LinearFilter;
  t.magFilter = LinearFilter;
  t.wrapS = ClampToEdgeWrapping;
  t.wrapT = ClampToEdgeWrapping;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}
const field = makeMap(RGBAFormat, 4);
/** Terrain height (m), for coarse reflection tests. */
const landHeight = makeMap(RedFormat, 1);
/** Swell direction the current field was solved for. */
const uSwellDir = shared(new Vector2(1, 0));

const mapUV = (xz: Node<'vec2'>): Node<'vec2'> => {
  const within = (half: number, column: number): Node<'vec2'> => {
    const q = clamp(xz.add(half).div(half * 2), 0.0, 1.0).mul((N - 1) / N).add(0.5 / N);
    return vec2(q.x.add(column).div(2.0), q.y);
  };
  const outside = max(xz.x.abs(), xz.y.abs()).greaterThan(TERRAIN_HALF_WORLD).and(uAround.greaterThan(0.5));
  return outside.select(within(AROUND_HALF, 1), within(TERRAIN_HALF_WORLD, 0));
};

/** r = arrival time minus that of an undisturbed plane wave (s), g = energy 0-1, ba = grad T (s/m). */
export function sampleCoastalField(xz: Node<'vec2'>): Node<'vec4'> {
  return texture(field, mapUV(xz)).level(float(0.0)) as unknown as Node<'vec4'>;
}

/** Swell clock at a point, in periods: the integer part numbers the wave, the fraction is its phase. */
export function coastalClock(xz: Node<'vec2'>, f: Node<'vec4'>, uTime: Node<'float'>): Node<'float'> {
  // Real crests are never ruler-straight: they wander by a second or so along the front.
  const wander = sin(xz.x.mul(0.041).add(sin(xz.y.mul(0.033)).mul(1.9)))
    .add(sin(xz.y.mul(0.057).sub(sin(xz.x.mul(0.026)).mul(2.3))))
    .mul(0.42);
  const arrival = f.x.add(dot(xz, uSwellDir).div(DEEP_SPEED)).add(wander);
  return uTime.sub(arrival).div(SWELL_PERIOD).add(64.0);
}

const hash11 = (v: Node<'float'>): Node<'float'> => {
  const p = fract(v.mul(0.1031));
  const q = p.mul(p.add(33.33));
  return fract(q.mul(q.add(q)));
};

/** Metres of sea before the crest of a wave at a point, and its place in the wave where it topples. Twin of `waveShape`. */
export function breakingAt(depth: number, energy: number, wind: number, waveHeight: number): { height: number; front: number } {
  const ramp = (a: number, b: number, x: number): number => {
    const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
  const green = Math.min(1.7, Math.max(1, Math.pow(9 / Math.max(depth, 0.3), 0.25)));
  const height = (0.55 + wind) * waveHeight * (0.05 + 0.95 * Math.sqrt(energy)) * green * (1 - ramp(5.5, 15, depth));
  const steep = ramp(0.1, 0.62, height / Math.max(depth, 0.12));
  return { height, front: (0.5 - 0.21 * steep) * 0.6 };
}

/** Twin of `waveSize`. */
export function waveSizeAt(x: number, z: number, idx: number): number {
  const fr = (v: number): number => v - Math.floor(v);
  const p = fr((idx * 7.3 + 3.1) * 0.1031);
  const q = p * (p + 33.33);
  const along = Math.sin(x * 0.047 + idx * 2.4) * Math.sin(z * 0.039 - idx * 1.7);
  return Math.min(1.3, Math.max(0.12, 0.45 + 0.55 * fr(q * (q + q)) + along * 0.34));
}

/** Seconds by which crests wander from the straight line. Twin of `wander` in `coastalClock`. */
const wanderAt = (x: number, z: number): number =>
  0.42 * (Math.sin(x * 0.041 + Math.sin(z * 0.033) * 1.9) + Math.sin(z * 0.057 - Math.sin(x * 0.026) * 2.3));

/** The coast as the swell finds it, for what has to happen in step with the waves outside the shaders. */
export interface CoastField {
  /** Cells along each side, their size, and the position of the first (metres). */
  n: number;
  cell: number;
  start: number;
  depth: Float32Array;
  /** 0-1: open to the swell or sheltered. */
  energy: Float32Array;
  /** Seconds: wave `idx` is at phase `u` when the water clock reads `arrival + (idx + u - 64) * SWELL_PERIOD`. */
  arrival: Float32Array;
  /** Goes up with each solve. */
  version: number;
}

/** Height factor of wave number `idx` at a point: sets of bigger and smaller waves, uneven along the crest. */
export const waveSize = Fn(([xz, idx]: [Node<'vec2'>, Node<'float'>]) => {
  const along = sin(xz.x.mul(0.047).add(idx.mul(2.4))).mul(sin(xz.y.mul(0.039).sub(idx.mul(1.7))));
  return clamp(mix(float(0.45), float(1.0), hash11(idx.mul(7.3).add(3.1))).add(along.mul(0.34)), 0.12, 1.3);
});

/**
 * The shoaling wave at a point.
 * Returns two vec4 packed in a struct-like pair of calls: see `coastalWaveSurface` and `coastalWaveFoam`.
 */
function waveShape(xz: Node<'vec2'>, depth: Node<'float'>, f: Node<'vec4'>, wind: Node<'float'>, waveHeight: Node<'float'>) {
  const shelter = f.y;
  // Green's law: energy flux is conserved, so height grows as the depth shrinks.
  const green = clamp(pow(float(9.0).div(max(depth, 0.3)), float(0.25)), 1.0, 1.7);
  const offshore = float(0.55).add(wind.mul(1.0)).mul(waveHeight).mul(mix(float(0.05), float(1.0), pow(shelter, 0.5)));
  const raw = offshore.mul(green).mul(smoothstep(15.0, 5.5, depth));
  // Relative height decides everything: past ~0.6 of the depth the wave can't hold itself up and breaks.
  const rel = raw.div(max(depth, 0.12));
  const steep = smoothstep(0.1, 0.62, rel);
  // Not shorter than ~2 water-mesh triangles, or the front turns into a sawtooth.
  const crestAt = mix(float(0.5), float(0.29), steep);
  return { raw, rel, steep, crestAt, xz };
}

/** Along-crest noise for `coastalWaveFoam`: x = thickness of the roller, y = raggedness of its front. */
export const breakerNoise = (xz: Node<'vec2'>, clock: Node<'float'>, noise: (p: Node<'vec2'>) => Node<'float'>): Node<'vec2'> =>
  vec2(
    noise(xz.mul(0.075).add(floor(clock).mul(3.7))),
    noise(xz.mul(0.31)).mul(0.55).add(noise(xz.mul(1.1)).mul(0.45)),
  );

/** vec4(height, slope along x, slope along z, crest 0-1). */
export const coastalWaveSurface = Fn(
  ([xz, depth, f, clock, wind, waveHeight]: [
    Node<'vec2'>,
    Node<'float'>,
    Node<'vec4'>,
    Node<'float'>,
    Node<'float'>,
    Node<'float'>,
  ]) => {
    const s = waveShape(xz, depth, f, wind, waveHeight);
    const u = fract(clock);
    const rising = u.lessThan(s.crestAt);
    // The front face is short and steep, the back long and gentle.
    const x = clamp(rising.select(u.div(s.crestAt), float(1.0).sub(u).div(float(1.0).sub(s.crestAt))), 0.0, 1.0);
    const dxdu = rising.select(float(1.0).div(s.crestAt), float(-1.0).div(float(1.0).sub(s.crestAt)));
    const e = mix(float(1.15), float(2.5), s.steep);
    const base = max(float(0.5).sub(x.mul(Math.PI).cos().mul(0.5)), 1e-4);
    const p = pow(base, e);
    const dpdx = e.mul(pow(base, e.sub(1.0))).mul(x.mul(Math.PI).sin()).mul(Math.PI * 0.5);
    const size = waveSize(xz, floor(clock));
    const h = min(s.raw.mul(size), depth.mul(0.72));
    const dhdt = h.mul(dpdx).mul(dxdu).div(SWELL_PERIOD);
    return vec4(h.mul(p), dhdt.negate().mul(f.z), dhdt.negate().mul(f.w), p.mul(s.steep));
  },
);

/**
 * vec2(foam coverage left by the breakers 0-1, age of that foam in seconds).
 * `ragged` (0-1 noise) makes the front advance in tongues and the roller thick here, thin or missing there.
 */
export const coastalWaveFoam = Fn(
  ([xz, depth, f, clock0, wind, waveHeight, ragged]: [
    Node<'vec2'>,
    Node<'float'>,
    Node<'vec4'>,
    Node<'float'>,
    Node<'float'>,
    Node<'float'>,
    Node<'vec2'>,
  ]) => {
    const s = waveShape(xz, depth, f, wind, waveHeight);
    const clock = clock0.add(ragged.y.sub(0.5).mul(0.1));
    const u = fract(clock);
    // The roller spills down the upper front face; everything behind it is foam ageing since it passed.
    const front = s.crestAt.mul(0.6);
    const passed = u.greaterThan(front);
    const age = passed.select(u.sub(front), u.add(1.0).sub(front)).mul(SWELL_PERIOD);
    const idx = passed.select(floor(clock), floor(clock).sub(1.0));
    const breaking = smoothstep(0.26, 0.56, s.rel.mul(waveSize(xz, idx)));
    const life = mix(float(0.55), float(2.4), smoothstep(0.25, 0.75, ragged.x));
    const roller = smoothstep(life, life.mul(0.3), age).mul(smoothstep(0.0, 0.32, age));
    const trail = exp(age.mul(-0.27)).mul(mix(float(0.5), float(0.85), ragged.x)).mul(smoothstep(0.1, 0.6, age));
    return vec2(breaking.mul(max(roller, trail)), age);
  },
);

/**
 * vec2(swash phase in waves, run-up size) for sand, evaluated per vertex so it costs no fragment texture.
 * The integer part of the phase numbers the wave; the run-up starts when that wave's bore reaches the beach.
 */
export function swashClockVertex(posW: Node<'vec3'>, uTime: Node<'float'>): Node<'vec2'> {
  const f = sampleCoastalField(posW.xz);
  return varying(vec2(coastalClock(posW.xz, f, uTime).sub(0.1), f.y), 'vSwashClock') as unknown as Node<'vec2'>;
}

/**
 * 0-1: does the mirror image seen on flat wet sand here show land instead of sky? A few steps along the
 * reflected ray over the height map, per vertex and only near sea level. Without it a wet beach under a
 * cliff mirrors blue sky that is really behind the cliff.
 */
export function landInReflectionVertex(posW: Node<'vec3'>): Node<'float'> {
  const march = Fn(([p, cam]: [Node<'vec3'>, Node<'vec3'>]) => {
    const hit = float(0.0).toVar();
    If(p.y.lessThan(3.2).and(p.y.greaterThan(-1.0)), () => {
      const v = normalize(p.sub(cam));
      for (const d of [7, 15, 28, 48, 80, 130, 200]) {
        const h = texture(landHeight, mapUV(p.xz.add(v.xz.mul(d)))).level(float(0.0)).r;
        const rayY = p.y.add(v.y.abs().mul(d));
        hit.assign(max(hit, smoothstep(-0.5, 2.5 + d * 0.03, h.sub(rayY))));
      }
    });
    return hit;
  });
  return varying(march(posW, cameraPosition), 'vLandReflection') as unknown as Node<'float'>;
}

/** Value of a map at a point of the world, between its cells. */
function read({ half, cell }: Stretch, values: Float32Array, x: number, z: number): number {
  const u = Math.min(N - 1.001, Math.max(0, (x + half) / cell));
  const v = Math.min(N - 1.001, Math.max(0, (z + half) / cell));
  const [i, j] = [Math.floor(u), Math.floor(v)];
  const [fx, fz] = [u - i, v - j];
  const n = j * N + i;
  return (values[n] * (1 - fx) + values[n + 1] * fx) * (1 - fz) + (values[n + N] * (1 - fx) + values[n + N + 1] * fx) * fz;
}

/** Cells over which the map of the square turns into the wider one. */
const SEAM = 10;

/** Solves the arrival-time and energy fields for the current seabed. */
export class CoastalWaves {
  private heights: Float32Array | null = null;
  private around: Float32Array | null = null;
  private angleDeg = Number.NaN;
  private dirty = false;
  private dirtySince = 0;
  private readonly square = stretch(TERRAIN_HALF_WORLD, 0);
  private readonly wide = stretch(AROUND_HALF, 1);
  /** Direction that the wider map was solved for; NaN while it has to be done again. */
  private wideAngle = Number.NaN;
  private job: Generator<void, void> | null = null;
  /** Null until the first solve is done. */
  public coast: CoastField | null = null;
  /** Milliseconds of work in the last solve, spread over many frames (profiling). */
  public lastSolveMs = 0;

  /** New waterline heightmap (TERRAIN_GRID², metres). The solve waits for `update`. */
  setHeights(heights: Float32Array): void {
    this.heights = heights;
    this.dirty = true;
    this.dirtySince = performance.now();
  }

  /** The ground around the square (see `shallows.ts`), or null where there is none. */
  setAround(heights: Float32Array | null): void {
    if (heights === this.around) return;
    this.around = heights;
    this.wideAngle = Number.NaN;
    this.dirty = true;
    this.dirtySince = performance.now();
  }

  /**
   * Re-solves when the terrain changed or the wind turned. The first solve runs at once; later ones wait for a
   * short pause and then work ~2 ms per frame, so sculpting never hitches (the old field stays until the end).
   */
  update(windAngleDeg: number, now: number): void {
    if (!this.heights) return;
    const first = Number.isNaN(this.angleDeg);
    if (Math.abs(windAngleDeg - this.angleDeg) > 1.5) {
      if (!this.dirty) this.dirtySince = now;
      this.dirty = true;
    }
    if (this.dirty && (first || now - this.dirtySince >= 350)) {
      this.dirty = false;
      this.angleDeg = windAngleDeg;
      this.lastSolveMs = 0;
      this.job = this.solve(this.heights);
    }
    if (!this.job) return;
    const t0 = performance.now();
    let done = false;
    do {
      done = this.job.next().done === true;
    } while (!done && (first || performance.now() - t0 < 2));
    this.lastSolveMs += performance.now() - t0;
    if (done) this.job = null;
  }

  private *solve(heights: Float32Array): Generator<void, void> {
    const { square, wide, around } = this;
    const ratio = (TERRAIN_GRID - 1) / (N - 1);
    const inSquare = (x: number, z: number): number => {
      const at = (v: number): number => Math.min(TERRAIN_GRID - 1, Math.max(0, Math.round(((v + square.half) / square.cell) * ratio)));
      return heights[at(z) * TERRAIN_GRID + at(x)];
    };
    if (around && this.wideAngle !== this.angleDeg) {
      const at = (v: number): number => Math.min(AROUND_N - 1, Math.max(0, Math.round((v + AROUND_HALF) / AROUND_CELL)));
      yield* this.solveStretch(wide, null, (x, z) => (Math.max(Math.abs(x), Math.abs(z)) < AROUND_FROM + AROUND_CELL ? inSquare(x, z) : around[at(z) * AROUND_N + at(x)]));
      this.wideAngle = this.angleDeg;
    }
    const arrival = yield* this.solveStretch(square, around && wide, inSquare);
    landHeight.needsUpdate = true;
    field.needsUpdate = true;
    const rad = (this.angleDeg * Math.PI) / 180;
    uSwellDir.value.set(Math.cos(rad), Math.sin(rad));
    this.coast = {
      n: N,
      cell: square.cell,
      start: -square.half,
      depth: square.depth.slice(),
      energy: square.energy.slice(),
      arrival,
      version: (this.coast?.version ?? 0) + 1,
    };
  }

  /** Solves one map, with what comes in from the wider one if it lies in it. Returns `CoastField.arrival`. */
  private *solveStretch(s: Stretch, from: Stretch | null, height: (x: number, z: number) => number): Generator<void, Float32Array> {
    const rad = (this.angleDeg * Math.PI) / 180;
    const dx = Math.cos(rad);
    const dz = Math.sin(rad);
    const { depth, time, energy, cell, half } = s;
    const at = (i: number): number => i * cell - half;

    const land = landHeight.image.data as unknown as Uint16Array;
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const h = height(at(i), at(j));
        depth[j * N + i] = Math.min(DEEP_M, -h);
        land[j * N * 2 + s.column * N + i] = DataUtils.toHalfFloat(h);
      }
    }

    // 1. Arrival time over water. Swell enters through the sides facing it.
    const plane = (i: number, j: number) => (at(i) * dx + at(j) * dz) / DEEP_SPEED;
    const wet = (n: number) => depth[n] > 0.1;
    const slow = new Float32Array(N * N);
    const fixed = new Uint8Array(N * N);
    time.fill(FAR);
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const n = j * N + i;
        slow[n] = wet(n) ? cell / phaseSpeed(depth[n]) : 0;
        if (!wet(n)) continue;
        const inflow = (i === 0 && dx > 0) || (i === N - 1 && dx < 0) || (j === 0 && dz > 0) || (j === N - 1 && dz < 0);
        const rim = i === 0 || j === 0 || i === N - 1 || j === N - 1;
        if (from ? !rim : !inflow) continue;
        time[n] = from ? read(from, from.time, at(i), at(j)) : plane(i, j) + 1000;
        fixed[n] = 1;
      }
    }
    yield;
    yield* this.sweep(time, slow, fixed, 2);

    // 2. Land takes the clock of its nearest shore: the whole beach face runs up with the wave that hit it.
    this.nearestShore(s, time);
    yield;

    // 3. Energy: march with the swell from three nearby directions (a real sea is never one direction only).
    //    Land blocks it; the upwind average lets some leak sideways into the shadow, like diffraction.
    energy.fill(0);
    const pass = new Float32Array(N * N);
    const outside = (i: number, j: number): number => (from ? read(from, from.energy, at(i), at(j)) : 1);
    for (const off of [-0.45, 0, 0.45]) {
      const ex = Math.cos(rad + off);
      const ez = Math.sin(rad + off);
      const wx = Math.abs(ex) / (Math.abs(ex) + Math.abs(ez));
      for (let jj = 0; jj < N; jj++) {
        const j = ez >= 0 ? jj : N - 1 - jj;
        const pj = ez >= 0 ? j - 1 : j + 1;
        for (let ii = 0; ii < N; ii++) {
          const i = ex >= 0 ? ii : N - 1 - ii;
          const pi = ex >= 0 ? i - 1 : i + 1;
          const n = j * N + i;
          if (!wet(n)) {
            pass[n] = 0;
            continue;
          }
          const a = pi < 0 || pi >= N ? outside(i, j) : pass[j * N + pi];
          const b = pj < 0 || pj >= N ? outside(i, j) : pass[pj * N + i];
          // Open water slowly refills from the sides.
          pass[n] = Math.min(1, (a * wx + b * (1 - wx)) * 1.0 + 0.0011 * cell);
        }
      }
      for (let n = 0; n < N * N; n++) energy[n] += pass[n] / 3;
      yield;
    }
    this.blurWet(depth, energy);
    yield;
    this.nearestShore(s, energy);
    yield;

    // 4. Pack.
    const arrival = new Float32Array(N * N);
    const out = field.image.data as unknown as Uint16Array;
    const near = (i: number, j: number) => time[Math.max(0, Math.min(N - 1, j)) * N + Math.max(0, Math.min(N - 1, i))];
    for (let j = 0; j < N; j++) {
      for (let i = 0; i < N; i++) {
        const n = j * N + i;
        if (from) {
          // Its last cells agree with the wider map, or a line would show where one ends and the other begins.
          const k = Math.min(i, j, N - 1 - i, N - 1 - j) / SEAM;
          if (k < 1) {
            time[n] += (read(from, from.time, at(i), at(j)) - time[n]) * (1 - k);
            energy[n] += (read(from, from.energy, at(i), at(j)) - energy[n]) * (1 - k);
          }
        }
        const c = time[n] < FAR ? time[n] : plane(i, j) + 1000;
        const pick = (v: number) => (v < FAR ? v : c);
        let gx = (pick(near(i + 1, j)) - pick(near(i - 1, j))) / (2 * cell);
        let gz = (pick(near(i, j + 1)) - pick(near(i, j - 1))) / (2 * cell);
        const len = Math.hypot(gx, gz);
        const cap = 1 / phaseSpeed(Math.max(depth[n], 0.35));
        if (len > cap) {
          gx *= cap / len;
          gz *= cap / len;
        }
        const residual = Math.max(-400, Math.min(400, c - 1000 - plane(i, j)));
        arrival[n] = residual + plane(i, j) + wanderAt(at(i), at(j));
        const o = (j * N * 2 + s.column * N + i) * 4;
        out[o] = DataUtils.toHalfFloat(residual);
        out[o + 1] = DataUtils.toHalfFloat(energy[n]);
        out[o + 2] = DataUtils.toHalfFloat(gx);
        out[o + 3] = DataUtils.toHalfFloat(gz);
      }
      if (j % 32 === 31) yield;
    }
    return arrival;
  }

  /** Fast sweeping (Zhao 2005) of the eikonal equation; cells with `slow` 0 are walls. */
  private *sweep(t: Float32Array, slow: Float32Array, fixed: Uint8Array, rounds: number): Generator<void, void> {
    for (let r = 0; r < rounds * 4; r++) {
      const fx = r % 4 === 0 || r % 4 === 3;
      const fz = r % 4 < 2;
      for (let jj = 0; jj < N; jj++) {
        const j = fz ? jj : N - 1 - jj;
        for (let ii = 0; ii < N; ii++) {
          const i = fx ? ii : N - 1 - ii;
          const n = j * N + i;
          const f = slow[n];
          if (fixed[n] || f === 0) continue;
          const a = Math.min(i > 0 ? t[n - 1] : FAR, i < N - 1 ? t[n + 1] : FAR);
          const b = Math.min(j > 0 ? t[n - N] : FAR, j < N - 1 ? t[n + N] : FAR);
          if (a >= FAR && b >= FAR) continue;
          const d = a - b;
          const v = Math.abs(d) >= f ? Math.min(a, b) + f : (a + b + Math.sqrt(2 * f * f - d * d)) / 2;
          if (v < t[n]) t[n] = v;
        }
      }
      yield;
    }
  }

  /** One 3x3 box blur over water only. */
  private blurWet(depth: Float32Array, a: Float32Array): void {
    const src = a.slice();
    for (let j = 1; j < N - 1; j++) {
      for (let i = 1; i < N - 1; i++) {
        const n = j * N + i;
        if (depth[n] <= 0.1) continue;
        let sum = 0;
        let w = 0;
        for (let m = n - N; m <= n + N; m += N) {
          for (let k = m - 1; k <= m + 1; k++) {
            if (depth[k] > 0.1) {
              sum += src[k];
              w++;
            }
          }
        }
        a[n] = sum / w;
      }
    }
  }

  /** Copies to every land cell the value of the closest water cell (two chamfer passes). */
  private nearestShore({ depth, time }: Stretch, a: Float32Array): void {
    const dist = new Float32Array(N * N);
    for (let n = 0; n < N * N; n++) dist[n] = depth[n] > 0.1 && time[n] < FAR ? 0 : FAR;
    for (const s of [1, -1]) {
      for (let k = 0; k < N * N; k++) {
        const n = s > 0 ? k : N * N - 1 - k;
        if (dist[n] === 0) continue;
        const i = n % N;
        for (const [di, step] of [[-s, 1], [0, 1], [-s, 1.414], [s, 1.414]] as const) {
          if (i + di < 0 || i + di >= N) continue;
          // First entry is the neighbour on this row, the rest are on the row already visited.
          const m = step === 1 && di !== 0 ? n + di : n - s * N + di;
          if (m < 0 || m >= N * N || dist[m] + step >= dist[n]) continue;
          dist[n] = dist[m] + step;
          a[n] = a[m];
        }
      }
    }
  }
}
