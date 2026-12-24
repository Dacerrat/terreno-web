import { shared } from '../core/shared.js';
import {
  ClampToEdgeWrapping,
  Color,
  Data3DTexture,
  DataTexture,
  type DirectionalLight,
  LinearFilter,
  RedFormat,
  UnsignedByteType,
  type Vector3,
} from 'three';
import { clamp, float, max, mix, smoothstep, texture, texture3D, varying, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';

/**
 * Large-scale sky visibility ("how much sky does this point see?") and a sea-level sun shadow, both
 * traced through the terrain's signed distance field, the way distance-field AO works in game engines:
 * a few cone traces per point give soft visibility of the whole sky hemisphere.
 *
 * Screen-space AO only reaches a few metres and only sees what is on screen; this catches a cave roof
 * 15 m overhead, the inside of an arch, a gully between cliffs. Baked on the CPU in small slices per
 * frame (no hitch), re-baked after terrain edits, uploaded as small textures every material can read.
 */

const CELL = 3.0; // metres per voxel
const NX = 256; // 768 m / 3 m
const NZ = 256;
const NY = 36; // -6 m .. 102 m
const Y_MIN = -6.0;
const HALF = SDF_HALF_XZ;
const OPEN = 40.0; // distance returned outside the baked box (open sky / open sea)

const SUN_N = 384; // sea-level sun shadow map, 2 m per texel
const SUN_CELL = (HALF * 2) / SUN_N;
const SEA_SAMPLE_Y = 0.6;

const FRAME_BUDGET_MS = 4.0;

// Cosine-weighted sky directions: zenith + a high ring + a low ring (staggered 45°).
const SKY_DIRS: { d: [number, number, number]; w: number }[] = (() => {
  const dirs: { d: [number, number, number]; w: number }[] = [{ d: [0, 1, 0], w: 0.2 }];
  const ring = (elevDeg: number, az0: number, w: number) => {
    const e = (elevDeg * Math.PI) / 180;
    for (let i = 0; i < 4; i++) {
      const a = az0 + (i * Math.PI) / 2;
      dirs.push({ d: [Math.cos(e) * Math.cos(a), Math.sin(e), Math.cos(e) * Math.sin(a)], w });
    }
  };
  ring(58, 0, 0.1);
  ring(22, Math.PI / 4, 0.1);
  return dirs;
})();

function makeVolume(): Data3DTexture {
  const tex = new Data3DTexture(new Uint8Array(NX * NY * NZ).fill(255), NX, NY, NZ);
  tex.format = RedFormat;
  tex.type = UnsignedByteType;
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.wrapR = ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

function makeSeaSun(): DataTexture {
  const tex = new DataTexture(new Uint8Array(SUN_N * SUN_N).fill(255), SUN_N, SUN_N, RedFormat, UnsignedByteType);
  tex.minFilter = LinearFilter;
  tex.magFilter = LinearFilter;
  tex.wrapS = ClampToEdgeWrapping;
  tex.wrapT = ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

const skyVolume = makeVolume();
const seaSunTex = makeSeaSun();

/** Warm light bounced off sunlit rock and sand into enclosed spaces (radiance per unit albedo). */
export const uBounceLight = shared(new Color(0, 0, 0));
/** 0 → 1 fade after the first bake, so the effect eases in instead of popping. */
const uSkyVisBlend = shared(0.0);

/** 1 inside the map, 0 out of it: there nothing is known, and the last value of its edge would go on in stripes. */
const known = (posW: Node<'vec3'>): Node<'float'> => smoothstep(HALF - 2.0, HALF - 46.0, max(posW.x.abs(), posW.z.abs()));

/** Sky visibility 0-1 at a world point, read a little out along the normal (into the open air). */
export function skyVisibilityAt(posW: Node<'vec3'>, normalW?: Node<'vec3'>): Node<'float'> {
  const p = normalW ? posW.add(normalW.mul(1.6)) : posW;
  const uvw = vec3(
    p.x.add(HALF).div(NX * CELL),
    p.y.sub(Y_MIN).div(NY * CELL),
    p.z.add(HALF).div(NZ * CELL),
  );
  const v = texture3D(skyVolume, uvw, float(0)).r;
  return mix(float(1.0), v, uSkyVisBlend.mul(known(p)));
}

/**
 * Same, evaluated per vertex. Heavily textured materials (terrain, rocks, water) are at WebGPU's
 * 16-textures-per-fragment-stage limit; the vertex stage has room, and the 3 m grid is coarser than
 * the meshes anyway.
 */
export function skyVisibilityVertex(posW: Node<'vec3'>, normalW?: Node<'vec3'>): Node<'float'> {
  return varying(skyVisibilityAt(posW, normalW));
}

/** Sky visibility just above the sea surface. */
export function seaSkyVisibilityAt(posW: Node<'vec3'>): Node<'float'> {
  return skyVisibilityAt(vec3(posW.x, float(SEA_SAMPLE_Y), posW.z));
}

/** Soft sun visibility (0 = in the shadow of a cliff / inside a cave) at sea level. */
export function seaSunVisibilityAt(posW: Node<'vec3'>): Node<'float'> {
  const uv = vec2(posW.x.add(HALF).div(HALF * 2), posW.z.add(HALF).div(HALF * 2));
  return mix(float(1.0), clamp(texture(seaSunTex, uv).r, 0.0, 1.0), uSkyVisBlend.mul(known(posW)));
}

type Phase = 'idle' | 'sdf' | 'sky' | 'finish';

export class SkyVisibilityBaker {
  private readonly sdf = new Float32Array(NX * NY * NZ);
  private readonly visWork = new Float32Array(NX * NY * NZ);
  private readonly sunWork = new Uint8Array(SUN_N * SUN_N);

  private phase: Phase = 'idle';
  private cursor = 0;
  private bakedRevision = -1;
  private pendingRevision = -1;
  private revisionSeenAt = 0;
  private sdfReady = false;

  private sunCursor = -1;
  private readonly sunBaked = { x: 0, y: -2, z: 0 };
  private readonly sunJob = { x: 0, y: 1, z: 0 };
  private firstUploadAt = -1;

  constructor(
    private readonly world: KarstSDFWorld,
    private readonly getNotchDepth: () => number,
  ) {}

  /** Per frame: advance whatever bake is pending within a small time budget. */
  update(now: number, sunDir: Vector3, sun: DirectionalLight): void {
    // Bounce: sunlit ground (albedo ~0.3) re-radiating into shade, warm-tinted by sand and limestone.
    const elev = Math.max(0, sunDir.y);
    const k = sun.intensity * Math.sqrt(elev) * 0.05;
    uBounceLight.value.setRGB(sun.color.r * k * 1.0, sun.color.g * k * 0.86, sun.color.b * k * 0.68);

    if (this.firstUploadAt >= 0) {
      uSkyVisBlend.value = Math.min(1, (now - this.firstUploadAt) / 1200);
    }

    const rev = this.world.revision;
    if (rev !== this.bakedRevision && this.phase === 'idle') {
      if (rev !== this.pendingRevision) {
        this.pendingRevision = rev;
        this.revisionSeenAt = now;
      }
      if (this.bakedRevision < 0 || now - this.revisionSeenAt > 1200) this.startSky(rev);
    }

    const deadline = performance.now() + FRAME_BUDGET_MS;
    if (this.phase !== 'idle') {
      this.stepSky(deadline);
      return;
    }
    if (!this.sdfReady) return;
    if (this.sunCursor < 0) {
      const dot = sunDir.x * this.sunBaked.x + sunDir.y * this.sunBaked.y + sunDir.z * this.sunBaked.z;
      if (dot < 0.99997) {
        // > ~0.45° of sun movement: re-trace the sea-level shadow.
        this.sunJob.x = sunDir.x;
        this.sunJob.y = sunDir.y;
        this.sunJob.z = sunDir.z;
        this.sunCursor = 0;
      }
    }
    if (this.sunCursor >= 0) this.stepSun(deadline);
  }

  /** Synchronous full bake (benchmark captures, first frame). */
  bakeNow(sunDir: Vector3): void {
    this.startSky(this.world.revision);
    while (this.phase !== 'idle') this.stepSky(Number.POSITIVE_INFINITY);
    this.sunJob.x = sunDir.x;
    this.sunJob.y = sunDir.y;
    this.sunJob.z = sunDir.z;
    this.sunCursor = 0;
    this.stepSun(Number.POSITIVE_INFINITY);
    uSkyVisBlend.value = 1;
    this.firstUploadAt = -2;
  }

  private startSky(rev: number): void {
    this.bakedRevision = rev;
    this.phase = 'sdf';
    this.cursor = 0;
    this.sunCursor = -1;
  }

  private stepSky(deadline: number): void {
    const notch = this.getNotchDepth();
    while (this.phase !== 'idle' && performance.now() < deadline) {
      if (this.phase === 'sdf') {
        const z = this.cursor;
        const wz = -HALF + (z + 0.5) * CELL;
        for (let y = 0; y < NY; y++) {
          const wy = Y_MIN + (y + 0.5) * CELL;
          const row = z * NX * NY + y * NX;
          for (let x = 0; x < NX; x++) {
            this.sdf[row + x] = this.world.evalMacroSDF(-HALF + (x + 0.5) * CELL, wy, wz, notch);
          }
        }
        if (++this.cursor >= NZ) {
          this.phase = 'sky';
          this.cursor = 0;
        }
      } else if (this.phase === 'sky') {
        this.traceSkySlice(this.cursor);
        if (++this.cursor >= NZ) this.phase = 'finish';
      } else {
        this.finishSky();
        this.phase = 'idle';
        this.sdfReady = true;
        // Terrain changed: the sun shadow must follow.
        this.sunBaked.y = -2;
      }
    }
  }

  private sdfAt(x: number, y: number, z: number): number {
    const fx = (x + HALF) / CELL - 0.5;
    const fz = (z + HALF) / CELL - 0.5;
    if (fx < 0 || fz < 0 || fx > NX - 1 || fz > NZ - 1) return OPEN;
    let fy = (y - Y_MIN) / CELL - 0.5;
    if (fy > NY - 1) return OPEN;
    if (fy < 0) fy = 0;
    const x0 = Math.min(NX - 2, Math.floor(fx));
    const y0 = Math.min(NY - 2, Math.floor(fy));
    const z0 = Math.min(NZ - 2, Math.floor(fz));
    const tx = fx - x0;
    const ty = fy - y0;
    const tz = fz - z0;
    const s = this.sdf;
    const i = z0 * NX * NY + y0 * NX + x0;
    const P = NX * NY;
    const a = s[i] + (s[i + 1] - s[i]) * tx;
    const b = s[i + NX] + (s[i + NX + 1] - s[i + NX]) * tx;
    const c = s[i + P] + (s[i + P + 1] - s[i + P]) * tx;
    const d = s[i + P + NX] + (s[i + P + NX + 1] - s[i + P + NX]) * tx;
    const ab = a + (b - a) * ty;
    const cd = c + (d - c) * ty;
    return ab + (cd - ab) * tz;
  }

  /** Soft visibility along one ray: min over the march of (distance to rock / cone radius). */
  private traceRay(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, cone: number, maxT: number): number {
    let vis = 1.0;
    let t = 1.8;
    for (let step = 0; step < 24 && t < maxT; step++) {
      const d = this.sdfAt(ox + dx * t, oy + dy * t, oz + dz * t);
      if (d >= OPEN) break;
      const v = d / (t * cone);
      if (v < vis) {
        vis = v;
        if (vis <= 0.02) return 0;
      }
      t += Math.max(d * 0.9, 1.2);
    }
    return Math.max(0, Math.min(1, vis));
  }

  private traceSkySlice(z: number): void {
    const wz = -HALF + (z + 0.5) * CELL;
    for (let y = 0; y < NY; y++) {
      const wy = Y_MIN + (y + 0.5) * CELL;
      const row = z * NX * NY + y * NX;
      for (let x = 0; x < NX; x++) {
        const idx = row + x;
        const d0 = this.sdf[idx];
        if (d0 < -0.75) {
          this.visWork[idx] = -1; // solid: filled from its open neighbours afterwards
          continue;
        }
        if (d0 > 28) {
          this.visWork[idx] = 1; // far from any rock in every direction
          continue;
        }
        const wx = -HALF + (x + 0.5) * CELL;
        let vis = 0;
        for (const { d, w } of SKY_DIRS) {
          vis += w * this.traceRay(wx, wy, wz, d[0], d[1], d[2], 0.55, 90);
        }
        this.visWork[idx] = vis;
      }
    }
  }

  private finishSky(): void {
    const out = skyVolume.image.data as Uint8Array;
    const P = NX * NY;
    for (let z = 0; z < NZ; z++) {
      for (let y = 0; y < NY; y++) {
        for (let x = 0; x < NX; x++) {
          const i = z * P + y * NX + x;
          let v = this.visWork[i];
          if (v < 0) {
            // Dilate open-air values into rock so surface lookups don't blend toward "buried" black.
            let best = -1;
            if (x > 0) best = Math.max(best, this.visWork[i - 1]);
            if (x < NX - 1) best = Math.max(best, this.visWork[i + 1]);
            if (y > 0) best = Math.max(best, this.visWork[i - NX]);
            if (y < NY - 1) best = Math.max(best, this.visWork[i + NX]);
            if (z > 0) best = Math.max(best, this.visWork[i - P]);
            if (z < NZ - 1) best = Math.max(best, this.visWork[i + P]);
            v = best < 0 ? 0 : best;
          }
          out[i] = Math.round(Math.max(0, Math.min(1, v)) * 255);
        }
      }
    }
    skyVolume.needsUpdate = true;
    if (this.firstUploadAt === -1) this.firstUploadAt = performance.now();
  }

  private stepSun(deadline: number): void {
    const sx = this.sunJob.x;
    const sy = Math.max(this.sunJob.y, 0.01);
    const sz = this.sunJob.z;
    const len = Math.hypot(sx, sy, sz);
    while (this.sunCursor >= 0 && performance.now() < deadline) {
      const j = this.sunCursor;
      const wz = -HALF + (j + 0.5) * SUN_CELL;
      for (let i = 0; i < SUN_N; i++) {
        const wx = -HALF + (i + 0.5) * SUN_CELL;
        // Wider cone (k≈0.12): penumbra of a few metres, like a real cliff shadow on the sea.
        const v = this.traceRay(wx, SEA_SAMPLE_Y, wz, sx / len, sy / len, sz / len, 0.12, 260);
        this.sunWork[j * SUN_N + i] = Math.round(v * 255);
      }
      if (++this.sunCursor >= SUN_N) {
        (seaSunTex.image.data as Uint8Array).set(this.sunWork);
        seaSunTex.needsUpdate = true;
        this.sunBaked.x = this.sunJob.x;
        this.sunBaked.y = this.sunJob.y;
        this.sunBaked.z = this.sunJob.z;
        this.sunCursor = -1;
      }
    }
  }
}
