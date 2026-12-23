import {
  Color,
  type DirectionalLight,
  type HemisphereLight,
  InstancedBufferAttribute,
  NormalBlending,
  Sprite,
} from 'three';
import {
  cameraPosition,
  cameraFar,
  cameraNear,
  clamp,
  dot,
  exp,
  float,
  floor,
  fract,
  instancedBufferAttribute,
  length,
  max,
  min,
  mix,
  normalize,
  perspectiveDepthToViewZ,
  positionView,
  pow,
  sin,
  smoothstep,
  uint,
  uniform,
  uv,
  vec2,
  vec3,
  viewportDepthTexture,
} from 'three/tsl';
import { SpriteNodeMaterial } from 'three/webgpu';
import type Node from 'three/src/nodes/core/Node.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import type { AtmosphereUniforms } from '../atmosphere/atmosphereParams.js';
import { type CoastField, SWELL_PERIOD, waveSize, waveSizeAt } from './CoastalWaves.js';
import type { HorizonWater } from './HorizonWater.js';

import { seaSunVisibilityAt, skyVisibilityAt } from '../lighting/skyVisibility.js';
const MAX_SITES = 260;
const PARTICLES_PER_SITE = 36;
const MAX_PARTICLES = MAX_SITES * PARTICLES_PER_SITE;
const SCAN_STEP = 2.5; // metres between coastline probes
const SCAN_CELLS_PER_FRAME = 3500;
const MIN_SITE_SPACING = 7.0;

/** A rock face where waves break into spray. */
export interface SpraySite {
  x: number;
  z: number;
  /** 0-1: how squarely the swell hits it, and how much of it arrives. */
  windward: number;
  /** Whole number under 65536 from which its luck follows. */
  chance: number;
  /** Seconds at which wave 64 gets there (see `CoastField`). */
  arrival: number;
}

/** Part of the wave that has gone by when its crest reaches the rock. */
const CREST = 0.33;

/** 0-1 from two whole numbers: integer sums, so that the shader and the CPU find the very same waves. */
function luck(a: number, b: number): number {
  let h = (Math.imul(a, 374761393) + Math.imul(b, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
const luckNode = (a: Node<'float'>, b: Node<'float'>): Node<'float'> => {
  const mixed = uint(a).mul(uint(374761393)).add(uint(b).mul(uint(668265263)));
  const h = mixed.bitXor(mixed.shiftRight(uint(13))).mul(uint(1274126177));
  return float(h.bitXor(h.shiftRight(uint(16)))).div(4294967296);
};

interface SprayCandidate {
  x: number;
  z: number;
  outX: number;
  outZ: number;
  score: number;
}

/**
 * Wave-impact spray ("salpicaduras") where swell hits steep rock: cliffs, sea stacks, arches.
 * Sites are found on the real SDF (sculpts and modifiers included), scanned a slice per frame;
 * each site bursts when the crest of a wave gets to it (`CoastalWaves`), and only some waves hit hard enough.
 * Particles are fully procedural on the GPU (ballistic arc from a per-instance seed): no simulation.
 */
export class SeaSpray {
  public readonly sprite: Sprite;

  private readonly siteAttr: InstancedBufferAttribute; // origin.x, origin.z, outward angle, seed
  private readonly paramAttr: InstancedBufferAttribute; // windward 0-1, lateral jitter, speed rand, size rand
  private readonly timingAttr: InstancedBufferAttribute; // per site: arrival of the waves, luck
  private readonly uSunLight = uniform(new Color(1, 1, 1));
  private readonly uSkyLight = uniform(new Color(1, 1, 1));
  private readonly uStrength = uniform(1.0);

  private scanRevision = -1;
  private pendingRevision = -1;
  private revisionSeenAt = 0;
  private scanCursor = -1;
  private candidates: SprayCandidate[] = [];
  /** Where it can happen now. */
  public sites: readonly SpraySite[] = [];
  private facing: number[] = [];
  private coastVersion = -1;

  constructor(
    private readonly world: KarstSDFWorld,
    private readonly uniforms: AtmosphereUniforms,
    private readonly windDir: HorizonWater['uWindDir'],
    private readonly getNotchDepth: () => number,
  ) {
    this.siteAttr = new InstancedBufferAttribute(new Float32Array(MAX_PARTICLES * 4), 4);
    this.paramAttr = new InstancedBufferAttribute(new Float32Array(MAX_PARTICLES * 4), 4);
    this.timingAttr = new InstancedBufferAttribute(new Float32Array(MAX_PARTICLES * 2), 2);

    const material = new SpriteNodeMaterial({ transparent: true, depthWrite: false });
    material.blending = NormalBlending;

    const site = instancedBufferAttribute(this.siteAttr, 'vec4') as unknown as Node<'vec4'>;
    const prm = instancedBufferAttribute(this.paramAttr, 'vec4') as unknown as Node<'vec4'>;
    const origin = vec3(site.x, float(0.5), site.y);
    const outward = vec3(site.z.cos(), float(0.0), site.z.sin());
    const lateralDir = vec3(outward.z.negate(), float(0.0), outward.x);
    const seed = site.w; // per particle, 0-1 across the site's particles
    const windward = prm.x;

    // --- When does a wave hit this rock? With the clock of the water, so that a front bursts along the cliff as it gets
    // there; only some waves break hard enough to throw spray. `blowAt` does the same sums on the CPU.
    const timing = instancedBufferAttribute(this.timingAttr, 'vec2') as unknown as Node<'vec2'>;
    const clock = uniforms.uTime.sub(timing.x).div(SWELL_PERIOD).add(64 - CREST);
    const eventIdx = floor(clock);
    const delay = seed.mul(0.35); // the burst unfolds over a third of a second
    const age = fract(clock).mul(SWELL_PERIOD).sub(delay);
    const hitChance = mix(float(0.22), float(0.7), windward).mul(min(this.uStrength, 1.3));
    const hit = luckNode(eventIdx, timing.y).lessThan(hitChance).select(float(1.0), float(0.0));
    const eventPower = mix(float(0.55), float(1.0), luckNode(eventIdx, timing.y.add(65536)))
      .mul(clamp(waveSize(site.xy, eventIdx).mul(0.75).add(0.4), 0.45, 1.25));

    // Three kinds of particle, so a burst reads as one plume from any distance:
    //  core    - dense white water thrown up the face, collapsing back (the part you see from afar)
    //  droplet - small flung drops, close-range detail
    //  mist    - faint veil left hanging and drifting downwind
    const kind = fract(seed.mul(13.7).add(prm.w.mul(0.31)));
    const isCore = kind.lessThan(0.42).select(float(1.0), float(0.0));
    const isMist = kind.greaterThan(0.78).select(float(1.0), float(0.0));
    const pick = (core: number, drop: number, mist: number) =>
      mix(mix(float(drop), float(core), isCore), float(mist), isMist);

    const life = mix(pick(1.3, 0.9, 2.4), pick(2.0, 1.6, 3.6), prm.w);
    const power = mix(float(0.5), float(1.0), windward).mul(this.uStrength).mul(eventPower);
    // Core rises up the wall as a column: little outward or lateral speed.
    const vUp = mix(pick(6.0, 3.5, 2.5), pick(12.0, 9.0, 5.0), prm.z).mul(power);
    const vOut = mix(float(0.3), pick(1.0, 2.6, 1.6), fract(seed.mul(7.13))).mul(power);
    const vLat = prm.y.mul(pick(0.5, 1.4, 1.0));
    const gravity = pick(5.5, 4.9, 0.8);
    const windU = vec3(this.windDir.x, float(0.0), this.windDir.y);
    const ageC = max(age, 0.0);

    const start = origin.add(outward.mul(0.15)).add(lateralDir.mul(prm.y.mul(pick(1.0, 1.6, 1.8))));
    const pos = start
      .add(outward.mul(vOut.mul(ageC)))
      .add(lateralDir.mul(vLat.mul(ageC)))
      .add(windU.mul(uniforms.uWindSpeed.mul(pick(0.8, 1.0, 2.2)).mul(ageC).mul(ageC)))
      .add(vec3(0.0, 1.0, 0.0).mul(vUp.mul(ageC).sub(ageC.mul(ageC).mul(gravity))));
    material.positionNode = pos;

    const grow = float(1.0).add(ageC.mul(pick(0.45, 0.2, 1.0)));
    const baseSize = mix(pick(0.6, 0.1, 1.4), pick(1.25, 0.26, 2.4), prm.w);
    // Never smaller than ~4 px: sub-pixel droplets shimmer as they move. Grow the quad instead and
    // lower its opacity by the area ratio, so the energy on screen stays the same.
    const rawSize = baseSize.mul(grow).mul(power.mul(0.4).add(0.7));
    const camDist = length(pos.sub(cameraPosition));
    const drawSize = max(rawSize, camDist.mul(0.0035));
    const coverage = rawSize.div(drawSize).pow(2.0);
    // Core jets and droplets are stretched along their (mostly vertical) motion: streaks, not cotton balls.
    material.scaleNode = vec2(drawSize.mul(pick(0.75, 0.5, 1.0)), drawSize.mul(pick(1.5, 1.9, 1.0)));
    const tilt = fract(seed.mul(3.7)).sub(0.5).mul(0.45);
    material.rotationNode = mix(tilt, seed.mul(6.283), isMist);

    // Soft broken puff: radial falloff × noise breakup (droplets grainier, mist smoother).
    const d = length(uv().sub(0.5)).mul(2.0);
    const breakup = valueNoise2D(uv().mul(pick(4.5, 9.0, 3.0)).add(vec2(seed.mul(37.0), seed.mul(11.0))));
    const breakup2 = valueNoise2D(uv().mul(15.0).add(vec2(seed.mul(5.0), seed.mul(29.0))));
    const falloff = exp(d.mul(d).mul(-3.0)).mul(smoothstep(1.0, 0.65, d));
    const puff = falloff.mul(smoothstep(0.22, 0.75, breakup.mul(0.7).add(breakup2.mul(0.3))));

    // Soft particles: fade where the quad meets rock or sand instead of a hard straight cut.
    const sceneViewZ = perspectiveDepthToViewZ(viewportDepthTexture(), cameraNear, cameraFar);
    const soft = clamp(positionView.z.sub(sceneViewZ).div(pick(0.8, 0.3, 1.6)), 0.0, 1.0);

    const fadeIn = smoothstep(0.0, 0.06, age);
    const fadeOut = smoothstep(life, life.mul(0.35), age);
    const alive = age.greaterThan(0.0).and(age.lessThan(life)).select(float(1.0), float(0.0));
    const alpha = puff
      .mul(fadeIn)
      .mul(fadeOut)
      .mul(alive)
      .mul(hit)
      .mul(soft)
      .mul(pick(0.42, 0.85, 0.07))
      .mul(power.add(0.35))
      .mul(coverage);

    // Lit like foam (CPU-computed sun+sky irradiance) plus forward scattering when looking toward the sun.
    const viewDir = normalize(pos.sub(cameraPosition));
    const forward = pow(max(dot(viewDir, uniforms.uSunDir), 0.0), 6.0).mul(0.7);
    // Sun part shadowed by the terrain (sea-level sun map), sky part by the sky visibility: spray in a
    // cliff's shade or inside a cave stays dim instead of glowing.
    const sunVis = seaSunVisibilityAt(pos);
    const skyVis = skyVisibilityAt(pos);
    const lit = this.uSunLight.rgb
      .mul(sunVis)
      .mul(float(1.0).add(forward))
      .add(this.uSkyLight.rgb.mul(skyVis))
      .mul(pick(1.0, 1.0, 0.9))
      .mul(vec3(1.04, 1.0, 0.95));
    material.colorNode = lit;
    material.opacityNode = clamp(alpha, 0.0, 1.0);
    material.fog = true;

    this.sprite = new Sprite(material);
    this.sprite.name = 'SeaSpray';
    this.sprite.count = 0;
    this.sprite.frustumCulled = false;
    this.sprite.renderOrder = 3;
  }

  /**
   * The first wave to reach a rock after `time` (seconds on the water clock): when, and how hard it hits (0-1.6), or 0 if
   * it slips by.
   */
  public blowAt(site: SpraySite, time: number): { at: number; power: number } {
    const strength = this.uStrength.value;
    const idx = Math.floor((time - site.arrival) / SWELL_PERIOD + 64 - CREST) + 1;
    const hits = luck(idx, site.chance) < (0.22 + 0.48 * site.windward) * Math.min(strength, 1.3);
    const size = Math.min(1.25, Math.max(0.45, waveSizeAt(site.x, site.z, idx) * 0.75 + 0.4));
    const power = (0.5 + 0.5 * site.windward) * strength * (0.55 + 0.45 * luck(idx, site.chance + 65536)) * size;
    return { at: site.arrival + (idx + CREST - 64) * SWELL_PERIOD, power: hits ? power : 0 };
  }

  /** Call every frame: keeps the site scan going and updates lighting. */
  update(sun: DirectionalLight, hemi: HemisphereLight, waveHeight: number, now: number, coast: CoastField | null): void {
    if (coast && coast.version !== this.coastVersion) this.takeCoast(coast);
    // Lighting: albedo ~0.85, sun term + sky term (same lights the foam sees).
    this.uSunLight.value.copy(sun.color).multiplyScalar(sun.intensity * 0.22);
    this.uSkyLight.value.copy(hemi.color).multiplyScalar(hemi.intensity * 2.2);
    this.uStrength.value = Math.max(0.2, Math.min(1.6, waveHeight));

    // Rescan after terrain edits settle (1.2 s), a slice per frame.
    const rev = this.world.revision;
    if (rev !== this.scanRevision && this.scanCursor < 0) {
      if (rev !== this.pendingRevision) {
        this.pendingRevision = rev;
        this.revisionSeenAt = now;
      }
      if (this.scanRevision < 0 || now - this.revisionSeenAt > 1200) {
        this.scanCursor = 0;
        this.candidates = [];
        this.scanRevision = rev;
      }
    }
    if (this.scanCursor >= 0) this.scanSlice();
  }

  /** When waves arrive at each site, and how much of them. */
  private takeCoast(coast: CoastField): void {
    this.coastVersion = coast.version;
    const prm = this.paramAttr.array as Float32Array;
    const timing = this.timingAttr.array as Float32Array;
    const at = (v: number): number => Math.min(coast.n - 1, Math.max(0, Math.round((v - coast.start) / coast.cell)));
    this.sites.forEach((s, i) => {
      const cell = at(s.z) * coast.n + at(s.x);
      s.arrival = coast.arrival[cell];
      s.windward = this.facing[i] * (0.25 + 0.75 * Math.sqrt(coast.energy[cell]));
      for (let p = i * PARTICLES_PER_SITE; p < (i + 1) * PARTICLES_PER_SITE; p++) {
        prm[p * 4] = s.windward;
        timing[p * 2] = s.arrival;
      }
    });
    this.paramAttr.needsUpdate = true;
    this.timingAttr.needsUpdate = true;
  }

  /** Finishes any pending scan synchronously (benchmark mode, first frame). */
  scanNow(): void {
    this.scanRevision = this.world.revision;
    this.scanCursor = 0;
    this.candidates = [];
    while (this.scanCursor >= 0) this.scanSlice();
  }

  private scanSlice(): void {
    const n = Math.floor((SDF_HALF_XZ * 2 - 8) / SCAN_STEP);
    const total = n * n;
    const notch = this.getNotchDepth();
    const wx = this.windDir.value.x;
    const wz = this.windDir.value.y;
    const end = Math.min(total, this.scanCursor + SCAN_CELLS_PER_FRAME);
    const dirs = 8;
    for (let i = this.scanCursor; i < end; i++) {
      const x = -SDF_HALF_XZ + 4 + (i % n) * SCAN_STEP;
      const z = -SDF_HALF_XZ + 4 + Math.floor(i / n) * SCAN_STEP;
      let ox = 0;
      let oz = 0;
      let open = 0;
      const { land } = this.world;
      if (land) {
        // Real cliffs enter the sea on a ramp: what counts is that the ground rises fast behind the waterline.
        const h = this.world.sampleBaseHeight2D(x, z);
        if (h < 0.2 || h > 3.5 || land.beach(x, z) > 0.3) continue;
        let top = 0;
        for (let k = 0; k < dirs; k++) {
          const a = (k / dirs) * Math.PI * 2;
          const dx = Math.cos(a);
          const dz = Math.sin(a);
          top = Math.max(top, this.world.sampleBaseHeight2D(x + dx * 7, z + dz * 7));
          if (this.world.sampleBaseHeight2D(x + dx * 5, z + dz * 5) > -0.25) continue;
          ox += dx;
          oz += dz;
          open++;
        }
        if (top < h + 3) continue;
      } else {
        // Rock wall at the waterline: solid at 1.2 m and still solid at 3.5 m (not a gentle beach).
        if (this.world.evalMacroSDF(x, 1.2, z, notch) >= 0) continue;
        if (this.world.evalMacroSDF(x, 3.5, z, notch) >= 0) continue;
        for (let k = 0; k < dirs; k++) {
          const a = (k / dirs) * Math.PI * 2;
          const dx = Math.cos(a);
          const dz = Math.sin(a);
          const px = x + dx * 3.2;
          const pz = z + dz * 3.2;
          // Open sea (not an inland puddle) right next to the wall.
          if (this.world.sampleBaseHeight2D(px, pz) < -0.5 && this.world.evalMacroSDF(px, 0.4, pz, notch) > 0.4) {
            ox += dx;
            oz += dz;
            open++;
          }
        }
      }
      if (open === 0 || open > 6) continue; // >6: a tiny isolated pebble, not a wall
      const len = Math.hypot(ox, oz) || 1;
      ox /= len;
      oz /= len;
      // Windward when waves travel into the wall (wind blows against the outward normal).
      const windward = Math.max(0, Math.min(1, (-(ox * wx + oz * wz)) * 0.5 + 0.5));
      const jitter = fract1(Math.sin(x * 12.9898 + z * 78.233) * 43758.5453);
      this.candidates.push({ x, z, outX: ox, outZ: oz, score: windward * 0.7 + jitter * 0.3 });
    }
    this.scanCursor = end >= total ? -1 : end;
    if (this.scanCursor < 0) this.commitSites();
  }

  private commitSites(): void {
    const sorted = this.candidates.sort((a, b) => b.score - a.score);
    const chosen: SprayCandidate[] = [];
    const minSq = MIN_SITE_SPACING * MIN_SITE_SPACING;
    for (const c of sorted) {
      if (chosen.length >= MAX_SITES) break;
      let ok = true;
      for (const s of chosen) {
        const dx = s.x - c.x;
        const dz = s.z - c.z;
        if (dx * dx + dz * dz < minSq) {
          ok = false;
          break;
        }
      }
      if (ok) chosen.push(c);
    }

    const site = this.siteAttr.array as Float32Array;
    const prm = this.paramAttr.array as Float32Array;
    const timing = this.timingAttr.array as Float32Array;
    let p = 0;
    const notch = this.getNotchDepth();
    const sites: SpraySite[] = [];
    const facing: number[] = [];
    for (const s of chosen) {
      // The probe cell is inside the rock: walk out along the outward normal to the real wall face, so the
      // burst starts at the waterline in front of the rock instead of buried in it.
      let off = 0;
      while (off < 6 && this.world.evalMacroSDF(s.x + s.outX * off, 1.0, s.z + s.outZ * off, notch) < 0) off += 0.25;
      s.x += s.outX * (off + 0.35);
      s.z += s.outZ * (off + 0.35);
      const angle = Math.atan2(s.outZ, s.outX);
      const siteRand = Math.floor(fract1(Math.sin(s.x * 0.917 + s.z * 1.731) * 43758.5453) * 65536);
      const windward = Math.max(0, Math.min(1, s.score / 0.7 - 0.2));
      facing.push(windward);
      sites.push({ x: s.x, z: s.z, windward, chance: siteRand, arrival: 0 });
      for (let k = 0; k < PARTICLES_PER_SITE; k++) {
        const r = (seedA: number) => fract1(Math.sin((p + 1) * seedA + s.x * 0.37 + s.z * 0.73) * 43758.5453);
        site[p * 4] = s.x;
        site[p * 4 + 1] = s.z;
        site[p * 4 + 2] = angle;
        site[p * 4 + 3] = k / PARTICLES_PER_SITE + r(3.1) * 0.05;
        prm[p * 4] = windward;
        prm[p * 4 + 1] = r(7.7) * 2 - 1;
        prm[p * 4 + 2] = r(11.3);
        prm[p * 4 + 3] = r(17.9);
        timing[p * 2 + 1] = siteRand;
        p++;
      }
    }
    this.siteAttr.needsUpdate = true;
    this.paramAttr.needsUpdate = true;
    this.timingAttr.needsUpdate = true;
    this.sprite.count = p;
    this.sites = sites;
    this.facing = facing;
    this.coastVersion = -1;
  }
}

function fract1(v: number): number {
  return v - Math.floor(v);
}
