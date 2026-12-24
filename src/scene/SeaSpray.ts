import {
  Color,
  type DirectionalLight,
  type HemisphereLight,
  InstancedBufferAttribute,
  NormalBlending,
  Sprite,
  TextureLoader,
} from 'three';
import {
  abs,
  atan,
  cameraPosition,
  cameraFar,
  cameraNear,
  cameraViewMatrix,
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
  step,
  texture,
  uint,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
  viewportDepthTexture,
} from 'three/tsl';
import { SpriteNodeMaterial } from 'three/webgpu';
import type Node from 'three/src/nodes/core/Node.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import type { AtmosphereUniforms } from '../atmosphere/atmosphereParams.js';
import { type CoastField, SWELL_PERIOD, waveSize, waveSizeAt } from './CoastalWaves.js';
import type { HorizonWater } from './HorizonWater.js';

import { seaSunVisibilityAt, skyVisibilityAt } from '../lighting/skyVisibility.js';
import { LIGHT } from '../core/device.js';
const MAX_SITES = 260;
const MAX_PARTICLES = LIGHT ? 9000 : 24000;
/** Those of one rock: all there are room for, and not more than it takes to look like water. */
const perSite = (sites: number): number => Math.min(320, Math.floor(MAX_PARTICLES / Math.max(1, sites)));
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
  private readonly paramAttr: InstancedBufferAttribute; // windward 0-1, which jet, place along it, chance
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
  private readonly pictures = new TextureLoader().load(`${import.meta.env.BASE_URL}textures/spray.webp`);
  private coastVersion = -1;

  constructor(
    private readonly world: KarstSDFWorld,
    private readonly uniforms: AtmosphereUniforms,
    private readonly windDir: HorizonWater['uWindDir'],
    private readonly getNotchDepth: () => number,
    /** See `SkyEnvironmentIBL.skyLight`. */
    skyLight: Node<'vec3'>,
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
    const age = fract(clock).mul(SWELL_PERIOD);
    const hitChance = mix(float(0.22), float(0.7), windward).mul(min(this.uStrength, 1.3));
    const hit = luckNode(eventIdx, timing.y).lessThan(hitChance).select(float(1.0), float(0.0));
    const eventPower = mix(float(0.55), float(1.0), luckNode(eventIdx, timing.y.add(65536)))
      .mul(clamp(waveSize(site.xy, eventIdx).mul(0.75).add(0.4), 0.45, 1.25));

    // Four kinds of picture (see scripts/paint-spray-atlas.py), so that a burst reads as one body of water:
    //  sheet  - the wall of white water that goes up first, right off the rock
    //  finger - clumps strung along a few jets, the fast ones ahead: they draw out into ragged fingers
    //  fall   - streaks of drops on their way down
    //  mist   - what is left hanging, that the wind carries off
    const share = seed.toVar();
    const isSheet = step(share, 0.14);
    const isFinger = step(0.14, share).mul(step(share, 0.64));
    const isFall = step(0.64, share).mul(step(share, 0.87));
    const isMist = step(0.87, share);
    const pick = (sheet: number, finger: number, fall: number, mist: number): Node<'float'> =>
      isSheet.mul(sheet).add(isFinger.mul(finger)).add(isFall.mul(fall)).add(isMist.mul(mist));
    const any = (a: Node<'float'>, b: number): Node<'float'> => fract(sin(a.mul(12.9898).add(b)).mul(43758.5453));

    const power = mix(float(0.5), float(1.0), windward).mul(this.uStrength).mul(eventPower);
    // Metres it goes up, and the speed that takes: a wave stopped short by a wall shoots up far faster than it came.
    const height = min(pow(power, 1.6).mul(6.0).add(0.7), 32.0);
    const speed = pow(height.mul(19.6), 0.5);
    const flight = speed.div(4.9);

    // Each jet has its own place along the wall, lean and speed, new with every wave.
    const jet = floor(prm.y.mul(9.0)).add(eventIdx.mul(9.0).mod(911.0)).add(timing.y.mod(97.0).mul(3.0));
    const ahead = prm.z; // 0 at the tip of its jet, 1 at the tail
    const slower = isFinger.mul(ahead.mul(-0.52)).add(isSheet.mul(ahead.mul(-0.5).sub(0.12))).add(isFall.mul(ahead.mul(-0.36))).add(isMist.mul(any(seed, 7.4).mul(-0.72).sub(0.2))).add(1.0);
    const vUp = speed.mul(any(jet, 1.7).mul(0.42).add(0.58)).mul(slower);
    const spread = power.mul(2.2).add(2.6);
    const vAlong = any(jet, 4.3).sub(0.5).mul(speed).mul(0.42).add(prm.w.sub(0.5).mul(speed).mul(0.1));
    const vOut = speed.mul(any(jet, 9.1).mul(0.16).add(0.05));
    const t = max(age.sub(ahead.mul(pick(0.12, 0.2, 0.3, 0.5))), 0.0);
    // Mist hangs: it stops short and drifts instead of falling.
    const drag = exp(t.mul(-1.6)).oneMinus().div(1.6);
    const reach = mix(t, drag, isMist);
    const rise = vUp.mul(reach).sub(t.mul(t).mul(pick(4.9, 4.9, 4.9, 0.12)));
    // Wind that runs into the wall turns up along it, and takes the spray over the edge.
    const wind = vec3(this.windDir.x, float(0.0), this.windDir.y);
    const into = max(dot(outward, wind).negate(), 0.0);
    const windU = wind.add(outward.mul(into)).add(vec3(0.0, 1.0, 0.0).mul(into.mul(0.55)));
    const blown = uniforms.uWindSpeed.mul(pick(0.35, 0.5, 1.0, 2.6)).mul(mix(t.mul(t).mul(0.8), t, isMist));
    const pos = origin
      .add(vec3(0.0, 1.0, 0.0).mul(rise.add(uniforms.uWindSpeed.mul(0.35))))
      .add(outward.mul(vOut.mul(reach).add(0.15)))
      .add(lateralDir.mul(any(jet, 7.7).sub(0.5).mul(spread).mul(1.7).add(vAlong.mul(reach)).add(prm.w.sub(0.5).mul(pick(1.5, 0.7, 2.6, 13.0)))))
      .add(windU.mul(blown));
    material.positionNode = pos;

    // It spreads as it flies. Never smaller than some 4 px: specks would shimmer; they grow and fade in proportion.
    const bulk = pow(height, 0.5);
    const rawSize = bulk.mul(mix(pick(0.62, 0.16, 0.42, 1.0), pick(1.15, 0.42, 0.8, 1.9), any(seed, 3.1))).mul(t.mul(pick(1.0, 0.85, 0.5, 0.45)).add(pick(0.55, 0.6, 0.9, 0.5)));
    const camDist = length(pos.sub(cameraPosition));
    const drawSize = max(rawSize, camDist.mul(0.0035));
    const thinner = rawSize.div(drawSize).pow(2.0);
    // Threads of water point where they fly.
    const flying = outward.mul(vOut).add(lateralDir.mul(vAlong)).add(vec3(0.0, 1.0, 0.0).mul(vUp.sub(t.mul(9.8)))).add(windU.mul(uniforms.uWindSpeed));
    const seen = cameraViewMatrix.mul(vec4(flying, 0.0)).xy;
    const heading = atan(seen.x.negate(), abs(seen.y).add(0.5));
    material.rotationNode = varying(heading.mul(isMist.oneMinus()).add(isMist.mul(any(seed, 5.3).mul(6.283))).add(any(seed, 8.8).sub(0.5).mul(isFinger).mul(0.9)));

    // --- picture: thin parts wear away first
    const tile = floor(any(seed, 2.2).mul(3.999));
    const column = mix(mix(tile, tile.mod(2.0), isFall), tile.mod(2.0).add(2.0), isMist);
    const row = isSheet.add(isFinger).mul(0.5);
    const at = varying(vec4(column, row, isMist, any(seed, 6.1)));
    const flip = step(0.5, at.w);
    const look = texture(this.pictures, vec2(mix(uv().x, uv().x.oneMinus(), flip).mul(0.98).add(0.01).add(at.x).div(4.0), uv().y.mul(0.49).add(0.005).add(at.y)));
    const life = pick(0.62, 1.0, 1.08, 1.0).mul(mix(flight, float(3.2).add(flight.mul(0.45)), isMist));
    const old = varying(clamp(t.div(max(life, 0.3)), 0.0, 1.0));
    const worn = mix(float(-0.3), float(0.8), pow(old, 1.3));
    const water = look.x.mul(smoothstep(worn, worn.add(0.42), look.y));

    // Soft where it meets rock or sea instead of a hard straight cut.
    const sceneViewZ = perspectiveDepthToViewZ(viewportDepthTexture(), cameraNear, cameraFar);
    const soft = clamp(positionView.z.sub(sceneViewZ).div(varying(pick(0.7, 0.35, 0.5, 2.4))), 0.0, 1.0);

    // Drops turn back at the top: until then there is nothing falling.
    const begins = mix(smoothstep(0.0, 0.07, t), smoothstep(0.42, 0.62, t.div(flight)), isFall);
    const alive = hit.mul(step(0.001, t)).mul(step(t, life)).mul(smoothstep(-1.2, 0.2, pos.y));
    // A jet breaks into loose drops once it stops rising.
    const whole = float(1.0).sub(isFinger.mul(smoothstep(0.1, 0.45, t.mul(9.8).sub(vUp).div(speed))));
    const presence = varying(begins.mul(alive).mul(whole).mul(thinner).mul(pick(0.62, 0.5, 0.42, 0.2)).mul(mix(old.mul(-0.75).add(1.0), smoothstep(1.0, 0.35, old), isMist)));
    // Those that are not in the air now shrink to nothing: they cost no pixels.
    const shown = step(0.002, begins.mul(alive).mul(whole));
    material.scaleNode = vec2(drawSize.mul(pick(1.05, 0.95, 0.75, 1.3)), drawSize.mul(pick(1.0, 1.15, 1.5, 1.0))).mul(shown);
    const alpha = water.mul(presence).mul(soft);

    // As light as anything white beside it, under the sun and the whole sky, and more when looking towards the sun.
    const viewDir = normalize(pos.sub(cameraPosition));
    const forward = pow(max(dot(viewDir, uniforms.uSunDir), 0.0), 6.0).mul(0.7);
    // Sun part shadowed by the terrain (sea-level sun map), sky part by the sky visibility: spray in a
    // cliff's shade or inside a cave stays dim instead of glowing.
    const sunVis = seaSunVisibilityAt(pos);
    const skyVis = skyVisibilityAt(pos);
    const lit = varying(this.uSunLight.rgb.mul(sunVis).mul(float(1.0).add(forward)).add(this.uSkyLight.rgb.add(skyLight.mul(1.14)).mul(skyVis)).mul(vec3(1.04, 1.0, 0.95)));
    // White where light gets in from above, grey in the thick of it and at the foot.
    const depth = varying(any(seed, 4.7).mul(0.34).add(0.5).add(smoothstep(0.0, height.mul(0.6), rise).mul(0.22)));
    material.colorNode = lit.mul(mix(float(0.45), float(1.0), look.z)).mul(depth);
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
    // Albedo 0.88 over pi, and a third more because of what its own thickness takes away (`depth`).
    this.uSunLight.value.copy(sun.color).multiplyScalar(sun.intensity * 0.26);
    this.uSkyLight.value.copy(hemi.color).multiplyScalar((hemi.intensity * 1.14) / Math.PI);
    this.uStrength.value = Math.max(0.2, Math.min(2.4, waveHeight));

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
    const each = perSite(this.sites.length);
    this.sites.forEach((s, i) => {
      const cell = at(s.z) * coast.n + at(s.x);
      s.arrival = coast.arrival[cell];
      s.windward = this.facing[i] * (0.25 + 0.75 * Math.sqrt(coast.energy[cell]));
      for (let p = i * each; p < (i + 1) * each; p++) {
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
    const each = perSite(chosen.length);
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
      for (let k = 0; k < each; k++) {
        const r = (seedA: number) => fract1(Math.sin((p + 1) * seedA + s.x * 0.37 + s.z * 0.73) * 43758.5453);
        site[p * 4] = s.x;
        site[p * 4 + 1] = s.z;
        site[p * 4 + 2] = angle;
        site[p * 4 + 3] = (k + 0.5) / each;
        prm[p * 4] = windward;
        prm[p * 4 + 1] = r(7.7);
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
