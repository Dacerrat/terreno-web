import {
  BufferAttribute,
  Color,
  DataTexture,
  DataUtils,
  Group,
  HalfFloatType,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  LinearFilter,
  Mesh,
  type PerspectiveCamera,
  RedFormat,
  Vector2,
  Vector3,
} from 'three';
import { abs, attribute, cameraPosition, clamp, cross, dot, exp, float, fract, length, max, mix, mod, normalize, positionGeometry, sin, smoothstep, step, texture, uniform, uniformArray, varying, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import { gloomFor } from '../atmosphere/atmosphereParams.js';
import { uFlash, uRain, uRainTime } from '../atmosphere/storm.js';
import { LIGHT } from '../core/device.js';
import { KEEP_NORMALS } from '../render/PostFX.js';
import { moveRainVeil } from '../render/rainVeil.js';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';

/** Drops around the camera, in a box that goes with it. */
const DROPS = LIGHT ? 3600 : 13000;
const BOX = new Vector3(24, 15, 24);
/** Big drops fall faster: four speeds. */
const SPEEDS = [0.82, 0.94, 1.06, 1.2];
const FALL = 8.2; // m/s
/** Seconds that the eye, or the film, takes to see a picture: how long the streaks are. */
const SHUTTER = 0.026;

/** What stands over each square metre around the camera, looked at from above. */
const SIDE = 48;
const COLUMNS_PER_FRAME = LIGHT ? 90 : 200;

/** Drops that burst on the ground nearby. */
const SPLASHES = LIGHT ? 260 : 1500;
const SPLASH_LIFE = 0.24;
const SPLASH_REACH = 11;

function quads(count: number, across: number[], along: number[]): InstancedBufferGeometry {
  const g = new InstancedBufferGeometry();
  const p: number[] = [];
  for (const y of along) for (const x of across) p.push(x, y, 0);
  const index: number[] = [];
  for (let j = 0; j + 1 < along.length; j++) {
    for (let i = 0; i + 1 < across.length; i++) {
      const a = j * across.length + i;
      index.push(a, a + 1, a + across.length, a + 1, a + across.length + 1, a + across.length);
    }
  }
  g.setAttribute('position', new BufferAttribute(new Float32Array(p), 3));
  g.setIndex(index);
  g.instanceCount = count;
  return g;
}

/**
 * Rain up close. Each drop is drawn as the streak it leaves while the picture is being taken, leaning with the wind and
 * with the camera's own movement. A drop shows nearly the whole sky behind it, upside down: it is as bright as the sky,
 * whatever lies behind (Garg and Nayar, 2004). Further away the rain is drawn over the picture (`PostFX`) and in the air
 * (`skyShader`).
 */
export class Rain {
  public readonly group = new Group();
  /** 0-1: how much of what is around the camera lies under a roof. */
  public covered = 0;
  /** Velocity of the drops against the camera, m/s. */
  public readonly relative = new Vector3(0, -FALL, 0);

  /** How far drops of each speed have gone, but for whole boxes. */
  private readonly fallen = SPEEDS.map(() => new Vector3());
  private readonly shift = SPEEDS.map(() => new Vector3());
  private readonly uShift = uniformArray(this.shift, 'vec3');
  private readonly uCentre = uniform(new Vector3());
  private readonly uWind = uniform(new Vector3());
  private readonly uOwn = uniform(new Vector3());
  private readonly uPixel = uniform(0.001);
  private readonly uLight = uniform(new Color(0.3, 0.32, 0.35));
  private readonly drops: Mesh;
  private readonly splashes: Mesh;

  private readonly roofs = new Float32Array(SIDE * SIDE).fill(-50);
  private readonly heights = new Uint16Array(SIDE * SIDE).fill(DataUtils.toHalfFloat(-50));
  private readonly roofMap: DataTexture;
  private readonly uRoofAt = uniform(new Vector2());
  private readonly corner = new Vector2(1e9, 0);
  private readonly nextCorner = new Vector2();
  private cursor = -1;
  private revision = -1;
  private known = false;

  private readonly landed = new InstancedBufferAttribute(new Float32Array(SPLASHES * 4).fill(-1e3), 4);
  private readonly facing = new InstancedBufferAttribute(new Float32Array(SPLASHES * 4), 4);
  private nextSplash = 0;
  private owed = 0;

  private readonly lastEye = new Vector3(1e9, 0, 0);
  private readonly own = new Vector3();
  private readonly ahead = new Vector3();

  constructor(private readonly world: KarstSDFWorld) {
    this.roofMap = new DataTexture(this.heights, SIDE, SIDE, RedFormat, HalfFloatType);
    this.roofMap.minFilter = this.roofMap.magFilter = LinearFilter;
    this.roofMap.needsUpdate = true;
    this.drops = this.makeDrops();
    this.splashes = this.makeSplashes();
    this.group.add(this.drops, this.splashes);
    // Not in the reflection of the sea: nobody could tell.
    for (const m of [this.drops, this.splashes]) m.layers.set(ROCK_DETAIL_LAYER);
    this.group.visible = false;
  }

  /** Height of whatever is over a point (or the ground, in the open). */
  private roofAt(xz: Node<'vec2'>): Node<'float'> {
    const at = xz.sub(this.uRoofAt).div(SIDE);
    const inside = step(abs(at.x.sub(0.5)), 0.48).mul(step(abs(at.y.sub(0.5)), 0.48));
    return mix(float(-50.0), texture(this.roofMap, at).level(float(0.0)).r, inside);
  }

  private makeDrops(): Mesh {
    const g = quads(DROPS, [-1, 1], [0, 1]);
    const seeds = new Float32Array(DROPS * 4);
    for (let i = 0; i < DROPS; i++) {
      seeds.set([Math.random(), Math.random(), Math.random(), i % SPEEDS.length], i * 4);
    }
    g.setAttribute('aSeed', new InstancedBufferAttribute(seeds, 4));
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false });
    const seed = attribute('aSeed', 'vec4') as unknown as Node<'vec4'>;
    const box = vec3(BOX.x, BOX.y, BOX.z);
    const shift = this.uShift.element(seed.w.toInt()) as unknown as Node<'vec3'>;
    const at = mod(seed.xyz.mul(box).add(shift), box).sub(box.mul(0.5)).add(this.uCentre);
    const pace = seed.w.mul(0.127).add(0.82);
    const flight = this.uWind.sub(vec3(0.0, FALL, 0.0)).mul(pace).sub(this.uOwn);
    const streak = flight.mul(SHUTTER);
    const toEye = cameraPosition.sub(at);
    const d = max(length(toEye), 0.05);
    const side = normalize(cross(streak, toEye));
    // Drops of 1.5 to 4 mm. Those thinner than a pixel are drawn a pixel wide and fainter.
    const own = fract(seed.x.mul(57.31).add(seed.z.mul(23.7)));
    const wide = own.mul(own).mul(0.0024).add(0.0016);
    const drawn = max(wide, d.mul(this.uPixel).mul(1.15));
    const p = positionGeometry;
    m.positionNode = at.add(streak.mul(p.y.sub(0.5))).add(side.mul(p.x.mul(drawn)));

    const open = smoothstep(-0.2, 0.25, at.y.sub(this.roofAt(at.xz)));
    const edge = at.sub(this.uCentre).div(box.mul(0.5));
    const far = smoothstep(1.0, 0.72, max(abs(edge.x), abs(edge.z)));
    const close = smoothstep(0.35, 1.3, d);
    const strength = varying(open.mul(far).mul(close).mul(wide.div(drawn)).mul(step(fract(seed.y.mul(91.7)), uRain.mul(0.9).add(0.1))));
    const glint = varying(vec2(own, d));
    // Brighter in the middle, and beating along its length as the drop wobbles.
    const across = p.x.mul(p.x).oneMinus();
    const ends = smoothstep(0.0, 0.18, p.y).mul(smoothstep(1.0, 0.7, p.y));
    const wobble = sin(p.y.mul(17.0).add(glint.x.mul(40.0))).mul(0.22).add(0.85);
    m.colorNode = this.uLight.mul(1.35).add(uFlash.mul(0.42));
    m.opacityNode = clamp(strength.mul(across).mul(ends).mul(mix(float(1.0), wobble, smoothstep(6.0, 2.0, glint.y))).mul(0.62), 0.0, 1.0);
    const mesh = new Mesh(g, m);
    mesh.name = 'RainDrops';
    mesh.frustumCulled = false;
    mesh.renderOrder = 6;
    return mesh;
  }

  private makeSplashes(): Mesh {
    const g = quads(SPLASHES, [-1, 1], [-0.12, 1]);
    g.setAttribute('aLanded', this.landed);
    g.setAttribute('aFacing', this.facing);
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false });
    const landed = attribute('aLanded', 'vec4') as unknown as Node<'vec4'>; // where, and when
    const facing = attribute('aFacing', 'vec4') as unknown as Node<'vec4'>; // slope of the ground, size
    const age = uRainTime.sub(landed.w).div(SPLASH_LIFE);
    const alive = step(0.0, age).mul(step(age, 1.0));
    const toEye = normalize(cameraPosition.sub(landed.xyz));
    const up = normalize(facing.xyz);
    const side = normalize(cross(up, toEye));
    const size = facing.w.mul(alive);
    const p = positionGeometry;
    m.positionNode = landed.xyz.add(side.mul(p.x.mul(size))).add(up.mul(p.y.mul(size)));
    const life = varying(vec3(age, fract(landed.x.mul(13.7).add(landed.z.mul(7.1))), length(cameraPosition.sub(landed.xyz))));
    // A crown of droplets thrown up and outwards, and the bright point where the drop has just burst.
    const t = life.x;
    let water: Node<'float'> = exp(dot(vec2(p.x.mul(2.2), p.y.mul(5.0)), vec2(p.x.mul(2.2), p.y.mul(5.0))).mul(-6.0)).mul(smoothstep(0.35, 0.0, t)).mul(1.3);
    for (let k = 0; k < 5; k++) {
      const own = fract(life.y.mul(17.3 * (k + 1)).add(k * 0.37));
      const lean = own.mul(1.5).sub(0.75).add((k - 2) * 0.16);
      const throwUp = fract(own.mul(7.7)).mul(0.9).add(1.7);
      const c = vec2(lean.mul(t).mul(1.2), throwUp.mul(t).sub(t.mul(t).mul(2.5)));
      const off = p.xy.sub(c);
      water = water.add(smoothstep(0.11, 0.02, length(off)).mul(0.8));
    }
    m.colorNode = this.uLight.mul(1.5).add(uFlash.mul(0.5));
    m.opacityNode = clamp(water.mul(smoothstep(1.0, 0.55, t)).mul(smoothstep(SPLASH_REACH + 5, 5.0, life.z)).mul(0.6), 0.0, 1.0);
    const mesh = new Mesh(g, m);
    mesh.name = 'RainSplashes';
    mesh.frustumCulled = false;
    mesh.renderOrder = 5;
    return mesh;
  }

  /** `normals`: the normals are being drawn too, for the shadows of `PostFX`. */
  public update(camera: PerspectiveCamera, dt: number, wind: Vector2, windSpeed: number, sunY: number, coverage: number, screenHeight: number, normals: boolean): void {
    const rain = uRain.value;
    this.group.visible = rain > 0.004;
    if (!this.group.visible) {
      this.covered = 0;
      this.lastEye.x = 1e9;
      return;
    }
    const eye = camera.position;
    for (const { material } of [this.drops, this.splashes] as unknown as { material: MeshBasicNodeMaterial }[]) {
      const own = normals ? KEEP_NORMALS : null;
      if (material.mrtNode === own) continue;
      material.mrtNode = own;
      material.needsUpdate = true;
    }
    // Same grey as `computeFastHorizonColor` gives a closed sky.
    const k = Math.min(1, Math.max(0, (sunY + 0.08) / 0.36));
    const day = k * k * (3 - 2 * k);
    const dim = 1 - 0.5 * gloomFor(coverage);
    this.uLight.value.setRGB((0.036 + 0.309 * day) * dim, (0.042 + 0.328 * day) * dim, (0.052 + 0.343 * day) * dim);
    this.uPixel.value = Math.tan((camera.fov * Math.PI) / 360) / Math.max(1, screenHeight);

    // The camera's own speed slants the rain; a jump from one place to another does not.
    const step3 = this.ahead.copy(eye).sub(this.lastEye);
    const jumped = step3.length() > 12;
    this.lastEye.copy(eye);
    if (jumped) this.own.set(0, 0, 0);
    else this.own.lerp(step3.divideScalar(Math.max(dt, 0.004)).clampLength(0, 28), 1 - Math.exp(-dt * 9));
    this.uOwn.value.copy(this.own);
    const blow = (1.1 + 4.2 * windSpeed) * (0.85 + 0.15 * Math.sin(uRainTime.value * 0.7) + 0.1 * Math.sin(uRainTime.value * 1.9));
    this.uWind.value.set(wind.x * blow, 0, wind.y * blow);
    this.relative.copy(this.uWind.value).setY(-FALL).sub(this.own);

    camera.getWorldDirection(this.ahead);
    this.uCentre.value.copy(eye).addScaledVector(this.ahead.setY(this.ahead.y * 0.5), 6.5);
    // Drops stand still in the world but for their fall, and the box goes over them: what leaves by one side comes in by
    // the other.
    const c = this.uCentre.value;
    const wrap = (a: number, n: number): number => ((a % n) + n) % n;
    SPEEDS.forEach((pace, i) => {
      const f = this.fallen[i];
      f.x = (f.x + this.uWind.value.x * pace * dt) % BOX.x;
      f.y = (f.y - FALL * pace * dt) % BOX.y;
      f.z = (f.z + this.uWind.value.z * pace * dt) % BOX.z;
      this.shift[i].set(wrap(f.x - c.x + BOX.x / 2, BOX.x), wrap(f.y - c.y + BOX.y / 2, BOX.y), wrap(f.z - c.z + BOX.z / 2, BOX.z));
    });

    (this.drops.geometry as InstancedBufferGeometry).instanceCount = Math.ceil(DROPS * (0.25 + 0.75 * rain));
    this.lookUp(eye);
    this.land(eye, dt, rain);
    moveRainVeil(this.relative, dt, this.uPixel.value, this.covered, this.uLight.value);
  }

  /** Looks at the land from above, a few columns in each frame, whenever the camera has gone some way. */
  private lookUp(eye: Vector3): void {
    if (this.cursor < 0) {
      const x = Math.round(eye.x / 8) * 8 - SIDE / 2;
      const z = Math.round(eye.z / 8) * 8 - SIDE / 2;
      if (x === this.corner.x && z === this.corner.y && this.revision === this.world.revision) return;
      this.nextCorner.set(x, z);
      this.revision = this.world.revision;
      this.cursor = 0;
    }
    const end = Math.min(SIDE * SIDE, this.cursor + (this.known ? COLUMNS_PER_FRAME : SIDE * SIDE));
    for (; this.cursor < end; this.cursor++) {
      const x = this.nextCorner.x + (this.cursor % SIDE) + 0.5;
      const z = this.nextCorner.y + Math.floor(this.cursor / SIDE) + 0.5;
      this.roofs[this.cursor] = this.topAt(x, z);
    }
    if (this.cursor < SIDE * SIDE) return;
    this.cursor = -1;
    this.known = true;
    this.corner.copy(this.nextCorner);
    this.uRoofAt.value.copy(this.corner);
    let under = 0;
    let near = 0;
    for (let i = 0; i < this.roofs.length; i++) {
      this.heights[i] = DataUtils.toHalfFloat(this.roofs[i]);
      const dx = this.corner.x + (i % SIDE) + 0.5 - eye.x;
      const dz = this.corner.y + Math.floor(i / SIDE) + 0.5 - eye.z;
      if (dx * dx + dz * dz > 81) continue;
      near++;
      if (this.roofs[i] > eye.y + 0.4) under++;
    }
    this.covered = near ? under / near : 0;
    this.roofMap.needsUpdate = true;
  }

  private topAt(x: number, z: number): number {
    const base = this.world.sampleBaseHeight2D(x, z);
    // Arches and overhangs may stand higher than the map of heights says.
    let y = base + 46;
    for (let k = 0; k < 14; k++) {
      const d = this.world.evalMacroSDF(x, y, z, 0);
      if (d < 0.12) return y;
      y -= Math.max(d, 0.25);
      if (y < -1) return -1;
    }
    return y;
  }

  /** Drops that hit the ground around the camera, each where the ground really is. */
  private land(eye: Vector3, dt: number, rain: number): void {
    const height = eye.y - Math.max(0, this.world.sampleBaseHeight2D(eye.x, eye.z));
    this.splashes.visible = height < 16;
    if (!this.splashes.visible) return;
    this.owed = Math.min(60, this.owed + (SPLASHES / SPLASH_LIFE) * 0.9 * rain * dt);
    const from = this.nextSplash;
    let put = 0;
    const dir = this.ahead;
    for (; this.owed >= 1 && put < 60; put++) {
      this.owed--;
      // More of them in front, where one is looking.
      const r = SPLASH_REACH * Math.sqrt(Math.random());
      const a = Math.random() * Math.PI * 2;
      const x = eye.x + dir.x * 5 + Math.cos(a) * r;
      const z = eye.z + dir.z * 5 + Math.sin(a) * r;
      const i = Math.floor(z - this.corner.y) * SIDE + Math.floor(x - this.corner.x);
      let y = this.surfaceAt(x, z);
      if (!(y > 0.35) || (this.roofs[i] ?? -50) > y + 1.2) y = -1e3;
      const n = this.nextSplash;
      this.landed.setXYZW(n, x, y, z, uRainTime.value - Math.random() * dt);
      const e = 0.6;
      const [dx, dz] = [this.surfaceAt(x + e, z) - this.surfaceAt(x - e, z), this.surfaceAt(x, z + e) - this.surfaceAt(x, z - e)];
      this.facing.setXYZW(n, -dx * 0.5, 2 * e, -dz * 0.5, 0.028 + 0.05 * Math.random() * Math.random());
      this.nextSplash = (n + 1) % SPLASHES;
    }
    if (put === 0) return;
    for (const a of [this.landed, this.facing]) {
      a.clearUpdateRanges();
      const first = Math.min(put, SPLASHES - from);
      a.addUpdateRange(from * 4, first * 4);
      if (put > first) a.addUpdateRange(0, (put - first) * 4);
      a.needsUpdate = true;
    }
  }

  private surfaceAt(x: number, z: number): number {
    const h = this.world.sampleBaseHeight2D(x, z);
    return this.world.surfaceNear(x, h, z);
  }
}
