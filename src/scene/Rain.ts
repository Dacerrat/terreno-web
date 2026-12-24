import {
  BufferAttribute,
  Color,
  DataTexture,
  DataUtils,
  DepthTexture,
  HalfFloatType,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  LinearFilter,
  Mesh,
  type PerspectiveCamera,
  RedFormat,
  Scene,
  Vector2,
  Vector3,
} from 'three';
import { abs, attribute, cameraFar, cameraNear, cameraPosition, clamp, cross, float, fract, length, max, mix, mod, normalize, perspectiveDepthToViewZ, positionGeometry, positionView, screenUV, smoothstep, step, texture, uniform, uniformArray, varying, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import { gloomFor } from '../atmosphere/atmosphereParams.js';
import { uDark } from '../atmosphere/night.js';
import { uFlash, uRain, uRainTime } from '../atmosphere/storm.js';
import { LIGHT } from '../core/device.js';
import { moveRainVeil } from '../render/rainVeil.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';

/**
 * Drops around the camera, in three boxes one inside the other that go with it: all of them close by, and only the big ones
 * further off, where the small ones could not be told apart.
 */
const SETS = LIGHT
  ? [
      { drops: 2600, box: new Vector3(9, 7, 9), least: 0.0009, most: 0.0024 },
      { drops: 4200, box: new Vector3(26, 17, 26), least: 0.0017, most: 0.0036 },
    ]
  : [
      { drops: 13000, box: new Vector3(9, 7, 9), least: 0.0008, most: 0.0022 },
      { drops: 30000, box: new Vector3(22, 15, 22), least: 0.0013, most: 0.003 },
      { drops: 30000, box: new Vector3(50, 30, 50), least: 0.002, most: 0.004 },
    ];
const DROPS = SETS.reduce((n, s) => n + s.drops, 0);
/** Big drops fall faster: four speeds. */
const SPEEDS = [0.82, 0.94, 1.06, 1.2];
const FALL = 8.2; // m/s
/** Seconds that the eye, or the film, takes to see a picture: how long the streaks are. */
const SHUTTER = 0.0185;
/** Metres across of the eye, or the lens: that much is blurred whatever is far closer than what one looks at. */
const PUPIL = 0.004;

/** What stands over each square metre around the camera, looked at from above. */
const SIDE = 48;
const COLUMNS_PER_FRAME = LIGHT ? 90 : 200;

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
 * with the camera's own movement. It covers each point of that streak for hardly a hundredth of that time, so it is a
 * breath of light and no more: a drop shows nearly the whole sky behind it, upside down, and is as bright as the sky
 * whatever lies behind (Garg and Nayar, 2004). It shows against dark rock and gets lost against the clouds. Further away the
 * rain is drawn over the picture (`rainVeil`) and in the air (`AirVolume`).
 *
 * It has a scene of its own, which `PostFX` lays over the picture once the air is in it: the fog of what lies behind a drop
 * is not in front of it.
 */
export class Rain {
  public readonly scene = new Scene();
  /** 0-1: how much of what is around the camera lies under a roof. */
  public covered = 0;
  /** Velocity of the drops against the camera, m/s. */
  public readonly relative = new Vector3(0, -FALL, 0);

  /** How far drops of each speed in each box have gone, but for whole boxes. */
  private readonly fallen = SETS.flatMap(() => SPEEDS.map(() => new Vector3()));
  private readonly shift = SETS.flatMap(() => SPEEDS.map(() => new Vector3()));
  private readonly uShift = uniformArray(this.shift, 'vec3');
  private readonly uBoxes = uniformArray(SETS.map((s) => s.box), 'vec3');
  private readonly uCentre = uniform(new Vector3());
  private readonly uWind = uniform(new Vector3());
  private readonly uOwn = uniform(new Vector3());
  private readonly uPixel = uniform(0.001);
  private readonly uLight = uniform(new Color(0.3, 0.32, 0.35));
  /** What has been drawn before, and whether to ask it what is hidden (the depth of the scene is another picture's). */
  private readonly behind = texture(new DepthTexture(1, 1));
  private readonly uBehind = uniform(0);
  private readonly drops: Mesh;

  private readonly roofs = new Float32Array(SIDE * SIDE).fill(-50);
  private readonly heights = new Uint16Array(SIDE * SIDE).fill(DataUtils.toHalfFloat(-50));
  private readonly roofMap: DataTexture;
  private readonly uRoofAt = uniform(new Vector2());
  private readonly corner = new Vector2(1e9, 0);
  private readonly nextCorner = new Vector2();
  private cursor = -1;
  private revision = -1;
  private known = false;


  private readonly lastEye = new Vector3(1e9, 0, 0);
  private readonly own = new Vector3();
  private readonly ahead = new Vector3();

  constructor(private readonly world: KarstSDFWorld) {
    this.roofMap = new DataTexture(this.heights, SIDE, SIDE, RedFormat, HalfFloatType);
    this.roofMap.minFilter = this.roofMap.magFilter = LinearFilter;
    this.roofMap.needsUpdate = true;
    this.drops = this.makeDrops();
    this.scene.add(this.drops);
    this.scene.visible = false;
  }

  public get visible(): boolean {
    return this.scene.visible;
  }

  /** The depth of the picture the rain goes over, or null when it is drawn straight into it. */
  public hideBehind(depth: DepthTexture | null): void {
    if (depth) this.behind.value = depth;
    this.uBehind.value = depth ? 1 : 0;
  }

  /** 0-1: whether this point of a drop is in front of what has been drawn. */
  public readonly inFront = (): Node<'float'> => {
    const z = perspectiveDepthToViewZ(this.behind.sample(screenUV).r, cameraNear, cameraFar);
    return mix(float(1.0), smoothstep(-0.02, 0.2, positionView.z.sub(z)), this.uBehind);
  };

  /** Height of whatever is over a point (or the ground, in the open). */
  private roofAt(xz: Node<'vec2'>): Node<'float'> {
    const at = xz.sub(this.uRoofAt).div(SIDE);
    const inside = step(abs(at.x.sub(0.5)), 0.48).mul(step(abs(at.y.sub(0.5)), 0.48));
    return mix(float(-50.0), texture(this.roofMap, at).level(float(0.0)).r, inside);
  }

  private makeDrops(): Mesh {
    const g = quads(DROPS, [-1, 0, 1], [0, 1]);
    const seeds = new Float32Array(DROPS * 4);
    const sizes = new Float32Array(DROPS);
    let n = 0;
    SETS.forEach(({ drops, least, most }, s) => {
      for (let i = 0; i < drops; i++, n++) {
        seeds.set([Math.random(), Math.random(), Math.random(), s * SPEEDS.length + (i % SPEEDS.length)], n * 4);
        // Far more small ones than big ones.
        sizes[n] = least + (most - least) * Math.random() ** 2.6;
      }
    });
    // Mixed up, so that fewer of them is fewer in every box.
    for (let i = DROPS - 1; i > 0; i--) {
      const k = Math.floor(Math.random() * (i + 1));
      for (let c = 0; c < 4; c++) [seeds[i * 4 + c], seeds[k * 4 + c]] = [seeds[k * 4 + c], seeds[i * 4 + c]];
      [sizes[i], sizes[k]] = [sizes[k], sizes[i]];
    }
    g.setAttribute('aSeed', new InstancedBufferAttribute(seeds, 4));
    g.setAttribute('aSize', new InstancedBufferAttribute(sizes, 1));
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false });
    const seed = attribute('aSeed', 'vec4') as unknown as Node<'vec4'>;
    const size = attribute('aSize', 'float') as unknown as Node<'float'>;
    const kind = seed.w.toInt();
    const box = this.uBoxes.element(kind.div(SPEEDS.length)) as unknown as Node<'vec3'>;
    const shift = this.uShift.element(kind) as unknown as Node<'vec3'>;
    const at = mod(seed.xyz.mul(box).add(shift), box).sub(box.mul(0.5)).add(this.uCentre);
    const pace = seed.w.mod(SPEEDS.length).mul(0.127).add(0.82);
    // No two fall quite in line: the air is never still.
    const stray = vec3(fract(seed.x.mul(57.31)).sub(0.5), 0.0, fract(seed.z.mul(83.7)).sub(0.5)).mul(0.9);
    const flight = this.uWind.sub(vec3(0.0, FALL, 0.0)).mul(pace).add(stray).sub(this.uOwn);
    const streak = flight.mul(SHUTTER);
    const toEye = cameraPosition.sub(at);
    const d = max(length(toEye), 0.05);
    const side = normalize(cross(streak, toEye));
    // Half its width: out of focus close by, and never under what a pixel can show, but then all the fainter.
    const wide = size.mul(0.5);
    const blurred = wide.add(clamp(d.div(-26.0).add(1.0), 0.0, 1.0).mul(PUPIL * 0.5));
    const drawn = max(blurred, d.mul(this.uPixel).mul(1.1));
    const p = positionGeometry;
    m.positionNode = at.add(streak.mul(p.y.sub(0.5))).add(side.mul(p.x.mul(drawn)));

    const open = smoothstep(-0.2, 0.25, at.y.sub(this.roofAt(at.xz)));
    const edge = at.sub(this.uCentre).div(box.mul(0.5));
    const far = smoothstep(1.0, 0.7, max(max(abs(edge.x), abs(edge.z)), abs(edge.y)));
    const close = smoothstep(0.25, 0.9, d);
    const strength = varying(open.mul(far).mul(close).mul(wide.div(drawn)).mul(size.mul(72.0)).mul(step(0.0, at.y)));
    // Rounded across and along: brighter in the middle.
    const across = p.x.mul(p.x).oneMinus();
    const ends = smoothstep(0.0, 0.3, p.y).mul(smoothstep(1.0, 0.6, p.y));
    m.colorNode = this.uLight.mul(1.12).add(uFlash.mul(0.42));
    m.opacityNode = clamp(strength.mul(across).mul(ends), 0.0, 0.6).mul(this.inFront());
    const mesh = new Mesh(g, m);
    mesh.name = 'RainDrops';
    mesh.frustumCulled = false;
    mesh.renderOrder = 6;
    return mesh;
  }

  /** `dt`: seconds that go by in the scene, none while it is paused. */
  public update(camera: PerspectiveCamera, dt: number, wind: Vector2, windSpeed: number, sunY: number, coverage: number, screenHeight: number): void {
    const rain = uRain.value;
    this.scene.visible = rain > 0.004;
    if (!this.scene.visible) {
      this.covered = 0;
      this.lastEye.x = 1e9;
      return;
    }
    const eye = camera.position;
    // Same grey as `computeFastHorizonColor` gives a closed sky.
    const k = Math.min(1, Math.max(0, (sunY + 0.08) / 0.36));
    const day = k * k * (3 - 2 * k);
    const dim = (1 - 0.5 * gloomFor(coverage)) * (1 - 0.88 * uDark.value);
    this.uLight.value.setRGB((0.036 + 0.309 * day) * dim, (0.042 + 0.328 * day) * dim, (0.052 + 0.343 * day) * dim);
    this.uPixel.value = Math.tan((camera.fov * Math.PI) / 360) / Math.max(1, screenHeight);

    // The camera's own speed slants the rain; a jump from one place to another does not.
    const step3 = this.ahead.copy(eye).sub(this.lastEye);
    const jumped = step3.length() > 12;
    this.lastEye.copy(eye);
    if (jumped || dt === 0) this.own.set(0, 0, 0);
    else this.own.lerp(step3.divideScalar(Math.max(dt, 0.004)).clampLength(0, 28), 1 - Math.exp(-dt * 9));
    this.uOwn.value.copy(this.own);
    const blow = (1.1 + 4.2 * windSpeed) * (0.85 + 0.15 * Math.sin(uRainTime.value * 0.7) + 0.1 * Math.sin(uRainTime.value * 1.9));
    this.uWind.value.set(wind.x * blow, 0, wind.y * blow);
    this.relative.copy(this.uWind.value).setY(-FALL).sub(this.own);

    camera.getWorldDirection(this.ahead);
    this.uCentre.value.copy(eye);
    // Drops stand still in the world but for their fall, and the boxes go over them: what leaves by one side comes in by
    // the other.
    const c = this.uCentre.value;
    const wrap = (a: number, n: number): number => ((a % n) + n) % n;
    SETS.forEach(({ box }, s) => {
      SPEEDS.forEach((pace, i) => {
        const f = this.fallen[s * SPEEDS.length + i];
        f.x = (f.x + this.uWind.value.x * pace * dt) % box.x;
        f.y = (f.y - FALL * pace * dt) % box.y;
        f.z = (f.z + this.uWind.value.z * pace * dt) % box.z;
        this.shift[s * SPEEDS.length + i].set(wrap(f.x - c.x + box.x / 2, box.x), wrap(f.y - c.y + box.y / 2, box.y), wrap(f.z - c.z + box.z / 2, box.z));
      });
    });

    (this.drops.geometry as InstancedBufferGeometry).instanceCount = Math.ceil(DROPS * (0.12 + 0.88 * rain));
    this.lookUp(eye);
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
}
