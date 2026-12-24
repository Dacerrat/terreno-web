import { type Camera, ClampToEdgeWrapping, HalfFloatType, LinearFilter, Matrix4, RepeatWrapping, RenderTarget, Vector4 } from 'three';
import { asin, atan, clamp, cos, float, floor, Fn, int, max, mix, normalize, pow, sin, texture, uniform, uniformArray, uv, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial, QuadMesh, type WebGPURenderer } from 'three/webgpu';
import { shared } from '../core/shared.js';
import { LIGHT } from '../core/device.js';

const WIDTH = LIGHT ? 2048 : 3072;
const HEIGHT = WIDTH / 4;
/** The sky is drawn by tiles, those in view first. */
const COLUMNS = 32;
const ROWS = 8;
const TILES = COLUMNS * ROWS;
/** Frames, at 60 a second, in which all that is in view is drawn once; and when the weather has just been changed. */
const FRAMES = 34;
const FRAMES_IN_A_HURRY = 7;
/** Tiles out of view that are drawn in every round, the oldest first. */
const BEHIND = 5;
/** How far the sun may move (height of its direction, about 5 degrees) before skies have to come faster. */
const SUN_MOVED = 0.09;
/** Seconds after which a sky is too old to be carried along with the wind. */
const TOO_OLD = 5;
/** Rows crowd towards the horizon, where clouds are far away and small. */
const CROWDING = 0.7;
const HALF_PI = Math.PI / 2;

/** What a ray meets on its way out of the atmosphere: light scattered towards the eye (rgb) and what is let through (a). */
export type CloudRay = (dir: Node<'vec3'>, time: Node<'float'>) => Node<'vec4'>;

interface Sky {
  target: RenderTarget;
  /** When each tile was drawn, how high the sun was, and in which weather. */
  at: Float32Array;
  sun: Float32Array;
  weather: Int32Array;
}

/** Where the middle of each tile is, as a direction. */
const TOWARDS = Array.from({ length: TILES }, (_, k) => {
  const around = (((k % COLUMNS) + 0.5) / COLUMNS) * Math.PI * 2;
  const up = Math.pow((Math.floor(k / COLUMNS) + 0.5) / ROWS, 1 / CROWDING) * HALF_PI;
  return [Math.cos(around) * Math.cos(up), Math.sin(up), Math.sin(around) * Math.cos(up)] as const;
});

/**
 * All the clouds of the sky in one picture, by direction. They are far enough away to look the same from anywhere on the
 * map, so each ray can take a hundred steps through them: only a tile or two are drawn per frame, of those that are in
 * view. Three skies take turns: two are blended on screen, each tile carried along by the wind since it was drawn, while
 * the third is being drawn over a copy of the newest.
 */
export class CloudMap {
  private readonly skies: Sky[] = [0, 1, 2].map(() => ({
    target: new RenderTarget(WIDTH, HEIGHT, {
      type: HalfFloatType,
      depthBuffer: false,
      wrapS: RepeatWrapping,
      wrapT: ClampToEdgeWrapping,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      generateMipmaps: false,
    }),
    at: new Float32Array(TILES),
    sun: new Float32Array(TILES),
    weather: new Int32Array(TILES).fill(-1),
  }));
  private older = 0;
  private newer = 1;
  private next = 2;
  /** Tiles of this round that are done, and what is left over of the last frame's share. */
  private readonly done = new Uint8Array(TILES);
  private doneInView = 0;
  private owed = 0;
  private behind = 0;
  private begun = false;
  private key = '';
  /** Number of the weather there is now, and of the round's. */
  private weather = 0;
  private drawing = 0;
  private hurry = false;
  private lastFrame = 0;
  /** How many times the sky has been drawn anew because the weather or the hour had changed. */
  public renewed = 0;
  private wholeAt = 0;

  private readonly olderSky;
  private readonly newerSky;
  private readonly ages = [0, 1].map(() => Array.from({ length: TILES / 4 }, () => new Vector4()));
  private readonly uOlderAt = uniformArray(this.ages[0], 'vec4');
  private readonly uNewerAt = uniformArray(this.ages[1], 'vec4');
  private readonly uNow = shared(0);
  private readonly uBlend = shared(1);
  private readonly uTime = uniform(0);
  private readonly view = new Matrix4();
  private readonly quad: QuadMesh;
  private readonly material = new MeshBasicNodeMaterial({ depthTest: false, depthWrite: false, fog: false, toneMapped: false });

  /**
   * `wind`: km per second, for a coordinate that stays with the clouds. `height`: km up to what one sees of them. `begin`
   * is called before each round.
   */
  constructor(ray: CloudRay, private readonly wind: Node<'vec2'>, private readonly height: Node<'float'>, private readonly begin: () => void) {
    this.olderSky = texture(this.skies[this.older].target.texture);
    this.newerSky = texture(this.skies[this.newer].target.texture);
    const at = uv();
    const elevation = pow(at.y, 1 / CROWDING).mul(HALF_PI);
    const around = at.x.mul(Math.PI * 2);
    const level = cos(elevation);
    this.material.outputNode = ray(vec3(cos(around).mul(level), sin(elevation), sin(around).mul(level)), this.uTime);
    this.quad = new QuadMesh(this.material);
  }

  /** The clouds seen along `dir`, as `CloudRay` returns them. */
  public readonly sample = Fn(([dir]: [Node<'vec3'>]) => {
    const placeOf = (d: Node<'vec3'>): Node<'vec2'> =>
      vec2(atan(d.z, d.x).div(Math.PI * 2), clamp(pow(asin(clamp(d.y, 0.0, 1.0)).div(HALF_PI), CROWDING), 0.5 / HEIGHT, 1 - 0.5 / HEIGHT));
    const here = placeOf(dir).toVar();
    const tile = int(floor(here.x.fract().mul(COLUMNS)).add(floor(here.y.mul(ROWS)).mul(COLUMNS)).clamp(0.0, TILES - 1)).toVar();
    const far = this.height.div(max(dir.y, 0.05)).toVar();
    const look = (sky: typeof this.olderSky, times: typeof this.uOlderAt): Node<'vec4'> => {
      const drawn = (times.element(tile.shiftRight(2)) as unknown as { element: (i: Node<'int'>) => Node<'float'> }).element(tile.bitAnd(3));
      // They have moved on since they were drawn.
      const ahead = dir.xz.mul(far).add(this.wind.mul(this.uNow.sub(drawn)));
      const d = normalize(vec3(ahead.x, max(dir.y, 0.0).mul(far), ahead.y));
      return sky.sample(placeOf(d)).level(float(0.0)) as unknown as Node<'vec4'>;
    };
    return mix(look(this.olderSky, this.uOlderAt), look(this.newerSky, this.uNewerAt), this.uBlend);
  });

  /** `key` changes with anything that alters the look of the sky all of a sudden, `sun` with the hour. */
  public update(renderer: WebGPURenderer, time: number, key: string, sun: number, camera: Camera | null): void {
    this.uNow.value = time;
    if (this.key === '') {
      this.key = key;
      this.drawAll(renderer, time, sun);
      return;
    }
    if (key !== this.key) {
      this.key = key;
      this.weather++;
      // While a slider is being dragged every round is finished before the next begins, or none would ever be seen.
      if (!this.hurry) this.begun = false;
    }
    const inView = this.inView(camera);
    if (!this.begun) this.beginRound(renderer, time);
    const next = this.skies[this.next];
    const newest = this.skies[this.newer];
    const now = performance.now();
    const longer = Math.min(4, Math.max(1, (now - this.lastFrame) / 16.7));
    this.lastFrame = now;
    let seen = 0;
    let late = this.hurry;
    for (let k = 0; k < TILES; k++) {
      if (!inView[k]) continue;
      seen++;
      if (newest.weather[k] !== this.drawing || Math.abs(sun - newest.sun[k]) > SUN_MOVED || Math.abs(time - newest.at[k]) > TOO_OLD) late = true;
    }
    this.owed += (Math.max(4, seen) / (late ? FRAMES_IN_A_HURRY : FRAMES)) * longer;
    while (this.owed >= 1) {
      this.owed -= 1;
      const k = this.pick(inView, next, time);
      if (k < 0) {
        this.owed = 0;
        break;
      }
      this.draw(renderer, k);
      this.done[k] = 1;
      if (inView[k]) this.doneInView++;
      else this.behind++;
      next.at[k] = this.uTime.value;
      next.sun[k] = sun;
      next.weather[k] = this.drawing;
    }
    const left = inView.reduce((n, v, k) => n + (v && !this.done[k] ? 1 : 0), 0);
    if (!this.hurry) this.uBlend.value = this.doneInView / Math.max(1, this.doneInView + left);
    if (left > 0 || this.behind < this.needBehind(next)) return;
    const { hurry } = this;
    this.turn();
    if (hurry) this.forget();
    if (hurry || (this.wholeAt !== this.drawing && newest.weather.length > 0 && this.skies[this.newer].weather.every((w) => w === this.drawing))) {
      this.wholeAt = this.skies[this.newer].weather.every((w) => w === this.drawing) ? this.drawing : -1;
      this.renewed++;
    }
  }

  /** The next tile to draw: of those in view, the one that has waited longest; then, a few of the others. */
  private pick(inView: Uint8Array, next: Sky, time: number): number {
    let best = -1;
    let most = -Infinity;
    const others = this.behind < this.needBehind(next);
    for (let k = 0; k < TILES; k++) {
      if (this.done[k] || !(inView[k] || others)) continue;
      const worth = (inView[k] ? 1e6 : 0) + (next.weather[k] !== this.drawing ? 1e4 : 0) + Math.min(1e3, time - next.at[k]);
      if (worth > most) [most, best] = [worth, k];
    }
    return best;
  }

  /** What is out of view waits its turn, but not in yesterday's weather. */
  private needBehind(next: Sky): number {
    if (this.hurry) return 0;
    let old = 0;
    for (let k = 0; k < TILES; k++) if (next.weather[k] !== this.drawing && !this.done[k]) old++;
    return Math.min(TILES, BEHIND + Math.min(24, old));
  }

  /** Which tiles the camera sees, with some margin, straight or mirrored in the water. */
  private inView(camera: Camera | null): Uint8Array {
    const out = new Uint8Array(TILES);
    if (!camera) return out.fill(1);
    const e = this.view.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    for (let k = 0; k < TILES; k++) {
      const [x, up, z] = TOWARDS[k];
      for (const y of [up, -up]) {
        const w = e[3] * x + e[7] * y + e[11] * z;
        if (w <= 0) continue;
        const [sx, sy] = [(e[0] * x + e[4] * y + e[8] * z) / w, (e[1] * x + e[5] * y + e[9] * z) / w];
        if (Math.abs(sx) < 1.32 && Math.abs(sy) < 1.36) out[k] = 1;
      }
    }
    return out;
  }

  private beginRound(renderer: WebGPURenderer, time: number): void {
    this.begun = true;
    this.hurry = this.drawing !== this.weather;
    this.drawing = this.weather;
    this.begin();
    this.uTime.value = time;
    this.done.fill(0);
    this.doneInView = this.behind = 0;
    // What is not drawn this time stays as it is in the newest.
    const [from, to] = [this.skies[this.newer], this.skies[this.next]];
    renderer.copyTextureToTexture(from.target.texture, to.target.texture);
    to.at.set(from.at);
    to.sun.set(from.sun);
    to.weather.set(from.weather);
  }

  private drawAll(renderer: WebGPURenderer, time: number, sun: number): void {
    this.begin();
    this.uTime.value = time;
    const { at, sun: suns, weather } = this.skies[this.next];
    this.draw(renderer, -1);
    at.fill(time);
    suns.fill(sun);
    weather.fill(this.weather);
    this.turn();
    this.forget();
  }

  /** Nothing older is worth showing: the newest sky stands in for both until the next is ready. */
  private forget(): void {
    this.olderSky.value = this.newerSky.value;
    this.tell(0, this.skies[this.newer]);
  }

  private tell(which: number, { at }: Sky): void {
    this.ages[which].forEach((v, i) => v.set(at[i * 4], at[i * 4 + 1], at[i * 4 + 2], at[i * 4 + 3]));
  }

  private turn(): void {
    [this.older, this.newer, this.next] = [this.newer, this.next, this.older];
    this.olderSky.value = this.skies[this.older].target.texture;
    this.newerSky.value = this.skies[this.newer].target.texture;
    this.tell(0, this.skies[this.older]);
    this.tell(1, this.skies[this.newer]);
    this.uBlend.value = 0;
    this.begun = false;
    this.hurry = false;
  }

  /** `tile`: which one, or -1 for the whole sky. */
  private draw(renderer: WebGPURenderer, tile: number): void {
    const { target } = this.skies[this.next];
    const [w, h] = [WIDTH / COLUMNS, HEIGHT / ROWS];
    target.scissorTest = true;
    if (tile < 0) target.scissor.set(0, 0, WIDTH, HEIGHT);
    else target.scissor.set((tile % COLUMNS) * w, Math.floor(tile / COLUMNS) * h, w, h);
    const before = renderer.getRenderTarget();
    const cleared = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(target);
    this.quad.render(renderer);
    renderer.setRenderTarget(before);
    renderer.autoClear = cleared;
  }

  public dispose(): void {
    for (const s of this.skies) s.target.dispose();
    this.material.dispose();
  }
}
