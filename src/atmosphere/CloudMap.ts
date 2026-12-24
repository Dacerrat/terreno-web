import { ClampToEdgeWrapping, HalfFloatType, LinearFilter, RepeatWrapping, RenderTarget } from 'three';
import { asin, atan, clamp, cos, float, Fn, max, mix, normalize, pow, sin, texture, uniform, uv, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial, QuadMesh, type WebGPURenderer } from 'three/webgpu';
import { LIGHT } from '../core/device.js';

const WIDTH = LIGHT ? 1536 : 3072;
const HEIGHT = WIDTH / 4;
/** Rows drawn per frame at 60 a second, more when frames are longer: a whole sky takes about a second. */
const ROWS = HEIGHT / 64;
/** The same when the weather has just been changed and one is looking at the result. */
const ROWS_IN_A_HURRY = HEIGHT / 8;
/** How far the sun may move (height of its direction, about 2 degrees) before skies have to come faster. */
const SUN_MOVED = 0.035;
/** Seconds after which a sky is too old to be carried along with the wind. */
const TOO_OLD = 5;
/** Rows crowd towards the horizon, where clouds are far away and small. */
const CROWDING = 0.7;
const HALF_PI = Math.PI / 2;

/** What a ray meets on its way out of the atmosphere: light scattered towards the eye (rgb) and what is let through (a). */
export type CloudRay = (dir: Node<'vec3'>, time: Node<'float'>) => Node<'vec4'>;

/**
 * All the clouds of the sky in one picture, by direction. They are far enough away to look the same from anywhere on the
 * map, so each ray can take a hundred steps through them: only a few rows are drawn per frame. Three skies take turns:
 * two are blended on screen, each carried along by the wind since it was drawn, while the third is being drawn.
 */
export class CloudMap {
  private readonly skies = [0, 1, 2].map(
    () =>
      new RenderTarget(WIDTH, HEIGHT, {
        type: HalfFloatType,
        depthBuffer: false,
        wrapS: RepeatWrapping,
        wrapT: ClampToEdgeWrapping,
        minFilter: LinearFilter,
        magFilter: LinearFilter,
        generateMipmaps: false,
      }),
  );
  private readonly drawnAt = [0, 0, 0];
  /** Height of the sun in each. */
  private readonly sunIn = [0, 0, 0];
  private older = 0;
  private newer = 1;
  private next = 2;
  private row = 0;
  private key = '';
  private hurry = false;
  /** The weather changed again since this sky was begun. */
  private again = false;
  private lastFrame = 0;
  /** How many times the sky has been drawn anew because the weather or the hour had changed. */
  public renewed = 0;

  private readonly olderSky;
  private readonly newerSky;
  private readonly uOlderAge = uniform(0);
  private readonly uNewerAge = uniform(0);
  private readonly uBlend = uniform(1);
  private readonly uTime = uniform(0);
  private readonly quad: QuadMesh;
  private readonly material = new MeshBasicNodeMaterial({ depthTest: false, depthWrite: false, fog: false, toneMapped: false });

  /** `wind`: km per second, for a coordinate that stays with the clouds. `begin` is called before each sky. */
  constructor(ray: CloudRay, private readonly wind: Node<'vec2'>, private readonly begin: () => void) {
    this.olderSky = texture(this.skies[this.older].texture);
    this.newerSky = texture(this.skies[this.newer].texture);
    const at = uv();
    const elevation = pow(at.y, 1 / CROWDING).mul(HALF_PI);
    const around = at.x.mul(Math.PI * 2);
    const level = cos(elevation);
    this.material.outputNode = ray(vec3(cos(around).mul(level), sin(elevation), sin(around).mul(level)), this.uTime);
    this.quad = new QuadMesh(this.material);
  }

  /** The clouds seen along `dir`, as `CloudRay` returns them. */
  public readonly sample = Fn(([dir]: [Node<'vec3'>]) => {
    const look = (sky: typeof this.olderSky, age: Node<'float'>): Node<'vec4'> => {
      // Clouds some 1.7 km up have moved on since they were drawn.
      const ahead = dir.xz.mul(float(1.7).div(max(dir.y, 0.05))).add(this.wind.mul(age));
      const d = normalize(vec3(ahead.x, max(dir.y, 0.0).mul(float(1.7).div(max(dir.y, 0.05))), ahead.y));
      const u = atan(d.z, d.x).div(Math.PI * 2);
      const v = pow(asin(clamp(d.y, 0.0, 1.0)).div(HALF_PI), CROWDING);
      return sky.sample(vec2(u, clamp(v, 0.5 / HEIGHT, 1 - 0.5 / HEIGHT))).level(float(0.0));
    };
    return mix(look(this.olderSky, this.uOlderAge), look(this.newerSky, this.uNewerAge), this.uBlend);
  });

  /** `key` changes with anything that alters the look of the sky all of a sudden, `sun` with the hour. */
  public update(renderer: WebGPURenderer, time: number, key: string, sun: number): void {
    const age = Math.abs(time - this.drawnAt[this.newer]);
    if (this.key === '' || age > TOO_OLD) {
      this.key = key;
      this.sunIn.fill(sun);
      this.drawAll(renderer, time);
      return;
    }
    if (key !== this.key) {
      this.key = key;
      // While a slider is being dragged every sky is finished before the next begins, or none would ever be seen.
      if (this.hurry) this.again = true;
      else this.row = 0;
      this.hurry = true;
    }
    if (this.row === 0) {
      this.begin();
      this.uTime.value = this.drawnAt[this.next] = time;
      this.sunIn[this.next] = sun;
    }
    const late = this.hurry || Math.abs(sun - this.sunIn[this.newer]) > SUN_MOVED;
    const now = performance.now();
    const longer = Math.min(4, Math.max(1, (now - this.lastFrame) / 16.7));
    this.lastFrame = now;
    const rows = Math.min(Math.round((late ? ROWS_IN_A_HURRY : ROWS) * longer), HEIGHT - this.row);
    this.draw(renderer, this.row, rows);
    this.row += rows;
    if (!this.hurry) this.uBlend.value = this.row / HEIGHT;
    if (this.row === HEIGHT) {
      const { hurry, again } = this;
      this.turn();
      if (hurry) {
        this.forget();
        this.renewed++;
      }
      this.hurry = again;
      this.again = false;
    }
    this.uOlderAge.value = time - this.drawnAt[this.older];
    this.uNewerAge.value = time - this.drawnAt[this.newer];
  }

  private drawAll(renderer: WebGPURenderer, time: number): void {
    this.begin();
    this.uTime.value = this.drawnAt[this.next] = time;
    this.draw(renderer, 0, HEIGHT);
    this.turn();
    this.forget();
    this.uOlderAge.value = this.uNewerAge.value = 0;
  }

  /** Nothing older is worth showing: the newest sky stands in for both until the next is ready. */
  private forget(): void {
    this.olderSky.value = this.newerSky.value;
    this.drawnAt[this.older] = this.drawnAt[this.newer];
  }

  private turn(): void {
    [this.older, this.newer, this.next] = [this.newer, this.next, this.older];
    this.olderSky.value = this.skies[this.older].texture;
    this.newerSky.value = this.skies[this.newer].texture;
    this.uBlend.value = 0;
    this.row = 0;
    this.hurry = false;
  }

  private draw(renderer: WebGPURenderer, row: number, rows: number): void {
    const target = this.skies[this.next];
    target.scissorTest = true;
    target.scissor.set(0, row, WIDTH, rows);
    const before = renderer.getRenderTarget();
    const cleared = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(target);
    this.quad.render(renderer);
    renderer.setRenderTarget(before);
    renderer.autoClear = cleared;
  }

  public dispose(): void {
    for (const s of this.skies) s.dispose();
    this.material.dispose();
  }
}
