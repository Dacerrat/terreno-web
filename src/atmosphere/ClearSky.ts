import { ClampToEdgeWrapping, HalfFloatType, LinearFilter, RenderTarget } from 'three';
import { dot, float, Fn, length, max, sqrt, texture, uv, vec2, vec3, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial, QuadMesh, type WebGPURenderer } from 'three/webgpu';

const WIDTH = 384;
const HEIGHT = 192;

/** From 0-1 to the middle of the first and of the last of `n` points of a picture, and back. */
const toPoints = (v: Node<'float'>, n: number): Node<'float'> => v.mul(n - 1).add(0.5).div(n);
const fromPoints = (v: Node<'float'>, n: number): Node<'float'> => v.mul(n).sub(0.5).div(n - 1);

/**
 * The sky without its clouds, by direction. It changes as slowly as the sun moves, and the dome and every wave of the sea
 * ask for it in every picture. Both sides of the sun are alike: half of it is enough. Points crowd around the sun and
 * towards the horizon, where it changes most.
 */
export class ClearSky {
  private readonly target = new RenderTarget(WIDTH, HEIGHT, {
    type: HalfFloatType,
    depthBuffer: false,
    wrapS: ClampToEdgeWrapping,
    wrapT: ClampToEdgeWrapping,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
    generateMipmaps: false,
  });
  private readonly quad: QuadMesh;
  private key = '';
  private readonly sunSide: Node<'vec2'>;

  /** `colour`: of the sky along a direction, the same to the left of the sun as to its right. `keyOf`: all it depends on. */
  constructor(colour: (dir: Node<'vec3'>) => Node<'vec3'>, sun: Node<'vec3'>, private readonly keyOf: () => string) {
    this.sunSide = sun.xz.div(max(length(sun.xz), 0.001));
    const material = new MeshBasicNodeMaterial({ depthTest: false, depthWrite: false, fog: false, toneMapped: false });
    const at = uv();
    const aside = fromPoints(at.x, WIDTH);
    const up = fromPoints(at.y, HEIGHT);
    const y = up.mul(up);
    const cos = float(1.0).sub(aside.mul(aside).mul(2.0));
    const sin = aside.mul(2.0).mul(sqrt(max(aside.mul(aside).oneMinus(), 0.0)));
    const { sunSide } = this;
    const level = sunSide.mul(cos).add(vec2(sunSide.y.negate(), sunSide.x).mul(sin)).mul(sqrt(max(y.mul(y).oneMinus(), 0.0)));
    material.outputNode = vec4(colour(vec3(level.x, y, level.y)), 1.0);
    this.quad = new QuadMesh(material);
  }

  /** `dir`: a unit vector, not below the horizon. */
  public readonly sample = Fn(([dir]: [Node<'vec3'>]) => {
    const cos = dot(dir.xz.div(max(length(dir.xz), 1e-5)), this.sunSide);
    const aside = sqrt(max(cos.oneMinus().mul(0.5), 0.0));
    const at = vec2(toPoints(aside, WIDTH), toPoints(sqrt(max(dir.y, 0.0)), HEIGHT));
    return (texture(this.target.texture, at).level(float(0.0)) as unknown as Node<'vec4'>).rgb;
  });

  /** What is there is of no use: the next `update` draws it all again. */
  public startOver(): void {
    this.key = '';
  }

  /** Before whatever asks for it. Next to nothing while the sun stands still. */
  public update(renderer: WebGPURenderer): void {
    const key = this.keyOf();
    if (key === this.key) return;
    this.key = key;
    const before = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    this.quad.render(renderer);
    renderer.setRenderTarget(before);
  }
}
