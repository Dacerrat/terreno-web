import { shared } from '../core/shared.js';
import { LinearFilter, MirroredRepeatWrapping, RenderTarget, Vector2 } from 'three';
import { float, Fn, texture, uv, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial, QuadMesh, type WebGPURenderer } from 'three/webgpu';

const SPAN = 12; // km across
const SIZE = 1024;
/** Km the clouds may drift before the map is drawn again around the world. */
const DRIFT = 2.5;

/**
 * The clouds seen from above: how much sun they take (x), how much sky they cover (y) and how tall they are (z). The
 * pattern only drifts with the wind, so it is drawn once in a while: every pixel of ground, water and leaves asks for it,
 * and reads one point instead of working the clouds out again.
 */
export class CloudShade {
  private readonly target = new RenderTarget(SIZE, SIZE, {
    depthBuffer: false,
    wrapS: MirroredRepeatWrapping,
    wrapT: MirroredRepeatWrapping,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
    generateMipmaps: false,
  });
  private readonly map = texture(this.target.texture);
  private readonly uCentre = shared(new Vector2());
  private readonly material = new MeshBasicNodeMaterial({ depthTest: false, depthWrite: false, fog: false, toneMapped: false });
  private readonly quad: QuadMesh;
  private key = '';

  /** `look`: those three, 0-1, at a point that travels with the clouds, km. */
  constructor(look: (at: Node<'vec2'>) => Node<'vec3'>) {
    this.material.outputNode = vec4(look(uv().sub(0.5).mul(SPAN).add(this.uCentre)), 1.0);
    this.quad = new QuadMesh(this.material);
  }

  public readonly sample = Fn(([at]: [Node<'vec2'>]) =>
    this.map.sample(at.sub(this.uCentre).div(SPAN).add(0.5)).level(float(0.0)).xyz,
  );

  /** What is there is of no use: the next `update` draws it all again. */
  public startOver(): void {
    this.key = '';
  }

  /** `x`, `z`: where the middle of the world is among the clouds, km. `key` changes with the weather. */
  public update(renderer: WebGPURenderer, x: number, z: number, key: string): void {
    const centre = this.uCentre.value;
    if (key === this.key && Math.hypot(centre.x - x, centre.y - z) < DRIFT) return;
    this.key = key;
    centre.set(x, z);
    const before = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    this.quad.render(renderer);
    renderer.setRenderTarget(before);
  }
}
