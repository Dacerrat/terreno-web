import { HalfFloatType, Matrix4, type PerspectiveCamera, RenderTarget, type Texture, Vector2 } from 'three';
import { clamp, dot, exp, float, Fn, getViewPosition, If, ivec2, max, min, mix, passTexture, select, sqrt, texture, uniform, uv, vec2, vec3, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { Node as BaseNode, type NodeBuilder, type NodeFrame, NodeMaterial, NodeUpdateType, QuadMesh, RendererUtils } from 'three/webgpu';

/** Points of the pixel in which it is looked at, one after another (Halton 2, 3). */
const TURNS = 24;
const halton = (i: number, base: number): number => {
  let [f, r] = [1, 0];
  for (; i > 0; i = Math.floor(i / base)) {
    f /= base;
    r += f * (i % base);
  }
  return r;
};

type Loadable = Node<'vec4'> & { load: (at: Node<'ivec2'>) => Node<'vec4'>; build: (b: NodeBuilder) => unknown };

/**
 * Smooth edges, and fine things that hold still, out of many pictures in a row (Karis 2014): each one looks at a slightly
 * different point of every pixel, and what was there before is brought along to where it is now. Because of that the scene
 * can be drawn with fewer pixels than the screen has: in a few pictures all the rest have been seen as well.
 *
 * Nothing says how far each thing has moved. The ground and all that stands on it stay where they are, so their depth is
 * enough; leaves in the wind and waves are kept within what is seen around them now.
 */
export class Temporal extends BaseNode {
  /** Changes a little with every picture. */
  private turn = 0;
  private readonly jitter = uniform(new Vector2());
  private readonly uFresh = uniform(1);
  /** Pixels of the picture, and of the screen. */
  private readonly uDrawn = uniform(new Vector2(1, 1));
  private readonly uScreen = uniform(new Vector2(1, 1));
  /** From what the picture shows to the world, as it was drawn; and from there to the screen, now and before. */
  private readonly uProjectionInverse = uniform(new Matrix4());
  private readonly uCameraWorld = uniform(new Matrix4());
  private readonly uNow = uniform(new Matrix4());
  private readonly uBefore = uniform(new Matrix4());
  private readonly now = new Matrix4();
  private readonly history = new RenderTarget(1, 1, { depthBuffer: false, type: HalfFloatType });
  private readonly resolved = new RenderTarget(1, 1, { depthBuffer: false, type: HalfFloatType });
  private readonly out = passTexture(this as never, this.resolved.texture as Texture);
  private readonly material = new NodeMaterial();
  private readonly quad = new QuadMesh(this.material);
  private readonly size = new Vector2();
  private kept: RendererUtils.RendererState | undefined;

  constructor(
    /** The scene as drawn, with fewer pixels than the screen. */
    private readonly picture: Loadable,
    private readonly depth: Loadable,
  ) {
    super('vec4');
    this.updateBeforeType = NodeUpdateType.FRAME;
    this.material.name = 'Temporal';
  }

  /** Before drawing: takes the camera a fraction of a pixel aside. */
  public begin(camera: PerspectiveCamera, width: number, height: number): void {
    this.turn = (this.turn + 1) % TURNS;
    this.jitter.value.set(halton(this.turn + 1, 2) - 0.5, halton(this.turn + 1, 3) - 0.5);
    camera.updateProjectionMatrix();
    this.uBefore.value.copy(this.now);
    this.now.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.uNow.value.copy(this.now);
    this.uCameraWorld.value.copy(camera.matrixWorld);
    this.uDrawn.value.set(width, height);
    camera.setViewOffset(width, height, this.jitter.value.x, this.jitter.value.y, width, height);
    this.uProjectionInverse.value.copy(camera.projectionMatrixInverse);
  }

  public end(camera: PerspectiveCamera): void {
    camera.clearViewOffset();
  }

  /** What came before is of no use any more: another map, or a jump of the camera. */
  public forget(): void {
    this.uFresh.value = 1;
  }

  public getTextureNode(): Node<'vec4'> {
    return this.out as unknown as Node<'vec4'>;
  }

  public override updateBefore(frame: NodeFrame): undefined {
    const renderer = frame.renderer!;
    renderer.getDrawingBufferSize(this.size);
    const { width, height } = this.size;
    this.uScreen.value.copy(this.size);
    this.kept = RendererUtils.resetRendererState(renderer, this.kept!);
    if (this.resolved.width !== width || this.resolved.height !== height) {
      this.resolved.setSize(width, height);
      this.history.setSize(width, height);
      this.uFresh.value = 1;
    }
    renderer.setRenderTarget(this.resolved);
    this.quad.render(renderer);
    renderer.setRenderTarget(null);
    renderer.copyTextureToTexture(this.resolved.texture, this.history.texture);
    RendererUtils.restoreRendererState(renderer, this.kept);
    this.uFresh.value = 0;
    return undefined;
  }

  public override setup(builder: NodeBuilder): never {
    this.depth.build(builder);
    this.picture.build(builder);
    this.material.fragmentNode = this.resolve();
    return this.out as never;
  }

  private resolve(): Node<'vec4'> {
    const history = texture(this.history.texture);
    const { picture } = this;
    return Fn(() => {
      const here = uv();
      const drawn = vec2(this.uDrawn).toVar();
      const screen = vec2(this.uScreen).toVar();
      /** Pixels of the picture for each one of the screen, side by side. */
      const share = drawn.x.div(screen.x);
      const at = here.mul(drawn);
      const nearest = at.sub(this.jitter).sub(0.5).round().toVar();
      // Narrower the fewer pixels there are: they fill the gaps in turns.
      const narrow = mix(float(2.3), float(2.3).div(share.mul(share)), 0.55);

      const sum = vec4(0.0).toVar();
      const mean = vec3(0.0).toVar();
      const square = vec3(0.0).toVar();
      const front = float(1.0).toVar();
      const frontAt = nearest.toVar();
      for (let y = -1; y <= 1; y++) {
        for (let x = -1; x <= 1; x++) {
          const spot = nearest.add(vec2(x, y)).toVar();
          const texel = ivec2(clamp(spot, vec2(0.0), drawn.sub(1.0))).toVar();
          // Very bright points would flicker: they count for less.
          const seen = this.squash(max(picture.load(texel).rgb, vec3(0.0))).toVar();
          const off = at.sub(spot.add(0.5).add(this.jitter));
          sum.addAssign(vec4(seen, 1.0).mul(exp(dot(off, off).mul(narrow).negate())));
          mean.addAssign(seen);
          square.addAssign(seen.mul(seen));
          const d = this.depth.load(texel).r.toVar();
          If(d.lessThan(front), () => {
            front.assign(d);
            frontAt.assign(spot);
          });
        }
      }
      const current = sum.rgb.div(max(sum.a, 1e-4)).toVar();
      mean.divAssign(9.0);
      const spread = sqrt(max(square.div(9.0).sub(mean.mul(mean)), vec3(0.0))).toVar();

      // Where it was in the picture before.
      const camera = this.uCameraWorld as unknown as Node<'mat4'>;
      const spotUv = frontAt.add(0.5).div(drawn);
      const view = getViewPosition(spotUv, front, this.uProjectionInverse).toVar();
      const ahead = max(view.z.negate(), 0.0001);
      const falls = camera.mul(vec4(view, 0.0)).y.div(ahead);
      const eye = camera.mul(vec4(0.0, 0.0, 0.0, 1.0)).y;
      // The sea leaves no depth: it is where the ray meets its level.
      const sea = select(falls.lessThan(-0.0001), max(eye, 0.5).div(max(falls.negate(), 0.0001)), float(1e6));
      const reach = min(select(front.greaterThan(0.999999), float(4e4), ahead), sea);
      const world = camera.mul(vec4(view.mul(reach.div(ahead)), 1.0)).toVar();
      const was = (this.uBefore as unknown as Node<'mat4'>).mul(world).toVar();
      const is = (this.uNow as unknown as Node<'mat4'>).mul(world).toVar();
      const moved = is.xy.div(is.w).sub(was.xy.div(was.w)).mul(vec2(0.5, -0.5)).toVar();
      const from = here.sub(moved).toVar();
      const pace = moved.mul(screen).length();

      const old = this.sharp(history, from, screen).toVar();
      // Kept within what surrounds it now: whatever has moved on leaves no trail.
      const reachOut = spread.mul(mix(float(1.35), float(0.95), clamp(pace.div(12.0), 0.0, 1.0))).add(0.004);
      const middle = mix(mean, current, 0.35);
      const away = old.sub(middle).toVar();
      const over = away.abs().div(reachOut);
      const most = max(over.x, max(over.y, over.z));
      const held = middle.add(away.div(max(most, 1.0)));

      const outside = from.x.lessThan(0.0).or(from.x.greaterThan(1.0)).or(from.y.lessThan(0.0)).or(from.y.greaterThan(1.0)).or(was.w.lessThanEqual(0.0));
      // A point looked at close to the middle of this pixel counts for more than one at its edge.
      const off = at.sub(nearest.add(0.5).add(this.jitter)).div(share);
      const near = exp(dot(off, off).mul(-1.6));
      const weight = mix(float(0.03), float(0.13), near).add(clamp(pace.div(60.0), 0.0, 1.0).mul(0.08));
      const now = select(outside.or(this.uFresh.greaterThan(0.5)), float(1.0), weight);
      return vec4(this.unsquash(mix(held, current, now)), 1.0);
    })() as unknown as Node<'vec4'>;
  }

  /** The picture before, read with a curve that keeps it sharp however often it is read again (Catmull-Rom, five reads). */
  private sharp(history: ReturnType<typeof texture>, at: Node<'vec2'>, size: Node<'vec2'>): Node<'vec3'> {
    const p = at.mul(size);
    const c = p.sub(0.5).floor().add(0.5).toVar();
    const f = p.sub(c).toVar();
    const w0 = f.mul(f.mul(f.mul(-0.5).add(1.0)).sub(0.5));
    const w1 = f.mul(f).mul(f.mul(1.5).sub(2.5)).add(1.0);
    const w2 = f.mul(f.mul(f.mul(-1.5).add(2.0)).add(0.5));
    const w3 = f.mul(f).mul(f.mul(0.5).sub(0.5));
    const w12 = w1.add(w2).toVar();
    const t0 = c.sub(1.0).div(size);
    const t3 = c.add(2.0).div(size);
    const t12 = c.add(w2.div(w12)).div(size).toVar();
    const read = (x: Node<'float'>, y: Node<'float'>): Node<'vec3'> => this.squash((history.sample(vec2(x, y)).level(float(0.0)) as unknown as Node<'vec4'>).rgb);
    const parts: [Node<'vec3'>, Node<'float'>][] = [
      [read(t12.x, t0.y), w12.x.mul(w0.y)],
      [read(t0.x, t12.y), w0.x.mul(w12.y)],
      [read(t12.x, t12.y), w12.x.mul(w12.y)],
      [read(t3.x, t12.y), w3.x.mul(w12.y)],
      [read(t12.x, t3.y), w12.x.mul(w3.y)],
    ];
    const total = parts.map(([, w]) => w).reduce((a, b) => a.add(b));
    return max(parts.map(([v, w]) => v.mul(w)).reduce((a, b) => a.add(b)).div(total), vec3(0.0));
  }

  private squash(c: Node<'vec3'>): Node<'vec3'> {
    return c.div(max(c.r, max(c.g, c.b)).add(1.0));
  }

  private unsquash(c: Node<'vec3'>): Node<'vec3'> {
    return c.div(max(max(c.r, max(c.g, c.b)).oneMinus(), 0.002));
  }

  public override dispose(): void {
    super.dispose();
    this.history.dispose();
    this.resolved.dispose();
    this.material.dispose();
  }
}
