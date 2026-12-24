import { AddEquation, BufferAttribute, BufferGeometry, CustomBlending, GreaterDepth, Group, Mesh, OneFactor, type Scene, SrcColorFactor, ZeroFactor } from 'three';
import {
  cameraFar,
  cameraNear,
  cameraPosition,
  cameraProjectionMatrix,
  cameraWorldMatrix,
  mrt,
  perspectiveDepthToViewZ,
  positionGeometry,
  varying,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial, type NodeBuilder } from 'three/webgpu';
import { depthSoFar } from '../core/depthSoFar.js';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';
import type { AirColours, SkyShaderNodes } from './skyShader.js';

/** Pieces across and down: the colours of the air are worked out at their corners. */
const ACROSS = 80;
const DOWN = 45;

/** Laid over the picture. The directions of the surfaces, when they are drawn at the same time, stay as they are. */
class OverMaterial extends MeshBasicNodeMaterial {
  constructor(private readonly idle: number) {
    super({ transparent: true, depthWrite: false, depthFunc: GreaterDepth, fog: false, toneMapped: false });
  }

  public override setup(builder: NodeBuilder): void {
    this.mrtNode = builder.renderer.getMRT() ? mrt({ normal: vec3(this.idle) }) : null;
    super.setup(builder);
  }
}

/**
 * The air between the camera and all that is solid, laid over it once per pixel before the sea is drawn. In the shader of
 * each thing it was a fifth of the picture's cost: worked out again for everything behind something else.
 */
export class Haze {
  private readonly group = new Group();
  private readonly everywhere: Node<'vec4'>;
  private readonly rest: Node<'vec4'>;

  constructor(
    sky: SkyShaderNodes,
    private readonly scene: Scene,
  ) {
    this.everywhere = sky.createAerialFogNode(true);
    this.rest = sky.createAerialFogNode(false);
    this.group.name = 'Haze';

    // Metres sideways and up for each one straight ahead.
    const flat = positionGeometry.xy as unknown as Node<'vec2'>;
    const lens = cameraProjectionMatrix as unknown as { element(i: number): Node<'vec4'> };
    const ray = cameraWorldMatrix.mul(
      vec4(flat.x.add(lens.element(2).x).div(lens.element(0).x), flat.y.add(lens.element(2).y).div(lens.element(1).y), -1.0, 0.0),
    ).xyz as unknown as Node<'vec3'>;
    const towards = varying(ray);
    const seen = sky.airColours(ray.normalize());
    const colours = Object.fromEntries(Object.entries(seen).map(([k, c]) => [k, varying(c)])) as unknown as AirColours;
    const ahead = perspectiveDepthToViewZ(depthSoFar as never, cameraNear, cameraFar).negate();
    const air = sky.airOver(cameraPosition.add(towards.mul(ahead)), cameraPosition, colours);

    const geometry = grid();
    // First what gets through, colour by colour; then the light of the air itself.
    for (const [colour, src, dst, order, idle] of [
      [air.transmittance, ZeroFactor, SrcColorFactor, -20, 1],
      [air.inScatter, OneFactor, OneFactor, -19, 0],
    ] as const) {
      const m = new OverMaterial(idle);
      m.blending = CustomBlending;
      m.blendEquation = AddEquation;
      m.blendSrc = src;
      m.blendDst = dst;
      m.blendSrcAlpha = ZeroFactor;
      m.blendDstAlpha = OneFactor;
      m.vertexNode = vec4(flat, 1.0, 1.0);
      m.colorNode = colour;
      const mesh = new Mesh(geometry, m);
      mesh.frustumCulled = false;
      mesh.renderOrder = order;
      mesh.layers.set(ROCK_DETAIL_LAYER);
      this.group.add(mesh);
    }
    scene.add(this.group);
    this.setApart(true);
  }

  /** False where the depth cannot be read back, as in a plain picture without effects: each thing then hazes itself. */
  public setApart(on: boolean): void {
    this.group.visible = on;
    (this.scene as Scene & { fogNode: Node<'vec4'> }).fogNode = on ? this.rest : this.everywhere;
  }

  /** For pictures of the scene drawn on the way, such as the mirror of the sea. */
  public within<T>(draw: () => T): T {
    const scene = this.scene as Scene & { fogNode: Node<'vec4'> };
    const was = scene.fogNode;
    scene.fogNode = this.everywhere;
    try {
      return draw();
    } finally {
      scene.fogNode = was;
    }
  }
}

function grid(): BufferGeometry {
  const at = new Float32Array((ACROSS + 1) * (DOWN + 1) * 3);
  const index = new Uint16Array(ACROSS * DOWN * 6);
  let n = 0;
  for (let y = 0; y <= DOWN; y++) for (let x = 0; x <= ACROSS; x++) at.set([(x / ACROSS) * 2 - 1, (y / DOWN) * 2 - 1, 0], 3 * (y * (ACROSS + 1) + x));
  for (let y = 0; y < DOWN; y++) {
    for (let x = 0; x < ACROSS; x++) {
      const a = y * (ACROSS + 1) + x;
      const c = a + ACROSS + 1;
      for (const i of [a, a + 1, c, c, a + 1, c + 1]) index[n++] = i;
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(at, 3));
  g.setIndex(new BufferAttribute(index, 1));
  return g;
}
