import { type BufferGeometry, type InstancedBufferGeometry, type Mesh, Sphere, Vector3 } from 'three';
import type { MeshPhysicalNodeMaterial } from 'three/webgpu';
import { drawnAt, type PlantArrays, type Ranked, rankPlants, THINNING } from './thinning.js';

/** Metres at which scrub passes from the meshes of its chunk to those of its block. Each plant looks the same in both. */
export const HANDOVER = 230;
const BLOCK = 192; // metres, 4 x 4 chunks

/** Mounds and uprights: the two shapes scrub is drawn with. */
export interface FarKind {
  shape: BufferGeometry;
  material: MeshPhysicalNodeMaterial;
}

interface Block {
  /** Plants of every chunk in it, by kind. */
  chunks: Map<string, (Ranked | null)[]>;
  meshes: { mesh: Mesh; below: Uint32Array }[];
  sphere: Sphere;
  stale: boolean;
}

/**
 * Scrub from HANDOVER to a kilometre away. Chunk by chunk it would take hundreds of draw calls, each of them a handful of
 * plants; by blocks it takes a few dozen.
 */
export class FarScrub {
  private readonly blocks = new Map<string, Block>();

  constructor(
    private readonly kinds: readonly FarKind[],
    private readonly build: (shape: BufferGeometry, material: MeshPhysicalNodeMaterial, plants: Ranked, sphere: Sphere) => Mesh,
    private readonly discard: (mesh: Mesh) => void,
  ) {}

  /** The plants of a chunk whose middle is at (x, z), one list for each kind; null once it has none. */
  public set(chunk: string, x: number, z: number, plants: (Ranked | null)[] | null): void {
    const key = `${Math.floor(x / BLOCK)},${Math.floor(z / BLOCK)}`;
    let block = this.blocks.get(key);
    if (!block) {
      if (!plants) return;
      this.blocks.set(key, (block = { chunks: new Map(), meshes: [], sphere: new Sphere(), stale: false }));
    }
    if (plants) block.chunks.set(chunk, plants);
    else block.chunks.delete(chunk);
    block.stale = true;
  }

  public clear(): void {
    for (const b of this.blocks.values()) for (const { mesh } of b.meshes) this.discard(mesh);
    this.blocks.clear();
  }

  public dispose(): void {
    this.clear();
    for (const { material } of this.kinds) material.dispose();
  }

  /** What stands at the moment, for whoever has to move it with the ground. */
  public *standing(): Iterable<Mesh> {
    for (const b of this.blocks.values()) for (const { mesh } of b.meshes) yield mesh;
  }

  /** Returns the triangles it shows. */
  public update(eye: Vector3): number {
    let triangles = 0;
    let budget = 3; // blocks put together per frame
    for (const b of this.blocks.values()) {
      if (b.stale && budget-- > 0) this.assemble(b);
      const middle = b.sphere.center.distanceTo(eye);
      const nearest = Math.max(HANDOVER, middle - b.sphere.radius);
      for (const { mesh, below } of b.meshes) {
        const count = middle + b.sphere.radius < HANDOVER ? 0 : drawnAt(below, THINNING.shrub, nearest);
        const geo = mesh.geometry as InstancedBufferGeometry;
        mesh.visible = count > 0;
        geo.instanceCount = count;
        triangles += (count * geo.index!.count) / 3;
      }
    }
    return triangles;
  }

  private assemble(b: Block): void {
    b.stale = false;
    for (const { mesh } of b.meshes) this.discard(mesh);
    b.meshes = [];
    const lists = this.kinds.map((_, k) =>
      [...b.chunks.values()].flatMap((plants) => {
        const p = plants[k];
        const n = p ? drawnAt(p.below, THINNING.shrub, HANDOVER) : 0;
        return p && n > 0 ? [{ p, n }] : [];
      }),
    );
    const min = new Vector3(Infinity, Infinity, Infinity);
    const max = new Vector3(-Infinity, -Infinity, -Infinity);
    const at = new Vector3();
    const merged = lists.map((list) => {
      const count = list.reduce((sum, { n }) => sum + n, 0);
      if (count === 0) return null;
      const join = (field: keyof PlantArrays, each: number): Float32Array => {
        const out = new Float32Array(count * each).fill(NaN);
        let o = 0;
        for (const { p, n } of list) {
          const from = p[field];
          if (from) out.set(from.subarray(0, n * each), o);
          o += n * each;
        }
        return out;
      };
      const pos = join('posYaw', 4);
      for (let i = 0; i < pos.length; i += 4) {
        at.set(pos[i], pos[i + 1], pos[i + 2]);
        min.min(at);
        max.max(at);
      }
      return rankPlants({ posYaw: pos, normalAO: join('normalAO', 4), colony: join('colony', 4), above: join('above', 1) }, count);
    });
    if (min.x > max.x) return;
    b.sphere.center.addVectors(min, max).multiplyScalar(0.5);
    b.sphere.radius = b.sphere.center.distanceTo(max) + 5.0;
    merged.forEach((plants, k) => {
      if (plants) b.meshes.push({ mesh: this.build(this.kinds[k].shape, this.kinds[k].material, plants, b.sphere), below: plants.below });
    });
  }
}
