import { Box3, BufferAttribute, BufferGeometry, Sphere, Vector3 } from 'three';
import { LIGHT } from '../core/device.js';
import type { KarstSDFWorld } from './KarstSDF.js';
import type { KarstSDFParams } from './karstTypes.js';
import type { MeshReply, MeshRequest, PackedMesh } from './meshWorker.js';
import type { RealMap } from './realMap.js';
import type { RingTile } from './ringTile.js';
import { AROUND_N } from './shallows.js';
import type { ChunkGeoLOD } from './SurfaceNetsMesher.js';

interface Waiting {
  resolve(reply: MeshReply): void;
  reject(err: Error): void;
}

/**
 * Threads that mesh chunks: a detailed one takes up to 100 ms, far more than a frame. Each keeps its own copy of the
 * world, brought up to date before the first job that follows an edit.
 */
export class MeshFarm {
  public readonly threads: number;
  /** Jobs worth having under way at once: enough to keep every thread busy. */
  public readonly capacity: number;
  private readonly waiting = new Map<number, Waiting>();
  private nextId = 0;
  private syncedRevision = -1;

  private constructor(private readonly workers: Worker[]) {
    this.threads = workers.length;
    this.capacity = workers.length * 2;
    for (const w of workers) {
      w.onmessage = ({ data }: MessageEvent<MeshReply>) => {
        const job = this.waiting.get(data.id);
        this.waiting.delete(data.id);
        if (data.error) job?.reject(new Error(data.error));
        else job?.resolve(data);
      };
      w.onerror = (e) => {
        for (const job of this.waiting.values()) job.reject(new Error(e.message || 'mesh worker'));
        this.waiting.clear();
      };
    }
  }

  /** Null where the browser gives no threads: the caller meshes on its own then. */
  public static create(): MeshFarm | null {
    try {
      const count = Math.min(LIGHT ? 3 : 8, Math.max(1, (navigator.hardwareConcurrency || 4) - 2));
      return new MeshFarm(
        Array.from({ length: count }, () => new Worker(new URL('./meshWorker.ts', import.meta.url), { type: 'module' })),
      );
    } catch (err) {
      console.warn('[TerrenoWeb] Sin hilos para mallar el terreno; se usa el principal.', err);
      return null;
    }
  }

  /** The real place the world stands in, or null on the island. */
  public setMap(map: RealMap | null): void {
    this.tell({ map });
    this.syncedRevision = -1;
  }

  /** Same mesh as `buildSurfaceNetsChunk`, with the world as it is at the time of the call. */
  public async build(world: KarstSDFWorld, cx: number, cz: number, params: KarstSDFParams, lod: ChunkGeoLOD): Promise<BufferGeometry | null> {
    const { mesh } = await this.ask(world, (id) => ({ job: { id, cx, cz, params, lod, compact: LIGHT && lod === 0 } }));
    return mesh ? toGeometry(mesh) : null;
  }

  /** The same for `buildRingTile`. */
  public async buildTile(world: KarstSDFWorld, tile: number, params: KarstSDFParams, fine = false): Promise<RingTile | null> {
    const { tile: t } = await this.ask(world, (id) => ({ around: { id, tile, params, fine } }));
    return t ? { whole: toGeometry(t.whole), rocky: t.rocky, near: t.near.map(({ name, mesh }) => ({ name, geometry: toGeometry(mesh) })) } : null;
  }

  /** Heights of the ground around the square, for the sea. */
  public async shallows(world: KarstSDFWorld, notchDepth: number): Promise<Float32Array> {
    const out = new Float32Array(AROUND_N * AROUND_N);
    const rows = Math.ceil(AROUND_N / (this.threads * 4));
    const parts: Promise<void>[] = [];
    for (let row = 0; row < AROUND_N; row += rows) {
      parts.push(
        this.ask(world, (id) => ({ shallows: { id, row, rows: Math.min(rows, AROUND_N - row), notchDepth } })).then(({ heights }) => {
          if (heights) out.set(heights, row * AROUND_N);
        }),
      );
    }
    await Promise.all(parts);
    return out;
  }

  private ask(world: KarstSDFWorld, request: (id: number) => MeshRequest): Promise<MeshReply> {
    if (world.revision !== this.syncedRevision) {
      this.tell({ patch: world.takePatch() });
      this.syncedRevision = world.revision;
    }
    const id = this.nextId++;
    this.workers[id % this.workers.length].postMessage(request(id));
    return new Promise((resolve, reject) => this.waiting.set(id, { resolve, reject }));
  }

  public dispose(): void {
    for (const w of this.workers) w.terminate();
  }

  private tell(message: MeshRequest): void {
    for (const w of this.workers) w.postMessage(message);
  }
}

function toGeometry(m: PackedMesh): BufferGeometry {
  const g = new BufferGeometry();
  for (const a of m.attributes) g.setAttribute(a.name, new BufferAttribute(a.array, a.itemSize, a.normalized));
  g.setIndex(new BufferAttribute(m.index, 1));
  if (m.lighter) g.userData.lighter = m.lighter;
  g.boundingBox = new Box3(new Vector3().fromArray(m.box[0]), new Vector3().fromArray(m.box[1]));
  g.boundingSphere = new Sphere(new Vector3().fromArray(m.sphere[0]), m.sphere[1]);
  return g;
}
