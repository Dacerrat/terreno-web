// Meshes chunks away from the main thread, on a copy of the world that `MeshFarm` keeps up to date.
import type { BufferAttribute, BufferGeometry } from 'three';
import type { WorldPatch } from './KarstSDF.js';
import { KarstSDFWorld } from './KarstSDF.js';
import type { KarstSDFParams } from './karstTypes.js';
import { landOf, type RealMap } from './realMap.js';
import { lightened, lightening, lighterLists } from './lighten.js';
import { buildRingTile } from './ringTile.js';
import { AROUND_FROM, AROUND_N, aroundAt } from './shallows.js';
import { buildSurfaceNetsChunk, type ChunkGeoLOD } from './SurfaceNetsMesher.js';

export interface MeshJob {
  id: number;
  cx: number;
  cz: number;
  params: KarstSDFParams;
  lod: ChunkGeoLOD;
  /** For phones: with only the points it cannot do without. */
  compact: boolean;
}

/** A piece of the land around the square: see `buildRingTile`. */
export interface TileJob {
  id: number;
  tile: number;
  params: KarstSDFParams;
  fine: boolean;
}

/** Some rows of the ground around the square as the sea has to know it: see `aroundSea.ts`. */
export interface ShallowsJob {
  id: number;
  row: number;
  rows: number;
  notchDepth: number;
}

export type MeshRequest = { map: RealMap | null } | { patch: WorldPatch } | { job: MeshJob } | { around: TileJob } | { shallows: ShallowsJob };

export interface PackedMesh {
  attributes: { name: string; array: Float32Array | Uint8Array; itemSize: number; normalized: boolean }[];
  index: Uint32Array;
  /** See `lighterLists`. */
  lighter?: Uint32Array[];
  box: [min: number[], max: number[]];
  sphere: [center: number[], radius: number];
}

export interface MeshReply {
  id: number;
  error?: string;
  /** Null when no surface crosses the chunk. */
  mesh?: PackedMesh | null;
  tile?: { whole: PackedMesh; rocky: boolean; near: { name: string; mesh: PackedMesh }[] } | null;
  heights?: Float32Array;
}

const world = new KarstSDFWorld(true);
let map: RealMap | null = null;
const scope = self as unknown as { postMessage(m: MeshReply, transfer: Transferable[]): void };

// One thing after another, and nothing before the simplifier is ready.
let before: Promise<void> = lightening;
self.onmessage = ({ data }: MessageEvent<MeshRequest>): void => {
  before = before.then(() => answer(data));
};

function answer(data: MeshRequest): void {
  if ('map' in data) {
    map = data.map;
    world.land = map && landOf(map);
    return;
  }
  if ('patch' in data) {
    world.applyPatch(data.patch);
    return;
  }
  if ('shallows' in data) {
    const { id, row, rows, notchDepth } = data.shallows;
    const heights = shallows(row, rows, notchDepth);
    scope.postMessage({ id, heights }, [heights.buffer as ArrayBuffer]);
    return;
  }
  const { id, params } = 'job' in data ? data.job : data.around;
  try {
    if ('around' in data) {
      const tile = map && buildRingTile(world, map, data.around.tile, params, data.around.fine);
      const out = tile && { whole: pack(tile.whole), rocky: tile.rocky, near: tile.near.map(({ name, geometry }) => ({ name, mesh: pack(geometry) })) };
      scope.postMessage({ id, tile: out }, out ? [out.whole, ...out.near.map((n) => n.mesh)].flatMap(buffers) : []);
      return;
    }
    const { cx, cz, lod, compact } = data.job;
    const full = buildSurfaceNetsChunk(world, cx, cz, params, false, lod);
    const g = full && compact ? lightened(full, 0.1, 0.2) : full;
    const mesh = g && pack(g);
    // As light as the first of them already: it stands in for it.
    if (mesh) mesh.lighter = compact ? [mesh.index, ...lighterLists(g, 1)] : lighterLists(g);
    scope.postMessage({ id, mesh }, mesh ? buffers(mesh) : []);
  } catch (err) {
    scope.postMessage({ id, error: err instanceof Error ? err.message : String(err) }, []);
  }
}

function shallows(row: number, rows: number, notchDepth: number): Float32Array {
  const out = new Float32Array(rows * AROUND_N);
  for (let k = 0; k < out.length; k++) {
    const [x, z] = [aroundAt(k % AROUND_N), aroundAt(row + Math.floor(k / AROUND_N))];
    if (Math.max(Math.abs(x), Math.abs(z)) >= AROUND_FROM) out[k] = world.evalSmoothWaterlineHeight(x, z, notchDepth);
  }
  return out;
}

function pack(g: BufferGeometry): PackedMesh {
  if (!g.boundingBox) g.computeBoundingBox();
  if (!g.boundingSphere) g.computeBoundingSphere();
  return {
    attributes: Object.entries(g.attributes).map(([name, a]) => ({ name, array: a.array as Float32Array | Uint8Array, itemSize: a.itemSize, normalized: a.normalized })),
    index: Uint32Array.from((g.getIndex() as BufferAttribute).array),
    box: [g.boundingBox!.min.toArray(), g.boundingBox!.max.toArray()],
    sphere: [g.boundingSphere!.center.toArray(), g.boundingSphere!.radius],
  };
}

const buffers = (m: PackedMesh): ArrayBuffer[] => [...new Set([...m.attributes.map((a) => a.array), m.index, ...(m.lighter ?? [])].map((a) => a.buffer as ArrayBuffer))];
