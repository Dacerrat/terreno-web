// Meshes chunks away from the main thread, on a copy of the world that `MeshFarm` keeps up to date.
import type { BufferAttribute } from 'three';
import type { WorldPatch } from './KarstSDF.js';
import { KarstSDFWorld } from './KarstSDF.js';
import type { KarstSDFParams } from './karstTypes.js';
import { landOf, type RealMap } from './realMap.js';
import { buildSurfaceNetsChunk, type ChunkGeoLOD } from './SurfaceNetsMesher.js';

export interface MeshJob {
  id: number;
  cx: number;
  cz: number;
  params: KarstSDFParams;
  lod: ChunkGeoLOD;
}

export type MeshRequest = { map: RealMap | null } | { patch: WorldPatch } | { job: MeshJob };

export interface MeshReply {
  id: number;
  error?: string;
  /** Null when no surface crosses the chunk. */
  mesh?: {
    attributes: { name: string; array: Float32Array | Uint8Array; itemSize: number; normalized: boolean }[];
    index: Uint32Array;
    box: [min: number[], max: number[]];
    sphere: [center: number[], radius: number];
  } | null;
}

const world = new KarstSDFWorld(true);
const scope = self as unknown as { postMessage(m: MeshReply, transfer: Transferable[]): void };

self.onmessage = ({ data }: MessageEvent<MeshRequest>): void => {
  if ('map' in data) {
    world.land = data.map && landOf(data.map);
    return;
  }
  if ('patch' in data) {
    world.applyPatch(data.patch);
    return;
  }
  const { id, cx, cz, params, lod } = data.job;
  try {
    const g = buildSurfaceNetsChunk(world, cx, cz, params, false, lod);
    if (!g) {
      scope.postMessage({ id, mesh: null }, []);
      return;
    }
    const attributes = Object.entries(g.attributes).map(([name, a]) => ({
      name,
      array: a.array as Float32Array | Uint8Array,
      itemSize: a.itemSize,
      normalized: a.normalized,
    }));
    const index = (g.getIndex() as BufferAttribute).array as Uint32Array;
    const box = g.boundingBox!;
    const sphere = g.boundingSphere!;
    scope.postMessage(
      {
        id,
        mesh: {
          attributes,
          index,
          box: [box.min.toArray(), box.max.toArray()],
          sphere: [sphere.center.toArray(), sphere.radius],
        },
      },
      [...attributes.map((a) => a.array.buffer as ArrayBuffer), index.buffer as ArrayBuffer],
    );
  } catch (err) {
    scope.postMessage({ id, error: err instanceof Error ? err.message : String(err) }, []);
  }
};
