import type { BufferGeometry } from 'three';
import type { KarstSDFParams, KarstSDFWorld } from './KarstSDF.js';
import { firstLod } from './KarstTerrainMesh.js';
import { MeshFarm } from './MeshFarm.js';
import type { RealMap } from './realMap.js';
import { RING_TILES, type RingTile } from './ringTile.js';
import { CHUNK_COUNT_XZ } from './SurfaceNetsMesher.js';

/** The pieces of a ground under way, and what they are made of: for `KarstTerrainMesh.adopt`. */
export interface EarlyGround {
  map: RealMap;
  farm: MeshFarm;
  revision: number;
  pieces: Promise<BufferGeometry | null>[];
  /** The land around it. */
  tiles: Promise<RingTile | null>[];
}

/**
 * Has the threads mesh all of `world` before there is anything to draw it with: they would sit idle while the graphics
 * chip wakes up and the pictures arrive. Null without threads.
 */
export function meshEarly(world: KarstSDFWorld, map: RealMap, params: KarstSDFParams): EarlyGround | null {
  const farm = MeshFarm.create();
  if (!farm) return null;
  farm.setMap(map);
  const pieces = Array.from({ length: CHUNK_COUNT_XZ * CHUNK_COUNT_XZ }, (_, slot) => {
    const cz = Math.floor(slot / CHUNK_COUNT_XZ);
    const cx = slot - cz * CHUNK_COUNT_XZ;
    return farm.build(world, cx, cz, params, firstLod(world, cx, cz));
  });
  const tiles = Array.from({ length: RING_TILES }, (_, t) => farm.buildTile(world, t, params));
  // Whoever takes them deals with their failure.
  for (const p of [...pieces, ...tiles]) p.catch(() => {});
  return { map, farm, revision: world.revision, pieces, tiles };
}
