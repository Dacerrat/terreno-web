import { BufferAttribute, BufferGeometry } from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { KarstSDFWorld } from './KarstSDF.js';
import { type KarstSDFParams, PLANTED_BELT, SDF_HALF_XZ } from './karstTypes.js';
import { groundMask, hasRelief, type RealLand, type RealMap, RING_CHUNKS } from './realMap.js';
import { lightened } from './lighten.js';
import { bedCoords } from './rockBeds.js';
import { buildSurfaceNetsChunk, CHUNK_COUNT_XZ } from './SurfaceNetsMesher.js';

const CHUNK = (SDF_HALF_XZ * 2) / CHUNK_COUNT_XZ; // 48 m
const TILE = 4; // chunks per side of one mesh
const CELLS = 10; // grid cells per side of a plain chunk (4.8 m each)
const PER_SIDE = (CHUNK_COUNT_XZ + RING_CHUNKS * 2) / TILE;
/** Meshes that the land around the editable square is made of, itself included: those give null. */
export const RING_TILES = PER_SIDE * PER_SIDE;

export interface RingTile {
  whole: BufferGeometry;
  /** With cliffs in it. */
  rocky: boolean;
  /** Its chunks close to the square, for the plants that grow on them. */
  near: { name: string; geometry: BufferGeometry }[];
}

/**
 * One of the pieces of the land around the square, up to a kilometre: cliffs come from the square's own mesher. `fine`: as
 * detailed as those of the square, for when one flies over there.
 */
export function buildRingTile(world: KarstSDFWorld, map: RealMap, t: number, params: KarstSDFParams, fine = false): RingTile | null {
  const parts: BufferGeometry[] = [];
  const near: RingTile['near'] = [];
  const inSquare = (c: number): boolean => c >= 0 && c < CHUNK_COUNT_XZ;
  const belt = PLANTED_BELT / CHUNK;
  let rocky = false;
  for (let k = 0; k < TILE * TILE; k++) {
    const cx = (t % PER_SIDE) * TILE + (k % TILE) - RING_CHUNKS;
    const cz = Math.floor(t / PER_SIDE) * TILE + Math.floor(k / TILE) - RING_CHUNKS;
    if (inSquare(cx) && inSquare(cz)) continue;
    const cliffs = hasRelief(map, cx, cz);
    const part = cliffs ? buildSurfaceNetsChunk(world, cx, cz, params, false, fine ? 0 : 1) : plainChunk(world.land!, cx, cz);
    rocky ||= cliffs;
    if (!part) continue;
    parts.push(part);
    if (Math.min(cx, cz) >= -belt && Math.max(cx, cz) < CHUNK_COUNT_XZ + belt) near.push({ name: `Around_${cx}_${cz}`, geometry: part });
  }
  return parts.length > 0 ? { whole: fine ? lightened(mergeGeometries(parts), 0.05, 0.2) : lightened(mergeGeometries(parts), 0.15, 0.25), rocky, near } : null;
}

/** Ground without cliffs: a grid with the vertex data the terrain's rock material reads. Null in deep water. */
function plainChunk(land: RealLand, cx: number, cz: number): BufferGeometry | null {
  const side = CELLS + 1;
  const count = side * side;
  const pos = new Float32Array(count * 3);
  const nor = new Float32Array(count * 3);
  const strata = new Float32Array(count * 4);
  const curv = new Float32Array(count);
  const bed = { q: 0, u: 0, v: 0 };
  const r = 3.0;
  let top = -99;
  for (let k = 0; k < count; k++) {
    const x = -SDF_HALF_XZ + (cx + (k % side) / CELLS) * CHUNK;
    const z = -SDF_HALF_XZ + (cz + Math.floor(k / side) / CELLS) * CHUNK;
    const h = land.height(x, z);
    const e = land.height(x + r, z);
    const w = land.height(x - r, z);
    const s = land.height(x, z + r);
    const n = land.height(x, z - r);
    const gx = (e - w) / (2 * r);
    const gz = (s - n) / (2 * r);
    const len = 1 / Math.sqrt(1 + gx * gx + gz * gz);
    top = Math.max(top, h);
    pos.set([x, h, z], k * 3);
    nor.set([-gx * len, len, -gz * len], k * 3);
    curv[k] = Math.max(-0.5, Math.min(0.5, (h - (e + w + s + n) / 4) * 0.35));
    bedCoords(x, h, z, bed);
    strata.set([bed.q, bed.u, bed.v, groundMask(land, x, h, z)], k * 4);
  }
  // Deeper than this nobody sees the bottom.
  if (top < -9.5) return null;
  const idx = new Uint32Array(CELLS * CELLS * 6);
  for (let c = 0; c < CELLS * CELLS; c++) {
    const a = Math.floor(c / CELLS) * side + (c % CELLS);
    idx.set([a, a + side, a + 1, a + 1, a + side, a + side + 1], c * 6);
  }
  const geo = new BufferGeometry();
  geo.setAttribute('aStrata', new BufferAttribute(strata, 4));
  geo.setAttribute('position', new BufferAttribute(pos, 3));
  geo.setAttribute('normal', new BufferAttribute(nor, 3));
  geo.setAttribute('aCavityAO', new BufferAttribute(new Float32Array(count).fill(1), 1));
  geo.setAttribute('aCurvature', new BufferAttribute(curv, 1));
  geo.setAttribute('aPaint', new BufferAttribute(new Uint8Array(count * 4), 4, true));
  geo.setIndex(new BufferAttribute(idx, 1));
  return geo;
}
