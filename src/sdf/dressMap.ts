import { carve, newStream } from '../sculpt/streams.js';
import type { PlantKind } from '../core/state.js';
import { createArchModifierFromEndpoints, createSpireModifier } from './karstModifiers.js';
import type { KarstSDFWorld } from './KarstSDF.js';

/** What a map made by hand has besides its relief. Metres and radians. */
export interface MapExtras {
  /** Nobody farms here: no fields and no hedges. */
  wild?: boolean;
  /** Where the mainland lies, for the horizon: the way there and how far its shore is. */
  mainland?: { turn: number; far: number };
  /** x, y and z of both ends, height, thickness and opening. */
  arches?: [number, number, number, number, number, number, number, number, number][];
  /** x, y, z, turn, height, width, tilt and which of its shapes. */
  pillars?: [number, number, number, number, number, number, number, number][];
  /** Caves at the foot of a wall: x, y, z, the way the wall faces (x, y, z) and radius. */
  caves?: [number, number, number, number, number, number, number][];
  /** Springs: x, z and width of the stream. */
  springs?: [number, number, number][];
  /** What grows where it would not by itself: kind, x, z, radius and how much (0-1). */
  plants?: [PlantKind, number, number, number, number][];
}

/** Puts them on the ground of a map that has just been laid. */
export function dressMap(world: KarstSDFWorld, extras: MapExtras): void {
  for (const a of extras.arches ?? []) world.modifiers.push(createArchModifierFromEndpoints(...a));
  for (const p of extras.pillars ?? []) world.modifiers.push(createSpireModifier(...p));
  for (const c of extras.caves ?? []) world.placeGrottoFormation(...c);
  for (const [kind, x, z, radius, much] of extras.plants ?? []) world.paint.dab(kind, x, z, radius, much);
  for (const [x, z, width] of extras.springs ?? []) {
    const stream = newStream(world.hmap, { x, z, width }, world.streams);
    if (!stream) continue;
    carve(world.hmap, stream.stations);
    world.streams.push(stream);
  }
  world.revision++;
}
