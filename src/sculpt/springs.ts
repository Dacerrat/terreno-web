import { RIVERS } from '../core/features.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import { lerp, ramp } from './geology.js';
import { carve, newStream, type Station, type Stream } from './streams.js';

const CELL = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);

/**
 * Lets the springs of a map run, or puts its rivers away, as `RIVERS` says. On, each spring finds its way to the sea and
 * digs its bed. Off, streams go back to being springs, which are saved with the scene, and the ground closes over their
 * beds. `former`: the ground of the map as it comes, if it is known.
 */
export function tendSprings(world: KarstSDFWorld, former: Float32Array | null): void {
  if (RIVERS && world.springs.length > 0) {
    for (const spring of world.springs) {
      const stream = newStream(world.hmap, spring, world.streams);
      if (!stream) continue;
      carve(world.hmap, stream.stations);
      world.streams = [...world.streams, stream];
    }
    world.springs = [];
  } else if (!RIVERS && world.streams.length > 0) {
    fillBeds(world.hmap, world.streams, former);
    world.springs = [...world.springs, ...world.streams.map((s) => s.spring)];
    world.streams = [];
  } else {
    return;
  }
  world.revision++;
}

/** Metres that somebody may have worked on a bed without the stream digging it again (see `intact` in streams.ts), and a bit. */
const SLACK = 0.45;

/** Whether the ground at a point `d` metres from a station is as `carve` left it, and not as it was. */
function dug(y: number, s: Station, d: number): boolean {
  if (s.fall === 2) return d < s.half + 1.5;
  const off = d - s.half - 0.2;
  // What was lower than the walls of the bed has stayed as it was.
  return off < 0 || (off < 5.8 && y > s.level + 0.05 + off * 0.5 + off * off * 0.13 - SLACK) || (off < 3 && y > s.level + 0.24 - Math.max(0, off - 1.5) * 0.7 - SLACK);
}

/**
 * Closes the ground over the beds of these streams, in place. Where nobody has worked on it since, it is again just as the
 * map brings it; where it has been raised or lowered, that goes on over the bed; and where nothing is left of the map, the
 * ground goes smoothly from one bank to the other.
 */
export function fillBeds(hmap: Float32Array, streams: Stream[], former: Float32Array | null): void {
  const N = SDF_HMAP_RES;
  // What was begun on a flat island has nothing to do with the map.
  if (former && hmap.reduce((n, y, k) => (y === former![k] ? n + 1 : n), 0) < hmap.length * 0.2) former = null;
  const order = new Map<number, number>();
  for (const { stations } of streams) {
    for (const s of stations) {
      if (s.pond) continue;
      const reach = s.half + 6;
      const from = (v: number): number => Math.max(1, Math.ceil((v - reach + SDF_HALF_XZ) / CELL));
      const to = (v: number): number => Math.min(N - 2, Math.floor((v + reach + SDF_HALF_XZ) / CELL));
      for (let b = from(s.z); b <= to(s.z); b++) {
        for (let a = from(s.x); a <= to(s.x); a++) {
          const k = b * N + a;
          if (!order.has(k) && dug(hmap[k], s, Math.hypot(-SDF_HALF_XZ + a * CELL - s.x, -SDF_HALF_XZ + b * CELL - s.z))) order.set(k, order.size);
        }
      }
    }
  }
  const cells = Int32Array.from(order.keys());
  // Each point's neighbours: another of them, or one of the ground around, that stays as it is.
  const beside = new Int32Array(cells.length * 4);
  const around: number[] = [];
  const rim = new Map<number, number>();
  cells.forEach((k, i) => {
    [k - 1, k + 1, k - N, k + N].forEach((o, q) => {
      let at = order.get(o) ?? rim.get(o);
      if (at === undefined) {
        rim.set(o, (at = cells.length + around.length));
        around.push(o);
      }
      beside[i * 4 + q] = at;
    });
  });
  /** What goes on smoothly over the bed from what there is around it. */
  const across = (read: (k: number) => number): Float64Array => {
    const u = new Float64Array(cells.length + around.length);
    around.forEach((k, i) => (u[cells.length + i] = read(k)));
    for (let turn = 0; turn < 160; turn++) {
      for (let i = 0; i < cells.length; i++) {
        const q = i * 4;
        u[i] += 1.8 * ((u[beside[q]] + u[beside[q + 1]] + u[beside[q + 2]] + u[beside[q + 3]]) / 4 - u[i]);
      }
    }
    return u;
  };
  const level = across((k) => hmap[k]);
  const moved = former && across((k) => hmap[k] - former[k]);
  const strange = former && across((k) => Math.abs(hmap[k] - former[k]));
  cells.forEach((k, i) => {
    hmap[k] = former && moved && strange ? lerp(level[i], former[k] + moved[i], ramp(6, 1.5, strange[i])) : level[i];
  });
}
