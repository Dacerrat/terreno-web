import type { TerrainSync } from '../core/TerrainSync.js';
import type { StreamWater } from '../scene/StreamWater.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { DirtyBoundsXZ } from '../sdf/karstTypes.js';
import { shapeStreams, type StreamStone } from './streamShapes.js';
import { carve, mend, newStream, type Stream, swell } from './streams.js';

const join = (a: DirtyBoundsXZ, b: DirtyBoundsXZ | null): DirtyBoundsXZ =>
  b ? { minX: Math.min(a.minX, b.minX), maxX: Math.max(a.maxX, b.maxX), minZ: Math.min(a.minZ, b.minZ), maxZ: Math.max(a.maxZ, b.maxZ) } : a;
const around = (x: number, z: number, r: number): DirtyBoundsXZ => ({ minX: x - r, maxX: x + r, minZ: z - r, maxZ: z + r });

/**
 * The streams of the map: where the water goes and what it does to the ground. When somebody works on the ground under one
 * of them, the water looks for another way and opens it.
 */
export class Waterways {
  /** The water is no longer drawn as it should. */
  private stale = true;
  private drawn: Stream[] = [];
  private readonly world: KarstSDFWorld;
  private readonly sync: TerrainSync;
  private readonly water: StreamWater;
  private readonly stones: (stones: StreamStone[]) => void;
  private readonly notch: () => number;

  constructor(world: KarstSDFWorld, sync: TerrainSync, water: StreamWater, stones: (stones: StreamStone[]) => void, notch: () => number) {
    this.world = world;
    this.sync = sync;
    this.water = water;
    this.stones = stones;
    this.notch = notch;
  }

  /** The stream that runs by a point. */
  private at(x: number, z: number): Stream | null {
    let best: Stream | null = null;
    let least = 1.6;
    for (const s of this.world.streams) {
      for (const p of s.stations) {
        const d = Math.hypot(p.x - x, p.z - z) - p.half;
        if (d < least) [least, best] = [d, s];
      }
    }
    return best;
  }

  /**
   * A stream from here to the sea, or the end of the one that runs here. Returns the area that changes; null when no water
   * can run from here.
   */
  public toggle(x: number, z: number, width: number): DirtyBoundsXZ | null {
    const { world } = this;
    const old = this.at(x, z);
    let area: DirtyBoundsXZ | null = null;
    if (old) {
      world.streams = world.streams.filter((s) => s !== old);
      // Those that ran into it have to go on by themselves.
      for (const s of world.streams) {
        const end = s.stations[s.stations.length - 1];
        if (old.stations.some((p) => Math.hypot(p.x - end.x, p.z - end.z) < p.half + 1)) area = join(around(end.x, end.z, 4), this.repair(s, around(end.x, end.z, 4), true));
      }
      area = area ?? around(x, z, 2);
    } else {
      if (world.sampleBaseHeight2D(x, z) < 0.4) return null;
      const born = newStream(world.hmap, { x, z, width }, world.streams);
      if (!born) return null;
      area = this.dig(born, () => true) ?? around(x, z, 2);
      world.streams = world.streams.map((s) => {
        const fed = swell(s, born);
        if (!fed) return s;
        area = join(area!, this.dig(fed.stream, (i) => i > fed.from));
        return fed.stream;
      });
      world.streams = [...world.streams, born];
    }
    area = join(area, this.retrace());
    this.sync.markRegionDirty(area, x, z);
    return area;
  }

  private dig(stream: Stream, which: (i: number) => boolean): DirtyBoundsXZ | null {
    this.world.revision++;
    return carve(this.world.hmap, stream.stations, which);
  }

  /** Mends a stream in an area, and puts what comes of it in its place. Returns what had to be dug. */
  private repair(stream: Stream, bounds: DirtyBoundsXZ, anyway = false): DirtyBoundsXZ | null {
    const { world } = this;
    const mended = mend(world.hmap, stream, world.streams.filter((s) => s !== stream), bounds, anyway);
    if (mended === stream) return null;
    world.streams = world.streams.flatMap((s) => (s === stream ? (mended ? [mended] : []) : [s]));
    if (!mended) return null;
    const whole = new Set(stream.stations);
    return this.dig(mended, (i) => !whole.has(mended.stations[i]));
  }

  /** Something has been done to the ground in this area: the streams open their way through it again. Returns all that changes. */
  public reopen(bounds: DirtyBoundsXZ): DirtyBoundsXZ {
    let area = bounds;
    if (this.world.streams.length > 0) {
      const m = 9;
      this.stale ||= this.world.streams.some((s) => s.stations.some((p) => p.x > bounds.minX - m && p.x < bounds.maxX + m && p.z > bounds.minZ - m && p.z < bounds.maxZ + m));
      for (const s of this.world.streams) area = join(area, this.repair(s, bounds));
      const before = this.world.streams;
      if (this.stale) area = join(area, this.retrace());
      this.stale ||= before !== this.world.streams;
      if (area !== bounds) this.sync.markRegionDirty(area, (bounds.minX + bounds.maxX) / 2, (bounds.minZ + bounds.maxZ) / 2);
    }
    return area;
  }

  /** Other streams run now, or none: beds and banks change with them. Returns the area where they do. */
  public retrace(): DirtyBoundsXZ | null {
    const area = this.world.wetBeds();
    this.stale ||= this.drawn !== this.world.streams;
    return area;
  }

  /** Every frame. `still`: nobody is sculpting and the ground is meshed as it is. */
  public update(still: boolean): void {
    const { world } = this;
    if (!still || !this.stale) return;
    this.stale = false;
    if (world.streams.length === 0 && this.drawn.length === 0) return;
    this.drawn = world.streams;
    const notch = this.notch();
    const shapes = shapeStreams(world.streams, world.hmap, (x, z) => world.evalTrueGroundHeight(x, z, notch));
    this.water.set(shapes);
    this.stones(shapes.stones);
  }
}
