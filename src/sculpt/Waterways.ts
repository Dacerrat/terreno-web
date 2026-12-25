import type { TerrainSync } from '../core/TerrainSync.js';
import type { StreamWater } from '../scene/StreamWater.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { DirtyBoundsXZ } from '../sdf/karstTypes.js';
import { LIGHT } from '../core/device.js';
import type { KarstTerrainMesh } from '../sdf/KarstTerrainMesh.js';
import { basinOf, FINE, metresAt, SIDE } from './flow.js';
import type { FlowReply, FlowRequest } from './flowWorker.js';
import { shapeStreams, type StreamShapes, type StreamStone } from './streamShapes.js';
import { carve, meets, mend, newStream, type Stream, swell } from './streams.js';

/** Pictures between one look and the next at whether the ground is still drawn as it was. */
const LOOKS = 40;
/** Milliseconds between one time the water is let run and the next, while the ground keeps changing by itself. */
const REST = 2500;

const join = (a: DirtyBoundsXZ, b: DirtyBoundsXZ | null): DirtyBoundsXZ =>
  b ? { minX: Math.min(a.minX, b.minX), maxX: Math.max(a.maxX, b.maxX), minZ: Math.min(a.minZ, b.minZ), maxZ: Math.max(a.maxZ, b.maxZ) } : a;
const around = (x: number, z: number, r: number): DirtyBoundsXZ => ({ minX: x - r, maxX: x + r, minZ: z - r, maxZ: z + r });

/** Streams that run into each other, and what there is to draw of them. */
interface Catchment {
  streams: Stream[];
  /** Pieces of the ground they run over, and what those looked like when the water was let run. */
  pieces: Set<number>;
  shape: string;
  shapes: StreamShapes;
}

/** Streams sorted by the water they share. */
function together(streams: Stream[]): Stream[][] {
  const groups: Stream[][] = [];
  for (const s of streams) {
    const linked = groups.filter((g) => g.some((o) => meets(o, s) >= 0 || meets(s, o) >= 0));
    for (const g of linked) groups.splice(groups.indexOf(g), 1);
    groups.push([...linked.flat(), s]);
  }
  return groups;
}

/**
 * The streams of the map: where the water goes and what it does to the ground. When somebody works on the ground under one
 * of them, the water looks for another way and opens it.
 */
export class Waterways {
  /** The water is no longer drawn as it should. */
  private stale = true;
  /** The streams that are drawn, as far as they have to do with each other. */
  private drawn: Catchment[] = [];
  /** Those there were the last time anybody looked. */
  private seen: Stream[] = [];
  private looks = 0;
  private ranAt = -Infinity;
  private worker: Worker | null | undefined;
  private running: Promise<void> | null = null;
  private readonly world: KarstSDFWorld;
  private readonly terrain: KarstTerrainMesh;
  private readonly sync: TerrainSync;
  private readonly water: StreamWater;
  private readonly stones: (stones: StreamStone[]) => void;
  private readonly notch: () => number;

  constructor(world: KarstSDFWorld, terrain: KarstTerrainMesh, sync: TerrainSync, water: StreamWater, stones: (stones: StreamStone[]) => void, notch: () => number) {
    this.world = world;
    this.terrain = terrain;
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
        if (meets(old, s) >= 0) area = join(around(end.x, end.z, 4), this.repair(s, around(end.x, end.z, 4), true));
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
    this.stale ||= this.seen !== this.world.streams;
    this.seen = this.world.streams;
    return area;
  }

  /** Every frame. `still`: nobody is sculpting and the ground is meshed as it is. */
  public update(still: boolean): void {
    if (!still || this.running) return;
    if (!this.stale && this.drawn.length > 0 && ++this.looks % LOOKS === 0 && performance.now() - this.ranAt > REST) this.stale = this.drawn.some((c) => this.terrain.shapeOf(c.pieces) !== c.shape);
    if (!this.stale) return;
    this.stale = false;
    this.running = this.flow()
      .catch((err) => console.warn('[TerrenoWeb] El agua no corre:', err))
      .then(() => {
        this.running = null;
        this.ranAt = performance.now();
      });
  }

  /** Until the water that is on its way is drawn. */
  public async settled(): Promise<void> {
    await this.running;
  }

  /** Lets the water run over the ground as it is drawn, wherever it is not running already, and draws what comes of it. */
  private async flow(): Promise<void> {
    const { world, terrain } = this;
    const before = this.drawn;
    const now: Catchment[] = [];
    const show = (): void => {
      this.drawn = now.slice();
      const all = now.map((c) => c.shapes);
      this.water.set(all);
      this.stones(all.flatMap((s) => s.stones));
      const cleared = world.paint.setSoaked(all.map((s) => s.soaked));
      if (cleared) this.sync.replant(cleared);
    };
    const news: Stream[][] = [];
    for (const streams of together(world.streams)) {
      const same = before.find((c) => c.streams.length === streams.length && c.streams.every((s, i) => s === streams[i]) && terrain.shapeOf(c.pieces) === c.shape);
      if (same) now.push(same);
      else news.push(streams);
    }
    if (news.length === 0 && now.length === before.length) return;
    // What no longer runs is gone at once, unless something else is about to take its place.
    if (news.length === 0) show();
    for (const streams of news) {
      const basin = basinOf(streams, world.hmap);
      const pieces = new Set<number>();
      for (const key of basin.keys) pieces.add(terrain.pieceAt(metresAt(key % SIDE), metresAt(Math.floor(key / SIDE))));
      const shape = terrain.shapeOf(pieces);
      const ground = terrain.drawnHeights(basin.keys, SIDE, FINE, this.aboutHowHigh(basin.keys));
      now.push({ streams, pieces, shape, shapes: await this.shapes({ streams, basin, ground, plain: LIGHT }) });
      show();
    }
  }

  /** Height of the ground every few metres, which is enough to tell it from an arch over it. */
  private aboutHowHigh(keys: Int32Array): Float32Array {
    const notch = this.notch();
    const known = new Map<number, number>();
    return Float32Array.from(keys, (key) => {
      const [a, b] = [Math.round((key % SIDE) / 4), Math.round(Math.floor(key / SIDE) / 4)];
      const at = b * SIDE + a;
      let y = known.get(at);
      if (y === undefined) known.set(at, (y = this.world.evalTrueGroundHeight(metresAt(a * 4), metresAt(b * 4), notch)));
      return y;
    });
  }

  private shapes(request: FlowRequest): Promise<StreamShapes> {
    if (this.worker === undefined) {
      try {
        this.worker = new Worker(new URL('./flowWorker.ts', import.meta.url), { type: 'module' });
      } catch {
        this.worker = null; // Without threads it is done here.
      }
    }
    const { worker } = this;
    if (!worker) return Promise.resolve(shapeStreams(request.streams, request.basin, request.ground, request.plain));
    return new Promise((resolve, reject) => {
      worker.onmessage = ({ data }: MessageEvent<FlowReply>) => (data.shapes ? resolve(data.shapes) : reject(new Error(data.error)));
      worker.onerror = (e) => reject(new Error(e.message || 'flow worker'));
      worker.postMessage(request);
    });
  }
}
