import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { Stream } from './streams.js';
import { DELTA_NX, DELTA_NY, DELTA_NZ, type DirtyBoundsXZ, type KarstModifier, type KarstSkerryFootprint, SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';

/** A rectangle of columns of a grid, before and after. */
interface Block {
  ix: number;
  iz: number;
  nx: number;
  nz: number;
  before: Float32Array;
  after: Float32Array;
}

interface Step {
  bounds: DirtyBoundsXZ;
  ground: Block | null;
  volume: Block | null;
  paint: Block | null;
  modifiers: [KarstModifier[], KarstModifier[]];
  skerries: [KarstSkerryFootprint[], KarstSkerryFootprint[]];
  streams: [Stream[], Stream[]];
  /** Changes in a row to the same thing are a single step. */
  key: string;
}

const whole: DirtyBoundsXZ = { minX: -SDF_HALF_XZ, maxX: SDF_HALF_XZ, minZ: -SDF_HALF_XZ, maxZ: SDF_HALF_XZ };
const MOST_BYTES = 220e6;

const join = (a: DirtyBoundsXZ, b: DirtyBoundsXZ): DirtyBoundsXZ => ({
  minX: Math.min(a.minX, b.minX),
  maxX: Math.max(a.maxX, b.maxX),
  minZ: Math.min(a.minZ, b.minZ),
  maxZ: Math.max(a.maxZ, b.maxZ),
});

/**
 * Everything done to the ground, to undo it and do it again. It keeps the ground as it was after the last step, compares
 * with it when something has been done, and stores only the pieces that differ.
 */
export class History {
  /** What else changes along with each step: the streams, which open their way again. Returns the whole area. */
  public alongWith: (bounds: DirtyBoundsXZ) => DirtyBoundsXZ = (b) => b;
  /** Something to undo or to do again has come up, or is gone. */
  public onChange: () => void = () => {};
  private readonly done: Step[] = [];
  private undone: Step[] = [];
  private readonly ground: Float32Array;
  private readonly volume: Float32Array;
  private readonly paint: Float32Array;
  private modifiers: KarstModifier[] = [];
  private skerries: KarstSkerryFootprint[] = [];
  private streams: Stream[] = [];
  private readonly world: KarstSDFWorld;

  constructor(world: KarstSDFWorld) {
    this.world = world;
    this.ground = new Float32Array(world.hmap.length);
    this.volume = new Float32Array(world.deltaSDF.length);
    this.paint = new Float32Array(world.paint.data.length);
    this.forget();
  }

  public get canUndo(): boolean {
    return this.done.length > 0;
  }

  public get canRedo(): boolean {
    return this.undone.length > 0;
  }

  /** Key of the last step, if it is still in place. */
  public get last(): string {
    return this.done.at(-1)?.key ?? '';
  }

  /** The last step stays as it is: whatever comes next is another one. */
  public seal(): void {
    const s = this.done.at(-1);
    if (s) s.key = '';
  }

  /** Heights as they were before the last step. */
  public groundBefore(): Float32Array {
    const y = this.ground.slice();
    const s = this.done.at(-1);
    if (s) this.put(y, SDF_HMAP_RES, 1, s.ground, 'before');
    return y;
  }

  /** Another map, or another scene: there is no way back. */
  public forget(): void {
    this.done.length = 0;
    this.undone.length = 0;
    this.ground.set(this.world.hmap);
    this.volume.set(this.world.deltaSDF);
    this.paint.set(this.world.paint.data);
    this.modifiers = this.world.modifiers.slice();
    this.skerries = this.world.skerries.slice();
    this.streams = this.world.streams.slice();
    this.onChange();
  }

  /** Takes note of what has changed inside `bounds` since the last step. */
  public commit(bounds: DirtyBoundsXZ = whole, key = ''): void {
    let area = this.alongWith(bounds);
    const last = this.done.at(-1);
    if (key && last?.key === key) {
      this.done.pop();
      this.put(this.ground, SDF_HMAP_RES, 1, last.ground, 'before');
      this.put(this.volume, DELTA_NX, DELTA_NY, last.volume, 'before');
      this.put(this.paint, SDF_HMAP_RES, 1, last.paint, 'before');
      this.modifiers = last.modifiers[0];
      this.skerries = last.skerries[0];
      this.streams = last.streams[0];
      area = join(area, last.bounds);
    }
    const { world } = this;
    const ground = this.compare(this.ground, world.hmap, SDF_HMAP_RES, SDF_HMAP_RES, 1, area);
    const volume = this.compare(this.volume, world.deltaSDF, DELTA_NX, DELTA_NZ, DELTA_NY, area);
    const paint = this.compare(this.paint, world.paint.data, SDF_HMAP_RES, SDF_HMAP_RES, 1, area);
    const alike = <T>(a: T[], b: T[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    const same = alike(world.modifiers, this.modifiers) && alike(world.streams, this.streams);
    if (!ground && !volume && !paint && same) {
      this.onChange();
      return;
    }
    this.done.push({ bounds: area, ground, volume, paint, modifiers: [this.modifiers, world.modifiers.slice()], skerries: [this.skerries, world.skerries.slice()], streams: [this.streams, world.streams.slice()], key });
    this.modifiers = world.modifiers.slice();
    this.skerries = world.skerries.slice();
    this.streams = world.streams.slice();
    this.undone = [];
    const size = (s: Step): number => [s.ground, s.volume, s.paint].reduce((sum, b) => sum + (b?.before.byteLength ?? 0) * 2, 0);
    let bytes = this.done.reduce((sum, s) => sum + size(s), 0);
    while (this.done.length > 1 && bytes > MOST_BYTES) bytes -= size(this.done.shift()!);
    this.onChange();
  }

  /** Puts the ground back as it was before the last step. Returns the area that has changed. */
  public undo(): DirtyBoundsXZ | null {
    const s = this.done.pop();
    if (!s) return null;
    this.undone.push(s);
    this.restore(s, 'before');
    return s.bounds;
  }

  public redo(): DirtyBoundsXZ | null {
    const s = this.undone.pop();
    if (!s) return null;
    this.done.push(s);
    this.restore(s, 'after');
    return s.bounds;
  }

  private restore(s: Step, way: 'before' | 'after'): void {
    const { world } = this;
    if (s.ground) world.setGround(s.ground.ix, s.ground.iz, s.ground.nx, s.ground.nz, s.ground[way]);
    if (s.volume) world.setVolume(s.volume.ix, s.volume.iz, s.volume.nx, s.volume.nz, s.volume[way]);
    if (s.paint) {
      this.put(this.paint, SDF_HMAP_RES, 1, s.paint, way);
      world.planted(this.paint);
    }
    const i = way === 'before' ? 0 : 1;
    world.setThings(s.modifiers[i], s.skerries[i], s.streams[i]);
    this.put(this.ground, SDF_HMAP_RES, 1, s.ground, way);
    this.put(this.volume, DELTA_NX, DELTA_NY, s.volume, way);
    this.modifiers = s.modifiers[i];
    this.skerries = s.skerries[i];
    this.streams = s.streams[i];
    this.onChange();
  }

  /** `deep`: values in each column. */
  private put(to: Float32Array, width: number, deep: number, b: Block | null, way: 'before' | 'after'): void {
    if (!b) return;
    const row = b.nx * deep;
    for (let j = 0; j < b.nz; j++) to.set(b[way].subarray(j * row, (j + 1) * row), ((b.iz + j) * width + b.ix) * deep);
  }

  /** The smallest block that holds every difference between the ground there was and the one there is, or null. */
  private compare(was: Float32Array, is: Float32Array, width: number, rows: number, deep: number, area: DirtyBoundsXZ): Block | null {
    const at = (v: number, n: number, up: boolean): number => {
      const k = ((v + SDF_HALF_XZ) / SDF_WORLD_XZ) * (n - 1);
      return Math.min(n - 1, Math.max(0, up ? Math.ceil(k) + 2 : Math.floor(k) - 2));
    };
    const [a, b] = [at(area.minX, width, false), at(area.maxX, width, true)];
    let [x0, x1, z0, z1] = [width, -1, rows, -1];
    for (let j = at(area.minZ, rows, false); j <= at(area.maxZ, rows, true); j++) {
      const from = (j * width + a) * deep;
      const to = (j * width + b + 1) * deep;
      let first = from;
      while (first < to && was[first] === is[first]) first++;
      if (first === to) continue;
      let last = to - 1;
      while (was[last] === is[last]) last--;
      x0 = Math.min(x0, a + Math.floor((first - from) / deep));
      x1 = Math.max(x1, a + Math.floor((last - from) / deep));
      z0 = Math.min(z0, j);
      z1 = j;
    }
    if (x1 < 0) return null;
    const nx = x1 - x0 + 1;
    const nz = z1 - z0 + 1;
    const row = nx * deep;
    const block: Block = { ix: x0, iz: z0, nx, nz, before: new Float32Array(row * nz), after: new Float32Array(row * nz) };
    for (let j = 0; j < nz; j++) {
      const from = ((z0 + j) * width + x0) * deep;
      block.before.set(was.subarray(from, from + row), j * row);
      block.after.set(is.subarray(from, from + row), j * row);
    }
    this.put(was, width, deep, block, 'after');
    return block;
  }
}
