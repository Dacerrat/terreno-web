import type { TerrainSync } from '../core/TerrainSync.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { type DirtyBoundsXZ, SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import type { Ground } from './geology.js';
import type { History } from './History.js';
import { type Landform, type Shaped, shapeLandform } from './landforms.js';
import type { LandformReply, LandformRequest } from './landformWorker.js';

/** The key of the steps of the landform in hand: as long as it is the last one, it can still be changed. */
const IN_HAND = 'landform';

/**
 * Lays landforms on the ground. The last one stays in hand: it can be made taller, wider, rougher or drawn again another
 * way, always starting from the ground there was before it.
 */
export class Landscaper {
  /** Another landform is in hand, or none. */
  public onChange: () => void = () => {};
  private worker: Worker | null = null;
  private readonly waiting = new Map<number, (s: Shaped) => void>();
  private nextId = 0;
  private form: Landform | null = null;
  private wanted: Landform | null = null;
  private busy = false;
  private readonly world: KarstSDFWorld;
  private readonly sync: TerrainSync;
  private readonly history: History;

  constructor(world: KarstSDFWorld, sync: TerrainSync, history: History) {
    this.world = world;
    this.sync = sync;
    this.history = history;
    try {
      this.worker = new Worker(new URL('./landformWorker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = ({ data }: MessageEvent<LandformReply>) => {
        this.waiting.get(data.id)?.(data.shaped);
        this.waiting.delete(data.id);
      };
    } catch {
      // Without threads it is done here.
    }
  }

  /** What can still be changed: the last landform, unless something else was done after it. */
  public get inHand(): Landform | null {
    return this.form && this.history.last === IN_HAND ? this.form : null;
  }

  public get working(): boolean {
    return this.busy;
  }

  /** Leaves the last landform as it is and lays a new one. */
  public async lay(form: Landform): Promise<void> {
    if (this.busy) return;
    this.settle();
    await this.make(form);
  }

  /** The last landform with other values. While it is being made, only the last wish counts. */
  public async change(values: Partial<Landform>): Promise<void> {
    const now = this.wanted ?? this.inHand;
    if (!now) return;
    this.wanted = { ...now, ...values };
    if (this.busy) return;
    while (this.wanted) {
      const next: Landform = this.wanted;
      this.wanted = null;
      if (this.history.last !== IN_HAND) return;
      await this.make(next, true);
    }
  }

  /** The next one is another step. */
  public settle(): void {
    if (this.history.last === IN_HAND) this.history.seal();
    this.form = null;
    this.wanted = null;
  }

  private async make(form: Landform, again = false): Promise<void> {
    this.busy = true;
    this.onChange();
    try {
      const ground: Ground = {
        w: SDF_HMAP_RES,
        h: SDF_HMAP_RES,
        cell: SDF_WORLD_XZ / (SDF_HMAP_RES - 1),
        x0: -SDF_HALF_XZ,
        z0: -SDF_HALF_XZ,
        y: again ? this.history.groundBefore() : this.world.hmap.slice(),
      };
      const shaped = await this.shape(ground, form);
      const { w, h, y } = shaped.ground;
      // What there was under the one it takes the place of comes back first.
      const old = again ? this.history.undo() : null;
      const area = this.world.setGround(shaped.ix, shaped.iz, w, h, y);
      this.form = form;
      this.history.commit(area, IN_HAND);
      const dirty: DirtyBoundsXZ = old
        ? { minX: Math.min(old.minX, area.minX), maxX: Math.max(old.maxX, area.maxX), minZ: Math.min(old.minZ, area.minZ), maxZ: Math.max(old.maxZ, area.maxZ) }
        : area;
      const [x, z] = form.path[Math.floor(form.path.length / 2)];
      this.sync.markRegionDirty(dirty, x, z);
    } finally {
      this.busy = false;
      this.onChange();
    }
  }

  private shape(world: Ground, form: Landform): Promise<Shaped> {
    if (!this.worker) return Promise.resolve(shapeLandform(world, form));
    const request: LandformRequest = { id: this.nextId++, world, form };
    this.worker.postMessage(request, [world.y.buffer as ArrayBuffer]);
    return new Promise((resolve) => this.waiting.set(request.id, resolve));
  }
}
