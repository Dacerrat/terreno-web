import { Box3, type BufferGeometry, Color, type DirectionalLight, Frustum, Matrix4, Mesh, type PerspectiveCamera, Vector3 } from 'three';
import {
  atomicAdd,
  atomicStore,
  bool,
  float,
  Fn,
  If,
  instanceIndex,
  length,
  normalize,
  storage,
  uint,
  uniform,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { type ComputeNode, IndirectStorageBufferAttribute, StorageBufferAttribute, type WebGPURenderer } from 'three/webgpu';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';
import { LIGHT } from '../core/device.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import type { RealLand } from '../sdf/realMap.js';
import { uBladeReach } from '../terrain/landCover.js';
import {
  bladeMaterial,
  CLOSE,
  clumpShape,
  type GrassBuffers,
  type GrassLook,
  KEPT,
  MIDDLE,
  packClump,
  shareAt,
  shareNode,
  STALKS,
  stalkShape,
} from './grassBlades.js';
import { leanNode } from './wind.js';
import type { Paint } from '../sculpt/paint.js';
import { CELL, type Ground, growPage, PAGE, PAGES, readSoil, type Soil, sortTriangles, type Suitability } from './grassCells.js';
import { StillGroup } from '../core/StillGroup.js';

const CHUNK = 48;
const SIDE = CHUNK / CELL;
/** Cells along one side of the editable square. */
const ACROSS = Math.round((SDF_HALF_XZ * 2) / CELL);
/** Metres to the last blade; the painted tufts of ProceduralGrass start before it and go on from there. */
const REACH = LIGHT ? 66 : 92;
/** Pages the GPU has room for, 8 KB each. Clump numbers have to fit in CLUMP_BITS. */
const POOL = LIGHT ? 1550 : 2900;
/** Milliseconds a frame may spend on new grass, and while there is none around the camera. */
const BUDGET = 2.2;
const BUDGET_EMPTY = 7;
/** Seconds it takes to grow back where the ground was sculpted. */
const REGROW = 0.9;

interface Cell {
  x: number;
  z: number;
  soil: Soil | null;
  /** Pages of the pool it uses, the first ones of its clumps first, and how many of them are up to date. */
  pages: number[];
  ready: number;
  stale: boolean;
  /** Being sculpted: nothing to see until it is planted again. */
  hidden: boolean;
  /** 0-1, how far it has grown back. */
  grown: number;
  d: number;
  need: number;
}

/**
 * Blades of grass, one by one, for some sixty metres around the camera on the meadows and fields of real maps.
 *
 * The CPU only decides where each clump stands, by cells of 6 m, when the camera gets near them. Every frame the GPU goes
 * through the clumps, keeps those in view, fewer and wider with distance, and draws them with one of three shapes.
 */
export class NearGrass {
  /** What was planted by hand. */
  public paint: Paint | null = null;
  public readonly group = new StillGroup();
  /** Metres to where the blades end now: less than REACH while cells are still being planted. */
  public readonly uReach = uBladeReach;
  private readonly uDensity = uniform(1);
  private readonly uWider = uniform(0.001);
  private readonly uSunLight = uniform(new Color(0, 0, 0));
  private readonly uView = uniform(new Matrix4());
  private readonly uEye = uniform(new Vector3());

  private land: RealLand | null = null;
  private readonly ground = new Map<string, Ground>();
  private readonly cells = new Map<number, Cell>();
  private readonly free: number[] = [];

  private readonly place = new StorageBufferAttribute(new Float32Array(POOL * PAGE * 4), 4);
  private readonly look = new StorageBufferAttribute(new Uint32Array(POOL * PAGE * 4), 4);
  /** For every page in view: its number, and how many clumps it has with how far they have grown back. */
  private readonly inView = new StorageBufferAttribute(new Uint32Array(POOL * 2), 2);
  private readonly draws: IndirectStorageBufferAttribute;
  private readonly reset: ComputeNode;
  private readonly cull: ComputeNode;
  private readonly frustum = new Frustum();
  private readonly box = new Box3();
  private readonly lastEye = new Vector3(Infinity, 0, 0);
  private wanted: Cell[] = [];
  /** Metres it may reach, for comparing it with what lies beyond. */
  public limit = REACH;

  constructor(
    base: Omit<GrassLook, 'uReach' | 'uDensity' | 'uWider' | 'uSunLight'>,
    private readonly suitability: Suitability,
  ) {
    this.group.name = 'NearGrass';
    for (let p = POOL - 1; p >= 0; p--) this.free.push(p);
    const grassLook = {
      ...base,
      uReach: this.uReach as unknown as Node<'float'>,
      uDensity: this.uDensity as unknown as Node<'float'>,
      uWider: this.uWider as unknown as Node<'float'>,
      uSunLight: this.uSunLight as unknown as Node<'vec3'>,
    };

    const shapes: [BufferGeometry, 'blades' | 'single' | 'stalks'][] = [
      [clumpShape(KEPT * 2, [0, 0.3, 0.58, 0.82]), 'blades'],
      [clumpShape(KEPT, [0, 0.52]), 'blades'],
      [clumpShape(KEPT - 1, [0]), 'single'],
      [stalkShape(), 'stalks'],
    ];
    const args = new Uint32Array(shapes.length * 5);
    shapes.forEach(([g], k) => (args[k * 5] = g.index!.count));
    this.draws = new IndirectStorageBufferAttribute(args, 1);
    const lists = shapes.map(() => new StorageBufferAttribute(new Uint32Array(POOL * PAGE), 1));

    const place = storage(this.place, 'vec4', POOL * PAGE);
    const look = storage(this.look, 'uvec4', POOL * PAGE);
    shapes.forEach(([shape, kind], k) => {
      const buffers = {
        place: place.toReadOnly(),
        look: look.toReadOnly(),
        drawn: storage(lists[k], 'uint', POOL * PAGE).toReadOnly(),
      } as unknown as GrassBuffers;
      shape.setIndirect(this.draws, k * 20);
      const mesh = new Mesh(shape, bladeMaterial(grassLook, buffers, kind));
      mesh.frustumCulled = false;
      mesh.receiveShadow = true;
      mesh.renderOrder = -1;
      mesh.layers.set(ROCK_DETAIL_LAYER);
      this.group.add(mesh);
    });
    this.group.visible = false;

    const counts = storage(this.draws, 'uint', args.length).toAtomic();
    this.reset = Fn(() => {
      shapes.forEach((_, k) => atomicStore(counts.element(uint(k * 5 + 1)), uint(0)));
    })().compute(1);

    const inView = storage(this.inView, 'uvec2', POOL).toReadOnly();
    const drawn = lists.map((l) => storage(l, 'uint', POOL * PAGE));
    this.cull = Fn(() => {
      const me = instanceIndex as unknown as Node<'uint'>;
      const page = inView.element(me.div(uint(PAGE))).toVar() as unknown as Node<'uvec2'>;
      const i = me.mod(uint(PAGE));
      If(i.lessThan(page.y.bitAnd(uint(0xffff))), () => {
        const id = page.x.mul(uint(PAGE)).add(i).toVar();
        const at = place.toReadOnly().element(id).toVar() as unknown as Node<'vec4'>;
        const d = length(at.xyz.sub(this.uEye as unknown as Node<'vec3'>)).toVar();
        const clip = (this.uView as unknown as Node<'mat4'>).mul(vec4(at.x, at.y.add(0.2), at.z, 1.0)).toVar() as unknown as Node<'vec4'>;
        const edge = clip.w.add(1.4);
        const seen = clip.w.greaterThan(-0.6).and(clip.x.abs().lessThan(edge)).and(clip.y.abs().lessThan(edge));
        If(at.w.lessThan(shareNode(d, grassLook)).and(seen), () => {
          const packed = packClump(id, leanNode(at.xz, normalize(grassLook.uWindDir), at.w), float(page.y.shiftRight(uint(16))).div(255.0)).toVar() as Node<'uint'>;
          const list = (k: number): void => {
            const n = atomicAdd(counts.element(uint(k * 5 + 1)), uint(1)) as unknown as Node<'uint'>;
            drawn[k].element(n).assign(packed);
          };
          If(d.lessThan(CLOSE), () => list(0))
            .ElseIf(d.lessThan(MIDDLE), () => list(1))
            .Else(() => list(2));
          const seeds = look.toReadOnly().element(id).w.shiftRight(uint(16)).bitAnd(uint(255));
          If(bool(d.lessThan(STALKS)).and(seeds.greaterThan(uint(0))), () => list(3));
        });
      });
    })().computeKernel([64]);
  }

  public setLand(land: RealLand | null): void {
    this.land = land;
    this.clear();
  }

  public setDensity(density: number): void {
    this.uDensity.value = density;
  }

  public clear(): void {
    this.ground.clear();
    for (const cell of this.cells.values()) this.release(cell);
    this.cells.clear();
    this.wanted = [];
    this.lastEye.x = Infinity;
    this.uReach.value = 0;
  }

  /** A chunk of the editable square was meshed: its grass is planted again there, a little per frame. */
  public setGround(mesh: Mesh): void {
    if (!this.land) return;
    const [, cx, cz] = mesh.name.split('_').map(Number);
    this.ground.set(`${cx},${cz}`, sortTriangles(mesh.geometry, -SDF_HALF_XZ + cx * CHUNK, -SDF_HALF_XZ + cz * CHUNK));
    for (const cell of this.cells.values()) {
      if (Math.floor(cell.x / SIDE) === cx && Math.floor(cell.z / SIDE) === cz) cell.stale = true;
    }
  }

  /** The ground is moving there: no grass until it settles. */
  public disturb(bounds: { minX: number; maxX: number; minZ: number; maxZ: number }): void {
    for (const cell of this.cells.values()) {
      const x = cell.x * CELL - SDF_HALF_XZ;
      const z = cell.z * CELL - SDF_HALF_XZ;
      if (x + CELL < bounds.minX || x > bounds.maxX || z + CELL < bounds.minZ || z > bounds.maxZ) continue;
      cell.hidden = true;
      cell.grown = 0;
    }
  }

  /** Once per frame, after the camera has moved and before the scene is drawn. */
  public update(camera: PerspectiveCamera, renderer: WebGPURenderer, sun: DirectionalLight, dt: number): void {
    const eye = camera.position;
    const over = this.land ? eye.y - this.land.height(eye.x, eye.z) : Infinity;
    this.group.visible = over < REACH + 25;
    if (!this.group.visible) {
      this.uReach.value = REACH;
      return;
    }
    camera.updateMatrixWorld();
    (this.uView.value as Matrix4).multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.uView.value as Matrix4, camera.coordinateSystem, camera.reversedDepth);
    (this.uEye.value as Vector3).copy(eye);
    (this.uSunLight.value as Color).copy(sun.color).multiplyScalar(sun.intensity);

    // A little over a pixel, whatever the window and the lens.
    const pixel = (2 * Math.tan((camera.fov * Math.PI) / 360)) / (renderer.domElement.height || 1080);
    this.uWider.value = Math.min(0.0017, Math.max(0.0009, pixel * 1.35));

    if (eye.distanceToSquared(this.lastEye) > 1) this.lookAround(eye);
    this.plant(eye, dt);

    const list = this.inView.array as Uint32Array;
    let pages = 0;
    for (const cell of this.wanted) {
      if (cell.hidden || cell.ready === 0 || !cell.soil || !this.inFrustum(cell)) continue;
      const use = Math.min(cell.ready, cell.need);
      const grown = Math.round(cell.grown * 255);
      for (let p = 0; p < use; p++) {
        list[pages * 2] = cell.pages[p];
        list[pages * 2 + 1] = Math.min(PAGE, cell.soil.count - p * PAGE) | (grown << 16);
        pages++;
      }
    }
    renderer.compute(this.reset);
    if (pages === 0) return;
    this.inView.clearUpdateRanges();
    this.inView.addUpdateRange(0, pages * 2);
    this.inView.needsUpdate = true;
    renderer.compute(this.cull, [(pages * PAGE) / 64, 1, 1]);
  }

  private inFrustum(cell: Cell): boolean {
    const x = cell.x * CELL - SDF_HALF_XZ;
    const z = cell.z * CELL - SDF_HALF_XZ;
    this.box.min.set(x - 1, cell.soil!.minY - 0.3, z - 1);
    this.box.max.set(x + CELL + 1, cell.soil!.maxY + 1.4, z + CELL + 1);
    return this.frustum.intersectsBox(this.box);
  }

  /** Which cells are within reach, nearest first. Those left behind give their pages back. */
  private lookAround(eye: Vector3): void {
    this.lastEye.copy(eye);
    const span = Math.ceil(REACH / CELL);
    const cx = Math.floor((eye.x + SDF_HALF_XZ) / CELL);
    const cz = Math.floor((eye.z + SDF_HALF_XZ) / CELL);
    this.wanted = [];
    for (const cell of this.cells.values()) cell.d = Infinity;
    for (let z = Math.max(0, cz - span); z <= Math.min(ACROSS - 1, cz + span); z++) {
      for (let x = Math.max(0, cx - span); x <= Math.min(ACROSS - 1, cx + span); x++) {
        const key = z * ACROSS + x;
        const known = this.cells.get(key);
        const x0 = x * CELL - SDF_HALF_XZ;
        const z0 = z * CELL - SDF_HALF_XZ;
        const dx = Math.max(x0 - eye.x, 0, eye.x - x0 - CELL);
        const dz = Math.max(z0 - eye.z, 0, eye.z - z0 - CELL);
        const level = known?.soil ? Math.max(known.soil.minY - eye.y, 0, eye.y - known.soil.maxY) : Math.max(0, Math.abs(eye.y - this.land!.height(x0 + CELL / 2, z0 + CELL / 2)) - 3);
        const d = Math.hypot(dx, dz, Number.isFinite(level) ? level : 0);
        if (d > REACH) continue;
        const cell = known ?? { x, z, soil: null, pages: [], ready: 0, stale: true, hidden: false, grown: 1, d, need: 1 };
        if (!known) this.cells.set(key, cell);
        cell.d = d;
        this.wanted.push(cell);
      }
    }
    this.wanted.sort((a, b) => a.d - b.d);
    for (const [key, cell] of this.cells) {
      if (cell.d < Infinity) continue;
      const far = Math.hypot((cell.x + 0.5) * CELL - SDF_HALF_XZ - eye.x, (cell.z + 0.5) * CELL - SDF_HALF_XZ - eye.z);
      if (far < REACH + 14 && this.free.length > PAGES * 8) continue;
      this.release(cell);
      this.cells.delete(key);
    }
  }

  private plant(eye: Vector3, dt: number): void {
    // Frames that take longer can spare longer.
    const until = performance.now() + (this.uReach.value < REACH * 0.5 ? BUDGET_EMPTY : BUDGET * Math.min(3, Math.max(1, dt * 60)));
    let bare = REACH;
    let waiting = false;
    for (const round of [0, 1]) {
      for (const cell of this.wanted) {
        if (round === 0) {
          if (cell.stale && !waiting) waiting = !this.read(cell);
          if (!cell.stale && cell.hidden && cell.ready > 0) cell.hidden = false;
          if (!cell.hidden && cell.grown < 1) cell.grown = Math.min(1, cell.grown + dt / REGROW);
        }
        const count = cell.soil?.count ?? 0;
        cell.need = Math.max(1, Math.ceil((Math.min(1, shareAt(cell.d, this.uWider.value as number, this.uDensity.value as number) * 1.06) * count) / PAGE));
        // First everything gets its first page, then the near ones the rest.
        const goal = round === 0 ? 1 : cell.need;
        while (!waiting && !cell.stale && count > 0 && cell.ready < goal) {
          if (!this.addPage(cell)) break;
          waiting = performance.now() > until;
        }
        if (round === 0 && !cell.hidden && (cell.stale ? cell.ready === 0 : count > 0 && cell.ready === 0)) bare = Math.min(bare, cell.d);
        if (performance.now() > until) waiting = true;
      }
    }
    // Where blades are still missing, the painted tufts stand in for them.
    const target = Math.min(bare, this.limit);
    const now = this.uReach.value as number;
    this.uReach.value = target < now ? Math.max(target, now - 220 * dt) : Math.min(target, now + 70 * dt);
  }

  /** Looks at the ground of a cell. False if there is none yet. */
  private read(cell: Cell): boolean {
    const ground = this.ground.get(`${Math.floor(cell.x / SIDE)},${Math.floor(cell.z / SIDE)}`);
    cell.stale = false;
    if (!ground) {
      this.release(cell);
      cell.soil = null;
      return true;
    }
    cell.soil = readSoil(ground, this.land!, this.paint, this.suitability, cell.x, cell.z);
    cell.ready = 0;
    if (cell.soil.count === 0) this.release(cell);
    return true;
  }

  private addPage(cell: Cell): boolean {
    let page = cell.pages[cell.ready];
    if (page === undefined) {
      const next = this.free.pop();
      if (next === undefined) return false;
      page = next;
      cell.pages.push(page);
    }
    const n = growPage(cell.soil!, cell.ready, this.suitability, this.place.array as Float32Array, this.look.array as Uint32Array, page * PAGE);
    for (const buffer of [this.place, this.look]) {
      buffer.addUpdateRange(page * PAGE * 4, n * 4);
      buffer.needsUpdate = true;
    }
    cell.ready++;
    return true;
  }

  private release(cell: Cell): void {
    this.free.push(...cell.pages);
    cell.pages = [];
    cell.ready = 0;
  }

  /** Clumps kept on the GPU now, and pages still free (for measuring). */
  public get stats(): { cells: number; clumps: number; free: number; reach: number } {
    let clumps = 0;
    for (const c of this.cells.values()) if (c.soil) clumps += Math.min(c.soil.count, c.ready * PAGE);
    return { cells: this.cells.size, clumps, free: this.free.length, reach: this.uReach.value as number };
  }
}
