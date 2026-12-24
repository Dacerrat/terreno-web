import { type Box3, BufferAttribute, BufferGeometry, type Camera, Frustum, type Material, Matrix4, Mesh, Sphere, Vector3 } from 'three';
import { MeshBasicNodeMaterial, type WebGPURenderer } from 'three/webgpu';
import { DETAIL, LIGHT } from '../core/device.js';
import type { PiecedMesh, Pieces } from '../core/pieces.js';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';

/** As in the WebGPU standard: what a buffer is for. */
const [COPY_SRC, COPY_DST, INDEX, VERTEX] = [4, 8, 16, 32];

/** Room for each piece to grow where it is while it is sculpted, and in the whole for new ones: phones add detail as they go. */
const SPARE = 1.12;
const ROOM = LIGHT ? 1.5 : 1.2;
/** Metres from the camera to the middle of a piece where it changes to the plainer rock, and back. */
const TO_FAR = 180 * DETAIL;
const TO_NEAR = 166 * DETAIL;

/**
 * Metres to the nearest point of a piece from which each of its lighter lists of triangles does (see `lighterLists`): by
 * then what they stray is about a pixel.
 */
const LIGHTER_FROM = [110, 260];
/** The mirror of the sea is a third of the size and never still. */
const LIGHTEST_IN_MIRROR = 120;

interface Lot {
  at: number;
  size: number;
}

/** Stretches of a buffer: in use, and free ones to give out. */
class Lots {
  private readonly free: Lot[];

  constructor(total: number) {
    this.free = [{ at: 0, size: total }];
  }

  public take(size: number): Lot | null {
    const i = this.free.findIndex((l) => l.size >= size);
    if (i < 0) return null;
    const from = this.free[i];
    const lot = { at: from.at, size };
    from.at += size;
    from.size -= size;
    if (from.size === 0) this.free.splice(i, 1);
    return lot;
  }

  public give(lot: Lot): void {
    let i = this.free.findIndex((l) => l.at > lot.at);
    if (i < 0) i = this.free.length;
    this.free.splice(i, 0, { ...lot });
    for (const k of [i, i - 1]) {
      const [a, b] = [this.free[k], this.free[k + 1]];
      if (a && b && a.at + a.size === b.at) {
        a.size += b.size;
        this.free.splice(k + 1, 1);
      }
    }
  }
}

interface Piece {
  geometry: BufferGeometry;
  verts: Lot;
  /** All its lists, one after another, and where each begins. */
  index: Lot;
  starts: number[];
  near: boolean;
  /** The list for the picture on screen, and the shadows with it: another would throw shadows on the first. */
  level: number;
}

const listsOf = (g: BufferGeometry): Uint32Array[] => [g.index!.array as Uint32Array, ...((g.userData.lighter as Uint32Array[] | undefined) ?? [])];
/** Some of them are the same one again. */
const lengthOf = (g: BufferGeometry): number => [...new Set(listsOf(g))].reduce((n, l) => n + l.length, 0);

/**
 * All the pieces of ground in one set of buffers: three meshes instead of hundreds. Which pieces each of them draws is
 * looked up for every picture: the one on screen, the shadows and the mirror of the sea.
 */
export class GroundBatch {
  /** The ground in full detail, and as it is from some way off. */
  public readonly near: PiecedMesh;
  public readonly far: PiecedMesh;
  /**
   * Only how far it is, drawn first: whatever is behind something else is then never worked out. Not on phones, whose chips
   * see to that by themselves.
   */
  public readonly depth: PiecedMesh;
  private readonly shown: PiecedMesh[];

  private readonly pieces: (Piece | undefined)[];
  /** New shapes for these pieces, not yet on the graphics chip. */
  private readonly fresh = new Map<number, BufferGeometry | null>();
  private geometry = new BufferGeometry();
  private verts = new Lots(0);
  private index = new Lots(0);
  private eye: Camera | null = null;

  private readonly frustum = new Frustum();
  private readonly toClip = new Matrix4();
  private readonly seen: number[] = [];
  private readonly away: Float64Array;

  constructor(private readonly slots: number) {
    this.pieces = new Array(slots);
    this.away = new Float64Array(slots);
    const list = (): Pieces => ({ count: 0, first: new Uint32Array(slots), size: new Uint32Array(slots), base: new Uint32Array(slots) });
    const shadow = (camera: Camera): boolean => (camera as unknown as { isOrthographicCamera?: boolean }).isOrthographicCamera === true;
    const make = (name: string, material: Material | undefined, pick: (camera: Camera) => 'all' | 'near' | 'far' | null): PiecedMesh => {
      const mesh = Object.assign(new Mesh(this.geometry, material), { pieces: list() });
      mesh.name = name;
      mesh.visible = false;
      mesh.frustumCulled = false;
      mesh.raycast = () => {};
      mesh.onBeforeRender = (_renderer, _scene, camera) => this.gather(mesh.pieces, camera, pick(camera), camera !== this.eye && !shadow(camera));
      return mesh;
    };
    this.near = make('GroundNear', undefined, (c) => (c === this.eye ? 'near' : shadow(c) ? 'all' : null));
    this.far = make('GroundFar', undefined, (c) => (c === this.eye ? 'far' : 'all'));
    this.near.castShadow = true;
    this.near.receiveShadow = this.far.receiveShadow = true;
    // A hair further away than it is: what is drawn over it afterwards may differ from it in the last digit.
    const only = new MeshBasicNodeMaterial({ colorWrite: false, fog: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 4 });
    this.depth = make('GroundDepth', only, (c) => (c === this.eye ? 'all' : null));
    // Its colours come last, after the plants and stones that cover much of it.
    this.depth.renderOrder = -1;
    this.near.renderOrder = 0.4;
    this.far.renderOrder = 0.5;
    this.shown = LIGHT ? [this.near, this.far] : [this.near, this.far, this.depth];
    // The mirror of the sea makes do with the plainer rock.
    this.depth.layers.set(ROCK_DETAIL_LAYER);
    this.near.layers.set(ROCK_DETAIL_LAYER);
  }

  public setMaterials(near: Material, far: Material): void {
    this.near.material = near;
    this.far.material = far;
  }

  /** Before there is any ground: enough of it for the driver to start on its code. `like` has what each point carries. */
  public standIn(renderer: WebGPURenderer, like: BufferGeometry): void {
    this.makeRoom(renderer, like);
    for (const m of this.shown) m.visible = true;
  }

  /** The shape of a piece from now on, or null for none. */
  public put(slot: number, geometry: BufferGeometry | null): void {
    this.fresh.set(slot, geometry);
  }

  /** Once per picture, before it: takes in the new shapes, and sorts out what is near `camera`. */
  public update(renderer: WebGPURenderer, camera: Camera & { position: Vector3 }): void {
    this.eye = camera;
    if (this.fresh.size > 0) this.takeIn(renderer);
    const p = camera.position;
    for (const piece of this.pieces) {
      if (!piece) continue;
      const d = piece.geometry.boundingSphere!.center.distanceTo(p);
      if (d > TO_FAR) piece.near = false;
      else if (d < TO_NEAR) piece.near = true;
      const gap = Math.sqrt(distanceTo(piece.geometry.boundingBox!, p.x, p.y, p.z)) / DETAIL;
      // A little further than to come back, or on the very edge it would keep changing.
      const level = LIGHTER_FROM.findIndex((from, i) => gap < from * (piece.level > i ? 0.94 : 1));
      piece.level = Math.min(level < 0 ? LIGHTER_FROM.length : level, listsOf(piece.geometry).length - 1);
    }
  }

  public dispose(): void {
    this.geometry.dispose();
    (this.depth.material as Material).dispose();
  }

  private takeIn(renderer: WebGPURenderer): void {
    const changed: number[] = [];
    let fits = true;
    for (const [slot, geometry] of this.fresh) {
      const old = this.pieces[slot];
      if (!geometry) {
        if (old) {
          this.verts.give(old.verts);
          this.index.give(old.index);
        }
        this.pieces[slot] = undefined;
        continue;
      }
      const [v, n] = [geometry.getAttribute('position').count, lengthOf(geometry)];
      const lot = (lots: Lots, was: Lot | undefined, size: number): Lot | null => {
        if (was && was.size >= size) return was;
        if (was) lots.give(was);
        return lots.take(Math.ceil(size * SPARE));
      };
      const verts = lot(this.verts, old?.verts, v);
      const index = lot(this.index, old?.index, n);
      fits &&= verts !== null && index !== null;
      this.pieces[slot] = { geometry, verts: verts ?? { at: 0, size: 0 }, index: index ?? { at: 0, size: 0 }, starts: [], near: old?.near ?? false, level: 0 };
      changed.push(slot);
    }
    this.fresh.clear();
    const first = this.pieces.find((p) => p !== undefined);
    for (const m of this.shown) m.visible = first !== undefined;
    if (!first) return;
    // The two kinds of ground do not carry the same values along.
    const names = Object.keys(first.geometry.attributes);
    if (fits && names.length === Object.keys(this.geometry.attributes).length) {
      for (const slot of changed) this.send(renderer, this.pieces[slot]!);
      return;
    }
    this.makeRoom(renderer, first.geometry);
    for (const piece of this.pieces) if (piece) this.send(renderer, piece);
  }

  /** New buffers with room for everything, and to spare. */
  private makeRoom(renderer: WebGPURenderer, like: BufferGeometry): void {
    const need = [0, 0];
    for (const p of this.pieces) {
      if (!p) continue;
      need[0] += Math.ceil(p.geometry.getAttribute('position').count * SPARE);
      need[1] += Math.ceil(lengthOf(p.geometry) * SPARE);
    }
    const [verts, index] = need.map((n) => Math.max(3, Math.ceil(n * ROOM)));
    this.verts = new Lots(verts);
    this.index = new Lots(index);
    for (const p of this.pieces) {
      if (!p) continue;
      p.verts = this.verts.take(Math.ceil(p.geometry.getAttribute('position').count * SPARE))!;
      p.index = this.index.take(Math.ceil(lengthOf(p.geometry) * SPARE))!;
    }

    // The buffers are made here, and three.js finds them ready: it would want a copy of them all in memory.
    const backend = renderer.backend as unknown as { device: GPUDevice; get(o: object): { buffer?: GPUBuffer } };
    const make = (from: BufferAttribute, count: number, usage: number, name: string): BufferAttribute => {
      const Kind = from.array.constructor as new (n: number) => Float32Array;
      const a = new BufferAttribute(new Kind(0), from.itemSize, from.normalized);
      a.name = `Ground ${name}`;
      (a as { count: number }).count = count;
      const size = Math.ceil((count * from.itemSize * from.array.BYTES_PER_ELEMENT) / 4) * 4;
      backend.get(a).buffer = backend.device.createBuffer({ label: a.name, size, usage: usage | COPY_DST | COPY_SRC });
      return a;
    };
    const was = this.geometry;
    this.geometry = new BufferGeometry();
    this.geometry.boundingSphere = new Sphere(new Vector3(), 1000);
    for (const [name, a] of Object.entries(like.attributes)) this.geometry.setAttribute(name, make(a as BufferAttribute, verts, VERTEX, name));
    this.geometry.setIndex(make(like.index!, index, INDEX, 'index'));
    for (const m of [this.near, this.far, this.depth]) m.geometry = this.geometry;
    was.dispose();
  }

  private send(renderer: WebGPURenderer, piece: Piece): void {
    const backend = renderer.backend as unknown as { device: GPUDevice; get(o: object): { buffer: GPUBuffer } };
    const write = (to: BufferAttribute, data: Float32Array<ArrayBuffer>, at: number): void => {
      backend.device.queue.writeBuffer(backend.get(to).buffer, at * to.itemSize * data.BYTES_PER_ELEMENT, data);
    };
    for (const [name, a] of Object.entries(this.geometry.attributes)) write(a as BufferAttribute, piece.geometry.getAttribute(name).array as Float32Array<ArrayBuffer>, piece.verts.at);
    let at = piece.index.at;
    const lists = listsOf(piece.geometry);
    piece.starts = [];
    lists.forEach((list, l) => {
      const same = lists.indexOf(list);
      if (same < l) {
        piece.starts.push(piece.starts[same]);
        return;
      }
      write(this.geometry.index!, list as unknown as Float32Array<ArrayBuffer>, at);
      piece.starts.push(at);
      at += list.length;
    });
  }

  /** What `camera` sees of the ground, the nearest first. `mirror`: in the sea. */
  private gather(list: Pieces, camera: Camera, which: 'all' | 'near' | 'far' | null, mirror: boolean): void {
    list.count = 0;
    if (!which) return;
    this.toClip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.toClip, camera.coordinateSystem, camera.reversedDepth);
    const { seen, away } = this;
    const eye = camera.matrixWorld.elements;
    seen.length = 0;
    for (let i = 0; i < this.slots; i++) {
      const piece = this.pieces[i];
      if (!piece || (which !== 'all' && piece.near !== (which === 'near'))) continue;
      const box = piece.geometry.boundingBox!;
      if (!this.frustum.intersectsBox(box)) continue;
      away[i] = distanceTo(box, eye[12], eye[13], eye[14]);
      seen.push(i);
    }
    seen.sort((a, b) => away[a] - away[b]);
    for (const i of seen) {
      const { verts, starts, geometry, level } = this.pieces[i]!;
      const lists = listsOf(geometry);
      const use = mirror ? Math.min(lists.length - 1, away[i] > LIGHTEST_IN_MIRROR ** 2 ? 3 : 2) : level;
      list.first[list.count] = starts[use];
      list.size[list.count] = lists[use].length;
      list.base[list.count++] = verts.at;
    }
  }
}

/** Square of the distance from a point to the nearest one of a box. */
function distanceTo(box: Box3, x: number, y: number, z: number): number {
  const dx = Math.max(box.min.x - x, 0, x - box.max.x);
  const dy = Math.max(box.min.y - y, 0, y - box.max.y);
  const dz = Math.max(box.min.z - z, 0, z - box.max.z);
  return dx * dx + dy * dy + dz * dz;
}
