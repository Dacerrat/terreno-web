import { type DirtyBoundsXZ, SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import { valueNoiseAt, type WildCover } from '../terrain/landCover.js';
import type { PlantKind } from '../core/state.js';
import { pondCells, type Stream } from './streams.js';

/** What is painted, in the order in which it is stored. Nothing painted is 0. */
const KINDS: readonly PlantKind[] = ['natural', 'meadow', 'flowers', 'heath', 'fern', 'bare'];
const [MEADOW, FLOWERS, HEATH, FERN, BARE] = [1, 2, 3, 4, 5];

/** Beside the streams: under the water, and on the banks it keeps green. */
const BED = 1;
const BANK = 2;
/** What is left of the ledges of the rock in a bed, 0-1. */
const WORN = 0.4;

const N = SDF_HMAP_RES;
const CELL = SDF_WORLD_XZ / (N - 1);
/** Metres to the side of the squares that say where the water gets to, and how many there are. */
const SOAKED = CELL / 2;
const ACROSS = N * 2;

/**
 * What one has planted, or cleared, over what grows by itself. A number for each point of the world's grid: the whole part
 * is the kind, the rest how much of it. Plants, grass and the colour of the ground read the same map.
 */
export class Paint {
  public readonly data = new Float32Array(N * N);
  /** Beds and banks of the streams. They follow from the ground, so nobody keeps them. */
  public readonly wet = new Uint8Array(N * N);
  /** Something is painted somewhere. */
  public any = false;
  /** Squares of `SOAKED` metres where the water of the streams really gets to, and nothing grows. Not kept either. */
  private soaked: Uint8Array | null = null;
  private streams = false;

  public refresh(): void {
    this.streams = this.wet.some((v) => v !== 0);
    this.any = this.streams || this.data.some((v) => v !== 0);
  }

  public clear(): void {
    this.data.fill(0);
    this.refresh();
  }

  /** The streams run elsewhere now. Returns the area where that makes a difference, or null. */
  public setStreams(streams: Stream[], hmap: Float32Array): DirtyBoundsXZ | null {
    if (streams.length === 0 && !this.streams) return null;
    const was = this.wet.slice();
    this.wet.fill(0);
    const at = (v: number): number => Math.min(N - 1, Math.max(0, Math.round((v + SDF_HALF_XZ) / CELL)));
    for (const { stations } of streams) {
      // Metres that the water falls at each point: behind a tall fall the wall is worn back, or its ledges would hide it.
      const falls = new Float32Array(stations.length);
      for (let n = 1; n < stations.length; n++) {
        if (stations[n].fall !== 2) continue;
        let end = n;
        while (end < stations.length - 1 && stations[end].fall === 2) end++;
        falls.fill(stations[n - 1].level - stations[end].level, n - 1, end + 1);
        n = end;
      }
      for (const [n, p] of stations.entries()) {
        // Never narrower than the grid can hold.
        const bed = Math.max(1.9, p.half + 0.5) + Math.min(3.8, falls[n] * 0.1);
        const reach = bed + 3.2;
        for (let j = at(p.z - reach); j <= at(p.z + reach); j++) {
          for (let i = at(p.x - reach); i <= at(p.x + reach); i++) {
            const d = Math.hypot(-SDF_HALF_XZ + i * CELL - p.x, -SDF_HALF_XZ + j * CELL - p.z);
            const k = j * N + i;
            if (d < bed) this.wet[k] = BED;
            else if (d < reach && this.wet[k] === 0) this.wet[k] = BANK;
          }
        }
      }
    }
    for (const k of pondCells(hmap, streams).keys()) {
      this.wet[k] = BED;
      for (const to of [k - 2, k + 2, k - 2 * N, k + 2 * N, k - 1, k + 1, k - N, k + N]) if (to >= 0 && to < this.wet.length && this.wet[to] === 0) this.wet[to] = BANK;
    }
    this.refresh();
    const b: DirtyBoundsXZ = { minX: 1e9, maxX: -1e9, minZ: 1e9, maxZ: -1e9 };
    for (let k = 0; k < was.length; k++) {
      if (was[k] === this.wet[k]) continue;
      const x = -SDF_HALF_XZ + (k % N) * CELL;
      const z = -SDF_HALF_XZ + Math.floor(k / N) * CELL;
      b.minX = Math.min(b.minX, x);
      b.maxX = Math.max(b.maxX, x);
      b.minZ = Math.min(b.minZ, z);
      b.maxZ = Math.max(b.maxZ, z);
    }
    return b.maxX < b.minX ? null : b;
  }

  /** The water gets to other places now, one key for each square. Returns the area where that makes a difference, or null. */
  public setSoaked(places: Int32Array[]): DirtyBoundsXZ | null {
    const was = this.soaked;
    if (!was && places.length === 0) return null;
    const now = (this.soaked = new Uint8Array(ACROSS * ACROSS));
    for (const keys of places) for (const k of keys) now[k] = 1;
    const b: DirtyBoundsXZ = { minX: 1e9, maxX: -1e9, minZ: 1e9, maxZ: -1e9 };
    for (let k = 0; k < now.length; k++) {
      if (now[k] === (was ? was[k] : 0)) continue;
      const x = -SDF_HALF_XZ + (k % ACROSS) * SOAKED;
      const z = -SDF_HALF_XZ + Math.floor(k / ACROSS) * SOAKED;
      b.minX = Math.min(b.minX, x);
      b.maxX = Math.max(b.maxX, x);
      b.minZ = Math.min(b.minZ, z);
      b.maxZ = Math.max(b.maxZ, z);
    }
    return b.maxX < b.minX ? null : b;
  }

  /** The kind at a point, 0 for none. Where there is little of it, it comes in tufts, so that no edge is a line. */
  public at(x: number, z: number): number {
    if (!this.any) return 0;
    if (this.soaked) {
      const a = Math.round((x + SDF_HALF_XZ) / SOAKED);
      const b = Math.round((z + SDF_HALF_XZ) / SOAKED);
      if (a >= 0 && b >= 0 && a < ACROSS && b < ACROSS && this.soaked[b * ACROSS + a] === 1) return BARE;
    }
    const i = Math.round((x + SDF_HALF_XZ) / CELL + (valueNoiseAt(x * 0.9, z * 0.9) - 0.5) * 1.6);
    const j = Math.round((z + SDF_HALF_XZ) / CELL + (valueNoiseAt(x * 0.9 + 31, z * 0.9 + 7) - 0.5) * 1.6);
    if (i < 0 || j < 0 || i >= N || j >= N) return 0;
    const wet = this.wet[j * N + i];
    if (wet === BED) return BARE;
    const v = this.data[j * N + i];
    const kind = Math.floor(v);
    if (v !== 0 && v - kind > 0.12 + 0.7 * valueNoiseAt(x * 0.55 + 5, z * 0.55 + 17)) return kind;
    if (wet !== BANK) return 0;
    const lush = valueNoiseAt(x * 0.31 + 2.2, z * 0.31 + 9.1);
    return lush > 0.55 ? FERN : lush > 0.27 ? MEADOW : 0;
  }

  /** A stream runs there. */
  public isBed(x: number, z: number): boolean {
    const i = Math.round((x + SDF_HALF_XZ) / CELL);
    const j = Math.round((z + SDF_HALF_XZ) / CELL);
    return i >= 0 && j >= 0 && i < N && j < N && this.wet[j * N + i] === BED;
  }

  /** A stream runs somewhere in this area. */
  public hasBed(x0: number, x1: number, z0: number, z1: number): boolean {
    if (!this.streams) return false;
    const at = (v: number): number => Math.min(N - 1, Math.max(0, Math.round((v + SDF_HALF_XZ) / CELL)));
    for (let j = at(z0); j <= at(z1); j++) for (let i = at(x0); i <= at(x1); i++) if (this.wet[j * N + i] === BED) return true;
    return false;
  }

  /** How much of its ledges the rock keeps: in the bed of a stream the water has worn them down. */
  public rugged(x: number, z: number): number {
    return this.streams ? WORN + (1 - WORN) * this.dry(x, z) : 1;
  }

  /** How deep the hollows between ledges may be, metres: beside a stream they hold its water, or it would be gone. */
  public hollows(x: number, z: number): number {
    if (!this.streams) return Infinity;
    const beside = this.bank(x, z);
    return beside < 0.05 ? Infinity : 0.2 + 7 * (1 - beside) ** 2;
  }

  /** 0 in the bed of a stream and 1 away from it. */
  private dry(x: number, z: number): number {
    const u = (x + SDF_HALF_XZ) / CELL;
    const v = (z + SDF_HALF_XZ) / CELL;
    const i = Math.floor(u);
    const j = Math.floor(v);
    if (i < 0 || j < 0 || i >= N - 1 || j >= N - 1) return 1;
    const [fu, fv, k] = [u - i, v - j, j * N + i];
    const of = (m: number): number => (this.wet[m] === BED ? 0 : 1);
    return (of(k) * (1 - fu) + of(k + 1) * fu) * (1 - fv) + (of(k + N) * (1 - fu) + of(k + N + 1) * fu) * fv;
  }

  /** For the ground at a point, 0-255: grass, water (its bed or its bank), fern and bareness. Heath is grass and fern at once. */
  public weights(x: number, z: number, out: Uint8Array, at: number): void {
    if (this.streams) {
      if (this.dry(x, z) < 0.5) {
        out[at + 1] = out[at + 3] = 255;
        return;
      }
      out[at + 1] = this.bank(x, z) * 255;
    }
    const kind = this.at(x, z);
    if (kind === MEADOW || kind === FLOWERS || kind === HEATH) out[at] = 255;
    if (kind === FERN || kind === HEATH) out[at + 2] = 255;
    if (kind === BARE) out[at + 3] = 255;
  }

  /** 1 beside the water, 0 where it does not reach. */
  private bank(x: number, z: number): number {
    const u = (x + SDF_HALF_XZ) / CELL;
    const v = (z + SDF_HALF_XZ) / CELL;
    const i = Math.floor(u);
    const j = Math.floor(v);
    if (i < 0 || j < 0 || i >= N - 1 || j >= N - 1) return 0;
    const [fu, fv, k] = [u - i, v - j, j * N + i];
    const wet = (m: number): number => (this.wet[m] === 0 ? 0 : 1);
    return (wet(k) * (1 - fu) + wet(k + 1) * fu) * (1 - fv) + (wet(k + N) * (1 - fu) + wet(k + N + 1) * fu) * fv;
  }

  /** What grows there, once painted. Changes `c` in place. */
  public cover(x: number, z: number, c: WildCover): WildCover {
    const kind = this.at(x, z);
    if (kind === MEADOW || kind === FLOWERS) {
      c.glade = 1;
      c.thick = c.bracken = c.heather = 0;
    } else if (kind === HEATH) {
      c.glade = c.bracken = 0;
      c.thick = 0.25;
      c.heather = 0.75;
      c.bloom = 1;
    } else if (kind === FERN) {
      c.glade = c.thick = c.heather = 0;
      c.bracken = 1;
    }
    return c;
  }

  /** How well plants do there, 0-1, given how well they would (`own`) and how level the ground is (`up`, 1 when flat). */
  public suits(x: number, y: number, z: number, up: number, own: number): number {
    const kind = this.at(x, z);
    if (kind === 0) return own;
    if (kind === BARE) return 0;
    return y > 1.6 && up > 0.62 ? Math.max(own, 0.9) : own;
  }

  public flowers(x: number, z: number): boolean {
    return this.at(x, z) === FLOWERS;
  }

  /** One touch of the brush. Returns the area it covers. */
  public dab(kind: PlantKind, x: number, z: number, radius: number, much: number): DirtyBoundsXZ {
    const k = KINDS.indexOf(kind);
    const at = (v: number): number => Math.min(N - 1, Math.max(0, Math.round((v + SDF_HALF_XZ) / CELL)));
    for (let j = at(z - radius); j <= at(z + radius); j++) {
      for (let i = at(x - radius); i <= at(x + radius); i++) {
        const d = Math.hypot(-SDF_HALF_XZ + i * CELL - x, -SDF_HALF_XZ + j * CELL - z) / radius;
        if (d >= 1) continue;
        const add = Math.min(1, (1 - d) * 2.2) * much;
        const was = this.data[j * N + i];
        const own = Math.floor(was);
        const has = was - own;
        // Another kind gives way first.
        const now = k === 0 ? has - add : own === k ? has + add : has - add * 1.6;
        this.data[j * N + i] = k !== 0 && own !== k && now <= 0 ? k + Math.min(0.99, -now) : now <= 0.01 ? 0 : (own === 0 ? k : own) + Math.min(0.99, now);
      }
    }
    if (k !== 0) this.any = true;
    return { minX: x - radius, maxX: x + radius, minZ: z - radius, maxZ: z + radius };
  }

  /** Runs of equal values, as text. */
  public pack(): string | undefined {
    if (!this.any) return undefined;
    const out: string[] = [];
    let from = 0;
    for (let i = 1; i <= this.data.length; i++) {
      if (i < this.data.length && this.data[i] === this.data[from]) continue;
      out.push(`${(i - from).toString(36)}:${this.data[from] === 0 ? '' : this.data[from].toFixed(2)}`);
      from = i;
    }
    return out.join(',');
  }

  public unpack(text: string | undefined): void {
    this.clear();
    if (!text) return;
    let i = 0;
    for (const run of text.split(',')) {
      const [n, v] = run.split(':');
      const end = i + parseInt(n, 36);
      this.data.fill(v ? Number(v) : 0, i, end);
      i = end;
    }
    this.refresh();
  }
}
