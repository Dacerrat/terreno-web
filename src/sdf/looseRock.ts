// Rock that carving has cut off from the ground. Big pieces are carved away from the world itself (see
// `KarstSDFWorld.dropCutOffRock`), the crumbs its relief leaves at the edges only from the meshes, here.
import type { KarstSDFWorld } from './KarstSDF.js';
import type { KarstSDFParams } from './karstTypes.js';

/** Connected solid samples (< 0) of a grid stored column by column: `z * sizeX * sizeY + x * sizeY + y`. */
export class SolidPieces {
  /** Vertical runs of solid samples, both ends included; the ones of a column come one after another. */
  public readonly lo: number[] = [];
  public readonly hi: number[] = [];
  private readonly first: Int32Array;
  private readonly up: number[] = [];

  constructor(
    grid: Float32Array,
    private readonly sizeX: number,
    sizeY: number,
    private readonly sizeZ: number,
  ) {
    const { lo, hi, up } = this;
    const first = (this.first = new Int32Array(sizeX * sizeZ + 1));
    for (let c = 0; c < sizeX * sizeZ; c++) {
      const o = c * sizeY;
      for (let y = 0; y < sizeY; y++) {
        if (grid[o + y] >= 0) continue;
        const from = y;
        while (y + 1 < sizeY && grid[o + y + 1] < 0) y++;
        up.push(lo.length);
        lo.push(from);
        hi.push(y);
      }
      first[c + 1] = lo.length;
      if (c % sizeX > 0) this.join(c - 1, c);
      if (c >= sizeX) this.join(c - sizeX, c);
    }
  }

  private join(c1: number, c2: number): void {
    const { first, lo, hi, up } = this;
    let a = first[c1];
    let b = first[c2];
    while (a < first[c1 + 1] && b < first[c2 + 1]) {
      if (lo[a] <= hi[b] && lo[b] <= hi[a]) up[this.piece(a)] = this.piece(b);
      if (hi[a] < hi[b]) a++;
      else b++;
    }
  }

  /** The piece a run belongs to: the number of one of its runs. */
  public piece(run: number): number {
    const { up } = this;
    while (up[run] !== run) run = up[run] = up[up[run]];
    return run;
  }

  /** The piece at a sample, or -1 in the open. */
  public at(x: number, y: number, z: number): number {
    if (x < 0 || z < 0 || x >= this.sizeX || z >= this.sizeZ) return -1;
    const c = z * this.sizeX + x;
    for (let r = this.first[c]; r < this.first[c + 1]; r++) if (this.lo[r] <= y && y <= this.hi[r]) return this.piece(r);
    return -1;
  }

  /** Calls back for every run: its column, its number and its piece. */
  public each(visit: (x: number, z: number, run: number, piece: number) => void): void {
    for (let c = 0; c < this.sizeX * this.sizeZ; c++) {
      for (let r = this.first[c]; r < this.first[c + 1]; r++) visit(c % this.sizeX, Math.floor(c / this.sizeX), r, this.piece(r));
    }
  }

  /** Pieces that nothing holds: they neither reach the floor of the grid nor its sides, and are no wider than `widest`. */
  public loose(widest = Infinity): Set<number> {
    const box = new Map<number, [x0: number, x1: number, z0: number, z1: number]>();
    const held = new Set<number>();
    this.each((x, z, run, piece) => {
      if (this.lo[run] === 0 || x === 0 || z === 0 || x === this.sizeX - 1 || z === this.sizeZ - 1) held.add(piece);
      const b = box.get(piece);
      if (!b) box.set(piece, [x, x, z, z]);
      else {
        if (x < b[0]) b[0] = x;
        if (x > b[1]) b[1] = x;
        if (z < b[2]) b[2] = z;
        if (z > b[3]) b[3] = z;
      }
    });
    const out = new Set<number>();
    for (const [piece, [x0, x1, z0, z1]] of box) {
      if (!held.has(piece) && x1 - x0 <= widest && z1 - z0 <= widest) out.add(piece);
    }
    return out;
  }
}

/** Widest crumb, metres, and how far over and under it is looked for what holds it. */
const WIDEST = 10.5;
const OVER = 18;

/**
 * Takes the crumbs out of a chunk's grid. What reaches its sides may be held further on, and the neighbours have to agree
 * on it: there the same field is looked at all around the piece. `quick` leaves those in.
 */
export function dropCrumbs(
  world: KarstSDFWorld,
  grid: Float32Array,
  size: { x: number; y: number; z: number },
  start: { x: number; y: number; z: number },
  voxelSize: number,
  params: KarstSDFParams,
  quick: boolean,
): void {
  const own = new SolidPieces(grid, size.x, size.y, size.z);
  interface Hanging {
    /** Where it is, both ends included, and one of its samples. */
    box: [x0: number, x1: number, y0: number, y1: number, z0: number, z1: number];
    at: [x: number, y: number, z: number];
  }
  const grounded = new Set<number>();
  const hanging = new Map<number, Hanging>();
  own.each((x, z, run, piece) => {
    const [lo, hi] = [own.lo[run], own.hi[run]];
    if (lo === 0) grounded.add(piece);
    const h = hanging.get(piece);
    if (!h) hanging.set(piece, { box: [x, x, lo, hi, z, z], at: [x, lo, z] });
    else h.box = [Math.min(h.box[0], x), Math.max(h.box[1], x), Math.min(h.box[2], lo), Math.max(h.box[3], hi), Math.min(h.box[4], z), Math.max(h.box[5], z)];
  });
  const widest = Math.round(WIDEST / voxelSize);
  const over = Math.round(OVER / voxelSize);
  const gone = new Set<number>();
  for (const [piece, { box, at }] of hanging) {
    const [x0, x1, y0, y1, z0, z1] = box;
    if (grounded.has(piece) || x1 - x0 > widest || z1 - z0 > widest) continue;
    if (x0 > 0 && z0 > 0 && x1 < size.x - 1 && z1 < size.z - 1) {
      gone.add(piece);
      continue;
    }
    if (quick) continue;
    const [ax, az] = [start.x + x1 - widest - 1, start.z + z1 - widest - 1];
    const ay = Math.max(0, start.y + y0 - over) & ~1;
    const n = { x: start.x + x0 + widest + 2 - ax, y: start.y + y1 + over - ay, z: start.z + z0 + widest + 2 - az };
    const block = new Float32Array(n.x * n.y * n.z);
    world.fillLattice(block, ax, az, n.x, n.y, n.z, params, ay, voxelSize);
    const around = new SolidPieces(block, n.x, n.y, n.z);
    if (around.loose(widest).has(around.at(start.x + at[0] - ax, start.y + at[1] - ay, start.z + at[2] - az))) gone.add(piece);
  }
  if (gone.size === 0) return;
  own.each((x, z, run, piece) => {
    if (!gone.has(piece)) return;
    const o = (z * size.x + x) * size.y;
    for (let y = own.lo[run]; y <= own.hi[run]; y++) grid[o + y] = -grid[o + y];
  });
}
