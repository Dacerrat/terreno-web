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

/** Cells of 1.5 m to look beyond the chunk, and the widest crumb. Any chunk that owns a bit of one sees it whole. */
const AROUND = 8;
const WIDEST = 7;

/**
 * Takes the crumbs out of a chunk's grid. What reaches its sides may be held further on: neighbours have to agree on
 * it, so that is settled on a wider grid of 1.5 m that all of them share. `quick` leaves those in.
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
  const grounded = new Set<number>();
  const hanging = new Set<number>();
  own.each((_x, _z, run, piece) => (own.lo[run] === 0 ? grounded : hanging).add(piece));
  for (const piece of grounded) hanging.delete(piece);
  if (hanging.size === 0) return;

  const fine = voxelSize < 1.0;
  const k = fine ? 2 : 1;
  let gone = own.loose(WIDEST * k);
  if (!quick) {
    const x0 = Math.floor(start.x / k) - AROUND;
    const z0 = Math.floor(start.z / k) - AROUND;
    const y0 = start.y / k;
    const nx = Math.floor((start.x + size.x - 1) / k) + AROUND - x0 + 1;
    const nz = Math.floor((start.z + size.z - 1) / k) + AROUND - z0 + 1;
    const ny = Math.floor((size.y - 1) / k) + 1;
    const wide = new Float32Array(nx * ny * nz);
    world.fillLattice(wide, x0, z0, nx, ny, nz, params, y0);
    const around = new SolidPieces(wide, nx, ny, nz);
    const loose = around.loose(WIDEST);
    const held = new Set<number>();
    own.each((x, z, run, piece) => {
      if (!hanging.has(piece) || held.has(piece) || (start.x + x) % k !== 0 || (start.z + z) % k !== 0) return;
      for (let y = own.lo[run] + (own.lo[run] % k); y <= own.hi[run]; y += k) {
        const there = around.at((start.x + x) / k - x0, y / k, (start.z + z) / k - z0);
        if (there >= 0 && !loose.has(there)) held.add(piece);
      }
    });
    gone = new Set([...hanging].filter((piece) => !held.has(piece)));
  }
  own.each((x, z, run, piece) => {
    if (!gone.has(piece)) return;
    const o = (z * size.x + x) * size.y;
    for (let y = own.lo[run]; y <= own.hi[run]; y++) grid[o + y] = -grid[o + y];
  });
}
