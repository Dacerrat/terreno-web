import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import { random } from './stoneMaterial.js';

/** Goes over the editable square cell by cell, a few per frame: laying things on the ground must not stop the picture. */
export class CellSweep {
  private readonly side: number;
  /** Next cell, or -1 when there is nothing to do. */
  private cursor = -1;

  constructor(
    private readonly cell: number,
    private readonly perFrame: number,
    private readonly seed: number,
  ) {
    this.side = Math.floor((SDF_HALF_XZ * 2) / cell);
  }

  public restart(): void {
    this.cursor = 0;
  }

  public stop(): void {
    this.cursor = -1;
  }

  /** `lay` gets the corner of each cell and its own repeatable chances. True in the frame that finishes the last one. */
  public step(lay: (x0: number, z0: number, rand: () => number) => void): boolean {
    if (this.cursor < 0) return false;
    const all = this.side * this.side;
    const end = Math.min(all, this.cursor + this.perFrame);
    for (; this.cursor < end; this.cursor++) {
      const cx = this.cursor % this.side;
      const cz = Math.floor(this.cursor / this.side);
      lay(-SDF_HALF_XZ + cx * this.cell, -SDF_HALF_XZ + cz * this.cell, random(cx * 83492791 + cz * 19349669 + this.seed));
    }
    if (this.cursor < all) return false;
    this.cursor = -1;
    return true;
  }
}
