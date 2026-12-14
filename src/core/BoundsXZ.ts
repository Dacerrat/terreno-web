import type { DirtyBoundsXZ } from '../sdf/KarstSDF.js';

/** Growable XZ bounding box used to accumulate dirty regions across frames. Empty when min > max. */
export class BoundsXZ implements DirtyBoundsXZ {
  minX = Infinity;
  maxX = -Infinity;
  minZ = Infinity;
  maxZ = -Infinity;

  get isEmpty(): boolean {
    return !(this.minX <= this.maxX);
  }

  expand(b: DirtyBoundsXZ): void {
    if (b.minX < this.minX) this.minX = b.minX;
    if (b.maxX > this.maxX) this.maxX = b.maxX;
    if (b.minZ < this.minZ) this.minZ = b.minZ;
    if (b.maxZ > this.maxZ) this.maxZ = b.maxZ;
  }

  reset(): void {
    this.minX = Infinity;
    this.maxX = -Infinity;
    this.minZ = Infinity;
    this.maxZ = -Infinity;
  }

  /** Plain snapshot (consumers may keep a reference, so never hand out `this`). */
  toBounds(): DirtyBoundsXZ {
    return { minX: this.minX, maxX: this.maxX, minZ: this.minZ, maxZ: this.maxZ };
  }
}
