import { Group, type Object3D } from 'three';

/**
 * A group of things that never move, some of them thousands: their place is worked out once, when they are added, instead
 * of in every picture (the shadows and the reflection are pictures too). Place them before adding them.
 */
export class StillGroup extends Group {
  public override add(...objects: Object3D[]): this {
    super.add(...objects);
    for (const o of objects) o.updateMatrixWorld(true);
    return this;
  }

  public override updateMatrixWorld(force?: boolean): void {
    if (force) super.updateMatrixWorld(force);
  }
}
