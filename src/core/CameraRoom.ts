import { type Mesh, Triangle, Vector3 } from 'three';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';

/** Metres kept between the eye and the rock that is drawn; and outside the square, where only its height is known. */
const ROOM = 1.3;
const ROOM_OUTSIDE = 2.6;
/** How far the rock that is drawn may stand out from the field it is made from. */
const RELIEF = 5.5;
/** The longest side of a triangle close to the camera. */
const EDGE = 3.6;
/** The sea is left under the camera. */
const OVER_WATER = 2.5;

/** Keeps the camera out of the ground: it slides along what it meets, and is let out when the ground comes over it. */
export class CameraRoom {
  /** Corners of the triangles around, nine numbers each. */
  private around = new Float32Array(9 * 512);
  private count = 0;
  private readonly tri = new Triangle();
  private readonly spot = new Vector3();
  private readonly face = new Vector3();
  private readonly out = new Vector3();
  private readonly way = new Vector3();
  private readonly was = new Vector3();

  /** `chunks`: the ground as it is drawn, by pieces of `span` metres named after their place. */
  constructor(private readonly world: KarstSDFWorld, private readonly chunks: () => Mesh[], private readonly span: number) {}

  /** Moves `p` by `step`, along the ground instead of through it. */
  public move(p: Vector3, step: Vector3): void {
    let left = step.length();
    if (left < 1e-6) return;
    const rough = this.rough(p);
    if (rough > RELIEF + ROOM + left) {
      p.add(step);
      this.floor(p);
      return;
    }
    this.way.copy(step).divideScalar(left);
    // From up there down to here there may be a long way without any ground.
    if (rough > RELIEF + ROOM) {
      const free = rough - RELIEF - ROOM;
      p.addScaledVector(this.way, free);
      left -= free;
    }
    this.gather(p, left + ROOM);
    // One who is inside already is let out, not held in.
    this.settle(p);
    while (left > 1e-4) {
      const go = Math.min(left, 0.6);
      left -= go;
      this.was.copy(p);
      p.addScaledVector(this.way, go);
      if (this.settle(p)) continue;
      p.copy(this.was);
      break;
    }
    this.floor(p);
  }

  /** The ground may have moved. Returns whether the camera had to. */
  public letOut(p: Vector3): boolean {
    this.was.copy(p);
    let rough = this.rough(p);
    if (rough > RELIEF + ROOM) return false;
    this.gather(p, ROOM);
    if (!this.settle(p) || (this.count === 0 && rough < 0)) {
      // Deep in the rock: up to the surface.
      for (let i = 0; i < 200 && rough < 0.4; i++) {
        p.y += Math.max(0.5, -rough);
        rough = this.rough(p);
      }
      this.gather(p, ROOM);
      this.settle(p);
    }
    this.floor(p);
    return this.was.distanceToSquared(p) > 1e-6;
  }

  /** Distance to the field that the ground is made from. */
  private rough(p: Vector3): number {
    return this.world.evalMacroSDF(p.x, p.y, p.z, 0);
  }

  private floor(p: Vector3): void {
    if (Math.max(Math.abs(p.x), Math.abs(p.z)) > SDF_HALF_XZ - 1) p.y = Math.max(p.y, this.world.sampleBaseHeight2D(p.x, p.z) + ROOM_OUTSIDE);
    if (p.y < OVER_WATER) p.y = OVER_WATER;
  }

  /** Pushes `p` away from the triangles around until it has its room. Returns whether it has. */
  private settle(p: Vector3): boolean {
    for (let turn = 0; turn < 5; turn++) {
      const gap = this.nearest(p);
      if (gap >= ROOM - 0.01) return true;
      p.addScaledVector(this.out, ROOM - gap);
    }
    // In a corner there may be less room than asked for, but never none.
    return this.nearest(p) > ROOM * 0.35;
  }

  private gather(p: Vector3, radius: number): void {
    const far = radius + EDGE;
    this.count = 0;
    if (Math.max(Math.abs(p.x), Math.abs(p.z)) > SDF_HALF_XZ + far) return;
    for (const mesh of this.chunks()) {
      const [, cx, cz] = mesh.name.split('_').map(Number);
      const [x0, z0] = [cx * this.span - SDF_HALF_XZ, cz * this.span - SDF_HALF_XZ];
      if (p.x < x0 - far || p.x > x0 + this.span + far || p.z < z0 - far || p.z > z0 + this.span + far) continue;
      const index = mesh.geometry.index;
      const at = mesh.geometry.getAttribute('position');
      if (!index || !at) continue;
      const pos = at.array;
      const idx = index.array;
      const end = Math.min(idx.length, mesh.geometry.drawRange.count) - 2;
      for (let t = 0; t < end; t += 3) {
        const a = idx[t] * 3;
        if (Math.abs(pos[a] - p.x) > far || Math.abs(pos[a + 2] - p.z) > far || Math.abs(pos[a + 1] - p.y) > far) continue;
        if ((this.count + 1) * 9 > this.around.length) {
          const more = new Float32Array(this.around.length * 2);
          more.set(this.around);
          this.around = more;
        }
        for (let k = 0; k < 3; k++) {
          const v = idx[t + k] * 3;
          for (let c = 0; c < 3; c++) this.around[this.count * 9 + k * 3 + c] = pos[v + c];
        }
        this.count++;
      }
    }
  }

  /** Metres to the nearest triangle, below zero behind it, and in `out` the way that leads away from the rock. */
  private nearest(p: Vector3): number {
    const { tri, spot, face, around } = this;
    let best = Infinity;
    let side = 0;
    for (let t = 0; t < this.count; t++) {
      const i = t * 9;
      tri.a.set(around[i], around[i + 1], around[i + 2]);
      tri.b.set(around[i + 3], around[i + 4], around[i + 5]);
      tri.c.set(around[i + 6], around[i + 7], around[i + 8]);
      tri.closestPointToPoint(p, spot);
      const d = spot.distanceTo(p);
      if (d > best + 1e-3) continue;
      tri.getNormal(face);
      const s = (p.x - spot.x) * face.x + (p.y - spot.y) * face.y + (p.z - spot.z) * face.z;
      if (d < best - 1e-3) {
        best = d;
        side = s;
        // Right on it, its own face tells the way.
        this.out.copy(d > 0.02 ? spot.sub(p).multiplyScalar(-1 / d) : face);
      } else {
        // Several meet at the nearest edge: all of them have a say in which side this is.
        side += s;
      }
    }
    if (side >= 0) return best;
    this.out.negate();
    return -best;
  }
}
