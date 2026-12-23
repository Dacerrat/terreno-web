import type { Vector2, Vector3 } from 'three';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';

/** What land in between does to a sound: decibels lost, and the highest note that still gets round it. */
export interface Screen {
  loss: number;
  cut: number;
}

export interface Surroundings {
  /** 0-1: rock overhead, as in a cave or under an arch. */
  roof: number;
  /** 0-1: cliffs around that throw sound back, and how far they are, metres. */
  walls: number;
  reach: number;
}

const OPEN: Screen = { loss: 0, cut: 20000 };
const UP = 12;
const ROUND = 8;
const ROOF_REACH = 28;
const WALL_REACH = 180;

/** Explores the place where the listener stands, a ray per frame. */
export class Listening {
  private readonly rays: { x: number; y: number; z: number }[] = [];
  private readonly found = new Float32Array(UP + ROUND).fill(Infinity);
  private next = 0;
  private readonly now: Surroundings = { roof: 0, walls: 0, reach: 90 };
  private shelter = 1;

  constructor(private readonly world: KarstSDFWorld) {
    for (let i = 0; i < UP; i++) {
      const y = 0.55 + (0.43 * (i + 0.5)) / UP;
      const angle = i * 2.4;
      const flat = Math.sqrt(1 - y * y);
      this.rays.push({ x: Math.cos(angle) * flat, y, z: Math.sin(angle) * flat });
    }
    for (let i = 0; i < ROUND; i++) {
      const angle = ((i + 0.5) / ROUND) * Math.PI * 2;
      this.rays.push({ x: Math.cos(angle) * 0.99, y: 0.12, z: Math.sin(angle) * 0.99 });
    }
  }

  /** Height of the ground, or of the sea bed. */
  public ground(x: number, z: number): number {
    return this.world.sampleBaseHeight2D(x, z);
  }

  /** Metres to the first rock along a ray, or infinity past `reach`. */
  private cast(from: Vector3, ray: { x: number; y: number; z: number }, reach: number): number {
    let t = 0.6;
    for (let i = 0; i < 22 && t < reach; i++) {
      const d = this.world.evalMacroSDF(from.x + ray.x * t, from.y + ray.y * t, from.z + ray.z * t, 0);
      if (d < 0.12) return t;
      t += Math.max(0.5, d * 0.85) + t * 0.04;
    }
    return Infinity;
  }

  public update(ear: Vector3): Surroundings {
    const i = this.next;
    this.next = (i + 1) % this.rays.length;
    this.found[i] = this.cast(ear, this.rays[i], i < UP ? ROOF_REACH : WALL_REACH);
    let over = 0;
    for (let k = 0; k < UP; k++) if (this.found[k] < ROOF_REACH) over++;
    let sides = 0;
    let far = 0;
    for (let k = UP; k < UP + ROUND; k++) {
      if (this.found[k] > WALL_REACH) continue;
      sides++;
      far += this.found[k];
    }
    // Smoothly: walking out of a cave is not a switch.
    const ease = 0.06;
    this.now.roof += (over / UP - this.now.roof) * ease;
    this.now.walls += (Math.min(1, sides / 5) - this.now.walls) * ease;
    if (sides) this.now.reach += (far / sides - this.now.reach) * ease;
    return this.now;
  }

  /** 0-1: open to the wind, or in the lee of something. */
  public exposure(ear: Vector3, windDir: Vector2): number {
    if (this.next % 10 === 0) {
      const d = this.cast(ear, { x: -windDir.x, y: 0.1, z: -windDir.y }, 45);
      const open = d > 45 ? 1 : d / 45;
      this.shelter += (open - this.shelter) * 0.35;
    }
    return this.shelter;
  }

  /**
   * Sound gets round an obstacle, low notes far better than high ones, and it loses more the longer the way round
   * (Maekawa's rule for screens).
   */
  public screen(ear: Vector3, from: { x: number; y: number; z: number }): Screen {
    const [dx, dy, dz] = [from.x - ear.x, from.y - ear.y, from.z - ear.z];
    const flat = Math.hypot(dx, dz);
    if (flat < 6) return OPEN;
    const steps = Math.min(26, Math.ceil(flat / 6));
    const straight = Math.hypot(flat, dy);
    let detour = 0;
    for (let k = 1; k < steps; k++) {
      const t = k / steps;
      const [x, y, z] = [ear.x + dx * t, ear.y + dy * t, ear.z + dz * t];
      const over = this.ground(x, z) - y;
      if (over <= 0) continue;
      const way = Math.hypot(straight * t, over) + Math.hypot(straight * (1 - t), over) - straight;
      // Under an arch, or looking out of a cave, there is ground above the line but no rock on it.
      if (way > detour && this.world.evalMacroSDF(x, y, z, 0) < 0.2) detour = way;
    }
    if (detour === 0) return OPEN;
    return { loss: Math.min(20, 10 * Math.log10(1 + 5.8 * detour)), cut: Math.min(20000, Math.max(240, 520 / (detour + 0.028))) };
  }
}
