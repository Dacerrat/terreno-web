import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  Euler,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Quaternion,
  Vector3,
} from 'three';
import { attribute, cameraPosition, distance, float, mix, positionLocal, smoothstep, uv, varying, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import { wrackLine } from '../terrain/landCover.js';
import { CellSweep } from './CellSweep.js';
import { random } from './stoneMaterial.js';
import { StillGroup } from '../core/StillGroup.js';

const WEED_REACH = 46; // metres; beyond, the painted line stands in for it
const WOOD_REACH = 260;
const CELL = 8;

interface Kind {
  mesh: InstancedMesh;
  reach: number;
  /** Sixteen numbers each; the position is in the last row. */
  laid: number[];
  next: number[];
}

/**
 * What the tide leaves on the beaches of real maps: ribbons of brown seaweed along the line it reaches, and now and then a
 * trunk bleached by sun and salt.
 */
export class Driftline {
  public readonly group = new StillGroup();
  private world: KarstSDFWorld | null = null;
  private readonly kinds: Kind[];
  private readonly sweep = new CellSweep(CELL, 320, 41);
  private readonly lastPos = new Vector3(Infinity, 0, 0);

  constructor() {
    this.group.name = 'Driftline';
    const weed = weedMaterial();
    const wood = woodMaterial();
    this.kinds = [
      ...[3, 4, 5].map((seed) => this.kind(weedGeometry(seed), weed, WEED_REACH, 900, false)),
      ...[7, 8, 9].map((seed) => this.kind(woodGeometry(seed), wood, WOOD_REACH, 60, true)),
    ];
  }

  private kind(geometry: BufferGeometry, material: MeshStandardNodeMaterial, reach: number, max: number, castShadow: boolean): Kind {
    geometry.setAttribute('aSpot', new InstancedBufferAttribute(new Float32Array(max * 4), 4));
    const mesh = new InstancedMesh(geometry, material, max);
    mesh.count = 0;
    mesh.visible = false;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    this.group.add(mesh);
    return { mesh, reach, laid: [], next: [] };
  }

  public setWorld(world: KarstSDFWorld | null): void {
    this.world = world;
    for (const k of this.kinds) k.laid = [];
    this.lastPos.x = Infinity;
    this.invalidate();
  }

  public invalidate(): void {
    for (const k of this.kinds) k.next = [];
    if (this.world?.land) this.sweep.restart();
    else this.sweep.stop();
  }

  /** Once per frame. */
  public update(camPos: Vector3): void {
    // With nothing on show yet there is no picture to keep smooth.
    const steps = this.kinds.every((k) => k.laid.length === 0) ? 10 : 1;
    for (let i = 0; i < steps; i++) {
      if (!this.sweep.step((x, z, rand) => this.layCell(x, z, rand))) continue;
      for (const k of this.kinds) k.laid = k.next;
      this.lastPos.x = Infinity;
      break;
    }
    if (camPos.distanceToSquared(this.lastPos) < 4) return;
    this.lastPos.copy(camPos);
    for (const { mesh, laid, reach } of this.kinds) {
      const spot = mesh.geometry.getAttribute('aSpot') as InstancedBufferAttribute;
      let n = 0;
      for (let i = 0; i < laid.length && n < spot.count; i += 16) {
        const d = Math.hypot(laid[i + 12] - camPos.x, laid[i + 13] - camPos.y, laid[i + 14] - camPos.z);
        if (d > reach + 3) continue;
        for (let k = 0; k < 16; k++) mesh.instanceMatrix.array[n * 16 + k] = laid[i + k];
        spot.setXYZW(n, laid[i + 12], laid[i + 13], laid[i + 14], reach);
        n++;
      }
      mesh.count = n;
      mesh.visible = n > 0;
      mesh.instanceMatrix.needsUpdate = true;
      spot.needsUpdate = true;
    }
  }

  private layCell(x0: number, z0: number, rand: () => number): void {
    const world = this.world!;
    const range = world.heightRange(x0, x0 + CELL, z0, z0 + CELL);
    if (range.max < 1 || range.min > 5) return;
    for (let t = 0; t < 190; t++) {
      const x = x0 + rand() * CELL;
      const z = z0 + rand() * CELL;
      const pick = rand();
      const h = world.sampleBaseHeight2D(x, z);
      if (h < 0.6 || h > 5 || world.land!.beach(x, z) < 0.6) continue;
      const amount = wrackLine(x, h, z);
      const wood = pick > 0.9992 && h > 1.6;
      if (!wood && pick > amount * 0.75) continue;
      const y = world.footing(x, z);
      up.set(-(world.footing(x + 0.5, z) - world.footing(x - 0.5, z)), 1, -(world.footing(x, z + 0.5) - world.footing(x, z - 0.5))).normalize();
      turn.setFromUnitVectors(yAxis, up).multiply(yaw.setFromEuler(euler.set(0, rand() * Math.PI * 2, wood ? (rand() - 0.5) * 0.25 : 0)));
      const size = wood ? 0.5 + 1.3 * rand() * rand() : 0.5 + 0.8 * rand();
      matrix.compose(at.set(x, y + (wood ? 0.05 * size : 0), z), turn, scale.set(size, size * (0.8 + 0.6 * rand()), size * (0.8 + 0.4 * rand())));
      this.kinds[(wood ? 3 : 0) + Math.floor(rand() * 3)].next.push(...matrix.elements);
    }
  }
}

const yAxis = new Vector3(0, 1, 0);
const up = new Vector3();
const at = new Vector3();
const scale = new Vector3();
const euler = new Euler();
const turn = new Quaternion();
const yaw = new Quaternion();
const matrix = new Matrix4();

/** Turned into a mesh: rows of points, each joined to the one before it. `u` runs across a row and `v` along them. */
function meshOf(strips: { points: number[][]; across: number }[]): BufferGeometry {
  const pos: number[] = [];
  const tex: number[] = [];
  const idx: number[] = [];
  for (const { points, across } of strips) {
    const first = pos.length / 3;
    points.forEach((p, i) => {
      pos.push(...p);
      tex.push((i % across) / (across - 1), Math.floor(i / across) / (points.length / across - 1));
      if (i % across === 0 || i < across) return;
      const a = first + i;
      idx.push(a, a - 1, a - across, a - across, a - 1, a - across - 1);
    });
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute('uv', new BufferAttribute(new Float32Array(tex), 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** A tangle of ribbons about a metre wide. */
function weedGeometry(seed: number): BufferGeometry {
  const rand = random(seed * 7919);
  const strips = Array.from({ length: 13 }, (_, r) => {
    let a = rand() * Math.PI * 2;
    let x = (rand() - 0.5) * 0.34;
    let z = (rand() - 0.5) * 0.34;
    const bend = (rand() - 0.5) * 0.9;
    const wide = 0.012 + 0.026 * rand() * rand();
    const long = 0.25 + 0.5 * rand();
    const lift = 0.018 + 0.05 * rand() * (1 - r / 26);
    const points: number[][] = [];
    for (let s = 0; s <= 7; s++) {
      const t = s / 7;
      const w = wide * Math.sin(Math.PI * Math.min(0.94, 0.14 + 0.82 * t)) * (0.7 + 0.6 * rand());
      const roll = (rand() - 0.5) * 0.9;
      const y = 0.012 + lift * (0.35 + Math.abs(Math.sin(t * 7 + r))) * (1 - 0.6 * t);
      for (const side of [-1, 1]) points.push([x - Math.sin(a) * w * side, y + roll * w * side, z + Math.cos(a) * w * side]);
      a += bend * 0.35 + (rand() - 0.5) * 0.8;
      x += (Math.cos(a) * long) / 7;
      z += (Math.sin(a) * long) / 7;
    }
    return { points, across: 2 };
  });
  return meshOf(strips);
}

/** A bent trunk about two metres long, broken at both ends, with the stub of a branch. */
function woodGeometry(seed: number): BufferGeometry {
  const rand = random(seed * 6101);
  const tube = (from: Vector3, to: Vector3, thick: number, thin: number, rings: number, sway: number): { points: number[][]; across: number } => {
    const along = to.clone().sub(from).normalize();
    const side = new Vector3(-along.z, 0.2, along.x).cross(along).normalize();
    const other = along.clone().cross(side);
    const phase = rand() * 6;
    const points: number[][] = [];
    for (let s = 0; s <= rings; s++) {
      const t = s / rings;
      const c = from.clone().lerp(to, t);
      c.addScaledVector(other, Math.sin(t * 3.4 + phase) * sway);
      c.y = Math.max(c.y, thin * 0.6);
      const knot = 1 + 0.22 * Math.sin(t * 17 + phase) * rand();
      const r = (s === 0 || s === rings ? 0.15 : 1) * (thick + (thin - thick) * t) * knot;
      for (let k = 0; k <= 8; k++) {
        const a = (k / 8) * Math.PI * 2;
        const rough = 1 + 0.16 * Math.sin(k * 2.4 + phase + t * 3);
        points.push(c.clone().addScaledVector(side, Math.cos(a) * r * rough).addScaledVector(other, Math.sin(a) * r * rough).toArray());
      }
    }
    return { points, across: 9 };
  };
  const thick = 0.07 + 0.05 * rand();
  const stub = 0.15 + 0.5 * rand();
  return meshOf([
    tube(new Vector3(-1, thick, 0), new Vector3(1, thick * 0.8, 0), thick, thick * 0.55, 14, 0.1),
    tube(new Vector3(stub, thick, 0), new Vector3(stub + 0.3, thick * 2.6 + 0.1, 0.24 + 0.2 * rand()), thick * 0.5, thick * 0.25, 5, 0.02),
  ]);
}

/** Everything here sinks into the painted ground as it gets out of reach. */
function growing(m: MeshStandardNodeMaterial): Node<'vec4'> {
  const spot = attribute('aSpot', 'vec4') as unknown as Node<'vec4'>;
  m.positionNode = mix(spot.xyz, positionLocal, smoothstep(spot.w, spot.w.mul(0.8), distance(cameraPosition, spot.xyz)));
  return varying(spot, 'vSpot');
}

function weedMaterial(): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ side: DoubleSide });
  const spot = growing(m);
  const own = valueNoise2D(spot.xz.mul(3.7));
  const vein = valueNoise2D(vec2(uv().x.mul(3.0).add(spot.x), uv().y.mul(9.0)));
  m.colorNode = mix(vec3(0.03, 0.017, 0.009), vec3(0.105, 0.062, 0.022), own.mul(0.65).add(vein.mul(0.35)));
  m.roughnessNode = float(0.42).add(own.mul(0.3));
  m.metalnessNode = float(0);
  return m;
}

function woodMaterial(): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial();
  const spot = growing(m);
  const grain = valueNoise2D(vec2(uv().x.mul(34.0).add(spot.x), uv().y.mul(5.0))).mul(0.65).add(valueNoise2D(vec2(uv().x.mul(9.0), uv().y.mul(2.0).add(spot.z))).mul(0.35));
  m.colorNode = mix(vec3(0.12, 0.095, 0.07), vec3(0.42, 0.385, 0.33), smoothstep(0.2, 0.75, grain));
  m.roughnessNode = float(0.92);
  m.metalnessNode = float(0);
  return m;
}
