import {
  type BufferGeometry,
  Euler,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Quaternion,
  Vector3,
} from 'three';
import { SimplifyModifier } from 'three/addons/modifiers/SimplifyModifier.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import type { StreamStone } from '../sculpt/streamShapes.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { LIGHT } from '../core/device.js';
import { valueNoiseAt } from '../terrain/landCover.js';
import { CellSweep } from './CellSweep.js';
import type { RockAssetKey, RockAssetMap } from './rockAssets.js';
import { FLAT, random, type StoneLook, stoneMaterial, wearRound } from './stoneMaterial.js';
import { StillGroup } from '../core/StillGroup.js';

const CELL = 10; // metres
const MAX_PER_SHAPE = 2200;
/** Pictures of phones have fewer pixels for the same thing. */
const SEEN = LIGHT ? 1.5 : 1;
/** Share of the scan's vertices at each level of detail, and the apparent size (radius over distance) it is for. */
const LEVELS = [
  { keep: 1, from: 0.09 * SEEN },
  { keep: 0.3, from: 0.03 * SEEN },
  { keep: 0.09, from: 0.011 * SEEN },
  { keep: 0.03, from: 0.0016 * SEEN },
];

/** Scanned blocks with their edges, then boulders the sea has worn round, and the mean light of each photograph. */
const SHAPES: { key: RockAssetKey; light: number; worn?: { turn: [number, number, number]; round: number } }[] = [
  { key: 'cliffBlockA', light: 0.12 },
  { key: 'angularBlock', light: 0.115 },
  { key: 'cliffBlockB', light: 0.122 },
  { key: 'talusRock', light: 0.137 },
  { key: 'cliffBlockB', light: 0.122, worn: { turn: [0.9, 0, 2.3], round: 0.5 } },
  { key: 'talusRock', light: 0.137, worn: { turn: [2.2, 0.8, 0.1], round: 0.36 } },
];
const SHARP = 4;

/** Pale quartzite, grey, sandstone and slate: the beds of the cliffs they fell from. */
const TONES: [share: number, r: number, g: number, b: number][] = [
  [0.42, 0.37, 0.335, 0.285],
  [0.27, 0.265, 0.25, 0.23],
  [0.2, 0.33, 0.265, 0.19],
  [0.11, 0.16, 0.155, 0.15],
];

/** Stones of a stream: slate, quartzite and sandstone, all darker for being wet. */
const WET: [r: number, g: number, b: number][] = [[0.13, 0.13, 0.128], [0.19, 0.185, 0.17], [0.105, 0.11, 0.118], [0.23, 0.205, 0.165], [0.155, 0.165, 0.145], [0.27, 0.26, 0.24]];

interface Blocks {
  count: number;
  matrix: Float32Array;
  colour: Float32Array;
  /** Centre and diameter. */
  stone: Float32Array;
}

const emptyBlocks = (): Blocks => ({
  count: 0,
  matrix: new Float32Array(MAX_PER_SHAPE * 16),
  colour: new Float32Array(MAX_PER_SHAPE * 3),
  stone: new Float32Array(MAX_PER_SHAPE * 4),
});

const ramp = (a: number, b: number, x: number): number => Math.min(1, Math.max(0, (x - a) / (b - a)));

/**
 * What falls off the cliffs of real maps and piles up at their foot: heaps of broken rock with the largest blocks at the
 * bottom, where they rolled to, and loose ones around. They lie under cliffs, sculpted arches included, and nowhere else.
 */
export class FallenBlocks {
  public readonly group = new StillGroup();
  private readonly meshes: InstancedMesh[][] = SHAPES.map(() => []);
  private world: KarstSDFWorld | null = null;
  private readonly looks = new Map<InstancedMesh, MeshStandardNodeMaterial>();
  private readonly grey = new MeshStandardNodeMaterial({ color: 0x77746c, roughness: 0.92, metalness: 0 });
  private laid = SHAPES.map(emptyBlocks);
  private next = SHAPES.map(emptyBlocks);
  /** Those of the streams, which have nothing to do with cliffs. */
  private readonly streams = SHAPES.map(emptyBlocks);
  private readonly sweep = new CellSweep(CELL, 90, 7);
  private readonly lastPos = new Vector3(Infinity, 0, 0);

  constructor(assets: RockAssetMap, look: StoneLook) {
    this.group.name = 'FallenBlocks';
    void this.build(assets, look);
  }

  private async build(assets: RockAssetMap, look: StoneLook): Promise<void> {
    const modifier = new SimplifyModifier();
    for (const [s, shape] of SHAPES.entries()) {
      const asset = assets[shape.key];
      const material = stoneMaterial(asset.albedoMap, asset.normalMap, shape.light, look, shape.worn ? 'boulder' : 'block');
      const full = shape.worn ? wearRound(asset.geometry, shape.worn.turn, shape.worn.round) : asset.geometry;
      const count = full.getAttribute('position').count;
      for (const [l, { keep }] of LEVELS.entries()) {
        const geometry = keep === 1 ? full.clone() : await modifier.modify(full, Math.floor(count * (1 - keep)));
        this.meshes[s].push(this.addMesh(geometry, material, l < 2));
      }
    }
    this.lastPos.x = Infinity;
  }

  private addMesh(geometry: BufferGeometry, material: MeshStandardNodeMaterial, castShadow: boolean): InstancedMesh {
    geometry.setAttribute('aStone', new InstancedBufferAttribute(new Float32Array(MAX_PER_SHAPE * 4), 4));
    const mesh = new InstancedMesh(geometry, material, MAX_PER_SHAPE);
    mesh.instanceColor = new InstancedBufferAttribute(new Float32Array(MAX_PER_SHAPE * 3), 3);
    mesh.count = 0;
    mesh.visible = false;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    this.group.add(mesh);
    this.looks.set(mesh, material);
    return mesh;
  }

  /** In the mirror of the sea all of them are of one plain grey: nobody can tell there, and it is one shader, not six. */
  public plain(on: boolean): void {
    for (const levels of this.meshes) for (const m of levels) m.material = on ? this.grey : this.looks.get(m)!;
  }

  /** `world` when it stands in a real place, null on the island. */
  public setWorld(world: KarstSDFWorld | null): void {
    this.world = world;
    for (const b of this.laid) b.count = 0;
    this.lastPos.x = Infinity;
    this.invalidate();
  }

  public get hasStreamStones(): boolean {
    return this.streams.some((b) => b.count > 0);
  }

  /** Stones in the beds of streams: worn, dark with water, half sunk in the gravel. */
  public setStreamStones(stones: StreamStone[]): void {
    for (const b of this.streams) b.count = 0;
    for (const s of stones) {
      const rand = random(Math.floor(s.chance * 1e9));
      const tone = WET[Math.floor(rand() * WET.length)];
      this.add(rand, s.x, s.y, s.z, s.size, [1, ...tone], true, this.streams);
    }
    this.lastPos.x = Infinity;
  }

  /** The ground changed: lay them again, a few cells per frame, and swap when all are ready. */
  public invalidate(): void {
    for (const b of this.next) b.count = 0;
    if (this.world?.land) this.sweep.restart();
    else this.sweep.stop();
  }

  /** Once per frame. */
  public update(camPos: Vector3): void {
    // With nothing on show yet there is no picture to keep smooth.
    const steps = this.laid.every((b) => b.count === 0) ? 10 : 1;
    for (let k = 0; k < steps; k++) {
      if (!this.sweep.step((x, z, rand) => this.layCell(x, z, rand))) continue;
      [this.laid, this.next] = [this.next, this.laid];
      this.lastPos.x = Infinity;
      break;
    }
    if (this.meshes[SHAPES.length - 1].length < LEVELS.length || camPos.distanceToSquared(this.lastPos) < 9) return;
    this.lastPos.copy(camPos);
    this.meshes.forEach((levels, s) => this.sort(levels, [this.laid[s], this.streams[s]], camPos));
  }

  private sort(levels: InstancedMesh[], all: Blocks[], camPos: Vector3): void {
    const counts = levels.map(() => 0);
    for (const from of all) for (let i = 0; i < from.count; i++) {
      const o = i * 4;
      const d = Math.hypot(from.stone[o] - camPos.x, from.stone[o + 1] - camPos.y, from.stone[o + 2] - camPos.z);
      const apparent = from.stone[o + 3] / 2 / Math.max(d, 0.5);
      const level = LEVELS.findIndex((l) => apparent > l.from);
      if (level < 0) continue;
      const mesh = levels[level];
      if (counts[level] === MAX_PER_SHAPE) continue;
      const k = counts[level]++;
      (mesh.instanceMatrix.array as Float32Array).set(from.matrix.subarray(i * 16, i * 16 + 16), k * 16);
      (mesh.instanceColor!.array as Float32Array).set(from.colour.subarray(i * 3, i * 3 + 3), k * 3);
      (mesh.geometry.getAttribute('aStone').array as Float32Array).set(from.stone.subarray(o, o + 4), k * 4);
    }
    levels.forEach((mesh, l) => {
      mesh.count = counts[l];
      mesh.visible = counts[l] > 0;
      const stone = mesh.geometry.getAttribute('aStone') as InstancedBufferAttribute;
      for (const [a, size] of [[mesh.instanceMatrix, 16], [mesh.instanceColor!, 3], [stone, 4]] as const) {
        a.clearUpdateRanges();
        a.addUpdateRange(0, counts[l] * size);
        a.needsUpdate = true;
      }
    });
  }

  private layCell(x0: number, z0: number, rand: () => number): void {
    const world = this.world!;
    const land = world.land!;
    const range = world.heightRange(x0, x0 + CELL, z0, z0 + CELL);
    if (range.max < -1 || range.min > 9) return;
    const sculpted = world.modifiers.some((m) => x0 + CELL + 8 > m.minX && x0 - 8 < m.maxX && z0 + CELL + 8 > m.minZ && z0 - 8 < m.maxZ);
    const ground = (x: number, z: number): number => world.footing(x, z);
    /** 0-1: whether there is anything high beside a point for rock to fall from. */
    const under = (x: number, z: number, h: number): number => {
      let best = 0;
      for (let d = 0; d < 8; d++) {
        const dx = Math.cos((d * Math.PI) / 4);
        const dz = Math.sin((d * Math.PI) / 4);
        best = Math.max(best, ramp(2.2, 5.5, world.sampleBaseHeight2D(x + dx * 5, z + dz * 5) - h), 0.85 * ramp(5, 11, world.sampleBaseHeight2D(x + dx * 10, z + dz * 10) - h));
        if (sculpted && best < 1 && (world.evalMacroSDF(x + dx * 5, h + 4, z + dz * 5, 0) < 0 || (d === 0 && world.evalMacroSDF(x, h + 9, z, 0) < 0))) best = 1;
      }
      return best;
    };
    const fits = (x: number, z: number, h: number, size: number): boolean => {
      if (h < -1.2 || h > 8.5 || land.spray(x, h, z) < 0.3) return false;
      const beach = land.beach(x, z);
      if (beach < 0.3 && size > 1.1) return false;
      // Read wide enough to tell a ledge from the slope they would roll down.
      const [e, w, s, n] = [ground(x + 1.2, z), ground(x - 1.2, z), ground(x, z + 1.2), ground(x, z - 1.2)];
      if (Math.max(Math.abs(e - h), Math.abs(w - h), Math.abs(s - h), Math.abs(n - h)) > 0.95) return false;
      const sx = (e - w) / 2.4;
      const sz = (s - n) / 2.4;
      return sx * sx + sz * sz < (beach < 0.3 ? 0.12 : 0.36);
    };

    for (let t = 0; t < 8; t++) {
      const x = x0 + rand() * CELL;
      const z = z0 + rand() * CELL;
      const pick = rand();
      const wide = rand();
      const h = ground(x, z);
      if (!fits(x, z, h, 0)) continue;
      const chance = under(x, z, h) * (0.25 + 0.75 * ramp(0.28, 0.55, valueNoiseAt(x * 0.047 + 5.1, z * 0.047 + 17.3)));
      if (pick > chance) continue;
      const radius = 1.5 + 4.6 * wide * wide;
      const tone = pickTone(rand());
      const count = Math.round(5 + radius * radius * 2.1);
      const pile: { x: number; y: number; z: number; size: number }[] = [];
      for (let k = 0; k < count; k++) {
        const large = k < 1 + radius * 0.5;
        const size = large
          ? radius * (0.26 + 0.42 * rand()) + 0.3
          : Math.min(radius * 0.34, 0.34 * Math.pow(1 - rand(), -1 / 1.8));
        // The large ones roll to the edge; the rest fills the gaps and lies on top.
        const r = radius * (large ? 0.35 + 0.7 * rand() : Math.sqrt(rand()));
        const a = rand() * Math.PI * 2;
        const bx = x + Math.cos(a) * r;
        const bz = z + Math.sin(a) * r;
        const own = rand() < 0.22 ? pickTone(rand()) : tone;
        const by = ground(bx, bz);
        if (Math.abs(by - h) > radius * 0.9 + 1 || !fits(bx, bz, by, size)) continue;
        // The large ones lie on the ground; the rest, on it or on those that fell before.
        let rest = by;
        for (const p of large ? [] : pile) {
          const near = Math.hypot(p.x - bx, p.z - bz) / (p.size * 0.42 + size * 0.12);
          if (near < 1) rest = Math.max(rest, p.y + p.size * 0.27 * Math.sqrt(1 - near * near));
        }
        pile.push({ x: bx, y: this.add(rand, bx, rest, bz, size, own, false), z: bz, size });
      }
    }
    for (let t = 0; t < 34; t++) {
      const x = x0 + rand() * CELL;
      const z = z0 + rand() * CELL;
      const pick = rand();
      const size = Math.min(2.6, 0.46 * Math.pow(1 - rand(), -1 / 1.55));
      const rough = world.sampleBaseHeight2D(x, z);
      if (!sculpted && (rough < -3 || rough > 11)) continue;
      const beach = land.beach(x, z);
      // Sharp ones where they fell; those the sea has rolled for years anywhere on the beach, in loose groups.
      const fallen = pick < 0.34 && under(x, z, rough) > rand();
      const groups = ramp(0.3, 0.75, valueNoiseAt(x * 0.085 + 31.7, z * 0.085 + 3.9));
      const rolled = !fallen && pick > 1 - (beach > 0.5 ? 0.02 + 0.52 * groups : rough < 3 ? 0.26 : 0);
      if (!fallen && !rolled) continue;
      const h = ground(x, z);
      if (fits(x, z, h, size)) this.add(rand, x, h, z, rolled ? size * 0.8 : size, pickTone(rand()), rolled);
    }
  }

  /** Height of its middle once it lies on `ground`. */
  private add(rand: () => number, x: number, ground: number, z: number, size: number, tone: readonly number[], worn: boolean, to = this.next): number {
    const s = worn ? SHARP + Math.floor(rand() * (SHAPES.length - SHARP)) : Math.floor(rand() * SHARP);
    const into = to[s];
    if (into.count >= MAX_PER_SHAPE) return ground;
    const i = into.count++;
    const lean = worn ? 0.5 : 1.3;
    turn.setFromEuler(tilt.set((rand() - 0.5) * lean, rand() * Math.PI * 2, (rand() - 0.5) * lean));
    const tall = (worn ? 0.85 : 0.62) + 0.5 * rand();
    scale.set((size / 2) * (0.85 + rand() * 0.4), (size / 2) * tall, (size / 2) * (0.75 + rand() * 0.4));
    const y = ground + size * tall * (worn ? FLAT * (0.36 - rand() * 0.3) : 0.3 - rand() * 0.24);
    matrix.compose(at.set(x, y, z), turn, scale);
    into.matrix.set(matrix.elements, i * 16);
    const light = 0.78 + rand() * 0.42;
    into.colour.set([tone[1] * light, tone[2] * light, tone[3] * light], i * 3);
    into.stone.set([x, y, z, size], i * 4);
    return y;
  }
}

const tilt = new Euler();
const turn = new Quaternion();
const at = new Vector3();
const scale = new Vector3();
const matrix = new Matrix4();

function pickTone(share: number): readonly number[] {
  for (const t of TONES) {
    share -= t[0];
    if (share < 0) return t;
  }
  return TONES[0];
}
