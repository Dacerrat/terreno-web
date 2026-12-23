import {
  BufferAttribute,
  type BufferGeometry,
  Euler,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Quaternion,
  type Texture,
  Vector3,
} from 'three';
import { SimplifyModifier } from 'three/addons/modifiers/SimplifyModifier.js';
import {
  attribute,
  cameraPosition,
  clamp,
  distance,
  dot,
  float,
  mix,
  normalMap,
  positionLocal,
  positionWorld,
  smoothstep,
  texture,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { applyIntertidalZone } from '../terrain/cliffGeology.js';
import { PEBBLE_REACH, shingleBank, STONE_REACH, valueNoiseAt } from '../terrain/landCover.js';
import { ROCK_DETAIL_LAYER } from './CliffRocksGPU.js';
import type { RockAssetKey, RockAssetMap } from './rockAssets.js';

const CELL = 8; // metres
const DETAIL_REACH = 9;
const CELLS_PER_FRAME = 2;

/** Scanned rocks worn round: which one, how it lies, how round (0-1) and the mean light of its photograph. */
const SHAPES: { key: RockAssetKey; turn: [number, number, number]; round: number; light: number }[] = [
  { key: 'talusRock', turn: [0.4, 0, 1.2], round: 0.5, light: 0.137 },
  { key: 'angularBlock', turn: [1.9, 0.3, 0.2], round: 0.55, light: 0.115 },
  { key: 'cliffBlockB', turn: [0.9, 0, 2.3], round: 0.6, light: 0.122 },
  { key: 'talusRock', turn: [2.2, 0.8, 0.1], round: 0.3, light: 0.137 },
];
const FLAT = 0.62; // height over width

/** Grey quartzite, dark slate, warm sandstone, rust and a little white quartz. */
const TONES: [share: number, r: number, g: number, b: number][] = [
  [0.4, 0.235, 0.238, 0.245],
  [0.24, 0.1, 0.103, 0.11],
  [0.21, 0.275, 0.248, 0.212],
  [0.1, 0.235, 0.158, 0.1],
  [0.05, 0.44, 0.425, 0.39],
];

interface StoneSet {
  /** One list per shape. */
  matrix: number[][];
  colour: number[][];
  /** Centre and diameter. */
  stone: number[][];
}

interface StoneCell {
  cobbles: StoneSet;
  pebbles: StoneSet | null;
}

interface Shared {
  uTime: Node<'float'>;
  uWindSpeed: Node<'float'>;
  uWindDir: Node<'vec2'>;
  foamTex: Texture;
}

const emptySet = (): StoneSet => ({ matrix: SHAPES.map(() => []), colour: SHAPES.map(() => []), stone: SHAPES.map(() => []) });

/**
 * The stones of a shingle beach around the camera, as real geometry: scanned rocks worn round, each with its own size,
 * lie and colour. Sizes follow the law of real shingle (many small, few large) and places are plain chance, thicker
 * where storms heap them up, so there is no pattern to find.
 */
export class BeachStones {
  public readonly group = new Group();
  private readonly cells = new Map<string, StoneCell>();
  private near: InstancedMesh[] = [];
  private far: InstancedMesh[] = [];
  private small: InstancedMesh[] = [];
  private world: KarstSDFWorld | null = null;
  private shownKey = '';
  private stale = true;

  constructor(assets: RockAssetMap, shared: Shared) {
    this.group.name = 'BeachStones';
    this.group.visible = false;
    void this.build(assets, shared);
  }

  /** `world` when it stands in a real place, null on the island (whose beaches are sand). */
  public setWorld(world: KarstSDFWorld | null): void {
    this.world = world;
    this.invalidate();
  }

  /** The ground changed: lay the stones again. */
  public invalidate(): void {
    this.cells.clear();
    this.stale = true;
  }

  private async build(assets: RockAssetMap, shared: Shared): Promise<void> {
    const modifier = new SimplifyModifier();
    for (const shape of SHAPES) {
      const asset = assets[shape.key];
      const material = stoneMaterial(asset.albedoMap, asset.normalMap, shape.light, shared);
      const worn = wearRound(asset.geometry, shape.turn, shape.round);
      const count = worn.getAttribute('position').count;
      const reduced = async (keep: number): Promise<BufferGeometry> => modifier.modify(worn, Math.floor(count * (1 - keep)));
      this.near.push(this.addMesh(await reduced(0.32), material, 2500, true));
      this.far.push(this.addMesh(await reduced(0.07), material, 9000, false));
      this.small.push(this.addMesh(await reduced(0.04), material, 12000, false));
    }
    this.stale = true;
  }

  private addMesh(source: BufferGeometry, material: MeshStandardNodeMaterial, max: number, castShadow: boolean): InstancedMesh {
    const geometry = source.clone();
    geometry.setAttribute('aStone', new InstancedBufferAttribute(new Float32Array(max * 4), 4));
    const mesh = new InstancedMesh(geometry, material, max);
    mesh.instanceColor = new InstancedBufferAttribute(new Float32Array(max * 3), 3);
    mesh.count = 0;
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false; // already gathered around the camera
    mesh.layers.set(ROCK_DETAIL_LAYER);
    this.group.add(mesh);
    return mesh;
  }

  /** Once per frame. Cheap unless the camera moved to another cell. */
  public update(camPos: Vector3, enabled: boolean): void {
    this.group.visible = enabled && this.world !== null && this.small.length === SHAPES.length && camPos.y < STONE_REACH + 6;
    if (!this.group.visible) return;
    const wanted: { key: string; cx: number; cz: number; d: number }[] = [];
    const span = Math.ceil(STONE_REACH / CELL);
    const ccx = Math.floor(camPos.x / CELL);
    const ccz = Math.floor(camPos.z / CELL);
    for (let cz = ccz - span; cz <= ccz + span; cz++) {
      for (let cx = ccx - span; cx <= ccx + span; cx++) {
        const d = Math.hypot((cx + 0.5) * CELL - camPos.x, (cz + 0.5) * CELL - camPos.z) - CELL * 0.7;
        if (d < STONE_REACH) wanted.push({ key: `${cx},${cz}`, cx, cz, d });
      }
    }
    wanted.sort((a, b) => a.d - b.d);
    let budget = CELLS_PER_FRAME;
    for (const w of wanted) {
      if (budget === 0) break;
      const cell = this.cells.get(w.key);
      const pebbles = w.d < PEBBLE_REACH;
      if (cell && (cell.pebbles || !pebbles)) continue;
      this.cells.set(w.key, this.layCell(w.cx, w.cz, pebbles));
      this.stale = true;
      budget--;
    }
    const shownKey = `${ccx},${ccz}`;
    if (!this.stale && shownKey === this.shownKey) return;
    this.shownKey = shownKey;
    this.stale = false;
    const ready = wanted.flatMap((w) => {
      const cell = this.cells.get(w.key);
      return cell ? [{ d: w.d, cell }] : [];
    });
    this.fill(this.near, ready.filter((r) => r.d < DETAIL_REACH).map((r) => r.cell.cobbles));
    this.fill(this.far, ready.filter((r) => r.d >= DETAIL_REACH).map((r) => r.cell.cobbles));
    this.fill(this.small, ready.flatMap((r) => (r.d < PEBBLE_REACH && r.cell.pebbles ? [r.cell.pebbles] : [])));
    // Forget cells left far behind.
    if (this.cells.size > 260) {
      const keep = new Set(wanted.map((w) => w.key));
      for (const key of this.cells.keys()) if (!keep.has(key)) this.cells.delete(key);
    }
  }

  private fill(meshes: InstancedMesh[], sets: StoneSet[]): void {
    meshes.forEach((mesh, s) => {
      const stone = mesh.geometry.getAttribute('aStone') as InstancedBufferAttribute;
      const max = stone.count;
      let n = 0;
      for (const set of sets) {
        const take = Math.min(set.stone[s].length / 4, max - n);
        if (take <= 0) continue;
        (mesh.instanceMatrix.array as Float32Array).set(take * 4 < set.stone[s].length ? set.matrix[s].slice(0, take * 16) : set.matrix[s], n * 16);
        (mesh.instanceColor!.array as Float32Array).set(take * 4 < set.stone[s].length ? set.colour[s].slice(0, take * 3) : set.colour[s], n * 3);
        (stone.array as Float32Array).set(take * 4 < set.stone[s].length ? set.stone[s].slice(0, take * 4) : set.stone[s], n * 4);
        n += take;
      }
      mesh.count = n;
      mesh.visible = n > 0;
      for (const [a, size] of [[mesh.instanceMatrix, 16], [mesh.instanceColor!, 3], [stone, 4]] as const) {
        a.clearUpdateRanges();
        a.addUpdateRange(0, n * size);
        a.needsUpdate = true;
      }
    });
  }

  private layCell(cx: number, cz: number, withPebbles: boolean): StoneCell {
    const cell: StoneCell = { cobbles: emptySet(), pebbles: withPebbles ? emptySet() : null };
    const world = this.world!;
    const land = world.land!;
    const rand = random(cx * 73856093 + cz * 19349663);
    const ground = (x: number, z: number): number => world.editedGround(x, z, 0) ?? world.sampleBaseHeight2D(x, z);
    // One metre bins of what is already lying there: [x, z, radius, ...].
    const bins: number[][] = Array.from({ length: CELL * CELL }, () => []);
    const crowded = (x: number, z: number, r: number): boolean => {
      const bx = Math.floor(x - cx * CELL);
      const bz = Math.floor(z - cz * CELL);
      for (let j = Math.max(0, bz - 1); j <= Math.min(CELL - 1, bz + 1); j++) {
        for (let i = Math.max(0, bx - 1); i <= Math.min(CELL - 1, bx + 1); i++) {
          const bin = bins[j * CELL + i];
          for (let k = 0; k < bin.length; k += 3) {
            const reach = (bin[k + 2] + r) * 0.74; // they touch and lean on each other
            const dx = bin[k] - x;
            const dz = bin[k + 1] - z;
            if (dx * dx + dz * dz < reach * reach) return true;
          }
        }
      }
      return false;
    };
    const scatter = (set: StoneSet, perM2: number, min: number, max: number): void => {
      const tries = Math.round(perM2 * CELL * CELL);
      for (let t = 0; t < tries; t++) {
        const x = (cx + rand()) * CELL;
        const z = (cz + rand()) * CELL;
        const chance = rand();
        const pick = rand();
        const h = ground(x, z);
        if (h < -0.9 || h > 5.2 || land.beach(x, z) < 0.5) continue;
        const bank = shingleBank(x, h, z);
        const heap = valueNoiseAt(x * 0.62 + 3.7, z * 0.62 + 8.1) * 0.6 + valueNoiseAt(x * 1.7 + 11.3, z * 1.7 + 2.9) * 0.4;
        if (chance > (0.2 + 0.8 * bank) * Math.min(1, Math.max(0.2, (heap - 0.18) / 0.32))) continue;
        // Many small, few large.
        const size = Math.min(max, min * Math.pow(1 - pick, -1 / 2.2) * (0.85 + 0.4 * bank));
        if (crowded(x, z, size / 2)) continue;
        const sx = (ground(x + 0.6, z) - ground(x - 0.6, z)) / 1.2;
        const sz = (ground(x, z + 0.6) - ground(x, z - 0.6)) / 1.2;
        if (sx * sx + sz * sz > 0.5) continue;
        bins[Math.floor(z - cz * CELL) * CELL + Math.floor(x - cx * CELL)].push(x, z, size / 2);
        this.addStone(set, rand, x, h, z, sx, sz, size);
      }
    };
    scatter(cell.cobbles, 24, 0.14, 0.62);
    if (cell.pebbles) scatter(cell.pebbles, 90, 0.06, 0.14);
    return cell;
  }

  private addStone(set: StoneSet, rand: () => number, x: number, h: number, z: number, sx: number, sz: number, size: number): void {
    const s = Math.floor(rand() * SHAPES.length);
    // Laid on the slope, a little askew, facing anywhere, half buried or loose on top.
    up.set(-sx + (rand() - 0.5) * 0.55, 1, -sz + (rand() - 0.5) * 0.55).normalize();
    turn.setFromUnitVectors(yAxis, up).multiply(yaw.setFromAxisAngle(yAxis, rand() * Math.PI * 2));
    const tall = 0.72 + rand() * 0.6;
    const half = (size / 2) * FLAT * tall;
    const y = h + half * (0.72 - rand() * 0.75);
    scale.set((size / 2) * (0.82 + rand() * 0.4), (size / 2) * tall, (size / 2) * (0.74 + rand() * 0.36));
    matrix.compose(at.set(x, y, z), turn, scale);
    for (let i = 0; i < 16; i++) set.matrix[s].push(matrix.elements[i]);
    let share = rand();
    let tone = TONES[0];
    for (const t of TONES) {
      tone = t;
      share -= t[0];
      if (share < 0) break;
    }
    const light = 0.72 + rand() * 0.55;
    set.colour[s].push(tone[1] * light, tone[2] * light, tone[3] * light);
    set.stone[s].push(x, y, z, size);
  }
}

const yAxis = new Vector3(0, 1, 0);
const up = new Vector3();
const at = new Vector3();
const scale = new Vector3();
const turn = new Quaternion();
const yaw = new Quaternion();
const matrix = new Matrix4();

/** Small repeatable generator (mulberry32): the same stones every time one comes back. */
function random(seed: number): () => number {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Turns a scanned rock over, wears its corners down as the sea does and flattens it a little. */
function wearRound(source: BufferGeometry, angles: [number, number, number], round: number): BufferGeometry {
  const g = source.clone();
  g.applyQuaternion(new Quaternion().setFromEuler(new Euler(...angles)));
  g.computeBoundingBox();
  const centre = g.boundingBox!.getCenter(new Vector3());
  g.translate(-centre.x, -centre.y, -centre.z);
  const pos = g.getAttribute('position') as BufferAttribute;
  const nor = g.getAttribute('normal') as BufferAttribute;
  const p = new Vector3();
  const n = new Vector3();
  const out = new Vector3();
  let mean = 0;
  for (let i = 0; i < pos.count; i++) mean += p.fromBufferAttribute(pos, i).length() / pos.count;
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i).divideScalar(mean);
    n.fromBufferAttribute(nor, i);
    out.copy(p).normalize();
    p.lerp(out, round);
    n.lerp(out, round * 0.85);
    pos.setXYZ(i, p.x, p.y * FLAT, p.z);
    n.set(n.x, n.y / FLAT, n.z).normalize();
    nor.setXYZ(i, n.x, n.y, n.z);
  }
  return g;
}

function stoneMaterial(albedo: Texture, normals: Texture, light: number, shared: Shared): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ fog: true });
  const stone = attribute('aStone', 'vec4') as unknown as Node<'vec4'>;
  // They grow out of the painted ground instead of popping up.
  const here = distance(cameraPosition, stone.xyz);
  const reach = mix(float(PEBBLE_REACH), float(STONE_REACH), smoothstep(0.135, 0.145, stone.w));
  m.positionNode = mix(stone.xyz, positionLocal, smoothstep(reach, reach.mul(0.8), here));

  // The photograph gives the grain and the veins; each stone its own colour (the instance's, multiplied by three).
  const scan = texture(albedo, uv()).xyz;
  const grain = clamp(dot(scan, vec3(0.299, 0.587, 0.114)).div(light), 0.3, 2.1);
  const chroma = mix(vec3(1.0), scan.div(dot(scan, vec3(0.333))).clamp(0.6, 1.5), 0.22);
  const vStone = varying(stone, 'vStone');
  const fromBase = clamp(positionWorld.y.sub(vStone.y).div(vStone.w.mul(0.6)).add(0.5), 0.0, 1.0);
  const tidal = applyIntertidalZone(
    chroma.mul(grain),
    float(0.86),
    mix(float(0.35), float(1.0), smoothstep(0.0, 0.6, fromBase)),
    positionWorld,
    float(1.0),
    float(1.0),
    shared.uTime,
    shared.uWindSpeed,
    vec2(0.0, 1.0),
    shared.uWindDir,
    shared.foamTex,
  );
  m.colorNode = tidal.albedo;
  // Worn stone stays dull even when wet: a mirror would give the shape away.
  m.roughnessNode = clamp(tidal.roughness, 0.32, 0.95);
  m.metalnessNode = float(0.0);
  m.aoNode = tidal.ao;
  m.normalNode = normalMap(texture(normals, uv()), vec2(0.9, 0.9));
  return m;
}
