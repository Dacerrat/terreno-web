import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  Group,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Mesh,
  Vector3,
} from 'three';
import {
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  float,
  Fn,
  fract,
  length,
  max,
  mix,
  normalize,
  positionGeometry,
  positionWorld,
  pow,
  sin,
  smoothstep,
  step,
  transformNormalToView,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type { MeshStandardNodeMaterial } from 'three/webgpu';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';
import { random } from '../rocks/stoneMaterial.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import type { RealLand } from '../sdf/realMap.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import { PlantedMaterial } from '../terrain/PlantedMaterial.js';
import { fieldAt, fieldColour, grassHeight, grassPatches, HAY, HEDGE, meadowColour, valueNoiseAt, wildCover } from '../terrain/landCover.js';

const PATCH = 4; // metres
const CHUNK = 48;
const SIDE = CHUNK / PATCH;
/** Metres from the camera to the last blade, and to where blades have all their bends. */
const REACH = 24;
const CLOSE = 6;
const PATCHES_PER_FRAME = 7;
const MAX_CLOSE = 7000;
const MAX_FAR = 20000;
/** Tone of a wild meadow, which has none: those of fields go from 0 to 1. */
const WILD = -1;

/** Share of the clumps still standing at a distance. Twin of `shareNode`. */
const shareAt = (d: number): number => 1 - 0.75 * Math.min(1, Math.max(0, (d - CLOSE) / (REACH - CLOSE)));
const shareNode = (d: Node<'float'>): Node<'float'> => float(1.0).sub(clamp(d.sub(CLOSE).div(REACH - CLOSE), 0.0, 1.0).mul(0.75));

export interface GrassLook {
  uSunDir: Node<'vec3'>;
  uTime: Node<'float'>;
  uWindSpeed: Node<'float'>;
  uWindDir: Node<'vec2'>;
  uWindStrength: Node<'float'>;
  uHeightScale: Node<'float'>;
  skyShader: SkyShaderNodes;
}

/** 0-1: how well plants grow at a point of the ground, by its slope, height, shade and shape. */
export type Suitability = (x: number, y: number, z: number, ny: number, ao: number, curvature: number) => number;

/** Ground of one chunk with its triangles sorted into patches. */
interface Ground {
  geometry: BufferGeometry;
  /** Triangles in order of patch, and where those of each patch start. */
  order: Uint32Array;
  start: Uint32Array;
}

/** Clumps in order of rank, so that a share of them is simply the first so many. */
interface Patch {
  count: number;
  y: number;
  /** Where each stands and how it is turned. */
  spot: Float32Array;
  /** Which way is up, and its rank. */
  lie: Float32Array;
  /** Height, spread, tone of its field and light its place gets. */
  grow: Float32Array;
  stale: boolean;
}

/**
 * Real blades of grass around one's feet, on the meadows and fields of real maps. Further away the painted tufts of
 * ProceduralGrass are enough; from up close they are flat pictures, and one sees it.
 */
export class NearGrass {
  public readonly group = new Group();
  private land: RealLand | null = null;
  private readonly ground = new Map<string, Ground>();
  private readonly patches = new Map<string, Patch>();
  private readonly close: Mesh;
  private readonly far: Mesh;
  private readonly lastPos = new Vector3(Infinity, 0, 0);
  private changed = true;

  constructor(
    look: GrassLook,
    private readonly suitability: Suitability,
  ) {
    this.group.name = 'NearGrass';
    const material = bladeMaterial(look);
    this.close = this.addMesh(clumpGeometry(9, [0, 0.32, 0.68]), material, MAX_CLOSE);
    this.far = this.addMesh(clumpGeometry(KEPT, [0, 0.55]), material, MAX_FAR);
  }

  private addMesh(clump: BufferGeometry, material: MeshStandardNodeMaterial, max: number): Mesh {
    const geometry = new InstancedBufferGeometry().copy(clump as InstancedBufferGeometry);
    for (const name of ['aSpot', 'aLie', 'aGrow']) geometry.setAttribute(name, new InstancedBufferAttribute(new Float32Array(max * 4), 4));
    geometry.instanceCount = 0;
    const mesh = new Mesh(geometry, material);
    mesh.visible = false;
    mesh.frustumCulled = false;
    mesh.receiveShadow = true;
    mesh.renderOrder = -1;
    mesh.layers.set(ROCK_DETAIL_LAYER);
    this.group.add(mesh);
    return mesh;
  }

  public setLand(land: RealLand | null): void {
    this.land = land;
    this.clear();
  }

  public clear(): void {
    this.ground.clear();
    this.patches.clear();
    this.changed = true;
  }

  /** A chunk of the editable square was meshed: its grass grows again there, a few patches per frame. */
  public setGround(mesh: Mesh): void {
    if (!this.land) return;
    const [, cx, cz] = mesh.name.split('_').map(Number);
    this.ground.set(`${cx},${cz}`, sortTriangles(mesh.geometry, -SDF_HALF_XZ + cx * CHUNK, -SDF_HALF_XZ + cz * CHUNK));
    for (const [key, patch] of this.patches) {
      const [ix, iz] = key.split(',').map(Number);
      if (Math.floor(ix / SIDE) === cx && Math.floor(iz / SIDE) === cz) patch.stale = true;
    }
  }

  /** The ground is moving there: no grass until it settles. */
  public disturb(bounds: { minX: number; maxX: number; minZ: number; maxZ: number }): void {
    for (const p of this.patches.values()) {
      for (let i = 0; i < p.count; i++) {
        const x = p.spot[i * 4];
        const z = p.spot[i * 4 + 2];
        if (x < bounds.minX || x > bounds.maxX || z < bounds.minZ || z > bounds.maxZ || p.grow[i * 4] === 0) continue;
        p.grow[i * 4] = 0;
        this.changed = true;
      }
    }
  }

  /** Once per frame. Triangles drawn. */
  public update(camPos: Vector3): number {
    const land = this.land;
    const over = land ? camPos.y - land.height(camPos.x, camPos.z) : Infinity;
    if (!land || over > REACH + 12) {
      this.close.visible = this.far.visible = false;
      return 0;
    }
    const span = Math.ceil(REACH / PATCH);
    const cx = Math.floor((camPos.x + SDF_HALF_XZ) / PATCH);
    const cz = Math.floor((camPos.z + SDF_HALF_XZ) / PATCH);
    const wanted: { key: string; ix: number; iz: number; d: number }[] = [];
    for (let iz = cz - span; iz <= cz + span; iz++) {
      for (let ix = cx - span; ix <= cx + span; ix++) {
        const d = Math.hypot((ix + 0.5) * PATCH - SDF_HALF_XZ - camPos.x, (iz + 0.5) * PATCH - SDF_HALF_XZ - camPos.z) - PATCH * 0.71;
        if (d < REACH) wanted.push({ key: `${ix},${iz}`, ix, iz, d });
      }
    }
    wanted.sort((a, b) => a.d - b.d);
    let missing = 0;
    for (const w of wanted) if (this.patches.get(w.key)?.stale !== false) missing++;
    let budget = missing > 60 ? PATCHES_PER_FRAME * 3 : PATCHES_PER_FRAME; // just arrived
    for (const { key, ix, iz } of wanted) {
      if (budget === 0) break;
      if (this.patches.get(key)?.stale === false) continue;
      const ground = this.ground.get(`${Math.floor(ix / SIDE)},${Math.floor(iz / SIDE)}`);
      if (!ground) continue;
      this.patches.set(key, this.grow(ground, ix, iz));
      this.changed = true;
      budget--;
    }
    if (this.changed || camPos.distanceToSquared(this.lastPos) > 0.7) {
      this.changed = false;
      this.lastPos.copy(camPos);
      this.gather(wanted.map((w) => ({ d: w.d, patch: this.patches.get(w.key) })), camPos);
      if (this.patches.size > 700) {
        const keep = new Set(wanted.map((w) => w.key));
        for (const key of this.patches.keys()) if (!keep.has(key)) this.patches.delete(key);
      }
    }
    return [this.close, this.far].reduce((sum, m) => {
      const g = m.geometry as InstancedBufferGeometry;
      return sum + (m.visible ? (g.instanceCount * g.index!.count) / 3 : 0);
    }, 0);
  }

  private gather(around: { d: number; patch: Patch | undefined }[], camPos: Vector3): void {
    const filled = [0, 0];
    [this.close, this.far].forEach((mesh, far) => {
      const [spot, lie, grow] = ['aSpot', 'aLie', 'aGrow'].map((n) => mesh.geometry.getAttribute(n) as InstancedBufferAttribute);
      let n = 0;
      for (const { d, patch } of around) {
        if (!patch || patch.count === 0) continue;
        const reach = Math.hypot(Math.max(d, 0), Math.max(0, Math.abs(camPos.y - patch.y) - PATCH * 0.7));
        if (reach > REACH || (reach > CLOSE - 1 ? 1 : 0) !== far) continue;
        const take = Math.min(Math.ceil(patch.count * Math.min(1, shareAt(reach) * 1.12)), spot.count - n);
        if (take <= 0) continue;
        (spot.array as Float32Array).set(patch.spot.subarray(0, take * 4), n * 4);
        (lie.array as Float32Array).set(patch.lie.subarray(0, take * 4), n * 4);
        (grow.array as Float32Array).set(patch.grow.subarray(0, take * 4), n * 4);
        n += take;
      }
      filled[far] = n;
      for (const a of [spot, lie, grow]) {
        a.clearUpdateRanges();
        a.addUpdateRange(0, n * 4);
        a.needsUpdate = n > 0;
      }
      (mesh.geometry as InstancedBufferGeometry).instanceCount = n;
      mesh.visible = n > 0;
    });
  }

  private grow(ground: Ground, ix: number, iz: number): Patch {
    const land = this.land!;
    const g = ground.geometry;
    const [pos, nor, ao, curv] = ['position', 'normal', 'aCavityAO', 'aCurvature'].map((n) => g.getAttribute(n).array as Float32Array);
    const idx = g.index!.array;
    const rand = random(ix * 83492791 + iz * 19349669 + 5);
    const bin = (iz % SIDE) * SIDE + (ix % SIDE);
    const found: number[] = [];
    let level = 0;
    for (let t = ground.start[bin]; t < ground.start[bin + 1]; t++) {
      const [a, b, c] = [idx[ground.order[t] * 3], idx[ground.order[t] * 3 + 1], idx[ground.order[t] * 3 + 2]];
      const at = (v: Float32Array, k: number, u: number, w: number): number => v[a * 3 + k] * (1 - u - w) + v[b * 3 + k] * u + v[c * 3 + k] * w;
      const mean = (v: Float32Array): number => (v[a] + v[b] + v[c]) / 3;
      const x = at(pos, 0, 1 / 3, 1 / 3);
      const y = at(pos, 1, 1 / 3, 1 / 3);
      const z = at(pos, 2, 1 / 3, 1 / 3);
      level = y;
      const ny = at(nor, 1, 1 / 3, 1 / 3);
      if (ny < 0.5) continue;
      const suit = this.suitability(x, y, z, ny, mean(ao), mean(curv));
      if (suit < 0.12) continue;
      const e1 = [0, 1, 2].map((k) => pos[b * 3 + k] - pos[a * 3 + k]);
      const e2 = [0, 1, 2].map((k) => pos[c * 3 + k] - pos[a * 3 + k]);
      const area = 0.5 * Math.hypot(e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]);
      const field = land.pasture(x, z) > 0.5 ? { ...fieldAt(x, z) } : null;
      const wild = field ? null : wildCover(x, z);
      // Under closed scrub there is only litter; in its openings and along hedges the grass is tall.
      const perM2 = field ? (field.toHedge < HEDGE ? 5 : field.tone > HAY ? 16 : 38) : 3 + 13 * Math.min(1, wild!.glade * 1.5) * (1 - 0.6 * wild!.thick);
      const count = Math.floor(area * perM2 * Math.sqrt(suit) + rand());
      for (let k = 0; k < count; k++) {
        let u = rand();
        let w = rand();
        if (u + w > 1) [u, w] = [1 - u, 1 - w];
        const px = at(pos, 0, u, w);
        const pz = at(pos, 2, u, w);
        const tuft = valueNoiseAt(px * 0.9 + 7.7, pz * 0.9 + 2.9);
        const tall = field ? grassHeight(field, px, pz) : 0.62 + 0.95 * valueNoiseAt(px * 0.29 + 9.4, pz * 0.29 + 2.6);
        const height = (tall < 0.62 ? 0.26 * tall : 0.3 * tall) * (0.62 + 0.5 * tuft + 0.5 * rand()) * (0.45 + 0.55 * Math.min(1, suit * 1.6));
        found.push(px, at(pos, 1, u, w) - 0.012, pz, rand() * Math.PI * 2);
        found.push(at(nor, 0, u, w), at(nor, 1, u, w), at(nor, 2, u, w), rand());
        found.push(height, tall < 0.62 ? 0.11 + 0.07 * rand() : 0.07 + 0.11 * rand(), field ? field.tone : WILD, Math.min(1, mean(ao) * 1.1));
      }
    }
    const count = found.length / 12;
    const patch: Patch = {
      count,
      y: level,
      spot: new Float32Array(count * 4),
      lie: new Float32Array(count * 4),
      grow: new Float32Array(count * 4),
      stale: false,
    };
    const byRank = Array.from({ length: count }, (_, i) => i).sort((a, b) => found[a * 12 + 7] - found[b * 12 + 7]);
    byRank.forEach((from, i) => {
      for (let k = 0; k < 4; k++) {
        patch.spot[i * 4 + k] = found[from * 12 + k];
        patch.lie[i * 4 + k] = found[from * 12 + 4 + k];
        patch.grow[i * 4 + k] = found[from * 12 + 8 + k];
      }
      patch.lie[i * 4 + 3] = (i + 0.5) / count;
    });
    return patch;
  }
}

function sortTriangles(geometry: BufferGeometry, x0: number, z0: number): Ground {
  const pos = geometry.getAttribute('position').array;
  const idx = geometry.index!.array;
  const triangles = Math.floor(Math.min(idx.length, geometry.drawRange.count) / 3);
  const start = new Uint32Array(SIDE * SIDE + 1);
  const bins = new Uint16Array(triangles);
  const bin = (v: number): number => Math.min(SIDE - 1, Math.max(0, Math.floor(v / PATCH)));
  for (let t = 0; t < triangles; t++) {
    const [a, b, c] = [idx[t * 3] * 3, idx[t * 3 + 1] * 3, idx[t * 3 + 2] * 3];
    bins[t] = bin((pos[a + 2] + pos[b + 2] + pos[c + 2]) / 3 - z0) * SIDE + bin((pos[a] + pos[b] + pos[c]) / 3 - x0);
    start[bins[t] + 1]++;
  }
  for (let k = 0; k < SIDE * SIDE; k++) start[k + 1] += start[k];
  const next = start.slice();
  const order = new Uint32Array(triangles);
  for (let t = 0; t < triangles; t++) order[next[bins[t]]++] = t;
  return { geometry, order, start };
}

/** Blades of a clump that also stand further away; the others only show up close. */
const KEPT = 6;

/**
 * A few blades that lean out and bend over, one metre tall: the shader gives each clump its height and spread, and each
 * blade its width. `at`: heights of the bends along a blade; it ends in a point. The first blades are always the same.
 */
function clumpGeometry(blades: number, at: number[]): BufferGeometry {
  const rand = random(977);
  const pos: number[] = [];
  const tex: number[] = [];
  const own: number[] = [];
  const idx: number[] = [];
  for (let b = 0; b < blades; b++) {
    const a = b * 2.4 + rand() * 0.9;
    const r = Math.sqrt(rand());
    const out = a + (rand() - 0.5) * 2.2;
    const lean = 0.08 + 0.34 * rand();
    const curl = 0.12 + 0.62 * rand() * rand();
    const long = 0.55 + 0.55 * rand();
    const chance = rand() * 0.999 + (b < KEPT ? 0 : 1);
    const twist = (rand() - 0.5) * 0.7;
    const first = pos.length / 3;
    const point = (t: number, side: number): void => {
      const reach = (lean * t + curl * t * t) * long;
      pos.push(Math.cos(out) * reach, t * (1 - 0.34 * curl * t) * long, Math.sin(out) * reach);
      tex.push(side, t);
      own.push(Math.cos(a) * r, Math.sin(a) * r, chance, out + Math.PI / 2 + twist * t);
    };
    at.forEach((t, i) => {
      point(t, -1);
      point(t, 1);
      if (i > 0) idx.push(first + i * 2 - 2, first + i * 2 - 1, first + i * 2, first + i * 2 - 1, first + i * 2 + 1, first + i * 2);
    });
    point(1, 0);
    const n = at.length * 2;
    idx.push(first + n - 2, first + n - 1, first + n);
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute('uv', new BufferAttribute(new Float32Array(tex), 2));
  g.setAttribute('aBlade', new BufferAttribute(new Float32Array(own), 4));
  g.setIndex(idx);
  return g;
}

function bladeMaterial(look: GrassLook): MeshStandardNodeMaterial {
  const { uSunDir, uTime, uWindSpeed, uWindDir, uWindStrength, uHeightScale, skyShader } = look;
  const m = new PlantedMaterial({ side: DoubleSide, fog: true });
  m.shineNode = float(0.22);
  const spot = attribute('aSpot', 'vec4') as unknown as Node<'vec4'>;
  const lie = attribute('aLie', 'vec4') as unknown as Node<'vec4'>;
  const grow = attribute('aGrow', 'vec4') as unknown as Node<'vec4'>;
  const blade = attribute('aBlade', 'vec4') as unknown as Node<'vec4'>;
  const across = uv().x;
  const along = uv().y;
  const xz = spot.xz;
  const camDist = length(spot.xyz.sub(cameraPosition));

  const up = normalize(mix(vec3(0.0, 1.0, 0.0), lie.xyz, 0.55));
  const right = normalize(cross(up, vec3(cos(spot.w), 0.0, sin(spot.w))));
  const forward = cross(right, up);
  const world = (x: Node<'float'>, z: Node<'float'>): Node<'vec3'> => right.mul(x).add(forward.mul(z));

  const share = shareNode(camDist);
  const standing = smoothstep(share.mul(1.12), share, lie.w).mul(smoothstep(REACH, REACH * 0.82, camDist));
  const extra = step(1.0, blade.z);
  const height = grow.x.mul(standing).mul(uHeightScale).mul(mix(float(1.0), smoothstep(CLOSE - 1, CLOSE - 3, camDist), extra));
  const toCam = normalize(cameraPosition.sub(spot.xyz));
  const edge = world(cos(blade.w), sin(blade.w));
  const facing = normalize(cross(up, toCam));
  // Seen edge-on a blade would vanish: it turns a little towards the eye.
  const side = normalize(edge.add(facing.mul(step(0.0, dot(edge, facing)).mul(2.0).sub(1.0)).mul(0.8)));
  const half = fract(blade.z)
    .mul(0.0014)
    .add(0.0014)
    .mul(clamp(grow.x.mul(3.4).add(0.45), 0.65, 1.5))
    .mul(float(1.0).sub(along.mul(along).mul(0.72)))
    .add(camDist.mul(0.0004).mul(along.mul(-0.6).add(1.0)));

  // The same rolling gusts that bend the tufts (`evalWindWave` in ProceduralGrass.ts).
  const wave = Fn(() => {
    const dir = normalize(uWindDir);
    const speed = uWindSpeed.mul(1.85).add(2.2);
    const a = dot(xz, dir);
    const warp = valueNoise2D(xz.mul(0.018).sub(dir.mul(uTime.mul(0.08)))).mul(4.2);
    const swell = sin(a.mul(0.22).sub(uTime.mul(speed)).add(warp)).mul(0.5).add(0.5);
    return pow(clamp(swell, 0.0, 1.0), 2.15);
  })();
  const flutter = sin(uTime.mul(5.1).add(blade.z.mul(17.0)).add(dot(xz, vec2(3.1, 4.7)))).mul(0.07);
  const push = wave.mul(0.92).add(0.04).add(flutter).mul(uWindStrength).mul(uWindSpeed.mul(0.55).add(0.5)).mul(height).mul(along.mul(along)).mul(0.5);

  const root = world(blade.x, blade.y).mul(grow.y);
  const bent = world(positionGeometry.x, positionGeometry.z).add(up.mul(positionGeometry.y)).mul(height);
  const blow = vec3(uWindDir.x, 0.0, uWindDir.y).normalize().mul(push);
  m.positionNode = spot.xyz.add(root).add(bent).add(blow).add(side.mul(across).mul(half).mul(step(0.004, height)));

  // --- colour: that of the meadow or field it grows in, dark at the foot, each blade its own green, some dry
  const { vary, wide } = grassPatches(xz);
  const inField = step(0.0, grow.z);
  const chance = fract(blade.z.mul(7.31).add(lie.w.mul(13.7)));
  const own = fract(chance.mul(5.17).add(blade.x.mul(3.3)));
  const around = mix(meadowColour(vary, wide), fieldColour(max(grow.z, 0.0), vary), inField);
  const green = around.mul(mix(vec3(0.78, 0.95, 0.72), vec3(1.22, 1.12, 0.95), own));
  const straw = vec3(0.3, 0.24, 0.115).mul(own.mul(0.5).add(0.7));
  const colour = varying(mix(green, straw, step(chance, mix(float(0.13), float(0.07), inField))), 'vBladeColour');
  // Short turf hides its feet: only its light tips show.
  const short = smoothstep(0.16, 0.07, grow.x);
  const v = varying(vec4(along, across, grow.w, short), 'vBlade');
  const normal = varying(normalize(up.mul(0.8).add(world(cos(blade.w.sub(1.57)), sin(blade.w.sub(1.57))).mul(0.42)).add(side.mul(across).mul(0.4))), 'vBladeNormal');
  const sun = normalize(uSunDir).mul(smoothstep(0.0, 0.2, uSunDir.y));
  const n = normalize(normal.add(sun.mul(0.5)));

  const rib = v.y.abs().oneMinus().mul(0.16);
  m.colorNode = colour.mul(mix(mix(float(0.42), float(0.66), v.w), mix(float(1.42), float(1.12), v.w), pow(v.x, 0.75))).mul(rib.oneMinus());
  m.roughnessNode = float(0.7);
  m.metalnessNode = float(0.0);
  m.aoNode = mix(float(0.45), float(1.0), v.x).mul(v.z);
  m.normalNode = transformNormalToView(n);

  // Blades between the eye and the sun light up, unless something shades them.
  const lit = float(1.0).toVar();
  m.receivedShadowNode = Fn(([shadow]: [Node<'vec3'>]) => {
    const all = shadow.mul(skyShader.computeCloudShadow(positionWorld));
    lit.assign(clamp(all.x, 0.0, 1.0));
    return all;
  }) as unknown as typeof m.receivedShadowNode;
  m.emissiveNode = Fn(() => {
    const view = normalize(cameraPosition.sub(positionWorld));
    const through = pow(clamp(dot(view, normalize(uSunDir.negate().add(n.mul(0.35)))), 0.0, 1.0), 2.4);
    return colour.mul(vec3(1.1, 1.35, 0.45)).mul(through).mul(v.x).mul(lit).mul(smoothstep(0.04, 0.34, uSunDir.y)).mul(0.42);
  })();
  return m;
}
