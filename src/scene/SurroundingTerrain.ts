import { BufferAttribute, BufferGeometry, type Material, Mesh, type Vector3 } from 'three';
import {
  cameraPosition,
  dFdx,
  dFdy,
  dot,
  float,
  length,
  max,
  mix,
  normalize,
  normalWorld,
  positionWorld,
  smoothstep,
  step,
  transformNormalToView,
  vec2,
  vec3,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';
import type { RockMaterials } from '../sdf/KarstTerrainMesh.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import { type RealMap, RING_CHUNKS } from '../sdf/realMap.js';
import { RING_TILES, type RingTile } from '../sdf/ringTile.js';
import { CHUNK_COUNT_XZ } from '../sdf/SurfaceNetsMesher.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import { fieldColour, fieldNode, meadowColour, scrubColour, wildCoverNode } from '../terrain/landCover.js';
import { canopyAt, type CanopyView } from '../terrain/layeredRock.js';
import { PlantedMaterial } from '../terrain/PlantedMaterial.js';
import { StillGroup } from '../core/StillGroup.js';
import { uWet } from '../atmosphere/storm.js';
import { buildBeyond, buildSurf, coarser, createSurfMaterial, uFarSwell } from './farLand.js';

const CHUNK = (SDF_HALF_XZ * 2) / CHUNK_COUNT_XZ; // 48 m
const RING_HALF = SDF_HALF_XZ + RING_CHUNKS * CHUNK;
const FAR_TILE = 48; // cells per side of one far mesh
/** The terrain material's close-up detail has faded out by 135 m. */
const DETAIL_ON = 132;
const DETAIL_OFF = 145;

/**
 * The land around the editable square of a real map. Up to ~1 km it is the same rock and meadow: cliffs come from
 * the square's own mesher, plain ground from a light grid. Beyond, the hills and coast of the region as one coarse
 * mesh. None of it can be sculpted.
 */
export class SurroundingTerrain {
  public readonly group = new StillGroup();
  private shown: RealMap | null = null;
  private rock: RockMaterials | null = null;
  private readonly ring: Mesh[] = [];
  /** Chunks close to the square, for the plants that grow on them. Not drawn: `ring` holds the merged meshes. */
  public readonly plantable: Mesh[] = [];
  private farMaterial: MeshStandardNodeMaterial | null = null;
  private surfMaterial: MeshStandardNodeMaterial | null = null;

  constructor(private readonly uTime: Node<'float'>) {
    this.group.name = 'SurroundingTerrain';
  }

  /** `tileOf` makes the pieces of the land around, one after another (see `buildRingTile`). */
  public async show(
    map: RealMap,
    rock: RockMaterials,
    canopy: Pick<CanopyView, 'cover' | 'sunDir'>,
    tileOf: (t: number) => Promise<RingTile | null>,
    onProgress: (fraction: number) => Promise<void>,
  ): Promise<void> {
    if (this.shown === map) return;
    this.hide();
    this.shown = map;
    this.rock = rock;
    this.farMaterial ??= createFarMaterial(canopy);
    this.buildFar(map, this.farMaterial);
    for (const [i, slice] of buildBeyond(map.far, map.extras.mainland).entries()) this.add(`Beyond_${i}`, slice, this.farMaterial);
    this.surfMaterial ??= createSurfMaterial(this.uTime);
    for (const [i, surf] of [buildSurf(coarser(map.near, 3), SDF_HALF_XZ - 6, RING_HALF - 30), buildSurf(map.far, RING_HALF - 30)].entries()) {
      if (!surf) continue;
      const mesh = this.add(`Surf_${i}`, surf, this.surfMaterial);
      mesh.renderOrder = 3;
      mesh.layers.set(ROCK_DETAIL_LAYER);
    }
    await this.buildRing(map, tileOf, onProgress);
  }

  public hide(): void {
    for (const c of [...this.group.children]) {
      this.group.remove(c);
      (c as Mesh).geometry.dispose();
    }
    this.ring.length = 0;
    for (const m of this.plantable) m.geometry.dispose();
    this.plantable.length = 0;
    this.shown = null;
    this.rock = null;
  }

  /** Close tiles get the detailed rock material, like the chunks of the editable square. `swell`: height of the waves. */
  public update(camPos: Vector3, swell: number): void {
    if (!this.rock) return;
    uFarSwell.value = swell;
    for (const mesh of this.ring) {
      const s = mesh.geometry.boundingSphere!;
      const d = s.center.distanceTo(camPos) - s.radius;
      if (d < DETAIL_ON) mesh.material = this.rock.near;
      else if (d > DETAIL_OFF) mesh.material = this.rock.far;
    }
  }

  private add(name: string, geo: BufferGeometry, material: Material): Mesh {
    geo.computeBoundingSphere();
    const mesh = new Mesh(geo, material);
    mesh.name = name;
    mesh.matrixAutoUpdate = false;
    this.group.add(mesh);
    return mesh;
  }

  private async buildRing(map: RealMap, tileOf: (t: number) => Promise<RingTile | null>, onProgress: (fraction: number) => Promise<void>): Promise<void> {
    const tiles = Array.from({ length: RING_TILES }, (_, t) => tileOf(t));
    let pausedAt = performance.now();
    for (const [t, asked] of tiles.entries()) {
      const tile = await asked;
      if (this.shown !== map) return; // another map was opened meanwhile
      if (performance.now() - pausedAt > 100) {
        await onProgress(t / RING_TILES);
        pausedAt = performance.now();
      }
      if (!tile) continue;
      for (const { name, geometry } of tile.near) {
        const m = new Mesh(geometry);
        m.name = name;
        this.plantable.push(m);
      }
      const mesh = this.add(`Surround_${t}`, tile.whole, this.rock!.far);
      mesh.receiveShadow = true;
      mesh.castShadow = tile.rocky;
      // The water's mirror shows the cliffs; the hills behind them hide there.
      if (!tile.rocky) mesh.layers.set(ROCK_DETAIL_LAYER);
      this.ring.push(mesh);
    }
  }

  private buildFar(map: RealMap, material: Material): void {
    const g = map.far;
    const { w, h, cell } = g;
    const y = new Float32Array(w * h);
    for (let j = 0; j < h; j++) {
      for (let i = 0; i < w; i++) {
        const v = g.data[j * w + i];
        // Tucked under the detailed ring where they overlap.
        const covered = Math.max(Math.abs(g.x0 + i * cell), Math.abs(g.z0 + j * cell)) < RING_HALF - 10;
        y[j * w + i] = covered ? Math.min(v, v * 0.92 - 6) : v;
      }
    }
    const at = (i: number, j: number): number => y[Math.min(h - 1, Math.max(0, j)) * w + Math.min(w - 1, Math.max(0, i))];
    for (let tz = 0; tz < h - 1; tz += FAR_TILE) {
      for (let tx = 0; tx < w - 1; tx += FAR_TILE) {
        const nx = Math.min(FAR_TILE, w - 1 - tx);
        const nz = Math.min(FAR_TILE, h - 1 - tz);
        const side = nx + 1;
        const pos = new Float32Array(side * (nz + 1) * 3);
        const nor = new Float32Array(pos.length);
        for (let j = 0; j <= nz; j++) {
          for (let i = 0; i <= nx; i++) {
            const k = (j * side + i) * 3;
            const gx = (at(tx + i + 1, tz + j) - at(tx + i - 1, tz + j)) / (2 * cell);
            const gz = (at(tx + i, tz + j + 1) - at(tx + i, tz + j - 1)) / (2 * cell);
            const len = 1 / Math.sqrt(1 + gx * gx + gz * gz);
            pos.set([g.x0 + (tx + i) * cell, at(tx + i, tz + j), g.z0 + (tz + j) * cell], k);
            nor.set([-gx * len, len, -gz * len], k);
          }
        }
        const idx: number[] = [];
        for (let j = 0; j < nz; j++) {
          for (let i = 0; i < nx; i++) {
            const x = Math.abs(g.x0 + (tx + i + 0.5) * cell);
            const z = Math.abs(g.z0 + (tz + j + 0.5) * cell);
            if (Math.max(x, z) < RING_HALF - cell * 2) continue;
            const a = j * side + i;
            if ([a, a + 1, a + side, a + side + 1].every((k) => pos[k * 3 + 1] < -1)) continue; // open sea
            idx.push(a, a + side, a + 1, a + 1, a + side, a + side + 1);
          }
        }
        if (idx.length === 0) continue;
        const geo = new BufferGeometry();
        geo.setAttribute('position', new BufferAttribute(pos, 3));
        geo.setAttribute('normal', new BufferAttribute(nor, 3));
        geo.setIndex(idx);
        this.add(`Region_${tx}_${tz}`, geo, material);
      }
    }
  }
}

/**
 * The countryside a kilometre and more away: fields split by hedges on gentle ground, dark woods on the slopes,
 * heath in between, and cliffs streaked by the same steep beds as the rock nearby.
 */
function createFarMaterial(canopy: Pick<CanopyView, 'cover' | 'sunDir'>): MeshStandardNodeMaterial {
  const m = new PlantedMaterial({ fog: true });
  const p = positionWorld;
  const xz = p.xz;
  const wide = valueNoise2D(xz.mul(0.0031).add(vec2(3.7, 8.2)));
  const mid = valueNoise2D(xz.mul(0.011).add(vec2(12.1, 4.4)));
  const small = valueNoise2D(xz.mul(0.043).add(vec2(7.9, 1.3)));
  const grain = valueNoise2D(xz.mul(0.13).add(vec2(1.9, 6.7)));
  const slope = normalWorld.y.oneMinus();

  // The same fields and patches as the land nearby, with hedges wide enough to be seen.
  const field = fieldNode(xz, 5.0);
  const farmed = smoothstep(0.085, 0.035, slope).mul(smoothstep(0.66, 0.5, wide));
  const cover = wildCoverNode(xz);
  const woods = smoothstep(0.47, 0.56, wide.mul(0.5).add(mid.mul(0.3)).add(small.mul(0.16)).add(slope.mul(0.9)));

  // Scrub, or crowns three times as wide where there are woods and hedges.
  const inland = smoothstep(14.0, 62.0, p.y.add(mid.sub(0.5).mul(30.0)));
  const wooded = max(woods.mul(inland), field.hedge.mul(farmed));
  const top = canopyAt(
    { ...canopy, xz, dx: dFdx(xz), dy: dFdy(xz), camDist: length(cameraPosition.sub(p)) },
    mix(float(1.0), float(0.33), step(0.4, wooded)),
  );
  const heath = mix(scrubColour(cover, xz), meadowColour(small, mid), cover.glade);
  const trees = mix(vec3(0.03, 0.042, 0.017), vec3(0.05, 0.063, 0.024), small.mul(0.5).add(grain.mul(0.5)));

  // Cliffs: the mesh is too coarse for their beds, so ribs come from the normal and from faint streaks.
  const bedNormal = vec3(0.5888, 0.2079, 0.7815);
  const ribs = (shift: number): Node<'float'> => {
    const across = dot(p, bedNormal).add(small.mul(6.0)).add(shift);
    return valueNoise2D(vec2(across.mul(0.13), p.y.mul(0.012)))
      .mul(0.6)
      .add(valueNoise2D(vec2(across.mul(0.37).add(7.7), p.y.mul(0.04))).mul(0.4));
  };
  const rib = ribs(0);
  const ribSlope = ribs(2.5).sub(rib).div(2.5);
  const ledges = smoothstep(0.5, 0.68, grain.mul(0.5).add(mid.mul(0.5)));
  const stone = mix(vec3(0.085, 0.08, 0.07), vec3(0.17, 0.155, 0.13), smoothstep(0.3, 0.7, rib.mul(0.6).add(grain.mul(0.4))));
  const rock = mix(stone, vec3(0.04, 0.052, 0.02), ledges.mul(0.75));

  const open = farmed.mul(wooded.oneMinus());
  let land = mix(mix(heath, fieldColour(field.tone, small), farmed), trees, wooded.mul(0.9));
  land = land.mul(mix(top.light, float(1.0), open.mul(0.6)));
  const steep = smoothstep(0.23, 0.29, slope.add(rib.sub(0.5).mul(0.14)).add(grain.sub(0.5).mul(0.14)).add(mid.sub(0.5).mul(0.1)));
  // Reefs and the foot of the cliffs: washed rock, black where the waves reach it. High up, pale limestone among thin grass.
  const washed = smoothstep(6.5, 3.0, p.y.add(grain.sub(0.5).mul(4.0)));
  const alpine = smoothstep(620.0, 1050.0, p.y.add(mid.sub(0.5).mul(420.0)).add(slope.mul(500.0)));
  const bare = max(max(steep, washed), alpine.mul(0.8));
  const lower = mix(rock, stone.mul(mix(float(0.42), float(0.95), smoothstep(1.0, 4.5, p.y))), washed);
  const high = mix(vec3(0.11, 0.115, 0.06), vec3(0.27, 0.262, 0.24), smoothstep(0.4, 0.62, slope.mul(1.5).add(mid.mul(0.4)).add(grain.mul(0.25))));
  m.colorNode = mix(mix(land, lower, max(steep, washed)), high, alpine).mul(uWet.mul(-0.3).add(1.0));
  // A shore of 25 m steps would be all straight lines: the sea eats into it.
  m.maskNode = p.y.greaterThan(grain.mul(1.9).add(small.mul(1.2)).sub(0.9));
  m.normalNode = transformNormalToView(normalize(
      normalWorld
        .sub(bedNormal.mul(ribSlope.mul(bare).mul(11.0)))
        .add(top.tilt.mul(0.5).add(canopy.sunDir.mul(0.5)).mul(bare.oneMinus()).mul(open.mul(-0.6).add(1.0))),
    ));
  m.roughnessNode = float(1.0);
  m.shineNode = mix(float(0.18), float(1.0), bare);
  m.metalnessNode = float(0.0);
  return m;
}
