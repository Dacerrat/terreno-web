import { BufferAttribute, BufferGeometry, type Material, Mesh, type Vector3 } from 'three';
import {
  cameraPosition,
  dFdx,
  dFdy,
  dot,
  float,
  floor,
  fract,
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
import { standingOut } from '../render/standingOut.js';
import { hash21, valueNoise2D } from '../terrain/cliffGeology.js';
import { fieldColour, fieldNode, meadowColour, scrubColour, wildCoverNode } from '../terrain/landCover.js';
import { canopyAt, type CanopyView } from '../terrain/layeredRock.js';
import { PlantedMaterial } from '../terrain/PlantedMaterial.js';
import { StillGroup } from '../core/StillGroup.js';
import { uWet } from '../atmosphere/storm.js';
import { buildBeyond, buildSurf, createSurfMaterial, uFarSwell } from './farLand.js';

const CHUNK = (SDF_HALF_XZ * 2) / CHUNK_COUNT_XZ; // 48 m
const RING_HALF = SDF_HALF_XZ + RING_CHUNKS * CHUNK;
const FAR_TILE = 48; // cells per side of one far mesh
/** The terrain material's close-up detail has faded out by 135 m. */
const DETAIL_ON = 132;
const DETAIL_OFF = 145;
/** Metres from the camera where cliffs get their finest mesh, and where they lose it again. */
const FINE_ON = 120;
const FINE_OFF = 260;

/** A piece of the land around: its mesh, and the finer one it has while the camera is close. */
interface Piece {
  mesh: Mesh;
  tile: number;
  rocky: boolean;
  plain: BufferGeometry;
  fine: BufferGeometry | null;
}

/**
 * The land around the editable square of a real map. Up to ~1 km it is the same rock and meadow: cliffs come from
 * the square's own mesher, plain ground from a light grid. Beyond, the hills and coast of the region as one coarse
 * mesh. None of it can be sculpted.
 */
export class SurroundingTerrain {
  public readonly group = new StillGroup();
  private shown: RealMap | null = null;
  private rock: RockMaterials | null = null;
  private readonly ring: Piece[] = [];
  private inDetail: ((t: number) => Promise<BufferGeometry | null>) | null = null;
  /** One finer mesh is made at a time. */
  private refining = false;
  /** Chunks close to the square, for the plants that grow on them. Not drawn: `ring` holds the merged meshes. */
  public readonly plantable: Mesh[] = [];
  private farMaterial: MeshStandardNodeMaterial | null = null;
  private surfMaterial: MeshStandardNodeMaterial | null = null;

  constructor(private readonly uTime: Node<'float'>) {
    this.group.name = 'SurroundingTerrain';
  }

  /** `tileOf` makes the pieces of the land around, one after another (see `buildRingTile`), and `inDetail` their finest mesh. */
  public async show(
    map: RealMap,
    rock: RockMaterials,
    canopy: Pick<CanopyView, 'cover' | 'sunDir'>,
    tileOf: (t: number) => Promise<RingTile | null>,
    inDetail: (t: number) => Promise<BufferGeometry | null>,
    onProgress: (fraction: number) => Promise<void>,
  ): Promise<void> {
    if (this.shown === map) return;
    this.hide();
    this.inDetail = inDetail;
    this.shown = map;
    this.rock = rock;
    this.farMaterial ??= createFarMaterial(canopy);
    this.buildFar(map, this.farMaterial);
    for (const [i, slice] of buildBeyond(map.far, map.extras.mainland).entries()) this.add(`Beyond_${i}`, slice, this.farMaterial);
    this.surfMaterial ??= createSurfMaterial(this.uTime);
    // Closer than that the sea itself knows where it breaks (see `aroundSea.ts`).
    const surf = buildSurf(map.far, RING_HALF - 30);
    if (surf) {
      const mesh = this.add('Surf', surf, this.surfMaterial);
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
    for (const { mesh, plain } of this.ring) if (mesh.geometry !== plain) plain.dispose();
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
    for (const piece of this.ring) {
      const { mesh, plain } = piece;
      const s = plain.boundingSphere!;
      const d = s.center.distanceTo(camPos) - s.radius;
      if (d < DETAIL_ON) mesh.material = this.rock.near;
      else if (d > DETAIL_OFF) mesh.material = this.rock.far;
      if (!piece.rocky) continue;
      const beside = d < FINE_OFF ? plain.boundingBox!.distanceToPoint(camPos) : Infinity;
      if (piece.fine && beside > FINE_OFF) {
        mesh.geometry = plain;
        piece.fine.dispose();
        piece.fine = null;
      } else if (!piece.fine && beside < FINE_ON && !this.refining) void this.refine(piece);
    }
  }

  private async refine(piece: Piece): Promise<void> {
    this.refining = true;
    const map = this.shown;
    const fine = (await this.inDetail?.(piece.tile)) ?? null;
    this.refining = false;
    if (!fine) {
      piece.rocky = false; // Nobody here can make it.
      return;
    }
    if (this.shown !== map) return;
    piece.mesh.geometry = piece.fine = fine;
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
      tile.whole.computeBoundingBox();
      this.ring.push({ mesh, tile: t, rocky: tile.rocky, plain: tile.whole, fine: null });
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

  // Cliffs: the mesh, with a point every 25 m, only knows where they are. Their gullies, beds, ledges and blocks are
  // metres that the wall stands out or in, and their light comes from those.
  const pixel = max(length(dFdx(p)), length(dFdy(p))).toVar();
  /** Share of something so many metres wide that is not too small to be seen from here. */
  const visible = (wide: number): Node<'float'> => smoothstep(wide * 0.5, wide * 0.16, pixel);
  const facesZ = smoothstep(0.35, 0.65, normalWorld.z.abs().div(normalWorld.x.abs().add(normalWorld.z.abs()).add(0.001)));
  /** Noise on the wall, in lumps so wide and so tall, turned by an angle: none of it may line up with the next. */
  const onWall = (wide: number, tall: number, turn: number, shift: number, bend?: Node<'vec2'>): Node<'float'> => {
    const [c, s] = [Math.cos(turn), Math.sin(turn)];
    const seen = (along: Node<'float'>, more: number): Node<'float'> => {
      const q = bend ? vec2(along, p.y).add(bend) : vec2(along, p.y);
      return valueNoise2D(vec2(q.x.mul(c).sub(q.y.mul(s)).div(wide), q.x.mul(s).add(q.y.mul(c)).div(tall)).add(vec2(shift * more, shift)));
    };
    return mix(seen(p.z, 1.7), seen(p.x, 2.3), facesZ);
  };
  const bent = vec2(onWall(61, 47, 0.5, 3.7), onWall(47, 39, -0.8, 71.3)).sub(0.5).mul(24.0).toVar();
  const jagged = bent.mul(0.5).add(vec2(onWall(9, 8, 0.9, 83.9), onWall(8, 9, 0.3, 91.7)).sub(0.5).mul(7.0)).toVar();
  const gully = onWall(36, 210, 0.05, 11.3, bent).sub(0.5).abs().mul(2.0).oneMinus();
  const cleft = onWall(14, 66, -0.12, 23.9, jagged).sub(0.5).abs().mul(2.0).oneMinus();
  const blocks = onWall(8.5, 6.5, 0.55, 31.1, jagged);
  const chips = onWall(3.3, 2.6, -0.4, 47.7, jagged);
  // Beds of any thickness, each as hard as it is: they end in steps.
  const bed = dot(p, vec3(0.5888, 0.2079, 0.7815)).add(jagged.x.mul(0.9)).div(8.5).toVar();
  const bedAt = (i: Node<'float'>): Node<'float'> => hash21(vec2(i, 7.0));
  const end = smoothstep(0.78, 1.0, fract(bed));
  const hard = mix(bedAt(floor(bed)), bedAt(floor(bed).add(1.0)), end);
  const shelf = smoothstep(0.54, 0.72, onWall(64, 17, 0.16, 59.3, jagged));
  const outwards = gully.mul(gully).mul(-7.5).mul(visible(34))
    .add(cleft.mul(cleft).mul(-3.0).mul(visible(13)))
    .add(hard.mul(3.4).mul(visible(8.5)))
    .add(shelf.mul(2.6).mul(visible(15)))
    .add(blocks.mul(2.2).mul(visible(7.5)))
    .add(chips.mul(0.9).mul(visible(3.1)))
    .toVar();
  const deep = smoothstep(0.55, 1.0, gully).mul(0.55).add(smoothstep(0.62, 1.0, cleft).mul(0.4)).oneMinus();
  const ledges = smoothstep(0.5, 0.68, grain.mul(0.4).add(mid.mul(0.35)).add(shelf.mul(0.22)));
  const stone = mix(vec3(0.09, 0.084, 0.073), vec3(0.185, 0.168, 0.14), hard.mul(0.55).add(blocks.mul(0.3)).add(chips.mul(0.15))).mul(deep);
  const rock = mix(stone, vec3(0.04, 0.052, 0.02), ledges.mul(0.75));

  const open = farmed.mul(wooded.oneMinus());
  let land = mix(mix(heath, fieldColour(field.tone, small), farmed), trees, wooded.mul(0.9));
  land = land.mul(mix(top.light, float(1.0), open.mul(0.6)));
  const steep = smoothstep(0.23, 0.29, slope.add(hard.sub(0.5).mul(0.14)).add(grain.sub(0.5).mul(0.14)).add(mid.sub(0.5).mul(0.1)));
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
      standingOut(normalWorld, outwards.mul(bare))
        .add(top.tilt.mul(0.5).add(canopy.sunDir.mul(0.5)).mul(bare.oneMinus()).mul(open.mul(-0.6).add(1.0))),
    ));
  m.roughnessNode = float(1.0);
  m.shineNode = mix(float(0.18), float(1.0), bare);
  m.metalnessNode = float(0.0);
  return m;
}
