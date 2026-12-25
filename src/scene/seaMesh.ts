import { Box3, BufferAttribute, BufferGeometry, type Camera, Frustum, type Material, Matrix4, Mesh, Sphere, Vector2, Vector3 } from 'three';
import { uniform } from 'three/tsl';
import type { PiecedMesh } from '../core/pieces.js';
import { TERRAIN_GRID, TERRAIN_HALF_WORLD, TERRAIN_WORLD_SIZE } from '../terrain/TerrainGPU.js';

/** Cells along each side of the sea, and of a stretch of it that is drawn or left out as a whole. */
const CELLS = 400;
const STRETCH = 20;
/** Share of the cells that lies around the camera, evenly, up to so many metres from the middle of the mesh... */
const CORE = 0.72;
const CORE_HALF = 460;
/** ...and where the last ones end, spreading out: by then the haze has swallowed the sea, even from high up. */
const FAR_HALF = 27000;
/** Metres that the waves carry the water from where it lies flat, at the most. */
const SIDEWAYS = 8;
const [DOWN, UP] = [8, 16];
/** The mesh goes along with the camera in steps of a whole stretch: close by, its points stay where they are in the world. */
const STEP = (CORE_HALF * 2 * STRETCH) / (CELLS * CORE);
/** Ground higher than this, metres, has no water over it (see `waterOpacityFn` in HorizonWater). */
const DRY = 1.3;

function lineAt(k: number): number {
  const u = (k / CELLS) * 2 - 1;
  const a = Math.abs(u);
  if (a <= CORE) return (u / CORE) * CORE_HALF;
  return Math.sign(u) * (CORE_HALF + ((a - CORE) / (1 - CORE)) ** 3 * (FAR_HALF - CORE_HALF));
}

/** One of `STRETCH` x `STRETCH` cells after another, by rows. */
function seaGeometry(): BufferGeometry {
  const side = CELLS + 1;
  const at = Float32Array.from({ length: side }, (_, k) => lineAt(k));
  const positions = new Float32Array(side * side * 3);
  const normals = new Float32Array(side * side * 3);
  for (let k = 0; k < side * side; k++) {
    positions[k * 3] = at[k % side];
    positions[k * 3 + 2] = at[Math.floor(k / side)];
    normals[k * 3 + 1] = 1;
  }
  const indices = new Uint32Array(CELLS * CELLS * 6);
  let i = 0;
  for (let sz = 0; sz < CELLS; sz += STRETCH) {
    for (let sx = 0; sx < CELLS; sx += STRETCH) {
      for (let c = 0; c < STRETCH * STRETCH; c++) {
        const a = (sz + Math.floor(c / STRETCH)) * side + sx + (c % STRETCH);
        indices.set([a, a + side, a + 1, a + 1, a + side, a + side + 1], i);
        i += 6;
      }
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new BufferAttribute(normals, 3));
  geometry.setIndex(new BufferAttribute(indices, 1));
  geometry.boundingSphere = new Sphere(new Vector3(), FAR_HALF * 2);
  return geometry;
}

/** The surface of the sea out to the horizon. Of all its triangles only those in sight are drawn, and none under dry land. */
export class SeaMesh {
  public readonly mesh: PiecedMesh;
  private readonly boxes: Box3[] = [];
  private readonly wet: boolean[] = [];
  private heights: Float32Array | null = null;
  /** Where the middle of the mesh is in the world (x, z). */
  public readonly uMiddle = uniform(new Vector2());
  private readonly frustum = new Frustum();
  private readonly toClip = new Matrix4();

  constructor() {
    const n = CELLS / STRETCH;
    for (let k = 0; k < n * n; k++) {
      const [x, z] = [(k % n) * STRETCH, Math.floor(k / n) * STRETCH];
      this.boxes.push(
        new Box3(
          new Vector3(lineAt(x) - SIDEWAYS, -DOWN, lineAt(z) - SIDEWAYS),
          new Vector3(lineAt(x + STRETCH) + SIDEWAYS, UP, lineAt(z + STRETCH) + SIDEWAYS),
        ),
      );
      this.wet.push(true);
    }
    const list = { count: 0, first: new Uint32Array(n * n), size: new Uint32Array(n * n), base: new Uint32Array(n * n) };
    this.mesh = Object.assign(new Mesh<BufferGeometry, Material>(seaGeometry()), { pieces: list });
    this.mesh.frustumCulled = false;
    this.mesh.onBeforeRender = (_renderer, _scene, camera) => this.gather(camera);
  }

  /** Goes where the camera is. */
  public follow({ x, z }: Vector3): void {
    const middle = this.uMiddle.value;
    const [mx, mz] = [Math.round(x / STEP) * STEP, Math.round(z / STEP) * STEP];
    if (mx === middle.x && mz === middle.y) return;
    const by = new Vector3(mx - middle.x, 0, mz - middle.y);
    for (const box of this.boxes) box.translate(by);
    middle.set(mx, mz);
    this.setGround(this.heights);
  }

  /** Heights of the ground under the sea (`TERRAIN_GRID` on each side), or null if nobody knows them. */
  public setGround(heights: Float32Array | null): void {
    this.heights = heights;
    const step = TERRAIN_WORLD_SIZE / (TERRAIN_GRID - 1);
    const cell = (v: number): number => Math.min(TERRAIN_GRID - 1, Math.max(0, (v + TERRAIN_HALF_WORLD) / step));
    this.boxes.forEach(({ min, max }, k) => {
      // Towards the edge of the map the water takes the ground for deep, whatever there is.
      const inside = Math.max(-min.x, max.x, -min.z, max.z) < TERRAIN_HALF_WORLD - 120;
      this.wet[k] = true;
      if (!heights || !inside) return;
      for (let j = Math.floor(cell(min.z)); j <= Math.ceil(cell(max.z)); j++) {
        for (let i = Math.floor(cell(min.x)); i <= Math.ceil(cell(max.x)); i++) if (heights[j * TERRAIN_GRID + i] < DRY) return;
      }
      this.wet[k] = false;
    });
  }

  private gather(camera: Camera): void {
    const { pieces } = this.mesh;
    this.toClip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.toClip, camera.coordinateSystem, camera.reversedDepth);
    const each = STRETCH * STRETCH * 6;
    pieces.count = 0;
    let last = -2;
    for (let k = 0; k < this.boxes.length; k++) {
      if (!this.wet[k] || !this.frustum.intersectsBox(this.boxes[k])) continue;
      // Neighbours go in one.
      if (k === last + 1) pieces.size[pieces.count - 1] += each;
      else {
        pieces.first[pieces.count] = k * each;
        pieces.size[pieces.count++] = each;
      }
      last = k;
    }
  }
}
