import { BufferAttribute, BufferGeometry, DoubleSide, DynamicDrawUsage, Mesh } from 'three';
import { mrt, vec4 } from 'three/tsl';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';

const MOST = 400;

/** The line being drawn over the ground, and faint edges as far to each side as the landform will reach. */
export class PathGhost {
  public readonly mesh: Mesh;
  private readonly position = new BufferAttribute(new Float32Array(MOST * 6 * 3), 3);
  private readonly geometry = new BufferGeometry();

  constructor() {
    this.position.setUsage(DynamicDrawUsage);
    this.geometry.setAttribute('position', this.position);
    const index: number[] = [];
    for (let i = 0; i < MOST - 1; i++) {
      for (const side of [0, 2, 4]) {
        const a = i * 6 + side;
        index.push(a, a + 6, a + 1, a + 1, a + 6, a + 7);
      }
    }
    this.geometry.setIndex(index);
    const material = new MeshBasicNodeMaterial({ color: 0xffc35a, transparent: true, opacity: 0.9, depthTest: false, depthWrite: false, side: DoubleSide, fog: false });
    // It has no surface of its own: the shadows of contact go on seeing the ground.
    material.mrtNode = mrt({ normal: vec4(0.0) });
    this.mesh = new Mesh(this.geometry, material);
    this.mesh.name = 'PathGhost';
    this.mesh.renderOrder = 30;
    this.mesh.frustumCulled = false;
    this.mesh.visible = false;
    // The sea does not mirror it: that picture has no normals to leave as they are, and would be spoilt.
    this.mesh.layers.set(ROCK_DETAIL_LAYER);
  }

  public hide(): void {
    this.mesh.visible = false;
  }

  /** `height`: the ground at a point. `reach`: metres to the edges, 0 for none. */
  public draw(path: [number, number][], reach: number, height: (x: number, z: number) => number): void {
    if (path.length < 2) {
      this.hide();
      return;
    }
    // Evenly spaced points, each on the ground.
    const dense: [number, number][] = [];
    for (let i = 1; i < path.length && dense.length < MOST - 1; i++) {
      const [ax, az] = path[i - 1];
      const [bx, bz] = path[i];
      const parts = Math.max(1, Math.round(Math.hypot(bx - ax, bz - az) / 3));
      for (let k = i === 1 ? 0 : 1; k <= parts && dense.length < MOST; k++) dense.push([ax + ((bx - ax) * k) / parts, az + ((bz - az) * k) / parts]);
    }
    const n = dense.length;
    for (let i = 0; i < n; i++) {
      const [x, z] = dense[i];
      const [px, pz] = dense[Math.max(0, i - 2)];
      const [qx, qz] = dense[Math.min(n - 1, i + 2)];
      const len = Math.hypot(qx - px, qz - pz) || 1;
      const [nx, nz] = [-(qz - pz) / len, (qx - px) / len];
      let v = i * 6;
      for (const [off, half] of [[0, 1.1], [-reach, 0.35], [reach, 0.35]] as const) {
        const y = Math.max(height(x + nx * off, z + nz * off), 0) + 1.2;
        for (const side of [-half, half]) this.position.setXYZ(v++, x + nx * (off + side), y, z + nz * (off + side));
      }
    }
    this.position.needsUpdate = true;
    this.geometry.setDrawRange(0, (n - 1) * 18);
    this.mesh.visible = true;
  }
}
