import {
  BufferGeometry,
  CatmullRomCurve3,
  Float32BufferAttribute,
  Group,
  InstancedMesh,
  Line,
  LineBasicMaterial,
  Matrix4,
  Quaternion,
  Vector3,
} from 'three';
import type { MeshStandardNodeMaterial } from 'three/webgpu';
import type { RockAssetKey, RockAssetMap } from './rockAssets.js';

const PREVIEW_SEGMENTS = 32;

function pseudoRandom(seed: number): number {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

export class StoneArchManager {
  public readonly group = new Group();
  private readonly arches: Group[] = [];

  private readonly assets: RockAssetMap;
  private readonly materials: Record<RockAssetKey, MeshStandardNodeMaterial>;

  private readonly previewLine: Line;
  private readonly previewPositions = new Float32Array((PREVIEW_SEGMENTS + 1) * 3);
  private readonly previewGeometry: BufferGeometry;

  private archSeedCounter = 1;

  constructor(
    assets: RockAssetMap,
    materials: Record<RockAssetKey, MeshStandardNodeMaterial>,
  ) {
    this.assets = assets;
    this.materials = materials;
    this.group.name = 'StoneArchesGroup';

    this.previewGeometry = new BufferGeometry();
    this.previewGeometry.setAttribute(
      'position',
      new Float32BufferAttribute(this.previewPositions, 3),
    );
    const previewMat = new LineBasicMaterial({
      color: 0x7dd3fc,
      transparent: true,
      opacity: 0.92,
      depthTest: false,
    });
    this.previewLine = new Line(this.previewGeometry, previewMat);
    this.previewLine.name = 'ArchPreviewCurve';
    this.previewLine.visible = false;
    this.previewLine.renderOrder = 20;
    this.previewLine.frustumCulled = false;
    this.group.add(this.previewLine);
  }

  private buildArchCurve(start: Vector3, end: Vector3, heightBoost: number): CatmullRomCurve3 {
    const span = start.distanceTo(end);
    const archPeakY = Math.max(start.y, end.y) + Math.max(7.0, Math.min(heightBoost, span * 0.65));

    // Anchor pillar feet below terrain/seabed so the arch emerges solidly from rock or water
    const footA = new Vector3(start.x, start.y - 10.0, start.z);
    const footB = new Vector3(end.x, end.y - 10.0, end.z);

    const shoulderA = new Vector3().lerpVectors(start, end, 0.22);
    shoulderA.y = start.y + (archPeakY - start.y) * 0.72;

    const mid = new Vector3().lerpVectors(start, end, 0.5);
    mid.y = archPeakY;

    const shoulderB = new Vector3().lerpVectors(start, end, 0.78);
    shoulderB.y = end.y + (archPeakY - end.y) * 0.72;

    return new CatmullRomCurve3([footA, shoulderA, mid, shoulderB, footB]);
  }

  public updatePreview(start: Vector3, end: Vector3, heightBoost: number): void {
    const span = start.distanceTo(end);
    if (span < 4.0) {
      this.previewLine.visible = false;
      return;
    }

    const curve = this.buildArchCurve(start, end, heightBoost);
    for (let i = 0; i <= PREVIEW_SEGMENTS; i++) {
      const t = i / PREVIEW_SEGMENTS;
      const p = curve.getPoint(t);
      this.previewPositions[i * 3] = p.x;
      this.previewPositions[i * 3 + 1] = p.y;
      this.previewPositions[i * 3 + 2] = p.z;
    }
    this.previewGeometry.attributes.position.needsUpdate = true;
    this.previewLine.visible = true;
  }

  /**
   * Live direct connection preview line from click #1 straight to the moving 3D cursor
   * (matches the natural flat-topped karst bridge geometry in SDF 3D mode).
   */
  public updateDirectPreview(start: Vector3, end: Vector3, heightBoost: number): void {
    const span = start.distanceTo(end);
    if (span < 2.0) {
      this.previewLine.visible = false;
      return;
    }
    const subtleLift = Math.max(-1.0, Math.min(5.0, (heightBoost - 14.0) * 0.14));
    const avgY = (start.y + end.y) * 0.5;
    const crownY = Math.max(avgY + subtleLift, 11.5);

    for (let i = 0; i <= PREVIEW_SEGMENTS; i++) {
      const t = i / PREVIEW_SEGMENTS;
      const px = start.x + (end.x - start.x) * t;
      const pz = start.z + (end.z - start.z) * t;
      const baseY = start.y + (end.y - start.y) * t;
      const parabola = 4.0 * t * (1.0 - t);
      const py = baseY + (crownY - baseY) * parabola + 0.35;
      this.previewPositions[i * 3] = px;
      this.previewPositions[i * 3 + 1] = py;
      this.previewPositions[i * 3 + 2] = pz;
    }
    this.previewGeometry.attributes.position.needsUpdate = true;
    this.previewLine.visible = true;
  }

  public hidePreview(): void {
    this.previewLine.visible = false;
  }

  public addArch(
    start: Vector3,
    end: Vector3,
    heightBoost: number,
    thickness: number,
  ): boolean {
    const span = start.distanceTo(end);
    if (span < 8.0) {
      return false;
    }

    const seedBase = this.archSeedCounter++ * 97.3;
    const curve = this.buildArchCurve(start, end, heightBoost);
    const arcLength = curve.getLength();
    const numSegments = Math.max(18, Math.min(46, Math.round(arcLength / (2.5 * thickness))));

    const buckets: Record<RockAssetKey, Matrix4[]> = {
      cliffSlab: [],
      cliffBlockA: [],
      cliffBlockB: [],
      talusRock: [],
      beachCobbles: [],
      cragRock: [],
      angularBlock: [],
      slabRock: [],
    };

    const upRef = new Vector3(0, 1, 0);
    const tangent = new Vector3();
    const right = new Vector3();
    const up = new Vector3();
    const basis = new Matrix4();
    const rotQuat = new Quaternion();
    const jitterQuat = new Quaternion();
    const scaleVec = new Vector3();
    const pos = new Vector3();

    for (let i = 0; i <= numSegments; i++) {
      const t = i / numSegments;
      curve.getPoint(t, pos);
      curve.getTangent(t, tangent).normalize();

      // Orthonormal frame along the arch spline
      right.crossVectors(upRef, tangent);
      if (right.lengthSq() < 1e-4) {
        right.set(1, 0, 0);
      } else {
        right.normalize();
      }
      up.crossVectors(tangent, right).normalize();

      const r1 = pseudoRandom(seedBase + i * 3.1 + 1.0);
      const r2 = pseudoRandom(seedBase + i * 3.1 + 2.0);
      const r3 = pseudoRandom(seedBase + i * 3.1 + 3.0);

      // Thick sturdy stone pillars at ends (t near 0 or 1), naturally tapered bridge span at center
      const endWeight = Math.abs(t - 0.5) * 2.0; // 0 at crown, 1 at pillar base
      const pillarFactor = 1.0 + Math.pow(endWeight, 1.8) * 0.85;
      const baseRadius = (3.4 + span * 0.025) * thickness * pillarFactor;

      // Slight organic offset so blocks interlock ruggedly instead of looking like a smooth tube
      pos.addScaledVector(right, (r1 - 0.5) * baseRadius * 0.25);
      pos.addScaledVector(up, (r2 - 0.5) * baseRadius * 0.18);

      basis.makeBasis(right, up, tangent);
      rotQuat.setFromRotationMatrix(basis);

      // Keep scanned top faces outward/upward and avoid exposing flat dark photogrammetry undersides
      jitterQuat.setFromAxisAngle(up, (r3 - 0.5) * 0.45);
      rotQuat.multiply(jitterQuat);
      const rollQuat = new Quaternion().setFromAxisAngle(tangent, (r1 - 0.5) * 0.22);
      rotQuat.multiply(rollQuat);

      scaleVec.set(
        baseRadius * (0.95 + r1 * 0.3),
        baseRadius * (0.85 + r2 * 0.3),
        baseRadius * (1.15 + r3 * 0.35),
      );

      const mat = new Matrix4().compose(pos, rotQuat, scaleVec);

      // Use closed volumetric rocks (cliffBlockA, cliffBlockB, talusRock) so arches never show open shell cuts
      const pickKey: RockAssetKey =
        endWeight > 0.58
          ? r3 < 0.55
            ? 'cliffBlockB'
            : 'cliffBlockA'
          : r3 < 0.55
            ? 'cliffBlockA'
            : 'talusRock';
      buckets[pickKey].push(mat);
    }

    // Add fallen talus boulders around both arch bases
    for (const anchor of [start, end]) {
      for (let k = 0; k < 5; k++) {
        const rk1 = pseudoRandom(seedBase + k * 13.7 + anchor.x);
        const rk2 = pseudoRandom(seedBase + k * 19.3 + anchor.z);
        const rk3 = pseudoRandom(seedBase + k * 29.1 + anchor.y);
        const ang = rk1 * Math.PI * 2;
        const rad = (2.5 + rk2 * 5.2) * thickness;

        pos.set(
          anchor.x + Math.cos(ang) * rad,
          anchor.y + (rk3 - 0.35) * 1.4,
          anchor.z + Math.sin(ang) * rad,
        );
        rotQuat.setFromAxisAngle(upRef, rk2 * Math.PI * 2);
        const s = (1.4 + rk3 * 2.2) * thickness;
        scaleVec.set(s, s * (0.65 + rk1 * 0.4), s * (0.75 + rk2 * 0.4));
        buckets.talusRock.push(new Matrix4().compose(pos, rotQuat, scaleVec));
      }
    }

    const archGroup = new Group();
    archGroup.name = `StoneArch_${this.archSeedCounter}`;

    for (const key of Object.keys(buckets) as RockAssetKey[]) {
      const matrices = buckets[key];
      if (matrices.length === 0) continue;

      const mesh = new InstancedMesh(
        this.assets[key].geometry,
        this.materials[key],
        matrices.length,
      );
      for (let i = 0; i < matrices.length; i++) {
        mesh.setMatrixAt(i, matrices[i]);
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.renderOrder = 0;
      archGroup.add(mesh);
    }

    this.group.add(archGroup);
    this.arches.push(archGroup);
    return true;
  }

  public undoLast(): boolean {
    const last = this.arches.pop();
    if (!last) return false;
    this.disposeGroup(last);
    return true;
  }

  public clearAll(): void {
    while (this.arches.length > 0) {
      const arch = this.arches.pop()!;
      this.disposeGroup(arch);
    }
  }

  public getCount(): number {
    return this.arches.length;
  }

  private disposeGroup(archGroup: Group): void {
    this.group.remove(archGroup);
    archGroup.traverse((obj) => {
      if (obj instanceof InstancedMesh) {
        obj.dispose();
      }
    });
  }
}
