import { shared } from '../core/shared.js';
import {
  Box3,
  BufferGeometry,
  type Camera,
  Frustum,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Sphere,
  Vector3,
} from 'three';
import { SimplifyModifier } from 'three/addons/modifiers/SimplifyModifier.js';
import { attribute } from 'three/tsl';
import type { MeshStandardNodeMaterial } from 'three/webgpu';
import { TERRAIN_HALF_WORLD } from '../terrain/TerrainGPU.js';
import type { TerrainTextures } from '../terrain/terrainTextures.js';
import type { RockAssetKey, RockAssetMap } from './rockAssets.js';
import { createCliffRockMaterial } from './rockMaterial.js';
import { StillGroup } from '../core/StillGroup.js';

// Compact CPU-packed hierarchical shoreline talus & beach debris clusters:
// - Packs ONLY active valid rocks (typically ~250-550 total!) and sets exact `mesh.count = activeCount`
//   instead of submitting 22,400 zero-matrix ghost instances to the GPU vertex shader!
// - Pre-bakes per-instance `(terrainNormal.xyz, terrainH)` once into an InstancedBufferAttribute
//   so rockMaterial.ts does ZERO StorageBuffer reads per vertex!
const CLUSTER_GRID = 96; // 9,216 anchors (~7.8 m spacing across 768 m coast -> hits EVERY bay, talus & abrasion shelf!)
const CORES_PER_CLUSTER = 2;
const MEDIUM_PER_CLUSTER = 7;
const COBBLES_PER_CLUSTER = 2;
const PEBBLES_PER_CLUSTER = 5;

const MAX_CORES = 2600;
const MAX_MEDIUM = 6500;
const MAX_COBBLES = 2400;
const MAX_PEBBLES = 5500;

const TWO_PI = Math.PI * 2;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function fract(x: number): number {
  return x - Math.floor(x);
}

function hash21CPU(px: number, py: number): number {
  let x = fract(px * 0.1031);
  let y = fract(py * 0.1031);
  let z = fract(px * 0.1031);
  const d = x * (y + 33.33) + y * (z + 33.33) + z * (x + 33.33);
  x += d;
  y += d;
  z += d;
  return fract((x + y) * z);
}

function valueNoise2DCPU(px: number, py: number): number {
  const ix = Math.floor(px);
  const iy = Math.floor(py);
  const fx = px - ix;
  const fy = py - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash21CPU(ix, iy);
  const b = hash21CPU(ix + 1, iy);
  const c = hash21CPU(ix, iy + 1);
  const d = hash21CPU(ix + 1, iy + 1);
  return mix(mix(a, b, ux), mix(c, d, ux), uy);
}

/** Camera layer for small rocks: drawn by the main camera, skipped by the water's planar reflection. */
export const ROCK_DETAIL_LAYER = 2;

// Level of detail by on-screen size (bounding radius / distance; ~935 px per unit at 1080p, 60° fov):
// full mesh above ~70 px radius, ~30 % of the triangles above ~18 px, ~10 % below that, and small
// non-shadow rocks are dropped entirely under ~1.5 px.
const LOD0_RATIO = 0.075;
const LOD1_RATIO = 0.019;
const CULL_RATIO = 0.0016;
const LOD_KEEP = [0.3, 0.1];

/** One draw of a layer at one detail level; all levels share the layer's material. */
interface RockLod {
  mesh: InstancedMesh;
  terrainAttr: InstancedBufferAttribute;
  seedAttr: InstancedBufferAttribute;
}

interface CompactRockLayer {
  lods: RockLod[];
  material: MeshStandardNodeMaterial;
  castShadow: boolean;
  /** Small rocks: culled per instance against the view and dropped when tiny on screen. */
  small: boolean;
  /** Bounding radius of the unscaled geometry. */
  geomRadius: number;
  // Every packed instance, kept on the CPU so it can be re-sorted into detail levels as the camera moves.
  srcMatrix: Float32Array;
  srcTerrain: Float32Array;
  srcRadius: Float32Array;
  maxCount: number;
  count: number;
  bounds: Box3;
}

export class CliffRocksGPU {
  public readonly group = new StillGroup();
  public readonly materials: Record<RockAssetKey, MeshStandardNodeMaterial>;
  private readonly layers: CompactRockLayer[] = [];
  private readonly coreLayer: CompactRockLayer;
  private readonly mediumLayer: CompactRockLayer;
  private readonly cobbleLayer: CompactRockLayer;
  private readonly pebbleLayer: CompactRockLayer;

  private readonly uStrataAngleRad = shared((68 * Math.PI) / 180);
  public readonly uDebugRed = shared(0.0);
  private readonly uLayeredRock = shared(0.0);

  private readonly tmpMat = new Matrix4();
  private readonly tmpUp = new Vector3();
  private readonly tmpFwd = new Vector3();
  private readonly tmpRight = new Vector3();
  private readonly tmpPos = new Vector3();
  private readonly tmpScale = new Vector3();
  private readonly tmpSphere = new Sphere();
  private readonly frustum = new Frustum();
  private readonly projView = new Matrix4();
  private readonly lastLodPos = new Vector3(Infinity, 0, 0);
  private readonly lastLodDir = new Vector3();
  private readonly tmpDir = new Vector3();
  private lodCamera: Camera | null = null;
  private lodDirty = true;

  constructor(assets: RockAssetMap, terrainTextures: TerrainTextures) {
    this.group.name = 'CliffRocksGroup';

    const createLayer = (
      key: RockAssetKey,
      meshName: string,
      maxCount: number,
      castShadow: boolean,
      isBeachCobbles = false,
    ): { layer: CompactRockLayer; material: MeshStandardNodeMaterial } => {
      // Per-instance terrain data and a stable seed come from geometry attributes, so every detail
      // level (each its own InstancedMesh and buffers) can share this one material.
      const material = createCliffRockMaterial(
        assets[key],
        terrainTextures,
        this.uStrataAngleRad,
        this.uDebugRed,
        isBeachCobbles,
        attribute('rockTerrain', 'vec4'),
        attribute('rockSeed', 'float'),
        this.uLayeredRock,
      );
      const geometry = assets[key].geometry;
      if (!geometry.boundingSphere) geometry.computeBoundingSphere();
      const layer: CompactRockLayer = {
        lods: [],
        material,
        castShadow,
        small: !castShadow,
        geomRadius: geometry.boundingSphere!.radius,
        srcMatrix: new Float32Array(maxCount * 16),
        srcTerrain: new Float32Array(maxCount * 4),
        srcRadius: new Float32Array(maxCount),
        maxCount,
        count: 0,
        bounds: new Box3(),
      };
      this.addLod(layer, geometry, meshName);
      this.layers.push(layer);
      return { layer, material };
    };

    const core = createLayer('cliffBlockB', 'Instanced_ClusterCoreBoulders', MAX_CORES, true, false);
    const layerKeys: RockAssetKey[] = ['cliffBlockB', 'talusRock', 'beachCobbles', 'angularBlock'];
    const medium = createLayer('talusRock', 'Instanced_ClusterMediumStones', MAX_MEDIUM, false, false);
    const cobbles = createLayer(
      'beachCobbles',
      'Instanced_ClusterCobbleSkirt',
      MAX_COBBLES,
      false,
      true,
    );
    const pebbles = createLayer('angularBlock', 'Instanced_ClusterSmallPebbles', MAX_PEBBLES, false, false);

    this.coreLayer = core.layer;
    this.mediumLayer = medium.layer;
    this.cobbleLayer = cobbles.layer;
    this.pebbleLayer = pebbles.layer;

    // Shared materials (without per-instance buffer attr) for legacy StoneArchManager fallback
    const archMatA = createCliffRockMaterial(
      assets.cliffBlockA,
      terrainTextures,
      this.uStrataAngleRad,
      this.uDebugRed,
      false,
    );
    const archMatCrag = createCliffRockMaterial(
      assets.cragRock,
      terrainTextures,
      this.uStrataAngleRad,
      this.uDebugRed,
      false,
    );
    const archMatSlab = createCliffRockMaterial(
      assets.slabRock,
      terrainTextures,
      this.uStrataAngleRad,
      this.uDebugRed,
      false,
    );

    // The arches build their own meshes, without the per-instance attributes the layer materials read.
    const plainMat = (key: RockAssetKey, cobbles = false) =>
      createCliffRockMaterial(assets[key], terrainTextures, this.uStrataAngleRad, this.uDebugRed, cobbles);
    this.materials = {
      cliffSlab: archMatA,
      cliffBlockA: archMatA,
      cliffBlockB: plainMat('cliffBlockB'),
      cragRock: archMatCrag,
      angularBlock: plainMat('angularBlock'),
      slabRock: archMatSlab,
      talusRock: plainMat('talusRock'),
      beachCobbles: plainMat('beachCobbles', true),
    };

    void this.buildSimplifiedLods(
      layerKeys.map((key, i) => ({ layer: this.layers[i], geometry: assets[key].geometry })),
    );
  }

  /** Adds one detail level to a layer: its own InstancedMesh and per-instance buffers, shared material. */
  private addLod(layer: CompactRockLayer, source: BufferGeometry, name: string): void {
    const geometry = new BufferGeometry();
    geometry.setIndex(source.getIndex());
    for (const attrName of Object.keys(source.attributes)) {
      geometry.setAttribute(attrName, source.getAttribute(attrName));
    }
    const terrainAttr = new InstancedBufferAttribute(new Float32Array(layer.maxCount * 4), 4);
    const seedAttr = new InstancedBufferAttribute(new Float32Array(layer.maxCount), 1);
    geometry.setAttribute('rockTerrain', terrainAttr);
    geometry.setAttribute('rockSeed', seedAttr);

    const mesh = new InstancedMesh(geometry, layer.material, layer.maxCount);
    mesh.name = `${name}_LOD${layer.lods.length}`;
    mesh.count = 0;
    mesh.visible = false;
    mesh.castShadow = layer.castShadow;
    mesh.receiveShadow = true;
    // Instances are culled on the CPU (updateLod), so three's whole-mesh test is not needed.
    mesh.frustumCulled = false;
    if (layer.small) mesh.layers.set(ROCK_DETAIL_LAYER);
    this.group.add(mesh);
    layer.lods.push({ mesh, terrainAttr, seedAttr });
  }

  /** Builds the reduced meshes (meshoptimizer) after startup; until then every rock uses the full mesh. */
  private async buildSimplifiedLods(
    entries: { layer: CompactRockLayer; geometry: BufferGeometry }[],
  ): Promise<void> {
    const modifier = new SimplifyModifier();
    for (const { layer, geometry } of entries) {
      const vertexCount = geometry.getAttribute('position').count;
      for (const keep of LOD_KEEP) {
        const simplified = await modifier.modify(geometry, Math.floor(vertexCount * (1 - keep)));
        this.addLod(layer, simplified, layer.lods[0].mesh.name.replace(/_LOD0$/, ''));
      }
    }
    this.lodDirty = true;
  }

  /**
   * Sorts the packed rocks into detail levels for this camera and drops small rocks that are off-screen
   * or under ~1.5 px. Cheap (a few thousand instances), and only redone when the camera has moved or
   * turned enough, or the rocks were rebuilt.
   */
  public updateLod(camera: Camera): void {
    this.lodCamera = camera;
    camera.getWorldDirection(this.tmpDir);
    const pos = camera.position;
    if (
      !this.lodDirty &&
      pos.distanceToSquared(this.lastLodPos) < 1.0 &&
      this.tmpDir.dot(this.lastLodDir) > 0.9992
    ) {
      return;
    }
    this.lodDirty = false;
    this.lastLodPos.copy(pos);
    this.lastLodDir.copy(this.tmpDir);
    camera.updateMatrixWorld();
    this.projView.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.projView);
    this.distribute(pos);
  }

  private distribute(camPos: Vector3 | null): void {
    const sphere = this.tmpSphere;
    for (const layer of this.layers) {
      const lods = layer.lods;
      const counts = new Array<number>(lods.length).fill(0);
      for (let i = 0; i < layer.count; i++) {
        let level = 0;
        if (camPos) {
          const o = i * 16;
          const x = layer.srcMatrix[o + 12];
          const y = layer.srcMatrix[o + 13];
          const z = layer.srcMatrix[o + 14];
          const r = layer.srcRadius[i];
          const dx = x - camPos.x;
          const dy = y - camPos.y;
          const dz = z - camPos.z;
          const d = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz), 1e-3);
          const ratio = r / d;
          if (layer.small) {
            if (ratio < CULL_RATIO) continue;
            // A margin of a few degrees, so small turns don't need a re-sort.
            sphere.center.set(x, y, z);
            sphere.radius = r + d * 0.07;
            if (!this.frustum.intersectsSphere(sphere)) continue;
          }
          level = ratio > LOD0_RATIO ? 0 : ratio > LOD1_RATIO ? 1 : 2;
          if (level >= lods.length) level = lods.length - 1;
        }
        const lod = lods[level];
        const k = counts[level]++;
        lod.mesh.instanceMatrix.array.set(layer.srcMatrix.subarray(i * 16, i * 16 + 16), k * 16);
        (lod.terrainAttr.array as Float32Array).set(layer.srcTerrain.subarray(i * 4, i * 4 + 4), k * 4);
        (lod.seedAttr.array as Float32Array)[k] = i;
      }
      for (let l = 0; l < lods.length; l++) {
        const { mesh, terrainAttr, seedAttr } = lods[l];
        const n = counts[l];
        mesh.count = n;
        mesh.visible = n > 0;
        if (n === 0) continue;
        mesh.instanceMatrix.clearUpdateRanges();
        mesh.instanceMatrix.addUpdateRange(0, n * 16);
        mesh.instanceMatrix.needsUpdate = true;
        terrainAttr.clearUpdateRanges();
        terrainAttr.addUpdateRange(0, n * 4);
        terrainAttr.needsUpdate = true;
        seedAttr.clearUpdateRanges();
        seedAttr.addUpdateRange(0, n);
        seedAttr.needsUpdate = true;
      }
    }
  }

  private pushInstance(
    layer: CompactRockLayer,
    px: number,
    py: number,
    pz: number,
    upX: number,
    upY: number,
    upZ: number,
    yaw: number,
    sx: number,
    sy: number,
    sz: number,
    tnx: number,
    tny: number,
    tnz: number,
    th: number,
  ): void {
    const idx = layer.count;
    if (idx >= layer.maxCount) return;

    this.tmpUp.set(upX, upY, upZ).normalize();
    this.tmpFwd.set(Math.sin(yaw), 0, Math.cos(yaw));
    this.tmpRight.crossVectors(this.tmpUp, this.tmpFwd).normalize();
    this.tmpFwd.crossVectors(this.tmpRight, this.tmpUp).normalize();

    const m = this.tmpMat.elements;
    m[0] = this.tmpRight.x * sx;
    m[1] = this.tmpRight.y * sx;
    m[2] = this.tmpRight.z * sx;
    m[3] = 0;
    m[4] = this.tmpUp.x * sy;
    m[5] = this.tmpUp.y * sy;
    m[6] = this.tmpUp.z * sy;
    m[7] = 0;
    m[8] = this.tmpFwd.x * sz;
    m[9] = this.tmpFwd.y * sz;
    m[10] = this.tmpFwd.z * sz;
    m[11] = 0;
    m[12] = px;
    m[13] = py;
    m[14] = pz;
    m[15] = 1;

    layer.srcMatrix.set(this.tmpMat.elements, idx * 16);
    layer.srcRadius[idx] = layer.geomRadius * Math.max(sx, sy, sz);

    const tOff = idx * 4;
    layer.srcTerrain[tOff] = tnx;
    layer.srcTerrain[tOff + 1] = tny;
    layer.srcTerrain[tOff + 2] = tnz;
    layer.srcTerrain[tOff + 3] = th;

    this.tmpPos.set(px, py, pz);
    this.tmpScale.set(sx, sy, sz);
    const pad = Math.max(sx, sy, sz) * 1.4;
    layer.bounds.min.min(this.tmpPos.clone().addScalar(-pad));
    layer.bounds.max.max(this.tmpPos.clone().addScalar(pad));
    layer.count = idx + 1;
  }

  public setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  /** Real maps: boulders take the colour and grain of their grey cliffs. */
  public setLayeredRock(layered: boolean): void {
    this.uLayeredRock.value = layered ? 1.0 : 0.0;
  }

  public setDebugRed(enabled: boolean): void {
    this.uDebugRed.value = enabled ? 1.0 : 0.0;
  }

  /**
   * Compact CPU scatter & bake pass (~1 ms, called ONLY when terrain/rocks change, NEVER per frame!):
   * Packs ONLY active shoreline rocks into tight GPU buffers and sets exact `mesh.count = activeCount`.
   */
  public rebuildFromGroundHeightmap(
    groundHeight: Float32Array,
    gridSize: number,
    worldSize: number,
    halfWorld: number,
    density: number,
    strataAngleDeg: number,
  ): void {
    const safeDensity = clamp(density, 0.0, 1.0);
    this.uStrataAngleRad.value = (strataAngleDeg * Math.PI) / 180;

    for (const layer of this.layers) {
      layer.count = 0;
      layer.bounds.makeEmpty();
    }

    const invWorldToGrid = (gridSize - 1) / worldSize;
    const maxIdx = gridSize - 1.001;

    const sampleH = (wx: number, wz: number): number => {
      const u = clamp((wx + halfWorld) * invWorldToGrid, 0.0, maxIdx);
      const v = clamp((wz + halfWorld) * invWorldToGrid, 0.0, maxIdx);
      const x0 = Math.floor(u);
      const z0 = Math.floor(v);
      const x1 = x0 + 1 < gridSize ? x0 + 1 : gridSize - 1;
      const z1 = z0 + 1 < gridSize ? z0 + 1 : gridSize - 1;
      const fx = u - x0;
      const fz = v - z0;
      const r0 = z0 * gridSize;
      const r1 = z1 * gridSize;
      const a = groundHeight[r0 + x0] + (groundHeight[r0 + x1] - groundHeight[r0 + x0]) * fx;
      const b = groundHeight[r1 + x0] + (groundHeight[r1 + x1] - groundHeight[r1 + x0]) * fx;
      return a + (b - a) * fz;
    };

    const sampleN = (wx: number, wz: number, out: Vector3): Vector3 => {
      const eps = 1.4;
      const hL = sampleH(wx - eps, wz);
      const hR = sampleH(wx + eps, wz);
      const hD = sampleH(wx, wz - eps);
      const hU = sampleH(wx, wz + eps);
      const sx = (hR - hL) / (eps * 2.0);
      const sz = (hU - hD) / (eps * 2.0);
      return out.set(-sx, 1.0, -sz).normalize();
    };

    const span = TERRAIN_HALF_WORLD * 1.64;
    const cellStep = span / CLUSTER_GRID;
    const nTmp = new Vector3();

    for (let gz = 0; gz < CLUSTER_GRID; gz++) {
      for (let gx = 0; gx < CLUSTER_GRID; gx++) {
        const clusterIdx = gz * CLUSTER_GRID + gx;
        const ccx = gx + 13.7;
        const ccz = gz + 29.3;
        const rx = hash21CPU(ccx + 3.1, ccz + 11.7);
        const rz = hash21CPU(ccx + 21.4, ccz + 5.9);

        const ax = (gx + rx * 0.76 + 0.12) * cellStep - span * 0.5;
        const az = (gz + rz * 0.76 + 0.12) * cellStep - span * 0.5;
        const hC = sampleH(ax, az);

        // Fast early reject: skip open sea & high plateaus immediately!
        if (hC < -0.95 || hC > 8.2) continue;

        const hN = sampleH(ax, az + 4.8);
        const hS = sampleH(ax, az - 4.8);
        const hE = sampleH(ax + 4.8, az);
        const hW = sampleH(ax - 4.8, az);
        const hNE = sampleH(ax + 6.0, az + 6.0);
        const hNW = sampleH(ax - 6.0, az + 6.0);
        const hSE = sampleH(ax + 6.0, az - 6.0);
        const hSW = sampleH(ax - 6.0, az - 6.0);

        const nearMax = Math.max(Math.max(hN, hS), Math.max(hE, hW));
        const farMax = Math.max(Math.max(hNE, hNW), Math.max(hSE, hSW));
        const wallJump = Math.max(nearMax - hC, (farMax - hC) * 0.85);
        const cliffFootProx = smoothstep(0.85, 4.0, wallJump);

        const ringAvg = (hN + hS + hE + hW + hNE + hNW + hSE + hSW) * 0.125;
        const concavity = smoothstep(0.16, 1.8, ringAvg - hC);

        const localNy = sampleN(ax, az, nTmp).y;
        const sitBand = smoothstep(0.46, 0.74, localNy);
        // Covers abrasion benches (-0.75..+2 m), shoreline beaches & lower cliff talus aprons (up to +7.8 m!)
        const elevMask = smoothstep(-0.85, -0.05, hC) * smoothstep(8.0, 3.2, hC);

        const patchNoise = valueNoise2DCPU(ax * 0.052 + 7.3, az * 0.052 + 19.1);
        const patchGate = smoothstep(0.28, 0.64, patchNoise + concavity * 0.34);
        const geoBias = Math.max(cliffFootProx, concavity);

        const strength = elevMask * sitBand * patchGate * mix(0.22, 1.0, geoBias);
        if (strength <= 0.1) continue;

        // Tier 1: 1-2 Core Boulders (1.0-2.1 m, castShadow = true)
        for (let sub = 0; sub < CORES_PER_CLUSTER; sub++) {
          const sx = clusterIdx * 0.37;
          const sy = sub * 17.3 + 5.1;
          const r1 = hash21CPU(sx, sy);
          const subThresh = sub === 0 ? 0.12 : 0.28;
          if (strength <= subThresh || r1 >= strength * safeDensity * 2.2) continue;

          const r2 = hash21CPU(sx + 19.3, sy + 7.1);
          const r3 = hash21CPU(sx + 41.7, sy + 23.9);
          const r4 = hash21CPU(sx + 67.2, sy + 13.5);
          const angle = r2 * TWO_PI;
          const dist = sub * mix(1.0, 2.1, r3);
          const px = ax + Math.cos(angle) * dist;
          const pz = az + Math.sin(angle) * dist;
          const h = sampleH(px, pz);
          const nW = sampleN(px, pz, nTmp);
          if (h <= -0.85 || h >= 7.6 || nW.y <= 0.45) continue;

          const sizeScale = sub === 0 ? 1.0 : 0.76;
          const baseS = mix(1.0, 2.05, r3) * sizeScale;
          const scX = baseS * mix(0.85, 1.24, r1);
          const scY = baseS * mix(0.62, 0.96, r2);
          const scZ = baseS * mix(0.82, 1.22, r4);
          this.pushInstance(
            this.coreLayer,
            px,
            h - scY * 0.32,
            pz,
            mix(0, nW.x, 0.42),
            mix(1, nW.y, 0.42),
            mix(0, nW.z, 0.42),
            r4 * TWO_PI,
            scX,
            scY,
            scZ,
            nW.x,
            nW.y,
            nW.z,
            h,
          );
        }

        // Tier 2: 4-7 Medium Surrounding Stones (0.40-0.95 m, castShadow = false)
        for (let sub = 0; sub < MEDIUM_PER_CLUSTER; sub++) {
          const sx = clusterIdx * 0.53;
          const sy = sub * 29.7 + 11.3;
          const r1 = hash21CPU(sx, sy);
          if (strength <= 0.11 || r1 >= strength * safeDensity * 3.1) continue;

          const r2 = hash21CPU(sx + 13.1, sy + 31.4);
          const r3 = hash21CPU(sx + 47.9, sy + 9.2);
          const r4 = hash21CPU(sx + 71.3, sy + 43.1);
          const angle = sub * 2.39996 + r2 * 0.85;
          const dist = mix(0.9, 4.2, Math.pow(r3, 0.75));
          const px = ax + Math.cos(angle) * dist;
          const pz = az + Math.sin(angle) * dist;
          const h = sampleH(px, pz);
          const nW = sampleN(px, pz, nTmp);
          if (h <= -0.75 || h >= 7.2 || nW.y <= 0.5) continue;

          const distTaper = mix(1.0, 0.68, dist / 4.4);
          const baseS = mix(0.4, 0.92, r2) * distTaper;
          const scX = baseS * mix(0.82, 1.24, r1);
          const scY = baseS * mix(0.52, 0.82, r3);
          const scZ = baseS * mix(0.8, 1.22, r4);
          this.pushInstance(
            this.mediumLayer,
            px,
            h - scY * 0.35,
            pz,
            mix(0, nW.x, 0.58),
            mix(1, nW.y, 0.58),
            mix(0, nW.z, 0.58),
            r4 * TWO_PI,
            scX,
            scY,
            scZ,
            nW.x,
            nW.y,
            nW.z,
            h,
          );
        }

        // Tier 3a: Flat-Footprint Beach Cobbles (strictly planar sand, zero rim overhang!)
        for (let sub = 0; sub < COBBLES_PER_CLUSTER; sub++) {
          const sx = clusterIdx * 0.71;
          const sy = sub * 37.1 + 19.7;
          const r1 = hash21CPU(sx, sy);
          if (strength <= 0.14 || r1 >= strength * safeDensity * 2.0) continue;

          const r2 = hash21CPU(sx + 17.9, sy + 27.3);
          const r3 = hash21CPU(sx + 53.1, sy + 11.8);
          const r4 = hash21CPU(sx + 83.4, sy + 39.2);
          const angle = sub * Math.PI + r2 * 1.6;
          const dist = mix(0.65, 2.8, r3);
          const px = ax + Math.cos(angle) * dist;
          const pz = az + Math.sin(angle) * dist;
          const h = sampleH(px, pz);
          const nW = sampleN(px, pz, nTmp);
          if (h <= 0.14 || h >= 3.2 || nW.y <= 0.89) continue;

          // Verify ALL 4 outer rim points sit flush on ground so disc NEVER floats!
          const edgeR = 1.45;
          const hE = sampleH(px + edgeR, pz);
          const hW = sampleH(px - edgeR, pz);
          const hN = sampleH(px, pz + edgeR);
          const hS = sampleH(px, pz - edgeR);
          const minEdge = Math.min(Math.min(hE, hW), Math.min(hN, hS));
          const maxEdge = Math.max(Math.max(hE, hW), Math.max(hN, hS));
          if (minEdge < h - 0.16 || maxEdge > h + 0.36) continue;

          const s = mix(1.25, 2.0, r2);
          const scY = s * 0.32;
          this.pushInstance(
            this.cobbleLayer,
            px,
            h - scY * 0.38,
            pz,
            nW.x,
            nW.y,
            nW.z,
            r4 * TWO_PI,
            s,
            scY,
            s * mix(0.86, 1.14, r3),
            nW.x,
            nW.y,
            nW.z,
            h,
          );
        }

        // Tier 3b: Tiny Angular Pebbles (0.20-0.44 m, deeply embedded 38%)
        for (let sub = 0; sub < PEBBLES_PER_CLUSTER; sub++) {
          const sx = clusterIdx * 0.89;
          const sy = sub * 43.3 + 7.9;
          const r1 = hash21CPU(sx, sy);
          if (strength <= 0.1 || r1 >= strength * safeDensity * 3.1) continue;

          const r2 = hash21CPU(sx + 23.7, sy + 15.1);
          const r3 = hash21CPU(sx + 61.2, sy + 29.4);
          const r4 = hash21CPU(sx + 91.7, sy + 51.3);
          const angle = sub * 1.2566 + r2 * 1.1;
          const dist = mix(0.85, 4.8, Math.pow(r3, 0.82));
          const px = ax + Math.cos(angle) * dist;
          const pz = az + Math.sin(angle) * dist;
          const h = sampleH(px, pz);
          const nW = sampleN(px, pz, nTmp);
          if (h <= -0.55 || h >= 6.8 || nW.y <= 0.54) continue;

          const baseS = mix(0.22, 0.44, r2);
          const scX = baseS * mix(0.8, 1.25, r1);
          const scY = baseS * mix(0.45, 0.72, r3);
          const scZ = baseS * mix(0.8, 1.25, r4);
          this.pushInstance(
            this.pebbleLayer,
            px,
            h - scY * 0.38,
            pz,
            mix(0, nW.x, 0.65),
            mix(1, nW.y, 0.65),
            mix(0, nW.z, 0.65),
            r4 * TWO_PI,
            scX,
            scY,
            scZ,
            nW.x,
            nW.y,
            nW.z,
            h,
          );
        }
      }
    }

    // Real maps have their own stones and fallen blocks (BeachStones, FallenBlocks).
    if (this.uLayeredRock.value > 0) for (const layer of this.layers) layer.count = 0;

    // Finalize compact instance counts, dirty flags & real frustum bounding spheres!
    let totalActive = 0;
    for (const layer of this.layers) totalActive += layer.count;
    this.lodDirty = true;
    // Until the first updateLod (no camera yet) everything goes in at full detail.
    if (!this.lodCamera) this.distribute(null);
    console.info(`[CliffRocks] Packed ${totalActive} active rocks (0 ghost instances)`);
  }

  public getActiveCount(): number {
    let sum = 0;
    for (const layer of this.layers) sum += layer.count;
    return sum;
  }

  public getMaterials(): Record<RockAssetKey, MeshStandardNodeMaterial> {
    return this.materials;
  }

  public dispose(): void {
    for (const layer of this.layers) {
      for (const lod of layer.lods) {
        lod.mesh.geometry.dispose();
        lod.mesh.dispose();
      }
    }
    const uniqueMats = new Set(Object.values(this.materials));
    for (const mat of uniqueMats) {
      mat.dispose();
    }
  }
}
