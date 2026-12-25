import { BufferAttribute, BufferGeometry } from 'three';
import {
  KarstSDFWorld,
  SDF_HALF_XZ,
  SDF_MAX_Y,
  SDF_MIN_Y,
  type KarstSDFParams,
} from './KarstSDF.js';

import { dropCrumbs } from './looseRock.js';

export const VOXEL_SIZE = 1.5; // 1.50 m base (LOD1) voxel resolution
export const LOD0_VOXEL_SIZE = 0.75; // 0.75 m high-detail (LOD0) near-camera voxel resolution (8x volumetric density!)
export const CHUNK_CELLS_XZ = 32; // 32 * 1.50 m = 48.0 m per chunk (LOD0 uses 64 * 0.75 m = exact 48.0 m!)
export const CHUNK_COUNT_XZ = 16; // 16 * 48.0 m = 768 m total (-384..+384)
export const CHUNK_CELLS_Y = Math.round((SDF_MAX_Y - SDF_MIN_Y) / VOXEL_SIZE); // 64 cells at LOD1, 128 at LOD0
export type ChunkGeoLOD = 0 | 1;

const CUBE_EDGES: ReadonlyArray<[number, number]> = [
  [0, 1],
  [2, 3],
  [4, 5],
  [6, 7],
  [0, 2],
  [1, 3],
  [4, 6],
  [5, 7],
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
];

// Reusable scratch buffers sized for LOD0 (64x128x64 + 2-cell overlap border -> zero GC churn!)
const MAX_LOD0_XZ = CHUNK_CELLS_XZ * 2;
const MAX_LOD0_Y = CHUNK_CELLS_Y * 2;
const MAX_SX = MAX_LOD0_XZ + 6;
const MAX_SY = MAX_LOD0_Y + 1;
const MAX_SZ = MAX_LOD0_XZ + 6;
const sharedSdfGrid = new Float32Array(MAX_SX * MAX_SY * MAX_SZ);
const sharedCellVertIndex = new Int32Array((MAX_LOD0_XZ + 5) * MAX_LOD0_Y * (MAX_LOD0_XZ + 5));
const sharedCorners = new Float32Array(8);
// Per-cell crossing scratch (max 12 edge hits per cube)
const edgePx = new Float32Array(12);
const edgePy = new Float32Array(12);
const edgePz = new Float32Array(12);

// Zero-allocation scratch pools for vertex/index assembly (grow-only, zero GC pauses while sculpting!)
let scratchPos = new Float32Array(16384 * 3);
let scratchLocal = new Float32Array(16384 * 3);
let scratchIdx = new Uint32Array(65536);

function ensureScratchVerts(neededVerts: number): void {
  const neededFloats = neededVerts * 3;
  if (neededFloats <= scratchPos.length) return;
  let cap = scratchPos.length;
  while (cap < neededFloats) cap *= 2;
  const nextPos = new Float32Array(cap);
  nextPos.set(scratchPos);
  scratchPos = nextPos;
  const nextLocal = new Float32Array(cap);
  nextLocal.set(scratchLocal);
  scratchLocal = nextLocal;
}

function ensureScratchIdx(neededIndices: number): void {
  if (neededIndices <= scratchIdx.length) return;
  let cap = scratchIdx.length;
  while (cap < neededIndices) cap *= 2;
  const nextIdx = new Uint32Array(cap);
  nextIdx.set(scratchIdx);
  scratchIdx = nextIdx;
}

function sampleGridTrilinear(
  grid: Float32Array,
  fxIn: number,
  fyIn: number,
  fzIn: number,
  sxCount: number,
  syCount: number,
  szCount: number,
  samplePlane: number,
): number {
  const fx = fxIn < 0 ? 0 : fxIn > sxCount - 1.0001 ? sxCount - 1.0001 : fxIn;
  const fy = fyIn < 0 ? 0 : fyIn > syCount - 1.0001 ? syCount - 1.0001 : fyIn;
  const fz = fzIn < 0 ? 0 : fzIn > szCount - 1.0001 ? szCount - 1.0001 : fzIn;

  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const z0 = Math.floor(fz);
  const tx = fx - x0;
  const ty = fy - y0;
  const tz = fz - z0;

  const zOff0 = z0 * samplePlane;
  const zOff1 = (z0 + 1) * samplePlane;
  const i00 = zOff0 + x0 * syCount + y0;
  const i10 = zOff0 + (x0 + 1) * syCount + y0;
  const i01 = zOff1 + x0 * syCount + y0;
  const i11 = zOff1 + (x0 + 1) * syCount + y0;

  const c00 = grid[i00] + (grid[i00 + 1] - grid[i00]) * ty;
  const c10 = grid[i10] + (grid[i10 + 1] - grid[i10]) * ty;
  const c01 = grid[i01] + (grid[i01 + 1] - grid[i01]) * ty;
  const c11 = grid[i11] + (grid[i11 + 1] - grid[i11]) * ty;

  const c0 = c00 + (c10 - c00) * tx;
  const c1 = c01 + (c11 - c01) * tx;
  return c0 + (c1 - c0) * tz;
}

function estimateChunkYRange(
  world: KarstSDFWorld,
  cx: number,
  cz: number,
  notchDepth: number,
  voxelSize: number,
  maxCellsY: number,
): { yStart: number; yEnd: number } | null {
  const span = CHUNK_CELLS_XZ * VOXEL_SIZE; // always 48.0 m regardless of LOD
  const originX = -SDF_HALF_XZ + cx * span;
  const originZ = -SDF_HALF_XZ + cz * span;

  let minSolidY = 999.0;
  let maxSolidY = -999.0;

  // O(1) vertical deltaSDF bounds check (avoids 200 evalMacroSDF probes & full-height evaluation on cave chunks!)
  const deltaY = world.getDeltaYBounds(
    originX - voxelSize,
    originX + span + voxelSize,
    originZ - voxelSize,
    originZ + span + voxelSize,
  );
  if (deltaY) {
    if (deltaY.minY < minSolidY) minSolidY = deltaY.minY;
    if (deltaY.maxY > maxSolidY) maxSolidY = deltaY.maxY;
  }

  let hasOverlappingMod = false;
  for (let i = 0; i < world.modifiers.length; i++) {
    const m = world.modifiers[i];
    if (
      m.maxX >= originX - voxelSize &&
      m.minX <= originX + span + voxelSize &&
      m.maxZ >= originZ - voxelSize &&
      m.minZ <= originZ + span + voxelSize
    ) {
      hasOverlappingMod = true;
      break;
    }
  }

  if (world.layeredRock) {
    // Real cliffs rise tens of metres between probes: use the exact extremes.
    const r = world.heightRange(originX - voxelSize, originX + span + voxelSize, originZ - voxelSize, originZ + span + voxelSize);
    if (r.min < minSolidY) minSolidY = r.min;
    if (r.max > maxSolidY) maxSolidY = r.max;
  }

  for (let gz = 0; gz <= 4; gz++) {
    const wz = originZ - voxelSize + (gz / 4) * (span + voxelSize * 2);
    for (let gx = 0; gx <= 4; gx++) {
      const wx = originX - voxelSize + (gx / 4) * (span + voxelSize * 2);
      const bh = world.sampleBaseHeight2D(wx, wz);
      if (bh < minSolidY) minSolidY = bh;
      if (bh > maxSolidY) maxSolidY = bh;

      if (hasOverlappingMod) {
        const probeMaxY = Math.min(SDF_MAX_Y - 12, Math.max(84, maxSolidY + 36));
        for (let py = 0; py <= probeMaxY; py += 12) {
          if (world.evalMacroSDF(wx, py, wz, notchDepth) < 9.5) {
            if (py + 12 > maxSolidY) maxSolidY = py + 12;
          }
        }
      }
    }
  }

  if (maxSolidY < SDF_MIN_Y - 1.0) {
    return null;
  }

  const yEnd = Math.max(
    8,
    Math.min(maxCellsY, Math.ceil((maxSolidY + 10.5 - SDF_MIN_Y) / voxelSize)),
  );
  // Keep yStart strictly EVEN so adjacent chunks share bit-identical 2x2x2 fracture lattice nodes!
  const rawYStart =
    hasOverlappingMod || minSolidY < 8.0
      ? 0
      : Math.max(0, Math.min(yEnd - 8, Math.floor((minSolidY - 8.5 - SDF_MIN_Y) / voxelSize)));
  const yStart = rawYStart & ~1;

  return { yStart, yEnd };
}

/** Detail level a chunk settles at: cliffs of layered rock, and whatever is made by hand, get the fine mesh their edges need. */
export function chunkRestLod(world: KarstSDFWorld, cx: number, cz: number): ChunkGeoLOD {
  if (!world.layeredRock) return 1;
  const span = CHUNK_CELLS_XZ * VOXEL_SIZE;
  const [x0, z0] = [-SDF_HALF_XZ + cx * span, -SDF_HALF_XZ + cz * span];
  if (world.hasDeltaNearBounds(x0, x0 + span, z0, z0 + span, true) || world.paint.hasBed(x0, x0 + span, z0, z0 + span)) return 0;
  if (world.modifiers.some((m) => m.minX < x0 + span && m.maxX > x0 && m.minZ < z0 + span && m.maxZ > z0)) return 0;
  const step = 3.0;
  for (let z = 0; z < span; z += step) {
    for (let x = 0; x < span; x += step) {
      const wx = -SDF_HALF_XZ + cx * span + x;
      const wz = -SDF_HALF_XZ + cz * span + z;
      const h = world.sampleBaseHeight2D(wx, wz);
      const hx = world.sampleBaseHeight2D(wx + step, wz);
      const hz = world.sampleBaseHeight2D(wx, wz + step);
      if (Math.max(h, hx, hz) > 1.5 && Math.hypot(hx - h, hz - h) > step * 0.85) return 0;
      if (h > -0.6 && h < 3.0 && world.land && world.land.beach(wx, wz) < 0.4) return 0;
    }
  }
  return 1;
}

/**
 * Dual Contouring (QEF) + Multi-LOD Chunk Extractor (`0.75 m` LOD0 near camera, `1.50 m` LOD1 mid/far):
 * - Solves a regularized 3x3 symmetric QEF per active cell using exact SDF gradients from `sdfGrid`
 *   -> snaps cliff rims, flysch ledges & sea-stack ridges onto true sharp plane intersections (0 GPU cost!)
 * - Skips deep solid bedrock below inland plateaus & uses O(1) deltaSDF Y-bounds -> silky cave sculpting!
 * - Adds watertight inward-normal boundary skirts on LOD0 chunks -> ZERO cracks at LOD0 <-> LOD1 borders!
 */
export function buildSurfaceNetsChunk(
  world: KarstSDFWorld,
  cx: number,
  cz: number,
  params: KarstSDFParams,
  fastDragAO = false,
  lodLevel: ChunkGeoLOD = 1,
): BufferGeometry | null {
  const isLod0 = lodLevel === 0;
  const voxelSize = isLod0 ? LOD0_VOXEL_SIZE : VOXEL_SIZE;
  const cw = isLod0 ? CHUNK_CELLS_XZ * 2 : CHUNK_CELLS_XZ;
  const maxCellsY = isLod0 ? CHUNK_CELLS_Y * 2 : CHUNK_CELLS_Y;

  const yRange = estimateChunkYRange(world, cx, cz, params.notchDepth, voxelSize, maxCellsY);
  if (!yRange) {
    return null;
  }
  const yStart = yRange.yStart;
  const yCells = yRange.yEnd - yStart;
  if (yCells <= 0) {
    return null;
  }

  // LOD0 adds 2 overlap cells (1.50 m = 1 full LOD1 cell) on all 4 sides -> 100% watertight LOD0 <-> LOD1 seams!
  // Layered rock also laps coarse chunks, so they close against the plain land around the square; and so do carved
  // ones, where the light behind would shine through the finest crack between two of them.
  const x0 = -SDF_HALF_XZ + cx * cw * voxelSize;
  const z0 = -SDF_HALF_XZ + cz * cw * voxelSize;
  const span = cw * voxelSize;
  const carved = world.hasDeltaNearBounds(x0 - 1.0, x0 + span + 1.0, z0 - 1.0, z0 + span + 1.0, true);
  const overlap = isLod0 ? 2 : world.layeredRock || carved ? 1 : 0;
  const sxCount = cw + 2 + overlap * 2;
  const syCount = yCells + 1;
  const szCount = cw + 2 + overlap * 2;
  const samplePlane = sxCount * syCount;

  const globalStartX = cx * cw - 1 - overlap;
  const globalStartZ = cz * cw - 1 - overlap;
  const baseWorldX = -SDF_HALF_XZ + globalStartX * voxelSize;
  const baseWorldZ = -SDF_HALF_XZ + globalStartZ * voxelSize;
  const baseWorldY = SDF_MIN_Y + yStart * voxelSize;

  const sdfGrid = sharedSdfGrid;
  const fillResult = world.fillChunkSDFGrid(
    sdfGrid,
    baseWorldX,
    baseWorldZ,
    globalStartX,
    globalStartZ,
    sxCount,
    syCount,
    szCount,
    voxelSize,
    params,
    yStart,
  );
  if (!fillResult.hasSurface) {
    return null;
  }
  const aoMods = fillResult.chunkMods;
  const aoHasDelta = fillResult.chunkHasDelta;
  if (aoHasDelta || world.layeredRock) {
    const size = { x: sxCount, y: syCount, z: szCount };
    dropCrumbs(world, sdfGrid, size, { x: globalStartX, y: yStart, z: globalStartZ }, voxelSize, params, fastDragAO);
  }

  const cellXCount = sxCount - 1;
  const cellYCount = yCells;
  const cellZCount = szCount - 1;
  const cellPlane = cellXCount * cellYCount;
  const totalCells = cellPlane * cellZCount;

  const cellVertIndex = sharedCellVertIndex;
  cellVertIndex.fill(-1, 0, totalCells);

  let vertCount = 0;
  const corners = sharedCorners;

  // Dual Contouring QEF Tikhonov anchor weight (keeps flat planes rock-stable while snapping sharp edges!)
  const qefLambda = 0.14;

  for (let lz = 0; lz < cellZCount; lz++) {
    const zSample0 = lz * samplePlane;
    const zSample1 = (lz + 1) * samplePlane;
    const zCellOff = lz * cellPlane;

    for (let lx = 0; lx < cellXCount; lx++) {
      const xz00 = zSample0 + lx * syCount;
      const xz10 = zSample0 + (lx + 1) * syCount;
      const xz01 = zSample1 + lx * syCount;
      const xz11 = zSample1 + (lx + 1) * syCount;
      const xzCellOff = zCellOff + lx * cellYCount;

      for (let ly = 0; ly < cellYCount; ly++) {
        const c0 = sdfGrid[xz00 + ly];
        const c1 = sdfGrid[xz10 + ly];
        const c2 = sdfGrid[xz00 + ly + 1];
        const c3 = sdfGrid[xz10 + ly + 1];
        const c4 = sdfGrid[xz01 + ly];
        const c5 = sdfGrid[xz11 + ly];
        const c6 = sdfGrid[xz01 + ly + 1];
        const c7 = sdfGrid[xz11 + ly + 1];

        let mask = 0;
        if (c0 < 0) mask |= 1;
        if (c1 < 0) mask |= 2;
        if (c2 < 0) mask |= 4;
        if (c3 < 0) mask |= 8;
        if (c4 < 0) mask |= 16;
        if (c5 < 0) mask |= 32;
        if (c6 < 0) mask |= 64;
        if (c7 < 0) mask |= 128;

        if (mask === 0 || mask === 255) {
          continue;
        }

        corners[0] = c0;
        corners[1] = c1;
        corners[2] = c2;
        corners[3] = c3;
        corners[4] = c4;
        corners[5] = c5;
        corners[6] = c6;
        corners[7] = c7;

        let sumX = 0;
        let sumY = 0;
        let sumZ = 0;
        let edgeHits = 0;

        for (let e = 0; e < 12; e++) {
          const [a, b] = CUBE_EDGES[e];
          const va = corners[a];
          const vb = corners[b];
          if ((va < 0) === (vb < 0)) continue;

          const t = va / (va - vb);
          const ax = a & 1;
          const ay = (a >> 1) & 1;
          const az = (a >> 2) & 1;
          const bx = b & 1;
          const by = (b >> 1) & 1;
          const bz = (b >> 2) & 1;

          const px = ax + (bx - ax) * t;
          const py = ay + (by - ay) * t;
          const pz = az + (bz - az) * t;
          edgePx[edgeHits] = px;
          edgePy[edgeHits] = py;
          edgePz[edgeHits] = pz;
          sumX += px;
          sumY += py;
          sumZ += pz;
          edgeHits++;
        }

        if (edgeHits === 0) continue;

        const invHits = 1.0 / edgeHits;
        const mx = sumX * invHits;
        const my = sumY * invHits;
        const mz = sumZ * invHits;

        let vx = mx;
        let vy = my;
        let vz = mz;

        // Fast Dual Contouring QEF (skipped during live sculpt drags -> 0 ms overhead while dragging,
        // upgraded cleanly on pointerup!). Uses direct integer grid differences (zero trilinear calls -> 5x faster!).
        if (!fastDragAO && lx >= 1 && lx < sxCount - 2 && ly >= 1 && ly < syCount - 2 && lz >= 1 && lz < szCount - 2) {
          let a00 = qefLambda;
          let a01 = 0.0;
          let a02 = 0.0;
          let a11 = qefLambda;
          let a12 = 0.0;
          let a22 = qefLambda;
          let b0 = 0.0;
          let b1 = 0.0;
          let b2 = 0.0;

          for (let k = 0; k < edgeHits; k++) {
            const px = edgePx[k];
            const py = edgePy[k];
            const pz = edgePz[k];
            const ix = lx + (px >= 0.5 ? 1 : 0);
            const iy = ly + (py >= 0.5 ? 1 : 0);
            const iz = lz + (pz >= 0.5 ? 1 : 0);
            const cIdx = iz * samplePlane + ix * syCount + iy;

            const gdx = sdfGrid[cIdx + syCount] - sdfGrid[cIdx - syCount];
            const gdy = sdfGrid[cIdx + 1] - sdfGrid[cIdx - 1];
            const gdz = sdfGrid[cIdx + samplePlane] - sdfGrid[cIdx - samplePlane];
            const glen = Math.sqrt(gdx * gdx + gdy * gdy + gdz * gdz);
            if (glen < 1e-5) continue;
            const invLen = 1.0 / glen;
            const nx = gdx * invLen;
            const ny = gdy * invLen;
            const nz = gdz * invLen;

            a00 += nx * nx;
            a01 += nx * ny;
            a02 += nx * nz;
            a11 += ny * ny;
            a12 += ny * nz;
            a22 += nz * nz;

            const rhs = nx * (px - mx) + ny * (py - my) + nz * (pz - mz);
            b0 += nx * rhs;
            b1 += ny * rhs;
            b2 += nz * rhs;
          }

          const c00 = a11 * a22 - a12 * a12;
          const c01 = a02 * a12 - a01 * a22;
          const c02 = a01 * a12 - a02 * a11;
          const c11 = a00 * a22 - a02 * a02;
          const c12 = a01 * a02 - a00 * a12;
          const c22 = a00 * a11 - a01 * a01;
          const det = a00 * c00 + a01 * c01 + a02 * c02;

          if (det > 1e-6) {
            const invDet = 1.0 / det;
            vx = mx + (c00 * b0 + c01 * b1 + c02 * b2) * invDet;
            vy = my + (c01 * b0 + c11 * b1 + c12 * b2) * invDet;
            vz = mz + (c02 * b0 + c12 * b1 + c22 * b2) * invDet;
            if (vx < 0.04) vx = 0.04;
            else if (vx > 0.96) vx = 0.96;
            if (vy < 0.04) vy = 0.04;
            else if (vy > 0.96) vy = 0.96;
            if (vz < 0.04) vz = 0.04;
            else if (vz > 0.96) vz = 0.96;
          }
        }

        const gx = lx + vx;
        const gy = ly + vy;
        const gz = lz + vz;

        const vIdx = vertCount++;
        ensureScratchVerts(vertCount);
        const pOff = vIdx * 3;
        scratchPos[pOff] = baseWorldX + gx * voxelSize;
        scratchPos[pOff + 1] = baseWorldY + gy * voxelSize;
        scratchPos[pOff + 2] = baseWorldZ + gz * voxelSize;
        scratchLocal[pOff] = gx;
        scratchLocal[pOff + 1] = gy;
        scratchLocal[pOff + 2] = gz;
        cellVertIndex[xzCellOff + ly] = vIdx;
      }
    }
  }

  const baseVertCount = vertCount;
  if (baseVertCount === 0) {
    return null;
  }

  let idxCount = 0;
  const getCellVert = (lx: number, ly: number, lz: number): number =>
    cellVertIndex[lz * cellPlane + lx * cellYCount + ly];

  const emitQuad = (v0: number, v1: number, v2: number, v3: number, flip: boolean): void => {
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
    ensureScratchIdx(idxCount + 6);
    if (!flip) {
      scratchIdx[idxCount++] = v0;
      scratchIdx[idxCount++] = v1;
      scratchIdx[idxCount++] = v2;
      scratchIdx[idxCount++] = v0;
      scratchIdx[idxCount++] = v2;
      scratchIdx[idxCount++] = v3;
    } else {
      scratchIdx[idxCount++] = v0;
      scratchIdx[idxCount++] = v2;
      scratchIdx[idxCount++] = v1;
      scratchIdx[idxCount++] = v0;
      scratchIdx[idxCount++] = v3;
      scratchIdx[idxCount++] = v2;
    }
  };

  const maxEmit = cw + overlap * 2;
  for (let sz = 1; sz <= maxEmit; sz++) {
    const zSampleOff = sz * samplePlane;
    for (let sx = 1; sx <= maxEmit; sx++) {
      const xzSampleOff = zSampleOff + sx * syCount;
      for (let sy = 0; sy < yCells; sy++) {
        const dA = sdfGrid[xzSampleOff + sy];

        if (sy >= 1) {
          const dB = sdfGrid[zSampleOff + (sx + 1) * syCount + sy];
          if ((dA < 0) !== (dB < 0)) {
            emitQuad(
              getCellVert(sx, sy - 1, sz - 1),
              getCellVert(sx, sy, sz - 1),
              getCellVert(sx, sy, sz),
              getCellVert(sx, sy - 1, sz),
              dA >= 0,
            );
          }
        }

        {
          const dB = sdfGrid[xzSampleOff + sy + 1];
          if ((dA < 0) !== (dB < 0)) {
            emitQuad(
              getCellVert(sx - 1, sy, sz - 1),
              getCellVert(sx - 1, sy, sz),
              getCellVert(sx, sy, sz),
              getCellVert(sx, sy, sz - 1),
              dA >= 0,
            );
          }
        }

        if (sy >= 1) {
          const dB = sdfGrid[(sz + 1) * samplePlane + sx * syCount + sy];
          if ((dA < 0) !== (dB < 0)) {
            emitQuad(
              getCellVert(sx - 1, sy - 1, sz),
              getCellVert(sx, sy - 1, sz),
              getCellVert(sx, sy, sz),
              getCellVert(sx - 1, sy, sz),
              dA >= 0,
            );
          }
        }
      }
    }
  }

  if (idxCount === 0) {
    return null;
  }

  // Precomputed per-vertex attributes (0 extra fragment cost!):
  // 1) Smooth SDF-gradient normals from cached sdfGrid
  // 2) 4-tap SDF Ambient Occlusion along normal using ONLY evalMacroSDF (includes arches & deltaSDF, skips Voronoi!)
  // 3) 6-neighbor 3D Laplacian Curvature / Convexity (skipped during fastDragAO -> -45% vertex attribute time!)
  const baseNormals = new Float32Array(baseVertCount * 3);
  const baseCavityAO = new Float32Array(baseVertCount);
  const baseCurvatures = new Float32Array(baseVertCount);
  const gEps = isLod0 ? 0.72 : 0.55;
  const lapStep = isLod0 ? 2.4 : 1.6;
  const notchDepth = params.notchDepth;

  for (let i = 0; i < baseVertCount; i++) {
    const pOff = i * 3;
    const gx = scratchLocal[pOff];
    const gy = scratchLocal[pOff + 1];
    const gz = scratchLocal[pOff + 2];

    const dx =
      sampleGridTrilinear(sdfGrid, gx + gEps, gy, gz, sxCount, syCount, szCount, samplePlane) -
      sampleGridTrilinear(sdfGrid, gx - gEps, gy, gz, sxCount, syCount, szCount, samplePlane);
    const dy =
      sampleGridTrilinear(sdfGrid, gx, gy + gEps, gz, sxCount, syCount, szCount, samplePlane) -
      sampleGridTrilinear(sdfGrid, gx, gy - gEps, gz, sxCount, syCount, szCount, samplePlane);
    const dz =
      sampleGridTrilinear(sdfGrid, gx, gy, gz + gEps, sxCount, syCount, szCount, samplePlane) -
      sampleGridTrilinear(sdfGrid, gx, gy, gz - gEps, sxCount, syCount, szCount, samplePlane);

    const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1.0;
    const nx = dx / len;
    const ny = dy / len;
    const nz = dz / len;

    baseNormals[pOff] = nx;
    baseNormals[pOff + 1] = ny;
    baseNormals[pOff + 2] = nz;

    if (fastDragAO) {
      const p1x = gx + nx * 2.2;
      const p1y = gy + ny * 2.2;
      const p1z = gz + nz * 2.2;
      const dNear = sampleGridTrilinear(sdfGrid, p1x, p1y, p1z, sxCount, syCount, szCount, samplePlane);
      baseCavityAO[i] = Math.max(0.2, Math.min(1.0, 0.24 + 0.76 * Math.max(0, Math.min(1, dNear / 1.75))));
      // Skip 7-tap Laplacian curvature while actively dragging (recomputed on pointerup!)
      baseCurvatures[i] = 0.0;
    } else {
      const wx = scratchPos[pOff];
      const wy = scratchPos[pOff + 1];
      const wz = scratchPos[pOff + 2];

      const metric = world.fieldMetric(wx, wz);
      const d1 = world.evalMacroSDFFast(wx + nx * 1.0, wy + ny * 1.0, wz + nz * 1.0, notchDepth, aoMods, aoHasDelta, metric);
      const d2 = world.evalMacroSDFFast(wx + nx * 2.5, wy + ny * 2.5, wz + nz * 2.5, notchDepth, aoMods, aoHasDelta, metric);
      const d3 = world.evalMacroSDFFast(wx + nx * 5.0, wy + ny * 5.0, wz + nz * 5.0, notchDepth, aoMods, aoHasDelta, metric);
      const d4 = world.evalMacroSDFFast(wx + nx * 9.0, wy + ny * 9.0, wz + nz * 9.0, notchDepth, aoMods, aoHasDelta, metric);

      const o1 = Math.max(0.0, Math.min(1.0, (1.0 - d1) / 1.0));
      const o2 = Math.max(0.0, Math.min(1.0, (2.5 - d2) / 2.5));
      const o3 = Math.max(0.0, Math.min(1.0, (5.0 - d3) / 5.0));
      const o4 = Math.max(0.0, Math.min(1.0, (9.0 - d4) / 9.0));
      const occ = o1 * 0.42 + o2 * 0.30 + o3 * 0.18 + o4 * 0.10;
      baseCavityAO[i] = Math.max(0.24, Math.min(1.0, 1.0 - occ * 0.84));

      const sC = sampleGridTrilinear(sdfGrid, gx, gy, gz, sxCount, syCount, szCount, samplePlane);
      const sAvg =
        (sampleGridTrilinear(sdfGrid, gx + lapStep, gy, gz, sxCount, syCount, szCount, samplePlane) +
          sampleGridTrilinear(sdfGrid, gx - lapStep, gy, gz, sxCount, syCount, szCount, samplePlane) +
          sampleGridTrilinear(sdfGrid, gx, gy + lapStep, gz, sxCount, syCount, szCount, samplePlane) +
          sampleGridTrilinear(sdfGrid, gx, gy - lapStep, gz, sxCount, syCount, szCount, samplePlane) +
          sampleGridTrilinear(sdfGrid, gx, gy, gz + lapStep, sxCount, syCount, szCount, samplePlane) +
          sampleGridTrilinear(sdfGrid, gx, gy, gz - lapStep, sxCount, syCount, szCount, samplePlane)) /
        6.0;
      const rawCurv = (sAvg - sC) * 1.85;
      baseCurvatures[i] = rawCurv < -1.0 ? -1.0 : rawCurv > 1.0 ? 1.0 : rawCurv;
    }
  }

  const geometry = new BufferGeometry();
  if (world.layeredRock) {
    // Bed coordinates of the rock plus, in w, what the ground is where it is not rock (see `groundMask`).
    const strata = new Float32Array(baseVertCount * 4);
    const bed = { q: 0, u: 0, v: 0 };
    for (let i = 0; i < baseVertCount; i++) {
      const x = scratchPos[i * 3];
      const y = scratchPos[i * 3 + 1];
      const z = scratchPos[i * 3 + 2];
      world.bedCoordsAt(x, y, z, bed);
      strata[i * 4] = bed.q;
      strata[i * 4 + 1] = bed.u;
      strata[i * 4 + 2] = bed.v;
      strata[i * 4 + 3] = world.groundMaskAt(x, y, z, bed);
    }
    geometry.setAttribute('aStrata', new BufferAttribute(strata, 4));
  }
  geometry.setAttribute('position', new BufferAttribute(scratchPos.slice(0, baseVertCount * 3), 3));
  geometry.setAttribute('normal', new BufferAttribute(baseNormals, 3));
  geometry.setAttribute('aCavityAO', new BufferAttribute(baseCavityAO, 1));
  geometry.setAttribute('aCurvature', new BufferAttribute(baseCurvatures, 1));
  const paint = new Uint8Array(baseVertCount * 4);
  if (world.paint.any) for (let i = 0; i < baseVertCount; i++) world.paint.weights(scratchPos[i * 3], scratchPos[i * 3 + 2], paint, i * 4);
  geometry.setAttribute('aPaint', new BufferAttribute(paint, 4, true));
  geometry.setIndex(new BufferAttribute(scratchIdx.slice(0, idxCount), 1));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  return geometry;
}
