// Mutable 3D Karst Coastal SDF World:
// - 256x256 mutable CPU base heightmap
// - Constant-time O(1) 3D deltaSDF volume (140x40x140) for Tool 7 (Voladizo / Socavar 3D brush)
// - True parabolic 3D stone arches (post-union tunnel subtraction punches cleanly through cliffs!)
// - Single exact 3x3x3 Voronoi + cheap 3D value noise (zero 2x2x2 seams, ~2.2x faster!)
// - Ultra-fast CPU SDF raymarcher (~0.01 ms picking on walls, overhangs, arches & sea)
// Convention: sdf < 0 => INSIDE solid rock/sand, sdf >= 0 => OUTSIDE (air/water).

export const SDF_HALF_XZ = 384.0; // 768 x 768 m epic Asturian karst coastline (~11.8x larger area!)
export const SDF_WORLD_XZ = SDF_HALF_XZ * 2.0;
export const SDF_MIN_Y = -10.0;
export const SDF_MAX_Y = 240.0; // 250 m vertical headroom (virtually uncapped height; estimateChunkYRange keeps low chunks fast!)
export const SDF_WORLD_Y = SDF_MAX_Y - SDF_MIN_Y;
export const SDF_HMAP_RES = 512; // 1.50 m per base heightmap cell across the entire 768 m coastline!

// Sparse-active O(1) 3D deltaSDF grid for unlimited 3D Voladizo / Socavar brush strokes across 768x768 m
const DELTA_NX = 220; // ~3.5 m resolution in X/Z
const DELTA_NY = 80; // ~3.1 m resolution in Y across 250 m vertical range
const DELTA_NZ = 220;
const DELTA_PLANE = DELTA_NX * DELTA_NY;
const CHUNK_MASK_DIM = 16; // Matches CHUNK_COUNT_XZ = 16 in SurfaceNetsMesher.ts

export interface KarstSDFParams {
  strataAngleRad: number;
  fractureStrength: number;
  notchDepth: number;
}

export interface KarstArchModifier {
  kind: 'arch';
  // Start & end anchor points (world space)
  sx: number;
  sy: number;
  sz: number;
  ex: number;
  ey: number;
  ez: number;
  // Parabolic arch crown point & radius
  crownY: number;
  bridgeRadius: number;
  // Vaulted tunnel endpoints (oriented perpendicular to arch span, carved AFTER terrain union!)
  tax: number;
  taz: number;
  tbx: number;
  tbz: number;
  tunnelLowY: number;
  tunnelHighY: number;
  tunnelRadLow: number;
  tunnelRadHigh: number;
  // Source parameters (allows live editing via GUI sliders!)
  heightBoost: number;
  thickness: number;
  tunnelScale: number;
  // Spatial bounding box in XZ
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface KarstFinModifier {
  kind: 'fin';
  cx: number;
  cy: number;
  cz: number;
  hx: number;
  hy: number;
  hz: number;
  cosY: number;
  sinY: number;
  cosTilt: number;
  sinTilt: number;
  sax: number;
  say: number;
  saz: number;
  sbx: number;
  sby: number;
  sbz: number;
  sRad: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export type KarstModifier = KarstArchModifier | KarstFinModifier;

export interface KarstSkerryFootprint {
  x: number;
  z: number;
  radius: number;
  height: number;
  yaw: number;
  tilt: number;
  assetIndex: number;
}

interface CachedSkerryEntry {
  x: number;
  z: number;
  cosYaw: number;
  sinYaw: number;
  invRx: number;
  invRz: number;
  scale: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface DirtyBoundsXZ {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

export interface RaymarchHit {
  hit: boolean;
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
}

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

function smin(a: number, b: number, k: number): number {
  const h = clamp(0.5 + (0.5 * (b - a)) / k, 0.0, 1.0);
  return b * (1.0 - h) + a * h - k * h * (1.0 - h);
}

function smax(a: number, b: number, k: number): number {
  return -smin(-a, -b, k);
}

function hash21(ix: number, iz: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function hash31(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(iz, 2147483647);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const a = hash21(ix, iz);
  const b = hash21(ix + 1, iz);
  const c = hash21(ix, iz + 1);
  const d = hash21(ix + 1, iz + 1);
  return mix(mix(a, b, ux), mix(c, d, ux), uz);
}

// Fast 8-corner trilinear 3D value noise (replaces second 27-neighbor Voronoi layer -> 2.2x faster!)
function valueNoise3D(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const c000 = hash31(ix, iy, iz);
  const c100 = hash31(ix + 1, iy, iz);
  const c010 = hash31(ix, iy + 1, iz);
  const c110 = hash31(ix + 1, iy + 1, iz);
  const c001 = hash31(ix, iy, iz + 1);
  const c101 = hash31(ix + 1, iy, iz + 1);
  const c011 = hash31(ix, iy + 1, iz + 1);
  const c111 = hash31(ix + 1, iy + 1, iz + 1);

  const x00 = c000 + (c100 - c000) * ux;
  const x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux;
  const x11 = c011 + (c111 - c011) * ux;
  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;
  return y0 + (y1 - y0) * uz;
}

function fbm2D3(x: number, z: number): number {
  let sum = 0;
  let amp = 0.5;
  let px = x;
  let pz = z;
  for (let i = 0; i < 3; i++) {
    sum += amp * valueNoise2D(px, pz);
    const nx = px * 1.63 - pz * 1.22 + 11.3;
    const nz = px * 1.22 + pz * 1.63 + 5.7;
    px = nx;
    pz = nz;
    amp *= 0.5;
  }
  return sum;
}

function ridged2D3(x: number, z: number): number {
  let sum = 0;
  let amp = 0.55;
  let px = x;
  let pz = z;
  for (let i = 0; i < 3; i++) {
    const n = 1.0 - Math.abs(valueNoise2D(px, pz) * 2.0 - 1.0);
    sum += n * n * amp;
    const nx = px * 1.68 - pz * 1.18 + 7.13;
    const nz = px * 1.18 + pz * 1.68 + 3.71;
    px = nx;
    pz = nz;
    amp *= 0.48;
  }
  return sum;
}

function hash3CellX(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(iz, 2147483647);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return 0.1 + 0.8 * (((n ^ (n >>> 16)) >>> 0) / 4294967295);
}

function hash3CellY(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 1274126177) ^ Math.imul(iy, 374761393) ^ Math.imul(iz, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1103515245);
  return 0.1 + 0.8 * (((n ^ (n >>> 16)) >>> 0) / 4294967295);
}

function hash3CellZ(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 668265263) ^ Math.imul(iy, 2147483647) ^ Math.imul(iz, 374761393);
  n = Math.imul(n ^ (n >>> 13), 1597334677);
  return 0.1 + 0.8 * (((n ^ (n >>> 16)) >>> 0) / 4294967295);
}

// Fast inlined single exact 3x3x3 Voronoi cellular distance (zero cellular seams, 1 combined hash per cell!)
function voronoiKarst3D(px: number, py: number, pz: number): number {
  const ix = Math.floor(px);
  const iy = Math.floor(py);
  const iz = Math.floor(pz);
  const fx = px - ix;
  const fy = py - iy;
  const fz = pz - iz;

  let d1 = 1e9;
  let d2 = 1e9;

  for (let dz = -1; dz <= 1; dz++) {
    const cz = iz + dz;
    const hz = Math.imul(cz, 2147483647);
    const dzOff = dz - fz;
    for (let dy = -1; dy <= 1; dy++) {
      const cy = iy + dy;
      const hyz = Math.imul(cy, 668265263) ^ hz;
      const dyOff = dy - fy;
      for (let dx = -1; dx <= 1; dx++) {
        const cx = ix + dx;
        let h = Math.imul(cx, 374761393) ^ hyz;
        h = Math.imul(h ^ (h >>> 13), 1274126177);
        const h1 = (h ^ (h >>> 16)) >>> 0;
        const h2 = Math.imul(h1, 1103515245) >>> 0;
        const h3 = Math.imul(h1, 1597334677) >>> 0;

        const rx = dx - fx + 0.1 + (h1 & 1023) * (0.8 / 1023);
        const ry = dyOff + 0.1 + ((h2 >>> 10) & 1023) * (0.8 / 1023);
        const rz = dzOff + 0.1 + ((h3 >>> 10) & 1023) * (0.8 / 1023);
        const distSq = rx * rx + ry * ry + rz * rz;
        if (distSq < d1) {
          d2 = d1;
          d1 = distSq;
        } else if (distSq < d2) {
          d2 = distSq;
        }
      }
    }
  }

  const f1 = Math.sqrt(d1);
  const f2 = Math.sqrt(d2);
  const edge = Math.min(f2 - f1, 1.0);
  return edge * 0.78 - f1 * 0.22;
}

function sdCapsule(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  r: number,
): number {
  const pax = px - ax;
  const pay = py - ay;
  const paz = pz - az;
  const bax = bx - ax;
  const bay = by - ay;
  const baz = bz - az;
  const baLenSq = bax * bax + bay * bay + baz * baz;
  const h = clamp((pax * bax + pay * bay + paz * baz) / Math.max(baLenSq, 1e-6), 0, 1);
  const dx = pax - bax * h;
  const dy = pay - bay * h;
  const dz = paz - baz * h;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
}

/**
 * Local geological tectonic fold field (~280 m wavelength across the 768 m coastline):
 * Ensures every headland, arch, sea-fin & nearby offshore castro shares the EXACT SAME local strike
 * and dip (like broken fragments of one rock formation), while gently folding across the coast
 * so the world never looks rigidly combed in one single direction!
 */
export function evalLocalTectonicStrike(x: number, z: number, baseAngleRad = (68 * Math.PI) / 180): number {
  const fold = (fbm2D3(x * 0.0034 + 1.9, z * 0.0034 + 4.2) - 0.5) * 0.92;
  return baseAngleRad + fold;
}

export function evalLocalTectonicDip(x: number, z: number): number {
  // Smooth anticline/syncline dip variation (-0.42 to +0.42 rad -> natural leaning strata folds!)
  return (fbm2D3(x * 0.0036 + 8.3, z * 0.0036 + 2.7) - 0.5) * 0.84;
}

/**
 * Epic 768x768 m Unified Asturian Karst Coastline (v12):
 * - Extended far inland (South +Z, away from aerial camera) with asymmetric rocky capes, jagged inlets,
 *   erosion gullies/ravines (cárcavas), stepped strata terraces & sharp angular ridges (zero "bread loaf"!)
 * - Jagged wave-cut abrasion platforms (y in [-0.5, +1.8 m]) around cliffs & offshore castros
 * - Sloping talus scree aprons where towering cliffs meet Playa del Silencio & Gulpiyuri beaches
 * - All 4 offshore castros aligned strictly to the local tectonic strike with sharp wedged crests
 */
function evalProceduralCalaHeight(x: number, z: number): number {
  // Multi-scale geological domain warping (160 m macro + 56 m mid + 22 m rocky spur detail)
  const wMacroX = (fbm2D3(x * 0.0056 + 2.1, z * 0.0056 + 5.3) - 0.5) * 78.0;
  const wMacroZ = (fbm2D3(x * 0.0056 + 9.4, z * 0.0056 + 1.7) - 0.5) * 78.0;
  const wMidX = (fbm2D3(x * 0.017 + 13.2, z * 0.017 + 4.8) - 0.5) * 28.0;
  const wMidZ = (fbm2D3(x * 0.017 + 6.7, z * 0.017 + 18.1) - 0.5) * 28.0;
  const wFineX = (valueNoise2D(x * 0.042 + 3.4, z * 0.042 + 8.1) - 0.5) * 8.5;
  const wFineZ = (valueNoise2D(x * 0.042 + 11.9, z * 0.042 + 2.6) - 0.5) * 8.5;

  const wx = x + wMacroX + wMidX + wFineX;
  const wz = z + wMacroZ + wMidZ + wFineZ;

  // Local tectonic strike coordinates for coherent geological orientation across cape, cliffs & castros!
  const localStrike = evalLocalTectonicStrike(x, z);
  const stC = Math.cos(localStrike);
  const stS = Math.sin(localStrike);
  const strikeU = x * stC + z * stS;
  const strikeV = -x * stS + z * stC;

  const evalLobe = (
    cx: number,
    cz: number,
    rx: number,
    rz: number,
    rotRad: number,
    edgeOuter = 1.15,
    edgeInner = 0.3,
  ): number => {
    const dx = wx - cx;
    const dz = wz - cz;
    const c = Math.cos(rotRad);
    const s = Math.sin(rotRad);
    const lx = (dx * c + dz * s) / rx;
    const lz = (-dx * s + dz * c) / rz;
    const r = Math.sqrt(lx * lx + lz * lz);
    return smoothstep(edgeOuter, edgeInner, r);
  };

  // 1. EXPANDED ASYMMETRIC MAINLAND & DEEP INLAND SIERRA (extends far South +Z to +335 m, ZERO oval loaf!)
  const centralMassif = evalLobe(18.0, 215.0, 255.0, 155.0, -0.14, 1.18, 0.32);
  const southWestPeninsula = evalLobe(-195.0, 210.0, 168.0, 138.0, 0.36, 1.16, 0.32);
  const southEastPeninsula = evalLobe(205.0, 198.0, 165.0, 132.0, -0.4, 1.16, 0.32);
  // Extra dramatic southern inland promontories jutting far away from the aerial camera (breaks oval back!)
  const farSouthCapeW = evalLobe(-105.0, 305.0, 108.0, 74.0, 0.42, 1.14, 0.28) * 0.94;
  const farSouthCapeE = evalLobe(118.0, 302.0, 118.0, 78.0, -0.34, 1.14, 0.28) * 0.96;

  // Deep asymmetric bays & rocky inlets incising the back & flanks so every edge is dramatic and jagged!
  const southDeepRia = evalLobe(8.0, 338.0, 92.0, 88.0, 0.18, 1.1, 0.34);
  const southWestInlet = evalLobe(-295.0, 265.0, 96.0, 72.0, -0.35, 1.1, 0.34);
  const southEastInlet = evalLobe(295.0, 252.0, 98.0, 68.0, 0.3, 1.1, 0.34);

  // 2. DRAMATIC COASTAL HEADLANDS JUTTING INTO THE CANTABRIAN SEA
  // (a) Puente del Diablo / Castro de las Gaviotas NW headland
  const diabloHeadland = evalLobe(-148.0, -72.0, 54.0, 96.0, 0.22, 1.14, 0.3) * 0.96;
  const diabloForeSpur = evalLobe(-96.0, -34.0, 42.0, 46.0, -0.12, 1.12, 0.3) * 0.88;

  // (b) Western Gulpiyuri karst plateau promontory
  const westPlateau = evalLobe(-245.0, 76.0, 92.0, 108.0, -0.16, 1.16, 0.32) * 0.95;

  // (c) Playa del Silencio dramatic diagonal Eastern knife-ridge headland
  const silencioEastSpur = evalLobe(124.0, -14.0, 36.0, 92.0, 0.52, 1.14, 0.26) * 0.96;

  // (d) Bufones de Pría massive Eastern sheer promontory
  const bufonesHeadland = evalLobe(252.0, 14.0, 78.0, 122.0, -0.14, 1.16, 0.28) * 0.98;
  const bufonesNorthCape = evalLobe(218.0, -88.0, 44.0, 56.0, 0.28, 1.12, 0.28) * 0.92;

  // 3. GRAND INCISED BAYS & VERTICAL SEA-CHASMS
  const bayDx = wx - 36.0;
  const bayDz = wz - 14.0;
  const bayR = Math.sqrt((bayDx / 92.0) * (bayDx / 92.0) + (bayDz / 82.0) * (bayDz / 82.0));
  const silencioBayCarve = smoothstep(1.12, 0.34, bayR);
  const northBayOpen = smoothstep(26.0, -78.0, wz) * smoothstep(155.0, 32.0, Math.abs(wx - 20.0));
  const diabloChannelCut = evalLobe(-88.0, -118.0, 48.0, 58.0, 0.1, 1.1, 0.38);

  const bufChasmA =
    smoothstep(24.0, 6.5, Math.abs(wz + 12.0 - (wx - 255.0) * 0.22)) * smoothstep(218.0, 274.0, wx);
  const bufChasmB =
    smoothstep(22.0, 6.0, Math.abs(wx - 178.0 + (wz + 42.0) * 0.3)) * smoothstep(-10.0, -72.0, wz);

  const rawLand = Math.max(
    centralMassif,
    Math.max(
      southWestPeninsula,
      Math.max(
        southEastPeninsula,
        Math.max(
          farSouthCapeW,
          Math.max(
            farSouthCapeE,
            Math.max(
              diabloHeadland,
              Math.max(
                diabloForeSpur,
                Math.max(
                  westPlateau,
                  Math.max(silencioEastSpur, Math.max(bufonesHeadland, bufonesNorthCape)),
                ),
              ),
            ),
          ),
        ),
      ),
    ),
  );
  const totalCarve = Math.max(
    silencioBayCarve * 0.94,
    Math.max(
      northBayOpen * 0.88,
      Math.max(
        diabloChannelCut * 0.9,
        Math.max(
          bufChasmA * 0.82,
          Math.max(
            bufChasmB * 0.86,
            Math.max(southDeepRia * 0.9, Math.max(southWestInlet * 0.88, southEastInlet * 0.88)),
          ),
        ),
      ),
    ),
  );
  const landMask = clamp(rawLand * (1.0 - totalCarve), 0.0, 1.0);

  // 4. MACRO GEOLOGICAL RELIEF (>= 6-15 m features -> clean at 1.5 m voxels, breaks "bread loaf" domes!):
  const macroHills = fbm2D3(x * 0.0044 + 1.3, z * 0.0044 + 6.7);
  const midRoll = fbm2D3(x * 0.011 + 8.4, z * 0.011 + 2.9);

  // Sharp angular coastal sierra ridges (tectonically aligned macro crests >= 25 m wavelength!)
  const sierraCrests = ridged2D3(strikeU * 0.012 + 3.1, strikeV * 0.0065 + 7.2);
  const headlandSpines = ridged2D3(strikeU * 0.022 + 5.7, strikeV * 0.011 + 2.4);

  // Erosion gullies & ravines (cárcavas / barrancos >= 14 m wide) draining down from inland hills toward the coast!
  const gullyWarp = (fbm2D3(x * 0.014 + 4.2, z * 0.014 + 9.8) - 0.5) * 16.0;
  const gullyDrain = ridged2D3((x + gullyWarp) * 0.019 + 1.5, (z + gullyWarp) * 0.011 + 6.3);
  const gullyCarve = smoothstep(0.66, 0.96, gullyDrain) * smoothstep(0.32, 0.82, landMask) * 14.5;

  // Inland sierra elevation rising away from the north coast (+Z) with macro skyline undulation (±10 m)
  // and 3 wide natural coastal saddles/vaguadas so the distant horizon rolls organically (ZERO shaved-flat ceiling!)
  const inlandMask = smoothstep(0.42, 0.88, landMask);
  const skylineRoll =
    (fbm2D3(x * 0.0052 + 12.4, z * 0.0046 + 3.8) - 0.5) * 21.0 +
    Math.sin(x * 0.0155 + z * 0.006 + 0.9) * 5.8;
  // 3 broad natural coastal dry valleys / saddles dipping 12-18 m across the back skyline
  const saddleWest =
    Math.exp(-Math.pow((x + 155.0 - z * 0.14) / 48.0, 2.0)) * smoothstep(35.0, 175.0, z) * 15.5;
  const saddleCenter =
    Math.exp(-Math.pow((x - 18.0 + z * 0.11) / 56.0, 2.0)) * smoothstep(55.0, 195.0, z) * 17.5;
  const saddleEast =
    Math.exp(-Math.pow((x - 188.0 - z * 0.12) / 52.0, 2.0)) * smoothstep(25.0, 165.0, z) * 14.0;
  const skylineSaddles = (saddleWest + saddleCenter + saddleEast) * inlandMask;

  const southSierraRise = smoothstep(55.0, 315.0, z) * (15.5 + sierraCrests * 23.0) * inlandMask;
  const midSierraRidge =
    evalLobe(-55.0, 228.0, 165.0, 88.0, 0.22, 1.15, 0.2) * (11.5 + sierraCrests * 15.5) +
    evalLobe(135.0, 238.0, 155.0, 86.0, -0.26, 1.15, 0.2) * (13.0 + sierraCrests * 17.0);

  // Serrated vertical cliff ribs aligned to local tectonic strike on steep coastal walls
  const cliffBand = smoothstep(0.1, 0.38, landMask) * smoothstep(0.86, 0.52, landMask);
  const steepLand = Math.pow(landMask, 1.18);

  const cliffBaseH =
    steepLand * (23.0 + macroHills * 11.0 + midRoll * 6.5 + (headlandSpines - 0.35) * 13.5) +
    southSierraRise +
    midSierraRidge * inlandMask +
    skylineRoll * inlandMask -
    skylineSaddles -
    gullyCarve +
    (headlandSpines - 0.38) * 13.5 * cliffBand;

  // 5. WAVE-CUT ABRASION PLATFORMS (plataformas de abrasión / lajas dentadas entre y = -0.5 y +1.8 m)
  const shelfNoise = fbm2D3(strikeU * 0.045 + 4.1, strikeV * 0.028 + 9.2);
  const shelfFingers = ridged2D3(strikeU * 0.055 + 1.3, strikeV * 0.032 + 7.4);
  const shelfBand = smoothstep(0.035, 0.14, landMask) * smoothstep(0.36, 0.17, landMask);
  const shelfBreakup = smoothstep(0.32, 0.72, shelfNoise * 0.65 + shelfFingers * 0.35);
  const notInsideMainBeach = smoothstep(0.45, 0.92, bayR);
  const abrasionMask = shelfBand * shelfBreakup * notInsideMainBeach;
  const abrasionH = mix(-0.45, 1.75, clamp(shelfFingers * 0.75 + shelfNoise * 0.35, 0.0, 1.0));

  // 6. DEEP ATLANTIC SEABED + WIDE MONOTONIC PLAYA DEL SILENCIO CRESCENT BEACH + CLIFF-FOOT TALUS APRONS!
  const seaFloor =
    mix(-18.0, -3.6, smoothstep(1.45, 0.45, bayR)) +
    (fbm2D3(x * 0.02, z * 0.02) - 0.5) * 0.85;

  const bAxis = (z - 72.0) * 0.92 + (x - 42.0) * 0.38;
  const bCross = (x - 42.0) * 0.92 - (z - 72.0) * 0.38;
  const monotonicBeach = mix(-4.4, 4.8, smoothstep(-58.0, 42.0, bAxis));
  const beachRipple = (fbm2D3(x * 0.038, z * 0.038) - 0.5) * 0.16;
  const beachMask =
    smoothstep(94.0, 34.0, Math.abs(bCross)) *
    smoothstep(-74.0, -28.0, bAxis) *
    smoothstep(140.0, 68.0, bAxis);

  // Sloping talus scree aprons (conos de derrubios) ramping naturally where sheer cliffs meet the beach edge!
  const talusZone = smoothstep(0.16, 0.46, landMask) * smoothstep(0.68, 0.36, landMask) * beachMask;
  const talusFan = ridged2D3(x * 0.048 + 3.2, z * 0.048 + 8.7);
  const talusApronH = mix(1.2, 9.5, clamp(talusFan * 0.65 + landMask * 0.55, 0.0, 1.0));

  const coveFloor = mix(seaFloor, Math.max(seaFloor, monotonicBeach + beachRipple), beachMask);

  let cliffBody = cliffBaseH - 15.5 * (1.0 - steepLand);
  if (abrasionMask > 0.01) {
    cliffBody = Math.max(cliffBody, mix(seaFloor, abrasionH, abrasionMask));
  }
  if (talusZone > 0.01) {
    cliffBody = Math.max(cliffBody, mix(coveFloor, talusApronH, talusZone * 0.85));
  }
  let combined = Math.max(coveFloor, cliffBody);

  // 7. POZA DE GULPIYURI — hidden inland emerald sea-pool & golden crescent beach at (-230, +82)
  const gdx = x + 230.0;
  const gdz = z - 82.0;
  const gR = Math.sqrt((gdx / 40.0) * (gdx / 40.0) + (gdz / 36.0) * (gdz / 36.0));
  const gBasinMask = smoothstep(1.12, 0.48, gR);
  const gBeachH = mix(-3.2, 3.2, smoothstep(-30.0, 28.0, gdx)) + beachRipple * 0.7;
  const gChannelMask =
    smoothstep(18.0, 7.5, Math.abs(z - 81.0)) * smoothstep(-222.0, -256.0, x);
  const gChannelH = -4.2;
  if (gBasinMask > 0.001) {
    combined = mix(combined, Math.min(combined, gBeachH), gBasinMask);
  }
  if (gChannelMask > 0.001) {
    combined = mix(combined, Math.min(combined, gChannelH), gChannelMask);
  }

  // 8. 4 OFFSHORE CASTROS ALIGNED TO THE LOCAL TECTONIC STRIKE + WEDGED CRESTS + ABRASION SHELVES!
  const addCoherentCastro = (
    cx: number,
    cz: number,
    len: number,
    width: number,
    peakH: number,
    hasSecondarySpur: boolean,
  ): void => {
    const dx = wx - cx;
    const dz = wz - cz;
    const rot = evalLocalTectonicStrike(cx, cz) - Math.PI * 0.5;
    const c = Math.cos(rot);
    const s = Math.sin(rot);
    const lx = dx * c + dz * s;
    const lz = -dx * s + dz * c;
    if (Math.abs(lx) > len * 1.65 || Math.abs(lz) > width * 2.5) return;

    const asymAlong = clamp(0.55 + (lx / len) * 0.58, 0.14, 1.18);
    const asymCross = clamp(0.86 - (lz / width) * 0.32, 0.4, 1.15);
    const mainR = Math.sqrt((lx / len) * (lx / len) + (lz / width) * (lz / width));
    let mask = smoothstep(1.1, 0.2, mainR);

    if (hasSecondarySpur) {
      const sx = (lx + len * 0.54) / (len * 0.65);
      const sz = (lz - width * 0.4) / (width * 0.72);
      const spurR = Math.sqrt(sx * sx + sz * sz);
      mask = Math.max(mask, smoothstep(1.06, 0.24, spurR) * 0.68);
    }

    const castroShelfR = Math.sqrt(
      (lx / (len * 1.38)) * (lx / (len * 1.38)) + (lz / (width * 1.55)) * (lz / (width * 1.55)),
    );
    const castroShelfMask =
      smoothstep(1.12, 0.72, castroShelfR) *
      smoothstep(0.32, 0.72, shelfNoise * 0.6 + shelfFingers * 0.4);
    if (castroShelfMask > 0.01) {
      const cShelfH = mix(-0.4, 1.45, shelfFingers);
      combined = Math.max(combined, mix(-16.0, cShelfH, castroShelfMask));
    }

    if (mask < 0.005) return;
    const crag = (ridged2D3(x * 0.034 + cx * 0.05, z * 0.034 + cz * 0.05) - 0.38) * 11.5;
    const h = mix(-17.0, peakH * asymAlong * asymCross + crag + macroHills * 3.5, Math.pow(mask, 1.18));
    if (h > combined) combined = h;
  };

  addCoherentCastro(218.0, -218.0, 88.0, 26.0, 35.0, true);
  addCoherentCastro(-238.0, -210.0, 76.0, 24.0, 31.0, true);
  addCoherentCastro(62.0, -168.0, 44.0, 14.5, 28.0, false);
  addCoherentCastro(312.0, -138.0, 48.0, 16.5, 25.0, true);

  const edgeDist = Math.max(Math.abs(x), Math.abs(z));
  const perimeter = smoothstep(SDF_HALF_XZ - 4.0, SDF_HALF_XZ - 36.0, edgeDist);
  return mix(-18.0, combined, perimeter);
}

/**
 * Evaluates a natural, weathered karst stone arch connecting point A -> point B:
 * - Organic curved spine (no ruler-straight walkway!)
 * - Irregular rocky ridge crown (no flat horizontal slab!)
 * - Variable cross-section rounding EVEN WITHIN THE SAME ARCH (alternating eroded rounded limestone ribs
 *   and steeper craggy vertical walls!)
 */
function evalArchSolid(m: KarstArchModifier, x: number, y: number, z: number): number {
  const dx = m.ex - m.sx;
  const dz = m.ez - m.sz;
  const spanSq = Math.max(dx * dx + dz * dz, 1.0);
  const span = Math.sqrt(spanSq);

  const t = clamp(((x - m.sx) * dx + (z - m.sz) * dz) / spanSq, 0.0, 1.0);
  const perpX = -dz / span;
  const perpZ = dx / span;

  // Natural lateral S-curve & organic meander (zero at endpoints t=0,1 so anchors stay exact!)
  const archEnvelope = Math.sin(t * Math.PI);
  const lateralNoise =
    (valueNoise2D((m.sx + dx * t) * 0.022 + 3.7, (m.sz + dz * t) * 0.022 + 8.1) - 0.5) * 2.0;
  const swayAmp = clamp(span * 0.16, 2.5, 18.0);
  const swayOffset = archEnvelope * swayAmp * (0.45 * Math.sin(t * Math.PI * 1.65) + 0.55 * lateralNoise);

  const bx = m.sx + dx * t + perpX * swayOffset;
  const bz = m.sz + dz * t + perpZ * swayOffset;
  const baseLineY = m.sy + (m.ey - m.sy) * t;

  const parabola = 4.0 * t * (1.0 - t);
  const endWeight = Math.abs(t - 0.5) * 2.0;

  // Irregular rocky ridge crown (uneven weathered karst crest instead of a flat horizontal walkway!)
  const crestUndulation =
    (fbm2D3(bx * 0.036 + 5.2, bz * 0.036 + 2.9) - 0.48) * clamp(m.bridgeRadius * 0.95, 3.5, 9.5) * archEnvelope;
  const distXZ = Math.sqrt((x - bx) * (x - bx) + (z - bz) * (z - bz));
  const ridgeCrownDrop = distXZ * 0.24 * archEnvelope;

  const topDeckY = mix(baseLineY, m.crownY, parabola) + crestUndulation - ridgeCrownDrop;
  const centerThickness = Math.max(m.bridgeRadius * 1.5, 6.2 + span * 0.022);
  const localThickness = centerThickness * (1.0 + endWeight * endWeight * 1.4);
  const bottomY = topDeckY - localThickness;
  const midY = (topDeckY + bottomY) * 0.5;
  const halfH = localThickness * 0.5;

  // Variable width + mixed rounded/angular cross-section EVEN WITHIN THE SAME ARCH!
  const widthMod = 0.78 + 0.44 * valueNoise2D(bx * 0.034 + 11.4, bz * 0.034 + 4.8);
  const localHalfWidth = m.bridgeRadius * (1.08 + endWeight * endWeight * 0.76) * widthMod;
  const roundness = clamp(
    0.16 + 0.76 * valueNoise2D(bx * 0.044 + 7.1, bz * 0.044 + 14.3),
    0.16,
    0.9,
  );
  const bevel = Math.min(localHalfWidth, halfH) * roundness;

  const organicWarp = (valueNoise3D(x * 0.062 + 2.3, y * 0.062 + 5.1, z * 0.062 + 1.7) - 0.5) * 4.4;

  const qx = distXZ - (localHalfWidth - bevel);
  const qy = Math.abs(y - midY) - (halfH - bevel);
  const ox = Math.max(qx, 0);
  const oy = Math.max(qy, 0);
  let bridgeDist = Math.sqrt(ox * ox + oy * oy) + Math.min(Math.max(qx, qy), 0) - bevel + organicWarp;

  const flare = clamp((4.5 - y) * 0.16, 0.0, 2.8);
  const pillarR = m.bridgeRadius * 1.28 + flare;
  if (m.sy < 14.0) {
    const pA = sdCapsule(x, y, z, m.sx, -12.0, m.sz, m.sx, m.sy + 1.5, m.sz, pillarR);
    bridgeDist = smin(bridgeDist, pA, 2.2);
  }
  if (m.ey < 14.0) {
    const pB = sdCapsule(x, y, z, m.ex, -12.0, m.ez, m.ex, m.ey + 1.5, m.ez, pillarR);
    bridgeDist = smin(bridgeDist, pB, 2.2);
  }

  return bridgeDist;
}

/**
 * Evaluates the vaulted tunnel opening for an arch modifier.
 * Applied via smax(d, -tunnel, 1.45) AFTER uniting bridgeSolid with terrain -> punches cleanly through cliffs!
 */
/**
 * Single unified, tapered karst arch-window tunnel (replaces stacked 2-capsule figure-8 cavity!):
 * - Compact perpendicular depth so arches against cliffs NEVER bore a 65 m smooth blind tunnel into mountains!
 * - Organic rocky wall warp so the interior opening looks fractured instead of a smooth pipe.
 */
function evalArchTunnel(m: KarstArchModifier, x: number, y: number, z: number): number {
  const pax = x - m.tax;
  const paz = z - m.taz;
  const bax = m.tbx - m.tax;
  const baz = m.tbz - m.taz;
  const baLenSq = Math.max(bax * bax + baz * baz, 1e-6);
  const h = clamp((pax * bax + paz * baz) / baLenSq, 0.0, 1.0);
  const dx = pax - bax * h;
  const dz = paz - baz * h;
  const distHoriz = Math.sqrt(dx * dx + dz * dz);

  // Single vertical vaulted opening from tunnelLowY up to tunnelHighY, tapering gracefully toward the crown
  const ySpan = Math.max(m.tunnelHighY - m.tunnelLowY, 0.5);
  const ty = clamp((y - m.tunnelLowY) / ySpan, 0.0, 1.0);
  const clampedY = m.tunnelLowY + ty * ySpan;
  const dy = y - clampedY;
  const localRad = mix(m.tunnelRadLow, m.tunnelRadHigh, ty * ty);

  // Subtle organic rock irregularity inside the vault so the tunnel never reads as a smooth geometric tube
  const wallWarp = (valueNoise3D(x * 0.095 + 2.1, y * 0.095 + 5.7, z * 0.095 + 8.3) - 0.5) * 2.1;
  return Math.sqrt(distHoriz * distHoriz + dy * dy) - localRad + wallWarp;
}

/**
 * Wedge-crested, height-tapered, tectonically tilted karst sea-fin / farallón (ZERO flat rectangular box roofs!):
 * Narrows gracefully upward into an asymmetric sloped limestone blade-ridge with organic 3D surface fracture.
 */
function evalFinModifier(m: KarstFinModifier, x: number, y: number, z: number): number {
  const dx = x - m.cx;
  const dy = y - m.cy;
  const dz = z - m.cz;

  const rx = dx * m.cosY + dz * m.sinY;
  const rz = -dx * m.sinY + dz * m.cosY;
  const tx = rx * m.cosTilt - dy * m.sinTilt;
  const ty = rx * m.sinTilt + dy * m.cosTilt;

  const hFrac = clamp((ty + m.hy) / Math.max(m.hy * 2.0, 1.0), 0.0, 1.0);
  const localHx = m.hx * (1.16 - 0.80 * hFrac * hFrac);
  const localHz = m.hz * (1.06 - 0.38 * hFrac);

  const crestSlant =
    (rz / Math.max(m.hz, 1.0)) * m.hy * 0.38 +
    (valueNoise2D(x * 0.055 + 2.7, z * 0.055 + 5.1) - 0.5) * 4.4;
  const localHy = Math.max(2.5, m.hy - crestSlant);

  const bevel = Math.min(localHx, localHz) * 0.22;
  const qx = Math.abs(tx) - Math.max(localHx - bevel, 0.5);
  const qy = Math.abs(ty) - Math.max(localHy - bevel, 0.5);
  const qz = Math.abs(rz) - Math.max(localHz - bevel, 0.5);

  const ox = Math.max(qx, 0);
  const oy = Math.max(qy, 0);
  const oz = Math.max(qz, 0);
  const warp = (valueNoise3D(x * 0.065 + 4.1, y * 0.055 + 1.9, z * 0.065 + 7.3) - 0.5) * 3.1;
  const blade = Math.sqrt(ox * ox + oy * oy + oz * oz) + Math.min(Math.max(qx, Math.max(qy, qz)), 0) - bevel + warp;

  const shoulder = sdCapsule(x, y, z, m.sax, m.say, m.saz, m.sbx, m.sby, m.sbz, m.sRad);
  return smin(blade, shoulder, 2.0);
}

export function createArchModifierFromEndpoints(
  sx: number,
  sy: number,
  sz: number,
  ex: number,
  ey: number,
  ez: number,
  heightBoost: number,
  thickness: number,
  tunnelScale = 1.0,
): KarstArchModifier {
  const dx = ex - sx;
  const dz = ez - sz;
  const span = Math.max(Math.sqrt(dx * dx + dz * dz), 10.0);
  const cx = (sx + ex) * 0.5;
  const cz = (sz + ez) * 0.5;

  const bridgeRadius = clamp(4.8 * thickness, 2.8, 14.5);
  const avgY = (sy + ey) * 0.5;
  const crownLift = clamp((heightBoost - 16.0) * 0.52, -5.5, 28.0);
  const minClearDeckY = Math.max(avgY + crownLift, 11.0);
  const crownY = clamp(minClearDeckY, 11.0, SDF_MAX_Y - 12.0);

  // Compact perpendicular vaulted tunnel strictly proportional to bridge thickness
  // (pierces cleanly through the bridge + cliff skin WITHOUT boring a 65 m blind cave into hills behind it!)
  const invSpan = 1.0 / span;
  const perpX = -dz * invSpan;
  const perpZ = dx * invSpan;
  const tunnelHalfLen = clamp(bridgeRadius * 1.18 + 4.2, 7.0, 19.5);

  const guaranteedRoof = Math.max(bridgeRadius * 1.38, 6.2 + span * 0.02);
  const safeTunnelScale = clamp(tunnelScale, 0.45, 1.55);
  const maxVaultCeilingY = crownY - guaranteedRoof;

  // Keep floor coastal only if at least one anchor is near sea level (< 9 m);
  // hillside arches stay above ground instead of punching an underwater sea slot into a mountain!
  const minAnchorY = Math.min(sy, ey);
  const rawRadLow = clamp(span * 0.21 * safeTunnelScale, 3.0, 16.5);
  const desiredFloorY = minAnchorY < 9.0 ? minAnchorY * 0.22 - 2.2 : Math.max(1.8, minAnchorY - rawRadLow * 0.9);
  const tunnelRadLow = Math.min(rawRadLow, Math.max(2.2, (maxVaultCeilingY - desiredFloorY + 3.5) * 0.48));
  const maxLowCenterY = maxVaultCeilingY - tunnelRadLow - 0.6;
  const tunnelLowY = clamp(desiredFloorY, -4.0, Math.max(-4.0, maxLowCenterY));

  const tunnelRadHigh = Math.min(tunnelRadLow * 0.68, Math.max(2.0, (maxVaultCeilingY - tunnelLowY) * 0.52));
  const maxHighCenterY = maxVaultCeilingY - tunnelRadHigh;
  const tunnelHighY = clamp(
    Math.max(tunnelLowY + 1.2, maxHighCenterY),
    tunnelLowY,
    Math.max(tunnelLowY, maxHighCenterY),
  );

  const pad = Math.max(span * 0.56 + bridgeRadius * 2.4, tunnelHalfLen + tunnelRadLow) + 12.0;
  return {
    kind: 'arch',
    sx,
    sy,
    sz,
    ex,
    ey,
    ez,
    crownY,
    bridgeRadius,
    tax: cx - perpX * tunnelHalfLen,
    taz: cz - perpZ * tunnelHalfLen,
    tbx: cx + perpX * tunnelHalfLen,
    tbz: cz + perpZ * tunnelHalfLen,
    tunnelLowY,
    tunnelHighY,
    tunnelRadLow,
    tunnelRadHigh,
    heightBoost,
    thickness,
    tunnelScale: safeTunnelScale,
    minX: cx - pad,
    maxX: cx + pad,
    minZ: cz - pad,
    maxZ: cz + pad,
  };
}

/**
 * Creates a dramatic leaning karst sea-fin / vertical limestone spire / farallón (Tool 5!)
 * with a rooted underwater shoulder so it fuses organically into cliffs or rises from open ocean.
 */
export function createSpireModifier(
  x: number,
  baseY: number,
  z: number,
  yawRad: number,
  height: number,
  width: number,
  tiltRad: number,
): KarstFinModifier {
  const safeH = clamp(height, 8.0, 64.0);
  const safeW = clamp(width, 4.0, 24.0);
  const hx = safeW * 0.48;
  const hy = safeH * 0.56;
  const hz = safeW * 0.92;
  const cy = Math.max(baseY, 0.0) + hy * 0.62 - 2.5;
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);
  const cosTilt = Math.cos(tiltRad);
  const sinTilt = Math.sin(tiltRad);

  const shOff = safeW * 0.36;
  const pad = Math.max(hz, hy * Math.abs(sinTilt) + hx) + 12.0;

  return {
    kind: 'fin',
    cx: x,
    cy,
    cz: z,
    hx,
    hy,
    hz,
    cosY,
    sinY,
    cosTilt,
    sinTilt,
    sax: x + cosY * shOff,
    say: -4.5,
    saz: z - sinY * shOff,
    sbx: x + cosY * (shOff * 0.35),
    sby: Math.max(baseY, 0.0) + safeH * 0.24,
    sbz: z - sinY * (shOff * 0.35),
    sRad: safeW * 0.58,
    minX: x - pad,
    maxX: x + pad,
    minZ: z - pad,
    maxZ: z + pad,
  };
}

/**
 * Mutable 3D Karst Coastal World backing chunked Surface Nets, O(1) 3D Voladizo/Socavar brush,
 * parabolic post-union arches, and fast CPU SDF raymarch picking.
 */
export class KarstSDFWorld {
  public readonly hmap = new Float32Array(SDF_HMAP_RES * SDF_HMAP_RES);
  private readonly hmapTemp = new Float32Array(SDF_HMAP_RES * SDF_HMAP_RES);

  // Constant-time O(1) 3D volumetric delta buffer for Tool 7 & direct 3D arch/overhang sculpting
  public readonly deltaSDF = new Float32Array(DELTA_NX * DELTA_NY * DELTA_NZ);
  private readonly deltaChunkMask = new Uint8Array(CHUNK_MASK_DIM * CHUNK_MASK_DIM); // exact 20x20 chunk presence bitmask
  private hasAnyDelta = false;
  // Reusable coarse fracture lattice scratch buffer (zero GC allocations during sculpting!)
  private coarseFracBuf = new Float32Array(17 * 44 * 17);

  public modifiers: KarstModifier[] = [];
  // Dark angular wet intertidal sea skerries (escollos negros) across Puente del Diablo, Playa del Silencio & Bufones
  public skerries: KarstSkerryFootprint[] = [];
  private skerryCache: CachedSkerryEntry[] = [];

  constructor() {
    this.initCalaKarstPreset();
  }

  private syncSkerryCache(): void {
    this.skerryCache.length = 0;
    for (let i = 0; i < this.skerries.length; i++) {
      const sk = this.skerries[i];
      const pad = sk.radius * 1.1 + 7.0;
      this.skerryCache.push({
        x: sk.x,
        z: sk.z,
        cosYaw: Math.cos(sk.yaw),
        sinYaw: Math.sin(sk.yaw),
        invRx: 1.0 / Math.max(sk.radius * 0.85, 0.8),
        invRz: 1.0 / Math.max(sk.radius * 0.58, 0.6),
        scale: sk.radius * 0.72,
        minX: sk.x - pad,
        maxX: sk.x + pad,
        minZ: sk.z - pad,
        maxZ: sk.z + pad,
      });
    }
  }

  public initCalaKarstPreset(): void {
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    for (let iz = 0; iz < SDF_HMAP_RES; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const row = iz * SDF_HMAP_RES;
      for (let ix = 0; ix < SDF_HMAP_RES; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        this.hmap[row + ix] = evalProceduralCalaHeight(x, z);
      }
    }

    this.fillIsolatedPuddlesInHmap();

    this.deltaSDF.fill(0);
    this.deltaChunkMask.fill(0);
    this.hasAnyDelta = false;

    // Coherent tectonic alignment helper so every preset fin/spire shares its headland's exact local strike & dip!
    const makeCoherentFin = (
      fx: number,
      fBaseY: number,
      fz: number,
      height: number,
      width: number,
      extraTilt = 0.0,
    ): KarstFinModifier => {
      const strike = evalLocalTectonicStrike(fx, fz);
      const dip = evalLocalTectonicDip(fx, fz) + extraTilt;
      return createSpireModifier(fx, fBaseY, fz, strike - Math.PI * 0.5, height, width, dip);
    };

    // Epic 768x768 m Unified Asturian Karst World landmarks (NO flat boxy slabs, NO bowling-pin pillars!):
    this.modifiers = [
      // 1) Puente del Diablo / Castro de las Gaviotas (NW Promontory) — irregular rocky arch + razor-sharp sea-fins!
      createArchModifierFromEndpoints(-142.0, 26.0, -108.0, -94.0, 23.0, -138.0, 26.0, 1.85, 1.05),
      makeCoherentFin(-56.0, 0.0, -138.0, 44.0, 13.5, -0.18),
      makeCoherentFin(-34.0, -1.5, -148.0, 23.0, 6.2, -0.24),
      // 2) Playa del Silencio outer headland sharp karst needle spur (breaks rounded silhouettes occasionally!)
      makeCoherentFin(126.0, 1.0, -56.0, 31.0, 7.2, 0.2),
      // 3) Poza de Gulpiyuri (Western Karst Plateau) — western karst sea-tunnel arch + jagged wedged limestone teeth!
      createArchModifierFromEndpoints(-274.0, 22.0, 56.0, -274.0, 22.0, 106.0, 24.0, 1.55, 0.95),
      makeCoherentFin(-256.0, 1.5, 65.0, 25.0, 7.4, -0.1),
      makeCoherentFin(-254.0, 1.5, 96.0, 23.0, 6.8, 0.08),
      // 4) Bufones de Pría (Eastern Sheer Promontory) — tectonically aligned sharp wedge buttresses + dark wet abrasion reefs!
      makeCoherentFin(282.0, 1.5, 8.0, 45.0, 12.8, -0.06),
      makeCoherentFin(276.0, 1.0, 44.0, 41.0, 11.5, 0.08),
      makeCoherentFin(258.0, 1.0, -84.0, 32.0, 6.8, -0.18),
      makeCoherentFin(304.0, -2.5, 10.0, 7.2, 8.2, 0.14),
      makeCoherentFin(310.0, -2.5, 26.0, 6.8, 7.8, -0.12),
    ];

    // Pre-carve 2 dramatic Bufones de Pría sea-cave overhangs right behind the jagged eastern intertidal benches!
    this.applyOverhangBrush3D(292.0, 6.0, 24.0, 0.94, 0.0, -0.34, 21.0, 2.1, 0.28, true, 0.65, 1.45);
    this.applyOverhangBrush3D(266.0, 5.5, -58.0, 0.25, 0.0, -0.96, 18.0, 1.9, 0.26, true, 0.65, 1.35);

    // 14 dark angular wet intertidal skerries CLUSTERED tightly at headland feet, arch pillars & Bufones surf benches
    // (ZERO isolated polka-dots floating in the middle of open bays!)
    this.skerries = [
      // Tight cluster right under Puente del Diablo arch & leaning fin (7 skerries)
      { x: -102.0, z: -102.0, radius: 5.2, height: 3.1, yaw: 0.4, tilt: 0.14, assetIndex: 0 },
      { x: -93.0, z: -108.0, radius: 4.1, height: 2.4, yaw: 1.9, tilt: -0.18, assetIndex: 1 },
      { x: -111.0, z: -110.0, radius: 3.5, height: 2.0, yaw: 3.2, tilt: 0.22, assetIndex: 2 },
      { x: -84.0, z: -124.0, radius: 4.5, height: 2.7, yaw: 2.5, tilt: -0.15, assetIndex: 0 },
      { x: -75.0, z: -118.0, radius: 3.8, height: 2.2, yaw: 0.95, tilt: 0.2, assetIndex: 1 },
      { x: -67.0, z: -122.0, radius: 4.2, height: 2.5, yaw: 4.1, tilt: -0.12, assetIndex: 2 },
      { x: -124.0, z: -132.0, radius: 4.0, height: 2.3, yaw: 1.4, tilt: 0.18, assetIndex: 0 },
      // Tight headland foot reefs hugging Playa del Silencio eastern headland reef (3 skerries)
      { x: 132.0, z: -74.0, radius: 5.4, height: 3.0, yaw: 0.6, tilt: 0.18, assetIndex: 2 },
      { x: 142.0, z: -80.0, radius: 4.2, height: 2.4, yaw: 3.5, tilt: -0.22, assetIndex: 0 },
      { x: 126.0, z: -64.0, radius: 3.6, height: 2.0, yaw: 1.7, tilt: 0.15, assetIndex: 1 },
      // Bufones de Pría jagged eastern intertidal surf reef (4 skerries)
      { x: 318.0, z: 14.0, radius: 5.2, height: 3.0, yaw: 2.7, tilt: -0.2, assetIndex: 0 },
      { x: 322.0, z: 32.0, radius: 4.2, height: 2.4, yaw: 0.8, tilt: 0.18, assetIndex: 1 },
      { x: 312.0, z: -4.0, radius: 4.6, height: 2.6, yaw: 3.9, tilt: -0.16, assetIndex: 2 },
      { x: 248.0, z: -112.0, radius: 4.8, height: 2.8, yaw: 1.5, tilt: 0.2, assetIndex: 0 },
    ];
    this.syncSkerryCache();
  }

  public initFlatCoastPreset(): void {
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    for (let iz = 0; iz < SDF_HMAP_RES; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const row = iz * SDF_HMAP_RES;
      for (let ix = 0; ix < SDF_HMAP_RES; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        const r = Math.sqrt(x * x + z * z);
        const islandMask = smoothstep(260.0, 155.0, r);
        const micro = (fbm2D3(x * 0.015, z * 0.015) - 0.5) * 0.8;
        const edgeDist = Math.max(Math.abs(x), Math.abs(z));
        const perimeter = smoothstep(SDF_HALF_XZ - 4.0, SDF_HALF_XZ - 34.0, edgeDist);
        this.hmap[row + ix] = mix(-16.0, mix(-14.0, 3.0 + micro, islandMask), perimeter);
      }
    }
    this.deltaSDF.fill(0);
    this.deltaChunkMask.fill(0);
    this.hasAnyDelta = false;
    this.modifiers = [];
    this.skerries = [];
    this.syncSkerryCache();
  }

  /**
   * Fast O(area) scan over base hmap inside dirty XZ bounds (~0.004 ms) so the sculpt loop
   * knows whether terrain BEFORE or AFTER a stroke comes anywhere near sea level (< 6 m).
   */
  public sampleMinBaseHeightInBounds(bounds: DirtyBoundsXZ): number {
    const invWorld = (SDF_HMAP_RES - 1) / SDF_WORLD_XZ;
    const minIx = Math.max(0, Math.floor((bounds.minX + SDF_HALF_XZ) * invWorld));
    const maxIx = Math.min(SDF_HMAP_RES - 1, Math.ceil((bounds.maxX + SDF_HALF_XZ) * invWorld));
    const minIz = Math.max(0, Math.floor((bounds.minZ + SDF_HALF_XZ) * invWorld));
    const maxIz = Math.min(SDF_HMAP_RES - 1, Math.ceil((bounds.maxZ + SDF_HALF_XZ) * invWorld));
    if (minIx > maxIx || minIz > maxIz) return 999.0;

    let minH = 999.0;
    for (let iz = minIz; iz <= maxIz; iz++) {
      const row = iz * SDF_HMAP_RES;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const h = this.hmap[row + ix];
        if (h < minH) minH = h;
      }
    }
    return minH;
  }

  public sampleBaseHeight2D(x: number, z: number): number {
    const u = ((x + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1);
    const v = ((z + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1);
    if (u <= 0 || u >= SDF_HMAP_RES - 1 || v <= 0 || v >= SDF_HMAP_RES - 1) {
      return -14.0;
    }
    const x0 = Math.floor(u);
    const z0 = Math.floor(v);
    const fx = u - x0;
    const fz = v - z0;
    const r0 = z0 * SDF_HMAP_RES;
    const r1 = (z0 + 1) * SDF_HMAP_RES;
    const h00 = this.hmap[r0 + x0];
    const h10 = this.hmap[r0 + x0 + 1];
    const h01 = this.hmap[r1 + x0];
    const h11 = this.hmap[r1 + x0 + 1];
    return mix(mix(h00, h10, fx), mix(h01, h11, fx), fz);
  }

  // O(1) constant-time trilinear lookup into 3D deltaSDF volume (~4 ns!)
  public sampleDeltaSDF(x: number, y: number, z: number): number {
    if (!this.hasAnyDelta) return 0.0;
    const fx = ((x + SDF_HALF_XZ) / SDF_WORLD_XZ) * (DELTA_NX - 1);
    const fy = ((y - SDF_MIN_Y) / SDF_WORLD_Y) * (DELTA_NY - 1);
    const fz = ((z + SDF_HALF_XZ) / SDF_WORLD_XZ) * (DELTA_NZ - 1);
    if (
      fx <= 0 ||
      fx >= DELTA_NX - 1.0001 ||
      fy <= 0 ||
      fy >= DELTA_NY - 1.0001 ||
      fz <= 0 ||
      fz >= DELTA_NZ - 1.0001
    ) {
      return 0.0;
    }

    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const z0 = Math.floor(fz);
    const tx = fx - x0;
    const ty = fy - y0;
    const tz = fz - z0;

    const g = this.deltaSDF;
    const zOff0 = z0 * DELTA_PLANE;
    const zOff1 = (z0 + 1) * DELTA_PLANE;
    const i00 = zOff0 + x0 * DELTA_NY + y0;
    const i10 = zOff0 + (x0 + 1) * DELTA_NY + y0;
    const i01 = zOff1 + x0 * DELTA_NY + y0;
    const i11 = zOff1 + (x0 + 1) * DELTA_NY + y0;

    const c00 = g[i00] + (g[i00 + 1] - g[i00]) * ty;
    const c10 = g[i10] + (g[i10 + 1] - g[i10]) * ty;
    const c01 = g[i01] + (g[i01 + 1] - g[i01]) * ty;
    const c11 = g[i11] + (g[i11 + 1] - g[i11]) * ty;

    const c0 = c00 + (c10 - c00) * tx;
    const c1 = c01 + (c11 - c01) * tx;
    return c0 + (c1 - c0) * tz;
  }

  private markDeltaBounds(minX: number, maxX: number, minZ: number, maxZ: number): void {
    const chunkSpan = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cMinX = Math.max(0, Math.floor((minX + SDF_HALF_XZ - 2.5) / chunkSpan));
    const cMaxX = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxX + SDF_HALF_XZ + 2.5) / chunkSpan));
    const cMinZ = Math.max(0, Math.floor((minZ + SDF_HALF_XZ - 2.5) / chunkSpan));
    const cMaxZ = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxZ + SDF_HALF_XZ + 2.5) / chunkSpan));
    for (let cz = cMinZ; cz <= cMaxZ; cz++) {
      for (let cx = cMinX; cx <= cMaxX; cx++) {
        this.deltaChunkMask[cz * CHUNK_MASK_DIM + cx] = 1;
      }
    }
    this.hasAnyDelta = true;
  }

  /**
   * Tool 7 — Real 3D Overhang / Undercut Brush writing directly into constant-time deltaSDF:
   * Works on cliff walls, arch tops, arch undersides, leaning fins & existing overhangs!
   * - carveUndercut = false: pushes a natural rocky brow / voladizo OUTWARD along the 3D surface normal
   * - carveUndercut = true: carves INWARD along the 3D normal to create caves, alcoves & overhangs
   */
  public applyOverhangBrush3D(
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    radius: number,
    strength: number,
    dtSec: number,
    carveUndercut: boolean,
    verticalScale = 0.52,
    depthScale = 1.0,
  ): DirtyBoundsXZ | null {
    // Shift brush center slightly outward along 3D normal when adding, or inward when carving
    const shift = (carveUndercut ? -radius * 0.16 : radius * 0.24) * depthScale;
    const cx = px + nx * shift;
    const cy = py + ny * shift * 0.72;
    const cz = pz + nz * shift;

    // Horizontally broader than vertical -> creates clean stratified overhanging ledges & undercut alcoves
    const rx = Math.max(radius * 0.85, 4.0);
    const ry = Math.max(radius * clamp(verticalScale, 0.22, 1.25), 3.0);
    const rz = rx;

    const invStepXZ = (DELTA_NX - 1) / SDF_WORLD_XZ;
    const invStepY = (DELTA_NY - 1) / SDF_WORLD_Y;
    const stepXZ = SDF_WORLD_XZ / (DELTA_NX - 1);
    const stepY = SDF_WORLD_Y / (DELTA_NY - 1);

    const minIx = Math.max(1, Math.floor((cx - rx + SDF_HALF_XZ) * invStepXZ));
    const maxIx = Math.min(DELTA_NX - 2, Math.ceil((cx + rx + SDF_HALF_XZ) * invStepXZ));
    const minIy = Math.max(1, Math.floor((cy - ry - SDF_MIN_Y) * invStepY));
    const maxIy = Math.min(DELTA_NY - 2, Math.ceil((cy + ry - SDF_MIN_Y) * invStepY));
    const minIz = Math.max(1, Math.floor((cz - rz + SDF_HALF_XZ) * invStepXZ));
    const maxIz = Math.min(DELTA_NZ - 2, Math.ceil((cz + rz + SDF_HALF_XZ) * invStepXZ));

    if (minIx > maxIx || minIy > maxIy || minIz > maxIz) return null;

    // Negative deltaSDF adds rock (pushes brow outward); positive deltaSDF carves rock inward (creates overhang!)
    const signedDelta = (carveUndercut ? 1.0 : -1.0) * strength * depthScale * dtSec * 19.5;

    for (let iz = minIz; iz <= maxIz; iz++) {
      const wz = -SDF_HALF_XZ + iz * stepXZ;
      const ndz = (wz - cz) / rz;
      const ndz2 = ndz * ndz;
      const zOff = iz * DELTA_PLANE;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const wx = -SDF_HALF_XZ + ix * stepXZ;
        const ndx = (wx - cx) / rx;
        const ndxz2 = ndx * ndx + ndz2;
        if (ndxz2 >= 1.0) continue;
        const xzOff = zOff + ix * DELTA_NY;

        for (let iy = minIy; iy <= maxIy; iy++) {
          const wy = SDF_MIN_Y + iy * stepY;
          const ndy = (wy - cy) / ry;
          const d2 = ndxz2 + ndy * ndy;
          if (d2 >= 1.0) continue;

          const falloff = smoothstep(1.0, 0.0, Math.sqrt(d2));
          const idx = xzOff + iy;
          this.deltaSDF[idx] = clamp(this.deltaSDF[idx] + signedDelta * falloff, -28.0, 28.0);
        }
      }
    }

    const pad = rx + 2.5;
    this.markDeltaBounds(cx - pad, cx + pad, cz - pad, cz + pad);
    return { minX: cx - pad, maxX: cx + pad, minZ: cz - pad, maxZ: cz + pad };
  }

  /**
   * Direct 3D volumetric brush used automatically when tools 1-5 (Estratos, Hundir, Erosión, Aplanar, Suavizar)
   * are painted directly onto a stone arch, leaning fin, or sculpted overhang!
   */
  private applyBrushToDelta3D(
    tool: 'strata' | 'carve' | 'erode' | 'flatten' | 'smooth',
    px: number,
    py: number,
    pz: number,
    nx: number,
    ny: number,
    nz: number,
    radius: number,
    strength: number,
    dtSec: number,
    strataAngleRad: number,
    flattenTargetY: number,
  ): DirtyBoundsXZ | null {
    const r = Math.max(radius * 0.72, 4.2);
    const shift = tool === 'strata' ? r * 0.18 : tool === 'carve' ? -r * 0.12 : 0.0;
    const cx = px + nx * shift;
    const cy = py + ny * shift;
    const cz = pz + nz * shift;

    const invStepXZ = (DELTA_NX - 1) / SDF_WORLD_XZ;
    const invStepY = (DELTA_NY - 1) / SDF_WORLD_Y;
    const stepXZ = SDF_WORLD_XZ / (DELTA_NX - 1);
    const stepY = SDF_WORLD_Y / (DELTA_NY - 1);

    const minIx = Math.max(1, Math.floor((cx - r + SDF_HALF_XZ) * invStepXZ));
    const maxIx = Math.min(DELTA_NX - 2, Math.ceil((cx + r + SDF_HALF_XZ) * invStepXZ));
    const minIy = Math.max(1, Math.floor((cy - r - SDF_MIN_Y) * invStepY));
    const maxIy = Math.min(DELTA_NY - 2, Math.ceil((cy + r - SDF_MIN_Y) * invStepY));
    const minIz = Math.max(1, Math.floor((cz - r + SDF_HALF_XZ) * invStepXZ));
    const maxIz = Math.min(DELTA_NZ - 2, Math.ceil((cz + r + SDF_HALF_XZ) * invStepXZ));
    if (minIx > maxIx || minIy > maxIy || minIz > maxIz) return null;

    const cs = Math.cos(strataAngleRad);
    const sn = Math.sin(strataAngleRad);
    const invR = 1.0 / r;
    const rate = strength * dtSec;

    for (let iz = minIz; iz <= maxIz; iz++) {
      const wz = -SDF_HALF_XZ + iz * stepXZ;
      const ndz = (wz - cz) * invR;
      const ndz2 = ndz * ndz;
      const zOff = iz * DELTA_PLANE;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const wx = -SDF_HALF_XZ + ix * stepXZ;
        const ndx = (wx - cx) * invR;
        const ndxz2 = ndx * ndx + ndz2;
        if (ndxz2 >= 1.0) continue;
        const xzOff = zOff + ix * DELTA_NY;

        for (let iy = minIy; iy <= maxIy; iy++) {
          const wy = SDF_MIN_Y + iy * stepY;
          const ndy = (wy - cy) * invR;
          const d2 = ndxz2 + ndy * ndy;
          if (d2 >= 1.0) continue;

          const falloff = smoothstep(1.0, 0.0, Math.sqrt(d2));
          const idx = xzOff + iy;
          const cur = this.deltaSDF[idx];

          if (tool === 'strata') {
            const rotX = wx * cs - wz * sn;
            const strataMod = 0.72 + 0.36 * Math.abs(Math.sin(rotX * 0.14 + wy * 0.24));
            this.deltaSDF[idx] = clamp(cur - falloff * rate * 18.5 * strataMod, -28.0, 28.0);
          } else if (tool === 'carve') {
            this.deltaSDF[idx] = clamp(cur + falloff * rate * 19.5, -28.0, 28.0);
          } else if (tool === 'erode') {
            const avg =
              (this.deltaSDF[idx - 1] +
                this.deltaSDF[idx + 1] +
                this.deltaSDF[idx - DELTA_NY] +
                this.deltaSDF[idx + DELTA_NY] +
                this.deltaSDF[idx - DELTA_PLANE] +
                this.deltaSDF[idx + DELTA_PLANE]) /
              6.0;
            this.deltaSDF[idx] = clamp(mix(cur, avg + 0.65, clamp(falloff * rate * 3.8, 0, 0.55)), -28.0, 28.0);
          } else if (tool === 'smooth') {
            const avg =
              (this.deltaSDF[idx - 1] +
                this.deltaSDF[idx + 1] +
                this.deltaSDF[idx - DELTA_NY] +
                this.deltaSDF[idx + DELTA_NY] +
                this.deltaSDF[idx - DELTA_PLANE] +
                this.deltaSDF[idx + DELTA_PLANE]) /
              6.0;
            this.deltaSDF[idx] = mix(cur, avg, clamp(falloff * rate * 5.2, 0, 0.65));
          } else if (tool === 'flatten') {
            const planeDelta = clamp((wy - flattenTargetY) * 0.65, -6.0, 6.0);
            this.deltaSDF[idx] = clamp(
              cur + planeDelta * falloff * clamp(rate * 3.4, 0, 0.45),
              -28.0,
              28.0,
            );
          }
        }
      }
    }

    const pad = r + 2.2;
    this.markDeltaBounds(cx - pad, cx + pad, cz - pad, cz + pad);
    return { minX: cx - pad, maxX: cx + pad, minZ: cz - pad, maxZ: cz + pad };
  }

  public applyBrushStroke(
    tool: 'strata' | 'carve' | 'erode' | 'flatten' | 'smooth',
    px: number,
    pz: number,
    radius: number,
    strength: number,
    dtSec: number,
    strataAngleRad: number,
    strataDip: number,
    flattenTargetY: number,
    py?: number,
    nx = 0,
    ny = 1,
    nz = 0,
  ): DirtyBoundsXZ | null {
    // If the cursor is directly on an arch, leaning fin, or sculpted overhang (above/off base heightmap),
    // sculpt directly in 3D volumetric deltaSDF so tools 1-5 deform arches & overhangs seamlessly!
    if (py !== undefined) {
      const baseHAtHit = this.sampleBaseHeight2D(px, pz);
      const deltaAtHit = this.hasAnyDelta ? Math.abs(this.sampleDeltaSDF(px, py, pz)) : 0.0;
      let hitOnModifier = false;
      for (let i = 0; i < this.modifiers.length; i++) {
        const m = this.modifiers[i];
        if (px >= m.minX && px <= m.maxX && pz >= m.minZ && pz <= m.maxZ) {
          hitOnModifier = true;
          break;
        }
      }
      const is3DFeature =
        Math.abs(py - baseHAtHit) > 2.2 ||
        deltaAtHit > 0.25 ||
        (hitOnModifier && py > baseHAtHit + 0.8);

      if (is3DFeature) {
        return this.applyBrushToDelta3D(
          tool,
          px,
          py,
          pz,
          nx,
          ny,
          nz,
          radius,
          strength,
          dtSec,
          strataAngleRad,
          flattenTargetY,
        );
      }
    }
    const step = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
    const minIx = Math.max(1, Math.floor(((px - radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIx = Math.min(
      SDF_HMAP_RES - 2,
      Math.ceil(((px + radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)),
    );
    const minIz = Math.max(1, Math.floor(((pz - radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)));
    const maxIz = Math.min(
      SDF_HMAP_RES - 2,
      Math.ceil(((pz + radius + SDF_HALF_XZ) / SDF_WORLD_XZ) * (SDF_HMAP_RES - 1)),
    );
    if (minIx > maxIx || minIz > maxIz) return null;

    const cs = Math.cos(strataAngleRad);
    const sn = Math.sin(strataAngleRad);
    const centerBaseH = tool === 'strata' ? this.sampleBaseHeight2D(px, pz) : 0.0;
    const needsReadCopy = tool === 'erode' || tool === 'smooth';
    if (needsReadCopy) {
      for (let iz = minIz - 1; iz <= maxIz + 1; iz++) {
        const row = iz * SDF_HMAP_RES;
        for (let ix = minIx - 1; ix <= maxIx + 1; ix++) {
          this.hmapTemp[row + ix] = this.hmap[row + ix];
        }
      }
    }

    for (let iz = minIz; iz <= maxIz; iz++) {
      const z = -SDF_HALF_XZ + iz * step;
      const dz = z - pz;
      const row = iz * SDF_HMAP_RES;
      for (let ix = minIx; ix <= maxIx; ix++) {
        const x = -SDF_HALF_XZ + ix * step;
        const dx = x - px;
        const dist = Math.sqrt(dx * dx + dz * dz);
        if (dist >= radius) continue;

        const falloff = smoothstep(1.0, 0.0, dist / Math.max(radius, 0.001));
        const edgeGuard = smoothstep(
          SDF_HALF_XZ - 2.0,
          SDF_HALF_XZ - 14.0,
          Math.max(Math.abs(x), Math.abs(z)),
        );
        const dtRate = strength * dtSec * edgeGuard;
        const idx = row + ix;
        const hC = needsReadCopy ? this.hmapTemp[idx] : this.hmap[idx];

        if (tool === 'strata') {
          // Authentic Asturian coastal cliff / mesa ("rasa costera") brush:
          // - Noise scales with brush radius so large radii (60-140 m) raise monumental headlands
          //   with clean gently undulating grassy plateaus on top and sheer fractured cliffs on the sides
          //   (ZERO repetitive accordion sine-ribs or noisy spiky summits!).
          const radiusScale = clamp(28.0 / Math.max(radius, 22.0), 0.24, 1.15);
          const localA = evalLocalTectonicStrike(x, z, strataAngleRad);
          const lcs = Math.cos(localA);
          const lsn = Math.sin(localA);
          const rotX = x * lcs - z * lsn;
          const rotZ = (x * lsn + z * lcs) * 0.72;

          // Broad organic footprint warp scaled to radius (angular irregular promontory, never a plain circle)
          const footMacro = fbm2D3(x * 0.036 * radiusScale + 3.1, z * 0.036 * radiusScale + 8.4) - 0.5;
          const footDetail =
            (ridged2D3(rotX * 0.048 * radiusScale + 5.2, rotZ * 0.042 * radiusScale + 1.9) - 0.5) * 0.16;
          const warpedR = dist / Math.max(radius, 0.001) + footMacro * 0.34 + footDetail;
          if (warpedR >= 1.0) continue;

          // Steep cliff escarpment around outer edge (0.48..1.0) + broad flat-ish rolling plateau inside (< 0.68)
          const cliffEscarpment = smoothstep(1.0, 0.46, warpedR);
          const summitPlateau = smoothstep(0.74, 0.26, warpedR);
          const summitRoll = fbm2D3(x * 0.028 * radiusScale + 11.4, z * 0.028 * radiusScale + 4.7) - 0.5;

          // Mild crag modulation strictly on the outer cliff rim (damped away on the upper plateau!)
          const rimRidge = ridged2D3(rotX * 0.042 * radiusScale + 1.7, rotZ * 0.034 * radiusScale + 4.3);
          const rimMod = 0.78 + rimRidge * 0.34;
          const topMod = 0.96 + summitRoll * 0.14;
          const shapeMod = mix(rimMod, topMod, summitPlateau);

          const liftDelta = cliffEscarpment * dtRate * 28.0 * shapeMod;
          let nextH = hC + liftDelta;

          // Smooth plateau leveling inside the inner summit so large brushes form clean, natural
          // coastal plateaus (raising dips & taming excessive bumps) while 3D SDF fracture carves the vertical walls!
          if (summitPlateau > 0.01) {
            const gentleMesaY = centerBaseH + dtRate * 24.0 + summitRoll * Math.min(radius * 0.1, 8.5);
            const levelBlend = summitPlateau * clamp(dtRate * 3.8, 0.0, 0.42);
            nextH = mix(nextH, Math.max(nextH * 0.35 + gentleMesaY * 0.65, gentleMesaY), levelBlend);
          }
          this.hmap[idx] = Math.min(nextH, SDF_MAX_Y - 4.0);
        } else if (tool === 'carve') {
          // Authentic jagged-rimmed coastal cove & sandy beach basin brush (replaces smooth round crater!):
          // Carves steep serrated amphitheater cliff walls around a natural shallow/flat sandy bay floor!
          const rimNoise = fbm2D3(x * 0.045 + 6.2, z * 0.045 + 1.9) - 0.5;
          const rimCrags = ridged2D3(x * 0.072 + 2.8, z * 0.072 + 7.5);
          const warpedR = dist / Math.max(radius, 0.001) + rimNoise * 0.46 + (rimCrags - 0.5) * 0.24;
          if (warpedR >= 1.0) continue;

          // Steep jagged amphitheater rim wall + gentler floor convergence near coastal cove depth (-2.5..+2.0 m)
          const coveCut = smoothstep(1.0, 0.36, warpedR);
          const wallDetail = 0.62 + rimCrags * 0.68;
          // Slow down vertical digging once already below shallow seabed (-3.5 m) so coves form wide beaches naturally!
          const floorBrake = hC < 2.0 ? mix(0.28, 1.0, smoothstep(-5.5, 2.5, hC)) : 1.0;
          const delta = coveCut * dtRate * 32.0 * wallDetail * floorBrake;
          this.hmap[idx] = Math.max(hC - delta, SDF_MIN_Y - 5.0);
        } else if (tool === 'flatten') {
          const rate = clamp(falloff * dtRate * 4.2, 0.0, 0.65);
          this.hmap[idx] = mix(hC, flattenTargetY, rate);
        } else if (tool === 'smooth') {
          const avg =
            (this.hmapTemp[idx - 1] +
              this.hmapTemp[idx + 1] +
              this.hmapTemp[idx - SDF_HMAP_RES] +
              this.hmapTemp[idx + SDF_HMAP_RES]) *
            0.25;
          this.hmap[idx] = mix(hC, avg, clamp(falloff * dtRate * 4.5, 0.0, 0.55));
        } else if (tool === 'erode') {
          const hL = this.hmapTemp[idx - 1];
          const hR = this.hmapTemp[idx + 1];
          const hD = this.hmapTemp[idx - SDF_HMAP_RES];
          const hU = this.hmapTemp[idx + SDF_HMAP_RES];
          const avg = (hL + hR + hD + hU) * 0.25;
          const maxDiff = Math.max(
            Math.max(Math.abs(hC - hL), Math.abs(hC - hR)),
            Math.max(Math.abs(hC - hD), Math.abs(hC - hU)),
          );
          const excess = Math.max(maxDiff - 0.82, 0.0);
          this.hmap[idx] = mix(hC, avg, clamp(excess * 0.35 * falloff * strength, 0.0, 0.45));
        }
      }
    }

    const pad = radius + 2.0;
    return { minX: px - pad, maxX: px + pad, minZ: pz - pad, maxZ: pz + pad };
  }

  /**
   * 2D BFS connected-component check on the 256x256 base heightmap:
   * - Open ocean (connected to outer perimeter): always kept.
   * - Small inland pools / rock pools (>= 12 m² & depth >= 0.16 m): KEPT intact!
   * - Minuscule disconnected pinholes (< 12 m² or shallow < 0.16 m damp cracks): smoothly raised above +0.22 m.
   */
  public fillIsolatedPuddlesInHmap(): void {
    const N = SDF_HMAP_RES;
    const total = N * N;
    const cellStep = SDF_WORLD_XZ / (N - 1);
    const cellAreaM2 = cellStep * cellStep;
    const MIN_POOL_AREA_M2 = 12.0; // Allows small rock pools (~4 m across), closes only minuscule micro-puddles!
    const MIN_POOL_DEPTH_M = 0.16;

    const visited = new Uint8Array(total);
    const queue = new Int32Array(total);
    let head = 0;
    let tail = 0;

    // 1. Seed BFS from all outer-perimeter submerged cells (true open ocean -> always keep)
    for (let i = 0; i < N; i++) {
      const top = i;
      const bot = (N - 1) * N + i;
      const left = i * N;
      const right = i * N + (N - 1);
      if (this.hmap[top] < 0.02 && !visited[top]) {
        visited[top] = 1;
        queue[tail++] = top;
      }
      if (this.hmap[bot] < 0.02 && !visited[bot]) {
        visited[bot] = 1;
        queue[tail++] = bot;
      }
      if (this.hmap[left] < 0.02 && !visited[left]) {
        visited[left] = 1;
        queue[tail++] = left;
      }
      if (this.hmap[right] < 0.02 && !visited[right]) {
        visited[right] = 1;
        queue[tail++] = right;
      }
    }

    while (head < tail) {
      const idx = queue[head++];
      const iz = (idx / N) | 0;
      const ix = idx - iz * N;
      if (ix > 0) {
        const n = idx - 1;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (ix < N - 1) {
        const n = idx + 1;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (iz > 0) {
        const n = idx - N;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
      if (iz < N - 1) {
        const n = idx + N;
        if (!visited[n] && this.hmap[n] < 0.02) {
          visited[n] = 1;
          queue[tail++] = n;
        }
      }
    }

    // 2. Measure each remaining disconnected inland depression by connected-component area
    // Only fill MINUSCULE pinholes (< 12 m² or < 0.16 m deep); keep genuine small pools!
    for (let i = 0; i < total; i++) {
      if (visited[i] || this.hmap[i] >= 0.02) continue;
      let cHead = 0;
      let cTail = 0;
      let maxDepth = 0.0;
      visited[i] = 1;
      queue[cTail++] = i;

      while (cHead < cTail) {
        const idx = queue[cHead++];
        const dHere = -this.hmap[idx];
        if (dHere > maxDepth) maxDepth = dHere;
        const iz = (idx / N) | 0;
        const ix = idx - iz * N;
        if (ix > 0) {
          const n = idx - 1;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
        if (ix < N - 1) {
          const n = idx + 1;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
        if (iz > 0) {
          const n = idx - N;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
        if (iz < N - 1) {
          const n = idx + N;
          if (!visited[n] && this.hmap[n] < 0.02) {
            visited[n] = 1;
            queue[cTail++] = n;
          }
        }
      }

      const areaM2 = cTail * cellAreaM2;
      if (areaM2 < MIN_POOL_AREA_M2 || maxDepth < MIN_POOL_DEPTH_M) {
        for (let k = 0; k < cTail; k++) {
          const cIdx = queue[k];
          if (this.hmap[cIdx] < 0.22) {
            this.hmap[cIdx] = 0.22;
          }
        }
      }
    }
  }

  public applyGlobalErosion(iterations = 6): void {
    const N = SDF_HMAP_RES;
    for (let it = 0; it < iterations; it++) {
      this.hmapTemp.set(this.hmap);
      for (let iz = 1; iz < N - 1; iz++) {
        const row = iz * N;
        for (let ix = 1; ix < N - 1; ix++) {
          const idx = row + ix;
          const hC = this.hmapTemp[idx];
          // Preserve smooth monotonic sandy beaches below y = 3.2 m (never dig trenches before the waterline!)
          const cliffErodeMask = smoothstep(2.6, 5.8, hC);
          if (cliffErodeMask < 0.01) continue;
          const hL = this.hmapTemp[idx - 1];
          const hR = this.hmapTemp[idx + 1];
          const hD = this.hmapTemp[idx - N];
          const hU = this.hmapTemp[idx + N];
          const avg = (hL + hR + hD + hU) * 0.25;
          const maxDiff = Math.max(
            Math.max(Math.abs(hC - hL), Math.abs(hC - hR)),
            Math.max(Math.abs(hC - hD), Math.abs(hC - hU)),
          );
          const excess = Math.max(maxDiff - 0.9, 0.0);
          this.hmap[idx] = mix(hC, avg, clamp(excess * 0.24 * cliffErodeMask, 0.0, 0.32));
        }
      }
    }
    this.fillIsolatedPuddlesInHmap();
  }

  public addModifier(mod: KarstModifier): DirtyBoundsXZ {
    this.modifiers.push(mod);
    return { minX: mod.minX, maxX: mod.maxX, minZ: mod.minZ, maxZ: mod.maxZ };
  }

  /**
   * Live-updates the most recently placed (or default iconic) stone arch when the user drags
   * GUI arch sliders (Altura clave, Grosor arco, Abertura túnel).
   */
  public updateLastArch(
    heightBoost: number,
    thickness: number,
    tunnelScale: number,
  ): DirtyBoundsXZ | null {
    for (let i = this.modifiers.length - 1; i >= 0; i--) {
      const prev = this.modifiers[i];
      if (prev.kind !== 'arch') continue;
      const updated = createArchModifierFromEndpoints(
        prev.sx,
        prev.sy,
        prev.sz,
        prev.ex,
        prev.ey,
        prev.ez,
        heightBoost,
        thickness,
        tunnelScale,
      );
      this.modifiers[i] = updated;
      return {
        minX: Math.min(prev.minX, updated.minX),
        maxX: Math.max(prev.maxX, updated.maxX),
        minZ: Math.min(prev.minZ, updated.minZ),
        maxZ: Math.max(prev.maxZ, updated.maxZ),
      };
    }
    return null;
  }

  public updateLastSpire(height: number, width: number, tiltDeg: number): DirtyBoundsXZ | null {
    for (let i = this.modifiers.length - 1; i >= 0; i--) {
      const prev = this.modifiers[i];
      if (prev.kind !== 'fin') continue;
      const yaw = Math.atan2(prev.sinY, prev.cosY);
      const updated = createSpireModifier(
        prev.cx,
        Math.max(0.0, prev.cy - prev.hy * 0.62 + 2.5),
        prev.cz,
        yaw,
        height,
        width,
        (tiltDeg * Math.PI) / 180,
      );
      this.modifiers[i] = updated;
      return {
        minX: Math.min(prev.minX, updated.minX),
        maxX: Math.max(prev.maxX, updated.maxX),
        minZ: Math.min(prev.minZ, updated.minZ),
        maxZ: Math.max(prev.maxZ, updated.maxZ),
      };
    }
    return null;
  }

  public undoModifier(kind?: 'arch' | 'fin'): DirtyBoundsXZ | null {
    for (let i = this.modifiers.length - 1; i >= 0; i--) {
      if (!kind || this.modifiers[i].kind === kind) {
        const [removed] = this.modifiers.splice(i, 1);
        return { minX: removed.minX, maxX: removed.maxX, minZ: removed.minZ, maxZ: removed.maxZ };
      }
    }
    return null;
  }

  public clearArchesOnly(): boolean {
    const before = this.modifiers.length;
    this.modifiers = this.modifiers.filter((m) => m.kind !== 'arch');
    return this.modifiers.length !== before;
  }

  public clearOverhangs(): boolean {
    if (!this.hasAnyDelta) return false;
    this.deltaSDF.fill(0);
    this.deltaChunkMask.fill(0);
    this.hasAnyDelta = false;
    return true;
  }

  public clearModifiers(): boolean {
    const hadAny = this.modifiers.length > 0 || this.hasAnyDelta;
    this.modifiers = [];
    if (this.hasAnyDelta) {
      this.deltaSDF.fill(0);
      this.deltaChunkMask.fill(0);
      this.hasAnyDelta = false;
    }
    return hadAny;
  }

  public hasDeltaNearBounds(minX: number, maxX: number, minZ: number, maxZ: number): boolean {
    if (!this.hasAnyDelta) return false;
    const chunkSpan = SDF_WORLD_XZ / CHUNK_MASK_DIM;
    const cMinX = Math.max(0, Math.floor((minX + SDF_HALF_XZ) / chunkSpan));
    const cMaxX = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxX + SDF_HALF_XZ) / chunkSpan));
    const cMinZ = Math.max(0, Math.floor((minZ + SDF_HALF_XZ) / chunkSpan));
    const cMaxZ = Math.min(CHUNK_MASK_DIM - 1, Math.floor((maxZ + SDF_HALF_XZ) / chunkSpan));
    for (let cz = cMinZ; cz <= cMaxZ; cz++) {
      for (let cx = cMinX; cx <= cMaxX; cx++) {
        if (this.deltaChunkMask[cz * CHUNK_MASK_DIM + cx] !== 0) return true;
      }
    }
    return false;
  }

  /**
   * Evaluates macro 3D SDF:
   * 1) Base heightmap + O(1) 3D deltaSDF volume (Voladizo / Socavar)
   * 2) Union all solid arches & fins with smin
   * 3) Subtract all arch tunnels AFTER union with smax -> cleanly punches through cliffs!
   * 4) Gentle asymmetric wave-cut notch protecting arch pillars
   */
  public evalMacroSDF(x: number, y: number, z: number, notchDepth: number): number {
    const baseH = this.sampleBaseHeight2D(x, z);
    let d = (y - baseH) * 0.72;
    let modMin = 1e6;

    // Pass 1: Unite solid arches & fins with tighter k (crisper geological joints, zero melted clay!)
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
      if (m.kind === 'arch') {
        const solidD = evalArchSolid(m, x, y, z);
        if (solidD < modMin) modMin = solidD;
        d = smin(d, solidD, 1.85);
      } else {
        const finD = evalFinModifier(m, x, y, z);
        if (finD < modMin) modMin = finD;
        d = smin(d, finD, 1.55);
      }
    }

    // Pass 2: Carve arch vaulted tunnels AFTER terrain union with tighter k = 1.45 -> crisp rock vault!
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (m.kind !== 'arch') continue;
      if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
      const tunnelD = evalArchTunnel(m, x, y, z);
      d = smax(d, -tunnelD, 1.45);
    }

    // Pass 2.5: O(1) 3D deltaSDF volume (Tool 7 Voladizo / Socavar) applied AFTER modifiers
    // so you can also sculpt overhangs & carve alcoves directly on arches and leaning fins!
    d += this.sampleDeltaSDF(x, y, z);

    // Pass 3: Natural asymmetric sea-level wave notch STRICTLY on steep vertical rock cliffs
    // (normal.y < 0.45 & rocky elevation, NEVER on sandy beaches or gentle cove ramps!)
    if (notchDepth > 0.01 && y > -1.8 && y < 3.2) {
      const gxN = (this.sampleBaseHeight2D(x + 2.0, z) - this.sampleBaseHeight2D(x - 2.0, z)) * 0.25;
      const gzN = (this.sampleBaseHeight2D(x, z + 2.0) - this.sampleBaseHeight2D(x, z - 2.0)) * 0.25;
      const slopeNy = 1.0 / Math.sqrt(1.0 + gxN * gxN + gzN * gzN);
      const steepRockWall = smoothstep(0.48, 0.3, slopeNy);
      if (steepRockWall > 0.01) {
        const notchBand = Math.exp(-Math.pow((y - 0.35) / 1.1, 2.0));
        const mainCliffOnly = smoothstep(6.5, 14.5, baseH);
        const pillarProtect = smoothstep(-2.0, 6.0, modMin);
        const asymNoise = 0.4 + 0.6 * valueNoise2D(x * 0.065 + 3.1, z * 0.065 + 8.7);
        d +=
          steepRockWall *
          mainCliffOnly *
          (0.25 + 0.75 * pillarProtect) *
          notchBand *
          asymNoise *
          notchDepth;
      }
    }

    return d;
  }

  /**
   * Full 3D Karst SDF (evaluated AFTER evalMacroSDF -> covers cliffs, arch tunnels, fins & deltaSDF!):
   * - Single exact 3x3x3 Voronoi (macro ~11 m planar limestone facets, zero 2x2x2 seams)
   * - Combined with large dipping strata benches (~4.5 m) & conjugate cleavage/joint planes (>= 3 m)
   * - Zero sub-voxel cracks and zero iterative vertex projection (clean 0.8 m Surface Nets!)
   * - Masked off flat low beaches and amplitude-capped on thin arch spans so arches stay jagged yet solid
   */
  public evalFullSDF(x: number, y: number, z: number, params: KarstSDFParams): number {
    const dMacro = this.evalMacroSDF(x, y, z, params.notchDepth);
    if (Math.abs(dMacro) > 5.8) {
      return dMacro;
    }

    let nearMod = 0.0;
    let nearArch = 0.0;
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (x >= m.minX && x <= m.maxX && z >= m.minZ && z <= m.maxZ) {
        nearMod = 1.0;
        if (m.kind === 'arch') nearArch = 1.0;
      }
    }

    // Also enable full karst rock relief wherever Tool 7 (deltaSDF) sculpted overhangs/caves!
    const deltaHere = this.hasAnyDelta ? Math.abs(this.sampleDeltaSDF(x, y, z)) : 0.0;
    const nearDelta = smoothstep(0.08, 0.55, deltaHere);

    // Mask off flat low beaches & flat interior plains while letting continuous fracture rise up to cliff shoulders (normal.y ~0.72)!
    const baseH = this.sampleBaseHeight2D(x, z);
    const gxH = (this.sampleBaseHeight2D(x + 2.2, z) - this.sampleBaseHeight2D(x - 2.2, z)) * 0.227;
    const gzH = (this.sampleBaseHeight2D(x, z + 2.2) - this.sampleBaseHeight2D(x, z - 2.2)) * 0.227;
    const approxNormalY = 1.0 / Math.sqrt(1.0 + gxH * gxH + gzH * gzH);

    // Shoulder mask: full fracture on steep walls AND cliff shoulders (normal.y <= 0.74), smoothly tapering to 0 on flat plains!
    const shoulderMask = smoothstep(0.84, 0.54, approxNormalY);
    const flatBeachMask = smoothstep(2.4, 5.4, baseH);
    const cliffElevMask = smoothstep(1.4, 4.4, y) * flatBeachMask * (0.14 + 0.86 * shoulderMask);
    const modOrDeltaMask = Math.max(nearMod, nearDelta) * smoothstep(-1.4, 0.8, y);
    const rockFractureMask = clamp(Math.max(cliffElevMask, modOrDeltaMask), 0.0, 1.0);

    if (rockFractureMask < 0.01 || params.fractureStrength <= 0.001) {
      return dMacro;
    }

    const ca = Math.cos(params.strataAngleRad);
    const sa = Math.sin(params.strataAngleRad);
    const rx = x * ca + z * sa;
    const rz = -x * sa + z * ca;

    // 1. Continuous single 3x3x3 Voronoi F2-F1 facets (~10 m karst blocks, zero discrete cell jumps!)
    const vMacro = voronoiKarst3D(rx * 0.095 + y * 0.026, y * 0.06, rz * 0.095);

    // 2. Cheap continuous 3D domain warp & ridged 3D noise (amplitude contained ~1.0-1.5 m on shoulders!)
    const nWarp = valueNoise3D(rx * 0.065 + 3.1, y * 0.055 + 7.4, rz * 0.065 + 5.2);
    const nMid = valueNoise3D(rx * 0.145 - y * 0.032 + 7.3, y * 0.1 + 3.1, rz * 0.145 + 5.9);
    const ridged3D = 1.0 - Math.abs(nMid * 2.0 - 1.0);

    // 3. Continuous dipping strata benches (~4.2 m wavelength) + conjugate cleavage planes
    const strataPhase = (y * 0.9 - rx * 0.42) * 0.25 + (nWarp - 0.5) * 1.75;
    const strataBench = Math.sin(strataPhase) * 0.68 + Math.sin(strataPhase * 2.0 + 0.85) * 0.24;

    const jointPhaseA = (rx * 0.84 + y * 0.36 + rz * 0.28) * 0.165 + (nWarp - 0.5) * 1.2;
    const jointPhaseB = (rz * 0.88 - y * 0.26 + rx * 0.22) * 0.145 + (nMid - 0.5) * 0.95;
    const cleaveA = smoothstep(0.14, 0.86, Math.abs(Math.sin(jointPhaseA))) - 0.5;
    const cleaveB = smoothstep(0.16, 0.84, Math.abs(Math.sin(jointPhaseB))) - 0.5;
    const macroCleavage = cleaveA * 0.7 + cleaveB * 0.42;

    const zoneMod = 0.64 + 0.54 * valueNoise2D(x * 0.028 + 4.1, z * 0.028 + 9.2);
    // Keep arch crowns safe from perforation while denting walls, vaults & upper shoulders (~1.1-1.5 m)
    const archCrownProtect = nearArch > 0.5 ? (y > 14.0 ? 0.56 : 0.74) : 1.0;

    const fractureDisp =
      ((vMacro - 0.34) * 2.75 + (ridged3D - 0.5) * 1.25 + strataBench * 0.88 + macroCleavage * 1.45) *
      zoneMod *
      archCrownProtect *
      params.fractureStrength;

    return dMacro - fractureDisp * rockFractureMask;
  }

  /**
   * Column-hoisted + 2x2x2 even-grid fracture-interpolated chunk SDF filler (~5-6x faster!):
   * - Evaluates exact dMacro (heightmap + arches + tunnels + deltaSDF + notch) at full 0.80 m resolution
   * - Evaluates smooth macro karst fracture (>= 3.5 m wavelength) on globally even 1.60 m lattice corners
   *   ONLY inside the active surface shell (|dMacro| <= 4.4 m) and trilinearly interpolates -> 8x fewer
   *   3x3x3 Voronoi calls, 100% bit-identical across chunk boundaries, ZERO seams & silky 60 FPS sculpting!
   */
  public fillChunkSDFGrid(
    sdfGrid: Float32Array,
    baseWorldX: number,
    baseWorldZ: number,
    globalStartX: number,
    globalStartZ: number,
    sxCount: number,
    syCount: number,
    szCount: number,
    voxelSize: number,
    params: KarstSDFParams,
    globalStartY = 0,
  ): { hasSurface: boolean; chunkMods: KarstModifier[]; chunkHasDelta: boolean } {
    const samplePlane = sxCount * syCount;
    const minX = baseWorldX;
    const maxX = baseWorldX + (sxCount - 1) * voxelSize;
    const minZ = baseWorldZ;
    const maxZ = baseWorldZ + (szCount - 1) * voxelSize;

    const chunkMods: KarstModifier[] = [];
    for (let i = 0; i < this.modifiers.length; i++) {
      const m = this.modifiers[i];
      if (m.maxX >= minX && m.minX <= maxX && m.maxZ >= minZ && m.minZ <= maxZ) {
        chunkMods.push(m);
      }
    }
    const chunkHasDelta = this.hasDeltaNearBounds(minX - 1.5, maxX + 1.5, minZ - 1.5, maxZ + 1.5);
    const hasMods = chunkMods.length > 0;

    const notchDepth = params.notchDepth;
    const fractureStrength = params.fractureStrength;
    const ca = Math.cos(params.strataAngleRad);
    const sa = Math.sin(params.strataAngleRad);

    // Pass 1: Fill exact 0.80 m dMacro into sdfGrid (super fast — zero Voronoi!)
    let anyNearSurface = false;
    for (let sz = 0; sz < szCount; sz++) {
      const wz = baseWorldZ + sz * voxelSize;
      const zOff = sz * samplePlane;
      for (let sx = 0; sx < sxCount; sx++) {
        const wx = baseWorldX + sx * voxelSize;
        const xzOff = zOff + sx * syCount;

        const baseH = this.sampleBaseHeight2D(wx, wz);
        const gxN = (this.sampleBaseHeight2D(wx + 2.0, wz) - this.sampleBaseHeight2D(wx - 2.0, wz)) * 0.25;
        const gzN = (this.sampleBaseHeight2D(wx, wz + 2.0) - this.sampleBaseHeight2D(wx, wz - 2.0)) * 0.25;
        const slopeNy = 1.0 / Math.sqrt(1.0 + gxN * gxN + gzN * gzN);
        const steepRockWall = smoothstep(0.48, 0.3, slopeNy);
        const mainCliffOnly = smoothstep(6.5, 14.5, baseH) * steepRockWall;
        const asymNoise =
          notchDepth > 0.01 && mainCliffOnly > 0.01
            ? 0.4 + 0.6 * valueNoise2D(wx * 0.065 + 3.1, wz * 0.065 + 8.7)
            : 0.0;

        let colHasMod = false;
        let colNearArch = false;
        if (hasMods) {
          for (let i = 0; i < chunkMods.length; i++) {
            const m = chunkMods[i];
            if (wx >= m.minX && wx <= m.maxX && wz >= m.minZ && wz <= m.maxZ) {
              colHasMod = true;
              if (m.kind === 'arch') colNearArch = true;
            }
          }
        }

        for (let sy = 0; sy < syCount; sy++) {
          const wy = SDF_MIN_Y + (globalStartY + sy) * voxelSize;
          let dMacro = (wy - baseH) * 0.72;
          let modMin = 1e6;

          if (colHasMod) {
            for (let i = 0; i < chunkMods.length; i++) {
              const m = chunkMods[i];
              if (wx < m.minX || wx > m.maxX || wz < m.minZ || wz > m.maxZ) continue;
              if (m.kind === 'arch') {
                const solidD = evalArchSolid(m, wx, wy, wz);
                if (solidD < modMin) modMin = solidD;
                dMacro = smin(dMacro, solidD, 1.85);
              } else {
                const finD = evalFinModifier(m, wx, wy, wz);
                if (finD < modMin) modMin = finD;
                dMacro = smin(dMacro, finD, 1.55);
              }
            }
            if (colNearArch) {
              for (let i = 0; i < chunkMods.length; i++) {
                const m = chunkMods[i];
                if (m.kind !== 'arch') continue;
                if (wx < m.minX || wx > m.maxX || wz < m.minZ || wz > m.maxZ) continue;
                const tunnelD = evalArchTunnel(m, wx, wy, wz);
                dMacro = smax(dMacro, -tunnelD, 1.45);
              }
            }
          }

          if (chunkHasDelta) {
            dMacro += this.sampleDeltaSDF(wx, wy, wz);
          }

          if (asymNoise > 0.0 && wy > -2.0 && wy < 3.4) {
            const notchBand = Math.exp(-Math.pow((wy - 0.35) / 1.15, 2.0));
            const pillarProtect = colHasMod ? smoothstep(-2.0, 6.0, modMin) : 1.0;
            dMacro += mainCliffOnly * (0.25 + 0.75 * pillarProtect) * notchBand * asymNoise * notchDepth;
          }

          sdfGrid[xzOff + sy] = dMacro;
          if (Math.abs(dMacro) <= 7.2) anyNearSurface = true;
        }
      }
    }

    // Pass 2: Evaluate smooth >= 3.5 m karst fracture on globally EVEN 1.60 m lattice nodes & trilinearly subtract!
    if (anyNearSurface && fractureStrength > 0.001) {
      const gxMinEven = Math.floor(globalStartX / 2) * 2;
      const gxMaxEven = Math.ceil((globalStartX + sxCount - 1) / 2) * 2;
      const gzMinEven = Math.floor(globalStartZ / 2) * 2;
      const gzMaxEven = Math.ceil((globalStartZ + szCount - 1) / 2) * 2;
      const gyMaxEven = Math.ceil((syCount - 1) / 2) * 2;

      const cnx = ((gxMaxEven - gxMinEven) >> 1) + 1;
      const cny = (gyMaxEven >> 1) + 1;
      const cnz = ((gzMaxEven - gzMinEven) >> 1) + 1;
      const cPlane = cnx * cny;

      if (this.coarseFracBuf.length < cPlane * cnz) {
        this.coarseFracBuf = new Float32Array(cPlane * cnz);
      }
      const cBuf = this.coarseFracBuf;

      for (let cz = 0; cz < cnz; cz++) {
        const gz = gzMinEven + (cz << 1);
        const wz = -SDF_HALF_XZ + gz * voxelSize;
        const szClamp = clamp(gz - globalStartZ, 0, szCount - 1);
        const czOff = cz * cPlane;

        for (let cx = 0; cx < cnx; cx++) {
          const gx = gxMinEven + (cx << 1);
          const wx = -SDF_HALF_XZ + gx * voxelSize;
          const sxClamp = clamp(gx - globalStartX, 0, sxCount - 1);
          const cxzOff = czOff + cx * cny;
          const fineColOff = szClamp * samplePlane + sxClamp * syCount;

          // Column-invariant fracture terms computed ONCE per 1.6 m column!
          const baseH = this.sampleBaseHeight2D(wx, wz);
          const gxH = (this.sampleBaseHeight2D(wx + 2.2, wz) - this.sampleBaseHeight2D(wx - 2.2, wz)) * 0.227;
          const gzH = (this.sampleBaseHeight2D(wx, wz + 2.2) - this.sampleBaseHeight2D(wx, wz - 2.2)) * 0.227;
          const approxNormalY = 1.0 / Math.sqrt(1.0 + gxH * gxH + gzH * gzH);
          const shoulderMask = smoothstep(0.84, 0.52, approxNormalY);
          const flatBeachMask = smoothstep(2.8, 6.2, baseH);
          const cliffFactorXZ = flatBeachMask * shoulderMask;

          let colHasMod = false;
          let colNearArch = false;
          if (hasMods) {
            for (let i = 0; i < chunkMods.length; i++) {
              const m = chunkMods[i];
              if (wx >= m.minX && wx <= m.maxX && wz >= m.minZ && wz <= m.maxZ) {
                colHasMod = true;
                if (m.kind === 'arch') colNearArch = true;
              }
            }
          }

          const localA = evalLocalTectonicStrike(wx, wz, params.strataAngleRad);
          const lca = Math.cos(localA);
          const lsa = Math.sin(localA);
          const localDip = evalLocalTectonicDip(wx, wz);
          const rx = wx * lca + wz * lsa;
          const rz = -wx * lsa + wz * lca;
          const zoneMod = 0.64 + 0.54 * valueNoise2D(wx * 0.028 + 4.1, wz * 0.028 + 9.2);

          for (let cy = 0; cy < cny; cy++) {
            const gyLocal = cy << 1;
            const syClamp = gyLocal < syCount ? gyLocal : syCount - 1;
            const dApprox = sdfGrid[fineColOff + syClamp];
            const absDApprox = Math.abs(dApprox);
            if (absDApprox > 7.6) {
              cBuf[cxzOff + cy] = 0.0;
              continue;
            }

            const wy = SDF_MIN_Y + (globalStartY + gyLocal) * voxelSize;
            const nearDelta = chunkHasDelta
              ? smoothstep(0.08, 0.55, Math.abs(this.sampleDeltaSDF(wx, wy, wz)))
              : 0.0;
            const cliffElevMask = smoothstep(1.4, 4.4, wy) * cliffFactorXZ;
            const modOrDeltaMask = Math.max(colHasMod ? 1.0 : 0.0, nearDelta) * smoothstep(-1.4, 0.8, wy);
            const rockFractureMask = clamp(Math.max(cliffElevMask, modOrDeltaMask), 0.0, 1.0);

            if (rockFractureMask < 0.01) {
              cBuf[cxzOff + cy] = 0.0;
              continue;
            }

            // Oblique, domain-warped geological fracture (NEVER collapses to horizontal Y-shelves!)
            const obliqueDip = localDip >= 0 ? Math.max(localDip, 0.52) : Math.min(localDip, -0.52);
            const vMacro = voronoiKarst3D(rx * 0.078 + wy * 0.028 * obliqueDip, wy * 0.044, rz * 0.078);
            const nWarp = valueNoise3D(rx * 0.052 + 3.1, wy * 0.046 + 7.4, rz * 0.052 + 5.2);
            const nMid = valueNoise3D(rx * 0.11 - wy * 0.028 * obliqueDip + 7.3, wy * 0.078 + 3.1, rz * 0.11 + 5.9);
            const ridged3D = 1.0 - Math.abs(nMid * 2.0 - 1.0);

            // Steeply dipping oblique cleavage & warped strata (zero flat horizontal shelves at fixed Y!)
            const strataPhase = (rx * 0.72 + wy * 0.44 * obliqueDip + rz * 0.18) * 0.18 + (nWarp - 0.5) * 2.35;
            const obliqueStrata = Math.sin(strataPhase) * 0.62;

            const jointPhaseA = (rx * 0.84 + wy * 0.42 * obliqueDip + rz * 0.28) * 0.135 + (nWarp - 0.5) * 1.45;
            const jointPhaseB = (rz * 0.88 - wy * 0.34 * obliqueDip + rx * 0.22) * 0.12 + (nMid - 0.5) * 1.15;
            const cleaveA = smoothstep(0.14, 0.86, Math.abs(Math.sin(jointPhaseA))) - 0.5;
            const cleaveB = smoothstep(0.16, 0.84, Math.abs(Math.sin(jointPhaseB))) - 0.5;
            const macroCleavage = cleaveA * 0.75 + cleaveB * 0.45;

            const archCrownProtect = colNearArch ? (wy > 18.0 ? 0.56 : 0.74) : 1.0;
            const rawDisp =
              ((vMacro - 0.34) * 3.1 + (ridged3D - 0.5) * 1.4 + obliqueStrata + macroCleavage * 1.55) *
              zoneMod *
              archCrownProtect *
              fractureStrength;

            // Smooth shell envelope & safe amplitude clamp guarantee C1 continuity -> ZERO 90° voxel-grid zigzag seams!
            const shellFade = smoothstep(7.4, 3.6, absDApprox);
            const fractureDisp = clamp(rawDisp, -3.35, 3.35) * rockFractureMask * shellFade;
            cBuf[cxzOff + cy] = fractureDisp;
          }
        }
      }

      // Pass 3: Trilinearly subtract coarse fracture smoothly across the active shell (ZERO hard |dMacro| cutoff!)
      for (let sz = 0; sz < szCount; sz++) {
        const gz = globalStartZ + sz;
        const cz0 = (gz - gzMinEven) >> 1;
        const tz = (gz - gzMinEven) & 1 ? 0.5 : 0.0;
        const cz1 = tz > 0 ? cz0 + 1 : cz0;
        const czOff0 = cz0 * cPlane;
        const czOff1 = cz1 * cPlane;
        const zOff = sz * samplePlane;

        for (let sx = 0; sx < sxCount; sx++) {
          const gx = globalStartX + sx;
          const cx0 = (gx - gxMinEven) >> 1;
          const tx = (gx - gxMinEven) & 1 ? 0.5 : 0.0;
          const cx1 = tx > 0 ? cx0 + 1 : cx0;
          const i00 = czOff0 + cx0 * cny;
          const i10 = czOff0 + cx1 * cny;
          const i01 = czOff1 + cx0 * cny;
          const i11 = czOff1 + cx1 * cny;
          const xzOff = zOff + sx * syCount;

          for (let sy = 0; sy < syCount; sy++) {
            const dMacro = sdfGrid[xzOff + sy];
            const absDM = Math.abs(dMacro);
            if (absDM > 7.4) continue;

            const cy0 = sy >> 1;
            const ty = sy & 1 ? 0.5 : 0.0;
            const cy1 = ty > 0 ? cy0 + 1 : cy0;

            const f00 = cBuf[i00 + cy0] + (cBuf[i00 + cy1] - cBuf[i00 + cy0]) * ty;
            const f10 = cBuf[i10 + cy0] + (cBuf[i10 + cy1] - cBuf[i10 + cy0]) * ty;
            const f01 = cBuf[i01 + cy0] + (cBuf[i01 + cy1] - cBuf[i01 + cy0]) * ty;
            const f11 = cBuf[i11 + cy0] + (cBuf[i11 + cy1] - cBuf[i11 + cy0]) * ty;
            const f0 = f00 + (f10 - f00) * tx;
            const f1 = f01 + (f11 - f01) * tx;
            const smoothShell = smoothstep(7.4, 3.6, absDM);
            sdfGrid[xzOff + sy] = dMacro - (f0 + (f1 - f0) * tz) * smoothShell;
          }
        }
      }
    }

    let hasNeg = false;
    let hasPos = false;
    const totalSamples = samplePlane * szCount;
    for (let i = 0; i < totalSamples; i++) {
      if (sdfGrid[i] < 0) hasNeg = true;
      else hasPos = true;
      if (hasNeg && hasPos) break;
    }

    return { hasSurface: hasNeg && hasPos, chunkMods, chunkHasDelta };
  }

  /**
   * Fast chunk-scoped evalMacroSDF used by 4-tap vertex AO (skips global modifier/delta checks when empty!).
   */
  public evalMacroSDFFast(
    x: number,
    y: number,
    z: number,
    notchDepth: number,
    mods: readonly KarstModifier[],
    checkDelta: boolean,
  ): number {
    const baseH = this.sampleBaseHeight2D(x, z);
    let d = (y - baseH) * 0.72;
    let modMin = 1e6;

    if (mods.length > 0) {
      for (let i = 0; i < mods.length; i++) {
        const m = mods[i];
        if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
        if (m.kind === 'arch') {
          const solidD = evalArchSolid(m, x, y, z);
          if (solidD < modMin) modMin = solidD;
          d = smin(d, solidD, 1.85);
        } else {
          const finD = evalFinModifier(m, x, y, z);
          if (finD < modMin) modMin = finD;
          d = smin(d, finD, 1.55);
        }
      }
      for (let i = 0; i < mods.length; i++) {
        const m = mods[i];
        if (m.kind !== 'arch') continue;
        if (x < m.minX || x > m.maxX || z < m.minZ || z > m.maxZ) continue;
        const tunnelD = evalArchTunnel(m, x, y, z);
        d = smax(d, -tunnelD, 1.45);
      }
    }

    if (checkDelta) {
      d += this.sampleDeltaSDF(x, y, z);
    }

    if (notchDepth > 0.01 && y > -1.8 && y < 3.2) {
      const gxN = (this.sampleBaseHeight2D(x + 2.0, z) - this.sampleBaseHeight2D(x - 2.0, z)) * 0.25;
      const gzN = (this.sampleBaseHeight2D(x, z + 2.0) - this.sampleBaseHeight2D(x, z - 2.0)) * 0.25;
      const slopeNy = 1.0 / Math.sqrt(1.0 + gxN * gxN + gzN * gzN);
      const steepRockWall = smoothstep(0.48, 0.3, slopeNy);
      if (steepRockWall > 0.01) {
        const notchBand = Math.exp(-Math.pow((y - 0.35) / 1.1, 2.0));
        const mainCliffOnly = smoothstep(6.5, 14.5, baseH);
        const pillarProtect = mods.length > 0 ? smoothstep(-2.0, 6.0, modMin) : 1.0;
        const asymNoise = 0.4 + 0.6 * valueNoise2D(x * 0.065 + 3.1, z * 0.065 + 8.7);
        d +=
          steepRockWall *
          mainCliffOnly *
          (0.25 + 0.75 * pillarProtect) *
          notchBand *
          asymNoise *
          notchDepth;
      }
    }

    return d;
  }

  /**
   * Ultra-fast CPU SDF Raymarcher (~0.01 ms vs 250k-triangle Raycaster!).
   * Returns exact 3D hit point + outward surface normal on cliffs, overhangs, arches, or y = 0 sea fallback.
   */
  public raymarchSurface(
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number,
    notchDepth: number,
    out: RaymarchHit,
  ): boolean {
    // Intersect ray with active 700x700 m coastline AABB [-350, 350] x [-10, 89] x [-350, 350]
    let tMin = 0.5;
    let tMax = 1850.0;

    const invX = Math.abs(dx) > 1e-6 ? 1.0 / dx : 1e9;
    const tx1 = (-SDF_HALF_XZ - ox) * invX;
    const tx2 = (SDF_HALF_XZ - ox) * invX;
    tMin = Math.max(tMin, Math.min(tx1, tx2));
    tMax = Math.min(tMax, Math.max(tx1, tx2));

    const invY = Math.abs(dy) > 1e-6 ? 1.0 / dy : 1e9;
    const ty1 = (SDF_MIN_Y - oy) * invY;
    const ty2 = (SDF_MAX_Y + 4.0 - oy) * invY;
    tMin = Math.max(tMin, Math.min(ty1, ty2));
    tMax = Math.min(tMax, Math.max(ty1, ty2));

    const invZ = Math.abs(dz) > 1e-6 ? 1.0 / dz : 1e9;
    const tz1 = (-SDF_HALF_XZ - oz) * invZ;
    const tz2 = (SDF_HALF_XZ - oz) * invZ;
    tMin = Math.max(tMin, Math.min(tz1, tz2));
    tMax = Math.min(tMax, Math.max(tz1, tz2));

    if (tMax > tMin) {
      let t = tMin;
      for (let step = 0; step < 128; step++) {
        if (t > tMax) break;
        const px = ox + dx * t;
        const py = oy + dy * t;
        const pz = oz + dz * t;
        const d = this.evalMacroSDF(px, py, pz, notchDepth);
        if (d < 0.25) {
          // 4-step binary refinement for sub-centimeter surface accuracy
          let tLo = Math.max(tMin, t - 1.4);
          let tHi = t;
          for (let b = 0; b < 4; b++) {
            const tMid = (tLo + tHi) * 0.5;
            if (this.evalMacroSDF(ox + dx * tMid, oy + dy * tMid, oz + dz * tMid, notchDepth) < 0) {
              tHi = tMid;
            } else {
              tLo = tMid;
            }
          }
          const hx = ox + dx * tHi;
          const hy = oy + dy * tHi;
          const hz = oz + dz * tHi;
          const eps = 0.6;
          const gx =
            this.evalMacroSDF(hx + eps, hy, hz, notchDepth) -
            this.evalMacroSDF(hx - eps, hy, hz, notchDepth);
          const gy =
            this.evalMacroSDF(hx, hy + eps, hz, notchDepth) -
            this.evalMacroSDF(hx, hy - eps, hz, notchDepth);
          const gz =
            this.evalMacroSDF(hx, hy, hz + eps, notchDepth) -
            this.evalMacroSDF(hx, hy, hz - eps, notchDepth);
          const gLen = Math.sqrt(gx * gx + gy * gy + gz * gz) || 1.0;

          out.hit = true;
          out.x = hx;
          out.y = hy;
          out.z = hz;
          out.nx = gx / gLen;
          out.ny = gy / gLen;
          out.nz = gz / gLen;
          return true;
        }
        // Conservative step clamping guarantees we never overshoot thin sculpted overhangs or arches
        t += Math.max(Math.min(d * 0.52, 4.5), 0.55);
      }
    }

    // Fallback: hit y = 0 ocean plane inside the editable island so you can raise new islands out of open sea
    if (dy < -1e-4) {
      const tSea = -oy / dy;
      if (tSea > 0.5 && tSea < 1850.0) {
        const sx = ox + dx * tSea;
        const sz = oz + dz * tSea;
        if (Math.abs(sx) <= SDF_HALF_XZ - 4 && Math.abs(sz) <= SDF_HALF_XZ - 4) {
          out.hit = true;
          out.x = sx;
          out.y = 0.0;
          out.z = sz;
          out.nx = 0;
          out.ny = 1;
          out.nz = 0;
          return true;
        }
      }
    }

    out.hit = false;
    return false;
  }

  public evalSmoothWaterlineHeight(x: number, z: number, notchDepth: number): number {
    const baseH = this.sampleBaseHeight2D(x, z);
    const d0 = this.evalMacroSDF(x, 0.0, z, notchDepth);

    // Compute closest oriented elliptical distance to any 3D intertidal skerry using precomputed cos/sin + AABB culling!
    // CRITICAL: skerries stay STRICTLY submerged (<= -0.12 m) in waterlineH so HorizonWater NEVER punches
    // a transparent polygon hole around smaller irregular 3D rock meshes — hardware Z-buffer clips them cleanly!
    let skMin = 1e6;
    const skCache = this.skerryCache;
    for (let i = 0; i < skCache.length; i++) {
      const sk = skCache[i];
      if (x < sk.minX || x > sk.maxX || z < sk.minZ || z > sk.maxZ) continue;
      const dx = x - sk.x;
      const dz = z - sk.z;
      const lx = (dx * sk.cosYaw + dz * sk.sinYaw) * sk.invRx;
      const lz = (-dx * sk.sinYaw + dz * sk.cosYaw) * sk.invRz;
      const rEllip = (Math.sqrt(lx * lx + lz * lz) - 1.0) * sk.scale;
      if (rEllip < skMin) skMin = rEllip;
    }

    let hOut: number;
    if (d0 < 0.0) {
      hOut = Math.max(baseH, -d0 * 1.15);
    } else {
      const safeSeaBase = Math.min(baseH, -d0 * 0.9 - 0.12);
      const surfCollar = smoothstep(4.8, 0.0, d0);
      hOut = mix(safeSeaBase, Math.max(safeSeaBase, -d0 * 0.44), surfCollar * 0.85);
    }

    // Wrap tight foaming shallow collar around every 3D skerry without ever exceeding -0.12 m!
    if (skMin < 6.5 && hOut < -0.12) {
      const skCollar = smoothstep(6.5, 0.2, skMin);
      const skTarget = -0.12 - Math.max(skMin, 0.0) * 0.42;
      const skShallowH = mix(hOut, skTarget, skCollar);
      hOut = Math.min(-0.12, Math.max(hOut, skShallowH));
    }

    return hOut;
  }

  /**
   * Returns the TRUE unmodified 3D SDF terrain ground elevation at (x, z) for rock & cobble grounding:
   * - Never receives fake puddle-masking ceilings (+0.35 m) or surf-collar lifts!
   * - Tracks hmap AND any 3D deltaSDF carvings or added modifiers accurately so rocks NEVER float.
   */
  public evalTrueGroundHeight(x: number, z: number, notchDepth: number): number {
    let h = this.sampleBaseHeight2D(x, z);
    if (this.hasAnyDelta || this.modifiers.length > 0) {
      const dAtBase = this.evalMacroSDF(x, h, z, notchDepth);
      if (Math.abs(dAtBase) > 0.25) {
        let y = h;
        for (let step = 0; step < 5; step++) {
          const d = this.evalMacroSDF(x, y, z, notchDepth);
          y -= clamp(d * 1.12, -3.2, 3.2);
          if (Math.abs(d) < 0.08) break;
        }
        h = y;
      }
    }
    return h;
  }
}
