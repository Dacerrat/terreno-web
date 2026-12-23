/**
 * Layered coastal rock: steep beds of quartzite and slate cut by joints, like the cliffs of western Asturias.
 *
 * One description serves the terrain field and the shader. The field pushes every bed and block in or out
 * (`bedRelief`); the mesh stores the bed coordinates of each vertex (`bedCoords`) and the shader derives the
 * same beds from them, so the colour of a slab always matches its edges.
 */
export const BED_THICKNESS = 5.0; // mean, metres

// Beds run north-east (37 deg from east; +x east, -z north) and stand 78 deg steep.
const NX = 0.5888;
const NY = 0.2079;
const NZ = 0.7815;
const TX = 0.7986;
const TZ = -0.6018;
const VX = -0.1251;
const VY = 0.9784;
const VZ = -0.166;

export const BED_NORMAL = [NX, NY, NZ] as const;

const fract = (v: number): number => v - Math.floor(v);

/** Random value of a layer index. `hash11` in layeredRock.ts is its twin: tones must follow the relief. */
function hash11(i: number): number {
  let p = fract(i * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

// Bed coordinates are read tens of millions of times while meshing: a table is three times faster than Math.sin.
const WAVE = Float32Array.from({ length: 4097 }, (_, i) => Math.sin((i * Math.PI) / 2048));
function wave(x: number): number {
  const p = x * (2048 / Math.PI);
  const i = Math.floor(p);
  const k = i & 4095;
  return WAVE[k] + (WAVE[k + 1] - WAVE[k]) * (p - i);
}

/**
 * Bed coordinates of a point: `q` counts beds across the strata, `u` runs along them and `v` up their dip
 * (metres). All three are continuous, so they interpolate cleanly over a triangle.
 */
export function bedCoords(x: number, y: number, z: number, out: { q: number; u: number; v: number }): void {
  const s =
    x * NX +
    y * NY +
    z * NZ +
    3.4 * wave(x * 0.0125 + 1.3) +
    2.8 * wave(z * 0.0155 + 0.4) +
    0.8 * wave((x + z) * 0.041) +
    0.7 * wave(y * 0.055 + 2.0);
  const t = s / BED_THICKNESS;
  // From 2.5 m to well over 10 m thick: the slope of this curve stays positive, so beds never fold back.
  out.q = t + 0.3 * wave(t * 0.9 + 0.7) + 0.2 * wave(t * 1.9 + 2.0) + 0.07 * wave(t * 4.3 + 1.9);
  out.u = x * TX + z * TZ + 0.9 * wave(y * 0.09 + s * 0.13);
  out.v = x * VX + y * VY + z * VZ + 0.9 * wave(s * 0.21 + 1.1);
}

/** Hard beds (towards 1) stand out as ribs and are paler; weak ones (towards 0) weather back. */
const hardness = (i: number): number => hash11(i + 0.13);
/** Beds stand out or back in packets of three or four, not one by one: that would look like organ pipes. */
const majorOffset = (i: number): number =>
  1.9 * Math.sin(i * 0.83 + 1.1) * Math.sin(i * 0.37 + 0.4) + 2.4 * (hardness(i) - 0.5) - (hash11(i + 57.3) > 0.86 ? 1.6 : 0);

// What each bed is like, worked out once: a kilometre around the origin crosses about 400 of them.
const BEDS = 1024;
const bedTable = (f: (i: number) => number): Float64Array => Float64Array.from({ length: BEDS }, (_, k) => f(k - BEDS / 2));
const MAJOR = bedTable(majorOffset);
const RAND_A = bedTable((i) => hash11(i + 57.3));
const RAND_B = bedTable((i) => hash11(i + 113.9));

/**
 * How far the rock stands out (+) or has been lost (-) at those coordinates, metres. `fine` (0-1) adds the small
 * steps that only a mesh under a metre can show.
 */
export function bedRelief(q: number, u: number, v: number, fine: number): number {
  const i = Math.floor(q);
  const f = q - i;
  const k = Math.min(BEDS - 2, Math.max(0, i + BEDS / 2));
  const r2 = RAND_A[k];
  const r3 = RAND_B[k];
  // Each slab leans out towards its upper face, so it ends in a sharp step over the next one.
  let d = MAJOR[k] + (f - 0.5) * (0.5 + 1.7 * r2);
  if (f > 0.95) {
    const t = (f - 0.95) / 0.05;
    d += (MAJOR[k + 1] - 0.5 * (0.5 + 1.7 * RAND_A[k + 1]) - d) * t * t * (3 - 2 * t);
  }
  // Joints cut each bed into blocks, and some blocks have already fallen.
  const iu = Math.floor(u / (5 + 9 * r2) + r3 * 7.3);
  const iv = Math.floor(v / (5 + 12 * r3) + r2 * 5.1);
  const rb = hash11(iu * 7.13 + iv * 3.71 + i * 1.37);
  d += rb > 0.62 ? (-2.6 * (rb - 0.62)) / 0.38 : 0.9 * (rb - 0.3);
  // Fractures across the beds shift whole stretches at once and leave ledges.
  const shelf = Math.floor((v + 0.35 * u) / 14.5 + 0.6 * wave(q * 0.4));
  d += 1.5 * (hash11(shelf + 301.7) - 0.5);
  if (fine > 0) {
    const m = Math.floor(q * 3 + 0.4 * wave(v * 0.21));
    d += 1.0 * fine * (hash11(m + 401.3) - 0.5);
    const ju = Math.floor(u / 2.4 + m * 0.37);
    const jv = Math.floor(v / 3.1 + m * 0.61);
    d += 0.8 * fine * (hash11(ju * 5.3 + jv * 2.9 + m * 1.7) - 0.5);
  }
  // Some stretches of wall are worn smooth, others stand in bold ribs.
  const wear = wave(u * 0.083 + 1.7 * wave(v * 0.061 + 0.8)) + wave(q * 0.47 + v * 0.052 + 1.5 * wave(u * 0.047 + 2.1));
  return d * (0.88 + 0.27 * wear);
}
