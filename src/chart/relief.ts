/** The relief of a sea chart, and what is drawn from it: lines of equal height and the distance to the coast. */
const N = 180;
/** Metres from the middle of a chart to its sides. */
export const HALF = 900;
const SEA = 60;
const STEP = (2 * HALF) / (N - 1);

export type Line = Float32Array; // x, z, x, z, ...

export interface Relief {
  /** Metres over the sea. */
  height: Float32Array;
  /** Metres to the coast, for the sea; 0 on land. */
  offing: Float32Array;
}

export async function loadRelief(url: string): Promise<Relief> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
  const bytes = new Uint8Array(await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  const height = Float32Array.from(bytes, (b) => (b < SEA ? (b - SEA) / 3 : b - SEA + 0.01));
  return { height, offing: findOffing(height) };
}

/** Two sweeps over the grid, each cell looking at the neighbours already done. */
function findOffing(height: Float32Array): Float32Array {
  const d = Float32Array.from(height, (h) => (h > 0 ? 0 : 1e6));
  const slant = Math.SQRT2 * STEP;
  const look = (k: number, i: number, di: number, dj: number): void => {
    if (i + di < 0 || i + di >= N) return;
    const o = k + dj * N + di;
    if (o >= 0 && o < d.length) d[k] = Math.min(d[k], d[o] + (di && dj ? slant : STEP));
  };
  for (let k = 0; k < d.length; k++) for (const [di, dj] of [[-1, 0], [0, -1], [-1, -1], [1, -1]]) look(k, k % N, di, dj);
  for (let k = d.length - 1; k >= 0; k--) for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [-1, 1]]) look(k, k % N, di, dj);
  return d;
}

export function sample(field: Float32Array, x: number, z: number): number {
  const u = Math.min(N - 1.001, Math.max(0, (x + HALF) / STEP));
  const v = Math.min(N - 1.001, Math.max(0, (z + HALF) / STEP));
  const [i, j] = [Math.floor(u), Math.floor(v)];
  const [a, b] = [u - i, v - j];
  const k = j * N + i;
  return (field[k] * (1 - a) + field[k + 1] * a) * (1 - b) + (field[k + N] * (1 - a) + field[k + N + 1] * a) * b;
}

/** Lines along which a field has a value, each from end to end. */
export function linesAt(field: Float32Array, value: number): Line[] {
  // Where the line crosses the sides of the cells. A side: its first point, times two, plus one if it goes down.
  const at = new Map<number, [number, number]>();
  const next = new Map<number, number[]>();
  const cross = (a: number, b: number, side: number): number => {
    if (!at.has(side)) {
      const t = (value - field[a]) / (field[b] - field[a]);
      const down = side & 1;
      at.set(side, [-HALF + ((a % N) + (down ? 0 : t)) * STEP, -HALF + (Math.floor(a / N) + (down ? t : 0)) * STEP]);
      next.set(side, []);
    }
    return side;
  };
  for (let j = 0; j < N - 1; j++) {
    for (let i = 0; i < N - 1; i++) {
      const k = j * N + i;
      const [a, b, c, d] = [field[k] < value, field[k + 1] < value, field[k + N + 1] < value, field[k + N] < value];
      if (a === b && b === c && c === d) continue;
      const ends: number[] = [];
      if (a !== b) ends.push(cross(k, k + 1, k * 2));
      if (b !== c) ends.push(cross(k + 1, k + N + 1, (k + 1) * 2 + 1));
      if (c !== d) ends.push(cross(k + N, k + N + 1, (k + N) * 2));
      if (d !== a) ends.push(cross(k, k + N, k * 2 + 1));
      for (let e = 0; e + 1 < ends.length; e += 2) {
        next.get(ends[e])!.push(ends[e + 1]);
        next.get(ends[e + 1])!.push(ends[e]);
      }
    }
  }
  const lines: Line[] = [];
  const seen = new Set<number>();
  const follow = (from: number): void => {
    const points: number[] = [];
    let now: number | undefined = from;
    while (now !== undefined) {
      seen.add(now);
      points.push(...at.get(now)!);
      now = next.get(now)!.find((n) => !seen.has(n));
    }
    if (next.get(from)!.length === 2 && points.length > 8) points.push(points[0], points[1]);
    if (points.length > 8) lines.push(rounded(rounded(points)));
  };
  // Those that end at the rim first, and then the closed ones.
  for (const [side, n] of next) if (n.length === 1 && !seen.has(side)) follow(side);
  for (const side of next.keys()) if (!seen.has(side)) follow(side);
  return lines;
}

/** Cuts the corners once. */
function rounded(p: ArrayLike<number>): Line {
  const out: number[] = [p[0], p[1]];
  for (let i = 0; i + 3 < p.length; i += 2) {
    out.push(p[i] * 0.75 + p[i + 2] * 0.25, p[i + 1] * 0.75 + p[i + 3] * 0.25, p[i] * 0.25 + p[i + 2] * 0.75, p[i + 1] * 0.25 + p[i + 3] * 0.75);
  }
  out.push(p[p.length - 2], p[p.length - 1]);
  return Float32Array.from(out);
}
