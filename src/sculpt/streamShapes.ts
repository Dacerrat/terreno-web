import { SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import { bumps, clamp, lerp, ramp } from './geology.js';
import { LEAP, luck, pondCells, type Station, STEP, type Stream } from './streams.js';

/** Metres between points of the surface: a whole number of them fits in each cell of the ground's grid. */
const CELL = SDF_WORLD_XZ / (SDF_HMAP_RES - 1);
const FINE = CELL / 4;
const SIDE = 4096;
const GRAVITY = 9.8;

/** The surface of pools and shallows. */
export interface Sheet {
  position: Float32Array;
  normal: Float32Array;
  /** Metres a second eastwards and southwards, foam and turmoil (0-1). */
  flow: Float32Array;
  /** Depth, and metres of water run since the last fall. */
  water: Float32Array;
  index: Uint32Array;
}

/** Falling water: many threads side by side, each a strip that turns to face whoever looks. */
export interface Threads {
  /** Middle of the strip. */
  position: Float32Array;
  going: Float32Array;
  /** Which edge (-1, 1), seconds since the lip, chance and width. */
  thread: Float32Array;
  /** How much of it is left. */
  body: Float32Array;
  index: Uint32Array;
}

/** Where falling water lands. */
export interface Splash {
  x: number;
  y: number;
  z: number;
  /** Which way it was going. */
  dx: number;
  dz: number;
  drop: number;
  wide: number;
}

/** A stone in the bed or on its banks. */
export interface StreamStone {
  x: number;
  /** Ground it lies on. */
  y: number;
  z: number;
  size: number;
  chance: number;
}

export interface StreamShapes {
  sheet: Sheet;
  threads: Threads;
  splashes: Splash[];
  stones: StreamStone[];
}

/** What a stretch of a stream is like, beyond its stations. */
interface Course {
  st: Station[];
  tx: Float32Array;
  tz: Float32Array;
  /** Metres to the next lip, metres from the last fall, and how high that one was. */
  toLip: Float32Array;
  since: Float32Array;
  drop: Float32Array;
}

function courseOf({ stations: st }: Stream): Course {
  const n = st.length;
  const c: Course = { st, tx: new Float32Array(n), tz: new Float32Array(n), toLip: new Float32Array(n).fill(99), since: new Float32Array(n).fill(99), drop: new Float32Array(n) };
  for (let i = 0; i < n; i++) {
    const [a, b] = [st[Math.max(0, i - 1)], st[Math.min(n - 1, i + 1)]];
    const len = Math.hypot(b.x - a.x, b.z - a.z) || 1;
    c.tx[i] = (b.x - a.x) / len;
    c.tz[i] = (b.z - a.z) / len;
  }
  let d = 99;
  for (let i = n - 1; i >= 0; i--) {
    d = st[i].fall === 1 || (i < n - 1 && st[i].level - st[i + 1].level > 0.12) ? 0 : d + STEP;
    c.toLip[i] = d;
  }
  d = 99;
  let drop = 0;
  let lip = 0;
  for (let i = 0; i < n; i++) {
    if (st[i].fall !== 2 && i > 0 && st[i - 1].fall !== 0) {
      drop = lip - st[i].level;
      d = 0;
    } else if (i > 0 && st[i].fall !== 2 && st[i - 1].level - st[i].level > 0.12) {
      drop = st[i - 1].level - st[i].level;
      d = 0;
    } else d += STEP;
    if (st[i].fall === 1) lip = st[i].level;
    c.since[i] = d;
    c.drop[i] = drop;
  }
  return c;
}

/** Many small ones and few large. */
const sizeOf = (min: number, max: number, chance: number): number => Math.min(max, min * Math.pow(1 - chance * 0.995, -1 / 2.1));

function layStones(c: Course, seed: number, ground: (x: number, z: number) => number, out: StreamStone[]): void {
  const { st } = c;
  const put = (i: number, along: number, off: number, size: number, chance: number): void => {
    const x = st[i].x + c.tx[i] * along - c.tz[i] * off;
    const z = st[i].z + c.tz[i] * along + c.tx[i] * off;
    const y = ground(x, z);
    // On a steep side it would hang in the air.
    const lean = Math.hypot(ground(x + 0.5, z) - ground(x - 0.5, z), ground(x, z + 0.5) - ground(x, z - 0.5));
    if (y < st[i].floor - 0.35 || lean > 1.5 || (lean > 0.9 && size > 0.6)) return;
    out.push({ x, y, z, size, chance });
  };
  for (let i = 0; i < st.length; i++) {
    const s = st[i];
    if (s.fall === 2 || s.pond || s.level < 0.15) continue;
    const r = (k: number): number => luck(i * 31 + k, seed);
    if (s.fall === 1) {
      const drop = Math.min(3, s.level - st[Math.min(st.length - 1, i + 1)].level);
      // The step stands because of the boulders that hold it.
      const big = 0.34 + 0.2 * drop + s.half * 0.12;
      for (const side of [-1, 1]) {
        put(i, r(1) * 0.7 - 0.2, side * s.half * (0.95 + 0.3 * r(side + 3)), big * (0.8 + 0.9 * r(side + 5)), r(side + 7));
        if (r(side + 9) < 0.6) put(i, r(side + 11) - 0.2, side * (s.half + 0.5 + 0.5 * r(side + 13)), big * (0.6 + 0.8 * r(side + 15)), r(side + 17));
      }
      const across = Math.round(s.half * 1.1 * r(20) + 0.35);
      for (let k = 0; k < across; k++) put(i, 0.1 + 0.4 * r(21 + k), (r(24 + k) - 0.5) * 1.5 * s.half, big * (0.45 + 0.5 * r(27 + k)), r(30 + k));
      continue;
    }
    for (const side of [-1, 1]) {
      if (r(side + 41) < 0.62) put(i, (r(side + 43) - 0.5) * STEP, side * (s.half * (0.82 + 0.34 * r(side + 45)) + 0.1), sizeOf(0.17, 0.95, r(side + 47)), r(side + 49));
      if (r(side + 51) < 0.4) put(i, (r(side + 53) - 0.5) * STEP, side * (s.half + 0.7 * r(side + 55)), sizeOf(0.13, 0.6, r(side + 57)), r(side + 59));
    }
    // Shallows between two pools are full of them.
    const shallow = c.toLip[i] > 3 && c.since[i] > 4 ? 0.75 : 0.28;
    for (let k = 0; k < 2; k++) if (r(61 + k) < shallow) put(i, (r(63 + k) - 0.5) * STEP, (r(65 + k) - 0.5) * 1.7 * s.half, sizeOf(0.16, 0.7, r(67 + k)), r(69 + k));
  }
}

/** Drops threads of water from each lip and lets them fall, slide and bounce over the rock until they reach the next pool. */
function fallFrom(c: Course, i: number, seed: number, ground: (x: number, z: number) => number, out: { points: number[][]; chance: number; width: number }[], splashes: Splash[]): void {
  const { st } = c;
  const lip = st[i];
  let m = i + 1;
  while (m < st.length - 1 && st[m].fall === 2) m++;
  const foot = st[m];
  const drop = lip.level - foot.level;
  const next = st[i + 1];
  const len = Math.hypot(next.x - lip.x, next.z - lip.z) || 1;
  const [tx, tz] = [(next.x - lip.x) / len, (next.z - lip.z) / len];
  const count = Math.round(clamp(lip.half * 2 * (2.7 + Math.min(drop, 4) * 0.3), 4, 42));
  const dt = drop < 1.2 ? 0.035 : drop < 14 ? 0.05 : 0.065;
  const steps = 110 + Math.round(drop * 3);
  let [ex, ez, landed] = [0, 0, 0];
  const hits: Splash[] = [];
  for (let k = 0; k < count; k++) {
    const r = (q: number): number => luck(i * 97 + k * 13 + q, seed + 77);
    const u = clamp((((k + 0.5) / count) * 2 - 1) * 0.94 + (r(1) - 0.5) * (3 / count), -1, 1);
    const off = u * lip.half * 0.96;
    // It does not come over the whole edge alike: here a jet, there bare rock.
    if (count > 5 && bumps(off + lip.x, lip.z, 0.8, 3) + 0.5 * bumps(off + lip.x, lip.z, 0.33, 8) < -0.3) continue;
    let x = lip.x + tx * (0.1 + 0.25 * r(2)) - tz * off;
    let z = lip.z + tz * (0.1 + 0.25 * r(2)) + tx * off;
    let y = Math.max(lip.level + 0.03 - u * u * 0.05, ground(x, z) + 0.05);
    const pace = (0.75 + 0.7 * r(3)) * (1 + 0.16 * Math.sqrt(lip.half));
    let vx = tx * pace - tz * (r(4) - 0.5 + u * 0.3) * 0.5;
    let vz = tz * pace + tx * (r(4) - 0.5 + u * 0.3) * 0.5;
    let vy = 0;
    const points: number[][] = [[x - tx * 0.35, y + 0.02, z - tz * 0.35, 0]];
    let t = 0;
    let hit = false;
    for (let n = 0; n < steps; n++) {
      t += dt;
      vy -= GRAVITY * dt;
      // Kept over its bed, or it would wander off across the rock.
      let near = foot;
      let least = Infinity;
      for (let q = i; q <= m; q++) {
        const d = Math.hypot(st[q].x - x, st[q].z - z);
        if (d < least) [least, near] = [d, st[q]];
      }
      const stray = Math.max(0, least - near.half * 1.1) * 5 * dt;
      if (stray > 0) {
        vx += ((near.x - x) / least) * stray;
        vz += ((near.z - z) / least) * stray;
      }
      x += vx * dt;
      y += vy * dt;
      z += vz * dt;
      const f = ground(x, z) + 0.06;
      if (y < f) {
        const e = 0.35;
        const [gx, gz] = [(ground(x + e, z) - ground(x - e, z)) / (2 * e), (ground(x, z + e) - ground(x, z - e)) / (2 * e)];
        const one = 1 / Math.sqrt(1 + gx * gx + gz * gz);
        const [nx, ny, nz] = [-gx * one, one, -gz * one];
        const into = Math.min(0, vx * nx + vy * ny + vz * nz);
        if (into < -3.2 && !hit && y > foot.level + 1.2 && r(7) < 0.35) {
          hit = true;
          hits.push({ x, y: f, z, dx: vx * 0.1, dz: vz * 0.1, drop: Math.min(4, (into * into) / 20), wide: 0.5 });
        }
        vx -= nx * into * 1.12;
        vy -= ny * into * 1.12;
        vz -= nz * into * 1.12;
        const rub = Math.exp(-dt * 1.5);
        vx *= rub;
        vy *= rub;
        vz *= rub;
        // Up out of the rock, the short way.
        y += (f - y) * Math.max(0.35, ny);
        x += nx * (f - y) * 0.3;
        z += nz * (f - y) * 0.3;
      }
      points.push([x, y, z, t]);
      if (y < foot.level - 0.12) break;
      if (n > 12 && Math.hypot(vx, vy, vz) < 0.35) break;
    }
    if (points.length < 3) continue;
    const end = points[points.length - 1];
    if (end[1] < foot.level + 0.5) {
      ex += end[0];
      ez += end[2];
      landed++;
    }
    out.push({ points, chance: r(9), width: (0.2 + 0.3 * r(10)) * (0.85 + 0.16 * Math.sqrt(lip.half * 2)) });
  }
  if (landed > 0) splashes.push({ x: ex / landed, y: foot.level, z: ez / landed, dx: tx, dz: tz, drop, wide: lip.half * 2 });
  splashes.push(...hits.slice(0, 5));
}

/** Everything there is to draw of the streams, from their stations and the ground they run over. */
export function shapeStreams(streams: Stream[], hmap: Float32Array, ground: (x: number, z: number) => number): StreamShapes {
  const courses = streams.map(courseOf);
  const seedOf = (s: Stream): number => Math.round(s.spring.x * 7 + s.spring.z * 13);
  const stones: StreamStone[] = [];
  const strands: { points: number[][]; chance: number; width: number }[] = [];
  const splashes: Splash[] = [];

  // Points of the surface: the station each one belongs to, across every stream.
  const at = new Map<number, number>();
  const owner: number[] = [];
  const station: number[] = [];
  const gap: number[] = [];
  const keys: number[] = [];
  const claim = (key: number, c: number, i: number, d: number): void => {
    const k = at.get(key);
    if (k === undefined) {
      at.set(key, keys.length);
      keys.push(key);
      owner.push(c);
      station.push(i);
      gap.push(d);
    } else if (d < gap[k]) {
      owner[k] = c;
      station[k] = i;
      gap[k] = d;
    }
  };
  courses.forEach((c, n) => {
    c.st.forEach((s, i) => {
      // Out at sea there is nothing of it to be seen.
      if (s.fall === 2 || s.pond || (s.level < 0.1 && s.floor < -0.5)) return;
      const reach = s.half + (c.toLip[i] < STEP * 1.5 ? 0.45 : 1.3);
      const [a0, a1, b0, b1] = [s.x - reach, s.x + reach, s.z - reach, s.z + reach].map((v, k) => (k % 2 ? Math.floor((v + SDF_HALF_XZ) / FINE) : Math.ceil((v + SDF_HALF_XZ) / FINE)));
      for (let b = b0; b <= b1; b++) {
        for (let a = a0; a <= a1; a++) {
          const d = Math.hypot(-SDF_HALF_XZ + a * FINE - s.x, -SDF_HALF_XZ + b * FINE - s.z);
          // Where two streams meet, the wider one has it.
          if (d < reach) claim(b * SIDE + a, n, i, d - s.half * 0.35);
        }
      }
    });
    layStones(c, seedOf(streams[n]), ground, stones);
    c.st.forEach((s, i) => {
      if (s.fall === 1 && i < c.st.length - 1) fallFrom(c, i, seedOf(streams[n]), ground, strands, splashes);
    });
  });
  const N = SDF_HMAP_RES;
  const ponds = new Map<number, number>();
  for (const [k, level] of pondCells(hmap, streams)) {
    const [a, b] = [(k % N) * 4, Math.floor(k / N) * 4];
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) ponds.set((b + j) * SIDE + a + i, level);
  }
  for (const key of ponds.keys()) claim(key, -1, 0, 0.4);

  const count = keys.length;
  const position = new Float32Array(count * 3);
  const normal = new Float32Array(count * 3);
  const flow = new Float32Array(count * 4);
  const water = new Float32Array(count * 2);
  const deepest = new Float32Array(count);
  for (let v = 0; v < count; v++) {
    const [a, b] = [keys[v] % SIDE, Math.floor(keys[v] / SIDE)];
    const [x, z] = [-SDF_HALF_XZ + a * FINE, -SDF_HALF_XZ + b * FINE];
    let y: number;
    if (owner[v] < 0) {
      y = ponds.get(keys[v])!;
      water[v * 2 + 1] = 40;
    } else {
      const c = courses[owner[v]];
      const i = station[v];
      const s = c.st[i];
      const along = (x - s.x) * c.tx[i] + (z - s.z) * c.tz[i];
      const off = -(x - s.x) * c.tz[i] + (z - s.z) * c.tx[i];
      const u = clamp(off / s.half, -1.3, 1.3);
      const side = c.st[clamp(i + (along > 0 ? 1 : -1), 0, c.st.length - 1)];
      y = side.fall !== 2 && Math.abs(side.level - s.level) < LEAP ? lerp(s.level, side.level, clamp(Math.abs(along) / STEP, 0, 0.5)) : s.level;
      const to = Math.max(0, c.toLip[i] - along);
      const from = Math.max(0, c.since[i] + along);
      const drop = c.drop[i];
      // It sinks a little as it gathers speed towards the edge, and heaps up in the middle where it comes down.
      const rush = Math.exp(-to / 1.5);
      y += -0.07 * Math.exp(-to / 0.45) + 0.05 * Math.sqrt(Math.max(0, drop)) * Math.exp(-from / 0.8) * (1 - u * u * 0.6);
      const lean = Math.max(0, c.st[Math.max(0, i - 1)].level - c.st[Math.min(c.st.length - 1, i + 1)].level) / (2 * STEP);
      const chatter = c.toLip[i] > 3 && c.since[i] > 4 ? ramp(0.004, 0.07, lean) : 0;
      const pace = (0.28 + 1.5 * rush + 0.75 * Math.exp(-from / 1.6) * Math.min(1, drop) + chatter * 1.1) * (1 - 0.72 * Math.min(1, u * u));
      // Drawn in towards the lip, pushed apart below a fall.
      const pull = off * (-0.45 * rush + 0.5 * Math.exp(-from / 1.2) * Math.min(1, drop));
      flow[v * 4] = c.tx[i] * pace - c.tz[i] * pull;
      flow[v * 4 + 1] = c.tz[i] * pace + c.tx[i] * pull;
      const reach = 0.8 + 1.25 * Math.sqrt(Math.max(0, drop));
      const boil = Math.min(1, 0.34 + 0.5 * drop) * Math.exp(-from / reach) * (1 - 0.45 * Math.min(1, u * u));
      flow[v * 4 + 2] = Math.min(1, boil + 0.22 * rush + 0.34 * chatter);
      flow[v * 4 + 3] = Math.min(1, boil * 1.2 + 0.25 * rush + 0.4 * chatter);
      water[v * 2 + 1] = Math.min(60, from);
    }
    position.set([x, y, z], v * 3);
    normal[v * 3 + 1] = 1;
    water[v * 2] = y - ground(x, z);
    if (owner[v] >= 0) deepest[v] = courses[owner[v]].st[station[v]].level - courses[owner[v]].st[station[v]].floor + 0.3;
  }

  // Around a stone that stands out the water parts, and closes again in a white tail.
  for (const s of stones) {
    if (s.size < 0.2) continue;
    const reach = s.size * 3.4 + 0.4;
    const [a0, a1, b0, b1] = [s.x - reach, s.x + reach, s.z - reach, s.z + reach].map((v, k) => (k % 2 ? Math.floor((v + SDF_HALF_XZ) / FINE) : Math.ceil((v + SDF_HALF_XZ) / FINE)));
    const mid = at.get(Math.round((s.z + SDF_HALF_XZ) / FINE) * SIDE + Math.round((s.x + SDF_HALF_XZ) / FINE));
    if (mid === undefined || s.y + s.size * 0.42 < position[mid * 3 + 1]) continue;
    const [vx, vz] = [flow[mid * 4], flow[mid * 4 + 1]];
    const pace = Math.hypot(vx, vz);
    if (pace < 0.12) continue;
    const [dx, dz] = [vx / pace, vz / pace];
    const force = Math.min(1, pace / 1.1);
    for (let b = b0; b <= b1; b++) {
      for (let a = a0; a <= a1; a++) {
        const v = at.get(b * SIDE + a);
        if (v === undefined) continue;
        const [px, pz] = [position[v * 3] - s.x, position[v * 3 + 2] - s.z];
        const behind = (px * dx + pz * dz) / s.size;
        const beside = (-px * dz + pz * dx) / s.size;
        const tail = behind > -0.3 ? Math.exp(-Math.max(0, behind - 0.2) / 1.1) * Math.exp(-(beside * beside) / (0.22 + 0.1 * Math.max(0, behind))) : 0;
        const front = behind < 0.2 && behind > -1.1 ? Math.exp(-((behind + 0.55) ** 2) / 0.05 - (beside * beside) / 0.3) : 0;
        flow[v * 4 + 2] = Math.min(1, flow[v * 4 + 2] + (tail * 0.75 + front * 0.4) * force);
        flow[v * 4 + 3] = Math.min(1, flow[v * 4 + 3] + tail * 0.6 * force);
        position[v * 3 + 1] += (front * 0.07 - tail * 0.03) * force;
        const turn = Math.exp(-(behind * behind) / 0.8 - (beside * beside) / 0.7) * pace * 0.8 * Math.sign(beside);
        flow[v * 4] -= dz * turn;
        flow[v * 4 + 1] += dx * turn;
      }
    }
  }

  const index: number[] = [];
  for (let v = 0; v < count; v++) {
    const [r, d, x] = [at.get(keys[v] + 1), at.get(keys[v] + SIDE), at.get(keys[v] + SIDE + 1)];
    if (r === undefined || d === undefined || x === undefined) continue;
    const y = [v, r, d, x].map((k) => position[k * 3 + 1]);
    if (Math.max(...y) - Math.min(...y) > 0.17) continue;
    // Beside a drop there may be nothing under it.
    if ([v, r, d, x].some((k) => owner[k] >= 0 && water[k * 2] > deepest[k])) continue;
    if (Math.max(water[v * 2], water[r * 2], water[d * 2], water[x * 2]) < 0) continue;
    index.push(v, d, r, r, d, x);
    const [gx, gz] = [(y[1] + y[3] - y[0] - y[2]) / (2 * FINE), (y[2] + y[3] - y[0] - y[1]) / (2 * FINE)];
    for (const k of [v, r, d, x]) {
      normal[k * 3] -= gx * 0.25;
      normal[k * 3 + 2] -= gz * 0.25;
    }
  }

  const points = strands.reduce((s, t) => s + t.points.length, 0);
  const threads: Threads = {
    position: new Float32Array(points * 6),
    going: new Float32Array(points * 6),
    thread: new Float32Array(points * 8),
    body: new Float32Array(points * 2),
    index: new Uint32Array(Math.max(0, points - strands.length) * 6),
  };
  let p = 0;
  let q = 0;
  for (const { points: line, chance, width } of strands) {
    line.forEach(([x, y, z, t], n) => {
      const [a, b] = [line[Math.max(0, n - 1)], line[Math.min(line.length - 1, n + 1)]];
      const share = n / (line.length - 1);
      for (const edge of [0, 1]) {
        const v = p + edge;
        threads.position.set([x, y, z], v * 3);
        threads.going.set([b[0] - a[0], b[1] - a[1], b[2] - a[2]], v * 3);
        threads.thread.set([edge * 2 - 1, t, chance, width * (1 + Math.min(0.9, t * 0.5))], v * 4);
        threads.body[v] = ramp(0, 0.12, share) * ramp(1.02, 0.9, share) * (1 - 0.3 * share);
      }
      if (n < line.length - 1) threads.index.set([p, p + 2, p + 1, p + 1, p + 2, p + 3], q++ * 6);
      p += 2;
    });
  }
  return { sheet: { position, normal, flow, water, index: new Uint32Array(index) }, threads, splashes, stones };
}
