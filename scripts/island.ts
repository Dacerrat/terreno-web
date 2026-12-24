import { bumps, clamp, distanceTo, type Ground, heightAt, lerp, ramp, weather, wobble } from '../src/sculpt/geology.js';

/**
 * Wild Island: the invented map. A small island drawn by hand and then left to the rain and the sea: a cove open to the
 * evening sun, a peak behind it, a tarn whose stream falls on the beach, and a different kind of shore on every side.
 * Metres; +x east, -z north.
 */
type Point = readonly [x: number, z: number];

/** Shore, clockwise from the tip of the northern horn. */
const SHORE: Point[] = [
  [-205, -146], [-196, -168], [-158, -186], [-112, -198], [-74, -214], [-26, -232], [34, -236], [82, -222], [128, -226], [168, -198],
  [204, -156], [214, -104], [236, -58], [222, -10], [238, 44], [226, 96], [192, 142], [170, 188], [118, 206], [72, 230], [18, 224], [-34, 238],
  [-92, 226], [-138, 232], [-176, 214], [-190, 190], [-172, 172], [-128, 160], [-92, 142], [-60, 116], [-34, 96], [-18, 70], [-10, 44], [-8, 16],
  [-16, -14], [-34, -44], [-62, -72], [-98, -96], [-140, -112], [-182, -122],
];
/** Where the cove's beach lies, and how far its stones reach. */
const COVE: Point = [-22, 28];
const PEAK: Point = [104, -98];

/** Crests: where they run, metres they stand above the ground around, and how wide they are. */
const CRESTS: { path: Point[]; up: number[]; wide: number[] }[] = [
  { path: [PEAK, [56, -132], [-6, -152], [-74, -154], [-140, -150], [-196, -150]], up: [82, 56, 38, 27, 14, 2], wide: [92, 74, 60, 48, 40, 34] },
  { path: [PEAK, [150, -56], [176, -4], [180, 60], [150, 122]], up: [82, 47, 33, 24, 8], wide: [92, 72, 64, 58, 52] },
  { path: [PEAK, [96, -60], [76, -40]], up: [82, 40, 14], wide: [92, 46, 30] },
];
/** The valley of the stream: height of its floor along the way, and half its width. */
const VALLEY: { path: Point[]; floor: number[]; wide: number[] } = {
  path: [[122, 16], [98, 2], [72, 0], [48, 9], [33, 15], [27, 17], [4, 26]], floor: [70, 51, 46.8, 46.9, 46.4, 10, 3], wide: [30, 40, 48, 30, 16, 15, 34],
};
/** The point of the valley where it ends in the air, and how far down the water falls. */
const LIP = 4;
const TARN = { at: [72, 0] as Point, r: 25, deep: 4.2 };

/** Narrow inlets that the sea has cut into the land along a weak bed, each with its handful of stones at the end. */
const INLETS: { path: Point[]; wide: number }[] = [
  { path: [[44, 262], [52, 214], [66, 176]], wide: 9 },
  { path: [[262, 8], [216, 20], [186, 36]], wide: 7.5 },
];
/** A bar of shingle that joins an islet to the island. */
const BAR: { path: Point[]; wide: number } = { path: [[216, 118], [248, 122], [284, 116]], wide: 15 };
/** Bare tors that stand out of the grass. */
const TORS: { at: Point; r: number; up: number }[] = [
  { at: [-52, 168], r: 7, up: 6 }, { at: [-44, 174], r: 4, up: 4 }, { at: [6, 140], r: 9, up: 7 }, { at: [16, 146], r: 5, up: 5 }, { at: [98, 168], r: 7, up: 6 },
  { at: [140, 62], r: 9, up: 8 }, { at: [131, 70], r: 5, up: 6 }, { at: [120, 128], r: 6, up: 5 }, { at: [36, 86], r: 7, up: 6 }, { at: [-112, 194], r: 6, up: 6 }, { at: [150, 100], r: 5, up: 5 },
];

/** Pillars of rock out in the sea. */
const STACKS: { at: Point; r: number; high: number; lean: number }[] = [
  { at: [-243, -158], r: 16, high: 39, lean: 0.3 }, { at: [-222, 204], r: 10, high: 30, lean: 1.8 }, { at: [-244, 188], r: 7, high: 19, lean: 2.9 }, { at: [-262, 206], r: 5, high: 11, lean: 0.8 },
  { at: [262, -188], r: 25, high: 31, lean: 0.6 }, { at: [-6, 268], r: 9, high: 17, lean: 4.1 }, { at: [296, 112], r: 19, high: 25, lean: 5.2 }, { at: [250, -8], r: 6, high: 12, lean: 1.2 }, { at: [-98, -238], r: 7, high: 12, lean: 2.2 },
];

function along(path: readonly Point[], x: number, z: number): { d: number; i: number; t: number } {
  let best = { d: 1e9, i: 0, t: 0 };
  for (let i = 0; i + 1 < path.length; i++) {
    const [ax, az] = path[i];
    const [dx, dz] = [path[i + 1][0] - ax, path[i + 1][1] - az];
    const t = clamp(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0, 1);
    const d = Math.hypot(x - ax - dx * t, z - az - dz * t);
    if (d < best.d) best = { d, i, t };
  }
  return best;
}
const read = (v: number[], a: { i: number; t: number }): number => lerp(v[a.i], v[a.i + 1], a.t);

/** Metres to the shore: positive ashore. */
function ashore(x: number, z: number): number {
  let inside = false;
  let d = 1e9;
  for (let i = 0, j = SHORE.length - 1; i < SHORE.length; j = i++) {
    const [ax, az] = SHORE[i];
    const [bx, bz] = SHORE[j];
    if (az > z !== bz > z && x < ((bx - ax) * (z - az)) / (bz - az) + ax) inside = !inside;
    d = Math.min(d, along([SHORE[j], SHORE[i]], x, z).d);
  }
  return inside ? d : -d;
}

/** The lie of the land before the rain: without gullies, and with the sea at its feet. */
function drawn(x0: number, z0: number): number {
  // No outline is a line that somebody has drawn.
  const [x, z] = [x0 + wobble(x0, z0, 46, 5) * 11 + bumps(x0, z0, 15, 6) * 3.2, z0 + wobble(x0, z0, 46, 8) * 11 + bumps(x0, z0, 15, 9) * 3.2];
  const d = ashore(x, z);
  if (d <= 0) return -d < 1 ? 0 : -1;
  let up = 0;
  for (const c of CRESTS) {
    const a = along(c.path, x, z);
    const r = a.d / read(c.wide, a);
    if (r < 1) up = Math.max(up, read(c.up, a) * Math.pow(1 - r, 1.25));
  }
  // A plateau that leans a little to the south and rolls.
  let y = 39 + wobble(x, z, 150, 11) * 7 + wobble(x, z, 52, 12) * 2.6 - (z + x * 0.3) * 0.016 + up;
  const v = along(VALLEY.path, x, z);
  const [floor, wide] = [read(VALLEY.floor, v), read(VALLEY.wide, v)];
  y = Math.min(y, lerp(floor + Math.pow(v.d / wide, 1.7) * 26, y, ramp(1.1, 2, v.d / wide)));
  // Cliffs all around, some sheer and some as steep slopes with grass on them.
  for (const o of TORS) {
    const r = Math.hypot(x - o.at[0], z - o.at[1]) / (o.r * (1.15 + 0.4 * bumps(x, z, 5, 70)));
    if (r < 1) y += o.up * Math.pow(1 - r * r, 0.6) * (0.8 + 0.6 * bumps(x, z, 3.2, 71));
  }
  const steep = 0.5 + 0.5 * wobble(x, z, 88, 15);
  const horn = ramp(70, 30, Math.hypot(x + 190, z + 148));
  const wall = lerp(lerp(9, 34, ramp(0.25, 0.85, steep)), 7, horn);
  const cliff = y * Math.pow(ramp(0, wall, d), 0.72);
  const shingle = 0.35 + d * 0.105 + Math.max(0, d - 26) * 1.9;
  const bay = ramp(86, 54, Math.hypot(x - COVE[0], z - COVE[1]));
  return lerp(cliff, Math.min(y, shingle), bay);
}

/** Depth of the sea `m` metres off a shore: beaches shelve gently, cliffs stand in deep water. */
function seabed(m: number, beach: number): number {
  const shelf = -0.35 - 0.042 * m - 0.0001 * m * m;
  const drop = -0.9 - 5.2 * (1 - Math.exp(-m / 24)) - 0.034 * m;
  return Math.max(-19, lerp(drop, shelf, beach));
}

export interface Island {
  ground: Ground;
}

/** `w` points a side, `cell` metres apart, centred on the map. */
export function makeIsland(w: number, cell: number): Island {
  const x0 = (-(w - 1) * cell) / 2;
  let g: Ground = { w: Math.ceil(w / 2) + 1, h: Math.ceil(w / 2) + 1, cell: cell * 2, x0, z0: x0, y: new Float32Array((Math.ceil(w / 2) + 1) ** 2) };
  const at = (k: number, on: Ground): Point => [on.x0 + (k % on.w) * on.cell, on.z0 + Math.floor(k / on.w) * on.cell];
  for (let k = 0; k < g.y.length; k++) g.y[k] = drawn(...at(k, g));
  for (const turn of [0, 1]) {
    if (turn === 1) {
      const fine: Ground = { w, h: w, cell, x0, z0: x0, y: new Float32Array(w * w) };
      for (let k = 0; k < fine.y.length; k++) fine.y[k] = heightAt(g, ...at(k, fine));
      g = fine;
    }
    const n = g.y.length;
    const fixed = new Uint8Array(n);
    const steepest = new Float32Array(n);
    const rise = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const [x, z] = at(k, g);
      const bay = ramp(80, 50, Math.hypot(x - COVE[0], z - COVE[1]));
      fixed[k] = g.y[k] <= 0.2 || (bay > 0.5 && g.y[k] < 4) ? 1 : 0;
      const hard = 0.5 + 0.34 * wobble(x, z, 40, 21) + 0.26 * bumps(x, z, 13, 22) + 0.16 * bumps(x, z, 5.5, 23);
      steepest[k] = 0.62 + 2.9 * ramp(0.3, 0.72, hard);
      if (!fixed[k]) g.y[k] += bumps(x, z, 7, 24 + turn) * 0.9 + bumps(x, z, 3.4, 27 + turn) * 0.45;
      rise[k] = 0.16 * ramp(2, 30, g.y[k]);
    }
    weather(g, { fixed, rise, steps: turn === 0 ? 11 : 4, cut: turn === 0 ? 0.13 : 0.1, steepest, soft: turn === 0 ? 0.08 : 0.05 });
  }
  return { ground: finish(g) };
}

/** What the sea does: narrow inlets along the soft beds, a platform of rock, stacks and reefs, and the seabed. */
function finish(g: Ground): Ground {
  const { w, h, cell, y } = g;
  const n = w * h;
  const strike = Math.atan2(0.7815, 0.5888);
  const [cs, sn] = [Math.cos(strike), Math.sin(strike)];
  const xOf = (k: number): number => g.x0 + (k % w) * cell;
  const zOf = (k: number): number => g.z0 + Math.floor(k / w) * cell;
  const beds = (x: number, z: number): number => {
    const across = x * cs + z * sn;
    const down = z * cs - x * sn;
    return bumps(across, down * 0.15, 9, 31) * 0.55 + bumps(across, down * 0.2, 24, 32) * 0.45;
  };
  // Water has sawn through the lip of the valley: it hangs again, over a hollow that the fall has dug.
  const [lx, lz] = VALLEY.path[LIP];
  const [px, pz] = VALLEY.path[LIP - 1];
  const len = Math.hypot(lx - px, lz - pz);
  const [ux, uz] = [(lx - px) / len, (lz - pz) / len];
  for (let k = 0; k < n; k++) {
    const [x, z] = [xOf(k), zOf(k)];
    const past = (x - lx) * ux + (z - lz) * uz + bumps(x, z, 6, 72) * 1.3;
    // From the tarn on: further up the ground is as the rain left it.
    const a = along(VALLEY.path.slice(1, LIP + 1), x, z);
    const [floor, wide] = [read(VALLEY.floor.slice(1), a), read(VALLEY.wide.slice(1), a)];
    if (past < 0.5 && a.d < wide * 1.25 && y[k] > 0) {
      y[k] = Math.max(y[k], lerp(floor - 0.6 + Math.pow(a.d / wide, 1.6) * 15 + bumps(x, z, 5, 73) * 0.7, y[k], ramp(0.8, 1.25, a.d / wide)));
    }
    const aside = Math.abs((x - lx) * uz - (z - lz) * ux);
    if (past > 0 && past < 60 && aside < 40) {
      const hollow = lerp(VALLEY.floor[LIP], 4.2 + aside * 0.1 - past * 0.075, ramp(0, 3.6, past));
      // It opens out towards the beach.
      const half = 8 + past * 0.42;
      y[k] = lerp(Math.min(y[k], hollow), y[k], ramp(half, half + 10, aside + bumps(x, z, 7, 74) * 2.5));
    }
  }
  const toSea = distanceTo(g, (k) => y[k] <= 0.2);
  for (let k = 0; k < n; k++) {
    if (y[k] <= 0.2) continue;
    const [x, z] = [xOf(k), zOf(k)];
    const bay = ramp(92, 62, Math.hypot(x - COVE[0], z - COVE[1]));
    const horn = ramp(74, 40, Math.hypot(x + 190, z + 148));
    const eaten = (1 - bay) * (1 - horn * 0.85) * (7 + 9 * wobble(x, z, 60, 33) + 15 * ramp(0.05, 0.7, beds(x, z)));
    if (toSea[k] >= eaten + 3) continue;
    const foot = lerp(-1.2, 1.3, clamp(toSea[k] / Math.max(eaten, 1), 0, 1)) + bumps(x, z, 4.5, 34) * 0.8;
    y[k] = Math.min(y[k], lerp(foot, y[k], ramp(eaten, eaten + 3, toSea[k])));
  }
  for (let k = 0; k < n; k++) {
    const [x, z] = [xOf(k), zOf(k)];
    for (const i of INLETS) {
      const a = along(i.path, x + bumps(x, z, 11, 81) * 3, z + bumps(x, z, 11, 82) * 3);
      if (a.d > i.wide * 2.2) continue;
      const far = (a.i + a.t) / (i.path.length - 1);
      const wide = i.wide * lerp(1.15, 0.62, far) * (1 + 0.3 * bumps(x, z, 17, 83));
      const floor = lerp(-5, 1.6, Math.pow(far, 1.6)) + bumps(x, z, 4, 84) * 0.4;
      y[k] = Math.min(y[k], lerp(floor, Math.max(y[k], floor), ramp(wide, wide + 4.5, a.d)));
    }
  }
  for (const s of STACKS) {
    for (let k = 0; k < n; k++) {
      const [x, z] = [xOf(k), zOf(k)];
      const [dx, dz] = [x - s.at[0], z - s.at[1]];
      if (Math.max(Math.abs(dx), Math.abs(dz)) > s.r * 2.6) continue;
      const turn = Math.atan2(dz, dx);
      const own = s.r * (1 + 0.26 * bumps(Math.cos(turn) * 2, Math.sin(turn) * 2, 1.3, s.r) + 0.12 * bumps(x, z, 5, s.r + 1));
      const r = Math.hypot(dx, dz) / own;
      const top = s.high * (1 + 0.2 * ((dx * Math.cos(s.lean) + dz * Math.sin(s.lean)) / s.r)) + bumps(x, z, 5, 41) * 1.6;
      const v = r < 1 ? top * Math.pow(1 - Math.pow(r, 5), 0.8) : -0.4 - (r - 1) * 7;
      if (v > y[k]) y[k] = v;
    }
  }
  const toLand = distanceTo(g, (k) => y[k] > 0.2);
  const land = y.slice();
  for (let k = 0; k < n; k++) {
    if (land[k] > 0.2) continue;
    const [x, z] = [xOf(k), zOf(k)];
    const m = toLand[k];
    const beach = ramp(128, 70, Math.hypot(x - COVE[0] + 34, z - COVE[1]));
    let v = seabed(m, beach) + wobble(x, z, 34, 51) * Math.min(2.2, m * 0.06) + bumps(x, z, 8, 52) * Math.min(0.8, m * 0.05) * (1 - beach * 0.7);
    // Reefs run on where the hard beds go under water, off the points.
    const points = Math.max(ramp(92, 40, Math.hypot(x + 214, z + 128)), ramp(84, 36, Math.hypot(x + 196, z - 170)), ramp(70, 30, Math.hypot(x - 232, z + 70)));
    const reef = ramp(0.14, 0.66, beds(x + 400, z)) * Math.max(points, ramp(0.52, 0.78, 0.5 + 0.5 * wobble(x, z, 78, 53))) * ramp(80, 30, m) * (1 - beach);
    v = Math.max(v, lerp(v, 1.15 + bumps(x, z, 5, 54) * 1.1, reef));
    y[k] = Math.max(land[k] < -0.3 ? -99 : land[k], v);
  }
  for (let k = 0; k < n; k++) {
    const [x, z] = [xOf(k), zOf(k)];
    const a = along(BAR.path, x + bumps(x, z, 16, 91) * 4, z + bumps(x, z, 16, 92) * 4);
    const r = a.d / BAR.wide;
    if (r < 2.2) y[k] = Math.max(y[k], lerp(1.5 + bumps(x, z, 9, 93) * 0.35, -7, ramp(0.15, 2.2, r)));
  }
  // The tarn lies in a hollow that the ice left.
  for (let k = 0; k < n; k++) {
    const [x, z] = [xOf(k), zOf(k)];
    const r = Math.hypot(x - TARN.at[0], (z - TARN.at[1]) * 1.35) / (TARN.r * (1 + 0.2 * bumps(x, z, 13, 61)));
    if (r < 1) y[k] -= TARN.deep * Math.pow(1 - r * r, 0.7);
  }
  lean(g, 4);
  return g;
}

/** Nothing stands steeper than `most`: the rock would not know which way it faces, and its beds would swell over the rim. */
function lean(g: Ground, most: number): void {
  const { w, h, cell, y } = g;
  const [side, slant] = [most * cell, most * cell * Math.SQRT2];
  for (let turn = 0; turn < 2; turn++) {
    for (const way of [1, -1]) {
      for (let n = 0; n < w * h; n++) {
        const k = way > 0 ? n : w * h - 1 - n;
        const i = k % w;
        const j = Math.floor(k / w);
        const row = j - way >= 0 && j - way < h;
        if (i - way >= 0 && i - way < w) y[k] = Math.min(y[k], y[k - way] + side);
        if (!row) continue;
        y[k] = Math.min(y[k], y[k - way * w] + side);
        if (i > 0) y[k] = Math.min(y[k], y[k - way * w - 1] + slant);
        if (i < w - 1) y[k] = Math.min(y[k], y[k - way * w + 1] + slant);
      }
    }
  }
}

/** 0-1: how much of a low shore is loose stones. They gather where the land closes around the water. */
export function beaches(g: Ground): Uint8Array {
  const { w, h, y, cell } = g;
  let a = Float32Array.from(y, (v) => (v > 0 ? 1 : 0));
  const r = Math.round(30 / cell);
  for (let pass = 0; pass < 3; pass++) {
    for (const [n, m, sx, sy] of [[h, w, 1, w], [w, h, w, 1]]) {
      const o = new Float32Array(a.length);
      for (let j = 0; j < n; j++) {
        const at = (i: number): number => a[j * sy + clamp(i, 0, m - 1) * sx];
        let sum = 0;
        for (let i = -r; i <= r; i++) sum += at(i);
        for (let i = 0; i < m; i++) {
          o[j * sy + i * sx] = sum / (2 * r + 1);
          sum += at(i + r + 1) - at(i - r);
        }
      }
      a = o;
    }
  }
  return Uint8Array.from(a, (v, k) => {
    const [x, z] = [g.x0 + (k % w) * cell, g.z0 + Math.floor(k / w) * cell];
    const cove = ramp(112, 84, Math.hypot(x - COVE[0], z - COVE[1]));
    const nook = Math.max(ramp(34, 18, along(BAR.path, x, z).d), ...INLETS.map((i) => ramp(26, 16, Math.hypot(x - i.path[2][0], z - i.path[2][1]))));
    return Math.round(255 * Math.max(cove, nook, ramp(0.56, 0.68, v) * ramp(0.3, 0.6, 0.5 + 0.5 * wobble(x, z, 70, 71))));
  });
}

/** Other islands around, kilometres away. */
const OTHERS: { at: Point; long: number; wide: number; turn: number; high: number }[] = [
  { at: [-1980, -1240], long: 560, wide: 250, turn: 0.5, high: 150 }, { at: [-1420, -1010], long: 120, wide: 70, turn: 0.2, high: 46 },
  { at: [2150, -480], long: 330, wide: 150, turn: 1.9, high: 88 }, { at: [1240, 1890], long: 240, wide: 150, turn: 2.6, high: 70 },
  { at: [-1150, 1720], long: 90, wide: 60, turn: 1.1, high: 38 }, { at: [-2300, 1500], long: 420, wide: 190, turn: 2.3, high: 112 }, { at: [1130, -1290], long: 70, wide: 46, turn: 0.4, high: 30 },
];

export function makeFar(): Ground {
  const [w, cell] = [241, 25];
  const g: Ground = { w, h: w, cell, x0: -3000, z0: -3000, y: new Float32Array(w * w).fill(-12) };
  for (let k = 0; k < g.y.length; k++) {
    const [x, z] = [g.x0 + (k % w) * cell, g.z0 + Math.floor(k / w) * cell];
    for (const o of OTHERS) {
      const [c, s] = [Math.cos(o.turn), Math.sin(o.turn)];
      const [dx, dz] = [x - o.at[0], z - o.at[1]];
      const r = Math.hypot((dx * c + dz * s) / o.long, (dz * c - dx * s) / o.wide) + wobble(x, z, 260, o.long) * 0.24 + wobble(x, z, 90, o.wide) * 0.1;
      if (r >= 1) continue;
      const crest = 1 - Math.abs(wobble(x, z, 380, o.high));
      g.y[k] = Math.max(g.y[k], o.high * ramp(1, 0.86, r) * (0.34 + 0.66 * crest * (1 - r * 0.7)) + 1);
    }
  }
  return g;
}

/** What there is on it besides the relief: see `MapExtras`. */
export const EXTRAS = {
  wild: true,
  mainland: { turn: -0.98, far: 5600 },
  arches: [[-174, 27, -150, -243, 31, -157, 27, 1.35, 1.3]],
  pillars: [] as number[][],
  caves: [[-66, 7, 116, -0.45, 0, -0.89, 24]],
  springs: [[84, -52, 5.6], [60, 112, 2.4]],
  plants: [
    ['flowers', -70, 186, 34, 1], ['flowers', -20, 190, 30, 0.8], ['meadow', 40, 176, 46, 1], ['flowers', 74, 132, 34, 0.9], ['heath', 128, 96, 40, 0.9],
    ['fern', 92, 22, 26, 0.9], ['fern', 52, 26, 22, 0.9], ['heath', 40, -126, 42, 0.9], ['heath', -60, -146, 36, 0.8], ['flowers', -118, -148, 22, 0.8], ['heath', 170, -10, 34, 0.8],
  ] as [string, number, number, number, number][],
};
