import { floor, fract, max, min, mix, smoothstep, step, uniform, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { hash21, valueNoise2D } from './cliffGeology.js';

/**
 * What grows where on real maps: bracken, gorse and heather in patches on the slopes, fields split by hedges on level
 * ground. Plants are placed on the CPU and the ground is painted on the GPU, so each rule exists twice and both read
 * the same noise.
 */
export interface WildCover {
  /** 0-1 each. Gorse is what is left. */
  bracken: number;
  heather: number;
  bloom: number;
  /** Low and wind-cut (0) to over a man's height (1). */
  tall: number;
  /** Grassy openings in the scrub. */
  glade: number;
  /** Old stands, much taller than what surrounds them. */
  thick: number;
}

interface WildCoverNode {
  bracken: Node<'float'>;
  heather: Node<'float'>;
  bloom: Node<'float'>;
  glade: Node<'float'>;
  thick: Node<'float'>;
}

/** Metres from the camera to the last blade of grass (NearGrass.ts); 0 where there are none. */
export const uBladeReach = uniform(0);

// [scale, offset x, offset z]: patches of about 60, 47, 42, 23, 20, 9 and 5 m.
const N60 = [0.0165, 2.7, 9.4] as const;
const N47 = [0.0215, 3.3, 11.9] as const;
const N42 = [0.0235, 31.9, 22.3] as const;
const N23 = [0.043, 17.7, 4.1] as const;
const N9 = [0.11, 5.5, 27.1] as const;
const N20 = [0.049, 8.3, 19.6] as const;
const N5 = [0.21, 31.7, 2.4] as const;
/** Metres by which wide patches push the others out of shape and small ones fray them: left alone, noise makes ovals. */
const PUSH = 34;
const FRAY = 14;

const FIELD_X = 150; // metres
const FIELD_Z = 95;
/** Distance at which cobbles and pebbles turn from geometry (BeachStones) into paint, metres. */
export const STONE_REACH = 30;
export const PEBBLE_REACH = 13;
/** Scrub also grows on the land around the editable square, this far out, metres. */
export const PLANTED_BELT = 192;
/** Half the width of a hedge, metres. */
export const HEDGE = 1.7;

const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const ramp = (a: number, b: number, x: number): number => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
/** Twins of `hash21` and `valueNoise2D` in cliffGeology.ts. */
const hash = (px: number, py: number): number => {
  const fr = (v: number): number => v - Math.floor(v);
  const x = fr(px * 0.1031);
  const y = fr(py * 0.1031);
  const d = x * (y + 33.33) + y * (x + 33.33) + x * (x + 33.33);
  return fr((x + d + (y + d)) * (x + d));
};
const noise = (x: number, y: number): number => {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  return lerp(
    lerp(hash(ix, iy), hash(ix + 1, iy), ux),
    lerp(hash(ix, iy + 1), hash(ix + 1, iy + 1), ux),
    uy,
  );
};
export const valueNoiseAt = noise;
export const wildHash = hash;
const read = (n: readonly [number, number, number], x: number, z: number): number => noise(x * n[0] + n[1], z * n[0] + n[2]);

/** Where scrub opens into grass, and where it is oldest: a quarter and two fifths of the land. */
const GLADE = [0.414, 0.354] as const;
const THICK = [0.487, 0.547] as const;

export function wildCover(x: number, z: number): WildCover {
  const n42 = read(N42, x, z);
  const n23 = read(N23, x, z);
  const fray = read(N9, x, z) - 0.5;
  const px = (n42 - 0.5) * PUSH + fray * FRAY;
  const pz = (n23 - 0.5) * PUSH - fray * FRAY;
  const kind = read(N60, x + px, z + pz) * 0.62 + n23 * 0.38 + fray * 0.14;
  const other = n42 * 0.7 + n23 * 0.3 + fray * 0.12;
  const bracken = ramp(0.49, 0.61, kind);
  const stand = read(N47, x + px, z + pz) * 0.42 + read(N20, x + pz, z + px) * 0.33 + fray * 0.2 + read(N5, x, z) * 0.19;
  return {
    glade: ramp(...GLADE, stand),
    thick: ramp(...THICK, stand),
    bracken,
    heather: ramp(0.42, 0.32, kind),
    bloom: ramp(0.57, 0.69, other) * (1 - bracken),
    tall: ramp(0.4, 0.72, n42 * 0.45 + n23 * 0.55),
  };
}

export function wildCoverNode(xz: Node<'vec2'>): WildCoverNode {
  const at = (n: readonly [number, number, number], p = xz): Node<'float'> => valueNoise2D(p.mul(n[0]).add(vec2(n[1], n[2])));
  const n42 = at(N42);
  const n23 = at(N23);
  const fray = at(N9).sub(0.5);
  const push = vec2(n42, n23).sub(0.5).mul(PUSH).add(vec2(fray, fray.negate()).mul(FRAY));
  const kind = at(N60, xz.add(push)).mul(0.62).add(n23.mul(0.38)).add(fray.mul(0.14));
  const other = n42.mul(0.7).add(n23.mul(0.3)).add(fray.mul(0.12));
  const bracken = smoothstep(0.49, 0.61, kind);
  const stand = at(N47, xz.add(push)).mul(0.42)
    .add(at(N20, xz.add(push.yx)).mul(0.33))
    .add(fray.mul(0.2))
    .add(at(N5).mul(0.19));
  return {
    glade: smoothstep(...GLADE, stand),
    thick: smoothstep(...THICK, stand),
    bracken,
    heather: smoothstep(0.42, 0.32, kind),
    bloom: smoothstep(0.57, 0.69, other).mul(bracken.oneMinus()),
  };
}

export interface Field {
  /** Metres to the nearest hedge. */
  toHedge: number;
  /** Its own green, 0-1 (see `fieldColour`), and with it how it is kept: grazed, mown or left to grow for hay. */
  tone: number;
}

/** Fields with a tone above this are left to grow for hay. */
export const HAY = 0.7;

const field: Field = { toHedge: 99, tone: 0 };
/** The field at a point of level ground. The result is reused by the next call. */
export function fieldAt(x: number, z: number): Field {
  const bx = (noise(x * 0.0042 + 21.3, z * 0.0042 + 5.5) - 0.5) * 2.2;
  const bz = (noise(x * 0.0042 + 4.6, z * 0.0042 + 17.8) - 0.5) * 2.2;
  const gx = (x * 0.88 + z * 0.47) / FIELD_X + bx;
  const gz = (z * 0.88 - x * 0.47) / FIELD_Z + bz;
  const ix = Math.floor(gx);
  const iz = Math.floor(gz);
  const toHedge = Math.min(Math.min(gx - ix, ix + 1 - gx) * FIELD_X, Math.min(gz - iz, iz + 1 - gz) * FIELD_Z);
  field.toHedge = hash(ix + 41.9, iz + 13.3) > 0.2 ? toHedge : 99;
  field.tone = hash(ix + 3.1, iz + 7.7);
  return field;
}

/** Clumps of coarse grass that cattle leave alone. Twins, like the rest. */
const TUFT = [0.31, 9.4, 2.6] as const;
export const tussockNode = (xz: Node<'vec2'>): Node<'float'> =>
  smoothstep(0.75, 0.87, valueNoise2D(xz.mul(TUFT[0]).add(vec2(TUFT[1], TUFT[2]))));

/** Height of the grass relative to a wild meadow: tussocks in pastures, stubble where it was mown, hay to the knee. */
export function grassHeight(f: Field, x: number, z: number): number {
  const tuft = read(TUFT, x, z);
  if (f.toHedge < HEDGE + 2.2) return 0.9 + 0.7 * tuft;
  if (f.tone > HAY) return 0.95 + 0.6 * tuft;
  if (f.tone > 0.45) return 0.3;
  return 0.36 + 0.8 * ramp(0.75, 0.87, tuft);
}

/** `soft`: metres over which a hedge fades, for land seen from afar. */
export function fieldNode(xz: Node<'vec2'>, soft: number): { hedge: Node<'float'>; tone: Node<'float'> } {
  const bend = vec2(
    valueNoise2D(xz.mul(0.0042).add(vec2(21.3, 5.5))),
    valueNoise2D(xz.mul(0.0042).add(vec2(4.6, 17.8))),
  ).sub(0.5);
  const turned = vec2(xz.x.mul(0.88).add(xz.y.mul(0.47)), xz.y.mul(0.88).sub(xz.x.mul(0.47)));
  const g = turned.div(vec2(FIELD_X, FIELD_Z)).add(bend.mul(2.2));
  const id = floor(g);
  const f = fract(g);
  const toHedge = min(min(f.x, f.x.oneMinus()).mul(FIELD_X), min(f.y, f.y.oneMinus()).mul(FIELD_Z));
  const fray = valueNoise2D(xz.mul(0.37).add(vec2(7.1, 1.2))).sub(0.5);
  return {
    hedge: smoothstep(HEDGE + soft, HEDGE * 0.6, toHedge.add(fray.mul(1.4))).mul(step(0.2, hash21(id.add(vec2(41.9, 13.3))))),
    tone: hash21(id.add(vec2(3.1, 7.7))),
  };
}

/** How dry the plants are changes over some 50 m, with a fringe of 10: from fresh green to olive to brownish. */
export function patchTint(xz: Node<'vec2'>): Node<'vec3'> {
  const wide = valueNoise2D(xz.mul(0.021).add(vec2(14.2, 3.9)));
  const fringe = valueNoise2D(xz.mul(0.1).add(vec2(6.6, 21.4)));
  const dry = smoothstep(0.25, 0.75, wide.mul(0.7).add(fringe.mul(0.3)));
  return mix(vec3(0.95, 1.03, 0.97), vec3(1.1, 0.97, 0.92), dry).mul(fringe.mul(0.2).add(0.9));
}

/**
 * Colour of the bushes, which are painted with these same means (COLOUR in scripts/paint-scrub-atlas.py): from afar the
 * ground stands in for them, and nobody should see where one ends and the other begins.
 */
export function scrubColour(c: WildCoverNode, xz: Node<'vec2'>): Node<'vec3'> {
  const gorse = vec3(0.084, 0.085, 0.031);
  const bracken = vec3(0.086, 0.1, 0.031);
  const heather = vec3(0.088, 0.079, 0.035);
  const bloom = vec3(0.112, 0.098, 0.028);
  return mix(mix(mix(gorse, bracken, c.bracken), heather, c.heather), bloom, c.bloom.mul(0.25)).mul(patchTint(xz));
}

/** Uncut grass, greener and more olive by turns, with dry patches. */
export const meadowColour = (vary: Node<'float'>, wide: Node<'float'>): Node<'vec3'> =>
  mix(
    mix(vec3(0.094, 0.115, 0.033), vec3(0.122, 0.117, 0.039), vary),
    vec3(0.165, 0.142, 0.06),
    smoothstep(0.5, 0.85, wide).mul(0.55),
  );

/** What `meadowColour` and `fieldColour` vary with: patches of some 5 and 27 m. From afar tufts take the same colour. */
export const grassPatches = (xz: Node<'vec2'>): { vary: Node<'float'>; wide: Node<'float'> } => ({
  vary: valueNoise2D(xz.mul(0.19).add(vec2(13.7, 3.2))),
  wide: valueNoise2D(xz.mul(0.037).add(vec2(4.4, 17.9))),
});

/** Mown and grazed grass, each field its own green. */
export function fieldColour(tone: Node<'float'>, vary: Node<'float'>): Node<'vec3'> {
  return mix(vec3(0.152, 0.182, 0.036), vec3(0.2, 0.192, 0.054), tone).mul(vary.mul(0.36).add(0.82));
}

const tones = (a: number[], b: number[], t: number, out: number[]): void => {
  for (let k = 0; k < 3; k++) out[k] = lerp(a[k], b[k], t);
};
/** Twin of `meadowColour` and `fieldColour`: the grass at a point, in a field of that tone or in the wild (below 0). */
export function swardAt(x: number, z: number, tone: number, out: number[]): void {
  const vary = noise(x * 0.19 + 13.7, z * 0.19 + 3.2);
  if (tone >= 0) {
    tones([0.152, 0.182, 0.036], [0.2, 0.192, 0.054], tone, out);
    for (let k = 0; k < 3; k++) out[k] *= vary * 0.36 + 0.82;
    return;
  }
  tones([0.094, 0.115, 0.033], [0.122, 0.117, 0.039], vary, out);
  tones(out, [0.165, 0.142, 0.06], ramp(0.5, 0.85, noise(x * 0.037 + 4.4, z * 0.037 + 17.9)) * 0.55, out);
}

/**
 * 0-1: how coarse the shingle is. Storms sort the stones and leave the large ones high on the beach, in uneven banks.
 * Twins: stones are laid on the CPU, and painted on the GPU from afar.
 */
export function shingleBank(x: number, y: number, z: number): number {
  const patches = noise(x * 0.06 + 3.3, z * 0.06 + 8.7) - 0.5;
  const streaks = noise(x * 0.31 + 12.4, z * 0.27 + 0.9) - 0.5;
  return ramp(0.2, 2.6, y + patches * 2.6 + streaks * 0.9);
}

export function shingleBankNode(wPos: Node<'vec3'>): Node<'float'> {
  const patches = valueNoise2D(wPos.xz.mul(0.06).add(vec2(3.3, 8.7))).sub(0.5);
  const streaks = valueNoise2D(wPos.xz.mul(vec2(0.31, 0.27)).add(vec2(12.4, 0.9))).sub(0.5);
  return smoothstep(0.2, 2.6, wPos.y.add(patches.mul(2.6)).add(streaks.mul(0.9)));
}

/**
 * 0-1: seaweed the sea left on the beach, in a fresh line where the last tide turned and remains of a storm higher up.
 * Both bend, thicken into heaps and break off. Twins: the ribbons are laid on the CPU, and painted on the GPU from afar.
 */
export function wrackLine(x: number, y: number, z: number): number {
  const h = y + (noise(x * 0.09 + 6.2, z * 0.09 + 1.8) - 0.5) * 1.1 + (noise(x * 0.47 + 2.6, z * 0.47 + 9.3) - 0.5) * 0.42;
  const heaps = noise(x * 0.16 + 14.8, z * 0.16 + 6.6) * 0.62 + noise(x * 0.93 + 3.1, z * 0.93 + 17.7) * 0.38;
  const wide = 0.04 + 0.24 * ramp(0.36, 0.72, heaps);
  const fresh = ramp(wide, wide * 0.35, Math.abs(h - 1.75)) * ramp(0.34, 0.46, heaps);
  const old = ramp(wide * 0.8, wide * 0.2, Math.abs(h - 2.95)) * ramp(0.47, 0.6, heaps) * 0.7;
  return Math.max(fresh, old);
}

export function wrackLineNode(wPos: Node<'vec3'>): Node<'float'> {
  const xz = wPos.xz;
  const h = wPos.y
    .add(valueNoise2D(xz.mul(0.09).add(vec2(6.2, 1.8))).sub(0.5).mul(1.1))
    .add(valueNoise2D(xz.mul(0.47).add(vec2(2.6, 9.3))).sub(0.5).mul(0.42));
  const heaps = valueNoise2D(xz.mul(0.16).add(vec2(14.8, 6.6)))
    .mul(0.62)
    .add(valueNoise2D(xz.mul(0.93).add(vec2(3.1, 17.7))).mul(0.38));
  const wide = smoothstep(0.36, 0.72, heaps).mul(0.24).add(0.04);
  const fresh = smoothstep(wide, wide.mul(0.35), h.sub(1.75).abs()).mul(smoothstep(0.34, 0.46, heaps));
  const old = smoothstep(wide.mul(0.8), wide.mul(0.2), h.sub(2.95).abs()).mul(smoothstep(0.47, 0.6, heaps)).mul(0.7);
  return max(fresh, old);
}
