import type { Vector2 } from 'three';
import { clamp, dot, max, pow, smoothstep, uniform, vec2 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import { wildHash } from '../terrain/landCover.js';
import { NOISE_LATTICE_SIZE } from '../terrain/noiseLattice.js';

/** Metres that the air has gone since the start, and a second of it: patterns that travel with it never jump. */
const uGone = uniform(0);
const uPace = uniform(5);

/** Metres a second at which gusts run over the ground, for a wind of 0 (calm) to 1.3 (gale). */
const paceOf = (wind: number): number => 2.2 + 6.4 * wind;

/** Once per frame. `seconds`: those that have gone by in the scene. */
export function blowWind(wind: number, seconds: number): void {
  uPace.value = paceOf(wind);
  uGone.value += uPace.value * seconds;
}

/** For pictures that must always come out the same. */
export function windAfter(wind: number, elapsed: number): void {
  uPace.value = paceOf(wind);
  uGone.value = uPace.value * elapsed;
}

/** Metres: how far apart squalls come, then the gusts that run inside them, then what breaks up their edges. */
const SQUALL = [46, 34] as const;
const GUST = [14, 8] as const;
const EDGE = [4.4, 3.3] as const;

/**
 * How hard it blows on a point of the ground, 0-1: patches longer than wide that run with the wind, no two alike and with
 * lulls between them, as they are seen to cross a meadow. `late`: seconds ago. Twin of `gustAt`.
 */
export function gustNode(xz: Node<'vec2'>, dir: Node<'vec2'>, late: Node<'float'> | number = 0): Node<'float'> {
  const along = dot(xz, dir);
  const across = xz.y.mul(dir.x).sub(xz.x.mul(dir.y));
  const gone = (uGone as unknown as Node<'float'>).sub((uPace as unknown as Node<'float'>).mul(late));
  const squall = valueNoise2D(vec2(along.sub(gone).div(SQUALL[0]), across.div(SQUALL[1]).add(3.7)));
  const gust = valueNoise2D(vec2(along.sub(gone.mul(1.12)).div(GUST[0]).add(squall.mul(1.6)), across.div(GUST[1]).add(17.3)));
  const edge = valueNoise2D(vec2(along.sub(gone.mul(0.9)).div(EDGE[0]), across.div(EDGE[1]).add(41.9)));
  return pow(smoothstep(0.3, 0.78, squall.mul(0.42).add(gust.mul(0.42)).add(edge.mul(0.16))), 1.3);
}

/**
 * How far a plant leans because of it, about 0-1: it takes a moment to give way, goes a little too far and swings back
 * once the gust has passed. `own`: 0-1, its own chance; stiff ones swing sooner than loose ones.
 */
export function leanNode(xz: Node<'vec2'>, dir: Node<'vec2'>, own: Node<'float'>): Node<'float'> {
  const swing = own.mul(0.3).add(0.42);
  const now = gustNode(xz, dir, swing.mul(0.25));
  const before = gustNode(xz, dir, swing.mul(1.25));
  return max(now.mul(1.45).sub(before.mul(0.45)), -0.12);
}

/** Trembling of one leaf, about -1 to 1: two beats that never fall together again. `at`: its phase. `own`: its chance, 0-1. */
export const tremble = (time: Node<'float'>, own: Node<'float'>, at: Node<'float'>, quick = 1): Node<'float'> =>
  time.mul(own.mul(3.6).add(4.4).mul(quick)).add(at).sin().mul(0.62).add(time.mul(own.mul(5.1).add(7.3).mul(quick)).add(at.mul(1.7)).sin().mul(0.38));

/** A slow turning aside of the wind, -1 to 1, that changes from place to place. */
export const veer = (xz: Node<'vec2'>, time: Node<'float'>): Node<'float'> =>
  dot(xz, vec2(0.23, 0.17)).sub(time.mul(0.8)).add(dot(xz, vec2(0.09, -0.13)).add(time.mul(0.31)).sin().mul(2.2)).sin();

/** What a leaning plant gives in, once it is far over: it cannot lean for ever. */
export const givesIn = (lean: Node<'float'>): Node<'float'> => clamp(lean, -0.4, 1.25);

const HALF = NOISE_LATTICE_SIZE / 2;
const lattice = (i: number, j: number): number => wildHash(((i + HALF) & (NOISE_LATTICE_SIZE - 1)) - HALF, ((j + HALF) & (NOISE_LATTICE_SIZE - 1)) - HALF);
function noise(x: number, y: number): number {
  const [i, j] = [Math.floor(x), Math.floor(y)];
  const [fx, fy] = [x - i, y - j];
  const [ux, uy] = [fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)];
  const [a, b, c, d] = [lattice(i, j), lattice(i + 1, j), lattice(i, j + 1), lattice(i + 1, j + 1)];
  return (a + (b - a) * ux) * (1 - uy) + (c + (d - c) * ux) * uy;
}

/** Twin of `gustNode`, for the ears: how hard it blows there now, and the squall it is part of. */
export function gustAt(x: number, z: number, dir: Vector2): { gust: number; squall: number } {
  const along = x * dir.x + z * dir.y;
  const across = z * dir.x - x * dir.y;
  const gone = uGone.value;
  const squall = noise((along - gone) / SQUALL[0], across / SQUALL[1] + 3.7);
  const gust = noise((along - gone * 1.12) / GUST[0] + squall * 1.6, across / GUST[1] + 17.3);
  const edge = noise((along - gone * 0.9) / EDGE[0], across / EDGE[1] + 41.9);
  const t = Math.min(1, Math.max(0, (squall * 0.42 + gust * 0.42 + edge * 0.16 - 0.3) / 0.48));
  return { gust: Math.pow(t * t * (3 - 2 * t), 1.3), squall };
}
