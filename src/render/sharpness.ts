import { clamp, dot, float, max, min, mix, rtt, smoothstep, sqrt, vec2, vec3, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';

/**
 * Ways of making a picture crisper:
 * - `fine`: edges only, as far as they can take it without a halo (RCAS, AMD FidelityFX).
 * - `adaptive`: more where there is little contrast, less where there is plenty (CAS, AMD FidelityFX).
 * - `classic`: whatever differs from its surroundings differs more (unsharp mask).
 * - `clarity`: the same over a wide area, on brightness alone: relief instead of edges.
 * - `both`: `adaptive` and a touch of `clarity`.
 */
export type Sharpness = 'none' | 'fine' | 'adaptive' | 'classic' | 'clarity' | 'both';
export const SHARPNESS: readonly Sharpness[] = ['none', 'fine', 'adaptive', 'classic', 'clarity', 'both'];

type Picture = Node<'vec4'> & { sample: (at: Node<'vec2'>) => Node<'vec4'> };
const LUMA = vec3(0.2126, 0.7152, 0.0722);

/** `picture`: tone mapped, not yet encoded. `px`: size of a pixel in it. `amount`: 0-1. */
export function sharpen(kind: Sharpness, picture: Picture, at: Node<'vec2'>, px: Node<'vec2'>, amount: Node<'float'>): Node<'vec3'> {
  if (kind === 'none') return picture.sample(at).rgb;
  // As the eye sees it, or dark parts would hardly change and bright ones too much.
  const read = (x: number, y: number): Node<'vec3'> => sqrt(max(picture.sample(at.add(px.mul(vec2(x, y)))).rgb, vec3(0.0))).toVar();
  const e = read(0, 0);
  let out: Node<'vec3'> = e;
  if (kind === 'fine') out = fine(e, read(0, -1), read(-1, 0), read(1, 0), read(0, 1), amount);
  if (kind === 'adaptive' || kind === 'both') {
    out = adaptive(e, [read(0, -1), read(-1, 0), read(1, 0), read(0, 1)], [read(-1, -1), read(1, -1), read(-1, 1), read(1, 1)], amount);
  }
  if (kind === 'classic') {
    const near = read(0, -1).add(read(-1, 0)).add(read(1, 0)).add(read(0, 1));
    const corner = read(-1, -1).add(read(1, -1)).add(read(-1, 1)).add(read(1, 1));
    out = e.add(e.sub(e.mul(4.0).add(near.mul(2.0)).add(corner).div(16.0)).mul(amount.mul(1.9)));
  }
  if (kind === 'clarity' || kind === 'both') {
    // A picture eight times smaller, each point of it the mean of sixteen: read smoothly it is a wide blur.
    const wide = (rtt as unknown as (n: Node<'vec4'>, w: null, h: null, o: object) => Picture)(small(picture, at, px), null, null, { resolutionScale: 0.125 });
    const light = dot(e, LUMA);
    const around = sqrt(max(dot(blurred(wide, at, px.mul(8.0)), LUMA), 0.0));
    // Not in the deepest shade nor in the sky, where it would only draw outlines.
    const where = smoothstep(0.02, 0.2, light).mul(smoothstep(0.98, 0.7, light));
    const more = clamp(light.sub(around), -0.16, 0.16).mul(where).mul(amount).mul(kind === 'both' ? 0.42 : 0.85);
    out = out.mul(max(light.add(more), 0.0).div(max(light, 0.004)));
  }
  const done = clamp(out, 0.0, 1.0);
  return done.mul(done);
}

function fine(e: Node<'vec3'>, b: Node<'vec3'>, d: Node<'vec3'>, f: Node<'vec3'>, h: Node<'vec3'>, amount: Node<'float'>): Node<'vec3'> {
  const low = min(min(b, d), min(f, h));
  const high = max(max(b, d), max(f, h));
  const toBlack = min(low, e).div(max(high.mul(4.0), 1e-4));
  const toWhite = max(high, e).oneMinus().div(min(low.mul(4.0).sub(4.0), -1e-4));
  const lobes = max(toBlack.negate(), toWhite);
  const lobe = max(float(-0.1875), min(max(lobes.x, max(lobes.y, lobes.z)), 0.0)).mul(amount);
  return b.add(d).add(f).add(h).mul(lobe).add(e).div(lobe.mul(4.0).add(1.0));
}

function adaptive(e: Node<'vec3'>, near: Node<'vec3'>[], corner: Node<'vec3'>[], amount: Node<'float'>): Node<'vec3'> {
  const low = near.reduce((a, b) => min(a, b), e).toVar();
  const high = near.reduce((a, b) => max(a, b), e).toVar();
  const lows = low.add(corner.reduce((a, b) => min(a, b), low));
  const highs = high.add(corner.reduce((a, b) => max(a, b), high));
  const room = sqrt(clamp(min(lows, highs.oneMinus().add(1.0)).div(max(highs, 1e-4)), 0.0, 1.0));
  const w = room.mul(float(-1.0).div(mix(float(8.0), float(5.0), amount))).mul(smoothstep(0.0, 0.3, amount));
  return near.reduce((a, b) => a.add(b)).mul(w).add(e).div(w.mul(4.0).add(1.0));
}

/** Mean of sixteen points around, for a picture eight times smaller. */
function small(picture: Picture, at: Node<'vec2'>, px: Node<'vec2'>): Node<'vec4'> {
  let sum: Node<'vec3'> = vec3(0.0);
  for (const y of [-3, -1, 1, 3]) for (const x of [-3, -1, 1, 3]) sum = sum.add(picture.sample(at.add(px.mul(vec2(x, y)))).rgb);
  return vec4(sum.div(16.0), 1.0);
}

/** Two rings of points around, `step` apart. */
function blurred(picture: Picture, at: Node<'vec2'>, step: Node<'vec2'>): Node<'vec3'> {
  let sum: Node<'vec3'> = picture.sample(at).rgb.mul(2.0);
  for (const [x, y] of [[1.4, 0.4], [-0.4, 1.4], [-1.4, -0.4], [0.4, -1.4]]) sum = sum.add(picture.sample(at.add(step.mul(vec2(x, y)))).rgb.mul(1.5));
  for (const [x, y] of [[2.2, 1.9], [-1.9, 2.2], [-2.2, -1.9], [1.9, -2.2]]) sum = sum.add(picture.sample(at.add(step.mul(vec2(x, y)))).rgb);
  return sum.div(12.0);
}
