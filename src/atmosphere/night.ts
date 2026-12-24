import { shared } from '../core/shared.js';
import { dFdx, dFdy, dot, exp, floor, fract, length, max, mix, normalize, pow, sin, smoothstep, step, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { DARKEST_DEG, NIGHT_FLOOR_DEG } from './solarPosition.js';

/** 0 by day and through the twilight, 1 in the dead of night: no moon, and next to no light. */
export const uDark = shared(0);

/** The model of the sky ends with the blue of dusk. From there on it only gets darker, up to here. */
export function darknessFor(elevationDeg: number): number {
  const t = Math.min(1, Math.max(0, (NIGHT_FLOOR_DEG - elevationDeg) / (NIGHT_FLOOR_DEG - DARKEST_DEG)));
  return t * t * (3 - 2 * t);
}

/** The sky at that hour: a breath of blue, lighter low down, and greyer and duller under clouds. */
export const nightGlow = (dir: Node<'vec3'>, overcast: Node<'float'>): Node<'vec3'> => {
  const low = pow(max(dir.y, 0.0).oneMinus(), 5.0);
  return mix(
    mix(vec3(0.0085, 0.0115, 0.0195), vec3(0.021, 0.027, 0.036), low),
    mix(vec3(0.0112, 0.0129, 0.0154), vec3(0.0162, 0.0184, 0.0212), low),
    overcast,
  );
};

/** Many faint stars and a few bright ones, each a point whatever the size of the picture, and the band of the Milky Way. */
export const starsAt = (dir: Node<'vec3'>): Node<'vec3'> => {
  const pixel = max(length(dFdx(dir)), length(dFdy(dir)));
  const layer = (cells: number, share: number, most: number): Node<'vec3'> => {
    const p = dir.mul(cells);
    const id = floor(p);
    const h = fract(sin(vec3(dot(id, vec3(127.1, 311.7, 74.7)), dot(id, vec3(269.5, 183.3, 246.1)), dot(id, vec3(113.5, 271.9, 124.6)))).mul(43758.5453));
    const luck = fract(h.x.add(h.y.mul(7.31)).add(h.z.mul(3.77)));
    // Its place in the cell, brought onto the dome: off it, it would be cut by the next cell.
    const star = normalize(id.add(h.mul(0.6)).add(0.2));
    const off = length(dir.sub(star)).div(max(pixel.mul(0.8), 0.00025));
    const size = pow(fract(luck.mul(91.7)), 6.0).mul(0.93).add(0.07);
    const tint = mix(vec3(1.0, 0.86, 0.72), vec3(0.78, 0.88, 1.0), fract(luck.mul(37.3)));
    return tint.mul(exp(off.mul(off).negate())).mul(size).mul(step(luck, share)).mul(most);
  };
  return layer(46, 0.13, 0.55).add(layer(97, 0.12, 0.2)).mul(smoothstep(0.02, 0.32, dir.y));
};
