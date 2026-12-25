import { cross, dFdx, dFdy, dot, float, Fn, length, max, min, normalize, positionWorld, sign } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';

/** The normal of a surface that stands out from its mesh by `metres`, from how they change between a pixel and the next. */
export const standingOut = Fn(([normal, metres]: [Node<'vec3'>, Node<'float'>]) => {
  const [px, py] = [dFdx(positionWorld).toVar(), dFdy(positionWorld).toVar()];
  const [a, b] = [cross(py, normal).toVar(), cross(normal, px).toVar()];
  const area = dot(px, a).toVar();
  const slope = a.mul(dFdx(metres)).add(b.mul(dFdy(metres))).mul(sign(area)).div(max(area.abs(), 1e-9)).toVar();
  // Seen edge on, a step from one pixel to the next would be a wall.
  return normalize(normal.sub(slope.mul(min(float(1.0), float(2.2).div(max(length(slope), 1e-4))))));
});
