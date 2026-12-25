import { abs, Break, cameraFar, cameraNear, cameraProjectionMatrix, cameraViewMatrix, float, Fn, If, Loop, min, perspectiveDepthToViewZ, select, smoothstep, vec2, vec3, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { LIGHT } from '../core/device.js';
import { depthSoFar } from '../core/depthSoFar.js';

/** Looks along the ray, each half as far again as the last, and then between the last two. */
const STEPS = LIGHT ? 9 : 17;
const GROWS = LIGHT ? 1.75 : 1.34;
const CLOSER = LIGHT ? 3 : 4;

/**
 * What still water mirrors, looked for in the picture itself: follows the ray that leaves `from` along `way` until something
 * solid stands before it. Returns where on the picture that is, and 0-1 how sure it is: 0 when it goes out of sight first.
 */
export const mirrored = Fn(([from, way]: [Node<'vec3'>, Node<'vec3'>]) => {
  const toScreen = cameraProjectionMatrix.mul(cameraViewMatrix);
  const start = toScreen.mul(vec4(from, 1.0)).toVar();
  const along = toScreen.mul(vec4(way, 0.0)).toVar();
  const placeOf = (t: Node<'float'>): Node<'vec4'> => start.add(along.mul(t));
  // Past the sides of the picture there is more of the same: it is folded back.
  const onPicture = (q: Node<'vec4'>): Node<'vec2'> => {
    const at = q.xy.div(q.w).mul(vec2(0.5, -0.5)).add(0.5);
    return vec2(abs(abs(at.x.sub(1.0)).oneMinus()), at.y);
  };
  /** Metres that the ray is behind whatever is seen there. */
  const behind = (q: Node<'vec4'>, at: Node<'vec2'>): Node<'float'> => q.w.add(perspectiveDepthToViewZ(depthSoFar.sample(at), cameraNear, cameraFar));
  const found = vec3(0.0).toVar();
  const t = float(0.1).toVar();
  const last = float(0.0).toVar();
  Loop(STEPS, () => {
    const q = placeOf(t).toVar();
    If(q.w.lessThan(0.1), () => Break());
    const at = onPicture(q).toVar();
    If(at.x.greaterThan(1.0).or(at.y.lessThan(0.0)).or(at.y.greaterThan(1.0)), () => Break());
    const deep = behind(q, at).toVar();
    // Not what the ray passes behind of, far beyond.
    If(deep.greaterThan(0.0).and(deep.lessThan(t.mul(0.5).add(0.5))), () => {
      const [near, far] = [last.toVar(), t.toVar()];
      Loop(CLOSER, () => {
        const mid = near.add(far).mul(0.5).toVar();
        const m = placeOf(mid).toVar();
        const inside = behind(m, onPicture(m)).greaterThan(0.0).toVar();
        far.assign(select(inside, mid, far));
        near.assign(select(inside, near, mid));
      });
      const hit = onPicture(placeOf(far)).toVar();
      found.assign(vec3(hit, smoothstep(0.0, 0.07, min(hit.y, hit.y.oneMinus()))));
      Break();
    });
    last.assign(t);
    t.assign(t.mul(GROWS).add(0.08));
  });
  return found;
});
