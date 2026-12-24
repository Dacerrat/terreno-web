import { Fn, If, mat3, mat4, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';

export type Three = [Node<'vec3'>, Node<'vec3'>, Node<'vec3'>];
export type Four = [Node<'vec4'>, Node<'vec4'>, Node<'vec4'>, Node<'vec4'>];

/**
 * Works something out only in the pixels that show it. `prepare` runs always: texture reads and derivatives have to happen
 * there, because the GPU cannot take them inside a branch. Its result is handed to `work`. Elsewhere it gives 0, 0 and 1.
 */
export function onlyWhere<T>(shown: Node<'float'>, prepare: () => T, work: (ready: T) => Three): Three {
  const all = Fn(() => {
    const ready = prepare();
    const out = mat3(vec3(0.0), vec3(0.0), vec3(1.0)).toVar();
    If(shown.greaterThan(0.004), () => {
      const [a, b, c] = work(ready);
      out.assign(mat3(a, b, c));
    });
    return out;
  })() as unknown as { element: (i: number) => Node<'vec3'> };
  return [all.element(0), all.element(1), all.element(2)];
}

/** The same with more to give back, and `rest` elsewhere. */
export function eitherWay<T>(where: Node<'bool'>, prepare: () => T, work: (ready: T) => Four, rest: (ready: T) => Four): Four {
  const all = Fn(() => {
    const ready = prepare();
    const out = mat4(...rest(ready)).toVar();
    If(where, () => {
      out.assign(mat4(...work(ready)));
    });
    return out;
  })() as unknown as { element: (i: number) => Node<'vec4'> };
  return [all.element(0), all.element(1), all.element(2), all.element(3)];
}
