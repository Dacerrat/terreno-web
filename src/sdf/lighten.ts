import { BufferAttribute, BufferGeometry } from 'three';
import { MeshoptSimplifier } from 'three/addons/libs/meshopt_simplifier.module.js';

/** Before anything here is called. */
export const lightening: Promise<void> = MeshoptSimplifier.ready;

/** How far each lighter list of triangles may stray from the ground, metres, and how much a change of slope counts. */
const LEVELS = [
  [0.1, 0.2],
  [0.25, 0.3],
  [1.0, 0.5],
] as const;

function lighter(g: BufferGeometry, error: number, slope: number): Uint32Array {
  const [index] = MeshoptSimplifier.simplifyWithAttributes(
    g.index!.array as Uint32Array,
    g.getAttribute('position').array as Float32Array,
    3,
    g.getAttribute('normal').array as Float32Array,
    3,
    [slope, slope, slope],
    null,
    0,
    error,
    // Its rim meets that of the pieces beside it.
    ['LockBorder', 'ErrorAbsolute'],
  );
  return index;
}

/** Lists of fewer and fewer triangles between the same points, for seeing `g` from further and further away. `from`: the first one wanted. */
export const lighterLists = (g: BufferGeometry, from = 0): Uint32Array[] => LEVELS.slice(from).map(([error, slope]) => lighter(g, error, slope));

/** `g` with no more triangles and points than it takes to stay within `error` metres of it. */
export function lightened(g: BufferGeometry, error: number, slope: number): BufferGeometry {
  const index = lighter(g, error, slope);
  const at = new Int32Array(g.getAttribute('position').count).fill(-1);
  let n = 0;
  for (let i = 0; i < index.length; i++) {
    const v = index[i];
    if (at[v] < 0) at[v] = n++;
    index[i] = at[v];
  }
  const out = new BufferGeometry();
  for (const [name, a] of Object.entries(g.attributes)) {
    const from = a.array as Float32Array;
    const size = a.itemSize;
    const to = new (from.constructor as new (n: number) => Float32Array)(n * size);
    for (let v = 0; v < at.length; v++) if (at[v] >= 0) for (let c = 0; c < size; c++) to[at[v] * size + c] = from[v * size + c];
    out.setAttribute(name, new BufferAttribute(to, size, a.normalized));
  }
  out.setIndex(new BufferAttribute(index, 1));
  return out;
}
