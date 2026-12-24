declare module 'three/addons/libs/meshopt_simplifier.module.js' {
  /** The parts of it that are used here: see https://github.com/zeux/meshoptimizer/tree/master/js */
  export const MeshoptSimplifier: {
    ready: Promise<void>;
    simplifyWithAttributes(
      indices: Uint32Array,
      positions: Float32Array,
      positionsStride: number,
      attributes: Float32Array,
      attributesStride: number,
      weights: number[],
      locked: Uint8Array | null,
      targetIndexCount: number,
      targetError: number,
      flags?: ('LockBorder' | 'ErrorAbsolute')[],
    ): [Uint32Array, number];
  };
}
