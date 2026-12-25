/** Metres from the middle of the map to the edge of the ground around the square, that the sea knows every so many metres. */
export const AROUND_HALF = 960;
export const AROUND_CELL = 2.5;
export const AROUND_N = (AROUND_HALF * 2) / AROUND_CELL + 1;
/** Closer to the middle than this, metres, nobody asks: the sea has a finer map of the square. */
export const AROUND_FROM = 325;

export const aroundAt = (i: number): number => -AROUND_HALF + i * AROUND_CELL;
