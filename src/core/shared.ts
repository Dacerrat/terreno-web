import { renderGroup, uniform } from 'three/tsl';

/**
 * A value that is the same for everything in a picture. An ordinary `uniform` is kept by each object, and written again
 * for every one of them whenever it changes: with the clock of the scene that was five hundred writes a frame. This one is
 * written once. Not for what changes from one draw or dispatch to the next.
 */
export const shared = ((...args: Parameters<typeof uniform>) => uniform(...args).setGroup(renderGroup)) as typeof uniform;
