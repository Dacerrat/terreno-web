// Fetches a map and works out its beaches, meadows and shelter away from the main thread.
import { fetchMap, type RealMap } from './realMap.js';

const scope = self as unknown as { postMessage(m: RealMap | { error: string }, transfer?: Transferable[]): void };

self.onmessage = async ({ data: url }: MessageEvent<string>): Promise<void> => {
  try {
    const map = await fetchMap(url);
    const { near, far, beach, measuredBeach, loose, ground, pasture, shelter, shoreGap, shoreLevel, relief } = map;
    const arrays = [near.data, far.data, beach.data, measuredBeach, loose.data, ground.data, pasture.data, shelter.data, shoreGap.data, shoreLevel.data, relief];
    scope.postMessage(map, [...new Set(arrays.map((a) => a.buffer as ArrayBuffer))]);
  } catch (err) {
    scope.postMessage({ error: err instanceof Error ? err.message : String(err) });
  }
};
