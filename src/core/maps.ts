import { Vector3 } from 'three';
import type { CameraView } from './cameraViews.js';

/** Starting worlds. `karst` is the invented island (and the blank map); the rest are real places. */
export type MapId = 'karst' | 'playa-silencio';

export type RealMapId = Exclude<MapId, 'karst'>;

export const REAL_MAPS: Record<RealMapId, { name: string; view: CameraView }> = {
  'playa-silencio': {
    name: 'Playa del Silencio',
    // From the path above the beach, looking north at the headland.
    view: { pos: new Vector3(42, 82, 262), target: new Vector3(6, 24, -40) },
  },
};

export const isRealMap = (id: string | null | undefined): id is RealMapId => !!id && id in REAL_MAPS;

const LAST_MAP_KEY = 'terrenoweb.map';

/** Map to reopen on the next visit. */
export function lastMap(): MapId {
  try {
    const id = window.localStorage.getItem(LAST_MAP_KEY);
    return isRealMap(id) ? id : 'karst';
  } catch {
    return 'karst';
  }
}

export function rememberMap(id: MapId): void {
  try {
    window.localStorage.setItem(LAST_MAP_KEY, id);
  } catch {
    // Ignore storage access errors
  }
}
