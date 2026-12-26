import { Vector3 } from 'three';
import { RIVERS } from './features.js';
import { L } from './i18n.js';

/**
 * Worlds to start from. Those in `LANDS` come in a file of their own and are made of layered rock; `karst`, the first
 * island there was, is only opened for the scenes that were sculpted on it.
 */
export type MapId = 'isla-brava' | 'playa-silencio' | 'karst';
export type LandId = Exclude<MapId, 'karst'>;

export interface CameraView {
  pos: Vector3;
  target: Vector3;
}

/** Somewhere worth a look. */
export interface Place {
  id: string;
  name: () => string;
  view: CameraView;
}

const place = (id: string, name: () => string, at: [number, number, number], to: [number, number, number]): Place => ({
  id,
  name,
  view: { pos: new Vector3(...at), target: new Vector3(...to) },
});

/** The first place of each is where one arrives. */
export const LANDS: Record<LandId, { name: () => string; about: () => string; places: Place[] }> = {
  'playa-silencio': {
    name: () => L('Asturian Coast', 'Costa Asturiana'),
    about: () => L('real', 'real'),
    places: [
      // From the path above the beach, looking north at the headland.
      place('playa', () => 'Playa del Silencio', [42, 82, 262], [6, 24, -40]),
      place('peninsula', () => L('The headland', 'La península'), [-150, 60, -40], [20, 24, -210]),
      place('acantilados', () => L('The cliffs', 'Los acantilados'), [-60, 70, 260], [-330, 30, 330]),
      place('praderas', () => L('The meadows', 'Las praderas'), [260, 150, 180], [900, 70, 900]),
    ],
  },
  'isla-brava': {
    name: () => L('Wild Island', 'Isla Brava'),
    about: () => L('invented', 'inventada'),
    places: [
      place('cala', () => L('The cove', 'La cala'), [-78, 52, 196], [18, 26, -40]),
      ...(RIVERS
        ? [
            place('cascada', () => L('The waterfall', 'La cascada'), [-46, 9, 44], [26, 26, 20]),
            place('laguna', () => L('The tarn', 'La laguna'), [112, 78, 22], [58, 44, 2]),
          ]
        : [place('pedrero', () => L('The beach', 'La playa'), [-46, 9, 44], [26, 26, 20])]),
      place('arco', () => L('The arch', 'El arco'), [-128, 24, -60], [-222, 14, -158]),
      place('agujas', () => L('The needles', 'Las agujas'), [-140, 46, 150], [-244, 10, 206]),
      place('barra', () => L('The shingle bar', 'La barra de cantos'), [330, 44, 190], [220, 12, 90]),
      place('ria', () => L('The inlet', 'La ría'), [36, 34, 292], [66, 10, 170]),
      place('pico', () => L('The peak', 'El pico'), [172, 128, -148], [20, 34, 30]),
    ],
  },
};

const FIRST_ISLAND: Place[] = [
  place('diablo', () => 'Puente del Diablo', [-56, 46, -24], [-104, 18, -132]),
  place('silencio', () => 'Playa del Silencio', [-52, 62, -26], [64, 14, 42]),
  place('gulpiyuri', () => 'Poza de Gulpiyuri', [-190, 24, 84], [-268, 10, 81]),
  place('bufones', () => 'Bufones de Pría', [382, 44, -52], [282, 18, 24]),
  place('pradera', () => 'Costa de Llanes', [-48, 76, 188], [145, 18, -120]),
];

export const hasLand = (id: string | null | undefined): id is LandId => !!id && id in LANDS;
export const placesOf = (map: MapId): Place[] => (hasLand(map) ? LANDS[map].places : FIRST_ISLAND);
export const nameOf = (map: MapId): string => (hasLand(map) ? LANDS[map].name() : L('First island', 'Isla antigua'));

/** The map where a place is, by the name it has in addresses. */
export function mapWith(placeId: string): MapId | null {
  return (['isla-brava', 'playa-silencio', 'karst'] as const).find((m) => placesOf(m).some((p) => p.id === placeId)) ?? null;
}

/** The one that opens on a first visit. The chart that shows meanwhile has to know as well: see `firstChart`. */
const MAIN_MAP: LandId = 'playa-silencio';
const LAST_MAP_KEY = 'galerna.map';

/** Map to reopen on the next visit. */
export function lastMap(): MapId {
  try {
    const id = window.localStorage.getItem(LAST_MAP_KEY);
    return hasLand(id) ? id : MAIN_MAP;
  } catch {
    return MAIN_MAP;
  }
}

export function rememberMap(id: MapId): void {
  try {
    window.localStorage.setItem(LAST_MAP_KEY, id);
  } catch {
    // Ignore storage access errors
  }
}
