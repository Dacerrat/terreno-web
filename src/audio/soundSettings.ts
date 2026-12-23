/** Each 0-1. They belong to the device, not to the scene. */
export interface SoundSettings {
  on: boolean;
  volume: number;
  sea: number;
  wind: number;
  animals: number;
  /** Rain and thunder. */
  storm: number;
}

const KEY = 'terrenoweb.sound';
const FACTORY: SoundSettings = { on: true, volume: 0.7, sea: 1, wind: 1, animals: 1, storm: 1 };

export function loadSoundSettings(): SoundSettings {
  try {
    const saved = JSON.parse(window.localStorage.getItem(KEY) ?? '{}') as Partial<SoundSettings>;
    const out = { ...FACTORY };
    if (typeof saved.on === 'boolean') out.on = saved.on;
    for (const k of ['volume', 'sea', 'wind', 'animals', 'storm'] as const) {
      const v = saved[k];
      if (typeof v === 'number' && v >= 0 && v <= 1) out[k] = v;
    }
    return out;
  } catch {
    return { ...FACTORY };
  }
}

export function saveSoundSettings(settings: SoundSettings): void {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage access errors
  }
}
