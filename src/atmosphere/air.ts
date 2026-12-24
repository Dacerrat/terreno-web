import { shared } from '../core/shared.js';
import { Color, Vector3 } from 'three';


/** 1 while the air near the camera is drawn as a volume (`AirVolume`): what follows then only starts where it ends. */
export const uAirOn = shared(0);
/** Metres straight ahead that the volume reaches. */
export const uAirReach = shared(1400);

/** 0-1: banks of fog, thick enough to lose sight of the other side of a cove. */
export const uBanks = shared(0);
/** How far the wind has carried them, m (x, z), and how far they have turned over (y). */
export const uFogDrift = shared(new Vector3(-150, 0, 90));
/** Thickest they get, per metre, and what is left of that on average near the sea, with the height it fades over. */
export const BANK_THICK = 0.022;
export const BANK_MEAN = 0.006;
export const BANK_HEIGHT = 48;

/** Light of the sun (colour times strength) and of the sky as a whole, for what floats in the air. */
export const uAirSun = shared(new Color(0, 0, 0));
export const uAirSky = shared(new Color(0.3, 0.33, 0.36));

/** From here on the slider of the mist closes it into real fog. */
export function banksFor(seaMist: number): number {
  const t = Math.min(1, Math.max(0, (seaMist - 0.65) / 0.35));
  return Math.pow(t * t * (3 - 2 * t), 1.5);
}
