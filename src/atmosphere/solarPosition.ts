/**
 * Sun position for a time of day on the Asturian coast (lat 43.5° N) in late spring
 * (declination +18°). Hours are local solar time: 12:00 is the sun's highest point.
 * Azimuth uses the app's convention: degrees clockwise from north (-Z).
 */
const LATITUDE_RAD = (43.5 * Math.PI) / 180;
const DECLINATION_RAD = (18 * Math.PI) / 180;

/** Lowest elevation the model of the sky knows: the blue of dusk. Below, `night.ts` puts the lights out... */
export const NIGHT_FLOOR_DEG = -4;
/** ...and here nothing is left to put out. */
export const DARKEST_DEG = -11;

/** Recommended starting hour: warm, mid-height sun that shows off shadows, AO, glints and mist. */
export const DEFAULT_TIME_OF_DAY = 16.5;

export function solarAnglesForHour(hours: number): { elevation: number; azimuth: number } {
  const hourAngle = ((hours - 12) * 15 * Math.PI) / 180;
  const sinEl =
    Math.sin(LATITUDE_RAD) * Math.sin(DECLINATION_RAD) +
    Math.cos(LATITUDE_RAD) * Math.cos(DECLINATION_RAD) * Math.cos(hourAngle);
  const el = Math.asin(Math.max(-1, Math.min(1, sinEl)));

  // Azimuth from north, clockwise (east = 90°).
  const cosAz =
    (Math.sin(DECLINATION_RAD) - Math.sin(el) * Math.sin(LATITUDE_RAD)) /
    Math.max(1e-6, Math.cos(el) * Math.cos(LATITUDE_RAD));
  let az = (Math.acos(Math.max(-1, Math.min(1, cosAz))) * 180) / Math.PI;
  if (hourAngle > 0) az = 360 - az; // afternoon: sun in the west

  return { elevation: (el * 180) / Math.PI, azimuth: az };
}

/** Hour at which the sun stands at that height, in the morning or in the afternoon. */
export function hourForElevation(elevationDeg: number, afternoon: boolean): number {
  const cosHour =
    (Math.sin((elevationDeg * Math.PI) / 180) - Math.sin(LATITUDE_RAD) * Math.sin(DECLINATION_RAD)) /
    (Math.cos(LATITUDE_RAD) * Math.cos(DECLINATION_RAD));
  const away = (Math.acos(Math.max(-1, Math.min(1, cosHour))) * 12) / Math.PI;
  return afternoon ? 12 + away : 12 - away;
}

export function formatHour(hours: number): string {
  const minutes = Math.round(hours * 60);
  const h = Math.floor(minutes / 60) % 24;
  const m = minutes % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}
