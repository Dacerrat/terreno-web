/**
 * Sun position for a time of day on the Asturian coast (lat 43.5° N) in late spring
 * (declination +18°). Hours are local solar time: 12:00 is the sun's highest point.
 * Azimuth uses the app's convention: degrees clockwise from north (-Z).
 */
const LATITUDE_RAD = (43.5 * Math.PI) / 180;
const DECLINATION_RAD = (18 * Math.PI) / 180;

/** Lowest elevation the cycle shows: below this the sky/lighting model has nothing useful to draw. */
export const NIGHT_FLOOR_DEG = -4;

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

export function formatHour(hours: number): string {
  const h = Math.floor(hours) % 24;
  const m = Math.floor((hours - Math.floor(hours)) * 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}
