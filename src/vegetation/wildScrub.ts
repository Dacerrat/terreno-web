import { valueNoiseAt, type WildCover, wildHash } from '../terrain/landCover.js';

/**
 * How tall each plant of a real map grows, and of which kind. Real scrub is never level: wind and salt keep it at
 * knee height along the cliffs and let it reach two metres and more in the hollows; it grows in thickets of a few
 * metres, each of one kind and age, highest in the middle; and here and there something stands out above the rest.
 */

/** Pictures of the scrub atlas (scripts/paint-scrub-atlas.py). */
export const MOUND = { gorse: 0, bramble: 1, heather: 2, bloom: 3 } as const;
export const UPRIGHT = { broom: 0, heath: 1, bracken: 2 } as const;
export const FLOWER = { foxglove: 0, asphodel: 1, carrot: 2 } as const;

/** Share of its picture each plant fills, from the ground up. */
const MOUND_FILL = [0.88, 0.66, 0.77, 0.88] as const;
const UPRIGHT_FILL = [0.84, 0.86, 0.8] as const;
/** Size of the plant geometry at scale 1, metres. */
const MOUND_HEIGHT = 1.1;
const MOUND_WIDTH = 1.7;
const UPRIGHT_WIDTH = 1.25;

const THICKET = 6.5; // metres between thickets

export interface ScrubPlant {
  /** Stems from the ground up (broom, tree heath, bracken) instead of a mound. */
  upright: boolean;
  /** Picture, from MOUND or UPRIGHT. */
  species: number;
  scaleXZ: number;
  scaleY: number;
  /** 0-1: light its neighbours leave it. */
  light: number;
  /** Lean, as a horizontal push on its upward direction: out of the thicket and away from the sea wind. */
  leanX: number;
  leanZ: number;
}

const plant: ScrubPlant = { upright: false, species: 0, scaleXZ: 1, scaleY: 1, light: 1, leanX: 0, leanZ: 0 };

let state = 0;
/** Repeatable: the same spot always grows the same plant. */
function seedAt(x: number, z: number): void {
  state = Math.imul(Math.round(x * 512), 73856093) ^ Math.imul(Math.round(z * 512), 19349663);
}
function next(): number {
  state = (state + 0x6d2b79f5) | 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

const thicket = { t: 0, outX: 0, outZ: 0, a: 0, b: 0, c: 0 };
/** The thicket a point belongs to: `t` 0 at its centre, 1 at its rim, more in the gaps; a, b, c are its own chances. */
function thicketAt(x: number, z: number): typeof thicket {
  const gx = x / THICKET;
  const gz = z / THICKET;
  const ix = Math.floor(gx);
  const iz = Math.floor(gz);
  thicket.t = 9;
  for (let j = -1; j <= 1; j++) {
    for (let i = -1; i <= 1; i++) {
      const a = wildHash(ix + i + 11.3, iz + j + 4.7);
      const b = wildHash(ix + i + 51.9, iz + j + 33.1);
      const mixed = a * 17.3 + b * 5.1;
      const radius = 0.4 + 0.5 * (mixed - Math.floor(mixed));
      const dx = gx - (ix + i + 0.15 + 0.7 * a);
      const dz = gz - (iz + j + 0.15 + 0.7 * b);
      const d = Math.hypot(dx, dz);
      if (d / radius >= thicket.t) continue;
      const other = a * 31.7 + b * 11.9;
      thicket.t = d / radius;
      thicket.outX = dx / Math.max(d, 1e-4);
      thicket.outZ = dz / Math.max(d, 1e-4);
      thicket.a = a;
      thicket.b = b;
      thicket.c = other - Math.floor(other);
    }
  }
  return thicket;
}

const smooth = (a: number, b: number, v: number): number => {
  const t = Math.min(1, Math.max(0, (v - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** General height of the scrub, metres: the wind's limit, and old thick stands beside young low ones. */
const canopyAt = (x: number, z: number, shelter: number, thick: number): number =>
  (0.5 + 1.5 * shelter) * (0.42 + 0.4 * smooth(0.28, 0.72, valueNoiseAt(x * 0.1 + 6.1, z * 0.1 + 13.7)) + 0.95 * thick);

function set(upright: boolean, species: number, height: number, width: number, light: number): ScrubPlant {
  plant.upright = upright;
  plant.species = species;
  plant.scaleY = upright ? height / UPRIGHT_FILL[species] : height / (MOUND_FILL[species] * MOUND_HEIGHT);
  plant.scaleXZ = width / (upright ? UPRIGHT_WIDTH : MOUND_WIDTH);
  plant.light = light;
  return plant;
}

/** `shelter`: 0 on edges open to the sea, 1 in hollows. The result is reused by the next call. */
export function scrubPlant(x: number, z: number, cover: WildCover, shelter: number): ScrubPlant {
  const group = thicketAt(x, z);
  seedAt(x, z);
  const own = next() < 0.06; // an odd one out
  const a = own ? next() : group.a;
  const b = own ? next() : group.b;
  const c = own ? next() : group.c;
  const rim = Math.min(1, group.t);
  // Bell-shaped, 0.6 to 1.6: most plants are close to their neighbours, a few are not.
  const age = Math.exp((next() + next() + next() - 1.5) * 0.4) * (next() > 0.96 ? 1.45 : 1);
  const canopy = canopyAt(x, z, shelter, cover.thick) * (0.85 + 0.3 * cover.tall);
  const vigour = canopy / (0.5 + 1.5 * shelter); // about 0.4 to 2
  const broad = 0.84 + 0.42 * next();

  let upright = false;
  let species: number = MOUND.gorse;
  let height: number;
  let profile: number;
  if (group.t > 1.04 - cover.glade) {
    profile = 0.45;
    upright = cover.bracken > 0.5 && c < 0.7;
    species = upright ? UPRIGHT.bracken : a < 0.55 ? MOUND.heather : MOUND.gorse;
    height = (upright ? 0.45 : 0.28) + 0.28 * b + 0.2 * shelter;
  } else if (a < cover.bracken * (0.86 - 0.5 * cover.thick)) {
    upright = true;
    species = UPRIGHT.bracken;
    profile = 1 - 0.32 * rim * rim;
    height = (0.55 + 0.65 * shelter) * (0.35 + 0.5 * vigour + 0.55 * b) * profile;
  } else if (c < 0.07 + 0.2 * shelter) {
    upright = true;
    species = b < 0.4 ? UPRIGHT.broom : UPRIGHT.heath;
    profile = 1 - 0.45 * rim * rim;
    height = (0.9 + 1.25 * shelter) * (0.6 + 0.2 * vigour + 0.5 * next()) * profile;
  } else if (a > 1 - cover.heather * 0.8) {
    species = MOUND.heather;
    profile = 1 - 0.4 * rim * rim;
    height = (0.3 + 0.36 * b + 0.2 * shelter) * profile;
  } else {
    profile = Math.sqrt(1 - 0.78 * rim * rim);
    const bramble = c > 1 - 0.3 * shelter;
    species = bramble ? MOUND.bramble : b < cover.bloom * 0.3 ? MOUND.bloom : MOUND.gorse;
    height = canopy * (bramble ? 0.8 + 0.45 * a : 0.62 + 0.95 * b) * profile;
  }
  height = Math.min(upright ? 3.8 : 3.3, Math.max(0.22, height * age));
  const width =
    !upright ? (0.8 + 0.85 * Math.min(height, 2)) * broad
    : species === UPRIGHT.bracken ? (0.9 + 0.42 * height) * broad
    : height * 0.72 * broad;
  // Low plants stand in the shade of tall ones; the rim of every stand leans out, so each catches light as a mound.
  const shade = 0.14 + 0.3 * cover.thick;
  set(upright, species, height, width, 1 - shade * (1 - smooth(0.35, 1, profile * age)));
  const out = rim * (upright ? 0.2 : 0.62);
  const wind = (1 - shelter) * 0.2; // blows from the north-west
  plant.leanX = group.outX * out + wind;
  plant.leanZ = group.outZ * out + wind;
  return plant;
}

/** Hedges between fields: brambles, gorse and whatever stands above them, in stretches of different height. */
export function hedgePlant(x: number, z: number): ScrubPlant {
  const { b, c } = thicketAt(x + 211, z + 97);
  seedAt(x, z);
  const kind = next();
  const broad = 0.85 + 0.45 * next();
  const age = 0.8 + 0.4 * next();
  let p: ScrubPlant;
  if (kind < 0.44) p = set(false, MOUND.bramble, (0.7 + 1.2 * b) * age, 2.0 * broad, 0.85);
  else if (kind < 0.64) p = set(false, c > 0.75 ? MOUND.bloom : MOUND.gorse, (0.8 + 1.1 * b) * age, 1.9 * broad, 0.85);
  else if (kind < 0.8) p = set(true, c < 0.5 ? UPRIGHT.broom : UPRIGHT.heath, (1.2 + 1.2 * b) * age, 1.35 * broad, 1);
  else p = set(true, UPRIGHT.bracken, (0.7 + 0.6 * c) * age, 1.4 * broad, 0.9);
  p.leanX = p.leanZ = 0;
  return p;
}

/** Tall flowers grow in loose groups; 0-1, how likely here. */
export const flowerGroup = (x: number, z: number): number =>
  Math.min(1, Math.max(0, (valueNoiseAt(x * 0.13 + 41.3, z * 0.13 + 7.9) - 0.56) / 0.12));

export function flowerPlant(
  x: number,
  z: number,
  place: 'hedge' | 'meadow' | 'wild',
  cover: WildCover,
  shelter: number,
  /** Planted by hand: every kind, in drifts of each. */
  planted = false,
): ScrubPlant {
  seedAt(x + 3.7, z);
  const pick = next();
  const drift = valueNoiseAt(x * 0.16 + 3.3, z * 0.16 + 21.7);
  const foxglove = planted ? 0.12 + 0.75 * smooth(0.5, 0.66, drift) : place === 'hedge' ? 0.6 : place === 'meadow' ? 0 : 0.25 + 0.5 * cover.bracken * shelter;
  const asphodel = planted ? (1 - foxglove) * (0.2 + 0.7 * smooth(0.5, 0.34, drift)) : place === 'hedge' ? 0 : place === 'meadow' ? 0.3 : 0.85 - foxglove;
  const species = pick < foxglove ? FLOWER.foxglove : pick < foxglove + asphodel ? FLOWER.asphodel : FLOWER.carrot;
  const height = (species === FLOWER.foxglove ? 1.25 : species === FLOWER.asphodel ? 1.0 : 1.05) * (0.62 + 0.75 * next()) * (0.7 + 0.35 * shelter);
  plant.upright = true;
  plant.species = species;
  plant.scaleXZ = plant.scaleY = height;
  plant.light = 1;
  plant.leanX = plant.leanZ = (1 - shelter) * 0.1;
  return plant;
}
