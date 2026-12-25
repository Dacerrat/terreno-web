import { LIGHT } from './device.js';
import {
  BufferGeometry,
  DoubleSide,
  Mesh,
  MeshStandardMaterial,
  type Vector3,
} from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { KarstModifier, KarstSkerryFootprint, KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { MapId } from './maps.js';
import type { Spring, Stream } from '../sculpt/streams.js';
import { RIVERS } from './features.js';
import { lensFor } from '../atmosphere/atmosphereParams.js';
import { hourForElevation, solarAnglesForHour } from '../atmosphere/solarPosition.js';
import { type AtmosphereState, applyWeather, type WeatherName } from './state.js';

/**
 * Scene files (.terreno): gzip( 'TRN1' | u32 jsonBytes | json | pad4 | f32 hmap[] | f32 deltaSDF[] ).
 * The JSON header carries modifiers, skerries, editor settings and the camera.
 */
const MAGIC = 'TRN1';
const FILE_VERSION = 1;

/** Settings that shape the scene (not per-device performance options). */
type PersistedSettings = Pick<
  AtmosphereState,
  | 'sunElevation'
  | 'sunAzimuth'
  | 'haze'
  | 'seaMist'
  | 'seaMistHeight'
  | 'ozone'
  | 'cloudCoverage'
  | 'cloudWindSpeed'
  | 'cirrusCoverage'
  | 'cirrusDensity'
  | 'windSpeed'
  | 'swell'
  | 'whitecaps'
  | 'gale'
  | 'storm'
  | 'fov'
  | 'exposure'
  | 'toneMapping'
  | 'terrain'
  | 'water'
  | 'vegetation'
> & {
  /** Absent in files saved before the day/night cycle existed. */
  timeOfDay?: number;
  dayLengthMin?: number;
  /** Absent in files saved when each preset was an hour, a weather and an exposure in one. */
  weather?: WeatherName;
  preset?: string;
};

interface SceneHeader {
  version: number;
  hmapLength: number;
  deltaLength: number;
  modifiers: KarstModifier[];
  skerries: KarstSkerryFootprint[];
  /** Absent in scenes saved before there were streams. */
  streams?: Stream[];
  /** Where its rivers are born, while rivers are turned off. */
  springs?: Spring[];
  /** Plants set by hand, as `Paint` packs them. */
  paint?: string;
  settings: PersistedSettings;
  camera?: { pos: number[]; target: number[] };
  /** Map the scene was built on. Absent = the invented island. */
  map?: MapId;
}

export interface LoadedScene {
  header: SceneHeader;
  hmap: Float32Array;
  deltaSDF: Float32Array;
}

export function pickSettings(state: AtmosphereState): PersistedSettings {
  return structuredClone({
    weather: state.weather,
    sunElevation: state.sunElevation,
    sunAzimuth: state.sunAzimuth,
    haze: state.haze,
    seaMist: state.seaMist,
    seaMistHeight: state.seaMistHeight,
    timeOfDay: state.dayCycle.timeOfDay,
    dayLengthMin: state.dayCycle.dayLengthMin,
    ozone: state.ozone,
    cloudCoverage: state.cloudCoverage,
    cloudWindSpeed: state.cloudWindSpeed,
    cirrusCoverage: state.cirrusCoverage,
    cirrusDensity: state.cirrusDensity,
    windSpeed: state.windSpeed,
    swell: state.swell,
    whitecaps: state.whitecaps,
    gale: state.gale,
    storm: state.storm,
    fov: state.fov,
    exposure: state.exposure,
    toneMapping: state.toneMapping,
    terrain: state.terrain,
    water: state.water,
    vegetation: state.vegetation,
  });
}

/** Copies saved settings into the live state object (nested objects are merged, never replaced). */
export function applySettings(state: AtmosphereState, s: PersistedSettings): void {
  const { terrain, water, vegetation, timeOfDay, dayLengthMin, weather, preset, ...top } = s;
  state.dayCycle.heading = null;
  if (timeOfDay === undefined) {
    // Saved before the lighting rework: keep the user's scene, but start from the new default light.
    for (const k of ['sunElevation', 'sunAzimuth', 'haze', 'exposure'] as const) delete (top as Partial<typeof top>)[k];
  } else {
    state.dayCycle.timeOfDay = timeOfDay;
    if (dayLengthMin !== undefined) state.dayCycle.dayLengthMin = dayLengthMin;
    if (weather === undefined) {
      top.exposure /= lensFor(Math.sin((top.sunElevation * Math.PI) / 180), top.cloudCoverage);
      if (Math.abs(solarAnglesForHour(timeOfDay).elevation - top.sunElevation) > 1) {
        state.dayCycle.timeOfDay = hourForElevation(top.sunElevation, top.sunAzimuth > 180);
      }
    }
  }
  // Whatever the file does not know about comes from its kind of weather. What was called a storm had no rain yet.
  const named = weather === 'storm' && top.storm === undefined ? 'gale' : weather;
  applyWeather(state, named ?? (preset === 'Nublado Costero' ? 'overcast' : 'fair'));
  Object.assign(state, top);
  Object.assign(state.terrain, terrain, { terrainMode: 'sdf' });
  if (!RIVERS && state.terrain.tool === 'water') state.terrain.tool = 'strata';
  // On phones they are a matter of speed, which is not for the scene to decide: older ones were saved there without.
  Object.assign(state.water, water, LIGHT ? { planarReflections: state.water.planarReflections } : null);
  Object.assign(state.vegetation, vegetation);
}

async function gzip(data: Uint8Array): Promise<Blob> {
  const stream = new Blob([data as BlobPart]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Response(stream).blob();
}

async function gunzip(blob: Blob): Promise<ArrayBuffer> {
  const stream = blob.stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

export async function serializeScene(
  world: KarstSDFWorld,
  state: AtmosphereState,
  camera?: { pos: Vector3; target: Vector3 },
): Promise<Blob> {
  // Copy everything synchronously so later edits can't race the async compression.
  const snap = world.exportSnapshot();
  const header: SceneHeader = {
    version: FILE_VERSION,
    hmapLength: snap.hmap.length,
    deltaLength: snap.deltaSDF.length,
    modifiers: snap.modifiers,
    skerries: snap.skerries,
    streams: snap.streams,
    springs: snap.springs,
    paint: world.paint.pack(),
    settings: pickSettings(state),
    camera: camera ? { pos: camera.pos.toArray(), target: camera.target.toArray() } : undefined,
    map: world.mapId === 'karst' ? undefined : world.mapId,
  };
  const json = new TextEncoder().encode(JSON.stringify(header));
  const jsonPadded = Math.ceil(json.length / 4) * 4;
  const total = 8 + jsonPadded + (snap.hmap.length + snap.deltaSDF.length) * 4;
  const bytes = new Uint8Array(total);
  bytes.set(new TextEncoder().encode(MAGIC), 0);
  new DataView(bytes.buffer).setUint32(4, json.length, true);
  bytes.set(json, 8);
  const floats = new Float32Array(bytes.buffer, 8 + jsonPadded);
  floats.set(snap.hmap, 0);
  floats.set(snap.deltaSDF, snap.hmap.length);
  return gzip(bytes);
}

export async function deserializeScene(blob: Blob): Promise<LoadedScene> {
  let buf: ArrayBuffer;
  try {
    buf = await gunzip(blob);
  } catch {
    throw new Error('El archivo no es una escena de TerrenoWeb válida.');
  }
  const bytes = new Uint8Array(buf);
  if (bytes.length < 8 || new TextDecoder().decode(bytes.subarray(0, 4)) !== MAGIC) {
    throw new Error('El archivo no es una escena de TerrenoWeb válida.');
  }
  const jsonLen = new DataView(buf).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + jsonLen))) as SceneHeader;
  if (header.version > FILE_VERSION) {
    throw new Error('La escena se guardó con una versión más nueva de TerrenoWeb.');
  }
  const offset = 8 + Math.ceil(jsonLen / 4) * 4;
  const expected = offset + (header.hmapLength + header.deltaLength) * 4;
  if (buf.byteLength !== expected) {
    throw new Error('La escena está incompleta o dañada.');
  }
  const hmap = new Float32Array(buf, offset, header.hmapLength);
  const deltaSDF = new Float32Array(buf, offset + header.hmapLength * 4, header.deltaLength);
  return { header, hmap, deltaSDF };
}

// ---------------------------------------------------------------- autosave (IndexedDB)

const DB_NAME = 'terrenoweb';
const STORE = 'scenes';
const AUTOSAVE_KEY = 'autosave';

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idb<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest): Promise<T> {
  const db = await openDb();
  try {
    return await new Promise<T>((resolve, reject) => {
      const req = fn(db.transaction(STORE, mode).objectStore(STORE));
      req.onsuccess = () => resolve(req.result as T);
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

const slot = (map: MapId): string => (map === 'karst' ? AUTOSAVE_KEY : `${AUTOSAVE_KEY}:${map}`);

/** One slot per map: trying another map never overwrites the work on this one. */
export const autosaveStore = {
  save: (blob: Blob, map: MapId) => idb<IDBValidKey>('readwrite', (s) => s.put(blob, slot(map))),
  load: (map: MapId) => idb<Blob | undefined>('readonly', (s) => s.get(slot(map))),
  clear: (map: MapId) => idb<undefined>('readwrite', (s) => s.delete(slot(map))),
};

// ---------------------------------------------------------------- files

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function pickFile(accept: string): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = accept;
    input.addEventListener('change', () => resolve(input.files?.[0] ?? null), { once: true });
    input.addEventListener('cancel', () => resolve(null), { once: true });
    input.click();
  });
}

export function timestampedName(ext: string): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  return `terreno-${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}.${ext}`;
}

/** Merges the visible Surface Nets chunks into a single world-space mesh and exports it as binary glTF. */
export async function exportTerrainGLB(chunks: Mesh[]): Promise<Blob> {
  const parts: BufferGeometry[] = [];
  for (const mesh of chunks) {
    const src = mesh.geometry;
    const pos = src.getAttribute('position');
    if (!pos || pos.count === 0) continue;
    mesh.updateWorldMatrix(true, false);
    const g = new BufferGeometry();
    g.setAttribute('position', pos.clone());
    const nor = src.getAttribute('normal');
    if (nor) g.setAttribute('normal', nor.clone());
    if (src.index) g.setIndex(src.index.clone());
    g.applyMatrix4(mesh.matrixWorld);
    parts.push(g);
  }
  if (parts.length === 0) throw new Error('No hay terreno que exportar.');
  const allIndexed = parts.every((g) => g.index);
  const merged = mergeGeometries(allIndexed ? parts : parts.map((g) => (g.index ? g.toNonIndexed() : g)));
  if (!merged) throw new Error('No se pudo combinar la malla del terreno.');
  for (const g of parts) g.dispose();

  const out = new Mesh(
    merged,
    new MeshStandardMaterial({ color: 0x9a958a, roughness: 0.92, side: DoubleSide }),
  );
  out.name = 'TerrenoWeb_terrain';
  const result = await new GLTFExporter().parseAsync(out, { binary: true });
  merged.dispose();
  return new Blob([result as ArrayBuffer], { type: 'model/gltf-binary' });
}
