import type { BeachStones } from '../rocks/BeachStones.js';
import type { CliffRocksGPU } from '../rocks/CliffRocksGPU.js';
import type { HorizonWater } from '../scene/HorizonWater.js';
import type { SurroundingTerrain } from '../scene/SurroundingTerrain.js';
import type { KarstSDFParams, KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { KarstTerrainMesh } from '../sdf/KarstTerrainMesh.js';
import { landOf, loadRealMap, type RealMap, realMapHeights } from '../sdf/realMap.js';
import type { ProceduralGrass } from '../vegetation/ProceduralGrass.js';
import { lerp, ramp, wobble } from '../sculpt/geology.js';
import { tendSprings } from '../sculpt/springs.js';
import { dressMap } from '../sdf/dressMap.js';
import { SDF_HALF_XZ, SDF_HMAP_RES, SDF_WORLD_XZ } from '../sdf/karstTypes.js';
import { hasLand, type MapId } from './maps.js';

/** Meadow twelve metres over the sea, with beaches around it. */
function flatIsland(): Float32Array {
  const n = SDF_HMAP_RES;
  const cell = SDF_WORLD_XZ / (n - 1);
  return Float32Array.from({ length: n * n }, (_, k) => {
    const [x, z] = [(k % n) * cell - SDF_HALF_XZ, Math.floor(k / n) * cell - SDF_HALF_XZ];
    const r = Math.hypot(x, z) + wobble(x, z, 120, 3) * 34 + wobble(x, z, 41, 4) * 9;
    return lerp(-15, 12 + wobble(x, z, 60, 5) * 0.7, ramp(262, 168, r));
  });
}

interface MapSystems {
  world: KarstSDFWorld;
  terrain: KarstTerrainMesh;
  surroundings: SurroundingTerrain;
  sea: HorizonWater;
  plants: ProceduralGrass;
  rocks: CliffRocksGPU;
  stones: BeachStones;
  getParams: () => KarstSDFParams;
  /** The rock of the map is known, though nothing of it has been meshed. */
  onRock: () => void;
}

type Progress = (fraction: number) => Promise<void>;
const silent: Progress = async () => {};

/** The ground of a map as it comes, with all there is on it. */
function lay(world: KarstSDFWorld, map: RealMap): void {
  world.initRealMap(realMapHeights(map));
  dressMap(world, map.extras);
  tendSprings(world, null);
}

/** The ground of a map, and nothing of what it takes to draw it. See `MapLoader.open`. */
export async function prepareGround(world: KarstSDFWorld, id: MapId, fillHeights?: () => void): Promise<RealMap | null> {
  const map = hasLand(id) ? await loadRealMap(id) : null;
  if (fillHeights) {
    fillHeights();
    tendSprings(world, map && realMapHeights(map));
  } else if (map) lay(world, map);
  else world.initCalaKarstPreset();
  world.mapId = id;
  world.land = map && landOf(map);
  // Before the threads get their own copy of the map: beds are worn smooth, and there is no scrub in the water.
  world.wetBeds();
  world.follow();
  return map;
}

/** Puts a map in place: its kind of rock, the land around it and, for a fresh start, its heights. */
export class MapLoader {
  constructor(private readonly sys: MapSystems) {}

  /**
   * Opens a map. `fillHeights` sets the ground of the editable square: the map's own by default, or that of a saved
   * scene. `prepared`: from `prepareGround`, if that has been done. The caller rebuilds the square's meshes.
   */
  async open(id: MapId, onProgress = silent, fillHeights?: () => void, prepared?: Promise<RealMap | null>): Promise<RealMap | null> {
    const { world, terrain, surroundings, sea, plants, rocks, stones, getParams, onRock } = this.sys;
    const map = await (prepared ?? prepareGround(world, id, fillHeights));
    terrain.setMap(map);
    if (map) await terrain.loadTurf();
    terrain.setLayeredRock(map !== null);
    rocks.setLayeredRock(map !== null);
    stones.setWorld(map && world);
    onRock();
    // After the heights: its cliffs overlap the edge of the square.
    if (map) await surroundings.show(map, terrain.getLayeredMaterials(), terrain.canopy(), (t) => terrain.tileAround(world, map, t, getParams()), (t) => terrain.tileInDetail(world, t, getParams()), onProgress);
    else surroundings.hide();
    // Reefs and beaches of the land around: the sea has to know them too.
    const { land } = world;
    sea.setAround(null);
    if (map) void terrain.shallowsAround(world, getParams()).then((heights) => land === world.land && sea.setAround(heights));
    if (map) await plants.loadScrub();
    plants.setRealGround(world.land, surroundings.plantable);
    return map;
  }

  /** A low and level island, to start from nothing, in the place of the open map. The caller brings the meshes up to date. */
  layFlat(): void {
    const { world } = this.sys;
    const { mapId, land } = world;
    world.initRealMap(flatIsland());
    // Scrub would hide the shapes one starts with.
    world.paint.dab('meadow', 0, 0, 290, 1);
    world.mapId = mapId;
    world.land = land;
    world.wetBeds();
    world.follow();
  }

  /** The heights of the open map as they came. The caller brings the meshes up to date. */
  async restoreGround(): Promise<void> {
    const { world } = this.sys;
    const { mapId, land } = world;
    if (hasLand(mapId)) lay(world, await loadRealMap(mapId));
    else world.initCalaKarstPreset();
    world.mapId = mapId;
    world.land = land;
    world.wetBeds();
    world.follow();
  }
}
