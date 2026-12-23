import type { BeachStones } from '../rocks/BeachStones.js';
import type { CliffRocksGPU } from '../rocks/CliffRocksGPU.js';
import type { SurroundingTerrain } from '../scene/SurroundingTerrain.js';
import type { KarstSDFParams, KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { KarstTerrainMesh } from '../sdf/KarstTerrainMesh.js';
import { landOf, loadRealMap, type RealMap, realMapHeights } from '../sdf/realMap.js';
import type { ProceduralGrass } from '../vegetation/ProceduralGrass.js';
import { isRealMap, type MapId } from './maps.js';

interface MapSystems {
  world: KarstSDFWorld;
  terrain: KarstTerrainMesh;
  surroundings: SurroundingTerrain;
  plants: ProceduralGrass;
  rocks: CliffRocksGPU;
  stones: BeachStones;
  getParams: () => KarstSDFParams;
}

type Progress = (fraction: number) => Promise<void>;
const silent: Progress = async () => {};

/** Puts a map in place: its kind of rock, the land around it and, for a fresh start, its heights. */
export class MapLoader {
  constructor(private readonly sys: MapSystems) {}

  /**
   * Opens a map. `fillHeights` sets the ground of the editable square: the map's own by default, or that of a saved
   * scene. The caller rebuilds the square's meshes.
   */
  async open(id: MapId, onProgress = silent, fillHeights?: () => void): Promise<RealMap | null> {
    const { world, terrain, surroundings, plants, rocks, stones, getParams } = this.sys;
    const map = isRealMap(id) ? await loadRealMap(id) : null;
    if (fillHeights) fillHeights();
    else if (map) world.initRealMap(realMapHeights(map));
    else world.initCalaKarstPreset();
    world.mapId = id;
    world.land = map && landOf(map);
    terrain.setMap(map);
    if (map) await terrain.loadTurf();
    terrain.setLayeredRock(map !== null);
    rocks.setLayeredRock(map !== null);
    stones.setWorld(map && world);
    // After the heights: its cliffs overlap the edge of the square.
    if (map) await surroundings.show(map, terrain.getLayeredMaterials(), terrain.canopy(), world, getParams(), onProgress);
    else surroundings.hide();
    if (map) await plants.loadScrub();
    plants.setRealGround(world.land, surroundings.plantable);
    return map;
  }

  /** The heights of the open map as they came. The caller brings the meshes up to date. */
  async restoreGround(): Promise<void> {
    const { world } = this.sys;
    const { mapId, land } = world;
    if (isRealMap(mapId)) world.initRealMap(realMapHeights(await loadRealMap(mapId)));
    else world.initCalaKarstPreset();
    world.mapId = mapId;
    world.land = land;
  }
}
