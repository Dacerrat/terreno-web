import { Vector3 } from 'three';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { ProceduralGrass } from '../vegetation/ProceduralGrass.js';
import { type CameraView, type MapId, placesOf } from './maps.js';

// Fixed cameras used by scripts/capture-benchmark.mjs (?benchmark=<name>), on the first island
const BENCHMARK_VIEWS: Record<string, CameraView> = {
  aerial: { pos: new Vector3(45, 310, -520), target: new Vector3(0, 18, 25) },
  top: { pos: new Vector3(-120, 110, -20), target: new Vector3(-80, 20, -120) },
  beach: { pos: new Vector3(28, 4.8, 36), target: new Vector3(64, 0.9, 58) },
  rockclose: { pos: new Vector3(-86, 26, -98), target: new Vector3(-124, 21, -124) },
  waterclose: { pos: new Vector3(26, 3.2, 34), target: new Vector3(54, 0.3, 66) },
  watercloud: { pos: new Vector3(16, 6.5, -52), target: new Vector3(-108, 13, 62) },
  sky: { pos: new Vector3(-20, 34, -40), target: new Vector3(-165, 135, 38) },
};

/** A copy of the camera to start with: that of ?benchmark= or ?view=, or the first place of the map. */
export function resolveInitialCamera(map: MapId, name: string | null): CameraView {
  const places = placesOf(map);
  const v = (name && BENCHMARK_VIEWS[name]) || (places.find((p) => p.id === name) ?? places[0]).view;
  return { pos: v.pos.clone(), target: v.target.clone() };
}

/** Ground-hugging grass verification cameras, positioned over real meadow geometry once it exists. */
export function applyGrassBenchmarkCamera(
  benchmarkParam: string | null,
  view: CameraView,
  karstWorld: KarstSDFWorld,
  grass: ProceduralGrass,
  notchDepth: number,
): boolean {
  if (benchmarkParam === 'grassclose') {
    // Low grazing backlit close-up right inside the densest real meadow clump looking toward (-X, +Z) sun!
    const sample = grass.getDensestMeadowSample() ?? new Vector3(135, 32, 115);
    const camX = sample.x + 12.0;
    const camZ = sample.z - 6.5;
    const camGroundY = karstWorld.evalTrueGroundHeight(camX, camZ, notchDepth);
    view.pos.set(camX, Math.max(camGroundY, sample.y) + 1.15, camZ);
    view.target.set(sample.x - 4.0, sample.y + 0.45, sample.z + 2.2);
    return true;
  }
  if (benchmarkParam === 'grassedge') {
    const gx = -46;
    const gz = -48;
    const gy = karstWorld.evalTrueGroundHeight(gx, gz, notchDepth);
    view.pos.set(gx, Math.max(gy, 18) + 4.2, gz);
    view.target.set(-106, 16, -124);
    return true;
  }
  if (benchmarkParam === 'vegtop') {
    // Near-vertical top-down inspection (~14 m above meadow + shrub + rock boundary)
    const sample = grass.getDensestMeadowSample() ?? new Vector3(135, 32, 115);
    const groundY = karstWorld.evalTrueGroundHeight(sample.x, sample.z, notchDepth);
    view.pos.set(sample.x + 1.8, Math.max(groundY, sample.y) + 14.5, sample.z - 2.2);
    view.target.set(sample.x, Math.max(groundY, sample.y), sample.z);
    return true;
  }
  if (benchmarkParam === 'vegmacro') {
    // Ultra-close ground macro (~0.85 m above soil) inspecting blades, clover carpet, ferns & ground seam
    const sample = grass.getDensestMeadowSample() ?? new Vector3(135, 32, 115);
    const camX = sample.x + 2.4;
    const camZ = sample.z - 1.8;
    const camGroundY = karstWorld.evalTrueGroundHeight(camX, camZ, notchDepth);
    view.pos.set(camX, Math.max(camGroundY, sample.y) + 0.85, camZ);
    view.target.set(sample.x - 1.2, sample.y + 0.12, sample.z + 0.9);
    return true;
  }
  if (benchmarkParam === 'vegshrub') {
    // Mid-close oblique view over mixed meadow, gorse/heather thickets, ferns & cliff rock border
    const gx = -102;
    const gz = -48;
    const gy = karstWorld.evalTrueGroundHeight(gx, gz, notchDepth);
    view.pos.set(gx, Math.max(gy, 22) + 5.5, gz);
    view.target.set(-124, Math.max(gy, 22) - 2.5, -72);
    return true;
  }
  return false;
}
