import './style.css';
import {
  ACESFilmicToneMapping,
  AgXToneMapping,
  MOUSE,
  PerspectiveCamera,
  Raycaster,
  Scene,
  SRGBColorSpace,
  Vector2,
  Vector3,
} from 'three';
import type Node from 'three/src/nodes/core/Node.js';
import { WebGPURenderer } from 'three/webgpu';
import {
  createAtmosphereUniforms,
  syncAtmosphereUniforms,
} from './atmosphere/atmosphereParams.js';
import { createSkyShader } from './atmosphere/skyShader.js';
import { SkyDome } from './atmosphere/SkyDome.js';
import { SkyEnvironmentIBL } from './atmosphere/SkyEnvironmentIBL.js';
import { SunLighting } from './atmosphere/SunLighting.js';
import { createSceneControls, type WorldViewId } from './core/controls.js';
import { createInitialState } from './core/state.js';
import { CliffRocksGPU } from './rocks/CliffRocksGPU.js';
import { IntertidalSkerries } from './rocks/IntertidalSkerries.js';
import { loadRockAssets } from './rocks/rockAssets.js';
import { StoneArchManager } from './rocks/StoneArchManager.js';
import { HorizonWater } from './scene/HorizonWater.js';
import {
  createArchModifierFromEndpoints,
  createSpireModifier,
  evalLocalTectonicDip,
  evalLocalTectonicStrike,
  KarstSDFWorld,
  type RaymarchHit,
} from './sdf/KarstSDF.js';
import { KarstTerrainMesh } from './sdf/KarstTerrainMesh.js';
import {
  TERRAIN_GRID,
  TERRAIN_HALF_WORLD,
  TERRAIN_WORLD_SIZE,
  TerrainGPU,
} from './terrain/TerrainGPU.js';
import { TerrainMesh } from './terrain/TerrainMesh.js';
import { loadTerrainTextures } from './terrain/terrainTextures.js';
import { ProceduralGrass } from './vegetation/ProceduralGrass.js';

interface AdapterInfoLike {
  description?: string;
  vendor?: string;
  architecture?: string;
  device?: string;
}

function formatGpuLabel(adapter: GPUAdapter): string {
  const info = (adapter as GPUAdapter & { info?: AdapterInfoLike }).info;
  if (!info) return 'GPU WebGPU';

  const raw =
    (info.description && info.description.trim()) ||
    [info.vendor, info.architecture].filter(Boolean).join(' ').trim() ||
    'GPU WebGPU';

  // Trim verbose ANGLE / Direct3D wrapper strings if present
  const cleaned = raw
    .replace(/^ANGLE\s*\(/i, '')
    .replace(/\)$/i, '')
    .replace(/\s+Direct3D11.*$/i, '')
    .replace(/\s+vs_\d+_\d+.*$/i, '')
    .trim();

  return cleaned.length > 34 ? `${cleaned.slice(0, 33)}…` : cleaned;
}

function showError(message: string): void {
  const dot = document.getElementById('gpu-dot');
  const status = document.getElementById('gpu-status');
  const overlay = document.getElementById('error-overlay');
  const msgEl = document.getElementById('error-message');

  if (dot) {
    dot.classList.remove('ready');
    dot.classList.add('error');
  }
  if (status) {
    status.textContent = 'WebGPU no disponible';
  }
  if (msgEl) {
    msgEl.textContent = message;
  }
  if (overlay) {
    overlay.classList.remove('hidden');
  }
}

async function bootstrap(): Promise<void> {
  const container = document.getElementById('app');
  if (!container) {
    throw new Error('No se encontró el contenedor #app.');
  }

  if (!('gpu' in navigator) || !navigator.gpu) {
    showError(
      'Tu navegador no expone navigator.gpu. Usa Chrome, Edge o Firefox recientes con WebGPU habilitado.',
    );
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    showError(
      'No se pudo obtener un adaptador WebGPU de hardware. Comprueba los drivers gráficos o la aceleración por hardware del navegador.',
    );
    return;
  }

  const state = createInitialState();

  const renderer = new WebGPURenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.toneMapping =
    state.toneMapping === 'agx' ? AgXToneMapping : ACESFilmicToneMapping;
  renderer.toneMappingExposure = state.exposure;
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.shadowMap.enabled = state.performance.shadowsEnabled;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, state.performance.maxPixelRatio));
  renderer.setSize(window.innerWidth, window.innerHeight);

  try {
    await renderer.init();
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    showError(`Error al inicializar WebGPURenderer: ${detail}`);
    return;
  }

  container.appendChild(renderer.domElement);

  const gpuLabel = formatGpuLabel(adapter);
  const cpuThreads = navigator.hardwareConcurrency ? `${navigator.hardwareConcurrency} hilos` : null;
  const deviceMem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  const ramLabel = typeof deviceMem === 'number' ? `≥${deviceMem} GB RAM` : null;
  const hwEl = document.getElementById('hud-hw');
  const drawingSize = new Vector2();

  const updateHardwareHud = (): void => {
    if (!hwEl) return;
    renderer.getDrawingBufferSize(drawingSize);
    const resLabel = `${Math.round(drawingSize.x)}×${Math.round(drawingSize.y)}`;
    const parts = [gpuLabel, resLabel, cpuThreads, ramLabel].filter(Boolean);
    hwEl.textContent = parts.join(' · ');
  };
  updateHardwareHud();

  const gpuDot = document.getElementById('gpu-dot');
  const gpuStatus = document.getElementById('gpu-status');
  if (gpuStatus) {
    gpuStatus.textContent = 'Cargando texturas y rocas 3D...';
  }

  const [textures, rockAssets] = await Promise.all([loadTerrainTextures(), loadRockAssets()]);

  if (gpuDot) {
    gpuDot.classList.add('ready');
  }
  if (gpuStatus) {
    gpuStatus.textContent = 'WebGPU Activo';
  }

  const scene = new Scene();

  const camera = new PerspectiveCamera(
    state.fov,
    window.innerWidth / window.innerHeight,
    0.2,
    28000,
  );
  // Postcard camera viewpoints for all 5 unified Asturian landmarks across the 700x700 m coastline
  const WORLD_VIEWS: Record<WorldViewId, { pos: Vector3; target: Vector3 }> = {
    diablo: { pos: new Vector3(-56, 46, -24), target: new Vector3(-104, 18, -132) },
    silencio: { pos: new Vector3(-52, 62, -26), target: new Vector3(64, 14, 42) },
    gulpiyuri: { pos: new Vector3(-190, 24, 84), target: new Vector3(-268, 10, 81) },
    bufones: { pos: new Vector3(382, 44, -52), target: new Vector3(282, 18, 24) },
    pradera: { pos: new Vector3(-48, 76, 188), target: new Vector3(145, 18, -120) },
  };

  const urlParams = new URLSearchParams(window.location.search);
  const benchmarkParam = urlParams.get('benchmark');
  const isBenchmarkMode = Boolean(benchmarkParam);
  if (urlParams.get('fft') === '0') {
    state.water.fftEnabled = false;
  }
  const initialCam =
    benchmarkParam === 'aerial'
      ? { pos: new Vector3(45, 310, -520), target: new Vector3(0, 18, 25) }
      : benchmarkParam === 'top'
        ? { pos: new Vector3(-120, 110, -20), target: new Vector3(-80, 20, -120) }
        : benchmarkParam === 'beach'
          ? { pos: new Vector3(28, 4.8, 36), target: new Vector3(64, 0.9, 58) }
          : benchmarkParam === 'rockclose'
            ? { pos: new Vector3(-86, 26, -98), target: new Vector3(-124, 21, -124) }
            : benchmarkParam === 'waterclose'
              ? { pos: new Vector3(26, 3.2, 34), target: new Vector3(54, 0.3, 66) }
              : benchmarkParam === 'watercloud'
                ? { pos: new Vector3(16, 6.5, -52), target: new Vector3(-108, 13, 62) }
                : benchmarkParam === 'sky'
                  ? { pos: new Vector3(-20, 34, -40), target: new Vector3(-165, 135, 38) }
                  : benchmarkParam && benchmarkParam in WORLD_VIEWS
                    ? WORLD_VIEWS[benchmarkParam as WorldViewId]
                    : WORLD_VIEWS.diablo;
  const BENCHMARK_CAM_POS = initialCam.pos;
  const BENCHMARK_CAM_TARGET = initialCam.target;
  camera.position.copy(BENCHMARK_CAM_POS);

  const uniforms = createAtmosphereUniforms(state);
  const skyShader = createSkyShader(uniforms);

  // Sync scene-level aerial perspective fog for PBR terrain and 3D rocks
  (scene as Scene & { fogNode: Node<'vec4'> }).fogNode = skyShader.createAerialFogNode();

  const terrainGPU = new TerrainGPU();
  terrainGPU.initCalaAsturiana(renderer);

  const skyDome = new SkyDome(skyShader);
  const skyIBL = new SkyEnvironmentIBL(renderer, skyShader);
  const terrainMesh = new TerrainMesh(terrainGPU, textures);
  const karstWorld = new KarstSDFWorld();
  const horizonWater = new HorizonWater(skyShader, uniforms, terrainGPU);
  const karstTerrain = new KarstTerrainMesh(
    textures,
    uniforms.uSunDir,
    uniforms.uTime,
    uniforms.uWindSpeed,
    horizonWater.uWindDir,
    skyShader,
    horizonWater.foamTex,
  );
  const cliffRocks = new CliffRocksGPU(rockAssets, textures);
  const intertidalSkerries = new IntertidalSkerries(rockAssets, textures, skyShader);
  const stoneArches = new StoneArchManager(rockAssets, cliffRocks.getMaterials());
  const proceduralGrass = new ProceduralGrass(
    uniforms.uSunDir,
    uniforms.uTime,
    uniforms.uWindSpeed,
    horizonWater.uWindDir,
    skyShader,
  );
  const sunLighting = new SunLighting(scene);

  // Initial sync + bake real PMREM IBL from physical sky + 3D volumetric clouds ONCE at startup!
  syncAtmosphereUniforms(uniforms, state, isBenchmarkMode ? 4.2 : 0.0);
  sunLighting.update(state, scene);
  skyIBL.bakeNow(scene);

  const getKarstParams = () => ({
    strataAngleRad: (state.terrain.strataAngleDeg * Math.PI) / 180,
    fractureStrength: state.terrain.sdfFracture,
    notchDepth: state.terrain.sdfNotchDepth,
  });

  const syncTerrainModeVisibility = (): void => {
    const isSDF = state.terrain.terrainMode === 'sdf';
    karstTerrain.setVisible(isSDF && state.terrain.showTerrain);
    intertidalSkerries.setVisible(isSDF && state.terrain.showTerrain);
    proceduralGrass.setEnabled(isSDF && state.terrain.showTerrain && state.vegetation.enabled);
    terrainMesh.mesh.visible = !isSDF && state.terrain.showTerrain;
    const hotbar = document.getElementById('tool-hotbar');
    if (hotbar) {
      hotbar.style.opacity = '1';
    }
  };

  let lastGroundHeight: Float32Array | null = null;

  const syncWaterlinePartialFromKarst = (bounds: {
    minX: number;
    maxX: number;
    minZ: number;
    maxZ: number;
  }): void => {
    const waterline = karstTerrain.updateWaterlineRegionInBounds(
      karstWorld,
      bounds,
      TERRAIN_GRID,
      TERRAIN_WORLD_SIZE,
      TERRAIN_HALF_WORLD,
      state.terrain.sdfNotchDepth,
    );
    terrainGPU.uploadHeightmapData(waterline);
  };

  const syncWaterlineOnlyFromKarst = (): void => {
    const { waterline, ground } = karstTerrain.buildWaterlineAndGroundHeightmaps(
      karstWorld,
      TERRAIN_GRID,
      TERRAIN_WORLD_SIZE,
      TERRAIN_HALF_WORLD,
      state.terrain.sdfNotchDepth,
    );
    lastGroundHeight = ground;
    terrainGPU.uploadHeightmapData(waterline);
    terrainGPU.uploadGroundHeightmapData(ground);
  };

  const syncWaterAndRocksFromKarst = (): void => {
    syncWaterlineOnlyFromKarst();
    cliffRocks.setVisible(state.terrain.rocksEnabled);
    if (state.terrain.rocksEnabled && lastGroundHeight) {
      cliffRocks.rebuildFromGroundHeightmap(
        lastGroundHeight,
        TERRAIN_GRID,
        TERRAIN_WORLD_SIZE,
        TERRAIN_HALF_WORLD,
        state.terrain.rockDensity,
        state.terrain.strataAngleDeg,
      );
    }
    sunLighting.markShadowDirty();
  };

  const rebuildAllGrass = (): void => {
    const isSDF = state.terrain.terrainMode === 'sdf';
    proceduralGrass.setEnabled(isSDF && state.terrain.showTerrain && state.vegetation.enabled);
    if (isSDF && state.vegetation.enabled) {
      proceduralGrass.rebuildAllFromChunks(
        karstTerrain.getChunkMeshes(),
        state.vegetation.density,
        state.terrain.strataAngleDeg,
      );
    } else {
      proceduralGrass.clearAll();
    }
  };

  const rebuildKarstSDFAndSyncWater = (): void => {
    const params = getKarstParams();
    karstTerrain.rebuildAllChunks(karstWorld, params);
    intertidalSkerries.syncFromFootprints(karstWorld.skerries);
    if (state.terrain.terrainMode === 'sdf') {
      syncWaterAndRocksFromKarst();
      rebuildAllGrass();
    }
  };

  rebuildKarstSDFAndSyncWater();
  syncTerrainModeVisibility();

  // Optional ground-hugging grass verification cameras positioned directly over real meadow geometry
  if (benchmarkParam === 'grassclose') {
    // Low grazing backlit close-up right inside the densest real meadow clump looking toward (-X, +Z) sun!
    const sample = proceduralGrass.getDensestMeadowSample() ?? new Vector3(135, 32, 115);
    const camX = sample.x + 12.0;
    const camZ = sample.z - 6.5;
    const camGroundY = karstWorld.evalTrueGroundHeight(camX, camZ, state.terrain.sdfNotchDepth);
    BENCHMARK_CAM_POS.set(camX, Math.max(camGroundY, sample.y) + 1.15, camZ);
    BENCHMARK_CAM_TARGET.set(sample.x - 4.0, sample.y + 0.45, sample.z + 2.2);
    camera.position.copy(BENCHMARK_CAM_POS);
  } else if (benchmarkParam === 'grassedge') {
    const gx = -46;
    const gz = -48;
    const gy = karstWorld.evalTrueGroundHeight(gx, gz, state.terrain.sdfNotchDepth);
    BENCHMARK_CAM_POS.set(gx, Math.max(gy, 18) + 4.2, gz);
    BENCHMARK_CAM_TARGET.set(-106, 16, -124);
    camera.position.copy(BENCHMARK_CAM_POS);
  }

  scene.add(skyDome.mesh);
  scene.add(terrainMesh.mesh);
  scene.add(karstTerrain.group);
  scene.add(intertidalSkerries.group);
  scene.add(cliffRocks.group);
  scene.add(stoneArches.group);
  scene.add(proceduralGrass.group);
  scene.add(horizonWater.mesh);

  const syncCameraAndExposure = (): void => {
    if (camera.fov !== state.fov) {
      camera.fov = state.fov;
      camera.updateProjectionMatrix();
    }
    renderer.toneMapping =
      state.toneMapping === 'agx' ? AgXToneMapping : ACESFilmicToneMapping;
    renderer.toneMappingExposure = state.exposure;
  };

  // 2-Click Stone Arch placement state (declared before syncBrushVisuals to avoid TDZ)
  let isDrawingArch = false;
  let archStartPoint: Vector3 | null = null;
  let archEndPoint: Vector3 | null = null;
  let archReadInFlight = false;
  let lastArchPreviewRead = 0;
  let rightDownX = 0;
  let rightDownY = 0;

  const cancelArchPlacement = (): void => {
    isDrawingArch = false;
    archStartPoint = null;
    archEndPoint = null;
    stoneArches.hidePreview();
  };

  const syncBrushVisuals = (): void => {
    const isArchTool = state.terrain.tool === 'arch';
    const cursorR = isArchTool
      ? 2.6
      : state.terrain.tool === 'spire'
        ? state.terrain.spireWidth * 0.7
        : state.terrain.radius;
    terrainGPU.uCursorRadius.value = cursorR;
    karstTerrain.uCursorRadius.value = cursorR;
    terrainMesh.uShowCursor.value = state.terrain.showCursor ? 1.0 : 0.0;
    karstTerrain.uShowCursor.value = state.terrain.showCursor ? 1.0 : 0.0;
    const strataRad = (state.terrain.strataAngleDeg * Math.PI) / 180;
    terrainMesh.uStrataAngleRad.value = strataRad;
    karstTerrain.uStrataAngleRad.value = strataRad;
    if (!isArchTool) {
      cancelArchPlacement();
    }
  };
  syncBrushVisuals();

  let rayPickDirty = true;
  let rocksDirty = false;
  let lastRockRebuildTime = 0;

  const rebuildRocksAndShadows = (): void => {
    syncTerrainModeVisibility();
    cliffRocks.setVisible(state.terrain.rocksEnabled);
    cliffRocks.setDebugRed(state.terrain.debugRocksRed);
    if (state.terrain.rocksEnabled && lastGroundHeight) {
      cliffRocks.rebuildFromGroundHeightmap(
        lastGroundHeight,
        TERRAIN_GRID,
        TERRAIN_WORLD_SIZE,
        TERRAIN_HALF_WORLD,
        state.terrain.rockDensity,
        state.terrain.strataAngleDeg,
      );
    }
    sunLighting.markShadowDirty();
    rocksDirty = false;
    lastRockRebuildTime = performance.now();
  };

  const syncPerformance = (): void => {
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, state.performance.maxPixelRatio));
    renderer.setSize(window.innerWidth, window.innerHeight);
    updateHardwareHud();
    renderer.shadowMap.enabled = state.performance.shadowsEnabled;
    sunLighting.sunLight.castShadow = state.performance.shadowsEnabled;
    if (state.performance.shadowsEnabled) {
      sunLighting.markShadowDirty();
    }
  };

  const controls = createSceneControls(
    camera,
    renderer.domElement,
    state,
    syncCameraAndExposure,
    {
      onTerrainModeChange: () => {
        syncTerrainModeVisibility();
        if (state.terrain.terrainMode === 'sdf') {
          rebuildKarstSDFAndSyncWater();
        } else {
          terrainGPU.initCalaAsturiana(renderer);
          rebuildRocksAndShadows();
        }
        controls.orbit.mouseButtons.LEFT = null;
        rayPickDirty = true;
      },
      onSDFRebuild: () => {
        if (state.terrain.terrainMode === 'sdf') {
          // Stream full island rebuild smoothly via dirty queue (zero UI freeze when sliding!)
          karstTerrain.queueAllChunks(controls.orbit.target.x, controls.orbit.target.z);
          syncWaterAndRocksFromKarst();
        }
      },
      onPresetCala: () => {
        if (state.terrain.terrainMode === 'sdf') {
          karstWorld.initCalaKarstPreset();
          rebuildKarstSDFAndSyncWater();
        } else {
          terrainGPU.initCalaAsturiana(renderer);
          rebuildRocksAndShadows();
        }
        rayPickDirty = true;
      },
      onPresetFlat: () => {
        if (state.terrain.terrainMode === 'sdf') {
          karstWorld.initFlatCoastPreset();
          rebuildKarstSDFAndSyncWater();
        } else {
          terrainGPU.initFlatPlane(renderer);
          rebuildRocksAndShadows();
        }
        rayPickDirty = true;
      },
      onErodeBurst: () => {
        if (state.terrain.terrainMode === 'sdf') {
          karstWorld.applyGlobalErosion(6);
          rebuildKarstSDFAndSyncWater();
        } else {
          terrainGPU.applyGlobalErosion(renderer, 10);
          rebuildRocksAndShadows();
        }
        rayPickDirty = true;
      },
      onBrushSettingsChange: syncBrushVisuals,
      onRocksSettingsChange: rebuildRocksAndShadows,
      onVegetationRebuild: rebuildAllGrass,
      onLiveArchChange: () => {
        if (state.terrain.terrainMode === 'sdf') {
          const dirty = karstWorld.updateLastArch(
            state.terrain.archHeight,
            state.terrain.archThickness,
            state.terrain.archTunnelScale,
          );
          if (dirty) {
            karstTerrain.markBoundsDirty(
              dirty,
              (dirty.minX + dirty.maxX) * 0.5,
              (dirty.minZ + dirty.maxZ) * 0.5,
            );
            karstWaterDirty = true;
          }
        }
      },
      onUndoArch: () => {
        if (state.terrain.terrainMode === 'sdf') {
          const dirty = karstWorld.undoModifier('arch');
          if (dirty) {
            karstTerrain.markBoundsDirty(dirty);
            karstWaterDirty = true;
          }
        } else if (stoneArches.undoLast()) {
          sunLighting.markShadowDirty();
        }
      },
      onClearArches: () => {
        if (state.terrain.terrainMode === 'sdf') {
          if (karstWorld.clearArchesOnly()) {
            karstTerrain.queueAllChunks(controls.orbit.target.x, controls.orbit.target.z);
            syncWaterAndRocksFromKarst();
          }
        } else if (stoneArches.getCount() > 0) {
          stoneArches.clearAll();
          sunLighting.markShadowDirty();
        }
      },
      onLiveSpireChange: () => {
        if (state.terrain.terrainMode === 'sdf') {
          const dirty = karstWorld.updateLastSpire(
            state.terrain.spireHeight,
            state.terrain.spireWidth,
            state.terrain.spireTiltDeg,
          );
          if (dirty) {
            karstTerrain.markBoundsDirty(
              dirty,
              (dirty.minX + dirty.maxX) * 0.5,
              (dirty.minZ + dirty.maxZ) * 0.5,
            );
            karstWaterDirty = true;
          }
        }
      },
      onUndoSpire: () => {
        if (state.terrain.terrainMode === 'sdf') {
          const dirty = karstWorld.undoModifier('fin');
          if (dirty) {
            karstTerrain.markBoundsDirty(dirty);
            karstWaterDirty = true;
          }
        }
      },
      onClearOverhangs: () => {
        if (state.terrain.terrainMode === 'sdf' && karstWorld.clearOverhangs()) {
          karstTerrain.queueAllChunks(controls.orbit.target.x, controls.orbit.target.z);
          syncWaterAndRocksFromKarst();
        }
      },
      onJumpView: (view: WorldViewId) => {
        const v = WORLD_VIEWS[view];
        camera.position.copy(v.pos);
        controls.syncFromCamera(v.target);
        rayPickDirty = true;
      },
      onPerformanceChange: syncPerformance,
    },
  );

  // Frame the natural stone arch, leaning fin & cove cleanly on startup
  controls.orbit.mouseButtons.LEFT = null;
  controls.syncFromCamera(BENCHMARK_CAM_TARGET);

  if (isBenchmarkMode) {
    controls.gui.hide();
    for (const id of ['hud', 'tool-hotbar', 'controls-hint']) {
      const el = document.getElementById(id);
      if (el) el.style.display = 'none';
    }
    state.terrain.showCursor = false;
    syncBrushVisuals();
  }

  controls.orbit.addEventListener('change', () => {
    rayPickDirty = true;
  });

  // Picking + Sculpting + Seamless Parabolic Arch + 3D Voladizo/Socavar brush interaction
  const raycaster = new Raycaster();
  const pointerNDC = new Vector2();
  const _zeroDir = raycaster.ray.direction;
  const karstHit: RaymarchHit = { hit: false, x: 0, y: 0, z: 0, nx: 0, ny: 1, nz: 0 };
  const lastKarstPickPoint = new Vector3();
  let lastKarstPickHit = false;
  let karstFlattenTargetY = 0;
  let karstCarveUndercut = false;
  let karstWaterDirty = false;
  let karstWaterPartialDirty = false;
  let karstShadowDirtyWhileDrag = false;
  let lastKarstWaterlineOnlySync = 0;
  let lastSculptShadowSync = 0;
  let karstSculptAccumDt = 0;
  let karstStrokeMinX = Infinity;
  let karstStrokeMaxX = -Infinity;
  let karstStrokeMinZ = Infinity;
  let karstStrokeMaxZ = -Infinity;
  let waterDirtyMinX = Infinity;
  let waterDirtyMaxX = -Infinity;
  let waterDirtyMinZ = Infinity;
  let waterDirtyMaxZ = -Infinity;
  let grassDirtyPending = false;
  let grassDirtyMinX = Infinity;
  let grassDirtyMaxX = -Infinity;
  let grassDirtyMinZ = Infinity;
  let grassDirtyMaxZ = -Infinity;

  let pointerInside = false;
  let isSculpting = false;
  let captureStrokePending = false;
  let cursorPressedSmooth = 0.0;

  const updatePointerNDC = (clientX: number, clientY: number): void => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNDC.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    pointerNDC.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  };

  /**
   * ~0.01 ms CPU SDF raymarch picker (replaces 250k-triangle Raycaster):
   * returns exact 3D hit point + surface normal on cliffs, overhangs, arches & y = 0 sea fallback!
   */
  const pickKarstSurface = (): boolean => {
    if (!pointerInside) {
      lastKarstPickHit = false;
      karstTerrain.uPickActive.value = 0.0;
      return false;
    }
    raycaster.setFromCamera(pointerNDC, camera);
    const o = raycaster.ray.origin;
    const d = raycaster.ray.direction;
    if (karstWorld.raymarchSurface(o.x, o.y, o.z, d.x, d.y, d.z, state.terrain.sdfNotchDepth, karstHit)) {
      lastKarstPickPoint.set(karstHit.x, karstHit.y, karstHit.z);
      lastKarstPickHit = true;
      karstTerrain.uPickPos.value.copy(lastKarstPickPoint);
      karstTerrain.uPickActive.value = 1.0;
      return true;
    }
    lastKarstPickHit = false;
    karstTerrain.uPickActive.value = 0.0;
    return false;
  };

  const sampleArchEndpointAsync = async (isStart: boolean): Promise<void> => {
    if (archReadInFlight) return;
    archReadInFlight = true;
    try {
      raycaster.setFromCamera(pointerNDC, camera);
      terrainGPU.updateRayPick(renderer, raycaster.ray.origin, raycaster.ray.direction, true);
      const res = await terrainGPU.readLatestPickPoint(renderer);
      if (!res.hit) return;

      if (isStart) {
        if (isDrawingArch) {
          archStartPoint = res.point.clone();
          archEndPoint = res.point.clone();
        }
      } else if (isDrawingArch && archStartPoint) {
        archEndPoint = res.point.clone();
        stoneArches.updatePreview(archStartPoint, archEndPoint, state.terrain.archHeight);
      }
    } finally {
      archReadInFlight = false;
    }
  };

  const domEl = renderer.domElement;
  domEl.addEventListener('contextmenu', (e) => e.preventDefault());

  window.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key === 'Escape' && isDrawingArch) {
      cancelArchPlacement();
    }
  });

  domEl.addEventListener('pointermove', (e: PointerEvent) => {
    pointerInside = true;
    rayPickDirty = true;
    karstCarveUndercut = e.shiftKey;
    updatePointerNDC(e.clientX, e.clientY);

    if (isDrawingArch && archStartPoint) {
      if (state.terrain.terrainMode === 'sdf') {
        if (pickKarstSurface()) {
          archEndPoint = lastKarstPickPoint.clone();
          stoneArches.updateDirectPreview(archStartPoint, archEndPoint, state.terrain.archHeight);
        }
      } else {
        const now = performance.now();
        if (now - lastArchPreviewRead > 55) {
          lastArchPreviewRead = now;
          void sampleArchEndpointAsync(false);
        }
      }
    }
  });

  domEl.addEventListener('pointerleave', () => {
    pointerInside = false;
    rayPickDirty = true;
    karstTerrain.uPickActive.value = 0.0;
    isSculpting = false;
    captureStrokePending = false;
  });

  domEl.addEventListener('pointerdown', (e: PointerEvent) => {
    if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }

    // Track right-click position so a quick right-click cancels an in-progress 2-click arch (while dragging still orbits!)
    if (e.button === 2) {
      rightDownX = e.clientX;
      rightDownY = e.clientY;
      return;
    }

    if (e.button === 0 && e.altKey) {
      controls.orbit.mouseButtons.LEFT = MOUSE.ROTATE;
      return;
    }
    controls.orbit.mouseButtons.LEFT = null;

    if (e.button === 0 && !e.altKey) {
      pointerInside = true;
      rayPickDirty = true;
      karstCarveUndercut = e.shiftKey;
      updatePointerNDC(e.clientX, e.clientY);

      if (state.terrain.terrainMode === 'sdf') {
        const hit = pickKarstSurface();
        if (state.terrain.tool === 'arch') {
          if (!hit) return;
          if (!isDrawingArch) {
            // Click 1: anchor start point A and start showing live preview line
            isDrawingArch = true;
            archStartPoint = lastKarstPickPoint.clone();
            archEndPoint = lastKarstPickPoint.clone();
          } else if (archStartPoint) {
            // Click 2: commit natural karst bridge connecting A <-> B!
            const startSnap = archStartPoint.clone();
            const endPt = lastKarstPickPoint.clone();
            cancelArchPlacement();
            const span = startSnap.distanceTo(endPt);
            if (span >= 8.0) {
              const mod = createArchModifierFromEndpoints(
                startSnap.x,
                startSnap.y,
                startSnap.z,
                endPt.x,
                endPt.y,
                endPt.z,
                state.terrain.archHeight,
                state.terrain.archThickness,
                state.terrain.archTunnelScale,
              );
              const dirty = karstWorld.addModifier(mod);
              karstTerrain.markBoundsDirty(
                dirty,
                (startSnap.x + endPt.x) * 0.5,
                (startSnap.z + endPt.z) * 0.5,
              );
              karstWaterDirty = true;
              syncWaterAndRocksFromKarst();
            }
          }
        } else if (state.terrain.tool === 'spire') {
          if (!hit) return;
          // Tool 6 (Farallón / Aguja): aligns coherently to local tectonic strike & dip with subtle per-click variation!
          const localStrike = evalLocalTectonicStrike(
            karstHit.x,
            karstHit.z,
            (state.terrain.strataAngleDeg * Math.PI) / 180,
          );
          const localDip = evalLocalTectonicDip(karstHit.x, karstHit.z);
          const jitter = (Math.random() - 0.5) * 0.42;
          const userTiltRad = (state.terrain.spireTiltDeg * Math.PI) / 180;
          const coherentTilt = localDip * 0.55 + userTiltRad * 0.55 + (Math.random() - 0.5) * 0.14;
          const spire = createSpireModifier(
            karstHit.x,
            karstHit.y,
            karstHit.z,
            localStrike - Math.PI * 0.5 + jitter,
            state.terrain.spireHeight * (0.92 + Math.random() * 0.16),
            state.terrain.spireWidth * (0.92 + Math.random() * 0.16),
            coherentTilt,
          );
          const dirty = karstWorld.addModifier(spire);
          karstTerrain.markBoundsDirty(dirty, karstHit.x, karstHit.z);
          karstWaterDirty = true;
        } else {
          isSculpting = true;
          karstFlattenTargetY = hit ? lastKarstPickPoint.y : 2.0;
        }
      } else if (state.terrain.tool === 'arch') {
        if (!isDrawingArch) {
          isDrawingArch = true;
          archStartPoint = null;
          archEndPoint = null;
          void sampleArchEndpointAsync(true);
        } else if (archStartPoint) {
          const startSnap = archStartPoint.clone();
          const endSnap = archEndPoint?.clone() ?? null;
          cancelArchPlacement();
          void (async () => {
            raycaster.setFromCamera(pointerNDC, camera);
            terrainGPU.updateRayPick(renderer, raycaster.ray.origin, raycaster.ray.direction, true);
            const finalPick = await terrainGPU.readLatestPickPoint(renderer);
            const endPt = finalPick.hit ? finalPick.point : endSnap;
            if (endPt) {
              const created = stoneArches.addArch(
                startSnap,
                endPt,
                state.terrain.archHeight,
                state.terrain.archThickness,
              );
              if (created) {
                sunLighting.markShadowDirty();
              }
            }
          })();
        }
      } else {
        isSculpting = true;
        captureStrokePending = true;
      }
    }
  });

  window.addEventListener('pointerup', (e: PointerEvent) => {
    // Quick right-click (< 6 px drag) cancels an active 2-click arch placement
    if (e.button === 2 && isDrawingArch) {
      const moved = Math.hypot(e.clientX - rightDownX, e.clientY - rightDownY);
      if (moved < 6) {
        cancelArchPlacement();
      }
      return;
    }

    if (e.button === 0) {
      if (isSculpting) {
        isSculpting = false;
        captureStrokePending = false;
        if (state.terrain.terrainMode === 'sdf') {
          karstSculptAccumDt = 0;
          if (karstStrokeMinX <= karstStrokeMaxX) {
            // Upgrade sculpted stroke chunks silently to full 4-tap SDF AO right on pointer-up,
            // then run exact Shadow Map + global BFS waterline + CliffRocksGPU once!
            karstTerrain.markBoundsDirty({
              minX: karstStrokeMinX,
              maxX: karstStrokeMaxX,
              minZ: karstStrokeMinZ,
              maxZ: karstStrokeMaxZ,
            });
            karstStrokeMinX = Infinity;
            karstStrokeMaxX = -Infinity;
            karstStrokeMinZ = Infinity;
            karstStrokeMaxZ = -Infinity;
            waterDirtyMinX = Infinity;
            waterDirtyMaxX = -Infinity;
            waterDirtyMinZ = Infinity;
            waterDirtyMaxZ = -Infinity;
            karstWaterPartialDirty = false;
            karstWaterDirty = true;
            karstShadowDirtyWhileDrag = false;
            sunLighting.markShadowDirty();
          } else {
            if (karstShadowDirtyWhileDrag) {
              sunLighting.markShadowDirty();
              karstShadowDirtyWhileDrag = false;
            }
            if (karstWaterDirty && !karstTerrain.hasPendingChunks()) {
              syncWaterAndRocksFromKarst();
              karstWaterDirty = false;
            }
          }
        } else if (rocksDirty) {
          rebuildRocksAndShadows();
        }
      }

      controls.orbit.mouseButtons.LEFT = null;
    }
  });

  const onResize = (): void => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, state.performance.maxPixelRatio));
    renderer.setSize(w, h);
    updateHardwareHud();
    rayPickDirty = true;
  };
  window.addEventListener('resize', onResize);

  const fpsEl = document.getElementById('fps-value');
  const msEl = document.getElementById('ms-value');
  const startTime = performance.now();
  let lastFrameTime = startTime;
  let lastHudUpdate = startTime;
  let smoothedMs = 16.6;
  let renderedFrames = 0;

  renderer.setAnimationLoop((now: number) => {
    const dtMs = Math.max(0.5, now - lastFrameTime);
    const dtSec = Math.min(dtMs * 0.001, 0.05);
    lastFrameTime = now;
    smoothedMs = smoothedMs * 0.9 + dtMs * 0.1;

    const elapsedSeconds = isBenchmarkMode ? 4.2 : (now - startTime) * 0.001;
    const cursorTarget = isSculpting || isDrawingArch ? 1.0 : 0.0;
    cursorPressedSmooth += (cursorTarget - cursorPressedSmooth) * Math.min(1.0, dtSec * 18.0);
    karstTerrain.uCursorPressed.value = cursorPressedSmooth;
    terrainMesh.uCursorPressed.value = cursorPressedSmooth;
    syncAtmosphereUniforms(uniforms, state, elapsedSeconds);
    horizonWater.update(renderer, elapsedSeconds, state.windSpeed, state.water);
    if (sunLighting.update(state, scene)) {
      skyIBL.requestRebake(now, 180);
    }
    skyIBL.updateIfDue(scene, now);
    skyDome.update(camera);
    if (controls.update(dtSec)) {
      rayPickDirty = true;
    }

    if (camera.position.y < 2.5) {
      camera.position.y = 2.5;
    }
    if (state.terrain.terrainMode === 'sdf') {
      karstTerrain.updateChunkMaterialLOD(camera.position);
      proceduralGrass.updateCameraAndSettings(camera.position, state.vegetation, isSculpting);
    }

    if (rayPickDirty) {
      if (state.terrain.terrainMode === 'sdf') {
        pickKarstSurface();
      } else if (pointerInside) {
        raycaster.setFromCamera(pointerNDC, camera);
        terrainGPU.updateRayPick(renderer, raycaster.ray.origin, raycaster.ray.direction, true);
      } else {
        terrainGPU.updateRayPick(renderer, camera.position, _zeroDir, false);
      }
      rayPickDirty = false;
    }

    if (captureStrokePending) {
      terrainGPU.captureStrokeTarget(renderer);
      captureStrokePending = false;
    }

    if (isSculpting) {
      if (state.terrain.terrainMode === 'sdf') {
        karstSculptAccumDt = Math.min(karstSculptAccumDt + dtSec, 0.085);
        // Apply next SDF brush tick ONLY once the current atomic chunk batch has committed
        // -> guarantees all adjacent chunks share the exact same SDF snapshot (ZERO chunk seams while dragging!)
        if (!karstTerrain.hasPendingChunks() && pickKarstSurface() && lastKarstPickHit) {
          const stepDt = karstSculptAccumDt;
          karstSculptAccumDt = 0;
          const t = state.terrain.tool;
          const estPad = state.terrain.radius + 4.0;
          const minYBefore = karstWorld.sampleMinBaseHeightInBounds({
            minX: karstHit.x - estPad,
            maxX: karstHit.x + estPad,
            minZ: karstHit.z - estPad,
            maxZ: karstHit.z + estPad,
          });
          let dirty = null;
          if (t === 'overhang') {
            // GUI dropdown sets default push/carve mode; holding Shift flips it dynamically!
            const effectiveCarve =
              state.terrain.overhangMode === 'carve' ? !karstCarveUndercut : karstCarveUndercut;
            dirty = karstWorld.applyOverhangBrush3D(
              karstHit.x,
              karstHit.y,
              karstHit.z,
              karstHit.nx,
              karstHit.ny,
              karstHit.nz,
              state.terrain.radius,
              state.terrain.strength,
              stepDt,
              effectiveCarve,
              state.terrain.overhangVerticalScale,
              state.terrain.overhangDepth,
            );
          } else if (
            t === 'strata' ||
            t === 'carve' ||
            t === 'erode' ||
            t === 'flatten' ||
            t === 'smooth'
          ) {
            // Effortless Shift modifiers: 1+Shift carves, 2+Shift raises, 3+Shift flattens!
            const effectiveTool =
              t === 'strata' && karstCarveUndercut
                ? 'carve'
                : t === 'carve' && karstCarveUndercut
                  ? 'strata'
                  : t === 'smooth' && karstCarveUndercut
                    ? 'flatten'
                    : t;
            dirty = karstWorld.applyBrushStroke(
              effectiveTool,
              karstHit.x,
              karstHit.z,
              state.terrain.radius,
              state.terrain.strength,
              stepDt,
              (state.terrain.strataAngleDeg * Math.PI) / 180,
              state.terrain.strataDip,
              karstFlattenTargetY,
              karstHit.y,
              karstHit.nx,
              karstHit.ny,
              karstHit.nz,
            );
          }
          if (dirty) {
            if (dirty.minX < karstStrokeMinX) karstStrokeMinX = dirty.minX;
            if (dirty.maxX > karstStrokeMaxX) karstStrokeMaxX = dirty.maxX;
            if (dirty.minZ < karstStrokeMinZ) karstStrokeMinZ = dirty.minZ;
            if (dirty.maxZ > karstStrokeMaxZ) karstStrokeMaxZ = dirty.maxZ;
            if (dirty.minX < grassDirtyMinX) grassDirtyMinX = dirty.minX;
            if (dirty.maxX > grassDirtyMaxX) grassDirtyMaxX = dirty.maxX;
            if (dirty.minZ < grassDirtyMinZ) grassDirtyMinZ = dirty.minZ;
            if (dirty.maxZ > grassDirtyMaxZ) grassDirtyMaxZ = dirty.maxZ;
            grassDirtyPending = true;
            proceduralGrass.hideChunksInBounds(dirty);
            karstTerrain.markBoundsDirty(dirty, lastKarstPickPoint.x, lastKarstPickPoint.z);
            karstWaterDirty = true;

            // Check min height BEFORE and AFTER stroke so carving high cliffs down to sea level ALWAYS updates water!
            const minYAfter = karstWorld.sampleMinBaseHeightInBounds(dirty);
            if (minYBefore < 6.0 || minYAfter < 6.0 || karstHit.y < 6.5 || t === 'overhang') {
              if (dirty.minX < waterDirtyMinX) waterDirtyMinX = dirty.minX;
              if (dirty.maxX > waterDirtyMaxX) waterDirtyMaxX = dirty.maxX;
              if (dirty.minZ < waterDirtyMinZ) waterDirtyMinZ = dirty.minZ;
              if (dirty.maxZ > waterDirtyMaxZ) waterDirtyMaxZ = dirty.maxZ;
              karstWaterPartialDirty = true;
            }
          }
        }
      } else {
        terrainGPU.applyBrush(renderer, state.terrain, dtSec);
        sunLighting.markShadowDirty();

        if (state.terrain.rocksEnabled && lastGroundHeight) {
          cliffRocks.rebuildFromGroundHeightmap(
            lastGroundHeight,
            TERRAIN_GRID,
            TERRAIN_WORLD_SIZE,
            TERRAIN_HALF_WORLD,
            state.terrain.rockDensity,
            state.terrain.strataAngleDeg,
          );
          lastRockRebuildTime = now;
          rocksDirty = false;
        }

        if (pointerInside) {
          raycaster.setFromCamera(pointerNDC, camera);
          terrainGPU.updateRayPick(renderer, raycaster.ray.origin, raycaster.ray.direction, true);
        }
      }
    }

    // Drain pending Surface Nets chunks within a tight CPU frame budget:
    // - Dragging: ~4.5 ms / 3 chunks max -> keeps total frame time <= ~13 ms (70-90+ FPS!)
    // - Idle/post-stroke AO upgrade: ~6.5 ms / 4 chunks max -> silky 60+ FPS with zero hitch!
    if (state.terrain.terrainMode === 'sdf' && karstTerrain.hasPendingChunks()) {
      const committed = karstTerrain.processDirtyQueue(
        karstWorld,
        getKarstParams(),
        isSculpting ? 3 : 4,
        isSculpting ? 4.5 : 6.5,
        isSculpting,
      );
      if (committed) {
        if (isSculpting) {
          // Throttle expensive 2048x2048 shadow map rebuilds to ~9 Hz while dragging (exact rebuild on pointerup!)
          if (now - lastSculptShadowSync > 110) {
            sunLighting.markShadowDirty();
            lastSculptShadowSync = now;
            karstShadowDirtyWhileDrag = false;
          } else {
            karstShadowDirtyWhileDrag = true;
          }

          // Partial DirtyBoundsXZ waterline sync throttled at ~100 ms (~0.15 ms CPU; ZERO global BFS/rocks while dragging!)
          if (
            karstWaterPartialDirty &&
            waterDirtyMinX <= waterDirtyMaxX &&
            now - lastKarstWaterlineOnlySync > 100
          ) {
            syncWaterlinePartialFromKarst({
              minX: waterDirtyMinX,
              maxX: waterDirtyMaxX,
              minZ: waterDirtyMinZ,
              maxZ: waterDirtyMaxZ,
            });
            waterDirtyMinX = Infinity;
            waterDirtyMaxX = -Infinity;
            waterDirtyMinZ = Infinity;
            waterDirtyMaxZ = -Infinity;
            karstWaterPartialDirty = false;
            lastKarstWaterlineOnlySync = now;
          }
        } else {
          // Pointer is up (or arch/spire/slider edit finished): exact Shadow Map + global BFS waterline + rocks!
          sunLighting.markShadowDirty();
          karstShadowDirtyWhileDrag = false;
          if (karstWaterDirty && !karstTerrain.hasPendingChunks()) {
            syncWaterAndRocksFromKarst();
            if (grassDirtyPending && state.vegetation.enabled && grassDirtyMinX <= grassDirtyMaxX) {
              proceduralGrass.rebuildChunksInBounds(
                karstTerrain.getChunkMeshes(),
                {
                  minX: grassDirtyMinX,
                  maxX: grassDirtyMaxX,
                  minZ: grassDirtyMinZ,
                  maxZ: grassDirtyMaxZ,
                },
                state.vegetation.density,
                state.terrain.strataAngleDeg,
              );
              grassDirtyMinX = Infinity;
              grassDirtyMaxX = -Infinity;
              grassDirtyMinZ = Infinity;
              grassDirtyMaxZ = -Infinity;
              grassDirtyPending = false;
            }
            lastKarstWaterlineOnlySync = now;
            karstWaterDirty = false;
          }
        }
      }
    } else if (!isSculpting) {
      karstSculptAccumDt = 0;
      if (karstShadowDirtyWhileDrag) {
        sunLighting.markShadowDirty();
        karstShadowDirtyWhileDrag = false;
      }
      if (karstWaterDirty) {
        syncWaterAndRocksFromKarst();
        karstWaterDirty = false;
      }
      if (grassDirtyPending && state.vegetation.enabled && grassDirtyMinX <= grassDirtyMaxX) {
        proceduralGrass.rebuildChunksInBounds(
          karstTerrain.getChunkMeshes(),
          {
            minX: grassDirtyMinX,
            maxX: grassDirtyMaxX,
            minZ: grassDirtyMinZ,
            maxZ: grassDirtyMaxZ,
          },
          state.vegetation.density,
          state.terrain.strataAngleDeg,
        );
        grassDirtyMinX = Infinity;
        grassDirtyMaxX = -Infinity;
        grassDirtyMinZ = Infinity;
        grassDirtyMaxZ = -Infinity;
        grassDirtyPending = false;
      }
    }

    renderer.render(scene, camera);
    renderedFrames++;
    if (isBenchmarkMode && renderedFrames === 4) {
      document.body.dataset.renderReady = 'true';
    }

    if (now - lastHudUpdate > 250) {
      lastHudUpdate = now;
      const fps = Math.round(1000 / Math.max(smoothedMs, 0.1));
      if (fpsEl) {
        fpsEl.textContent = `${fps} FPS`;
      }
      if (msEl) {
        msEl.textContent = `${smoothedMs.toFixed(1)} ms`;
      }
    }
  });
}

bootstrap().catch((err) => {
  const detail = err instanceof Error ? err.message : String(err);
  showError(`Error inesperado al arrancar: ${detail}`);
});
