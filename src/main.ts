import './style.css';
import {
  ACESFilmicToneMapping,
  AgXToneMapping,
  PerspectiveCamera,
  Scene,
  SRGBColorSpace,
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
import { applyGrassBenchmarkCamera, resolveInitialCamera, WORLD_VIEWS } from './core/cameraViews.js';
import { createSceneControls, type SceneControls, type WorldViewId } from './core/controls.js';
import { Hud, hideOverlaysForBenchmark, setGpuStatus, showError } from './core/hud.js';
import { L } from './core/i18n.js';
import { createAssetLoadingManager, hideLoading, nextPaint, setLoading } from './core/loadingScreen.js';
import { SculptInteraction } from './core/SculptInteraction.js';
import { importIntoWorld, loadAutosave, ScenePersistence, showToast } from './core/ScenePersistence.js';
import { applySettings } from './core/sceneIO.js';
import { advanceDayCycle, applyTimeOfDay, createInitialState } from './core/state.js';
import { TerrainSync } from './core/TerrainSync.js';
import { CliffRocksGPU, ROCK_DETAIL_LAYER } from './rocks/CliffRocksGPU.js';
import { IntertidalSkerries } from './rocks/IntertidalSkerries.js';
import { loadRockAssets } from './rocks/rockAssets.js';
import { StoneArchManager } from './rocks/StoneArchManager.js';
import { HorizonWater } from './scene/HorizonWater.js';
import { KarstSDFWorld } from './sdf/KarstSDF.js';
import { KarstTerrainMesh } from './sdf/KarstTerrainMesh.js';
import { TerrainGPU } from './terrain/TerrainGPU.js';
import { TerrainMesh } from './terrain/TerrainMesh.js';
import { loadTerrainTextures } from './terrain/terrainTextures.js';
import { ProceduralGrass } from './vegetation/ProceduralGrass.js';
import { PostFX } from './render/PostFX.js';
import { DynamicResolution } from './render/DynamicResolution.js';
import { SeaSpray } from './scene/SeaSpray.js';

import { SkyVisibilityBaker } from './lighting/skyVisibility.js';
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

  const urlParams = new URLSearchParams(window.location.search);
  const benchmarkParam = urlParams.get('benchmark');
  const isBenchmarkMode = Boolean(benchmarkParam);
  // Benchmark renders freeze time (default 4.2 s); ?t= picks another instant.
  const benchmarkTime = Number.parseFloat(urlParams.get('t') ?? '') || 4.2;
  if (urlParams.get('fft') === '0') {
    state.water.fftEnabled = false;
  }
  if (urlParams.get('spray') === '0') {
    state.water.spray = false;
  }
  if (urlParams.get('postfx') === '0') {
    state.postfx.enabled = false;
  }

  // Restore the last session (settings now, terrain once the SDF world exists). Never in benchmark mode.
  const savedScene = isBenchmarkMode ? null : await loadAutosave();
  if (savedScene) {
    applySettings(state, savedScene.header.settings);
  }
  // ?hora=19.5 puts the sun at that solar time (the cycle stays off).
  const hourParam = Number.parseFloat(urlParams.get('hora') ?? '');
  if (Number.isFinite(hourParam)) {
    state.dayCycle.timeOfDay = ((hourParam % 24) + 24) % 24;
    applyTimeOfDay(state);
  }

  const renderer = new WebGPURenderer({
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.toneMapping = state.toneMapping === 'agx' ? AgXToneMapping : ACESFilmicToneMapping;
  renderer.toneMappingExposure = state.exposure;
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.shadowMap.enabled = state.performance.shadowsEnabled;
  // Render resolution: device pixel ratio (capped) times a fixed or automatic scale. Captures always
  // render at full scale so they stay comparable.
  const dynamicResolution = new DynamicResolution(60, 0.6);
  const applyPixelRatio = (): void => {
    const setting = state.performance.renderScale;
    const scale = isBenchmarkMode ? 1 : setting === 'auto' ? dynamicResolution.scale : setting;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, state.performance.maxPixelRatio) * scale);
    renderer.setSize(window.innerWidth, window.innerHeight);
  };
  applyPixelRatio();

  try {
    await renderer.init();
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    showError(`Error al inicializar WebGPURenderer: ${detail}`);
    return;
  }

  container.appendChild(renderer.domElement);

  const hud = new Hud(adapter, renderer);
  hud.updateHardware();

  setGpuStatus(L('Loading textures and 3D rocks...', 'Cargando texturas y rocas 3D...'));
  setLoading(L('Downloading textures and 3D rocks…', 'Descargando texturas y rocas 3D…'), 0.05);
  const assetManager = createAssetLoadingManager(0.05, 0.7);
  const [textures, rockAssets] = await Promise.all([
    loadTerrainTextures(assetManager),
    loadRockAssets(assetManager),
  ]);
  setGpuStatus(L('WebGPU Active', 'WebGPU Activo'), true);
  setLoading(
    savedScene
      ? L('Restoring your last scene…', 'Restaurando tu última escena…')
      : L('Generating karst coastline…', 'Generando la costa kárstica…'),
    0.75,
  );
  await nextPaint();

  const scene = new Scene();
  const camera = new PerspectiveCamera(state.fov, window.innerWidth / window.innerHeight, 0.2, 28000);

  // ?view=diablo|silencio|gulpiyuri|bufones|pradera opens at one of the postcard viewpoints
  const viewParam = urlParams.get('view');
  const startView = resolveInitialCamera(benchmarkParam ?? viewParam);
  if (savedScene?.header.camera && !viewParam) {
    startView.pos.fromArray(savedScene.header.camera.pos);
    startView.target.fromArray(savedScene.header.camera.target);
  }
  // ?cam=x,y,z,tx,ty,tz: exact camera (position, look-at), handy for checks and shareable shots.
  const camParam = (urlParams.get('cam') ?? '').split(',').map(Number);
  if (camParam.length === 6 && camParam.every(Number.isFinite)) {
    startView.pos.set(camParam[0], camParam[1], camParam[2]);
    startView.target.set(camParam[3], camParam[4], camParam[5]);
  }
  camera.position.copy(startView.pos);

  // ---- Atmosphere ----
  const uniforms = createAtmosphereUniforms(state);
  const skyShader = createSkyShader(uniforms);
  // Scene-level aerial perspective fog for PBR terrain and 3D rocks
  (scene as Scene & { fogNode: Node<'vec4'> }).fogNode = skyShader.createAerialFogNode();

  // ---- World systems ----
  const terrainGPU = new TerrainGPU();
  terrainGPU.initCalaAsturiana(renderer);

  const skyDome = new SkyDome(skyShader);
  const skyIBL = new SkyEnvironmentIBL(renderer, skyShader);
  const terrainMesh = new TerrainMesh(terrainGPU, textures);
  const karstWorld = new KarstSDFWorld();
  if (savedScene) {
    importIntoWorld(karstWorld, savedScene);
  }
  const horizonWater = new HorizonWater(skyShader, uniforms, terrainGPU);
  // Small rocks live on their own layer: the main camera draws them, the water reflection does not.
  camera.layers.enable(ROCK_DETAIL_LAYER);
  horizonWater.excludeLayerFromReflection(camera, ROCK_DETAIL_LAYER);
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
  horizonWater.setLights([sunLighting.sunLight, sunLighting.hemiLight]);

  // Initial sync + bake real PMREM IBL from physical sky + 3D volumetric clouds ONCE at startup!
  syncAtmosphereUniforms(uniforms, state, isBenchmarkMode ? 4.2 : 0.0);
  sunLighting.update(state, scene);
  skyIBL.bakeNow(scene);

  const sync = new TerrainSync(state, {
    renderer,
    karstWorld,
    karstTerrain,
    terrainGPU,
    terrainMesh,
    cliffRocks,
    intertidalSkerries,
    proceduralGrass,
    sunLighting,
    coastalWaves: horizonWater.coastalWaves,
  });
  setLoading(L('Meshing cliffs, rocks & grass…', 'Mallando acantilados, rocas y hierba…'), 0.82);
  await nextPaint();
  sync.rebuildKarstAndSyncWater();
  sync.syncTerrainModeVisibility();

  if (applyGrassBenchmarkCamera(benchmarkParam, startView, karstWorld, proceduralGrass, state.terrain.sdfNotchDepth)) {
    camera.position.copy(startView.pos);
  }

  scene.add(
    skyDome.mesh,
    terrainMesh.mesh,
    karstTerrain.group,
    intertidalSkerries.group,
    cliffRocks.group,
    stoneArches.group,
    proceduralGrass.group,
    horizonWater.mesh,
  );

  // Wave-impact spray against rock walls (sites rescanned whenever the terrain changes).
  const seaSpray = new SeaSpray(karstWorld, uniforms, horizonWater.uWindDir, () => state.terrain.sdfNotchDepth);
  if (isBenchmarkMode) seaSpray.scanNow();
  // Sky visibility & sea-level sun shadow traced through the terrain SDF (baked in the background).
  const skyVisBaker = new SkyVisibilityBaker(karstWorld, () => state.terrain.sdfNotchDepth);
  if (isBenchmarkMode) skyVisBaker.bakeNow(uniforms.uSunDir.value);
  scene.add(seaSpray.sprite);

  // ---- Interaction ----
  let controls!: SceneControls;
  const interaction = new SculptInteraction({
    state,
    camera,
    renderer,
    getOrbit: () => controls.orbit,
    karstWorld,
    karstTerrain,
    terrainGPU,
    terrainMesh,
    stoneArches,
    sunLighting,
    sync,
  });

  const syncCameraAndExposure = (): void => {
    if (camera.fov !== state.fov) {
      camera.fov = state.fov;
      camera.updateProjectionMatrix();
      sunLighting.onCameraProjectionChange();
    }
    renderer.toneMapping = state.toneMapping === 'agx' ? AgXToneMapping : ACESFilmicToneMapping;
    renderer.toneMappingExposure = state.exposure;
  };

  const syncBrushVisuals = (): void => {
    const t = state.terrain;
    const isArchTool = t.tool === 'arch';
    const cursorR = isArchTool ? 2.6 : t.tool === 'spire' ? t.spireWidth * 0.7 : t.radius;
    terrainGPU.uCursorRadius.value = cursorR;
    karstTerrain.uCursorRadius.value = cursorR;
    terrainMesh.uShowCursor.value = t.showCursor ? 1.0 : 0.0;
    karstTerrain.uShowCursor.value = t.showCursor ? 1.0 : 0.0;
    const strataRad = (t.strataAngleDeg * Math.PI) / 180;
    terrainMesh.uStrataAngleRad.value = strataRad;
    karstTerrain.uStrataAngleRad.value = strataRad;
    if (!isArchTool) {
      interaction.cancelArchPlacement();
    }
  };
  syncBrushVisuals();

  const syncPerformance = (): void => {
    if (state.performance.renderScale !== 'auto') dynamicResolution.reset();
    applyPixelRatio();
    hud.updateHardware();
    renderer.shadowMap.enabled = state.performance.shadowsEnabled;
    sunLighting.sunLight.castShadow = state.performance.shadowsEnabled;
    if (state.performance.shadowsEnabled) {
      sunLighting.markShadowDirty();
    }
  };

  const isSDF = (): boolean => state.terrain.terrainMode === 'sdf';
  const focusX = (): number => controls.orbit.target.x;
  const focusZ = (): number => controls.orbit.target.z;

  controls = createSceneControls(camera, renderer.domElement, state, syncCameraAndExposure, {
    onTerrainModeChange: () => {
      sync.syncTerrainModeVisibility();
      if (isSDF()) {
        sync.rebuildKarstAndSyncWater();
      } else {
        terrainGPU.initCalaAsturiana(renderer);
        sync.rebuildRocksAndShadows();
      }
      controls.orbit.mouseButtons.LEFT = null;
      interaction.rayPickDirty = true;
    },
    onSDFRebuild: () => {
      // Stream full island rebuild smoothly via dirty queue (zero UI freeze when sliding!)
      if (isSDF()) sync.queueFullRemesh(focusX(), focusZ());
    },
    onPresetCala: () => {
      if (isSDF()) {
        karstWorld.initCalaKarstPreset();
        sync.rebuildKarstAndSyncWater();
      } else {
        terrainGPU.initCalaAsturiana(renderer);
        sync.rebuildRocksAndShadows();
      }
      interaction.rayPickDirty = true;
    },
    onPresetFlat: () => {
      if (isSDF()) {
        karstWorld.initFlatCoastPreset();
        sync.rebuildKarstAndSyncWater();
      } else {
        terrainGPU.initFlatPlane(renderer);
        sync.rebuildRocksAndShadows();
      }
      interaction.rayPickDirty = true;
    },
    onErodeBurst: () => {
      if (isSDF()) {
        karstWorld.applyGlobalErosion(6);
        sync.rebuildKarstAndSyncWater();
      } else {
        terrainGPU.applyGlobalErosion(renderer, 10);
        sync.rebuildRocksAndShadows();
      }
      interaction.rayPickDirty = true;
    },
    onBrushSettingsChange: syncBrushVisuals,
    onRocksSettingsChange: () => sync.rebuildRocksAndShadows(),
    onVegetationRebuild: () => sync.rebuildAllGrass(),
    onLiveArchChange: () => {
      if (!isSDF()) return;
      const t = state.terrain;
      const dirty = karstWorld.updateLastArch(t.archHeight, t.archThickness, t.archTunnelScale);
      if (dirty) sync.markRegionDirty(dirty, (dirty.minX + dirty.maxX) * 0.5, (dirty.minZ + dirty.maxZ) * 0.5);
    },
    onUndoArch: () => {
      if (isSDF()) {
        const dirty = karstWorld.undoModifier('arch');
        if (dirty) sync.markRegionDirty(dirty);
      } else if (stoneArches.undoLast()) {
        sunLighting.markShadowDirty();
      }
    },
    onClearArches: () => {
      if (isSDF()) {
        if (karstWorld.clearArchesOnly()) sync.queueFullRemesh(focusX(), focusZ());
      } else if (stoneArches.getCount() > 0) {
        stoneArches.clearAll();
        sunLighting.markShadowDirty();
      }
    },
    onLiveSpireChange: () => {
      if (!isSDF()) return;
      const t = state.terrain;
      const dirty = karstWorld.updateLastSpire(t.spireHeight, t.spireWidth, t.spireTiltDeg);
      if (dirty) sync.markRegionDirty(dirty, (dirty.minX + dirty.maxX) * 0.5, (dirty.minZ + dirty.maxZ) * 0.5);
    },
    onUndoSpire: () => {
      if (!isSDF()) return;
      const dirty = karstWorld.undoModifier('fin');
      if (dirty) sync.markRegionDirty(dirty);
    },
    onClearOverhangs: () => {
      if (isSDF() && karstWorld.clearOverhangs()) sync.queueFullRemesh(focusX(), focusZ());
    },
    onJumpView: (view: WorldViewId) => {
      const v = WORLD_VIEWS[view];
      camera.position.copy(v.pos);
      controls.syncFromCamera(v.target);
      interaction.rayPickDirty = true;
    },
    onPerformanceChange: syncPerformance,
  });

  // Frame the natural stone arch, leaning fin & cove cleanly on startup
  controls.orbit.mouseButtons.LEFT = null;
  controls.syncFromCamera(startView.target);

  if (isBenchmarkMode) {
    controls.gui.hide();
    hideOverlaysForBenchmark();
    state.terrain.showCursor = false;
    syncBrushVisuals();
  }

  controls.orbit.addEventListener('change', () => {
    interaction.rayPickDirty = true;
  });
  interaction.attach();

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    sunLighting.onCameraProjectionChange();
    applyPixelRatio();
    hud.updateHardware();
    interaction.rayPickDirty = true;
  });

  // ---- Save / load / export ----
  const persistence = new ScenePersistence({
    state,
    camera,
    controls,
    karstWorld,
    karstTerrain,
    sync,
    isBusy: () => interaction.isSculpting || karstTerrain.hasPendingChunks(),
    onSettingsApplied: () => {
      controls.refreshGUI();
      syncCameraAndExposure();
      syncBrushVisuals();
      interaction.rayPickDirty = true;
    },
  });
  if (!isBenchmarkMode) {
    persistence.start();
  }
  if (savedScene) {
    showToast(L('Your last scene has been restored.', 'Se ha restaurado tu última escena.'), {
      label: L('Start over', 'Empezar de cero'),
      run: () => persistence.startOver(),
    });
  }

  setLoading(L('Compiling shaders…', 'Compilando shaders…'), 0.92);
  await nextPaint();
  try {
    // Build every render pipeline up front so the first visible frame already has the full scene.
    await renderer.compileAsync(scene, camera);
  } catch (err) {
    console.warn('[TerrenoWeb] compileAsync falló; los shaders se compilarán al vuelo.', err);
  }

  const postFX = new PostFX(renderer, scene, camera);
  // ?profile=1: window.__profileFrame(n) renders the current frame n times back to back and waits for the
  // GPU, returning ms per frame. Unlike requestAnimationFrame timing it is not rounded to the display refresh.
  if (urlParams.get('profile') === '1') {
    (window as unknown as { __profileFrame?: (n: number) => Promise<number> }).__profileFrame = async (n) => {
      const device = (renderer.backend as unknown as { device: GPUDevice }).device;
      // Advance the node frame like the animation loop does, or per-frame work (reflection, etc.) is skipped.
      const r = renderer as unknown as { _nodes: { nodeFrame: { update(): void; frameId: number } } };
      const frame = () => {
        if (renderer.info.autoReset) renderer.info.reset();
        r._nodes.nodeFrame.update();
        (renderer.info as unknown as { frame: number }).frame = r._nodes.nodeFrame.frameId;
        (window as unknown as { __profilePreFrame?: () => void }).__profilePreFrame?.();
        postFX.render(state.postfx, uniforms.uSunDir.value, 0, 0.016, isSDF() ? karstWorld : undefined);
      };
      frame();
      await device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let i = 0; i < n; i++) frame();
      const w = window as unknown as { __profileCpuMs?: number };
      w.__profileCpuMs = (performance.now() - t0) / n;
      await device.queue.onSubmittedWorkDone();
      return (performance.now() - t0) / n;
    };
    // Handles for switching parts of the frame on/off while profiling (scripts/profile-parts.js).
    (window as unknown as { __tw?: unknown }).__tw = {
      state,
      renderer,
      sun: sunLighting.sunLight,
      sunLighting,
      karstTerrain,
      horizonWater,
      scene,
      camera,
      sky: skyDome.mesh,
      water: horizonWater.mesh,
      terrain: karstTerrain.group,
      rocks: cliffRocks.group,
      skerries: intertidalSkerries.group,
      arches: stoneArches.group,
      grass: proceduralGrass.group,
      spray: seaSpray.sprite,
      oldTerrain: terrainMesh.mesh,
    };
  }

  // ---- Frame loop ----
  const startTime = performance.now();
  let lastFrameTime = startTime;
  let smoothedMs = 16.6;
  let renderedFrames = 0;

  renderer.setAnimationLoop((now: number) => {
    const dtMs = Math.max(0.5, now - lastFrameTime);
    const dtSec = Math.min(dtMs * 0.001, 0.05);
    lastFrameTime = now;
    smoothedMs = smoothedMs * 0.9 + dtMs * 0.1;
    if (
      !isBenchmarkMode &&
      !interaction.isSculpting &&
      !karstTerrain.hasPendingChunks() &&
      state.performance.renderScale === 'auto' &&
      dynamicResolution.update(now)
    ) {
      applyPixelRatio();
      hud.updateHardware();
    }

    const elapsedSeconds = isBenchmarkMode ? benchmarkTime : (now - startTime) * 0.001;
    interaction.updateCursor(dtSec);
    if (!isBenchmarkMode) advanceDayCycle(state, dtSec);
    syncAtmosphereUniforms(uniforms, state, elapsedSeconds);
    horizonWater.update(renderer, elapsedSeconds, state.windSpeed, state.water, sunLighting.sunLight);
    if (sunLighting.update(state, scene)) {
      skyIBL.requestRebake(now, 180);
    }
    skyIBL.updateIfDue(scene, now);
    skyDome.update(camera);
    if (controls.update(dtSec)) {
      interaction.rayPickDirty = true;
    }

    if (camera.position.y < 2.5) {
      camera.position.y = 2.5;
    }
    if (isSDF()) {
      karstTerrain.updateChunkMaterialLOD(camera.position);
      proceduralGrass.updateCameraAndSettings(camera.position, state.vegetation, interaction.isSculpting);
    }

    interaction.update(dtSec);
    if (sync.processFrame(now, interaction.isSculpting)) {
      interaction.resetSculptAccumulator();
    }

    seaSpray.sprite.visible = state.water.spray;
    seaSpray.update(sunLighting.sunLight, sunLighting.hemiLight, state.water.waveHeight, now);
    if (!interaction.isSculpting) {
      skyVisBaker.update(now, uniforms.uSunDir.value, sunLighting.sunLight);
    }
    camera.updateMatrixWorld();
    sunLighting.updateCascades(camera);
    cliffRocks.updateLod(camera);
    postFX.render(state.postfx, uniforms.uSunDir.value, elapsedSeconds, dtSec, isSDF() ? karstWorld : undefined);
    renderedFrames++;
    if (renderedFrames === 2) {
      hideLoading();
    }
    if (isBenchmarkMode && renderedFrames === 4) {
      document.body.dataset.renderReady = 'true';
    }
    hud.updateTiming(now, smoothedMs);
  });
}

bootstrap().catch((err) => {
  const detail = err instanceof Error ? err.message : String(err);
  showError(`Error inesperado al arrancar: ${detail}`);
});
