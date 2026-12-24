import './style.css';
import {
  ACESFilmicToneMapping,
  AgXToneMapping,
  PerspectiveCamera,
  Scene,
  SRGBColorSpace,
  Vector3,
} from 'three';
import type Node from 'three/src/nodes/core/Node.js';
import { WebGPURenderer } from 'three/webgpu';
import {
  createAtmosphereUniforms,
  lensFor,
  syncAtmosphereUniforms,
  weatherKey,
} from './atmosphere/atmosphereParams.js';
import { uBanks } from './atmosphere/air.js';
import { AirVolume } from './atmosphere/AirVolume.js';
import { createSkyShader } from './atmosphere/skyShader.js';
import { SkyDome } from './atmosphere/SkyDome.js';
import { uRain, updateStorm } from './atmosphere/storm.js';
import { SkyEnvironmentIBL } from './atmosphere/SkyEnvironmentIBL.js';
import { SunLighting } from './atmosphere/SunLighting.js';
import { applyGrassBenchmarkCamera, resolveInitialCamera, WORLD_VIEWS } from './core/cameraViews.js';
import { createSceneControls, type SceneControls, type WorldViewId } from './core/controls.js';
import { isHandheld, LIGHT } from './core/device.js';
import { Hud, hideOverlaysForBenchmark, setGpuStatus, showError } from './core/hud.js';
import { L } from './core/i18n.js';
import { createAssetLoadingManager, hideLoading, loadingSteps, nextPaint, setLoading, showLoading } from './core/loadingScreen.js';
import { loadSoundSettings, saveSoundSettings } from './audio/soundSettings.js';
import { SoundScape } from './audio/SoundScape.js';
import { MapLoader } from './core/MapLoader.js';
import { isRealMap, lastMap, type MapId, REAL_MAPS, rememberMap } from './core/maps.js';
import { SculptInteraction } from './core/SculptInteraction.js';
import { hideToast, importIntoWorld, loadAutosave, ScenePersistence, showToast } from './core/ScenePersistence.js';
import type { LoadedScene } from './core/sceneIO.js';
import { applySettings } from './core/sceneIO.js';
import { advanceDayCycle, applyStorm, applyTimeOfDay, applyWeather, type AtmosphereState, copyOptions, createInitialState, rainFor, seaSettings, WEATHER_NAMES, type WeatherName } from './core/state.js';
import { TerrainSync } from './core/TerrainSync.js';
import { BeachStones } from './rocks/BeachStones.js';
import { CliffRocksGPU, ROCK_DETAIL_LAYER } from './rocks/CliffRocksGPU.js';
import { IntertidalSkerries } from './rocks/IntertidalSkerries.js';
import { loadRockAssets } from './rocks/rockAssets.js';
import { StoneArchManager } from './rocks/StoneArchManager.js';
import { HorizonWater } from './scene/HorizonWater.js';
import { Lightning } from './scene/Lightning.js';
import { KarstSDFWorld } from './sdf/KarstSDF.js';
import { type KarstWorldSnapshot, SDF_HALF_XZ } from './sdf/karstTypes.js';
import { KarstTerrainMesh } from './sdf/KarstTerrainMesh.js';
import { TerrainGPU } from './terrain/TerrainGPU.js';
import { TerrainMesh } from './terrain/TerrainMesh.js';
import { loadTerrainTextures } from './terrain/terrainTextures.js';
import { ProceduralGrass } from './vegetation/ProceduralGrass.js';
import { PostFX } from './render/PostFX.js';
import { DynamicResolution } from './render/DynamicResolution.js';
import { Rain } from './scene/Rain.js';
import { SeaSpray } from './scene/SeaSpray.js';
import { SurroundingTerrain } from './scene/SurroundingTerrain.js';

import { SkyVisibilityBaker } from './lighting/skyVisibility.js';
async function bootstrap(): Promise<void> {
  const container = document.getElementById('app');
  if (!container) {
    throw new Error('No se encontró el contenedor #app.');
  }

  if (!('gpu' in navigator) || !navigator.gpu) {
    showError(
      !window.isSecureContext
        ? L('WebGPU only works on https pages (or on localhost).', 'WebGPU solo funciona en páginas https (o en localhost).')
        : isHandheld
          ? L(
              'This browser has no WebGPU. On Android use Chrome 121 or later with Android 12 or later; on iPhone and iPad, iOS 26 or later.',
              'Este navegador no tiene WebGPU. En Android usa Chrome 121 o posterior con Android 12 o posterior; en iPhone y iPad, iOS 26 o posterior.',
            )
          : L(
              'This browser has no WebGPU. Use a recent Chrome, Edge, Firefox or Safari.',
              'Este navegador no tiene WebGPU. Usa Chrome, Edge, Firefox o Safari recientes.',
            ),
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
  // ?map=playa-silencio opens a real place and ?map=karst the island, as they were left. ?view= is about the island.
  const mapParam = urlParams.get('map');
  const viewParam = urlParams.get('view');
  const elsewhere = mapParam !== null || viewParam !== null || isBenchmarkMode;
  const startMap: MapId = isRealMap(mapParam) ? mapParam : elsewhere ? 'karst' : lastMap();
  const savedScene = isBenchmarkMode ? null : await loadAutosave(startMap);
  if (savedScene) {
    applySettings(state, savedScene.header.settings);
  }
  // ?hora=19.5 puts the sun at that solar time (the cycle stays off).
  const hourParam = Number.parseFloat(urlParams.get('hora') ?? '');
  if (Number.isFinite(hourParam)) {
    state.dayCycle.timeOfDay = ((hourParam % 24) + 24) % 24;
    applyTimeOfDay(state);
  }
  const weatherParam = urlParams.get('weather') as WeatherName | null;
  if (weatherParam && WEATHER_NAMES.includes(weatherParam)) {
    applyWeather(state, weatherParam);
  }
  const stormParam = Number.parseFloat(urlParams.get('storm') ?? '');
  if (Number.isFinite(stormParam)) {
    applyStorm(state, Math.max(0, Math.min(1, stormParam)));
  }
  const boltRaw = urlParams.get('bolt');
  const boltCoords = boltRaw ? boltRaw.split(',').map(Number) : null;
  let boltFrozen = false;

  const renderer = new WebGPURenderer({
    // The picture is smoothed afterwards; phones do without a second time.
    antialias: !LIGHT,
    powerPreference: 'high-performance',
  });
  renderer.toneMapping = state.toneMapping === 'agx' ? AgXToneMapping : ACESFilmicToneMapping;
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.shadowMap.enabled = state.performance.shadowsEnabled;
  // Render resolution: device pixel ratio (capped) times a fixed or automatic scale. Captures always
  // render at full scale so they stay comparable.
  const dynamicResolution = LIGHT ? new DynamicResolution(40, 0.5) : new DynamicResolution(60, 0.6);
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
  const startView = resolveInitialCamera(benchmarkParam ?? viewParam);
  if (savedScene?.header.camera && !viewParam) {
    startView.pos.fromArray(savedScene.header.camera.pos);
    startView.target.fromArray(savedScene.header.camera.target);
  } else if (isRealMap(startMap)) {
    startView.pos.copy(REAL_MAPS[startMap].view.pos);
    startView.target.copy(REAL_MAPS[startMap].view.target);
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
  const airVolume = new AirVolume(skyShader, uniforms, terrainGPU);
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
  const surroundings = new SurroundingTerrain();
  const cliffRocks = new CliffRocksGPU(rockAssets, textures);
  const beachStones = new BeachStones(rockAssets, {
    uTime: uniforms.uTime,
    uWindSpeed: uniforms.uWindSpeed,
    uWindDir: horizonWater.uWindDir,
    foamTex: horizonWater.foamTex,
  });
  const intertidalSkerries = new IntertidalSkerries(rockAssets, textures, skyShader);
  const stoneArches = new StoneArchManager(rockAssets, cliffRocks.getMaterials());
  const proceduralGrass = new ProceduralGrass(
    uniforms.uSunDir,
    uniforms.uTime,
    uniforms.uWindSpeed,
    horizonWater.uWindDir,
    skyShader,
  );
  proceduralGrass.surfaceNear = (x, y, z) => karstWorld.surfaceNear(x, y, z);
  const maps = new MapLoader({
    world: karstWorld,
    terrain: karstTerrain,
    surroundings,
    plants: proceduralGrass,
    rocks: cliffRocks,
    stones: beachStones,
    getParams: () => sync.getKarstParams(),
  });
  const sunLighting = new SunLighting(scene);
  horizonWater.setLights([sunLighting.sunLight, sunLighting.hemiLight]);

  // Initial sync + bake real PMREM IBL from physical sky + 3D volumetric clouds ONCE at startup!
  syncAtmosphereUniforms(uniforms, state, isBenchmarkMode ? 4.2 : 0.0);
  skyShader.updateClouds(renderer, uniforms.uTime.value, weatherKey(state));
  sunLighting.update(state, scene);
  skyIBL.bakeNow(scene);
  horizonWater.skyLight = () => skyIBL.skyLight();

  const sync = new TerrainSync(state, {
    renderer,
    karstWorld,
    karstTerrain,
    terrainGPU,
    terrainMesh,
    cliffRocks,
    beachStones,
    intertidalSkerries,
    proceduralGrass,
    sunLighting,
    coastalWaves: horizonWater.coastalWaves,
  });
  /** The licence of the relief asks for its source to be named. */
  const creditOf = (map: { credit: string }): string => L(`Terrain data: ${map.credit}`, `Datos del relieve: ${map.credit}`);
  let startCredit = '';
  const meshingLabel = L('Meshing cliffs, rocks & grass…', 'Mallando acantilados, rocas y hierba…');
  setLoading(meshingLabel, 0.82);
  await nextPaint();
  if (isRealMap(startMap)) {
    const aroundDone = loadingSteps(meshingLabel, 0.82, 0.86);
    try {
      // The heights of a saved scene are in place already: the map only adds its rock and the land around.
      const map = await maps.open(startMap, aroundDone, savedScene ? () => {} : undefined);
      if (map) startCredit = creditOf(map);
    } catch (err) {
      console.warn('[TerrenoWeb] No se pudo cargar el mapa; se abre la isla.', err);
    }
    await sync.rebuildKarstInSteps(loadingSteps(meshingLabel, 0.86, 0.92));
  } else {
    sync.rebuildKarstAndSyncWater();
  }
  sync.syncTerrainModeVisibility();

  if (applyGrassBenchmarkCamera(benchmarkParam, startView, karstWorld, proceduralGrass, state.terrain.sdfNotchDepth)) {
    camera.position.copy(startView.pos);
  }

  scene.add(
    skyDome.mesh,
    terrainMesh.mesh,
    karstTerrain.group,
    surroundings.group,
    intertidalSkerries.group,
    cliffRocks.group,
    beachStones.group,
    stoneArches.group,
    proceduralGrass.group,
    horizonWater.mesh,
  );

  // Wave-impact spray against rock walls (sites rescanned whenever the terrain changes).
  const seaSpray = new SeaSpray(karstWorld, uniforms, horizonWater.uWindDir, () => state.terrain.sdfNotchDepth, skyIBL.skyLight());
  if (isBenchmarkMode) seaSpray.scanNow();
  // Sky visibility & sea-level sun shadow traced through the terrain SDF (baked in the background).
  const skyVisBaker = new SkyVisibilityBaker(karstWorld, () => state.terrain.sdfNotchDepth);
  if (isBenchmarkMode) skyVisBaker.bakeNow(uniforms.uSunDir.value);
  const rain = new Rain(karstWorld);
  const lightning = new Lightning(karstWorld, sunLighting, (x, y, z, power) => {
    if (!isBenchmarkMode) sound.thunder(x, y, z, power);
  }, rain.inFront);
  rain.scene.add(lightning.group);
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

  let openingMap = false;
  let paused = false;

  /**
   * The first pictures of a scene have the graphics driver build what they need, seconds behind the page: the loading
   * screen stays until it has caught up and nothing new has come up for a while. Otherwise the scene would show, and freeze.
   */
  const firstPictures = async (): Promise<void> => {
    const { queue } = (renderer.backend as unknown as { device: GPUDevice }).device;
    const label = L('Compiling shaders…', 'Compilando shaders…');
    const start = performance.now();
    // Should the driver never answer, a scene that stutters is better than none.
    const patience = new Promise<void>((r) => setTimeout(r, 30000));
    let built = -1;
    for (let calm = 0; calm < 12; ) {
      await nextPaint();
      // The page may be a good many pictures ahead of the driver.
      if (calm === 11) await Promise.race([queue.onSubmittedWorkDone(), patience]);
      const seconds = (performance.now() - start) / 1000;
      if (seconds > 30) break;
      setLoading(label, 0.95 + 0.05 * Math.min(1, seconds / 6));
      const programs = renderer.info.memory.programs;
      calm = programs === built ? calm + 1 : 0;
      built = programs;
    }
  };

  /**
   * Opens a map with the ground and camera of `scene`, or as it comes. Real places take seconds to mesh: they open
   * behind the loading screen, with the frame loop at rest.
   */
  const openMap = async (id: MapId, scene_: LoadedScene | null): Promise<void> => {
    if (openingMap) return;
    const real = isRealMap(id) ? REAL_MAPS[id] : null;
    const changed = karstWorld.mapId !== id;
    const fill = scene_ ? () => importIntoWorld(karstWorld, scene_) : undefined;
    let credit = '';
    openingMap = true;
    hideToast();
    try {
      state.terrain.terrainMode = 'sdf';
      if (real) {
        const label = L(`Building ${real.name}…`, `Construyendo ${real.name}…`);
        showLoading(label);
        await nextPaint();
        const map = await maps.open(id, loadingSteps(label, 0.05, 0.35), fill);
        await sync.rebuildKarstInSteps(loadingSteps(label, 0.35, 0.92));
        if (map) credit = creditOf(map);
      } else {
        await maps.open(id, undefined, fill);
        sync.rebuildKarstAndSyncWater();
      }
      sync.syncTerrainModeVisibility();
      const saved = scene_?.header.camera;
      if (saved || changed) {
        const view = real?.view ?? WORLD_VIEWS.diablo;
        if (saved) camera.position.fromArray(saved.pos);
        else camera.position.copy(view.pos);
        controls.syncFromCamera(saved ? new Vector3().fromArray(saved.target) : view.target.clone());
      }
      if (real) setLoading(L('Compiling shaders…', 'Compilando shaders…'), 0.95);
      rememberMap(id);
    } catch (err) {
      console.warn('[TerrenoWeb] No se pudo abrir el mapa:', err);
      credit = '';
      showToast(L('Could not open that map.', 'No se pudo abrir ese mapa.'));
    }
    openingMap = false;
    controls.refreshGUI();
    interaction.rayPickDirty = true;
    if (real) {
      await firstPictures();
      hideLoading();
      if (credit) showToast(credit, undefined, 9000);
    }
  };

  /** Sets every option and brings up to date whatever hangs from the ones that changed. */
  const applyOptions = (next: AtmosphereState): void => {
    const was = structuredClone(state);
    copyOptions(next, state);
    state.dayCycle.heading = null;
    const { terrain: t, vegetation: v } = state;
    if (t.sdfFracture !== was.terrain.sdfFracture || t.sdfNotchDepth !== was.terrain.sdfNotchDepth || t.strataAngleDeg !== was.terrain.strataAngleDeg) {
      const half = SDF_HALF_XZ;
      sync.markRegionDirty({ minX: -half, maxX: half, minZ: -half, maxZ: half }, focusX(), focusZ());
    }
    if (t.rocksEnabled !== was.terrain.rocksEnabled || t.rockDensity !== was.terrain.rockDensity) sync.rebuildRocksAndShadows();
    if (v.enabled !== was.vegetation.enabled || v.density !== was.vegetation.density) sync.rebuildAllGrass();
    syncPerformance();
    syncCameraAndExposure();
    syncBrushVisuals();
    controls.syncFromCamera();
    controls.refreshGUI();
    interaction.rayPickDirty = true;
  };

  /** Panel buttons: maps open as they were left. */
  const switchMap = async (id: MapId): Promise<void> => {
    if (karstWorld.mapId === id) return;
    await persistence.flush();
    await openMap(id, await loadAutosave(id));
  };

  /** Gives the open map other ground, without a break: only what differs is meshed again. Returns the one it had. */
  const replaceGround = async (fill: () => void | Promise<void>): Promise<KarstWorldSnapshot | null> => {
    const before = karstWorld.copyGround();
    await fill();
    const eye = camera.position;
    const changed = sync.syncReplacedGround(before, eye.x, eye.z);
    // One may have been standing in a hole that is rock again.
    if (karstWorld.evalMacroSDF(eye.x, eye.y, eye.z, 0) < 0.6) {
      eye.y = Math.max(eye.y, karstWorld.sampleBaseHeight2D(eye.x, eye.z) + 2);
    }
    interaction.rayPickDirty = true;
    return changed > 0 ? before : null;
  };

  /** Same, with a way back for as long as the message is on show. */
  const replaceGroundWithUndo = async (fill: () => void | Promise<void>, done: string): Promise<void> => {
    if (openingMap || interaction.isSculpting) return;
    const before = await replaceGround(fill);
    if (!before) {
      showToast(L('The map already is as it came.', 'El mapa ya está como el original.'), undefined, 4000);
      return;
    }
    void persistence.flush();
    const undo = async (): Promise<void> => {
      await replaceGround(() => karstWorld.importSnapshot(before));
      void persistence.flush();
      showToast(L('Your changes are back.', 'Tus cambios han vuelto.'), undefined, 4000);
    };
    showToast(done, { label: L('Undo', 'Deshacer'), run: () => void undo() }, 14000);
  };

  // ---- Sound ----
  const soundSettings = loadSoundSettings();
  const sound = new SoundScape(
    {
      world: karstWorld,
      waves: horizonWater.coastalWaves,
      spray: seaSpray,
      windDir: horizonWater.uWindDir,
      state,
      brush: () => (interaction.isSculpting && isSDF() ? karstTerrain.uPickPos.value : null),
    },
    soundSettings,
  );
  if (!isBenchmarkMode) {
    // A finger only counts as permission once it is lifted.
    for (const gesture of ['pointerdown', 'pointerup', 'keydown'] as const) window.addEventListener(gesture, () => sound.wake(), { capture: true });
  }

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
        void switchMap('karst');
      } else {
        terrainGPU.initCalaAsturiana(renderer);
        sync.rebuildRocksAndShadows();
      }
      interaction.rayPickDirty = true;
    },
    onPresetReal: (id) => void switchMap(id),
    onResetMap: () => {
      if (isSDF()) {
        void replaceGroundWithUndo(
          () => maps.restoreGround(),
          L('This is the original map again.', 'El mapa vuelve a ser el original.'),
        );
      } else {
        terrainGPU.initCalaAsturiana(renderer);
        sync.rebuildRocksAndShadows();
      }
    },
    onResetOptions: () => {
      const was = structuredClone(state);
      applyOptions(createInitialState());
      showToast(
        L('Every option is as it came.', 'Todas las opciones están como venían.'),
        { label: L('Undo', 'Deshacer'), run: () => applyOptions(was) },
        14000,
      );
    },
    currentMap: () => karstWorld.mapId,
    sound: soundSettings,
    onSoundChange: () => {
      sound.setSettings(soundSettings);
      saveSoundSettings(soundSettings);
    },
    onPresetFlat: () => {
      if (isSDF()) {
        // It takes the place of the island, which stays a click away.
        void switchMap('karst').then(() =>
          replaceGroundWithUndo(
            () => karstWorld.initFlatCoastPreset(),
            L('Flat ground, ready to sculpt.', 'Terreno plano, listo para esculpir.'),
          ),
        );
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
    distanceToGround: (x, y, z) => (isSDF() ? karstWorld.evalMacroSDF(x, y, z, 0) : 1e3),
    onPauseChange: (on) => {
      paused = on;
      sound.hold(on);
    },
    onReload: () => void persistence.flush().finally(() => window.location.reload()),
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
  controls.setBrush(interaction);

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
    openMap,
    resetGround: () => replaceGround(() => maps.restoreGround()),
    resetOptions: () => applyOptions(createInitialState()),
    isBusy: () => openingMap || interaction.isSculpting || karstTerrain.hasPendingChunks(),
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

  /** Each thing with as much detail as can be seen from the camera. */
  const sortByDistance = (dtSec: number): void => {
    if (!isSDF()) return;
    karstTerrain.updateChunkMaterialLOD(camera.position);
    surroundings.update(camera.position);
    beachStones.update(camera.position, state.terrain.rocksEnabled && state.terrain.showTerrain);
    proceduralGrass.updateCameraAndSettings(camera, state.vegetation, renderer, sunLighting.sunLight, dtSec);
  };

  const postFX = new PostFX(renderer, scene, camera, airVolume, rain);
  setLoading(L('Compiling shaders…', 'Compilando shaders…'), 0.92);
  await nextPaint();
  try {
    // Build every render pipeline up front so the first visible frame already has the full scene.
    if (!isBenchmarkMode) {
      // Stones, blocks and grass are laid a few at a time: this many turns leave them all in place.
      for (let i = 0; i < 12; i++) sortByDistance(0);
      cliffRocks.updateLod(camera);
    }
    await postFX.compile(state.postfx);
  } catch (err) {
    console.warn('[TerrenoWeb] compileAsync falló; los shaders se compilarán al vuelo.', err);
  }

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
      world: karstWorld,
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
      plants: proceduralGrass,
      spray: seaSpray.sprite,
      rain,
      lightning,
      airVolume,
      oldTerrain: terrainMesh.mesh,
      sound,
    };
  }

  // ---- Frame loop ----
  const startTime = performance.now();
  let lastFrameTime = startTime;
  let smoothedMs = 16.6;
  let renderedFrames = 0;
  let pausedMs = 0;
  let onShow = isBenchmarkMode;
  let sculptedAt = -Infinity;
  let skiesSeen = 0;
  let airSeen = 0;

  renderer.setAnimationLoop((now: number) => {
    if (openingMap) return;
    const dtMs = Math.max(0.5, now - lastFrameTime);
    const dtSec = Math.min(dtMs * 0.001, 0.05);
    lastFrameTime = now;
    smoothedMs = smoothedMs * 0.9 + dtMs * 0.1;
    if (
      onShow &&
      !isBenchmarkMode &&
      !interaction.isSculpting &&
      !karstTerrain.hasPendingChunks() &&
      state.performance.renderScale === 'auto' &&
      dynamicResolution.update(now)
    ) {
      applyPixelRatio();
      hud.updateHardware();
    }

    // Seconds that go by in the scene, while the camera, the tools and the options stay as live as ever.
    const passes = paused ? 0 : dtSec;
    if (paused) pausedMs += dtMs;
    const elapsedSeconds = isBenchmarkMode ? benchmarkTime : (now - startTime - pausedMs) * 0.001;
    interaction.updateCursor(dtSec);
    // Captures don't wait for the sun to get where it is going.
    if (!isBenchmarkMode || state.dayCycle.heading !== null) advanceDayCycle(state, isBenchmarkMode ? 24 : state.dayCycle.heading !== null ? dtSec : passes);
    syncAtmosphereUniforms(uniforms, state, elapsedSeconds);
    renderer.toneMappingExposure = state.exposure * lensFor(uniforms.uSunDir.value.y, state.cloudCoverage, state.storm);
    updateStorm(rainFor(state.storm), elapsedSeconds, dtSec, isBenchmarkMode);
    skyShader.updateClouds(renderer, elapsedSeconds, weatherKey(state));
    const sea = seaSettings(state);
    horizonWater.update(renderer, elapsedSeconds, state.windSpeed, sea, sunLighting.sunLight);
    const thinPx = Math.tan((camera.fov * Math.PI) / 360) / Math.max(1, renderer.domElement.height);
    if (boltCoords && boltCoords.length >= 2 && boltCoords.every(Number.isFinite)) {
      if (!boltFrozen) {
        lightning.freezeStrike(camera, thinPx, boltCoords[0], boltCoords[1]);
        boltFrozen = true;
      }
    } else {
      lightning.update(camera, passes, state.storm, thinPx);
    }
    if (sunLighting.update(state, scene)) {
      skyIBL.requestRebake(now, 180);
    }
    // What things mirror has to wait for the new clouds, or it keeps the old ones. The same with rain and fog.
    if (skyShader.cloudMap.renewed !== skiesSeen || Math.abs(uRain.value + uBanks.value - airSeen) > 0.13) {
      skiesSeen = skyShader.cloudMap.renewed;
      airSeen = uRain.value + uBanks.value;
      skyIBL.requestRebake(now, 30);
    }
    skyIBL.updateIfDue(scene, now);
    skyDome.update(camera);
    if (controls.update(dtSec)) {
      interaction.rayPickDirty = true;
    }

    if (camera.position.y < 2.5) {
      camera.position.y = 2.5;
    }
    if (interaction.isSculpting) sculptedAt = now;
    if (isSDF() && now - sculptedAt < 1200) {
      // Ground raised over the camera carries it along instead of swallowing it.
      const p = camera.position;
      for (let k = 0; k < 8 && karstWorld.evalMacroSDF(p.x, p.y - 1.2, p.z, 0) < 0; k++) p.y += 0.5;
    }
    sortByDistance(dtSec);

    interaction.update(dtSec);
    if (sync.processFrame(now, interaction.isSculpting)) {
      interaction.resetSculptAccumulator();
    }

    rain.update(camera, passes, horizonWater.uWindDir.value, state.windSpeed, uniforms.uSunDir.value.y, state.cloudCoverage, renderer.domElement.height);
    seaSpray.sprite.visible = state.water.spray;
    seaSpray.update(sunLighting.sunLight, sunLighting.hemiLight, sea.waveHeight, now, horizonWater.coastalWaves.coast);
    if (!isBenchmarkMode) sound.update(elapsedSeconds, camera);
    if (!interaction.isSculpting) {
      skyVisBaker.update(now, uniforms.uSunDir.value, sunLighting.sunLight);
    }
    camera.updateMatrixWorld();
    sunLighting.updateCascades(camera);
    cliffRocks.updateLod(camera);
    if (state.postfx.enabled) {
      airVolume.update(renderer, camera, dtSec, passes, karstWorld.revision, state.seaMist, sunLighting.sunLight, sunLighting.throughFog, sunLighting.hemiLight, horizonWater.uWindDir.value, state.windSpeed);
    } else {
      airVolume.off();
    }
    postFX.render(state.postfx, uniforms.uSunDir.value, elapsedSeconds, dtSec, isSDF() ? karstWorld : undefined);
    renderedFrames++;
    if (isBenchmarkMode) {
      if (renderedFrames === 2) hideLoading();
      if (renderedFrames === 4) document.body.dataset.renderReady = 'true';
    }
    hud.updateTiming(now, smoothedMs);
  });
  if (isBenchmarkMode) return;

  await firstPictures();
  hideLoading();
  onShow = true;
  sound.prepare();
  if (savedScene) {
    showToast(L('Your last scene has been restored.', 'Se ha restaurado tu última escena.'), {
      label: L('Start over', 'Empezar de cero'),
      run: () => void persistence.startOver(),
    });
  } else if (startCredit) {
    showToast(startCredit, undefined, 9000);
  }
}

bootstrap().catch((err) => {
  const detail = err instanceof Error ? err.message : String(err);
  showError(`Error inesperado al arrancar: ${detail}`);
});
