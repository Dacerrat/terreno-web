// Page-side profiling expression for capture-benchmark.mjs (PROFILE_FILE=scripts/profile-parts.js,
// BENCH_QUERY=profile=1). Switches one part of the frame off at a time and reports how many ms it saves,
// measuring the full frame right before each part so GPU load from other programs cancels out.
(async () => {
  const tw = window.__tw;
  const measure = async () => {
    const r = [];
    for (let k = 0; k < 3; k++) r.push(await window.__profileFrame(12));
    return Math.min(...r);
  };
  const vis = (key) => ({
    off: () => { tw[key].visible = false; },
    on: () => { tw[key].visible = true; },
  });
  const parts = {
    'sky+clouds': vis('sky'),
    water: vis('water'),
    terrain: vis('terrain'),
    rocks: vis('rocks'),
    skerries: vis('skerries'),
    arches: vis('arches'),
    grass: vis('grass'),
    spray: vis('spray'),
    'planar reflection': {
      off: () => { tw.state.water.planarReflections = false; },
      on: () => { tw.state.water.planarReflections = true; },
    },
    'sun shadows': {
      off: () => { tw.sun.castShadow = false; },
      on: () => { tw.sun.castShadow = true; },
    },
    'postfx (all)': {
      off: () => { tw.state.postfx.enabled = false; },
      on: () => { tw.state.postfx.enabled = true; },
    },
    GTAO: { off: () => { tw.state.postfx.ao = false; }, on: () => { tw.state.postfx.ao = true; } },
    bloom: { off: () => { tw.state.postfx.bloom = false; }, on: () => { tw.state.postfx.bloom = true; } },
    SMAA: { off: () => { tw.state.postfx.smaa = false; }, on: () => { tw.state.postfx.smaa = true; } },
    'terrain: near mat': {
      off: () => { for (const m of tw.karstTerrain.getChunkMeshes()) m.material = tw.karstTerrain.farMaterial; },
      on: () => { for (const m of tw.karstTerrain.getChunkMeshes()) m.material = tw.karstTerrain.material; tw.karstTerrain.updateChunkMaterialLOD(tw.camera.position); },
    },
    // Cost of the terrain's own shading: chunks drawn with a flat lit material instead.
    'terrain shader': {
      off: () => {
        const kt = tw.karstTerrain;
        if (!tw.plainMat) { tw.plainMat = new kt.farMaterial.constructor(); tw.plainMat.color.set(0x8a8070); }
        for (const m of kt.getChunkMeshes()) m.material = tw.plainMat;
      },
      on: () => {
        const kt = tw.karstTerrain;
        for (const m of kt.getChunkMeshes()) m.material = kt.material;
        kt.updateChunkMaterialLOD(tw.camera.position);
      },
    },
    // Saved by NOT having a depth pre-pass under the terrain (negative = the pre-pass helps).
    'no terrain prepass': {
      off: () => {
        const kt = tw.karstTerrain;
        if (!tw.prepass) {
          const dm = new kt.farMaterial.constructor();
          dm.colorWrite = false;
          tw.prepass = kt.getChunkMeshes().map((m) => {
            const t = new m.constructor(m.geometry, dm);
            t.position.copy(m.position); t.quaternion.copy(m.quaternion); t.scale.copy(m.scale);
            t.renderOrder = -100; t.frustumCulled = m.frustumCulled;
            m.parent.add(t);
            return t;
          });
        }
        for (const t of tw.prepass) t.visible = true;
      },
      on: () => { if (tw.prepass) for (const t of tw.prepass) t.visible = false; },
    },
    'aerial fog': {
      off: () => { tw.fogSaved = tw.scene.fogNode; tw.scene.fogNode = null; },
      on: () => { tw.scene.fogNode = tw.fogSaved; },
    },
    'water FFT detail': {
      off: () => { tw.horizonWater.uUseFFT.value = 0; },
      on: () => { tw.horizonWater.uUseFFT.value = 1; },
    },
    'water planar refl': {
      off: () => { tw.horizonWater.uPlanarReflEnabled.value = 0; },
      on: () => { tw.horizonWater.uPlanarReflEnabled.value = 1; },
    },
    // "Saved" = cost of a moving camera: shadow cascades redrawn every frame (on = moving, off = still).
    'moving: shadows': {
      off: () => { window.__profilePreFrame = undefined; },
      on: () => { window.__profilePreFrame = () => tw.sunLighting.markShadowDirty(); },
      startOn: true,
    },
    // Saved by rendering at half width and height: how pixel-bound the frame is.
    'half resolution': {
      off: () => { tw.renderer.setPixelRatio(0.5); },
      on: () => { tw.renderer.setPixelRatio(1); },
    },
  };
  // A/B alternated several times, keeping the fastest run of each: other GPU work only ever adds time,
  // so the minimum is the most stable estimate of this frame's own cost.
  const lines = [];
  const only = (window.__profileOnly || '').split(',').filter(Boolean);
  await measure();
  const full0 = await measure();
  lines.push(`full frame: ${full0.toFixed(2)} ms, CPU submit ${window.__profileCpuMs.toFixed(2)} ms/frame, tris ${(tw.renderer.info.render.triangles / 1e6).toFixed(2)}M, calls ${tw.renderer.info.render.drawCalls}`);
  for (const [name, p] of Object.entries(parts)) {
    if (only.length && !only.includes(name)) continue;
    if (p.startOn) { p.on(); await window.__profileFrame(2); }
    let bestFull = Infinity;
    let bestWithout = Infinity;
    let trisWithout = 0;
    for (let rep = 0; rep < 4; rep++) {
      bestFull = Math.min(bestFull, await measure());
      p.off();
      await window.__profileFrame(2);
      bestWithout = Math.min(bestWithout, await measure());
      trisWithout = tw.renderer.info.render.triangles;
      p.on();
      await window.__profileFrame(2);
    }
    if (p.startOn) { p.off(); await window.__profileFrame(2); }
    lines.push(`${name.padEnd(18)} ${(bestFull - bestWithout).toFixed(2).padStart(6)} ms  (full ${bestFull.toFixed(2)}, without ${bestWithout.toFixed(2)}, tris without ${(trisWithout / 1e6).toFixed(2)}M)`);
  }
  const info = tw.renderer.info.render;
  lines.push(`draw calls ${info.drawCalls}, triangles ${info.triangles}`);
  return lines.join('\n');
})()
