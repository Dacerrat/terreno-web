// A/B cost of each part of the frame (BENCH_FILE=scripts/gpu-bench-parts.js node scripts/gpu-bench.mjs ...).
// Toggles one thing at a time in the running app, alternated with the full frame, and compares GPU pass time.
// 'postfx entero' and 'GTAO+MRT' change the main pass itself (without post-processing the app switches to 4x MSAA).
// window.__only (BENCH_ONLY env) limits which parts run.
(async () => {
  const tw = window.__tw, B = window.__gpuBench, kt = tw.karstTerrain, st = tw.state;
  const chunks = () => kt.getChunkMeshes();
  const lod = kt.updateChunkMaterialLOD.bind(kt);
  const swap = (mat) => ({
    off: () => { kt.updateChunkMaterialLOD = () => {}; for (const m of chunks()) m.material = mat(); },
    on: () => { kt.updateChunkMaterialLOD = lod; for (const m of chunks()) m.material = kt.material; lod(tw.camera.position); },
  });
  const vis = (k) => ({ off: () => { tw[k].visible = false; }, on: () => { tw[k].visible = true; } });
  const flag = (o, k, off = false) => { const v = o[k]; return { off: () => { o[k] = off; }, on: () => { o[k] = v; } }; };
  const nodes = (mats, set) => {
    const keep = mats.map((m) => ({ ...Object.fromEntries(Object.keys(set).map((k) => [k, m[k]])) }));
    return {
      off: () => mats.forEach((m) => { Object.assign(m, set); m.needsUpdate = true; }),
      on: () => mats.forEach((m, i) => { Object.assign(m, keep[i]); m.needsUpdate = true; }),
      slow: true,
    };
  };
  const plain = () => (tw.plainMat ??= (() => { const m = new kt.farMaterial.constructor(); m.color.set(0x8a8070); return m; })());
  const refl = tw.horizonWater.planarReflection?.reflector;
  const reflUpd = refl?.updateBefore;
  const grassMats = new Map();
  tw.grass.traverse((o) => { if (o.isMesh) { const n = (o.material.name || o.name).replace(/[-_ ]?-?\d.*$/, ''); if (!grassMats.has(o.material)) grassMats.set(o.material, n); } });
  const waterMat = tw.water.material;
  const parts = {
    terreno: vis('terrain'), hierba: flag(st.vegetation, 'enabled'), rocas: vis('rocks'), farallones: vis('skerries'), arcos: vis('arches'),
    'cielo+nubes': vis('sky'), 'agua (con reflejo)': vis('water'), spray: flag(st.water, 'spray'),
    'pasada de reflejo': { off: () => { refl.updateBefore = () => {}; }, on: () => { refl.updateBefore = reflUpd; } },
    ...Object.fromEntries([...grassMats].map(([m, n], i) => [`hierba/${n || i}`, flag(m, 'visible')])),
    'GTAO+MRT': flag(st.postfx, 'ao'), bloom: flag(st.postfx, 'bloom'), SMAA: flag(st.postfx, 'smaa'), sharpen: flag(st.postfx, 'sharpen'),
    'postfx entero': flag(st.postfx, 'enabled'),
    'escala 85%': { off: () => tw.renderer.setPixelRatio(0.85), on: () => tw.renderer.setPixelRatio(1) },
    'escala 70%': { off: () => tw.renderer.setPixelRatio(0.7), on: () => tw.renderer.setPixelRatio(1) },
    'escala 50%': { off: () => tw.renderer.setPixelRatio(0.5), on: () => tw.renderer.setPixelRatio(1) },
    'S:terreno plano (PBR simple)': swap(plain),
    'S:terreno todo farMaterial': swap(() => kt.farMaterial),
    'S:terreno sin recibir sombra': { off: () => chunks().forEach((m) => { m.receiveShadow = false; }), on: () => chunks().forEach((m) => { m.receiveShadow = true; }), slow: true },
    'S:terreno sin clearcoat': nodes([kt.material], { clearcoatNode: null, clearcoat: 0, clearcoatRoughnessNode: null }),
    'S:terreno sin normal': nodes([kt.material, kt.farMaterial], { normalNode: null }),
    'S:terreno sin emissive': nodes([kt.material, kt.farMaterial], { emissiveNode: null }),
    'S:agua plana': { off: () => { tw.water.material = plain(); }, on: () => { tw.water.material = waterMat; }, slow: true },
    // Positive = a depth-only pre-pass under the terrain helps (it is switched ON in the "off" half).
    'S:prepass de profundidad': {
      off: () => {
        if (!tw.prepass) {
          const dm = new kt.farMaterial.constructor(); dm.colorWrite = false;
          tw.prepass = chunks().map((m) => { const t = new m.constructor(m.geometry, dm); t.position.copy(m.position); t.renderOrder = -100; m.parent.add(t); return t; });
        }
        for (const t of tw.prepass) t.visible = true;
      },
      on: () => { for (const t of tw.prepass ?? []) t.visible = false; },
    },
    'S:niebla aerea': flag(tw.scene, 'fogNode', null),
    'S:sombras del sol': flag(tw.sun, 'castShadow'),
    'S:IBL (environment)': flag(tw.scene, 'environment', null),
  };
  const only = (window.__only || '').split(',').filter(Boolean);
  const full = await B.run(30);
  const say = (l) => console.log('[bench]', l);
  say(`frame completo: pasadas ${full.sum.toFixed(2)} ms, pasada principal ${full.main.toFixed(2)} ms`);
  const t0 = performance.now();
  for (const [name, p] of Object.entries(parts)) {
    if (only.length ? !only.some((o) => name.startsWith(o)) : name.startsWith('S:')) continue;
    if (performance.now() - t0 > Number(window.__budget || 45) * 1000) { say(`(sin tiempo: ${name})`); continue; }
    const tp = performance.now();
    try {
      const slow = p.slow || name.startsWith('S:');
      const reps = slow ? 2 : 4, settle = slow ? 25 : 8, n = 14;
      const A = [], C = [];
      for (let r = 0; r < reps; r++) { A.push(await B.run(n, settle)); p.off(); C.push(await B.run(n, settle)); p.on(); }
      // Median of paired differences; the spread shows how far to trust it.
      const diff = (k) => A.map((a, i) => a[k] - C[i][k]).sort((x, y) => x - y);
      const mid = (l) => (l[(l.length - 1) >> 1] + l[l.length >> 1]) / 2;
      const ds = diff('sum');
      say(`${name.padEnd(32)} ${mid(ds).toFixed(2).padStart(6)} ms GPU  [${ds[0].toFixed(2)}..${ds[ds.length - 1].toFixed(2)}]  inicio-fin ${mid(diff('gpu')).toFixed(2).padStart(6)}  principal ${mid(diff('main')).toFixed(2).padStart(6)}  (${((performance.now() - tp) / 1000).toFixed(1)} s)`);
    } catch (e) { p.on(); say(`${name}: ERROR ${e.message}`); }
  }
  return 'fin';
})()
