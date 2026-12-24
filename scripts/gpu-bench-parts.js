// What each part of the frame costs (BENCH_FILE=scripts/gpu-bench-parts.js node scripts/gpu-bench.mjs ...).
// Switches one thing off at a time, in turns with the full frame, and compares the best frames of each: another program
// using the graphics chip meanwhile only ever adds time. BENCH_ONLY=names,with,commas limits which parts run.
(async () => {
  const tw = window.__tw, B = window.__gpuBench, st = tw.state, { batch, farMaterial } = tw.karstTerrain;
  const meshes = (re) => { const l = []; tw.scene.traverse((o) => { if (o.isMesh && re.test(o.name)) l.push(o); }); return l; };
  const flag = (o, k, off = false) => { const v = o[k]; return [() => { o[k] = off; }, () => { o[k] = v; }]; };
  /** Without touching `visible`, which many of them set anew in every frame. */
  const hide = (list) => {
    const was = new Map();
    return [() => { for (const o of list()) { was.set(o, o.layers.mask); o.layers.mask = 0; } }, () => { for (const [o, m] of was) o.layers.mask = m; was.clear(); }];
  };
  const material = (set) => { const was = [batch.near.material, batch.far.material]; return [() => set(), () => batch.setMaterials(...was)]; };
  const plain = new farMaterial.constructor(); plain.color.set(0x8a8070);
  let whole = false;
  const update = batch.update.bind(batch);
  batch.update = (renderer, camera) => { update(renderer, camera); if (whole) for (const p of batch.pieces) if (p) p.level = 0; };
  const PLANTS = /^Veg|NearGrass/;
  const parts = {
    'suelo: sombreado': material(() => batch.setMaterials(plain, plain)),
    'suelo: detalle cercano': material(() => batch.setMaterials(farMaterial, farMaterial)),
    'suelo: todos los triangulos': [() => { whole = true; }, () => { whole = false; }],
    'suelo: pasada previa': hide(() => [batch.depth]),
    alrededores: hide(() => meshes(/^(Surround|Beyond|Region|Surf)/)),
    matas: hide(() => meshes(/^Veg(Shrub|Upright|FarScrub)/)), hierba: hide(() => meshes(/^Veg(Meadow|Plume|Fern|Frond)|NearGrass/)), flores: hide(() => meshes(/^VegFlower/)), plantas: hide(() => meshes(PLANTS)),
    bloques: hide(() => tw.scene.getObjectByName('FallenBlocks')?.children ?? []),
    mar: flag(tw.water, 'visible'), reflejo: flag(st.water, 'planarReflections'), cielo: flag(tw.sky, 'visible'),
    'GTAO+MRT': flag(st.postfx, 'ao'), bloom: flag(st.postfx, 'bloom'), nitidez: flag(st.postfx, 'sharpness', 'none'), 'sombras del sol': flag(tw.sun, 'castShadow'),
  };
  const only = (window.__only || '').split(',').filter(Boolean);
  const best = (l, k) => Math.min(...l.map((r) => r.low[k]));
  const t0 = performance.now();
  for (const [name, [off, on]] of Object.entries(parts)) {
    if (only.length && !only.includes(name)) continue;
    if (performance.now() - t0 > Number(window.__budget || 50) * 1000) { console.log('[bench]', `(sin tiempo: ${name})`); continue; }
    // Whatever changes a shader has to be built once before it counts.
    off(); await B.run(2, 40); on(); await B.run(2, 40);
    const [full, without] = [[], []];
    // Three.js builds the shaders of the whole scene again for these.
    const settle = name === 'sombras del sol' ? 60 : 4;
    for (let i = 0; i < 6; i++) { full.push(await B.run(6, settle)); off(); without.push(await B.run(6, settle)); on(); }
    const cost = (k) => (best(full, k) - best(without, k)).toFixed(2).padStart(6);
    console.log('[bench]', `${name.padEnd(30)} ${cost('sum')} ms, de ellos ${cost('main')} en la pasada principal (entero ${best(full, 'sum').toFixed(2)})`);
  }
  return 'fin';
})()
