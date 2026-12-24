// Injected before the app loads (scripts/gpu-bench.mjs). Wraps WebGPU so every render/compute pass gets
// GPU timestamps, and counts draws/triangles per pipeline. Nothing in the app itself changes.
(() => {
  // The scene picks random rock shapes on every load: seed Math.random so runs are comparable.
  let seed = 1234567;
  Math.random = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const MAX_PASSES = 2048;
  const B = (window.__gpuBench = { on: false, passes: [], rafMs: [], frame: 0, preFrame: null });
  const texOf = new WeakMap();
  const passOf = new WeakMap();
  const nameOf = new WeakMap();

  const reqDevice = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (desc = {}) {
    const f = new Set(desc.requiredFeatures ?? []);
    if (this.features.has('timestamp-query')) f.add('timestamp-query');
    const dev = await reqDevice.call(this, { ...desc, requiredFeatures: [...f] });
    if (!B.device && dev.features.has('timestamp-query')) {
      B.device = dev;
      B.adapter = `${this.info?.vendor} ${this.info?.architecture} ${this.info?.description || ''}`;
      B.qs = dev.createQuerySet({ type: 'timestamp', count: MAX_PASSES * 2 });
      B.buf = dev.createBuffer({ size: MAX_PASSES * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    }
    return dev;
  };
  // Video memory: every texture/buffer the app creates and has not destroyed.
  const BPP = { r8unorm: 1, rg8unorm: 2, rgba8unorm: 4, 'rgba8unorm-srgb': 4, bgra8unorm: 4, r16float: 2, rg16float: 4, rgba16float: 8, r32float: 4, rgba32float: 16, depth32float: 4, 'depth24plus': 4, 'depth24plus-stencil8': 4, depth16unorm: 2, rg11b10ufloat: 4 };
  B.mem = new Map();
  for (const [k, sizeOf] of [['createTexture', (t) => { let b = 0; for (let m = 0; m < t.mipLevelCount; m++) b += Math.max(1, t.width >> m) * Math.max(1, t.height >> m) * (t.dimension === '3d' ? Math.max(1, t.depthOrArrayLayers >> m) : t.depthOrArrayLayers) * (BPP[t.format] ?? 4) * t.sampleCount; return b; }], ['createBuffer', (b) => b.size]]) {
    const o = GPUDevice.prototype[k];
    GPUDevice.prototype[k] = function (d) {
      const r = o.call(this, d);
      B.mem.set(r, { bytes: sizeOf(r), what: k === 'createBuffer' ? 'buffer' : `${r.width}x${r.height}${r.depthOrArrayLayers > 1 ? 'x' + r.depthOrArrayLayers : ''} ${r.format} mips${r.mipLevelCount}`, label: d.label || '' });
      const kill = r.destroy; r.destroy = function () { B.mem.delete(r); return kill.call(r); };
      return r;
    };
  }
  const createView = GPUTexture.prototype.createView;
  GPUTexture.prototype.createView = function (d) {
    const v = createView.call(this, d);
    texOf.set(v, { t: this, mip: d?.baseMipLevel ?? 0 });
    return v;
  };
  for (const k of ['createRenderPipeline', 'createComputePipeline', 'createRenderPipelineAsync', 'createComputePipelineAsync']) {
    const o = GPUDevice.prototype[k];
    GPUDevice.prototype[k] = function (d) {
      const r = o.call(this, d);
      const tag = (p) => { nameOf.set(p, d.label || k); return p; };
      return r instanceof Promise ? r.then(tag) : tag(r);
    };
  }
  const size = (v) => {
    const e = texOf.get(v);
    return e ? `${Math.max(1, e.t.width >> e.mip)}x${Math.max(1, e.t.height >> e.mip)} ${e.t.format}` : '?';
  };
  const begin = (kind, orig) => function (desc = {}) {
    if (!B.on || B.passes.length >= MAX_PASSES || !B.qs) return orig.call(this, desc);
    const i = B.passes.length;
    const color = kind === 'render' ? [...(desc.colorAttachments ?? [])].filter(Boolean) : [];
    const rec = {
      kind, frame: B.frame, label: desc.label || '',
      target: color[0] ? size(color[0].view) : desc.depthStencilAttachment ? `depth ${size(desc.depthStencilAttachment.view)}` : '',
      n: color.length, draws: 0, tris: 0, by: {},
    };
    B.passes.push(rec);
    const d = {
      label: desc.label,
      timestampWrites: { querySet: B.qs, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 },
    };
    if (kind === 'render') {
      d.colorAttachments = desc.colorAttachments;
      if (desc.depthStencilAttachment) d.depthStencilAttachment = desc.depthStencilAttachment;
      if (desc.occlusionQuerySet) d.occlusionQuerySet = desc.occlusionQuerySet;
    }
    const enc = orig.call(this, d);
    passOf.set(enc, rec);
    return enc;
  };
  GPUCommandEncoder.prototype.beginRenderPass = begin('render', GPUCommandEncoder.prototype.beginRenderPass);
  GPUCommandEncoder.prototype.beginComputePass = begin('compute', GPUCommandEncoder.prototype.beginComputePass);
  for (const P of [GPURenderPassEncoder, GPUComputePassEncoder]) {
    const sp = P.prototype.setPipeline;
    P.prototype.setPipeline = function (p) {
      const r = B.on && passOf.get(this);
      if (r) r.pipe = nameOf.get(p) || '?';
      return sp.call(this, p);
    };
  }
  const count = (r, tris) => {
    r.draws++; r.tris += tris;
    const b = (r.by[r.pipe] ??= [0, 0]);
    b[0]++; b[1] += tris;
  };
  const dr = GPURenderPassEncoder.prototype.draw;
  GPURenderPassEncoder.prototype.draw = function (n, inst = 1, ...a) {
    const r = B.on && passOf.get(this); if (r) count(r, (n / 3) * inst);
    return dr.call(this, n, inst, ...a);
  };
  const di = GPURenderPassEncoder.prototype.drawIndexed;
  GPURenderPassEncoder.prototype.drawIndexed = function (n, inst = 1, ...a) {
    const r = B.on && passOf.get(this); if (r) count(r, (n / 3) * inst);
    return di.call(this, n, inst, ...a);
  };
  const raf = window.requestAnimationFrame;
  let held = [];
  // While timestamps are read back the app is paused: an uncapped frame loop starves the read-back for seconds.
  B.release = () => { B.hold = false; const h = held; held = []; for (const cb of h) window.requestAnimationFrame(cb); };
  window.requestAnimationFrame = (cb) => raf.call(window, (t) => {
    if (B.hold) { held.push(cb); return; }
    const t0 = performance.now();
    B.preFrame?.(B.frame);
    cb(t);
    if (B.on) B.rafMs.push(performance.now() - t0);
    B.frame++;
  });

  // Command traffic per frame: every submit/write/copy costs CPU here and again in the browser's GPU process.
  const tally = (P, k, extra) => {
    const o = P.prototype[k];
    P.prototype[k] = function (...a) { if (B.on) { B.cmd[k] = (B.cmd[k] ?? 0) + 1; extra?.(a); } return o.apply(this, a); };
  };
  B.cmd = {};
  tally(GPUQueue, 'submit');
  tally(GPUQueue, 'writeBuffer', (a) => { B.cmd.writeKB = (B.cmd.writeKB ?? 0) + (a[4] !== undefined ? a[4] * (a[2].BYTES_PER_ELEMENT ?? 1) : a[2].byteLength) / 1024; });
  tally(GPUCommandEncoder, 'copyTextureToTexture', (a) => { const c = a[2]; B.cmd.copyMpix = (B.cmd.copyMpix ?? 0) + ((c.width ?? c[0]) * (c.height ?? c[1] ?? 1)) / 1e6; });
  for (const k of ['setBindGroup', 'setVertexBuffer', 'setPipeline']) tally(GPURenderPassEncoder, k);

  /** True cost of a frame: app paused, frames rendered back to back without presenting (window.__profileFrame). */
  B.throughput = async () => {
    B.hold = true;
    await new Promise((r) => setTimeout(r, 100));
    await window.__profileFrame(10);
    const l = []; const j = [];
    for (let i = 0; i < 5; i++) { l.push(await window.__profileFrame(20)); j.push(window.__profileCpuMs); }
    B.release();
    return { ms: med(l), js: med(j) };
  };

  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1] ?? 0; };
  /** Records `frames` real app frames; returns medians per pass position plus totals. */
  B.run = async (frames = 40, settle = 12) => {
    const wait = (n) => new Promise((res) => { const s = B.frame; const f = () => (B.frame - s >= n ? res() : raf.call(window, f)); f(); });
    await wait(settle);
    B.passes = []; B.rafMs = []; B.cmd = {};
    const f0 = B.frame; const t0 = performance.now();
    B.on = true;
    await wait(frames);
    B.on = false;
    const wallEnd = performance.now(); const frames1 = B.frame;
    B.hold = true;
    await B.device.queue.onSubmittedWorkDone();
    const wall = (wallEnd - t0) / (frames1 - f0);
    const n = B.passes.length;
    const read = B.device.createBuffer({ size: n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = B.device.createCommandEncoder();
    enc.resolveQuerySet(B.qs, 0, n * 2, B.buf, 0);
    enc.copyBufferToBuffer(B.buf, 0, read, 0, n * 16);
    B.device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const ts = new BigUint64Array(read.getMappedRange().slice(0));
    read.destroy();
    B.release();
    B.readMs = performance.now() - wallEnd;
    B.passes.forEach((p, i) => { p.ms = Math.max(0, Number(ts[i * 2 + 1] - ts[i * 2]) / 1e6); p.t0 = ts[i * 2]; p.t1 = ts[i * 2 + 1]; });
    const byFrame = new Map();
    for (const p of B.passes) { if (!byFrame.has(p.frame)) byFrame.set(p.frame, []); byFrame.get(p.frame).push(p); }
    let fr = [...byFrame.values()];
    if (n >= MAX_PASSES) fr.pop();
    const groups = new Map();
    const totals = [];
    const sums = []; const mains = [];
    for (const ps of fr) {
      let min = ps[0].t0, max = ps[0].t1;
      const acc = new Map(); const seen = {};
      for (const p of ps) {
        if (p.t0 < min) min = p.t0; if (p.t1 > max) max = p.t1;
        const base = p.kind === 'compute' ? 'compute' : `${p.target}${p.n > 1 ? ` x${p.n}` : ''}`;
        const pipe = p.kind === 'compute' || p.draws === 1 ? (p.pipe || '').replace(/_\d+$/, '') : '';
        const key = p.kind === 'compute' ? 'compute' : `${base}|${pipe}`;
        const a = acc.get(key) ?? { ms: 0, passes: 0, draws: 0, tris: 0 };
        a.ms += p.ms; a.passes++; a.draws += p.draws; a.tris += p.tris;
        acc.set(key, a);
      }
      totals.push(Number(max - min) / 1e6);
      sums.push(ps.reduce((a, p) => a + p.ms, 0));
      mains.push(ps.reduce((a, p) => a + (p.n > 1 ? p.ms : 0), 0));
      for (const [k, a] of acc) { if (!groups.has(k)) groups.set(k, []); groups.get(k).push(a); }
    }
    const passes = [...groups].map(([k, l]) => ({
      k, ms: med(l.map((a) => a.ms)), avg: l.reduce((s, a) => s + a.ms, 0) / fr.length,
      low: Math.min(...l.map((a) => a.ms)), passes: l[l.length >> 1].passes, draws: l[l.length >> 1].draws, tris: l[l.length >> 1].tris, inFrames: l.length / fr.length,
    }));
    return {
      cmd: Object.fromEntries(Object.entries(B.cmd).map(([k, v]) => [k, +(v / fr.length).toFixed(1)])), nPasses: Math.round(n / fr.length), draws: fr[fr.length - 1].reduce((a, p) => a + p.draws, 0),
      frames: fr.length, sum: med(sums), main: med(mains), /* the best frame: what counts while another program uses the chip as well */ low: { main: Math.min(...mains), sum: Math.min(...sums) }, gpu: med(totals), gpuMax: Math.max(...totals), wall, cpu: med(B.rafMs), cpuMax: Math.max(...B.rafMs), passes,
      materials: (() => { // draws/tris per pipeline in every multi-draw pass of the last frame
        const o = {};
        for (const p of fr[fr.length - 1]) if (p.draws > 1) { const t = (o[p.target] ??= {}); for (const [k, v] of Object.entries(p.by)) { const m = k.replace(/_\d+$/, '').replace(/^renderPipeline_/, ''); const e = (t[m] ??= [0, 0]); e[0] += v[0]; e[1] += v[1]; } }
        return o;
      })(),
    };
  };
})();
