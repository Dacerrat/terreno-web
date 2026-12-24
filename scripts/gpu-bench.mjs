// GPU benchmark: real GPU milliseconds per render pass (WebGPU timestamp queries) in the app's own loop.
//   node scripts/gpu-bench.mjs <port> [views] [WxH]     e.g. node scripts/gpu-bench.mjs 5173 diablo,beach 2560x1440
// CPU: BENCH_CPU=1 with a small size (e.g. 480x270) so the GPU can't hold the main thread back.
// The app loop's own frame/JS times are inflated here (headless presentation blocks submit): trust the FPS line.
// Env: BENCH_QUERY extra URL params; BENCH_FILE=page expression evaluated per view instead of the default report.
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const dir = path.dirname(fileURLToPath(import.meta.url));
const port = process.argv[2] || '5173';
const views = (process.argv[3] || 'diablo').split(',');
const [width, height] = (process.argv[4] || '2560x1440').split('x').map(Number);
const edge = [process.env['ProgramFiles(x86)'], process.env.ProgramFiles].filter(Boolean)
  .map((p) => path.join(p, 'Microsoft/Edge/Application/msedge.exe')).find((p) => fs.existsSync(p));
const dbg = 9900 + Math.floor(Math.random() * 90);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'terrenoweb-gpubench-'));
const child = spawn(edge, ['--headless=new', `--remote-debugging-port=${dbg}`, `--user-data-dir=${profile}`,
  '--enable-unsafe-webgpu', '--enable-webgpu-developer-features', '--ignore-gpu-blocklist', '--force-high-performance-gpu',
  '--disable-backgrounding-occluded-windows',
  '--disable-renderer-backgrounding', '--disable-background-timer-throttling', '--disable-features=CalculateNativeWinOcclusion,UseEcoQoSForBackgroundProcess',
  ...(process.env.BENCH_VSYNC ? [] : ['--disable-frame-rate-limit', '--disable-gpu-vsync']), `--window-size=${width},${height}`, '--no-first-run', 'about:blank'], { stdio: 'ignore' });
// Never hang: the whole run is capped (BENCH_TIMEOUT seconds, default 60 per view).
const killAll = () => { child.kill(); try { fs.rmSync(profile, { recursive: true, force: true }); } catch { /* locked */ } };
setTimeout(() => { console.log('TIMEOUT'); killAll(); process.exit(1); }, 1000 * Number(process.env.BENCH_TIMEOUT || 60 * views.length));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** CPU seconds used so far by each browser process type (renderer, GPU...). */
async function processCpu() {
  const url = (await (await fetch(`http://127.0.0.1:${dbg}/json/version`)).json()).webSocketDebuggerUrl;
  const ws = new WebSocket(url);
  await new Promise((r) => { ws.onopen = r; });
  const list = await new Promise((r) => { ws.onmessage = (e) => r(JSON.parse(e.data).result.processInfo); ws.send('{"id":1,"method":"SystemInfo.getProcessInfo"}'); });
  ws.close();
  const o = {}; for (const p of list) o[p.type] = (o[p.type] ?? 0) + p.cpuTime;
  return o;
}
async function connect() {
  for (let i = 0; i < 100; i++) {
    try {
      const p = (await (await fetch(`http://127.0.0.1:${dbg}/json/list`)).json()).find((t) => t.type === 'page');
      if (p) return p.webSocketDebuggerUrl;
    } catch { /* starting */ }
    await sleep(150);
  }
  throw new Error('Edge did not start');
}
const f = (n, w = 7, d = 2) => n.toFixed(d).padStart(w);
function report(view, r) {
  const L = [`\n=== ${view} ${width}x${height} (${r.state}) ===`,
    `${f(r.thr.ms)} ms/frame = ${(1000 / r.thr.ms).toFixed(0)} FPS sin vsync | pasadas de GPU ${f(r.sum)} ms | JS ${f(r.thr.js)} ms | ${r.nPasses} pasadas, ${r.draws} draws, ${r.cmd.submit} submits`];
  for (const p of r.passes.sort((a, b) => b.avg - a.avg)) if (p.avg > 0.03)
    L.push(`  ${f(p.avg)} ms  x${String(p.passes).padEnd(3)} draws ${String(p.draws).padStart(4)} tris ${(p.tris / 1e6).toFixed(2)}M ${p.inFrames < 0.99 ? `[${Math.round(p.inFrames * 100)}% frames] ` : ''}${p.k}`);
  for (const [t, m] of Object.entries(r.materials)) {
    L.push(`  -- ${t}`);
    for (const [k, v] of Object.entries(m).sort((a, b) => b[1][1] - a[1][1]).slice(0, 14)) L.push(`     ${(v[1] / 1e6).toFixed(3)}M tris ${String(v[0]).padStart(4)} draws ${k}`);
  }
  return L.join('\n');
}

/** Samples the main thread while the camera moves: self and inclusive ms/frame per function. */
async function cpuProfile(view, send, evaluate) {
  const jitter = `const c = window.__tw.camera, B = window.__gpuBench; B.preFrame = (n) => { c.position.x += n % 2 ? 0.02 : -0.02; };`;
  const r = await evaluate(`(async () => { ${jitter} return B.run(60); })()`);
  const c0 = await processCpu();
  const n0 = await evaluate(`(async () => { const B = window.__gpuBench; const a = B.frame; const t = performance.now(); await new Promise((r) => setTimeout(r, 3000)); return [B.frame - a, performance.now() - t]; })()`);
  const c1 = await processCpu();
  await send('Profiler.enable');
  await send('Profiler.setSamplingInterval', { interval: 200 });
  await send('Profiler.start');
  const frames = await evaluate(`(async () => { const B = window.__gpuBench; const a = B.frame; await new Promise((r) => setTimeout(r, 2500)); return B.frame - a; })()`);
  const { result: { profile: P } } = await send('Profiler.stop');
  const node = new Map(P.nodes.map((n) => [n.id, n]));
  for (const n of P.nodes) for (const c of n.children ?? []) node.get(c).parent = n;
  const name = (n) => `${n.callFrame.functionName || '(anon)'} ${n.callFrame.url.split('/').pop().split('?')[0]}:${n.callFrame.lineNumber + 1}`;
  const self = new Map(); const incl = new Map();
  P.samples.forEach((id, i) => {
    const dt = P.timeDeltas[i] / 1000 / frames;
    self.set(name(node.get(id)), (self.get(name(node.get(id))) ?? 0) + dt);
    const seen = new Set();
    for (let n = node.get(id); n; n = n.parent) { const k = name(n); if (!seen.has(k)) { seen.add(k); incl.set(k, (incl.get(k) ?? 0) + dt); } }
  });
  console.log(`\n=== CPU ${view} ${width}x${height}: JS ${r.cpu.toFixed(2)} ms/frame, GPU ${r.gpu.toFixed(2)} ms, real ${r.wall.toFixed(2)} ms (${frames} frames perfilados) ===`);
  console.log(`por frame: ${r.nPasses} pasadas, ${r.draws} draws, ${JSON.stringify(r.cmd)}`);
  console.log(`CPU por proceso (ms/frame, todos sus hilos): ${Object.keys(c1).map((k) => `${k} ${((c1[k] - (c0[k] ?? 0)) * 1000 / n0[0]).toFixed(1)}`).join(', ')}; frame ${(n0[1] / n0[0]).toFixed(1)} ms`);
  for (const [t, m, n] of [['Propio', self, Number(process.env.BENCH_CPU) || 20], ['Inclusivo', incl, 3 * (Number(process.env.BENCH_CPU) || 20)]]) {
    console.log(`-- ${t} (ms/frame)`);
    for (const [k, v] of [...m].sort((a, b) => b[1] - a[1]).slice(0, n)) console.log(`  ${f(v, 7, 3)}  ${k}`);
  }
}

try {
  const ws = new WebSocket(await connect());
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0; const wait = new Map(); const errors = [];
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.id) { wait.get(m.id)?.(m); wait.delete(m.id); }
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.args[0]?.value === '[bench]') console.log(m.params.args[1].value);
    else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description?.slice(0, 300));
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 300));
  };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; wait.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const evaluate = async (expression) => {
    const m = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (m.error || m.result.exceptionDetails) throw new Error(JSON.stringify(m.error ?? m.result.exceptionDetails).slice(0, 800));
    return m.result.result.value;
  };
  await send('Page.enable'); await send('Runtime.enable');
  // A hidden page gets no animation frames: keep it in front and "focused".
  await send('Page.bringToFront'); await send('Emulation.setFocusEmulationEnabled', { enabled: true });
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await send('Page.addScriptToEvaluateOnNewDocument', { source: fs.readFileSync(path.join(dir, 'gpu-bench-page.js'), 'utf8') });
  const extra = process.env.BENCH_QUERY ? `&${process.env.BENCH_QUERY}` : '';
  for (const view of views) {
    const t0 = Date.now();
    await send('Page.navigate', { url: `http://localhost:${port}/?${process.env.BENCH_LIVE ? 'view' : 'benchmark'}=${view}&profile=1${extra}` });
    let ok = false;
    while (Date.now() - t0 < 120000 && !ok) { await sleep(250); ok = await evaluate(process.env.BENCH_LIVE ? `!!window.__tw && (document.getElementById('loading')?.classList.contains('done') ?? true)` : `document.body?.dataset?.renderReady === 'true'`).catch(() => false); }
    if (!ok) { console.log(`${view}: no llegó a renderReady`, errors.slice(0, 3)); continue; }
    if (view === views[0]) console.log('GPU:', await evaluate('window.__gpuBench.adapter'));
    console.log(`\n${view}: listo en ${((Date.now() - t0) / 1000).toFixed(1)} s`);
    await sleep(1500);
    if (process.env.BENCH_SHOT) { // BENCH_SHOT=<prefix>: also save what was measured, to catch "fast because it isn't drawn"
      const shot = await send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync(`${process.env.BENCH_SHOT}-${view}.png`, Buffer.from(shot.result.data, 'base64'));
    }
    if (process.env.BENCH_CPU) { await cpuProfile(view, send, evaluate); continue; }
    if (process.env.BENCH_FILE) { await evaluate(`window.__only = ${JSON.stringify(process.env.BENCH_ONLY || '')}`); console.log(await evaluate(fs.readFileSync(process.env.BENCH_FILE, 'utf8'))); continue; }
    const still = await evaluate('(async () => ({ ...(await window.__gpuBench.run(40)), thr: await window.__gpuBench.throughput() }))()');
    console.log(report(view, { ...still, state: 'cámara quieta' }));
    // Tiny camera jitter: same picture, but cascades and rock LOD work as they do while flying.
    const moving = await evaluate(`(async () => { const c = window.__tw.camera; window.__gpuBench.preFrame = (n) => { c.position.x += n % 2 ? 0.02 : -0.02; }; const r = await window.__gpuBench.run(40); window.__gpuBench.preFrame = null; r.thr = await window.__gpuBench.throughput(); return r; })()`);
    console.log(report(view, { ...moving, state: 'cámara en movimiento' }));
  }
  if (errors.length) console.log('\nErrores de página:', [...new Set(errors)].slice(0, 5));
  ws.close();
} finally {
  child.kill();
  setTimeout(() => { killAll(); process.exit(); }, 800);
}
