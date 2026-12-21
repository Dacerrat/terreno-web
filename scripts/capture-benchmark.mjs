import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectDir = path.dirname(__dirname);
const rendersDir = path.join(projectDir, 'renders');

const name = process.argv[2];
const port = Number(process.argv[3] || 5173);
const benchMode = process.argv[4] || '1';
const extraMode = process.argv[5] || '';

if (!name) {
  console.error('Usage: node scripts/capture-benchmark.mjs <render_name> [port] [mode]');
  process.exit(1);
}

fs.mkdirSync(rendersDir, { recursive: true });
const outPath = path.join(rendersDir, `${name}.png`);
if (fs.existsSync(outPath)) fs.unlinkSync(outPath);

const edgeCandidates = [
  path.join(process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)', 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
  path.join(process.env.ProgramFiles || 'C:\\Program Files', 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
];
const edgePath = edgeCandidates.find((p) => fs.existsSync(p));
if (!edgePath) {
  throw new Error('Microsoft Edge not found on this machine.');
}

const debugPort = 9333 + Math.floor(Math.random() * 500);
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'terrenoweb-bench-'));
// Extra query string (e.g. "hora=19.5") from the BENCH_QUERY env var.
const extraQuery = process.env.BENCH_QUERY ? `&${process.env.BENCH_QUERY}` : "";
const targetUrl = `http://localhost:${port}/?benchmark=${benchMode}${extraQuery}`;

const edgeArgs = [
  '--headless=new',
  `--remote-debugging-port=${debugPort}`,
  `--user-data-dir=${profileDir}`,
  '--enable-unsafe-webgpu',
  '--ignore-gpu-blocklist',
  '--use-angle=d3d11',
  '--window-size=1280,720',
  '--hide-scrollbars',
  '--no-first-run',
  '--no-default-browser-check',
  'about:blank',
];

const child = spawn(edgePath, edgeArgs, {
  stdio: ['ignore', 'ignore', 'pipe'],
});

let stderrLog = '';
child.stderr.on('data', (chunk) => {
  stderrLog += chunk.toString();
});

async function waitForDevTools(timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
      if (res.ok) {
        const list = await res.json();
        const page = list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {
      // Wait for Edge to bind port
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for Edge DevTools on port ${debugPort}.\n${stderrLog.slice(-600)}`);
}

class CDPClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.consoleMessages = [];

    ws.addEventListener('message', (event) => {
      const msg = JSON.parse(event.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method === 'Runtime.consoleAPICalled') {
        const text = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        this.consoleMessages.push(`[console.${msg.params.type}] ${text}`);
      } else if (msg.method === 'Runtime.exceptionThrown') {
        const details = msg.params.exceptionDetails;
        this.consoleMessages.push(`[exception] ${details.text} ${details.exception?.description || ''}`);
      }
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
}

async function main() {
  try {
    const wsUrl = await waitForDevTools();
    const ws = new WebSocket(wsUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', reject, { once: true });
    });

    const cdp = new CDPClient(ws);
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1280,
      height: 720,
      deviceScaleFactor: 1,
      mobile: false,
    });

    await cdp.send('Page.navigate', { url: targetUrl });

    const navStart = Date.now();
    const deadline = navStart + 120000;
    let ready = false;
    let lastStatus = '';
    while (Date.now() < deadline) {
      const evalRes = await cdp.send('Runtime.evaluate', {
        expression: `(() => ({
          ready: document.body?.dataset?.renderReady === 'true',
          errorVisible: !document.getElementById('error-overlay')?.classList.contains('hidden'),
          errorMsg: document.getElementById('error-message')?.textContent || '',
          status: document.getElementById('gpu-status')?.textContent || ''
        }))()`,
        returnByValue: true,
      });
      const val = evalRes.result?.value;
      if (val) {
        lastStatus = val.status;
        if (val.errorVisible) {
          throw new Error(`App reported WebGPU error: ${val.errorMsg}`);
        }
        if (val.ready) {
          ready = true;
          console.log(`Ready after ${((Date.now() - navStart) / 1000).toFixed(1)} s`);
          break;
        }
      }
      await new Promise((r) => setTimeout(r, 250));
    }

    if (!ready) {
      console.error('Console log:', cdp.consoleMessages.join('\n'));
      throw new Error(`Timed out waiting for benchmark renderReady (last status: "${lastStatus}")`);
    }

    // Small settle delay to ensure swapchain presents the latest frame cleanly
    await new Promise((r) => setTimeout(r, 200));

    const shot = await cdp.send('Page.captureScreenshot', {
      format: 'png',
      fromSurface: true,
    });
    const buf = Buffer.from(shot.data, 'base64');
    fs.writeFileSync(outPath, buf);

    // Measure live full-view WebGPU FPS over 45 animation frames at 1920x1080
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1920,
      height: 1080,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await new Promise((r) => setTimeout(r, 250));
    const perfEval = await cdp.send('Runtime.evaluate', {
      expression: `new Promise((resolve) => {
        const samples = [];
        let last = performance.now();
        function step(now) {
          samples.push(now - last);
          last = now;
          if (samples.length >= 45) {
            const trimmed = samples.slice(5);
            const avgMs = trimmed.reduce((a, b) => a + b, 0) / trimmed.length;
            const minMs = Math.min(...trimmed);
            const maxMs = Math.max(...trimmed);
            resolve({
              avgMs: Number(avgMs.toFixed(2)),
              fps: Number((1000 / Math.max(avgMs, 0.1)).toFixed(1)),
              minMs: Number(minMs.toFixed(2)),
              maxMs: Number(maxMs.toFixed(2)),
              res: window.innerWidth + 'x' + window.innerHeight
            });
          } else {
            requestAnimationFrame(step);
          }
        }
        requestAnimationFrame(step);
      })`,
      awaitPromise: true,
      returnByValue: true,
    });
    const perf = perfEval.result?.value;
    // With ?profile=1 the app can render the frame back to back: exact ms per frame (no vsync rounding).
    const profEval = await cdp.send('Runtime.evaluate', {
      expression: `(async () => { if (!window.__profileFrame) return null; const r = []; for (let k = 0; k < 5; k++) r.push(await window.__profileFrame(30)); r.sort((a, b) => a - b); return r; })()`,
      awaitPromise: true,
      returnByValue: true,
    });
    const prof = profEval.result?.value;
    // PROFILE_CPU=1: sample the main thread while frames render back to back; print the hottest functions.
    if (process.env.PROFILE_CPU) {
      await cdp.send('Profiler.enable');
      await cdp.send('Profiler.setSamplingInterval', { interval: 100 });
      await cdp.send('Profiler.start');
      await cdp.send('Runtime.evaluate', { expression: 'window.__profileFrame && window.__profileFrame(120)', awaitPromise: true });
      const { profile } = await cdp.send('Profiler.stop');
      const byId = new Map(profile.nodes.map((n) => [n.id, n]));
      const self = new Map();
      const dt = profile.timeDeltas || [];
      for (let i = 0; i < profile.samples.length; i++) {
        const n = byId.get(profile.samples[i]);
        const cf = n.callFrame;
        const key = `${cf.functionName || '(anon)'} ${cf.url.split('/').pop().split('?')[0]}:${cf.lineNumber + 1}`;
        self.set(key, (self.get(key) || 0) + (dt[i] || 0));
      }
      const total = [...self.values()].reduce((a, b) => a + b, 0);
      const top = [...self.entries()].sort((a, b) => b[1] - a[1]).slice(0, 30);
      console.log(`CPU profile (${(total / 1000).toFixed(0)} ms sampled, 120 frames):`);
      for (const [k, v] of top) console.log(`  ${(v / 1000 / 120).toFixed(3)} ms/frame  ${(100 * v / total).toFixed(1)}%  ${k}`);
    }
    // PROFILE_FILE=path: run that script's async expression in the page (e.g. per-part frame costs) and print it.
    if (process.env.PROFILE_FILE) {
      const partsEval = await cdp.send('Runtime.evaluate', {
        expression: fs.readFileSync(process.env.PROFILE_FILE, 'utf8'),
        awaitPromise: true,
        returnByValue: true,
      });
      console.log(partsEval.result?.value ?? JSON.stringify(partsEval.exceptionDetails ?? partsEval));
    }
    if (prof) console.log(`Frame cost: ${prof[2].toFixed(2)} ms median (min ${prof[0].toFixed(2)}, max ${prof[4].toFixed(2)}) = ${(1000 / prof[2]).toFixed(0)} FPS uncapped`);

    let sculptPerf = null;
    if (extraMode === 'sculpt') {
      const sculptEval = await cdp.send('Runtime.evaluate', {
        expression: `new Promise((resolve) => {
          const canvas = document.querySelector('canvas');
          if (!canvas) { resolve(null); return; }
          const rect = canvas.getBoundingClientRect();
          const cx0 = rect.left + rect.width * 0.56;
          const cy0 = rect.top + rect.height * 0.54;
          const dispatchPtr = (type, x, y, buttons) => {
            const ev = new PointerEvent(type, {
              bubbles: true,
              cancelable: true,
              clientX: x,
              clientY: y,
              button: 0,
              buttons,
              pointerId: 1,
              pointerType: 'mouse',
              isPrimary: true,
            });
            (type === 'pointerup' ? window : canvas).dispatchEvent(ev);
          };

          dispatchPtr('pointermove', cx0, cy0, 0);
          dispatchPtr('pointerdown', cx0, cy0, 1);

          const samples = [];
          let last = performance.now();
          let frame = 0;
          const totalDragFrames = 95;
          function step(now) {
            const dt = now - last;
            last = now;
            samples.push(dt);
            frame++;
            if (frame < totalDragFrames) {
              const t = frame / totalDragFrames;
              const x = rect.left + rect.width * (0.48 + Math.sin(t * Math.PI * 2.5) * 0.16);
              const y = rect.top + rect.height * (0.46 + Math.cos(t * Math.PI * 1.5) * 0.14);
              dispatchPtr('pointermove', x, y, 1);
              requestAnimationFrame(step);
            } else {
              const tUp0 = performance.now();
              dispatchPtr('pointerup', cx0, cy0, 0);
              const upSyncMs = performance.now() - tUp0;
              const trimmed = samples.slice(6);
              const sorted = [...trimmed].sort((a, b) => a - b);
              const avgMs = trimmed.reduce((a, b) => a + b, 0) / trimmed.length;
              const p95Ms = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
              const maxMs = sorted[sorted.length - 1];
              const minMs = sorted[0];
              resolve({
                frames: trimmed.length,
                avgMs: Number(avgMs.toFixed(2)),
                fps: Number((1000 / Math.max(avgMs, 0.1)).toFixed(1)),
                p95Ms: Number(p95Ms.toFixed(2)),
                minMs: Number(minMs.toFixed(2)),
                maxMs: Number(maxMs.toFixed(2)),
                upSyncMs: Number(upSyncMs.toFixed(2)),
              });
            }
          }
          requestAnimationFrame(step);
        })`,
        awaitPromise: true,
        returnByValue: true,
      });
      sculptPerf = sculptEval.result?.value;
    }

    ws.close();

    console.log(`Saved benchmark render: ${outPath} (${buf.length} bytes)`);
    if (perf) {
      console.log(`Full-view WebGPU Perf (${perf.res}): ${perf.fps} FPS (avg ${perf.avgMs} ms, min ${perf.minMs} ms, max ${perf.maxMs} ms)`);
    }
    if (sculptPerf) {
      console.log(`Live Sculpt Drag Perf (1920x1080, ${sculptPerf.frames} frames): ${sculptPerf.fps} FPS (avg ${sculptPerf.avgMs} ms, p95 ${sculptPerf.p95Ms} ms, min ${sculptPerf.minMs} ms, max ${sculptPerf.maxMs} ms, pointerup ${sculptPerf.upSyncMs} ms)`);
    }
    if (cdp.consoleMessages.length > 0) {
      const head = cdp.consoleMessages.slice(0, 6);
      const tail = cdp.consoleMessages.length > 6 ? cdp.consoleMessages.slice(-4) : [];
      console.log('Browser messages:\n' + [...head, ...(tail.length ? ['---'] : []), ...tail].join('\n'));
    }
  } finally {
    try {
      child.kill('SIGKILL');
    } catch {
      // ignore
    }
    setTimeout(() => {
      try {
        fs.rmSync(profileDir, { recursive: true, force: true });
      } catch {
        // ignore Windows temp file lock
      }
    }, 300);
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
