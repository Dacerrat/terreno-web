// Records a short scripted sculpting demo in headless Edge (WebGPU) and encodes it with ffmpeg.
// Usage: node scripts/record-demo.mjs [port=5173] [outDir=docs/media]
// Outputs demo.mp4 (used by the no-WebGPU fallback, copy it to public/media) and demo.webp (README).
// Needs: the dev server running (npm run dev), Microsoft Edge and ffmpeg on PATH.
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const projectDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const port = Number(process.argv[2] || 5173);
const outDir = path.resolve(projectDir, process.argv[3] || 'docs/media');
const W = 1280;
const H = 720;

const edgePath = [
  path.join(process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)', 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
  path.join(process.env.ProgramFiles || 'C:\\Program Files', 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
].find((p) => fs.existsSync(p));
if (!edgePath) throw new Error('Microsoft Edge not found on this machine.');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const debugPort = 9333 + Math.floor(Math.random() * 500);
const profileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'terrenoweb-demo-'));
const framesDir = fs.mkdtempSync(path.join(os.tmpdir(), 'terrenoweb-frames-'));

const child = spawn(
  edgePath,
  [
    '--headless=new',
    `--remote-debugging-port=${debugPort}`,
    `--user-data-dir=${profileDir}`,
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--use-angle=d3d11',
    `--window-size=${W + 26},${H + 174}`, // new headless reserves room for browser chrome
    '--hide-scrollbars',
    '--no-first-run',
    '--no-default-browser-check',
    'about:blank',
  ],
  { stdio: ['ignore', 'ignore', 'ignore'] },
);

async function devToolsUrl() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json();
      const page = list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) return page.webSocketDebuggerUrl;
    } catch {
      // Edge still starting
    }
    await sleep(150);
  }
  throw new Error('Timed out waiting for Edge DevTools.');
}

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.id = 1;
    this.pending = new Map();
    this.handlers = new Map();
    ws.addEventListener('message', (e) => {
      const msg = JSON.parse(e.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result);
      } else if (msg.method && this.handlers.has(msg.method)) {
        this.handlers.get(msg.method)(msg.params);
      }
    });
  }
  send(method, params = {}) {
    const id = this.id++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  on(method, fn) {
    this.handlers.set(method, fn);
  }
  async eval(expression) {
    const r = await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    return r.result?.value;
  }
}

const watchdog = setTimeout(() => {
  console.error('Timed out recording the demo.');
  child.kill();
  process.exit(2);
}, 180000);

async function main() {
  const ws = new WebSocket(await devToolsUrl());
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  const cdp = new CDP(ws);
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  // Viewport comes from --window-size (an emulated size makes headless screencasts stall).
  await cdp.send('Page.navigate', { url: `http://localhost:${port}/?map=playa-silencio&hora=17.3` });

  // Wait for the loader to disappear (first full frame rendered)
  for (let i = 0; ; i++) {
    if (i > 360) {
      const diag = await cdp.eval(`({ label: document.getElementById('loading-label')?.textContent, status: document.getElementById('gpu-status')?.textContent, err: document.getElementById('error-message')?.textContent })`);
      throw new Error('App did not finish loading: ' + JSON.stringify(diag));
    }
    const ok = await cdp.eval(`!!document.querySelector('#loading.done') && !!document.getElementById('tool-hotbar')`);
    if (ok) break;
    await sleep(250);
  }
  // Clean frame: hide the side menu, top-right controls, HUD and hint; keep the weathered tool hotbar.
  await cdp.eval(`(() => {
    for (const s of ['#cam-menu', '#top-right-controls', '#hud', '#controls-hint']) {
      const el = document.querySelector(s); if (el) el.style.display = 'none';
    }
  })()`);
  // Bring brush radius down slightly via '[' shortcut so sculpt strokes read sharply at this distance.
  for (let i = 0; i < 4; i++) {
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: '[', code: 'BracketLeft', text: '[' });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: '[', code: 'BracketLeft' });
    await sleep(40);
  }
  await sleep(1400);

  const frames = [];
  let recording = true;
  const captureLoop = (async () => {
    while (recording) {
      const tStart = Date.now();
      try {
        const res = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 90 });
        if (!recording) break;
        const file = path.join(framesDir, `f${String(frames.length).padStart(5, '0')}.jpg`);
        fs.writeFileSync(file, Buffer.from(res.data, 'base64'));
        frames.push({ file, t: Date.now() / 1000 });
      } catch {
        break;
      }
      const elapsed = Date.now() - tStart;
      if (elapsed < 75) await sleep(75 - elapsed);
    }
  })();

  const t0 = Date.now();
  const log = (m) => process.env.DEMO_DEBUG && console.error(`[${((Date.now() - t0) / 1000).toFixed(1)}s] ${m} (${frames.length} frames)`);
  const mouse = (type, x, y, extra = {}) =>
    cdp.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: 1, ...extra });
  const move = (x, y) => cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', buttons: 0 });
  const key = async (k) => {
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', key: k, code: `Digit${k}`, text: k });
    await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: k, code: `Digit${k}` });
  };
  const drag = async (pts, ms) => {
    await move(pts[0][0], pts[0][1]);
    await sleep(120);
    await mouse('mousePressed', pts[0][0], pts[0][1]);
    const steps = Math.max(2, Math.round(ms / 33));
    for (let i = 1; i <= steps; i++) {
      const u = (i / steps) * (pts.length - 1);
      const a = pts[Math.floor(u)];
      const b = pts[Math.min(pts.length - 1, Math.floor(u) + 1)];
      const f = u - Math.floor(u);
      await mouse('mouseMoved', a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f);
      await sleep(33);
    }
    const last = pts[pts.length - 1];
    await mouse('mouseReleased', last[0], last[1]);
  };
  const click = async (x, y) => {
    await move(x, y);
    await sleep(150);
    await mouse('mousePressed', x, y);
    await sleep(60);
    await mouse('mouseReleased', x, y);
  };

  const clickEl = async (selector) => {
    await cdp.eval(`document.querySelector(${JSON.stringify(selector)})?.click()`);
  };

  await sleep(900);
  // 1) Two procedural sea stacks (farallones) in the turquoise bay of Playa del Silencio
  log('step 1: sea stacks');
  await clickEl('#tool-hotbar [data-tool="formation"]');
  await sleep(220);
  await clickEl('#formation-subbar [data-formation="spire"]');
  await sleep(350);
  await click(455, 530);
  await sleep(1100);
  await click(580, 555);
  await sleep(1200);

  // 2) Natural stone arch with compact dramatic span across the bay
  log('step 2: stone arch');
  await clickEl('#formation-subbar [data-formation="arch"]');
  await sleep(350);
  await click(435, 470);
  for (let i = 1; i <= 12; i++) {
    await move(435 + (85 * i) / 12, 470 + (8 * i) / 12);
    await sleep(35);
  }
  await click(520, 478);
  await sleep(1800);

  // 3) Raise dramatic coastal crags on the headland flank
  log('step 3: raise');
  await clickEl('#tool-hotbar [data-tool="strata"]');
  await sleep(300);
  await drag([[675, 430], [740, 445], [800, 465]], 1300);
  await sleep(1500);

  // 4) Carve a cove notch into the right-hand green hillside
  log('step 4: dig');
  await clickEl('#tool-hotbar [data-tool="carve"]');
  await sleep(300);
  await drag([[890, 435], [955, 450], [1015, 465]], 1300);
  await sleep(1800);

  recording = false;
  await captureLoop;
  await sleep(150);
  ws.close();
  child.kill();
  clearTimeout(watchdog);

  if (frames.length < 10) throw new Error(`Only ${frames.length} frames captured.`);
  // Real-time playback: each frame lasts until the next one arrived.
  const list = frames
    .map((f, i) => {
      const dur = i + 1 < frames.length ? Math.max(frames[i + 1].t - f.t, 0.001) : 0.1;
      return `file '${f.file.replace(/\\/g, '/')}'\nduration ${dur.toFixed(4)}`;
    })
    .join('\n');
  const listFile = path.join(framesDir, 'list.txt');
  fs.writeFileSync(listFile, `${list}\nfile '${frames[frames.length - 1].file.replace(/\\/g, '/')}'\n`);

  fs.mkdirSync(outDir, { recursive: true });
  const ffmpegBin = process.env.FFMPEG_PATH || 'ffmpeg';
  const ff = (args) => {
    const r = spawnSync(ffmpegBin, ['-y', '-loglevel', 'warning', ...args], { stdio: 'inherit' });
    if (r.status !== 0) throw new Error(`ffmpeg failed: ${args.join(' ')}`);
  };
  const mp4 = path.join(outDir, 'demo.mp4');
  ff(['-f', 'concat', '-safe', '0', '-i', listFile, '-vf', 'fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p', '-c:v', 'libx264', '-crf', '26', '-preset', 'medium', '-movflags', '+faststart', mp4]);
  // Animated WebP for the README (much smaller than a GIF of the same clip)
  const webp = path.join(outDir, 'demo.webp');
  ff(['-i', mp4, '-vf', 'fps=12,scale=768:-2:flags=lanczos', '-loop', '0', '-c:v', 'libwebp', '-quality', '68', '-compression_level', '3', webp]);
  const secs = frames[frames.length - 1].t - frames[0].t;
  console.log(`${frames.length} frames over ${secs.toFixed(1)} s (${(frames.length / secs).toFixed(1)} fps)`);
  for (const f of [mp4, webp]) console.log(`${path.relative(projectDir, f)}: ${(fs.statSync(f).size / 1e6).toFixed(1)} MB`);
}

main()
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  })
  .finally(() => {
    clearTimeout(watchdog);
    child.kill();
  });
