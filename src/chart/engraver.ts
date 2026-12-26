import { HALF, type Line, linesAt, loadRelief, type Relief, sample } from './relief.js';
import { canvasOf, type ChartId, clamp, type Ctx, hash, INK, mix, noise, PAPER, type Point, scaleOf, SERIF, type Size, smooth, VOYAGES } from './voyages.js';

/**
 * Draws what does not move in a sea chart, once: the paper, and the map in ink and watercolour. It takes a while, so it
 * has a thread of its own, and hands over each piece as it is done.
 */
export type EngraverMessage = ({ kind: 'draw'; chart: ChartId; url: string; spanish: boolean; to: MessagePort } & Size) | ({ kind: 'paper' } & Size);

export type Engraved =
  | { kind: 'paper'; paper: ImageBitmap }
  /** The part of the world that is drawn, metres, and its size in pixels. */
  | { kind: 'plate'; area: [number, number, number, number]; width: number; height: number; offing: Float32Array; side: number; ripples: Point[] }
  | { kind: 'tile'; x: number; y: number; tile: ImageBitmap }
  | { kind: 'done' };

const TILE = 1024;
let to: MessagePort | null = null;
const send = (m: Engraved, transfer: Transferable[]): void => to?.postMessage(m, transfer);

/** Old paper: stains, fibres, folds and a frame ruled in ink. */
function makePaper(W: number, H: number, px: number): OffscreenCanvas {
  const [c, g] = canvasOf(W, H);
  g.fillStyle = PAPER;
  g.fillRect(0, 0, W, H);
  const [small, s] = canvasOf(W / 6, H / 6);
  const img = s.createImageData(small.width, small.height);
  for (let y = 0; y < small.height; y++) {
    for (let x = 0; x < small.width; x++) {
      const [u, v] = [(x * 6) / px, (y * 6) / px];
      const stain = noise(u / 190, v / 190) * 0.55 + noise(u / 62, v / 62 + 7) * 0.3 + noise(u / 17, v / 17 + 3) * 0.15;
      const rim = Math.min(u, v, W / px - u, H / px - v);
      const worn = smooth(120, 0, rim + (noise(u / 40, v / 40) - 0.5) * 70);
      const k = (y * small.width + x) * 4;
      img.data[k] = 112;
      img.data[k + 1] = 70;
      img.data[k + 2] = 24;
      img.data[k + 3] = 255 * clamp(Math.max(0, stain - 0.42) * 0.62 + worn * 0.42);
    }
  }
  s.putImageData(img, 0, 0);
  g.imageSmoothingQuality = 'high';
  g.drawImage(small, 0, 0, W, H);
  g.lineWidth = 0.7 * px;
  for (let i = 0; i < (W * H) / (px * px) / 1500; i++) {
    const [x, y, a] = [hash(i, 1) * W, hash(i, 2) * H, hash(i, 3) * 6.3];
    g.strokeStyle = hash(i, 4) > 0.5 ? 'rgba(255,246,220,0.20)' : 'rgba(96,62,28,0.11)';
    g.beginPath();
    g.moveTo(x, y);
    g.quadraticCurveTo(x + Math.cos(a) * 9 * px, y + Math.sin(a) * 9 * px, x + Math.cos(a + 0.7) * 17 * px, y + Math.sin(a + 0.7) * 17 * px);
    g.stroke();
  }
  const fold = (x: number, y: number, w: number, h: number, across: boolean): void => {
    const f = across ? g.createLinearGradient(0, y, 0, y + h) : g.createLinearGradient(x, 0, x + w, 0);
    f.addColorStop(0, 'rgba(90,58,24,0)');
    f.addColorStop(0.47, 'rgba(90,58,24,0.17)');
    f.addColorStop(0.53, 'rgba(255,247,222,0.42)');
    f.addColorStop(1, 'rgba(255,247,222,0)');
    g.fillStyle = f;
    g.fillRect(x, y, w, h);
  };
  const wide = W > H;
  const f = 34 * px;
  for (const k of wide ? [0.25, 0.5, 0.75] : [0.5]) fold(W * k - f / 2, 0, f, H, false);
  for (const k of wide ? [0.5] : [0.25, 0.5, 0.75]) fold(0, H * k - f / 2, W, f, true);
  rule(g, W, H, px);
  return c;
}

/** The frame: two lines, and between them the degrees, one white and one black. */
function rule(g: Ctx, W: number, H: number, px: number): void {
  const [m, t] = [(Math.min(W, H) / px < 560 ? 9 : 17) * px, 6 * px];
  g.strokeStyle = g.fillStyle = INK;
  g.globalAlpha = 0.82;
  g.lineWidth = 1.1 * px;
  g.strokeRect(m, m, W - 2 * m, H - 2 * m);
  g.strokeRect(m + t, m + t, W - 2 * (m + t), H - 2 * (m + t));
  g.lineWidth = 2 * px;
  g.strokeRect(m - 4 * px, m - 4 * px, W - 2 * m + 8 * px, H - 2 * m + 8 * px);
  const run = (length: number, bar: (from: number, size: number) => void): void => {
    const n = Math.round(length / (46 * px)) * 2 + 1;
    for (let i = 0; i < n; i += 2) bar((i * length) / n, length / n);
  };
  run(W - 2 * (m + t), (a, s) => {
    g.fillRect(m + t + a, m, s, t);
    g.fillRect(m + t + a, H - m - t, s, t);
  });
  run(H - 2 * (m + t), (a, s) => {
    g.fillRect(m, m + t + a, t, s);
    g.fillRect(W - m - t, m + t + a, t, s);
  });
  g.globalAlpha = 1;
}

/** The watercolour: ochre and moss on land, lit from the north-west, and indigo along the coast. */
function makeWash({ height, offing }: Relief): OffscreenCanvas {
  const S = 440;
  const [c, g] = canvasOf(S, S);
  const img = g.createImageData(S, S);
  const m = (2 * HALF) / S;
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const [wx, wz] = [-HALF + (x + 0.5) * m, -HALF + (y + 0.5) * m];
      const h = sample(height, wx, wz);
      const blotch = noise(wx / 70, wz / 70) * 0.6 + noise(wx / 21, wz / 21) * 0.4;
      let [r, gr, b, a] = [0, 0, 0, 0];
      if (h > 0) {
        const lit = clamp(0.5 + (sample(height, wx + 9, wz + 9) - sample(height, wx - 9, wz - 9)) * 0.022);
        const high = clamp(h / 130 + (blotch - 0.5) * 0.5);
        // Moss by the coast, ochre further up, and grey-brown in the shade.
        r = mix(mix(134, 190, high), 86, (1 - lit) * 0.8);
        gr = mix(mix(148, 146, high), 74, (1 - lit) * 0.8);
        b = mix(mix(92, 84, high), 62, (1 - lit) * 0.8);
        a = 0.2 + 0.42 * (1 - lit) + (1 - high) * 0.14 + (blotch - 0.5) * 0.24;
      } else {
        const near = sample(offing, wx, wz);
        [r, gr, b] = [58, 104, 118];
        a = 0.13 + 0.5 * Math.exp(-near / 46) + (blotch - 0.5) * 0.2 * Math.exp(-near / 190);
      }
      img.data.set([r, gr, b, 255 * clamp(a)], (y * S + x) * 4);
    }
  }
  g.putImageData(img, 0, 0);
  return c;
}

interface Lines {
  coast: Line[];
  contours: { line: Line; strong: boolean }[];
  /** x, z, x, z and weight of each stroke. */
  hachures: number[];
  tufts: Point[];
}

/** Strokes downhill where it is steep, and tufts where it is level. */
function engrave({ height }: Relief): Lines {
  const contours: Lines['contours'] = [];
  for (let h = 12; h < 190; h += 12) for (const line of linesAt(height, h)) if (line.length > 24) contours.push({ line, strong: h % 48 === 0 });
  const hachures: number[] = [];
  for (let i = 0; i < 15000 && hachures.length < 3600 * 5; i++) {
    const [x, z] = [(hash(i, 1) * 2 - 1) * HALF, (hash(i, 2) * 2 - 1) * HALF];
    if (sample(height, x, z) < 1.5) continue;
    const [dx, dz] = [sample(height, x + 6, z) - sample(height, x - 6, z), sample(height, x, z + 6) - sample(height, x, z - 6)];
    const slope = Math.hypot(dx, dz) / 12;
    if (slope < 0.34 + hash(i, 3) * 0.26) continue;
    const k = (5 + Math.min(1, slope) * 13) / (slope * 12);
    // Heavier on the side away from the light.
    hachures.push(x, z, x - dx * k, z - dz * k, clamp(0.35 - (dx + dz) * 0.035, 0.12, 1));
  }
  const tufts: Point[] = [];
  for (let i = 0; i < 2600 && tufts.length < 260; i++) {
    const [x, z] = [(hash(i, 11) * 2 - 1) * HALF, (hash(i, 12) * 2 - 1) * HALF];
    if (sample(height, x, z) > 8 && Math.hypot(sample(height, x + 8, z) - sample(height, x - 8, z), sample(height, x, z + 8) - sample(height, x, z - 8)) < 3.4) tufts.push([x, z]);
  }
  return { coast: linesAt(height, 0).filter((l) => l.length > 56), contours, hachures, tufts };
}

/** One tile of the map. (x0, z0): the world point of its corner; `s`: pixels to a metre; `px`: width of a pen of 1. */
function drawTile(g: Ctx, lines: Lines, wash: OffscreenCanvas, names: (typeof VOYAGES)[ChartId]['names'], spanish: boolean, x0: number, z0: number, s: number, px: number): void {
  const { width: W, height: H } = g.canvas;
  const X = (x: number): number => (x - x0) * s;
  const Y = (z: number): number => (z - z0) * s;
  g.globalAlpha = 1;
  g.clearRect(0, 0, W, H);
  g.imageSmoothingQuality = 'high';
  g.drawImage(wash, X(-HALF), Y(-HALF), 2 * HALF * s, 2 * HALF * s);
  g.lineJoin = g.lineCap = 'round';
  g.strokeStyle = INK;
  const trace = (line: Line, shake: number, seed: number): void => {
    let on = false;
    for (let i = 0; i < line.length; i += 2) {
      const [x, y] = [X(line[i]), Y(line[i + 1])];
      if (x < -40 || y < -40 || x > W + 40 || y > H + 40) {
        on = false;
        continue;
      }
      const q = i * 0.13 + seed * 37;
      const [dx, dy] = [(noise(q, seed) - 0.5) * shake, (noise(seed + 50, q) - 0.5) * shake];
      if (on) g.lineTo(x + dx, y + dy);
      else g.moveTo(x + dx, y + dy);
      on = true;
    }
  };
  for (const strong of [false, true]) {
    g.globalAlpha = strong ? 0.6 : 0.3;
    g.lineWidth = (strong ? 1.1 : 0.75) * px;
    g.beginPath();
    for (const [i, c] of lines.contours.entries()) if (c.strong === strong) trace(c.line, 2.2 * px, i * 3);
    g.stroke();
  }
  const q = lines.hachures;
  for (const [low, high, alpha, width] of [[0, 0.4, 0.42, 0.8], [0.4, 0.7, 0.62, 1.05], [0.7, 2, 0.82, 1.35]]) {
    g.globalAlpha = alpha;
    g.lineWidth = width * px;
    g.beginPath();
    for (let i = 0; i < q.length; i += 5) {
      if (q[i + 4] < low || q[i + 4] >= high) continue;
      const [u, v] = [X(q[i]), Y(q[i + 1])];
      if (u < -60 || v < -60 || u > W + 60 || v > H + 60) continue;
      g.moveTo(u, v);
      g.lineTo(X(q[i + 2]), Y(q[i + 3]));
    }
    g.stroke();
  }
  g.globalAlpha = 0.6;
  g.lineWidth = 1.1 * px;
  g.beginPath();
  for (const [x, z] of lines.tufts) {
    const [u, v] = [X(x), Y(z)];
    for (const a of [-3, 0, 3]) {
      g.moveTo(u + a * px * 0.6, v);
      g.lineTo(u + a * px * 1.25 + (hash(x, z) - 0.4) * 3 * px, v - (6 - Math.abs(a) * 0.7) * px);
    }
  }
  g.stroke();
  for (const [width, alpha, extra] of [[2.4, 0.95, 0], [0.9, 0.6, 90]]) {
    g.globalAlpha = alpha;
    g.lineWidth = width * px;
    g.beginPath();
    for (const [i, line] of lines.coast.entries()) trace(line, (extra ? 6 : 2.4) * px, extra + i * 7);
    g.stroke();
  }
  g.globalAlpha = 0.88;
  g.textAlign = 'center';
  for (const [en, es, x, z, size, slant, water] of names) {
    g.save();
    g.translate(X(x), Y(z));
    g.rotate(slant);
    g.font = `italic ${Math.max(13 * px, size * s)}px ${SERIF}`;
    g.fillStyle = water ? '#24414f' : '#2c1a0b';
    if (!water) {
      g.strokeStyle = 'rgba(236,220,180,0.85)';
      g.lineWidth = 5 * px;
      g.strokeText(spanish ? es : en, 0, 0);
    }
    g.fillText(spanish ? es : en, 0, 0);
    g.restore();
  }
}

/** Metres to the coast on a finer grid, rounded, for waves without corners. */
function smoothOffing({ offing, height }: Relief, side: number): Float32Array {
  const fine = new Float32Array(side * side);
  const m = (2 * HALF) / (side - 1);
  for (let j = 0; j < side; j++) {
    for (let i = 0; i < side; i++) {
      const [x, z] = [-HALF + i * m, -HALF + j * m];
      let d = 0;
      for (const b of [-9, 0, 9]) for (const a of [-9, 0, 9]) d += sample(offing, x + a, z + b) * (a && b ? 1 : a || b ? 2 : 4);
      fine[j * side + i] = sample(height, x, z) > 0 ? 0 : d / 16;
    }
  }
  return fine;
}

self.onmessage = async ({ data }: MessageEvent<EngraverMessage>): Promise<void> => {
  const { width, height, ratio } = data;
  if (data.kind === 'draw') to = data.to;
  const [W, H] = [Math.round(width * ratio), Math.round(height * ratio)];
  const paper = makePaper(W, H, ratio).transferToImageBitmap();
  send({ kind: 'paper', paper }, [paper]);
  if (data.kind === 'paper') return;

  const { from, to: end, names } = VOYAGES[data.chart];
  const relief = await loadRelief(data.url);
  // As much of the world as will ever be in sight, with some room for the picture to follow the ship.
  const area = [HALF, HALF, -HALF, -HALF];
  for (const [x, z, w, h] of [from, end]) {
    const s = scaleOf(W, H, [w, h]);
    const [a, b] = [W / s / 2 + 170, H / s / 2 + 170];
    area[0] = Math.max(-HALF, Math.min(area[0], x - a));
    area[1] = Math.max(-HALF, Math.min(area[1], z - b));
    area[2] = Math.min(HALF, Math.max(area[2], x + a));
    area[3] = Math.min(HALF, Math.max(area[3], z + b));
  }
  const [mw, mh] = [area[2] - area[0], area[3] - area[1]];
  // As fine as the last picture asks for, up to what a phone, or a computer, moves with ease.
  const last = scaleOf(W, H, [end[2], end[3]]);
  const s = Math.min(last, Math.sqrt((Math.min(width, height) < 560 ? 3.2e6 : 9e6) / (mw * mh)), 4096 / Math.max(mw, mh));
  const [tw, th] = [Math.floor(mw * s), Math.floor(mh * s)];
  const ripples: Point[] = [];
  for (let j = 0; j < 30; j++) {
    for (let i = 0; i < 30; i++) {
      const [x, z] = [(i + hash(i, j + 40) * 0.8 - 15) * 62, (j + hash(j, i + 60) * 0.8 - 15) * 62];
      if (sample(relief.offing, x, z) > 105) ripples.push([x, z]);
    }
  }
  const side = 480;
  const offing = smoothOffing(relief, side);
  send({ kind: 'plate', area: [area[0], area[1], mw, mh], width: tw, height: th, offing, side, ripples }, [offing.buffer as ArrayBuffer]);

  const [wash, lines] = [makeWash(relief), engrave(relief)];
  // What is in sight first comes first.
  const { course } = VOYAGES[data.chart];
  const tiles: [number, number, number][] = [];
  for (let y = 0; y < th; y += TILE) for (let x = 0; x < tw; x += TILE) tiles.push([x, y, Math.hypot(area[0] + (x + TILE / 2) / s - course[1][0], area[1] + (y + TILE / 2) / s - course[1][1])]);
  tiles.sort((a, b) => a[2] - b[2]);
  for (const [x, y] of tiles) {
    const [c, g] = canvasOf(Math.min(TILE, tw - x), Math.min(TILE, th - y));
    drawTile(g, lines, wash, names, data.spanish, area[0] + x / s, area[1] + y / s, s, (ratio * s) / last);
    const tile = c.transferToImageBitmap();
    send({ kind: 'tile', x, y, tile }, [tile]);
  }
  send({ kind: 'done' }, []);
};
