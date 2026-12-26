import { canvasOf, type Ctx, hash, INDIGO, INK, LIGHT_PAPER, type Point, RED, SERIF } from './voyages.js';

/** Part of the sheet, 0-1, and its size in pixels. `x`, `y`: where in it, 0-1, is the point it is held by. */
export interface Sprite {
  uv: [number, number, number, number];
  w: number;
  h: number;
  x: number;
  y: number;
}

export interface Sprites {
  sheet: OffscreenCanvas;
  clouds: Sprite[];
  /** Loops, picture by picture. */
  ship: Sprite[];
  serpent: Sprite[];
  gull: Sprite[];
  card: Sprite;
  needle: Sprite;
  ripple: Sprite;
  foam: Sprite;
  dash: Sprite;
  bar: Sprite;
}

const SIDE = 2048;

/** All that moves over the chart, drawn once side by side. `px`: pixels to one of CSS; `ship`, `rose`: sizes in pixels. */
export function drawSprites(px: number, ship: number, rose: number): Sprites {
  const [sheet, g] = canvasOf(SIDE, SIDE);
  g.lineJoin = g.lineCap = 'round';
  let [x, y, row] = [2, 2, 0];
  // `at`: the point it is held by, from the corner.
  const add = (w: number, h: number, at: Point, draw: (g: Ctx) => void): Sprite => {
    const [W, H] = [Math.ceil(w), Math.ceil(h)];
    if (x + W + 4 > SIDE) [x, y, row] = [2, y + row + 4, 0];
    g.save();
    g.beginPath();
    g.rect(x, y, W, H);
    g.clip();
    g.translate(x + at[0], y + at[1]);
    draw(g);
    g.restore();
    const s: Sprite = { uv: [x / SIDE, y / SIDE, (x + W) / SIDE, (y + H) / SIDE], w: W, h: H, x: at[0] / W, y: at[1] / H };
    x += W + 4;
    row = Math.max(row, H);
    return s;
  };
  const many = (n: number, make: (k: number) => Sprite): Sprite[] => Array.from({ length: n }, (_, i) => make(i / n));

  const u = ship / 10;
  const e = 5 * px;
  return {
    sheet,
    clouds: [0, 1, 2, 3].map((kind) => add(440, 300, [220, 160], (c) => cloud(c, kind))),
    ship: many(24, (k) => add(22 * u, 20.5 * u, [9.5 * u, 15.6 * u], (c) => vessel(c, u, px, k))),
    serpent: many(16, (k) => add(25 * e, 11.5 * e, [10 * e, 11.5 * e], (c) => serpent(c, e, px, k))),
    gull: many(12, (k) => add(26 * px, 20 * px, [13 * px, 12 * px], (c) => gull(c, px, k))),
    card: add(rose * 2.56, rose * 2.56, [rose * 1.28, rose * 1.28], (c) => card(c, rose, px)),
    needle: add(rose * 0.3, rose * 1.2, [rose * 0.15, rose * 0.8], (c) => needle(c, rose, px)),
    ripple: add(44 * px, 18 * px, [17 * px, 9 * px], (c) => ripple(c, px)),
    foam: add(ship * 0.42, ship * 0.24, [ship * 0.21, ship * 0.2], (c) => foam(c, ship, px)),
    dash: add(64, 24, [32, 12], (c) => {
      c.strokeStyle = RED;
      c.lineWidth = 18;
      c.beginPath();
      c.moveTo(-20, 0);
      c.lineTo(20, 0);
      c.stroke();
    }),
    bar: add(32, 16, [16, 8], (c) => {
      c.fillStyle = INK;
      c.fillRect(-16, -5, 32, 10);
    }),
  };
}

/** A cloud as engravers made them: curls, and lines of shade underneath. */
function cloud(g: Ctx, kind: number): void {
  g.translate(-220, -160);
  g.scale(2, 2);
  const lobes: [number, number, number][] = [];
  const n = 5 + (kind % 2);
  for (let i = 0; i < n; i++) {
    const k = i / (n - 1);
    lobes.push([38 + k * 144, 92 - Math.sin(k * Math.PI) * (24 + hash(kind, i) * 18), 24 + Math.sin(k * Math.PI) * 13 + hash(i, kind) * 7]);
  }
  const rings = (k: number, dx: number, dy: number, from: number, to: number, fill: boolean): void => {
    for (const [x, y, r] of lobes) {
      g.beginPath();
      g.arc(x + r * dx, y + r * dy, r * k, from, to);
      if (fill) g.fill();
      else g.stroke();
    }
  };
  g.strokeStyle = INK;
  g.fillStyle = LIGHT_PAPER;
  g.lineWidth = 5;
  rings(1, 0, 0, 0, 7, false);
  rings(1, 0, 0, 0, 7, true);
  g.lineWidth = 1.7;
  g.globalAlpha = 0.75;
  rings(0.62, 0.1, 0.14, -2.6 + kind * 0.3, 0.5, false);
  g.globalAlpha = 0.42;
  g.beginPath();
  for (let i = 0; i < 4; i++) {
    g.moveTo(56 + i * 9, 100 + i * 5);
    g.lineTo(166 - i * 12, 100 + i * 5);
  }
  g.stroke();
}

/** `u`: a tenth of its length. `k`: 0-1, once round for the sails and three times for the pennant. */
function vessel(g: Ctx, u: number, px: number, k: number): void {
  const beat = (n: number, off = 0): number => Math.sin((k * n + off) * Math.PI * 2);
  const puff = 1 + beat(1) * 0.12;
  g.strokeStyle = INK;
  g.lineWidth = 1.5 * px;
  g.beginPath();
  g.moveTo(-7.4 * u, -0.6 * u);
  g.lineTo(-7.9 * u, -2.6 * u);
  g.lineTo(-4.3 * u, -2.3 * u);
  g.lineTo(-3.7 * u, -0.5 * u);
  g.lineTo(4.2 * u, -0.4 * u);
  g.lineTo(5 * u, -1.5 * u);
  g.lineTo(7.7 * u, -1.8 * u);
  g.quadraticCurveTo(7 * u, 3 * u, 3.3 * u, 3.6 * u);
  g.lineTo(-4.6 * u, 3.6 * u);
  g.quadraticCurveTo(-7 * u, 2.8 * u, -7.4 * u, -0.6 * u);
  g.fillStyle = '#7a4a24';
  g.fill();
  g.stroke();
  const strokes = (width: number, lines: readonly (readonly [number, number, number, number])[]): void => {
    g.lineWidth = width * px;
    g.beginPath();
    for (const [x0, y0, x1, y1] of lines) {
      g.moveTo(x0 * u, y0 * u);
      g.lineTo(x1 * u, y1 * u);
    }
    g.stroke();
  };
  strokes(0.8, [[-6.9, 0.8, 6.2, 0.9], [-6.9, 2, 6.2, 2.1]]);
  // Masts and bowsprit, and the rigging
  strokes(1.7, [[-4.4, -0.5, -4.4, -9.4], [0.3, -0.5, 0.3, -13], [4.2, -0.5, 4.2, -9.2], [6.6, -1.7, 11, -4.2]]);
  strokes(0.6, [[-4.4, -9.2, -7.8, -2.6], [0.3, -12.8, -4.3, -2.4], [0.3, -12.8, 4.2, -9], [4.2, -9, 10.8, -4.1]]);
  g.lineWidth = 1.3 * px;
  const sail = (x: number, y: number, w: number, h: number, cross = false): void => {
    const belly = 1.9 * puff;
    g.beginPath();
    g.moveTo((x - w * 0.42) * u, y * u);
    g.lineTo((x + w * 0.42) * u, y * u);
    g.quadraticCurveTo((x + w * 0.42 + belly) * u, (y + h * 0.55) * u, (x + w * 0.52) * u, (y + h) * u);
    g.quadraticCurveTo((x + belly * 0.4) * u, (y + h * 0.86) * u, (x - w * 0.52) * u, (y + h) * u);
    g.quadraticCurveTo((x - w * 0.42 + belly * 0.7) * u, (y + h * 0.5) * u, (x - w * 0.42) * u, y * u);
    g.fillStyle = '#f4e8c9';
    g.fill();
    g.stroke();
    if (!cross) return;
    const [mx, my] = [x + belly * 0.62, y + h * 0.48];
    g.fillStyle = RED;
    g.fillRect((mx - 0.42) * u, (my - 1.9) * u, 0.84 * u, 3.8 * u);
    g.fillRect((mx - 1.7) * u, (my - 0.75) * u, 3.4 * u, 0.84 * u);
  };
  sail(-4.4, -8.6, 3.4, 5);
  sail(4.2, -8.4, 3.4, 5.4);
  sail(0.3, -12.2, 3.4, 3.4);
  sail(0.3, -8.4, 5, 6, true);
  g.beginPath();
  g.moveTo(0.3 * u, -13 * u);
  g.quadraticCurveTo(-1.4 * u, (-14 + beat(3) * 0.5) * u, -3.7 * u, (-13.2 + beat(3, 0.22) * 0.7) * u);
  g.lineTo(0.3 * u, -12 * u);
  g.fillStyle = RED;
  g.fill();
}

/** The Cuélebre, the serpent of the Asturian tales. It is held by the line of the water. */
function serpent(g: Ctx, u: number, px: number, k: number): void {
  const beat = (off: number): number => Math.sin(k * Math.PI * 2 - off);
  const nod = beat(2.4) * 0.6 * u;
  g.translate(-2.2 * u, 0);
  for (const [width, colour] of [[3.4, INK], [2.5, '#67804f']] as const) {
    g.strokeStyle = colour;
    g.lineWidth = width * u;
    for (const [i, [mx, r]] of ([[-3.6, 2.1], [1.8, 2.8]] as const).entries()) {
      g.beginPath();
      g.ellipse(mx * u, beat(i * 1.1) * 0.7 * u, r * u, r * 1.15 * u, 0, Math.PI, 0);
      g.stroke();
    }
    g.beginPath();
    g.moveTo(7.6 * u, 2 * u);
    g.bezierCurveTo(7.4 * u, -5 * u + nod, 8.4 * u, -7.4 * u + nod, 11.2 * u, -6.6 * u + nod);
    g.stroke();
  }
  g.strokeStyle = g.fillStyle = INK;
  g.lineWidth = 1.2 * px;
  g.beginPath();
  g.arc(10.8 * u, -7.1 * u + nod, 0.36 * u, 0, 7);
  g.fill();
  g.beginPath();
  g.moveTo(12.4 * u, -6.4 * u + nod);
  g.lineTo(14 * u, -6.7 * u + nod);
  g.lineTo(13.4 * u, -5.9 * u + nod);
  g.stroke();
}

function gull(g: Ctx, px: number, k: number): void {
  const w = 10 * px;
  const flap = Math.sin(k * Math.PI * 2) * 0.6;
  g.strokeStyle = INK;
  g.lineWidth = 1.7 * px;
  g.globalAlpha = 0.85;
  g.beginPath();
  g.moveTo(-w, -flap * w * 0.6);
  g.quadraticCurveTo(-w * 0.45, -w * (0.42 + flap * 0.5), 0, 0);
  g.quadraticCurveTo(w * 0.45, -w * (0.42 + flap * 0.5), w, -flap * w * 0.6);
  g.stroke();
}

function ripple(g: Ctx, px: number): void {
  const w = 9 * px;
  g.strokeStyle = INDIGO;
  g.lineWidth = 1.2 * px;
  g.globalAlpha = 0.7;
  g.beginPath();
  for (const [x, y] of [[0, 0], [w * 1.1, w * 0.75]]) {
    g.moveTo(x - w, y);
    g.quadraticCurveTo(x - w * 0.5, y - w * 0.62, x, y);
    g.quadraticCurveTo(x + w * 0.5, y - w * 0.62, x + w, y);
  }
  g.stroke();
}

function foam(g: Ctx, size: number, px: number): void {
  g.strokeStyle = INK;
  g.lineWidth = 1.4 * px;
  g.beginPath();
  g.moveTo(-size * 0.17, 0);
  g.quadraticCurveTo(0, -size * 0.13, size * 0.17, 0);
  g.stroke();
}

/** The rose of the winds. */
function card(g: Ctx, r: number, px: number): void {
  g.fillStyle = LIGHT_PAPER;
  g.globalAlpha = 0.86;
  g.beginPath();
  g.arc(0, 0, r * 1.06, 0, 7);
  g.fill();
  g.globalAlpha = 0.94;
  g.strokeStyle = INK;
  for (const [k, w] of [[1.06, 1.8], [0.98, 0.8], [0.8, 0.8]]) {
    g.lineWidth = w * px;
    g.beginPath();
    g.arc(0, 0, r * k, 0, 7);
    g.stroke();
  }
  g.lineWidth = 0.9 * px;
  g.beginPath();
  for (let i = 0; i < 72; i++) {
    const a = (i * Math.PI) / 36;
    const k = i % 6 ? 0.92 : 0.84;
    g.moveTo(Math.cos(a) * r * k, Math.sin(a) * r * k);
    g.lineTo(Math.cos(a) * r * 0.98, Math.sin(a) * r * 0.98);
  }
  g.stroke();
  // Three stars, one over the other, each point half in light and half in shade.
  for (const [n, off, long, wide, dark] of [[8, Math.PI / 8, 0.5, 0.14, INK], [4, Math.PI / 4, 0.64, 0.18, INDIGO], [4, 0, 0.86, 0.21, RED]] as const) {
    for (let i = 0; i < n; i++) {
      const a = off + (i * Math.PI * 2) / n - Math.PI / 2;
      for (const side of [-1, 1]) {
        const b = a + (side * Math.PI) / n;
        g.beginPath();
        g.moveTo(0, 0);
        g.lineTo(Math.cos(b) * r * wide, Math.sin(b) * r * wide);
        g.lineTo(Math.cos(a) * r * long, Math.sin(a) * r * long);
        g.closePath();
        g.fillStyle = side > 0 ? dark : LIGHT_PAPER;
        g.fill();
        g.lineWidth = 0.8 * px;
        g.stroke();
      }
    }
  }
  g.fillStyle = INK;
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.font = `${r * 0.2}px ${SERIF}`;
  g.fillText('N', 0, -r * 1.17);
}

function needle(g: Ctx, r: number, px: number): void {
  g.beginPath();
  g.moveTo(0, -r * 0.72);
  g.lineTo(r * 0.055, 0);
  g.lineTo(0, r * 0.3);
  g.lineTo(-r * 0.055, 0);
  g.closePath();
  g.fillStyle = '#b98a35';
  g.fill();
  g.strokeStyle = INK;
  g.lineWidth = 1.1 * px;
  g.stroke();
  g.beginPath();
  g.arc(0, 0, r * 0.06, 0, 7);
  g.fillStyle = INK;
  g.fill();
}
