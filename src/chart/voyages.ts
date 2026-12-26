/** Where the ship of each chart sails, and what all that draw it share. */
export type ChartId = 'isla-brava' | 'playa-silencio';

export interface Size {
  /** CSS pixels, and how many are drawn for each. */
  width: number;
  height: number;
  ratio: number;
}

export type Point = [number, number];
export type Ctx = OffscreenCanvasRenderingContext2D;

export const INK = '#3a2614';
export const RED = '#9c3521';
export const INDIGO = '#39586a';
export const PAPER = '#e6d3a8';
export const LIGHT_PAPER = '#f1e3c0';
export const SERIF = '"Palatino Linotype", Palatino, "Book Antiqua", "Hoefler Text", Georgia, serif';

export interface Voyage {
  /** World points (x, z) from open sea to the landing place. */
  course: Point[];
  /** Middle of the picture and metres it spans (for a wide screen), at the start and on arrival. */
  from: [number, number, number, number];
  to: [number, number, number, number];
  /** Text, place, size in metres, slant, and whether it is water. */
  names: [string, string, number, number, number, number, boolean][];
  serpent: Point;
}

export const VOYAGES: Record<ChartId, Voyage> = {
  'playa-silencio': {
    course: [[-800, -650], [-560, -590], [-370, -450], [-330, -260], [-310, -90], [-200, 15], [-90, 78], [8, 96]],
    from: [-330, -330, 1450, 820],
    to: [-70, 20, 900, 510],
    names: [
      ['Playa del Silencio', 'Playa del Silencio', 192, 112, 29, -0.05, false],
      ['Cantabrian Sea', 'Mar Cantábrico', -392, 22, 33, -0.06, true],
      ['Castañeras', 'Castañeras', 205, 232, 23, 0.03, false],
      ['The headland', 'La península', 84, -128, 18, -0.42, false],
    ],
    serpent: [-560, -130],
  },
  'isla-brava': {
    course: [[640, -400], [440, -370], [190, -345], [-70, -345], [-310, -285], [-400, -110], [-330, 40], [-180, 45], [-52, 14]],
    from: [130, -170, 1250, 705],
    to: [10, 0, 900, 506],
    names: [
      ['Wild Island', 'Isla Brava', 85, 30, 46, -0.12, false],
      ['Cantabrian Sea', 'Mar Cantábrico', -30, 360, 50, 0.05, true],
      ['The needles', 'Las agujas', -290, 232, 19, 0.08, true],
      ['The arch', 'El arco', -292, -172, 19, -0.1, true],
    ],
    serpent: [430, 250],
  },
};

export const clamp = (v: number, a = 0, b = 1): number => Math.min(b, Math.max(a, v));
export const mix = (a: number, b: number, k: number): number => a + (b - a) * k;
export const smooth = (a: number, b: number, v: number): number => {
  const k = clamp((v - a) / (b - a));
  return k * k * (3 - 2 * k);
};
export const hash = (a: number, b = 0): number => {
  const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return s - Math.floor(s);
};
export const noise = (x: number, y: number): number => {
  const [i, j] = [Math.floor(x), Math.floor(y)];
  const [u, v] = [smooth(0, 1, x - i), smooth(0, 1, y - j)];
  return mix(mix(hash(i, j), hash(i + 1, j), u), mix(hash(i, j + 1), hash(i + 1, j + 1), u), v);
};

/** Drawn by the processor: the graphics chip is busy with the shaders of the scene, and would make them wait. */
export const canvasOf = (w: number, h: number): [OffscreenCanvas, Ctx] => {
  const c = new OffscreenCanvas(Math.max(1, Math.round(w)), Math.max(1, Math.round(h)));
  return [c, c.getContext('2d', { willReadFrequently: true })!];
};

/** Pixels to a metre when the picture spans that many. */
export const scaleOf = (W: number, H: number, span: [number, number]): number => Math.sqrt((W * H) / (span[0] * span[1]));
