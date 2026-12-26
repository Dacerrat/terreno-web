import type { ChartId, ChartMessage } from './chartWorker.js';
import type { EngraverMessage } from './engraver.js';

/**
 * The loading screen: an old sea chart on which a ship sails to the map that is being opened. It is drawn on a thread of
 * its own, since the page is too busy meanwhile. Nothing big may be imported here: it has to show before all the rest.
 */
let worker: Worker | null = null;
let engraver: Worker | null = null;
let canvas: HTMLCanvasElement | null = null;
let closing = 0;

const isChart = (id: string | null): id is ChartId => id === 'isla-brava' || id === 'playa-silencio';

/** The map the page is going to open, as far as one can tell this early: see `startMap` in main.ts. */
function firstChart(): ChartId {
  const params = new URLSearchParams(location.search);
  const map = params.get('map');
  if (isChart(map)) return map;
  if (map === 'karst') return 'isla-brava';
  if (['playa', 'peninsula', 'acantilados', 'praderas'].includes(params.get('view') ?? '')) return 'playa-silencio';
  if (params.get('view')) return 'isla-brava';
  try {
    const last = localStorage.getItem('galerna.map');
    if (isChart(last)) return last;
  } catch {
    // No memory of other visits.
  }
  return 'playa-silencio';
}

const spanish = (): boolean => {
  try {
    return localStorage.getItem('galerna.lang') === 'es';
  } catch {
    return false;
  }
};

const size = (): { width: number; height: number; ratio: number } => {
  // Every pixel of a common screen; of a fine one, as many as are worth it.
  const ratio = Math.min(devicePixelRatio || 1, Math.max(1, 2600 / Math.max(innerWidth, innerHeight, 1)), 2);
  return { width: innerWidth, height: innerHeight, ratio };
};

const send = (m: ChartMessage, transfer: Transferable[] = []): void => worker?.postMessage(m, transfer);
const order = (m: EngraverMessage, transfer: Transferable[] = []): void => engraver?.postMessage(m, transfer);
const resized = (): void => {
  send({ kind: 'size', ...size() });
  order({ kind: 'paper', ...size() });
};

let tellReady = (): void => {};
/**
 * Once the chart has its share of the graphics chip. Whatever asks for the chip before that has it wait twice as long; it
 * never takes more than a moment.
 */
export const chartReady = new Promise<void>((done) => (tellReady = done));

/** Unrolls the chart of a map. */
export function openChart(id: string | null = firstChart()): void {
  clearTimeout(closing);
  closeChart();
  const screen = document.getElementById('loading');
  if (!screen) return;
  const chart = isChart(id) ? id : 'isla-brava';
  const name = document.getElementById('loading-map');
  if (name) name.textContent = chart === 'isla-brava' ? (spanish() ? 'Carta de Isla Brava' : 'A chart of Wild Island') : spanish() ? 'Carta de la costa asturiana' : 'A chart of the Asturian coast';
  try {
    canvas = document.createElement('canvas');
    canvas.className = 'loading-chart';
    canvas.setAttribute('aria-hidden', 'true');
    screen.prepend(canvas);
    const paper = canvas.transferControlToOffscreen();
    worker = new Worker(new URL('./chartWorker.ts', import.meta.url), { type: 'module' });
    const base = new URL(import.meta.env.BASE_URL, document.baseURI).href;
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    // The engraver starts at once, and hands its work straight to the thread that draws.
    engraver = new Worker(new URL('./engraver.ts', import.meta.url), { type: 'module' });
    const { port1, port2 } = new MessageChannel();
    order({ kind: 'draw', chart, url: `${base}maps/chart-${chart}.bin`, spanish: spanish(), to: port1, ...size() }, [port1]);
    worker.onmessage = worker.onerror = tellReady;
    setTimeout(tellReady, 700);
    send({ kind: 'open', canvas: paper, chart, engraver: port2, still, ...size() }, [paper, port2]);
    addEventListener('resize', resized);
  } catch {
    // Without threads that draw there is the plain paper, and the bar on it.
    closeChart();
    tellReady();
  }
}

/** What the page calls done, and how much of the time has gone by then: downloads are quick, the last steps are not. */
const PACE: [number, number][] = [[0, 0], [0.05, 0.06], [0.7, 0.4], [0.82, 0.5], [0.92, 0.72], [0.95, 0.78], [1, 1]];

/** 0-1: how much of the page has loaded. The ship keeps an even speed. */
export function sail(fraction: number): void {
  let i = 1;
  while (i < PACE.length - 1 && fraction > PACE[i][0]) i++;
  const [[a, from], [b, to]] = [PACE[i - 1], PACE[i]];
  send({ kind: 'sail', fraction: from + ((to - from) * (fraction - a)) / (b - a) });
}

/** The ship arrives, and the chart is put away once it has faded. */
export function arrive(): void {
  send({ kind: 'sail', fraction: 1, hurry: true });
  clearTimeout(closing);
  closing = window.setTimeout(closeChart, 1400);
}

function closeChart(): void {
  removeEventListener('resize', resized);
  worker?.terminate();
  engraver?.terminate();
  worker = engraver = null;
  canvas?.remove();
  canvas = null;
}
