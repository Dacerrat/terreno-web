import { LoadingManager } from 'three';
import { arrive, openChart, sail } from '../chart/chart.js';
import { L } from './i18n.js';

const el = () => document.getElementById('loading');

/** Updates the full-screen loader (static markup in index.html, so it shows before the JS bundle runs). */
export function setLoading(label: string, fraction?: number): void {
  const labelEl = document.getElementById('loading-label');
  const fill = document.getElementById('loading-fill');
  if (labelEl) labelEl.textContent = label;
  if (fill && fraction !== undefined) {
    const pct = Math.round(Math.min(Math.max(fraction, 0), 1) * 100);
    fill.style.transform = `translateX(${pct - 101}%)`;
    el()?.setAttribute('aria-valuenow', String(pct));
    sail(fraction);
  }
}

export function hideLoading(): void {
  const e = el();
  if (!e || e.classList.contains('done')) return;
  e.classList.add('done');
  arrive();
}

/** Brings the loader back for a long step after start-up: opening `map`. */
export function showLoading(label: string, map: string): void {
  openChart(map);
  el()?.classList.remove('done');
  setLoading(label, 0);
}

/** Lets the browser paint the loader before a long synchronous step. */
export function nextPaint(): Promise<void> {
  return new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
}

/** Progress callback for long work done in slices: moves the bar between `from` and `to` and lets it paint. */
export function loadingSteps(label: string, from: number, to: number): (fraction: number) => Promise<void> {
  return (f) => {
    setLoading(label, from + (to - from) * f);
    return nextPaint();
  };
}

/** A LoadingManager that drives the bar between `from` and `to` while assets download. */
export function createAssetLoadingManager(from: number, to: number): LoadingManager {
  const manager = new LoadingManager();
  manager.onProgress = (_url, loaded, total) => {
    setLoading(`${L('Downloading textures and 3D rocks…', 'Descargando texturas y rocas 3D…')} ${loaded}/${total}`, from + (to - from) * (loaded / total));
  };
  return manager;
}
