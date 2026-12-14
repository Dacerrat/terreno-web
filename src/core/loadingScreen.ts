import { LoadingManager } from 'three';

const el = () => document.getElementById('loading');

/** Updates the full-screen loader (static markup in index.html, so it shows before the JS bundle runs). */
export function setLoading(label: string, fraction?: number): void {
  const labelEl = document.getElementById('loading-label');
  const fill = document.getElementById('loading-fill');
  if (labelEl) labelEl.textContent = label;
  if (fill && fraction !== undefined) {
    const pct = Math.round(Math.min(Math.max(fraction, 0), 1) * 100);
    fill.style.width = `${pct}%`;
    el()?.setAttribute('aria-valuenow', String(pct));
  }
}

export function hideLoading(): void {
  const e = el();
  if (!e) return;
  e.classList.add('done');
  setTimeout(() => e.remove(), 600);
}

/** Lets the browser paint the loader before a long synchronous step. */
export function nextPaint(): Promise<void> {
  return new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
}

/** A LoadingManager that drives the bar between `from` and `to` while assets download. */
export function createAssetLoadingManager(from: number, to: number): LoadingManager {
  const manager = new LoadingManager();
  manager.onProgress = (_url, loaded, total) => {
    setLoading(`Descargando texturas y rocas 3D… ${loaded}/${total}`, from + (to - from) * (loaded / total));
  };
  return manager;
}
