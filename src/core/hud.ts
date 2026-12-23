import { Vector2 } from 'three';
import type { WebGPURenderer } from 'three/webgpu';
import { L, onLangChange } from './i18n.js';
import { hideLoading } from './loadingScreen.js';

interface AdapterInfoLike {
  description?: string;
  vendor?: string;
  architecture?: string;
  device?: string;
}

function formatGpuLabel(adapter: GPUAdapter): string {
  const info = (adapter as GPUAdapter & { info?: AdapterInfoLike }).info;
  if (!info) return 'GPU WebGPU';

  const raw =
    (info.description && info.description.trim()) ||
    [info.vendor, info.architecture].filter(Boolean).join(' ').trim() ||
    'GPU WebGPU';

  // Trim verbose ANGLE / Direct3D wrapper strings if present
  const cleaned = raw
    .replace(/^ANGLE\s*\(/i, '')
    .replace(/\)$/i, '')
    .replace(/\s+Direct3D11.*$/i, '')
    .replace(/\s+vs_\d+_\d+.*$/i, '')
    .trim();

  return cleaned.length > 34 ? `${cleaned.slice(0, 33)}…` : cleaned;
}

export function showError(message: string): void {
  const dot = document.getElementById('gpu-dot');
  const status = document.getElementById('gpu-status');
  const overlay = document.getElementById('error-overlay');
  const msgEl = document.getElementById('error-message');

  if (dot) {
    dot.classList.remove('ready');
    dot.classList.add('error');
  }
  if (status) {
    status.textContent = L('WebGPU unavailable', 'WebGPU no disponible');
  }
  if (msgEl) {
    msgEl.textContent = message;
  }
  if (overlay) {
    overlay.classList.remove('hidden');
  }
  hideLoading();
  // Show what the app looks like instead (muted autoplay is allowed by browsers).
  const video = document.getElementById('fallback-video') as HTMLVideoElement | null;
  void video?.play().catch(() => undefined);
}

export function setGpuStatus(text: string, ready = false): void {
  const status = document.getElementById('gpu-status');
  if (status) status.textContent = text;
  if (ready) document.getElementById('gpu-dot')?.classList.add('ready');
}

export function hideOverlaysForBenchmark(): void {
  for (const id of ['hud', 'top-right-controls', 'tool-hotbar', 'controls-hint', 'loading']) {
    const el = document.getElementById(id);
    if (el) el.style.display = 'none';
  }
}

/** Top-left HUD: GPU / resolution / CPU / RAM line and the smoothed FPS + frame-time counters. */
export class Hud {
  private readonly hwEl = document.getElementById('hud-hw');
  private readonly fpsEl = document.getElementById('fps-value');
  private readonly msEl = document.getElementById('ms-value');
  private readonly drawingSize = new Vector2();
  private readonly gpuLabel: string;
  private readonly cpuCount: number | null;
  private readonly ramLabel: string | null;
  private lastUpdate = 0;

  constructor(
    adapter: GPUAdapter,
    private readonly renderer: WebGPURenderer,
  ) {
    this.gpuLabel = formatGpuLabel(adapter);
    this.cpuCount = navigator.hardwareConcurrency || null;
    const deviceMem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
    this.ramLabel = typeof deviceMem === 'number' ? `≥${deviceMem} GB RAM` : null;
    onLangChange(() => {
      this.updateHardware();
      const dot = document.getElementById('gpu-dot');
      if (dot?.classList.contains('ready')) {
        setGpuStatus(L('WebGPU Active', 'WebGPU Activo'), true);
      }
    });
  }

  updateHardware(): void {
    if (!this.hwEl) return;
    this.renderer.getDrawingBufferSize(this.drawingSize);
    const resLabel = `${Math.round(this.drawingSize.x)}×${Math.round(this.drawingSize.y)}`;
    const cpuThreads = this.cpuCount ? `${this.cpuCount} ${L('threads', 'hilos')}` : null;
    const parts = [this.gpuLabel, resLabel, cpuThreads, this.ramLabel].filter(Boolean);
    this.hwEl.textContent = parts.join(' · ');
  }

  /** Throttled to 4 Hz. */
  updateTiming(now: number, smoothedMs: number): void {
    if (now - this.lastUpdate <= 250) return;
    this.lastUpdate = now;
    const fps = Math.round(1000 / Math.max(smoothedMs, 0.1));
    if (this.fpsEl) this.fpsEl.textContent = `${fps} FPS`;
    if (this.msEl) this.msEl.textContent = `${smoothedMs.toFixed(1)} ms`;
  }
}
