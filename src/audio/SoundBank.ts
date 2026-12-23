import type { SoundName, SoundReply } from './soundWorker.js';

/** The sounds, made on another thread while the scene is already running. Each can be used as soon as it is ready. */
export class SoundBank {
  private readonly kits = new Map<SoundName, AudioBuffer[]>();
  private readonly lastPick = new Map<SoundName, number>();
  private readonly workers: Worker[];

  constructor() {
    const threads = (navigator.hardwareConcurrency || 4) > 6 ? 2 : 1;
    this.workers = Array.from({ length: threads }, (_, i) => {
      const w = new Worker(new URL('./soundWorker.ts', import.meta.url), { type: 'module', name: `${i}/${threads}` });
      w.onmessage = ({ data }: MessageEvent<SoundReply>) => this.keep(data);
      w.onerror = (e) => console.warn('[TerrenoWeb] No se pudieron generar los sonidos:', e.message);
      return w;
    });
  }

  private keep({ name, rate, channels }: SoundReply): void {
    const buffer = new AudioBuffer({ length: channels[0].length, numberOfChannels: channels.length, sampleRate: rate });
    channels.forEach((c, i) => buffer.copyToChannel(c, i));
    const kit = this.kits.get(name);
    if (kit) kit.push(buffer);
    else this.kits.set(name, [buffer]);
  }

  /** One of its kind, not the one that was just heard. */
  public pick(name: SoundName): AudioBuffer | null {
    const kit = this.kits.get(name);
    if (!kit) return null;
    const last = this.lastPick.get(name) ?? -1;
    let i = Math.floor(Math.random() * kit.length);
    if (i === last) i = (i + 1) % kit.length;
    this.lastPick.set(name, i);
    return kit[i];
  }

  /** Always the same one for a number, or null while it is not ready. */
  public get(name: SoundName, i = 0): AudioBuffer | null {
    const kit = this.kits.get(name);
    return kit ? kit[i % kit.length] : null;
  }

  public dispose(): void {
    for (const w of this.workers) w.terminate();
    this.kits.clear();
  }
}
