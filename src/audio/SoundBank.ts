import { LIGHT } from '../core/device.js';

/** Files of public/sounds, cut out of field recordings by scripts/build-sounds.py. */
export type SoundName =
  | 'roar' | 'surf' | 'wash' | 'breakerSmall' | 'breakerMedium' | 'breakerBig' | 'sandUp' | 'stonesUp' | 'stonesBack' | 'lap'
  | 'blowSmall' | 'blowBig' | 'caveSea' | 'air' | 'ears' | 'whistle' | 'grass' | 'leaves' | 'gullCall' | 'gullLong' | 'gullMew'
  | 'cricket' | 'drip' | 'grinding' | 'rainSoft' | 'rainMid' | 'rainHard' | 'thunderNear' | 'thunderMid' | 'thunderFar'
  | 'caveEcho' | 'bayEcho';

/** One of the several recordings of a thing. */
export interface Take {
  buffer: AudioBuffer;
  /** Where in the buffer it is, seconds. */
  at: number;
  for: number;
  /** Brings its loudest half second (or the whole of a loop) to a loudness of 1, so that the mix can speak in decibels. */
  gain: number;
  /** Seconds from its start to its strongest moment: that of a breaker, when the crest comes down. */
  lead: number;
}

/** `at` and `for` in samples at this rate. */
const RATE = 48000;
type Index = Record<SoundName, { loop: boolean; takes: { at: number; for: number; gain: number; lead?: number }[] }>;

/** In the order in which they are missed. */
const ALWAYS: SoundName[] = [
  'roar', 'air', 'breakerSmall', 'breakerMedium', 'wash', 'stonesBack', 'stonesUp', 'lap', 'grass', 'ears', 'surf', 'blowSmall', 'sandUp',
  'leaves', 'gullCall', 'gullLong', 'breakerBig', 'blowBig', 'bayEcho', 'gullMew', 'cricket', 'whistle', 'caveEcho', 'caveSea', 'drip', 'grinding',
];
const STORM: SoundName[] = ['rainSoft', 'thunderFar', 'rainMid', 'thunderMid', 'rainHard', 'thunderNear'];
const AT_ONCE = 3;

/** Fetches the recordings while the scene is already running. Each can be used as soon as it is there. */
export class SoundBank {
  private readonly kits = new Map<SoundName, Take[]>();
  private readonly lastPick = new Map<SoundName, number>();
  private readonly folder = `${import.meta.env.BASE_URL}sounds/`;
  private readonly index: Promise<Index | null>;
  private readonly asked = new Set<SoundName>();
  private queue: SoundName[] = [];
  private busy = 0;

  constructor() {
    this.index = this.fetched('index.json')
      .then((r) => r.json() as Promise<Index>)
      .catch((e: unknown) => {
        console.warn('[TerrenoWeb] No se pudieron cargar los sonidos:', e);
        return null;
      });
    this.want(ALWAYS);
  }

  /** Rain and thunder are only fetched when there are some. */
  public wantStorm(): void {
    this.want(STORM);
  }

  private want(names: SoundName[]): void {
    const news = names.filter((n) => !this.asked.has(n));
    if (news.length === 0) return;
    for (const n of news) this.asked.add(n);
    this.queue = [...news, ...this.queue];
    while (this.busy < AT_ONCE && this.queue.length > 0) void this.next();
  }

  /** A second and a third try, in case the connection fails for a moment. */
  private async fetched(file: string, tries = 3): Promise<Response> {
    try {
      const r = await fetch(this.folder + file);
      if (!r.ok) throw new Error(`${file}: ${r.status}`);
      return r;
    } catch (e) {
      if (tries <= 1) throw e;
      await new Promise((go) => window.setTimeout(go, 1500));
      return this.fetched(file, tries - 1);
    }
  }

  private async next(): Promise<void> {
    this.busy++;
    for (let name = this.queue.shift(); name; name = this.queue.shift()) {
      const index = await this.index;
      if (!index) break;
      try {
        const file = await this.fetched(`${name}.ogg`);
        // Needs no permission to play, so the sounds are ready by the time the page is first clicked.
        const buffer = await new OfflineAudioContext(1, 1, LIGHT ? 32000 : RATE).decodeAudioData(await file.arrayBuffer());
        this.kits.set(name, index[name].takes.map((t) => ({ buffer, at: t.at / RATE, for: t.for / RATE, gain: t.gain, lead: t.lead ?? 0 })));
      } catch (e) {
        console.warn(`[TerrenoWeb] Falta el sonido ${name}:`, e);
      }
    }
    this.busy--;
  }

  /** One of its kind, not the one that was just heard. */
  public pick(name: SoundName): Take | null {
    const kit = this.kits.get(name);
    if (!kit) return null;
    const last = this.lastPick.get(name) ?? -1;
    let i = Math.floor(Math.random() * kit.length);
    if (i === last) i = (i + 1) % kit.length;
    this.lastPick.set(name, i);
    return kit[i];
  }

  /** Always the same one for a number, or null while it is not there. */
  public get(name: SoundName, i = 0): Take | null {
    const kit = this.kits.get(name);
    return kit ? kit[i % kit.length] : null;
  }

  /** Kinds that can be heard now (for measuring). */
  public get ready(): number {
    return this.kits.size;
  }
}
