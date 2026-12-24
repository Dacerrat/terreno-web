import { formatHour } from '../atmosphere/solarPosition.js';
import { L } from './i18n.js';
import { makeRange, type RangeItem } from './rangeControl.js';
import { applyGale, applyStorm, applyTimeOfDay, applyWeather, type AtmosphereState, CALMEST, WEATHER_NAMES, type WeatherName } from './state.js';

export function getWeatherLabel(w: WeatherName): string {
  switch (w) {
    case 'clear': return L('Clear', 'Despejado');
    case 'fair': return L('Fair', 'Nubes y claros');
    case 'overcast': return L('Overcast', 'Nublado');
    case 'fog': return L('Fog', 'Niebla');
    case 'gale': return L('Gale', 'Temporal');
    case 'storm': return L('Thunderstorm', 'Tormenta');
  }
}

const CLOUD = 'M7 18.5h10a4 4 0 0 0 .6-7.95A5.6 5.6 0 0 0 7 9.7 4.4 4.4 0 0 0 7 18.5z';
const DRAWINGS: Record<WeatherName, string> = {
  clear: '<circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.6M12 18.9v2.6M2.5 12h2.6M18.9 12h2.6M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M18.7 5.3l-1.8 1.8M7.1 16.9l-1.8 1.8"/>',
  fair: '<path d="M8.2 7.4a3.6 3.6 0 0 1 6.6-1.2M10.6 1.6v1.3M4.9 4l.9.9M16.4 4l-.9.9"/><path d="M8 20h8.6a3.5 3.5 0 0 0 .5-6.95A4.9 4.9 0 0 0 8 12.3 3.85 3.85 0 0 0 8 20z"/>',
  overcast: `<path d="${CLOUD}"/>`,
  fog: '<path d="M4 7.5h11M18.5 7.5H20M3 12h4M10.5 12H21M5 16.5h12M8 21h9M7 3.5h9"/>',
  gale: '<path d="M2.5 9h11.8a3 3 0 1 0-2.8-4M2.5 13.5h16a2.9 2.9 0 1 1-2.7 4M2.5 18h7.7a2.2 2.2 0 1 1-2 3"/>',
  storm: '<path d="M7 14.5a4.2 4.2 0 0 1 .3-8.4 5.5 5.5 0 0 1 10.3 1A3.8 3.8 0 0 1 17 14.5"/><path d="m12.8 9.8-3.3 5.4h4.2l-2.8 5.8"/>',
};

/** What sailors and shepherds would call it. */
const seaName = (v: number): string =>
  v < 7 ? L('Calm', 'Calma') : v < 26 ? L('Slight', 'Marejadilla') : v < 48 ? L('Moderate', 'Marejada') : v < 70 ? L('Rough', 'Gruesa') : v < 88 ? L('Very rough', 'Muy gruesa') : L('Violent', 'Temporal');
const rainName = (v: number): string =>
  v < 3 ? L('None', 'Nada') : v < 22 ? L('Drizzle', 'Llovizna') : v < 48 ? L('Rain', 'Lluvia') : v < 72 ? L('Downpour', 'Aguacero') : L('Lightning', 'Con rayos');

/** Weather, hour of the day, sea and rain, always in view. */
export class SkyPanel {
  public readonly el = document.createElement('div');
  private syncs: (() => void)[] = [];

  constructor(private readonly state: AtmosphereState) {
    this.el.id = 'sky-panel';
    this.el.className = 'worn-chassis';
    this.render();
  }

  public get open(): boolean {
    return !this.el.classList.contains('hidden');
  }

  public set open(on: boolean) {
    this.el.classList.toggle('hidden', !on);
  }

  /** Values that have changed elsewhere. */
  public sync(): void {
    if (this.open) for (const s of this.syncs) s();
  }

  /** Builds it again, in the language there is now. */
  public render(): void {
    const { state } = this;
    this.syncs = [];
    const lcd = document.createElement('div');
    lcd.className = 'lcd-cavity sky-lcd';

    const kinds = document.createElement('div');
    kinds.className = 'sky-kinds';
    for (const w of WEATHER_NAMES) {
      const b = this.button(DRAWINGS[w], getWeatherLabel(w), () => state.weather === w, () => applyWeather(state, w));
      kinds.appendChild(b);
    }

    const sea: RangeItem = {
      kind: 'range', label: L('Waves', 'Oleaje'), min: 0, max: 100, step: 5,
      get: () => ((state.gale - CALMEST) / (1 - CALMEST)) * 100,
      set: (v) => {
        state.water.waveHeight = 1;
        applyGale(state, CALMEST + (1 - CALMEST) * (v / 100));
      },
      format: seaName,
    };
    const storm: RangeItem = {
      kind: 'range', label: L('Rain', 'Lluvia'), min: 0, max: 100, step: 5,
      get: () => state.storm * 100,
      set: (v) => applyStorm(state, v / 100),
      format: rainName,
    };
    lcd.append(kinds, this.hours(), this.range(sea), this.range(storm));
    this.el.replaceChildren(lcd);
    this.sync();
  }

  private button(drawing: string, name: string, on: () => boolean, pick: () => void): HTMLButtonElement {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cam-btn';
    b.title = name;
    b.setAttribute('aria-label', name);
    b.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${drawing}</svg>`;
    this.syncs.push(() => {
      b.classList.toggle('active', on());
      b.setAttribute('aria-pressed', String(on()));
    });
    b.addEventListener('click', () => {
      b.blur();
      pick();
      this.sync();
    });
    return b;
  }

  private row(name: string): HTMLElement {
    const row = document.createElement('div');
    row.className = 'sky-row';
    const label = document.createElement('span');
    label.textContent = name;
    row.appendChild(label);
    return row;
  }

  private range(item: RangeItem): HTMLElement {
    const row = this.row(item.label);
    const { el, draw } = makeRange(item);
    this.syncs.push(draw);
    // Another weather may have been left behind.
    el.addEventListener('pointerup', () => this.sync());
    row.appendChild(el);
    return row;
  }

  /** The day from midnight to midnight, in its own colours. A touch sends the sun there; dragging holds on to it. */
  private hours(): HTMLElement {
    const c = this.state.dayCycle;
    const row = this.row('');
    const clock = row.firstElementChild as HTMLElement;
    clock.className = 'sky-clock';
    const bar = document.createElement('div');
    bar.className = 'day-bar';
    bar.title = L('Time of day', 'Hora del día');
    const mark = document.createElement('i');
    bar.appendChild(mark);
    const hourAt = (e: PointerEvent): number => {
      const r = bar.getBoundingClientRect();
      return Math.max(0, Math.min(95, Math.round(((e.clientX - r.left) / r.width) * 96))) / 4;
    };
    let from = 0;
    bar.addEventListener('pointerdown', (e) => {
      bar.setPointerCapture(e.pointerId);
      from = e.clientX;
      c.heading = hourAt(e);
      this.sync();
    });
    bar.addEventListener('pointermove', (e) => {
      if (!bar.hasPointerCapture(e.pointerId) || Math.abs(e.clientX - from) < 4) return;
      from = -1e9;
      c.heading = null;
      c.timeOfDay = hourAt(e);
      applyTimeOfDay(this.state);
      this.sync();
    });
    this.syncs.push(() => {
      clock.textContent = formatHour(c.timeOfDay);
      mark.style.left = `${(c.timeOfDay / 24) * 100}%`;
    });
    const goesBy = this.button('<path d="M7 4.5 19 12 7 19.5z"/>', L('The day goes by on its own', 'El día avanza solo'), () => c.enabled, () => {
      c.enabled = !c.enabled;
    });
    goesBy.classList.add('sky-go');
    row.append(bar, goesBy);
    return row;
  }
}
