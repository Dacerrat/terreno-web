import { L } from './i18n.js';
import { makeRange, type RangeItem } from './rangeControl.js';
import { type AtmosphereState, type BrushTool, type FormationKind, LANDFORM_SIZES, type PlantKind } from './state.js';
import type { ShapingBrush } from '../sculpt/brushes.js';
import type { Landform, LandformKind } from '../sculpt/landforms.js';

export interface ToolStripDeps {
  state: AtmosphereState;
  /** The brush in hand, or its size, is another one. */
  onBrushChange: () => void;
  onLiveArch: () => void;
  onLiveSpire: () => void;
  /** The last landform, which can still be changed. */
  landform: {
    inHand: () => boolean;
    working: () => boolean;
    change: (values: Partial<Landform>) => void;
  };
}

interface Option {
  label: string;
  title?: string;
  on: () => boolean;
  pick: () => void;
}

interface Page {
  options: Option[];
  ranges: RangeItem[];
  /** What to do with it, in a few words. */
  hint: string;
}

/**
 * What the tool in hand offers, always in view over the toolbar: its kinds, and the numbers that count for it. The last
 * landform laid follows the sliders for as long as nothing else is done.
 */
export class ToolStrip {
  public readonly el = document.createElement('div');
  private readonly options = document.createElement('div');
  private readonly ranges = document.createElement('div');
  private readonly hint = document.createElement('div');
  private syncs: (() => void)[] = [];
  private readonly d: ToolStripDeps;

  constructor(d: ToolStripDeps) {
    this.d = d;
    this.el.id = 'tool-strip';
    this.el.className = 'worn-chassis';
    this.options.className = 'strip-options';
    this.ranges.className = 'strip-ranges';
    this.hint.className = 'strip-hint';
    this.el.append(this.hint, this.options, this.ranges);
  }

  /** Values that have changed elsewhere, or a landform that is in hand now, or no longer. */
  public sync(): void {
    for (const s of this.syncs) s();
  }

  public show(on: boolean): void {
    this.el.classList.toggle('hidden', !on);
  }

  /** Builds it again: for another tool, another kind or another language. */
  public render(): void {
    const { options, ranges, hint } = this.page(this.d.state.terrain.tool);
    this.syncs = [];
    this.hint.textContent = hint;
    this.options.replaceChildren();
    this.ranges.replaceChildren();
    this.options.classList.toggle('empty', options.length === 0);
    for (const o of options) this.options.appendChild(this.button(o));
    for (const r of ranges) {
      const box = document.createElement('label');
      box.className = 'strip-range';
      const name = document.createElement('span');
      name.textContent = r.label;
      const { el, draw } = makeRange(r);
      this.syncs.push(draw);
      box.append(name, el);
      this.ranges.appendChild(box);
    }
    if (this.d.state.terrain.tool === 'landform') this.addDice();
    this.sync();
  }

  private button(o: Option): HTMLButtonElement {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cam-btn sub-btn';
    b.textContent = o.label;
    if (o.title) b.title = o.title;
    const sync = (): void => {
      b.classList.toggle('active', o.on());
      b.setAttribute('aria-pressed', String(o.on()));
    };
    this.syncs.push(sync);
    b.addEventListener('click', () => {
      b.blur();
      o.pick();
      this.render();
      this.d.onBrushChange();
    });
    return b;
  }

  /** Another landform of the same kind in the place of the last one. */
  private addDice(): void {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'cam-btn sub-btn strip-dice';
    b.addEventListener('click', () => {
      b.blur();
      this.d.landform.change({ seed: 1 + Math.floor(Math.random() * 900) });
    });
    this.syncs.push(() => {
      const { inHand, working } = this.d.landform;
      b.disabled = !inHand();
      b.textContent = working() ? L('Shaping…', 'Formando…') : L('↻ Another one', '↻ Otra versión');
      b.title = L('Draws the last one again in another way. The sliders change it too.', 'Vuelve a hacer la última de otra manera. Los deslizadores también la cambian.');
    });
    this.ranges.appendChild(b);
  }

  private page(tool: BrushTool): Page {
    const { state, onBrushChange, onLiveArch, onLiveSpire, landform } = this.d;
    const t = state.terrain;
    const size: RangeItem = {
      kind: 'range', label: L('Size', 'Tamaño'), min: 6, max: 140, step: 2, unit: ' m',
      get: () => t.radius,
      set: (v) => {
        t.radius = v;
        onBrushChange();
      },
    };
    const strength: RangeItem = {
      kind: 'range', label: L('Strength', 'Fuerza'), min: 0.1, max: 2, step: 0.05, decimals: 2,
      get: () => t.strength,
      set: (v) => {
        t.strength = v;
      },
    };
    const invert = (label: string, title: string): Option => ({
      label,
      title,
      on: () => t.brushInvert,
      pick: () => {
        t.brushInvert = !t.brushInvert;
      },
    });
    switch (tool) {
      case 'strata':
        return { options: [], ranges: [size, strength], hint: L('Hold to raise the ground · Shift digs', 'Mantén pulsado para alzar · Shift excava') };
      case 'carve':
        return { options: [], ranges: [size, strength], hint: L('Hold to dig · Shift raises', 'Mantén pulsado para excavar · Shift alza') };
      case 'smooth':
        return { options: [], ranges: [size, strength], hint: L('Hold to smooth · Shift flattens', 'Mantén pulsado para suavizar · Shift aplana') };
      case 'flatten':
        return {
          options: [invert(L('Beach level', 'A nivel de playa'), L('Same as holding Shift', 'Lo mismo que mantener Shift'))],
          ranges: [size, strength],
          hint: L('Levels the ground to the height where you press', 'Iguala el suelo a la altura donde pulsas'),
        };
      case 'overhang':
        return {
          options: ([['push', L('Overhang', 'Saliente')], ['carve', L('Cave', 'Cueva')]] as const).map(([mode, label]) => ({
            label,
            on: () => t.overhangMode === mode,
            pick: () => {
              t.overhangMode = mode;
            },
          })),
          ranges: [size, strength],
          hint: L('Works on walls: pushes the rock out, or carves into it', 'Trabaja sobre paredes: saca la roca o la socava'),
        };
      case 'formation': {
        const kinds: [FormationKind, string][] = [
          ['arch', L('Arch', 'Arco')], ['spire', L('Sea stack', 'Farallón')], ['blowhole', L('Blowhole', 'Bufón')],
          ['islet', L('Islet', 'Islote')], ['grotto', L('Sea cave', 'Gruta')],
        ];
        const range = (label: string, min: number, max: number, step: number, get: () => number, set: (v: number) => void, unit = '', decimals = 0): RangeItem =>
          ({ kind: 'range', label, min, max, step, unit, decimals, get, set });
        const numbers: Partial<Record<FormationKind, RangeItem[]>> = {
          arch: [
            range(L('Height', 'Altura'), 4, 46, 1, () => t.archHeight, (v) => { t.archHeight = v; onLiveArch(); }, ' m'),
            range(L('Thickness', 'Grosor'), 0.55, 2.1, 0.05, () => t.archThickness, (v) => { t.archThickness = v; onLiveArch(); }, '', 2),
            range(L('Opening', 'Abertura'), 0.45, 1.55, 0.05, () => t.archTunnelScale, (v) => { t.archTunnelScale = v; onLiveArch(); }, '', 2),
          ],
          spire: [
            range(L('Height', 'Altura'), 8, 64, 2, () => t.spireHeight, (v) => { t.spireHeight = v; onLiveSpire(); }, ' m'),
            range(L('Width', 'Ancho'), 4, 24, 0.5, () => t.spireWidth, (v) => { t.spireWidth = v; onLiveSpire(); }, ' m', 1),
            range(L('Tilt', 'Inclinación'), -35, 35, 1, () => t.spireTiltDeg, (v) => { t.spireTiltDeg = v; onLiveSpire(); }, '°'),
          ],
        };
        return {
          options: kinds.map(([kind, label]) => ({
            label,
            on: () => t.formationKind === kind,
            pick: () => {
              t.formationKind = kind;
            },
          })),
          ranges: numbers[t.formationKind] ?? [size],
          hint: t.formationKind === 'arch' ? L('Click where it starts and where it ends', 'Clic donde empieza y clic donde acaba') : L('Click where you want it', 'Clic donde lo quieras'),
        };
      }
      case 'shape': {
        const kinds: [ShapingBrush, string, string][] = [
          ['erosion', L('Erosion', 'Erosión'), L('Rain carves gullies · Shift fills them', 'La lluvia abre barrancos · Shift los rellena')],
          ['terraces', L('Terraces', 'Bancales'), L('Steps that follow the hill · Shift dissolves them', 'Escalones que siguen la ladera · Shift los deshace')],
          ['crags', L('Crags', 'Riscos'), L('Breaks the ground into ridges · Shift wears them down', 'Quiebra el suelo en crestas · Shift las gasta')],
          ['drag', L('Drag', 'Arrastrar'), L('Takes the ground along with the pointer', 'Se lleva el suelo con el puntero')],
        ];
        const step: RangeItem = {
          kind: 'range', label: L('Step', 'Escalón'), min: 2, max: 14, step: 1, unit: ' m',
          get: () => t.terraceStep,
          set: (v) => {
            t.terraceStep = v;
          },
        };
        return {
          options: [
            ...kinds.map(([kind, label]) => ({
              label,
              on: () => t.shapingBrush === kind,
              pick: () => {
                t.shapingBrush = kind;
              },
            })),
            ...(t.shapingBrush === 'drag' ? [] : [invert(L('Undo it', 'Al revés'), L('Same as holding Shift', 'Lo mismo que mantener Shift'))]),
          ],
          ranges: t.shapingBrush === 'terraces' ? [size, strength, step] : [size, strength],
          hint: kinds.find(([k]) => k === t.shapingBrush)![2],
        };
      }
      case 'landform': {
        const kinds: [LandformKind, string, string][] = [
          ['range', L('Range', 'Cordillera'), L('Drag a line: mountains rise along it', 'Arrastra una línea: nacen montañas a lo largo')],
          ['mountain', L('Mountain', 'Montaña'), L('Click where its top should be', 'Clic donde quieras la cumbre')],
          ['headland', L('Headland', 'Cabo'), L('Drag from the land out to sea', 'Arrastra desde tierra mar adentro')],
          ['island', L('Island', 'Isla'), L('Click on the sea', 'Clic en el mar')],
          ['cove', L('Cove', 'Cala'), L('Click on the coast: it opens towards the sea', 'Clic en la costa: se abre hacia el mar')],
          ['valley', L('Valley', 'Valle'), L('Drag from the heights down to the sea', 'Arrastra desde lo alto hasta el mar')],
        ];
        const number = (label: string, min: number, max: number, step: number, unit: string, get: () => number, set: (v: number) => void, format?: (v: number) => string): RangeItem => ({
          kind: 'range', label, min, max, step, unit, format, get,
          set: (v) => {
            set(v);
            onBrushChange();
            if (landform.inHand()) landform.change({ size: t.formSize, height: t.formHeight, rough: t.formRough });
          },
        });
        return {
          options: kinds.map(([kind, label]) => ({
            label,
            on: () => t.landform === kind,
            pick: () => {
              t.landform = kind;
              const own = LANDFORM_SIZES[kind];
              [t.formSize, t.formHeight, t.formRough] = [own.size, own.height, own.rough];
            },
          })),
          ranges: [
            number(L('Width', 'Anchura'), 25, 240, 5, ' m', () => t.formSize, (v) => { t.formSize = v; }),
            ...(t.landform === 'cove' ? [] : [number(t.landform === 'valley' ? L('Depth', 'Hondura') : L('Height', 'Altura'), 8, 190, 2, ' m', () => t.formHeight, (v) => { t.formHeight = v; })]),
            number(L('Rugged', 'Aspereza'), 0, 1, 0.05, '', () => t.formRough, (v) => { t.formRough = v; }, (v) => `${Math.round(v * 100)}%`),
          ],
          hint: kinds.find(([k]) => k === t.landform)![2],
        };
      }
      case 'water':
        return {
          options: [],
          ranges: [{
            kind: 'range', label: L('Width', 'Caudal'), min: 1.5, max: 10, step: 0.5, decimals: 1, unit: ' m',
            get: () => t.streamWidth,
            set: (v) => {
              t.streamWidth = v;
            },
          }],
          hint: L('Click where the water springs: it finds its way to the sea · Click on a stream to dry it up', 'Clic donde nace el agua: busca sola su camino al mar · Clic sobre un arroyo para secarlo'),
        };
      case 'plants': {
        const kinds: [PlantKind, string][] = [
          ['flowers', L('Flowers', 'Flores')], ['meadow', L('Meadow', 'Prado')], ['heath', L('Heather and gorse', 'Brezo y tojo')],
          ['fern', L('Ferns', 'Helechos')], ['bare', L('Bare ground', 'Sin plantas')], ['natural', L('As it was', 'Como estaba')],
        ];
        return {
          options: kinds.map(([kind, label]) => ({
            label,
            on: () => t.plant === kind,
            pick: () => {
              t.plant = kind;
            },
          })),
          ranges: [size, strength],
          hint: L('Hold to plant', 'Mantén pulsado para plantar'),
        };
      }
      default:
        return { options: [], ranges: [size], hint: '' };
    }
  }
}
