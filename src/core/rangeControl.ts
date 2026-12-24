export interface RangeItem {
  kind: 'range';
  label: string;
  get: () => number;
  set: (v: number) => void;
  min: number;
  max: number;
  step: number;
  unit?: string;
  decimals?: number;
  format?: (v: number) => string;
  onCommit?: () => void;
}

/** Arrows, bar and value of something that goes from least to most. */
export function makeRange(item: RangeItem): { el: HTMLElement; draw: () => void } {
  const wrap = document.createElement('div');
  wrap.className = 'seg-wrap';

  const btnPrev = document.createElement('button');
  btnPrev.type = 'button';
  btnPrev.className = 'seg-arrow';
  btnPrev.textContent = '◀';

  const bar = document.createElement('div');
  bar.className = 'seg-bar';

  const btnNext = document.createElement('button');
  btnNext.type = 'button';
  btnNext.className = 'seg-arrow';
  btnNext.textContent = '▶';

  const valSpan = document.createElement('span');
  valSpan.className = 'seg-val';

  const cells: HTMLSpanElement[] = [];
  for (let i = 0; i < 8; i++) {
    const c = document.createElement('span');
    c.className = 'seg-cell';
    bar.appendChild(c);
    cells.push(c);
  }

  const draw = (): void => {
    const cur = item.get();
    const pct = Math.max(0, Math.min(1, (cur - item.min) / Math.max(item.max - item.min, 1e-6)));
    const lit = Math.round(pct * 8);
    for (let i = 0; i < 8; i++) cells[i].classList.toggle('on', i < lit);
    const dec = item.decimals ?? 0;
    valSpan.textContent = item.format?.(cur) ?? (dec > 0 ? cur.toFixed(dec) : String(Math.round(cur))) + (item.unit ?? '');
  };
  draw();

  const snapVal = (raw: number): number => {
    const clamped = Math.max(item.min, Math.min(item.max, raw));
    return Math.round(clamped / item.step) * item.step;
  };

  for (const [btn, way] of [[btnPrev, -1], [btnNext, 1]] as const) {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      item.set(snapVal(item.get() + way * item.step));
      item.onCommit?.();
      draw();
      btn.blur();
    });
  }

  const setFromPointer = (ev: PointerEvent): void => {
    const rect = bar.getBoundingClientRect();
    const p = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    item.set(snapVal(item.min + p * (item.max - item.min)));
    draw();
  };
  bar.addEventListener('pointerdown', (ev) => {
    ev.stopPropagation();
    // A finger may be about to scroll the list: it counts once it goes sideways, or when it is lifted.
    let sure = ev.pointerType !== 'touch';
    const startX = ev.clientX;
    if (sure) setFromPointer(ev);
    const onMove = (m: PointerEvent): void => {
      if (m.pointerId !== ev.pointerId) return;
      sure ||= Math.abs(m.clientX - startX) > 5;
      if (sure) setFromPointer(m);
    };
    const done = (m: PointerEvent): void => {
      if (m.pointerId !== ev.pointerId) return;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', done);
      window.removeEventListener('pointercancel', done);
      if (m.type === 'pointerup' && !sure) setFromPointer(m);
      if (m.type === 'pointerup' || sure) item.onCommit?.();
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', done);
    window.addEventListener('pointercancel', done);
  });

  wrap.append(btnPrev, bar, btnNext, valSpan);
  return { el: wrap, draw };
}
