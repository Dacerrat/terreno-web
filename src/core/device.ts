/**
 * What kind of machine this is. Phones and tablets have fingers instead of a mouse, and a graphics chip that is ten
 * times smaller: they get the light version of everything that costs, chosen once, before anything is made.
 */
export type Quality = 'auto' | 'full' | 'light';

const KEY = 'terrenoweb.quality';
/** Worker threads load this file too, and have no window. */
const page = typeof window === 'undefined' ? null : window;

/** The main way of pointing is a finger. */
export const isHandheld = !!page && page.matchMedia('(pointer: coarse)').matches && navigator.maxTouchPoints > 0;

export function getQuality(): Quality {
  try {
    const saved = window.localStorage.getItem(KEY);
    if (saved === 'full' || saved === 'light') return saved;
  } catch {
    // No storage: as if nothing had been chosen.
  }
  return 'auto';
}

/** Takes effect the next time the page is loaded. */
export function setQuality(quality: Quality): void {
  try {
    window.localStorage.setItem(KEY, quality);
  } catch {
    // Without storage it cannot be remembered.
  }
}

function light(): boolean {
  if (!page) return false;
  // ?quality=light|full, for trying either on any machine.
  const asked = new URLSearchParams(page.location.search).get('quality') ?? getQuality();
  return asked === 'light' || (asked !== 'full' && isHandheld);
}

export const LIGHT = light();

/** How far off fine detail is drawn, against a computer. */
export const DETAIL = LIGHT ? 0.5 : 1;
