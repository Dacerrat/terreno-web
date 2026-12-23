export type Lang = 'en' | 'es';

const STORAGE_KEY = 'terrenoweb.lang';

function loadInitialLang(): Lang {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'en' || saved === 'es') return saved;
  } catch {
    // Ignore storage access errors
  }
  return 'en';
}

let currentLang: Lang = loadInitialLang();
const listeners = new Set<(lang: Lang) => void>();

export function getLang(): Lang {
  return currentLang;
}

export function setLang(lang: Lang): void {
  if (lang === currentLang) return;
  currentLang = lang;
  try {
    window.localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // Ignore storage access errors
  }
  for (const cb of listeners) cb(lang);
}

export function onLangChange(cb: (lang: Lang) => void): () => void {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

/** Pick localized string based on active language (English default). */
export function L(en: string, es: string): string {
  return currentLang === 'en' ? en : es;
}

/** What fingers do with `tool` in hand; null while they only look around. */
export function getTouchHint(cameraMode: 'wasd' | 'orbit', tool: string | null, formation: string): string {
  if (!tool) {
    return cameraMode === 'wasd'
      ? L('Drag to look · Left stick to move · Pinch to go forward', 'Arrastra para mirar · Palanca para moverte · Pellizca para avanzar')
      : L('Drag to orbit · Pinch to zoom', 'Arrastra para orbitar · Pellizca para acercarte');
  }
  if (tool === 'formation') {
    return formation === 'arch'
      ? L('Tap where the arch starts, then where it ends', 'Toca donde empieza el arco y luego donde acaba')
      : L('Tap where you want it', 'Toca donde lo quieras');
  }
  return L('One finger sculpts · Two fingers look and move', 'Un dedo esculpe · Dos dedos miran y avanzan');
}

export function getControlsHint(cameraMode: 'wasd' | 'orbit'): string {
  if (cameraMode === 'wasd') {
    return L(
      'WASD + Q/E: Move camera · Right-click: Look · Left-click: Sculpt / Formations · Shift: Invert / Beach level',
      'WASD + Q/E: Mover cámara · Clic der: Mirar · Clic izq: Esculpir / Formaciones · Shift: Invertir / Nivel playa',
    );
  }
  return L(
    'Left-click: Sculpt / Formations · Shift: Invert · Right-click: Orbit · Wheel: Zoom',
    'Clic izq: Esculpir / Formaciones · Shift: Invertir · Clic der: Orbitar · Rueda: Zoom',
  );
}
