// Turns the public elevation model of Spain (IGN, PNOA-LiDAR, CC BY 4.0 scne.es) into a TerrenoWeb map.
//   node scripts/build-real-map.mjs <name> <lat> <lon> [eastOffset] [northOffset] [--cache <dir>]
// e.g. node scripts/build-real-map.mjs playa-silencio 43.5672 -6.2962 50 80
// Writes public/maps/<name>.bin: a 5 m grid around the 768 m editable world plus a 25 m grid of the region.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const cacheAt = args.indexOf('--cache');
const cache = cacheAt >= 0 ? args.splice(cacheAt, 2)[1] : null;
const [name, lat, lon, offE = 0, offN = 0] = [args[0], ...args.slice(1).map(Number)];
if (!name || !Number.isFinite(lat) || !Number.isFinite(lon)) {
  console.error('Uso: node scripts/build-real-map.mjs <nombre> <lat> <lon> [desplazamiento este] [norte] [--cache <carpeta>]');
  process.exit(1);
}
const WCS = 'https://servicios.idee.es/wcs-inspire/mdt?service=WCS&version=2.0.1&request=GetCoverage';

/** Geographic (ETRS89) to UTM zone 30N, the grid the service uses for the whole peninsula. */
function utm30(latDeg, lonDeg) {
  const a = 6378137, f = 1 / 298.257222101, k0 = 0.9996, e2 = f * (2 - f), ep = e2 / (1 - e2);
  const p = (latDeg * Math.PI) / 180, l = ((lonDeg + 3) * Math.PI) / 180;
  const N = a / Math.sqrt(1 - e2 * Math.sin(p) ** 2), T = Math.tan(p) ** 2, C = ep * Math.cos(p) ** 2, A = Math.cos(p) * l;
  const M = a * ((1 - e2 / 4 - (3 * e2 ** 2) / 64 - (5 * e2 ** 3) / 256) * p - ((3 * e2) / 8 + (3 * e2 ** 2) / 32 + (45 * e2 ** 3) / 1024) * Math.sin(2 * p) + ((15 * e2 ** 2) / 256 + (45 * e2 ** 3) / 1024) * Math.sin(4 * p) - ((35 * e2 ** 3) / 3072) * Math.sin(6 * p));
  return [
    500000 + k0 * N * (A + ((1 - T + C) * A ** 3) / 6 + ((5 - 18 * T + T * T + 72 * C - 58 * ep) * A ** 5) / 120),
    k0 * (M + N * Math.tan(p) * (A * A / 2 + ((5 - T + 9 * C + 4 * C * C) * A ** 4) / 24 + ((61 - 58 * T + T * T + 600 * C - 330 * ep) * A ** 6) / 720)),
  ];
}

async function coverage(id, cell, w, e, s, n, format, file) {
  const cached = cache && path.join(cache, file);
  if (cached && fs.existsSync(cached)) return fs.readFileSync(cached);
  const url = `${WCS}&coverageId=${id}&format=${format}&subset=x(${w},${e})&subset=y(${s},${n})`;
  console.log(`Descargando ${file} (${(e - w) / 1000} x ${(n - s) / 1000} km, malla de ${cell} m)...`);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`El servicio del IGN respondió ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (cached) { fs.mkdirSync(cache, { recursive: true }); fs.writeFileSync(cached, buf); }
  return buf;
}

/** ASCII grid (the only format of the service that keeps decimals), wrapped in a MIME part. */
function parseAsc(buf) {
  const hd = {}; const v = [];
  for (const line of buf.toString('latin1').split(/\r?\n/)) {
    const p = line.trim().split(/\s+/);
    if (p.length === 2 && /^[a-z_]+$/i.test(p[0])) hd[p[0].toLowerCase()] = Number(p[1]);
    else if (hd.cellsize && p.length === hd.ncols) for (const t of p) v.push(Number(t));
  }
  if (v.length !== hd.ncols * hd.nrows) throw new Error('Malla incompleta');
  return { w: hd.ncols, h: hd.nrows, cell: hd.cellsize, west: hd.xllcorner, north: hd.yllcorner + hd.nrows * hd.cellsize, data: Float32Array.from(v) };
}

/** Uncompressed 16-bit GeoTIFF (whole metres: plenty for hills seen from kilometres away). */
function parseTiff(buf) {
  const ifd = buf.readUInt32LE(4); const tag = {};
  for (let i = 0; i < buf.readUInt16LE(ifd); i++) {
    const o = ifd + 2 + i * 12; const type = buf.readUInt16LE(o + 2), n = buf.readUInt32LE(o + 4);
    const size = { 3: 2, 4: 4, 12: 8 }[type]; if (!size) continue;
    const at = n * size > 4 ? buf.readUInt32LE(o + 8) : o + 8;
    tag[buf.readUInt16LE(o)] = Array.from({ length: n }, (_, k) => (type === 3 ? buf.readUInt16LE(at + k * 2) : type === 4 ? buf.readUInt32LE(at + k * 4) : buf.readDoubleLE(at + k * 8)));
  }
  const w = tag[256][0], h = tag[257][0], rows = tag[278][0]; const data = new Float32Array(w * h);
  if (tag[258][0] !== 16 || tag[259][0] !== 1) throw new Error('GeoTIFF no soportado');
  tag[273].forEach((off, s) => { for (let k = 0; k < tag[279][s] / 2; k++) data[s * rows * w + k] = buf.readInt16LE(off + k * 2); });
  return { w, h, cell: tag[33550][0], west: tag[33922][3], north: tag[33922][4], data };
}

/** Distance in metres from every cell to the nearest cell where `mask` is set (two-pass chamfer), and which cell it is. */
function distanceTo(mask, w, h, cell) {
  const d = new Float32Array(w * h).fill(1e9); const src = new Int32Array(w * h).fill(-1);
  for (let i = 0; i < d.length; i++) if (mask[i]) { d[i] = 0; src[i] = i; }
  const D = cell, X = cell * Math.SQRT2;
  const relax = (i, j, c) => { if (d[j] + c < d[i]) { d[i] = d[j] + c; src[i] = src[j]; } };
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; if (x) relax(i, i - 1, D); if (y) { relax(i, i - w, D); if (x) relax(i, i - w - 1, X); if (x < w - 1) relax(i, i - w + 1, X); } }
    for (let y = h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--) { const i = y * w + x; if (x < w - 1) relax(i, i + 1, D); if (y < h - 1) { relax(i, i + w, D); if (x) relax(i, i + w - 1, X); if (x < w - 1) relax(i, i + w + 1, X); } }
  }
  return { d, src };
}

/**
 * The survey was flown at low tide. Raise the sea by `TIDE` metres: reefs break the surface and the beach gets its
 * usual width. Higher ground is left alone.
 */
const TIDE = 1.25;
const tide = (v) => { const t = Math.min(1, Math.max(0, (v - 2) / 8)); return v - TIDE * (1 - t * t * (3 - 2 * t)); };

/** Replaces the sea (which the survey stores as 0 plus a few captured waves) by an invented seabed. */
function carveSeabed(g) {
  const { w, h, cell, data } = g; const land = new Uint8Array(w * h);
  const seen = new Uint8Array(w * h); const stack = [];
  // Land: connected patches above 0.4 m that rise above 2.2 m somewhere. The rest are waves.
  for (let s = 0; s < data.length; s++) {
    if (seen[s] || data[s] < 0.4) continue;
    const patch = []; let top = 0; stack.push(s); seen[s] = 1;
    while (stack.length) {
      const i = stack.pop(); patch.push(i); if (data[i] > top) top = data[i];
      const x = i % w, y = (i / w) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy; if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const n = ny * w + nx; if (!seen[n] && data[n] >= 0.4) { seen[n] = 1; stack.push(n); }
      }
    }
    if (top > 2.2 && patch.length >= 3) for (const i of patch) land[i] = 1;
  }
  const { d, src } = distanceTo(land, w, h, cell);
  // How cliffy the nearest shore is: beaches shelve gently, cliffs drop into deep water.
  const steep = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!land[i]) continue; let hi = data[i];
    for (let dy = -5; dy <= 5; dy++) for (let dx = -5; dx <= 5; dx++) { const nx = x + dx, ny = y + dy; if (nx >= 0 && ny >= 0 && nx < w && ny < h) hi = Math.max(hi, data[ny * w + nx]); }
    steep[i] = Math.min(1, Math.max(0, (hi - 6) / 30));
  }
  let k = new Float32Array(w * h); for (let i = 0; i < k.length; i++) k[i] = land[i] ? steep[i] : src[i] >= 0 ? steep[src[i]] : 1;
  for (let it = 0; it < 10; it++) { const o = k.slice(); for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; o[i] = (k[i] * 4 + k[i - 1] + k[i + 1] + k[i - w] + k[i + w]) / 8; } k = o; }
  const out = Float32Array.from(data, tide);
  for (let i = 0; i < out.length; i++) if (!land[i]) {
    const m = d[i];
    const beach = -TIDE - 0.036 * m - 0.00008 * m * m;
    const cliff = -TIDE - 0.4 - 4.6 * (1 - Math.exp(-m / 26)) - 0.026 * m;
    out[i] = Math.max(-19, beach + (cliff - beach) * k[i]);
  }
  return { ...g, data: out, land };
}

/** Marks the patches of `land` smaller than `minArea` square metres. */
function islets({ w, h, cell, land }, minArea) {
  const small = new Uint8Array(w * h); const seen = new Uint8Array(w * h);
  for (let s = 0; s < land.length; s++) {
    if (seen[s] || !land[s]) continue;
    const patch = [s]; seen[s] = 1;
    for (let k = 0; k < patch.length; k++) {
      const x = patch[k] % w, y = (patch[k] / w) | 0;
      for (const [nx, ny] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
        const n = ny * w + nx; if (nx >= 0 && ny >= 0 && nx < w && ny < h && land[n] && !seen[n]) { seen[n] = 1; patch.push(n); }
      }
    }
    if (patch.length * cell * cell < minArea) for (const i of patch) small[i] = 1;
  }
  return small;
}

/** 0-1: how much of a low shore is loose beach. Bays collect it; points and islets are swept to bare rock. */
function beachMask({ w, h, cell, land, data }) {
  // Islets as the tide leaves them: many are joined to the shore only by ground that stays under water.
  const dry = Uint8Array.from(data, (v) => (v > 0 ? 1 : 0));
  const fromIslet = distanceTo(islets({ w, h, cell, land: dry }, 20000), w, h, cell).d;
  // Share of land within ~75 m (box blur, three passes).
  let a = Float32Array.from(land); const r = Math.round(42 / cell);
  for (let pass = 0; pass < 3; pass++) for (const [n, m, sx, sy] of [[h, w, 1, w], [w, h, w, 1]]) {
    const o = new Float32Array(a.length);
    for (let j = 0; j < n; j++) { let sum = 0; const at = (i) => a[j * sy + Math.min(m - 1, Math.max(0, i)) * sx]; for (let i = -r; i <= r; i++) sum += at(i); for (let i = 0; i < m; i++) { o[j * sy + i * sx] = sum / (2 * r + 1); sum += at(i + r + 1) - at(i - r); } }
    a = o;
  }
  return Uint8Array.from(a, (v, i) => {
    const t = Math.min(1, Math.max(0, (v - 0.45) / 0.14));
    return Math.round(255 * t * t * (3 - 2 * t) * Math.min(1, Math.max(0, (fromIslet[i] - 8) / 12)));
  });
}

/** Region grid: only real land stays above water. */
function dropSea(g) {
  const { land } = carveSeabed({ ...g, data: g.data });
  return { ...g, data: g.data.map((v, i) => (land[i] ? v : -12)) };
}

const [cE, cN] = utm30(lat, lon).map((v) => Math.round(v / 5) * 5);
const near = carveSeabed(parseAsc(await coverage('Elevacion25830_5', 5, cE - 1000, cE + 1000, cN - 1000, cN + 1000, 'application/asc', 'silencio_5m.asc.mime')));
const beach = beachMask(near);
const far = dropSea(parseTiff(await coverage('Elevacion25830_25', 25, cE - 9500, cE + 8000, cN - 6000, cN + 3500, 'image/tiff', 'costa_25m.tif')));

// World axes: +x east, -z north, origin at the centre of the editable square.
const ox = cE + offE, oy = cN + offN;
const pack = (g, scale) => Int16Array.from(g.data, (v) => Math.round(v * scale));
const place = (g, scale) => ({ w: g.w, h: g.h, cell: g.cell, x0: g.west + g.cell / 2 - ox, z0: oy - (g.north - g.cell / 2), scale });
const header = {
  name, lat, lon, origin: { epsg: 25830, east: ox, north: oy },
  source: 'Modelo Digital del Terreno, PNOA-LiDAR © Instituto Geográfico Nacional de España', license: 'CC BY 4.0 scne.es',
  near: place(near, 0.01), far: place(far, 0.1),
};
const json = Buffer.from(JSON.stringify(header)); const pad = Buffer.alloc((4 - ((8 + json.length) % 4)) % 4, 32);
const head = Buffer.alloc(8); head.write('TRM1', 0); head.writeUInt32LE(json.length + pad.length, 4);
const delta = (a, w) => { const o = new Int16Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] - (i % w ? a[i - 1] : i ? a[i - w] : 0); return Buffer.from(o.buffer); };
const raw = Buffer.concat([head, json, pad, delta(pack(near, 100), near.w), delta(pack(far, 10), far.w), Buffer.from(beach)]);
const dir = path.join(path.dirname(path.dirname(fileURLToPath(import.meta.url))), 'public', 'maps');
fs.mkdirSync(dir, { recursive: true });
const file = path.join(dir, `${name}.bin`); fs.writeFileSync(file, zlib.gzipSync(raw, { level: 9 }));
const hs = near.data.reduce((a, v) => [Math.min(a[0], v), Math.max(a[1], v)], [1e9, -1e9]);
console.log(`${file}: ${(fs.statSync(file).size / 1024).toFixed(0)} KB, alturas ${hs[0].toFixed(1)}..${hs[1].toFixed(1)} m, tierra ${(100 * near.land.reduce((a, v) => a + v, 0) / near.land.length).toFixed(0)} %`);
