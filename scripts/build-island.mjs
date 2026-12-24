// Builds Wild Island, the invented map: node scripts/build-island.mjs
// Its relief is described in scripts/island.ts and shaped by the engine of the landform tools. Writes
// public/maps/isla-brava.bin, in the format of src/sdf/realMap.ts.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const vite = await createServer({ root, configFile: false, appType: 'custom', logLevel: 'error', server: { middlewareMode: true, hmr: false, ws: false } });
const { makeIsland, makeFar, beaches, EXTRAS } = await vite.ssrLoadModule('/scripts/island.ts');
await vite.close();

// On the points of the editable square, and some way past its edges.
const near = makeIsland(598, 768 / 511).ground;
const far = makeFar();
const beach = beaches(near);

const place = ({ w, h, cell, x0, z0 }, scale) => ({ w, h, cell, x0, z0, scale });
const header = { name: 'isla-brava', extras: EXTRAS, near: place(near, 0.01), far: place(far, 0.1) };
const json = Buffer.from(JSON.stringify(header));
const pad = Buffer.alloc((4 - ((8 + json.length) % 4)) % 4, 32);
const head = Buffer.alloc(8);
head.write('TRM1', 0);
head.writeUInt32LE(json.length + pad.length, 4);
const delta = (g, scale) => {
  const v = Int16Array.from(g.y, (y) => Math.round(y * scale));
  return Buffer.from(Int16Array.from(v, (y, i) => y - (i % g.w ? v[i - 1] : i ? v[i - g.w] : 0)).buffer);
};
const file = path.join(root, 'public', 'maps', 'isla-brava.bin');
fs.writeFileSync(file, zlib.gzipSync(Buffer.concat([head, json, pad, delta(near, 100), delta(far, 10), Buffer.from(beach)]), { level: 9 }));
const top = near.y.reduce((a, v) => Math.max(a, v), -99);
console.log(`${path.relative(root, file)}: ${(fs.statSync(file).size / 1024).toFixed(0)} KB, ${top.toFixed(0)} m de alto, ${((near.y.filter((v) => v > 0).length * near.cell ** 2) / 1e4).toFixed(1)} ha`);
