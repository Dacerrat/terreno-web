/**
 * node scripts/build-charts.mjs: the sea charts of the loading screen, out of the maps in public/maps.
 * Each is a square of heights, one byte for each point: gzip( u8[N * N] ), row by row from the north-west.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync, gzipSync } from 'node:zlib';

const N = 180;
const HALF = 900; // metres from the middle to each side, as in src/chart/chartWorker.ts
const SEA = 60; // what the level of the sea is written as

for (const id of ['isla-brava', 'playa-silencio']) {
  const buf = gunzipSync(readFileSync(new URL(`../public/maps/${id}.bin`, import.meta.url)));
  const jsonBytes = buf.readUInt32LE(4);
  const { near } = JSON.parse(buf.toString('utf8', 8, 8 + jsonBytes));
  const heights = new Float32Array(near.w * near.h);
  let at = 8 + jsonBytes;
  const whole = new Int32Array(heights.length);
  for (let i = 0; i < heights.length; i++, at += 2) {
    whole[i] = buf.readInt16LE(at) + (i % near.w ? whole[i - 1] : i ? whole[i - near.w] : 0);
    heights[i] = whole[i] * near.scale;
  }
  const height = (x, z) => {
    const u = Math.min(near.w - 1.001, Math.max(0, (x - near.x0) / near.cell));
    const v = Math.min(near.h - 1.001, Math.max(0, (z - near.z0) / near.cell));
    const [i, j] = [Math.floor(u), Math.floor(v)];
    const row = (r) => heights[r * near.w + i] * (1 - u + i) + heights[r * near.w + i + 1] * (u - i);
    return row(j) * (1 - v + j) + row(j + 1) * (v - j);
  };
  const out = new Uint8Array(N * N);
  const step = (2 * HALF) / (N - 1);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      // The mean of a few points around, for lines without teeth. Depths are written finer than heights.
      let h = 0;
      for (const dz of [-3, 0, 3]) for (const dx of [-3, 0, 3]) h += height(-HALF + i * step + dx, -HALF + j * step + dz) / 9;
      out[j * N + i] = Math.round(Math.min(255, Math.max(0, SEA + (h < 0 ? h * 3 : h))));
    }
  }
  const file = gzipSync(out, { level: 9 });
  writeFileSync(new URL(`../public/maps/chart-${id}.bin`, import.meta.url), file);
  console.log(id, near.w, near.cell, near.x0, `${(file.length / 1024).toFixed(1)} KB`);
}
