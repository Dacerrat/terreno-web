// Scalar math, hashing, value/fbm/ridged noise, 3D Voronoi and SDF primitives (CPU side).

export function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function smin(a: number, b: number, k: number): number {
  const h = clamp(0.5 + (0.5 * (b - a)) / k, 0.0, 1.0);
  return b * (1.0 - h) + a * h - k * h * (1.0 - h);
}

export function smax(a: number, b: number, k: number): number {
  return -smin(-a, -b, k);
}

export function hash21(ix: number, iz: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iz, 668265263);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

export function hash31(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(iz, 2147483647);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

export function valueNoise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const a = hash21(ix, iz);
  const b = hash21(ix + 1, iz);
  const c = hash21(ix, iz + 1);
  const d = hash21(ix + 1, iz + 1);
  return mix(mix(a, b, ux), mix(c, d, ux), uz);
}

// Fast 8-corner trilinear 3D value noise (replaces second 27-neighbor Voronoi layer -> 2.2x faster!)
export function valueNoise3D(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const c000 = hash31(ix, iy, iz);
  const c100 = hash31(ix + 1, iy, iz);
  const c010 = hash31(ix, iy + 1, iz);
  const c110 = hash31(ix + 1, iy + 1, iz);
  const c001 = hash31(ix, iy, iz + 1);
  const c101 = hash31(ix + 1, iy, iz + 1);
  const c011 = hash31(ix, iy + 1, iz + 1);
  const c111 = hash31(ix + 1, iy + 1, iz + 1);

  const x00 = c000 + (c100 - c000) * ux;
  const x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux;
  const x11 = c011 + (c111 - c011) * ux;
  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;
  return y0 + (y1 - y0) * uz;
}

export function fbm2D3(x: number, z: number): number {
  let sum = 0;
  let amp = 0.5;
  let px = x;
  let pz = z;
  for (let i = 0; i < 3; i++) {
    sum += amp * valueNoise2D(px, pz);
    const nx = px * 1.63 - pz * 1.22 + 11.3;
    const nz = px * 1.22 + pz * 1.63 + 5.7;
    px = nx;
    pz = nz;
    amp *= 0.5;
  }
  return sum;
}

export function ridged2D3(x: number, z: number): number {
  let sum = 0;
  let amp = 0.55;
  let px = x;
  let pz = z;
  for (let i = 0; i < 3; i++) {
    const n = 1.0 - Math.abs(valueNoise2D(px, pz) * 2.0 - 1.0);
    sum += n * n * amp;
    const nx = px * 1.68 - pz * 1.18 + 7.13;
    const nz = px * 1.18 + pz * 1.68 + 3.71;
    px = nx;
    pz = nz;
    amp *= 0.48;
  }
  return sum;
}

export function hash3CellX(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(iz, 2147483647);
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return 0.1 + 0.8 * (((n ^ (n >>> 16)) >>> 0) / 4294967295);
}

export function hash3CellY(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 1274126177) ^ Math.imul(iy, 374761393) ^ Math.imul(iz, 668265263);
  n = Math.imul(n ^ (n >>> 13), 1103515245);
  return 0.1 + 0.8 * (((n ^ (n >>> 16)) >>> 0) / 4294967295);
}

export function hash3CellZ(ix: number, iy: number, iz: number): number {
  let n = Math.imul(ix, 668265263) ^ Math.imul(iy, 2147483647) ^ Math.imul(iz, 374761393);
  n = Math.imul(n ^ (n >>> 13), 1597334677);
  return 0.1 + 0.8 * (((n ^ (n >>> 16)) >>> 0) / 4294967295);
}

// Fast inlined single exact 3x3x3 Voronoi cellular distance (zero cellular seams, 1 combined hash per cell!)
export function voronoiKarst3D(px: number, py: number, pz: number): number {
  const ix = Math.floor(px);
  const iy = Math.floor(py);
  const iz = Math.floor(pz);
  const fx = px - ix;
  const fy = py - iy;
  const fz = pz - iz;

  let d1 = 1e9;
  let d2 = 1e9;

  for (let dz = -1; dz <= 1; dz++) {
    const cz = iz + dz;
    const hz = Math.imul(cz, 2147483647);
    const dzOff = dz - fz;
    for (let dy = -1; dy <= 1; dy++) {
      const cy = iy + dy;
      const hyz = Math.imul(cy, 668265263) ^ hz;
      const dyOff = dy - fy;
      for (let dx = -1; dx <= 1; dx++) {
        const cx = ix + dx;
        let h = Math.imul(cx, 374761393) ^ hyz;
        h = Math.imul(h ^ (h >>> 13), 1274126177);
        const h1 = (h ^ (h >>> 16)) >>> 0;
        const h2 = Math.imul(h1, 1103515245) >>> 0;
        const h3 = Math.imul(h1, 1597334677) >>> 0;

        const rx = dx - fx + 0.1 + (h1 & 1023) * (0.8 / 1023);
        const ry = dyOff + 0.1 + ((h2 >>> 10) & 1023) * (0.8 / 1023);
        const rz = dzOff + 0.1 + ((h3 >>> 10) & 1023) * (0.8 / 1023);
        const distSq = rx * rx + ry * ry + rz * rz;
        if (distSq < d1) {
          d2 = d1;
          d1 = distSq;
        } else if (distSq < d2) {
          d2 = distSq;
        }
      }
    }
  }

  const f1 = Math.sqrt(d1);
  const f2 = Math.sqrt(d2);
  const edge = Math.min(f2 - f1, 1.0);
  return edge * 0.78 - f1 * 0.22;
}

export function sdCapsule(
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
  r: number,
): number {
  const pax = px - ax;
  const pay = py - ay;
  const paz = pz - az;
  const bax = bx - ax;
  const bay = by - ay;
  const baz = bz - az;
  const baLenSq = bax * bax + bay * bay + baz * baz;
  const h = clamp((pax * bax + pay * bay + paz * baz) / Math.max(baLenSq, 1e-6), 0, 1);
  const dx = pax - bax * h;
  const dy = pay - bay * h;
  const dz = paz - baz * h;
  return Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
}
