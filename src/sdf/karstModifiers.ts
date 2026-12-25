// Arch / sea-fin (farallón) SDF modifiers: construction and evaluation.
import { KarstArchModifier, KarstFinModifier, SDF_MAX_Y } from './karstTypes.js';
import {
  clamp,
  fbm2D3,
  mix,
  sdCapsule,
  smin,
  valueNoise2D,
  valueNoise3D,
} from './karstNoise.js';

/**
 * Meshing reads the field up to this distance, metres. Asked to look no further than that, these functions answer with a
 * lower bound of the distance where they can, instead of working out the exact one; by default they are always exact,
 * which the ambient light needs. Never lower it: a value inside those metres would move the rock.
 */
export const MESH_REACH = 9.5;

/** Half of the least thickness of a needle, metres: the finest mesh has a point every 0.75 m. */
const THINNEST = 1.6;

/** Metres from the middle to the outside of the arch or needle last asked about, at the height it was asked for. */
export let halfThickness = Infinity;

/** Math.hypot is many times slower, and this runs for every voxel. */
const length2 = (a: number, b: number): number => Math.sqrt(a * a + b * b);

/** An arch at one vertical line: the same for every height on it, and most of what the arch costs. */
export interface ArchColumn {
  /** The rock is at least this far from the column. The rest is not filled in if that is out of reach. */
  clear: number;
  distXZ: number;
  midY: number;
  halfH: number;
  bevel: number;
  halfWidth: number;
  /** At least this far from the pillars. */
  pillars: number;
}

export const newArchColumn = (): ArchColumn => ({ clear: 0, distXZ: 0, midY: 0, halfH: 0, bevel: 0, halfWidth: 0, pillars: 0 });

/**
 * A natural, weathered karst stone arch connecting point A -> point B:
 * - Organic curved spine (no ruler-straight walkway!)
 * - Irregular rocky ridge crown (no flat horizontal slab!)
 * - Variable cross-section rounding EVEN WITHIN THE SAME ARCH (alternating eroded rounded limestone ribs
 *   and steeper craggy vertical walls!)
 */
export function archColumn(m: KarstArchModifier, x: number, z: number, out: ArchColumn, reach: number): void {
  const dx = m.ex - m.sx;
  const dz = m.ez - m.sz;
  const spanSq = Math.max(dx * dx + dz * dz, 1.0);
  const span = Math.sqrt(spanSq);

  const t = clamp(((x - m.sx) * dx + (z - m.sz) * dz) / spanSq, 0.0, 1.0);
  const swayAmp = clamp(span * 0.16, 2.5, 18.0);

  // Widest the bridge and its pillars can get, plus their noise and the blend between them.
  const pillarReach = m.bridgeRadius * 1.28 + 2.8;
  const toAxis = length2(x - (m.sx + dx * t), z - (m.sz + dz * t));
  out.clear = toAxis - Math.max(swayAmp + m.bridgeRadius * 2.25 + 2.2, pillarReach) - 1.1;
  if (out.clear > reach) return;

  const perpX = -dz / span;
  const perpZ = dx / span;

  // Natural lateral S-curve & organic meander (zero at endpoints t=0,1 so anchors stay exact!)
  const archEnvelope = Math.sin(t * Math.PI);
  const lateralNoise =
    (valueNoise2D((m.sx + dx * t) * 0.022 + 3.7, (m.sz + dz * t) * 0.022 + 8.1) - 0.5) * 2.0;
  const swayOffset = archEnvelope * swayAmp * (0.45 * Math.sin(t * Math.PI * 1.65) + 0.55 * lateralNoise);

  const bx = m.sx + dx * t + perpX * swayOffset;
  const bz = m.sz + dz * t + perpZ * swayOffset;
  const baseLineY = m.sy + (m.ey - m.sy) * t;

  const parabola = 4.0 * t * (1.0 - t);
  const endWeight = Math.abs(t - 0.5) * 2.0;

  // Irregular rocky ridge crown (uneven weathered karst crest instead of a flat horizontal walkway!)
  const crestUndulation =
    (fbm2D3(bx * 0.036 + 5.2, bz * 0.036 + 2.9) - 0.48) * clamp(m.bridgeRadius * 0.95, 3.5, 9.5) * archEnvelope;
  const distXZ = Math.sqrt((x - bx) * (x - bx) + (z - bz) * (z - bz));
  const ridgeCrownDrop = distXZ * 0.24 * archEnvelope;

  const topDeckY = mix(baseLineY, m.crownY, parabola) + crestUndulation - ridgeCrownDrop;
  const centerThickness = Math.max(m.bridgeRadius * 1.5, 6.2 + span * 0.022);
  const localThickness = centerThickness * (1.0 + endWeight * endWeight * 1.4);
  const bottomY = topDeckY - localThickness;
  const midY = (topDeckY + bottomY) * 0.5;
  const halfH = localThickness * 0.5;

  // Variable width + mixed rounded/angular cross-section EVEN WITHIN THE SAME ARCH!
  const widthMod = 0.78 + 0.44 * valueNoise2D(bx * 0.034 + 11.4, bz * 0.034 + 4.8);
  const localHalfWidth = m.bridgeRadius * (1.08 + endWeight * endWeight * 0.76) * widthMod;
  const roundness = clamp(
    0.16 + 0.76 * valueNoise2D(bx * 0.044 + 7.1, bz * 0.044 + 14.3),
    0.16,
    0.9,
  );

  out.distXZ = distXZ;
  out.midY = midY;
  out.halfH = halfH;
  out.halfWidth = localHalfWidth;
  out.bevel = Math.min(localHalfWidth, halfH) * roundness;
  out.pillars = Math.min(
    m.sy < 14.0 ? length2(x - m.sx, z - m.sz) - pillarReach : 1e6,
    m.ey < 14.0 ? length2(x - m.ex, z - m.ez) - pillarReach : 1e6,
  );
}

/** Distance to the arch's rock at height `y` of a column filled in by `archColumn`. */
export function archSolidAt(m: KarstArchModifier, c: ArchColumn, x: number, y: number, z: number, reach: number): number {
  halfThickness = Infinity;
  if (c.clear > reach) return c.clear;
  const clear = Math.min(Math.abs(y - c.midY) - c.halfH - 2.2, c.pillars) - 1.1;
  if (clear > reach) return clear;

  const organicWarp = (valueNoise3D(x * 0.062 + 2.3, y * 0.062 + 5.1, z * 0.062 + 1.7) - 0.5) * 4.4;

  const qx = c.distXZ - (c.halfWidth - c.bevel);
  const qy = Math.abs(y - c.midY) - (c.halfH - c.bevel);
  const ox = Math.max(qx, 0);
  const oy = Math.max(qy, 0);
  let bridgeDist = Math.sqrt(ox * ox + oy * oy) + Math.min(Math.max(qx, qy), 0) - c.bevel + organicWarp;
  halfThickness = Math.min(c.halfH, c.halfWidth);

  const flare = clamp((4.5 - y) * 0.16, 0.0, 2.8);
  const pillarR = m.bridgeRadius * 1.28 + flare;
  if (m.sy < 14.0) {
    const pA = sdCapsule(x, y, z, m.sx, -12.0, m.sz, m.sx, m.sy + 1.5, m.sz, pillarR);
    if (pA < bridgeDist) halfThickness = pillarR;
    bridgeDist = smin(bridgeDist, pA, 2.2);
  }
  if (m.ey < 14.0) {
    const pB = sdCapsule(x, y, z, m.ex, -12.0, m.ez, m.ex, m.ey + 1.5, m.ez, pillarR);
    if (pB < bridgeDist) halfThickness = pillarR;
    bridgeDist = smin(bridgeDist, pB, 2.2);
  }

  return bridgeDist;
}

const scratchColumn = newArchColumn();
export function evalArchSolid(m: KarstArchModifier, x: number, y: number, z: number, reach = Infinity): number {
  archColumn(m, x, z, scratchColumn, reach);
  return archSolidAt(m, scratchColumn, x, y, z, reach);
}

/** Horizontal distance from a column to the axis of the arch's opening. */
export function tunnelColumn(m: KarstArchModifier, x: number, z: number): number {
  const pax = x - m.tax;
  const paz = z - m.taz;
  const bax = m.tbx - m.tax;
  const baz = m.tbz - m.taz;
  const baLenSq = Math.max(bax * bax + baz * baz, 1e-6);
  const h = clamp((pax * bax + paz * baz) / baLenSq, 0.0, 1.0);
  const dx = pax - bax * h;
  const dz = paz - baz * h;
  return Math.sqrt(dx * dx + dz * dz);
}

/**
 * Vaulted opening of an arch, a single tapered window:
 * - Compact perpendicular depth so arches against cliffs NEVER bore a 65 m smooth blind tunnel into mountains!
 * - Organic rocky wall warp so the interior opening looks fractured instead of a smooth pipe.
 * Applied via smax(d, -tunnel, 1.45) AFTER uniting bridgeSolid with terrain -> punches cleanly through cliffs!
 */
export function tunnelAt(m: KarstArchModifier, distHoriz: number, x: number, y: number, z: number, reach: number): number {
  // Single vertical vaulted opening from tunnelLowY up to tunnelHighY, tapering gracefully toward the crown
  const ySpan = Math.max(m.tunnelHighY - m.tunnelLowY, 0.5);
  const ty = clamp((y - m.tunnelLowY) / ySpan, 0.0, 1.0);
  const clampedY = m.tunnelLowY + ty * ySpan;
  const dy = y - clampedY;
  const localRad = mix(m.tunnelRadLow, m.tunnelRadHigh, ty * ty);
  const toWall = Math.sqrt(distHoriz * distHoriz + dy * dy) - localRad;
  if (toWall - 1.05 > reach) return toWall - 1.05;

  // Subtle organic rock irregularity inside the vault so the tunnel never reads as a smooth geometric tube
  const wallWarp = (valueNoise3D(x * 0.095 + 2.1, y * 0.095 + 5.7, z * 0.095 + 8.3) - 0.5) * 2.1;
  return toWall + wallWarp;
}

export const evalArchTunnel = (m: KarstArchModifier, x: number, y: number, z: number, reach = Infinity): number =>
  tunnelAt(m, tunnelColumn(m, x, z), x, y, z, reach);

/**
 * Procedural multi-archetype karst sea-fin / farallón (ZERO repeated asset look!):
 * Supports 4 distinct geological silhouettes (sharp needle, stepped limestone pillar, twin spire,
 * wide leaning blade) with per-instance random seed, vertical twist, asymmetric crest slant & warp.
 */
export function evalFinModifier(m: KarstFinModifier, x: number, y: number, z: number, reach = Infinity): number {
  halfThickness = Infinity;
  const dx = x - m.cx;
  const dy = y - m.cy;
  const dz = z - m.cz;

  const seed = m.seed ?? 0.0;
  const arch = m.archetype ?? 0;
  const taperX = m.taperX ?? 0.8;
  const taperZ = m.taperZ ?? 0.38;
  const slantSign = m.slantSign ?? 1.0;
  const twist = m.twist ?? 0.0;

  const rx = dx * m.cosY + dz * m.sinY;
  let rz = -dx * m.sinY + dz * m.cosY;
  const tx0 = rx * m.cosTilt - dy * m.sinTilt;

  // Widest its blade, its twin crag and its root can get, plus their noise and the blends between them.
  const fromAxis = length2(tx0, rz);
  const blade0 = fromAxis - length2(m.hx * 1.36 + 0.45, m.hz * 1.25 + 0.45) - 1.8;
  const twin0 = arch === 2 ? fromAxis - length2(m.hx * 0.55, m.hz * 0.92) - Math.max(2.6, m.hx * 0.65) - 1.35 : 1e6;
  const rootOff = Math.max(length2(m.sax - m.cx, m.saz - m.cz), length2(m.sbx - m.cx, m.sbz - m.cz));
  const clear = Math.min(blade0, twin0, length2(dx, dz) - rootOff - m.sRad) - 1.05;
  if (clear > reach) return clear;
  const ty = rx * m.sinTilt + dy * m.cosTilt;

  const hFrac = clamp((ty + m.hy) / Math.max(m.hy * 2.0, 1.0), 0.0, 1.0);

  // Subtle organic vertical twist so tall spires never look like extruded boxes
  let tx = tx0;
  if (Math.abs(twist) > 0.001) {
    const ang = twist * (hFrac - 0.35);
    const ct = Math.cos(ang);
    const st = Math.sin(ang);
    const ntx = tx0 * ct - rz * st;
    const nrz = tx0 * st + rz * ct;
    tx = ntx;
    rz = nrz;
  }

  // Archetype-specific profile modulation
  let stepMod = 1.0;
  if (arch === 1) {
    // Stepped stratified limestone pillar: subtle natural horizontal rock benches
    stepMod = 0.88 + 0.2 * Math.sin(hFrac * 11.5 + seed * 3.1);
  } else if (arch === 3) {
    // Wide leaning coastal blade with flared base
    stepMod = 1.15 - 0.3 * hFrac;
  }

  // Not so thin anywhere that the sky shows through.
  const localHx = Math.max(THINNEST, m.hx * Math.max(0.22, (1.18 - taperX * hFrac * hFrac) * stepMod));
  const localHz = Math.max(THINNEST, m.hz * Math.max(0.28, (1.08 - taperZ * hFrac) * stepMod));

  let crestSlant =
    (rz / Math.max(m.hz, 1.0)) * m.hy * 0.42 * slantSign +
    (valueNoise2D(x * 0.055 + 2.7 + seed * 13.7, z * 0.055 + 5.1 + seed * 7.3) - 0.5) * 5.2;
  if (m.broken) {
    // What is left on top is a row of teeth, not the edge of a plank.
    crestSlant +=
      valueNoise2D(x * 0.19 + 8.1 + seed * 5.3, z * 0.19 + 1.7 + seed * 9.1) * m.broken +
      valueNoise2D(x * 0.47 + 3.3 + seed * 2.9, z * 0.47 + 6.4 + seed * 4.7) * m.broken * 0.45;
  }
  const localHy = Math.max(2.5, m.hy - crestSlant);

  halfThickness = Math.min(localHx, localHz);
  const bevel = halfThickness * (arch === 1 ? 0.3 : 0.22);
  const qx = Math.abs(tx) - Math.max(localHx - bevel, 0.45);
  const qy = Math.abs(ty) - Math.max(localHy - bevel, 0.45);
  const qz = Math.abs(rz) - Math.max(localHz - bevel, 0.45);

  const ox = Math.max(qx, 0);
  const oy = Math.max(qy, 0);
  const oz = Math.max(qz, 0);
  const warp =
    (valueNoise3D(
      x * 0.068 + 4.1 + seed * 11.3,
      y * 0.058 + 1.9 + seed * 5.7,
      z * 0.068 + 7.3 + seed * 17.1,
    ) -
      0.5) *
    // As uneven as it can be without breaking at its neck.
    Math.min(3.6, halfThickness * 0.9);
  let blade = Math.sqrt(ox * ox + oy * oy + oz * oz) + Math.min(Math.max(qx, Math.max(qy, qz)), 0) - bevel + warp;

  // Archetype 2: dramatic twin needle / companion crag fused at the base!
  if (arch === 2) {
    const twinOffZ = m.hz * 0.92 * slantSign;
    const twinOffX = m.hx * 0.55 * (seed > 0.5 ? 1 : -1);
    const twinD = sdCapsule(
      tx,
      ty,
      rz,
      twinOffX,
      -m.hy * 1.2,
      twinOffZ,
      twinOffX * 0.5,
      m.hy * 0.38,
      twinOffZ * 0.88,
      Math.max(2.6, m.hx * 0.65),
    );
    blade = smin(blade, twinD + warp * 0.75, 2.2);
  }

  const shoulder = sdCapsule(x, y, z, m.sax, m.say, m.saz, m.sbx, m.sby, m.sbz, m.sRad);
  if (shoulder < blade) halfThickness = Math.max(halfThickness, m.sRad);
  return smin(blade, shoulder, 2.0);
}

export function createArchModifierFromEndpoints(
  sx: number,
  sy: number,
  sz: number,
  ex: number,
  ey: number,
  ez: number,
  heightBoost: number,
  thickness: number,
  tunnelScale = 1.0,
): KarstArchModifier {
  const dx = ex - sx;
  const dz = ez - sz;
  const span = Math.max(Math.sqrt(dx * dx + dz * dz), 10.0);
  const cx = (sx + ex) * 0.5;
  const cz = (sz + ez) * 0.5;

  const bridgeRadius = clamp(4.8 * thickness, 2.8, 14.5);
  const avgY = (sy + ey) * 0.5;
  const crownLift = clamp((heightBoost - 16.0) * 0.52, -5.5, 28.0);
  const minClearDeckY = Math.max(avgY + crownLift, 11.0);
  const crownY = clamp(minClearDeckY, 11.0, SDF_MAX_Y - 12.0);

  // Compact perpendicular vaulted tunnel strictly proportional to bridge thickness
  // (pierces cleanly through the bridge + cliff skin WITHOUT boring a 65 m blind cave into hills behind it!)
  const invSpan = 1.0 / span;
  const perpX = -dz * invSpan;
  const perpZ = dx * invSpan;
  const tunnelHalfLen = clamp(bridgeRadius * 1.18 + 4.2, 7.0, 19.5);

  const guaranteedRoof = Math.max(bridgeRadius * 1.38, 6.2 + span * 0.02);
  const safeTunnelScale = clamp(tunnelScale, 0.45, 1.55);
  const maxVaultCeilingY = crownY - guaranteedRoof;

  // Keep floor coastal only if at least one anchor is near sea level (< 9 m);
  // hillside arches stay above ground instead of punching an underwater sea slot into a mountain!
  const minAnchorY = Math.min(sy, ey);
  const rawRadLow = clamp(span * 0.21 * safeTunnelScale, 3.0, 16.5);
  const desiredFloorY = minAnchorY < 9.0 ? minAnchorY * 0.22 - 2.2 : Math.max(1.8, minAnchorY - rawRadLow * 0.9);
  const tunnelRadLow = Math.min(rawRadLow, Math.max(2.2, (maxVaultCeilingY - desiredFloorY + 3.5) * 0.48));
  const maxLowCenterY = maxVaultCeilingY - tunnelRadLow - 0.6;
  const tunnelLowY = clamp(desiredFloorY, -4.0, Math.max(-4.0, maxLowCenterY));

  const tunnelRadHigh = Math.min(tunnelRadLow * 0.68, Math.max(2.0, (maxVaultCeilingY - tunnelLowY) * 0.52));
  const maxHighCenterY = maxVaultCeilingY - tunnelRadHigh;
  const tunnelHighY = clamp(
    Math.max(tunnelLowY + 1.2, maxHighCenterY),
    tunnelLowY,
    Math.max(tunnelLowY, maxHighCenterY),
  );

  const pad = Math.max(span * 0.56 + bridgeRadius * 2.4, tunnelHalfLen + tunnelRadLow) + 12.0;
  return {
    kind: 'arch',
    sx,
    sy,
    sz,
    ex,
    ey,
    ez,
    crownY,
    bridgeRadius,
    tax: cx - perpX * tunnelHalfLen,
    taz: cz - perpZ * tunnelHalfLen,
    tbx: cx + perpX * tunnelHalfLen,
    tbz: cz + perpZ * tunnelHalfLen,
    tunnelLowY,
    tunnelHighY,
    tunnelRadLow,
    tunnelRadHigh,
    heightBoost,
    thickness,
    tunnelScale: safeTunnelScale,
    minX: cx - pad,
    maxX: cx + pad,
    minZ: cz - pad,
    maxZ: cz + pad,
  };
}

/**
 * Creates a dramatic leaning karst sea-fin / vertical limestone spire / farallón (Tool 5!)
 * with a rooted underwater shoulder so it fuses organically into cliffs or rises from open ocean.
 */
export function createSpireModifier(
  x: number,
  baseY: number,
  z: number,
  yawRad: number,
  height: number,
  width: number,
  tiltRad: number,
  seed?: number,
): KarstFinModifier {
  const s = seed ?? Math.random();
  const pr = (k: number): number => {
    const v = Math.sin(s * 127.1 + k * 311.7) * 43758.5453;
    return v - Math.floor(v);
  };
  const archetype = Math.floor(pr(1) * 4); // 0=needle, 1=stepped pillar, 2=twin spire, 3=wide blade
  const safeH = clamp(height * (0.86 + pr(2) * 0.3), 8.0, 70.0);
  const safeW = clamp(width * (0.82 + pr(3) * 0.36), 4.0, 26.0);
  const aspectZ = archetype === 1 ? 0.65 + pr(4) * 0.35 : archetype === 3 ? 1.1 + pr(4) * 0.55 : 0.78 + pr(4) * 0.5;
  const hx = safeW * (archetype === 0 ? 0.42 : 0.5);
  const hy = safeH * 0.56;
  const hz = safeW * aspectZ;
  const cy = Math.max(baseY, 0.0) + hy * 0.62 - 2.5;
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);
  const cosTilt = Math.cos(tiltRad);
  const sinTilt = Math.sin(tiltRad);

  const taperX = archetype === 0 ? 0.88 + pr(5) * 0.1 : 0.62 + pr(5) * 0.28;
  const taperZ = archetype === 1 ? 0.2 + pr(6) * 0.25 : 0.32 + pr(6) * 0.4;
  const slantSign = pr(7) > 0.5 ? 1.0 : -1.0;
  const twist = (pr(8) - 0.5) * 0.55;

  const shOff = safeW * (0.28 + pr(9) * 0.32) * (pr(10) > 0.5 ? 1 : -1);
  const pad = Math.max(hz * (archetype === 2 ? 1.65 : 1.15), hy * Math.abs(sinTilt) + hx) + 14.0;

  return {
    kind: 'fin',
    cx: x,
    cy,
    cz: z,
    hx,
    hy,
    hz,
    cosY,
    sinY,
    cosTilt,
    sinTilt,
    sax: x + cosY * shOff,
    say: -4.5,
    saz: z - sinY * shOff,
    sbx: x + cosY * (shOff * 0.35),
    sby: Math.max(baseY, 0.0) + safeH * (0.2 + pr(11) * 0.16),
    sbz: z - sinY * (shOff * 0.35),
    sRad: safeW * (0.44 + pr(12) * 0.2),
    seed: s,
    archetype,
    taperX,
    taperZ,
    slantSign,
    twist,
    broken: Math.min(5.0, safeH * 0.16),
    minX: x - pad,
    maxX: x + pad,
    minZ: z - pad,
    maxZ: z + pad,
  };
}
