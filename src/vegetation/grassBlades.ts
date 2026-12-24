import { BufferAttribute, BufferGeometry, DoubleSide } from 'three';
import {
  attribute,
  cameraPosition,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  Fn,
  fract,
  instanceIndex,
  length,
  max,
  min,
  mix,
  normalize,
  positionGeometry,
  positionWorld,
  pow,
  sin,
  smoothstep,
  sqrt,
  step,
  transformNormalToView,
  uint,
  varyingProperty,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import type { MeshStandardNodeMaterial } from 'three/webgpu';
import { tremble, veer } from './wind.js';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import { uWet } from '../atmosphere/storm.js';
import { random } from '../rocks/stoneMaterial.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import { PlantedMaterial } from '../terrain/PlantedMaterial.js';
import { SCALE } from './grassCells.js';

/** Metres from the camera within which a clump has all its blades, and to where blades keep their curve. */
export const CLOSE = 7.5;
export const MIDDLE = 24;
/** Blades of a clump that also stand further away. */
export const KEPT = 8;
/** Clumps that have gone to seed show it this far. */
export const STALKS = 34;

export interface GrassLook {
  uSunDir: Node<'vec3'>;
  /** Colour times intensity of the sun. */
  uSunLight: Node<'vec3'>;
  uTime: Node<'float'>;
  uWindSpeed: Node<'float'>;
  uWindDir: Node<'vec2'>;
  uWindStrength: Node<'float'>;
  uHeightScale: Node<'float'>;
  /** Metres to where blades hand over to the painted tufts. */
  uReach: Node<'float'>;
  /** Metres of width a blade gains per metre of distance: a little over a pixel. */
  uWider: Node<'float'>;
  uDensity: Node<'float'>;
  skyShader: SkyShaderNodes;
}

/** Where the clumps are kept on the GPU, and which of them are to be drawn with one shape. */
export interface GrassBuffers {
  place: { element(i: Node<'uint'>): Node<'vec4'> };
  look: { element(i: Node<'uint'>): Node<'uvec4'> };
  drawn: { element(i: Node<'uint'>): Node<'uint'> };
}

/** Metres a blade is wide at one's feet, and the width at which there are as many as there can be. */
const FINE = 0.0044;
const FULL = 0.0122;
/** Metres from where on blades get wider with distance. */
const WIDEN = 2.5;
/**
 * Share of the clumps that stand at a distance: as blades get wider, fewer do. `wider`: metres of width per metre of
 * distance. Twin of `shareNode`.
 */
export const shareAt = (d: number, wider: number, density: number): number =>
  Math.min(1, (FULL / (FINE + wider * Math.max(0, d - WIDEN))) * density);
export const shareNode = (d: Node<'float'>, look: Pick<GrassLook, 'uReach' | 'uWider' | 'uDensity'>): Node<'float'> =>
  min(float(FULL).div(max(d.sub(WIDEN), 0.0).mul(look.uWider).add(FINE)).mul(look.uDensity), 1.0).mul(smoothstep(look.uReach, look.uReach.mul(0.78), d));

/** What goes in the list of a clump to draw: its number, how much it has grown back and how far the wind bends it. */
export const CLUMP_BITS = 20;
const LEANS = 255;
const GROWN = 15;
export const packClump = (id: Node<'uint'>, lean: Node<'float'>, grown: Node<'float'>): Node<'uint'> =>
  id
    .bitOr(uint(clamp(lean.add(0.15).div(1.6), 0.0, 1.0).mul(LEANS).add(0.5)).shiftLeft(uint(CLUMP_BITS)))
    .bitOr(uint(clamp(grown, 0.0, 1.0).mul(GROWN).add(0.5)).shiftLeft(uint(CLUMP_BITS + 8))) as Node<'uint'>;

const byteOf = (v: Node<'uint'>, i: number): Node<'float'> => float(v.shiftRight(uint(i * 8)).bitAnd(uint(255))).div(255.0);

/**
 * The blades of a clump, still without shape: for each vertex the side it is on, how far along the blade, and chances for
 * the shader to draw length, lean and width from. `at`: heights of the bends; every blade ends in a point.
 */
export function clumpShape(blades: number, at: number[]): BufferGeometry {
  const rand = random(977);
  const pos: number[] = [];
  const own: number[] = [];
  const idx: number[] = [];
  for (let b = 0; b < blades; b++) {
    const a = b * 2.39996 + rand() * 0.8;
    const r = Math.sqrt((b % KEPT) + rand()) / Math.sqrt(KEPT);
    const chance = [rand(), rand()];
    const first = pos.length / 3;
    const point = (t: number, side: number): void => {
      pos.push(side, t, b < KEPT ? 0 : 1);
      own.push(Math.cos(a) * r, Math.sin(a) * r, chance[0], chance[1]);
    };
    at.forEach((t, i) => {
      point(t, -1);
      point(t, 1);
      if (i > 0) idx.push(first + i * 2 - 2, first + i * 2 - 1, first + i * 2, first + i * 2 - 1, first + i * 2 + 1, first + i * 2);
    });
    point(1, 0);
    const n = at.length * 2;
    idx.push(first + n - 2, first + n - 1, first + n);
  }
  return shapeOf(pos, own, idx);
}

/** A stalk with its seed head: two crossed strips. The third number is how thick it is there, in stems. */
export function stalkShape(): BufferGeometry {
  const pos: number[] = [];
  const own: number[] = [];
  const idx: number[] = [];
  const thick = [[0, 1], [0.45, 0.9], [0.72, 0.8], [0.78, 3.4], [0.86, 4.6], [0.94, 2.8], [1, 0.4]];
  for (const turn of [0, 1]) {
    const first = pos.length / 3;
    thick.forEach(([t, w], i) => {
      for (const side of [-1, 1]) {
        pos.push(side, t, w);
        own.push(turn, 0, 0.5, 0.5);
      }
      if (i > 0) {
        const n = first + i * 2;
        idx.push(n - 2, n - 1, n, n - 1, n + 1, n);
      }
    });
  }
  return shapeOf(pos, own, idx);
}

function shapeOf(pos: number[], own: number[], idx: number[]): BufferGeometry {
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute('aBlade', new BufferAttribute(new Float32Array(own), 4));
  g.setIndex(idx);
  return g;
}

const STRAW = [0.2, 0.16, 0.076] as const;
/** The colours are those of whole meadows, with the shade between the blades in them; a leaf by itself is lighter. */
const LEAF = 1.68;

/** `single`: blades of one triangle, for those too far away to show their curve. */
export function bladeMaterial(look: GrassLook, buffers: GrassBuffers, kind: 'blades' | 'single' | 'stalks'): MeshStandardNodeMaterial {
  const m = new PlantedMaterial({ side: DoubleSide, fog: true });
  const stalks = kind === 'stalks';
  // rgb and height within the grass; normal and light its place gets; along, across, distance, dryness.
  const vColour = varyingProperty('vec4', 'vBladeColour') as unknown as Node<'vec4'>;
  const vNormal = varyingProperty('vec4', 'vBladeNormal') as unknown as Node<'vec4'>;
  const vBlade = varyingProperty('vec4', 'vBladeAt') as unknown as Node<'vec4'>;

  m.positionNode = Fn(() => {
    const packed = buffers.drawn.element(instanceIndex as unknown as Node<'uint'>).toVar();
    const clump = packed.bitAnd(uint((1 << CLUMP_BITS) - 1)) as Node<'uint'>;
    const gust = float(packed.shiftRight(uint(CLUMP_BITS)).bitAnd(uint(LEANS))).div(LEANS).mul(1.6).sub(0.15).toVar();
    const grown = float(packed.shiftRight(uint(CLUMP_BITS + 8))).div(GROWN);
    const place = buffers.place.element(clump).toVar();
    const bits = buffers.look.element(clump).toVar();

    const nx = byteOf(bits.x, 0).mul(2.0).sub(1.0);
    const nz = byteOf(bits.x, 1).mul(2.0).sub(1.0);
    const ground = vec3(nx, sqrt(max(float(1.0).sub(nx.mul(nx)).sub(nz.mul(nz)), 0.05)), nz).toVar();
    const lean = vec2(byteOf(bits.x, 2), byteOf(bits.x, 3)).mul(2.0).sub(1.0).toVar();
    const root3 = vec3(byteOf(bits.y, 0), byteOf(bits.y, 1), byteOf(bits.y, 2));
    const tint = root3.mul(root3).mul(SCALE.colour).toVar();
    const light = byteOf(bits.y, 3);
    const tall = byteOf(bits.z, 0).mul(SCALE.height).toVar();
    const stout = byteOf(bits.z, 1).mul(SCALE.stout).toVar();
    const seed = byteOf(bits.z, 3).toVar();
    const spread = byteOf(bits.w, 0).mul(SCALE.spread);
    const dry = byteOf(bits.w, 1);
    const short = byteOf(bits.w, 3);

    const own = attribute('aBlade', 'vec4') as unknown as Node<'vec4'>;
    const across = positionGeometry.x;
    const t = positionGeometry.y;
    const camDist = length(place.xyz.sub(cameraPosition)).toVar();
    const share = shareNode(camDist, look);
    const standing = smoothstep(share, share.mul(0.86), place.w).mul(grown);

    // Chances of this very blade, 0-1.
    const r1 = fract(own.z.add(seed.mul(7.13))).toVar();
    const r2 = fract(own.w.add(seed.mul(3.71)));
    const r3 = fract(own.z.mul(5.7).add(own.w.mul(3.1)).add(seed.mul(11.3))).toVar();
    const r4 = fract(own.w.mul(9.1).add(own.z.mul(2.3)).add(seed.mul(5.9))).toVar();

    const up = normalize(mix(vec3(0.0, 1.0, 0.0), ground, 0.4)).toVar();
    /** Along the ground, whatever its slope. */
    const over = (d: Node<'vec2'>): Node<'vec3'> => vec3(d.x, dot(d, ground.xz).negate().div(ground.y), d.y);

    // --- shape: each blade leans its own way, more or less as its neighbours do, and bends over towards the tip
    const away = r2.mul(Math.PI * 2);
    const splay = stalks ? float(0.12) : r3.mul(0.72).add(0.2).mul(short.mul(-0.2).add(1.0));
    const q = lean.mul(stalks ? 0.45 : r4.mul(1.0).add(0.7)).add(vec2(cos(away), sin(away)).mul(splay)).toVar();
    const bow = clamp(length(q), 0.02, 1.2).toVar();
    let long = tall.mul(standing).mul(look.uHeightScale);
    if (stalks) long = long.mul(seed.mul(0.5).add(1.4)).mul(smoothstep(STALKS, STALKS * 0.8, camDist));
    else long = long.mul(r1.mul(0.62).add(0.5)).mul(mix(float(1.0), smoothstep(CLOSE, CLOSE - 2.0, camDist), positionGeometry.z));
    long = long.toVar();
    const out = q.mul(t.mul(0.26).add(t.mul(t).mul(0.74)));
    // Long ones hang over: past the bend the tip comes down again.
    const rise = t.mul(float(1.0).sub(bow.mul(bow).mul(t).mul(0.3))).sub(pow(t, 3.0).mul(bow).mul(r3).mul(0.34)).toVar();

    // --- wind: each clump gives way to the gusts, and in it every blade trembles and swings on its own
    const wind = normalize(look.uWindDir).toVar();
    const swing = tremble(look.uTime, r3, r1.mul(40.0).add(dot(place.xz, vec2(3.1, 4.7))).sub(t.mul(1.3)), stalks ? 0.6 : 1.0);
    const alive = max(gust, 0.0).mul(0.1).add(0.028);
    const loose = r4.mul(0.5).add(0.75);
    const push = gust.mul(look.uWindSpeed.mul(0.42).add(0.52)).add(look.uWindSpeed.mul(0.13)).add(0.03).mul(loose).add(swing.mul(alive)).mul(look.uWindStrength).mul(t).mul(t.mul(0.75).add(0.25)).mul(stalks ? 0.42 : 0.5).toVar();
    const aside = veer(place.xz, look.uTime).mul(0.3).add(r2.sub(0.5).mul(0.5)).mul(push).add(swing.mul(alive).mul(0.35).mul(t).mul(t));
    const blow = wind.mul(min(push, 1.1)).add(vec2(wind.y.negate(), wind.x).mul(aside)).toVar();

    const turned = byteOf(bits.z, 2).mul(Math.PI * 2);
    const rootAt = vec2(own.x.mul(cos(turned)).sub(own.y.mul(sin(turned))), own.x.mul(sin(turned)).add(own.y.mul(cos(turned)))).mul(spread);
    const spine = place.xyz
      .add(over(stalks ? vec2(0.0, 0.0) : rootAt))
      .add(up.mul(rise.sub(push.mul(push).mul(0.22))).mul(long))
      .add(over(out.add(blow)).mul(long))
      .toVar();

    // --- width: some millimetres; from further away one blade stands for several, or it would be thinner than a pixel
    const extra = max(camDist.sub(WIDEN), 0.0).mul(look.uWider).mul(0.5);
    const leaf = step(2.4, stout);
    const real = stalks ? float(0.0011) : stout.mul(r3.mul(0.4).add(0.8)).mul(FINE * 0.5);
    const taper = stalks
      ? positionGeometry.z
      : kind === 'single'
        ? float(1.7)
        : mix(float(1.0).sub(pow(t, 2.4).mul(0.8)), sin(t.mul(0.86).add(0.14).mul(Math.PI)).mul(1.1), leaf);
    const half = real.add(extra.mul(stalks ? 0.5 : stout.mul(0.3).add(0.7))).mul(taper);

    // --- its flat side looks along its lean. Seen edge-on it would vanish: it turns a little towards the eye
    const heading = q.div(bow);
    const twist = r4.sub(0.5).mul(1.5).add(t.mul(r3.sub(0.5)).mul(0.9));
    const flat = vec2(heading.y.negate(), heading.x);
    const edge = stalks
      ? vec3(cos(own.x.mul(1.57)), 0.0, sin(own.x.mul(1.57)))
      : over(vec2(flat.x.mul(cos(twist)).sub(flat.y.mul(sin(twist))), flat.x.mul(sin(twist)).add(flat.y.mul(cos(twist)))));
    const toCam = normalize(cameraPosition.sub(place.xyz));
    const facing = normalize(cross(up, toCam));
    const side = normalize(edge.add(facing.mul(step(0.0, dot(edge, facing)).mul(2.0).sub(1.0)).mul(smoothstep(3.0, 26.0, camDist).mul(2.2).add(0.55)))).toVar();

    // --- light: the upper face of a blade looks up and back from where it leans
    const along3 = normalize(up.mul(float(1.0).sub(bow.mul(bow).mul(t).mul(0.64))).add(over(q.mul(t.mul(1.4).add(0.3)).add(blow.mul(1.6)))));
    const face = cross(side, along3);
    const top = face.mul(step(0.0, dot(face, up)).mul(2.0).sub(1.0));
    const shading = normalize(up.add(top.mul(smoothstep(4.0, 30.0, camDist).mul(-0.26).add(0.66))).add(side.mul(across).mul(0.3)));

    // --- colour: the clump's own green, each blade a little apart, some of them straw, many with a dry tip
    const straw = vec3(...STRAW).mul(r3.mul(0.6).add(0.75));
    const each = tint.mul(mix(vec3(0.86, 0.95, 0.8), vec3(1.16, 1.07, 1.04), r2)).mul(r4.mul(0.24).add(0.88));
    const withered = max(step(r4, dry).mul(0.9), smoothstep(0.45, 1.1, t).mul(r2).mul(0.5));
    const seeds = mix(vec3(0.17, 0.135, 0.064), vec3(0.15, 0.104, 0.062), seed);
    const colour = stalks ? mix(each.mul(1.1), seeds, smoothstep(0.45, 0.76, t)) : mix(each, straw, withered);

    vColour.assign(vec4(colour.mul(LEAF), clamp(rise.mul(r1.mul(0.62).add(0.5)).div(0.74), 0.0, 1.0)));
    vNormal.assign(vec4(shading, light));
    vBlade.assign(vec4(t, across, camDist, short));
    return spine.add(side.mul(across).mul(half).mul(step(0.004, long)));
  })();

  const t = vBlade.x;
  const deep = stalks ? float(0.85) : vColour.w;
  const near = smoothstep(16.0, 3.0, vBlade.z);
  const n = normalize(vNormal.xyz);
  // A paler rib and light edges, only close enough to see them.
  const rib = smoothstep(0.28, 0.0, vBlade.y.abs()).mul(0.2).sub(vBlade.y.abs().mul(0.1)).mul(near);
  // Wet leaves are deeper in colour and shine.
  m.colorNode = vColour.rgb.mul(mix(mix(float(0.74), float(0.86), vBlade.w), float(1.05), deep)).mul(rib.add(1.0)).mul(uWet.mul(-0.24).add(1.0));
  m.roughnessNode = mix(float(0.72), float(0.5), near).sub(uWet.mul(0.2));
  m.metalnessNode = float(0.0);
  m.shineNode = mix(float(0.14), float(0.42), near).mul(deep);
  m.aoNode = mix(mix(float(0.5), float(0.72), vBlade.w), float(1.0), pow(deep, 0.8)).mul(vNormal.w);
  m.normalNode = transformNormalToView(n);

  // Sunlight thins out on its way down between the blades, sooner when it comes in low.
  const lit = float(1.0).toVar();
  const through = exp(float(1.0).sub(deep).mul(mix(float(-0.5), float(-0.28), vBlade.w)).div(max(look.uSunDir.y, 0.34)));
  m.receivedShadowNode = Fn(([shadow]: [Node<'vec3'>]) => {
    const all = shadow.mul(look.skyShader.computeCloudShadow(positionWorld)).mul(through);
    lit.assign(clamp(all.x, 0.0, 1.0));
    return all;
  }) as unknown as typeof m.receivedShadowNode;
  // Blades between the eye and the sun light up.
  m.emissiveNode = Fn(() => {
    const view = normalize(cameraPosition.sub(positionWorld));
    const behind = pow(clamp(dot(view, normalize(look.uSunDir.negate().add(n.mul(0.35)))), 0.0, 1.0), 2.4);
    return vColour.rgb.mul(vec3(1.15, 1.4, 0.5)).mul(behind).mul(t.mul(0.6).add(0.4)).mul(lit).mul(look.uSunLight).mul(0.12);
  })();
  return m;
}
