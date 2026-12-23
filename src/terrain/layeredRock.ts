import type { Texture } from 'three';
import {
  clamp,
  cos,
  dFdx,
  dFdy,
  dot,
  float,
  floor,
  Fn,
  fract,
  If,
  length,
  mat3,
  max,
  min,
  mix,
  pow,
  sin,
  smoothstep,
  step,
  texture,
  vec2,
  vec3,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';
import { SPRAY_TOP } from '../sdf/realMap.js';
import { BED_NORMAL, BED_THICKNESS } from '../sdf/rockBeds.js';
import { hash21, valueNoise2D, valueNoise3D } from './cliffGeology.js';
import {
  fieldColour,
  fieldNode,
  PEBBLE_REACH,
  PLANTED_BELT,
  shingleBankNode,
  wrackLineNode,
  STONE_REACH,
  tussockNode,
  grassPatches,
  meadowColour,
  scrubColour,
  wildCoverNode,
  uBladeReach,
} from './landCover.js';
import { DETAIL } from '../core/device.js';

/** Real width of the photographed surfaces, metres. Sampling them at any other size makes the cliff look like a model. */
export const PALE_ROCK_SIZE = 4.3;
export const PALE_ROCK_FAR_SIZE = 13;
export const GREY_ROCK_SIZE = 20;
export const SAND_SIZE = 30;
export const GRASS_SIZE = 1.6;
/** Mean colour of the painted turf (MEAN in scripts/paint-turf.py). */
const TURF_MEAN = vec3(0.2, 0.24, 0.08);
type Three = [Node<'vec3'>, Node<'vec3'>, Node<'vec3'>];

/**
 * Works something out only in the pixels that show it: each is rock, beach or turf, hardly ever two, and each of the
 * three costs more than the rest of the terrain together. `prepare` runs always: texture reads and derivatives have
 * to happen there, because the GPU cannot take them inside a branch. Its result is handed to `work`.
 */
function onlyWhere<T>(shown: Node<'float'>, prepare: () => T, work: (ready: T) => Three): Three {
  const all = Fn(() => {
    const ready = prepare();
    const out = mat3(vec3(0.0), vec3(0.0), vec3(1.0)).toVar();
    If(shown.greaterThan(0.004), () => {
      const [a, b, c] = work(ready);
      out.assign(mat3(a, b, c));
    });
    return out;
  })() as unknown as { element: (i: number) => Node<'vec3'> };
  return [all.element(0), all.element(1), all.element(2)];
}

/** Twin of `hash11` in rockBeds.ts. */
const hash11 = (i: Node<'float'>): Node<'float'> => {
  const a = fract(i.mul(0.1031));
  const b = a.mul(a.add(33.33));
  return fract(b.mul(b).mul(2.0));
};

/** Width of a pixel at that distance, metres (1080p, 60 degrees). */
const pixelSize = (camDist: Node<'float'>): Node<'float'> => camDist.mul(0.00107);

interface StrataDetail {
  /** Add to the surface normal. */
  tilt: Node<'vec3'>;
  /** Multiplies the rock's colour. */
  tone: Node<'float'>;
  /** Sunlight left by the steps between layers, 0-1. */
  sun: Node<'float'>;
}

/**
 * The thin layers of the rock, drawn per pixel: the mesh stops at steps of about a metre, and what makes a cliff
 * look like stone is finer than that. Every layer has its own height, lean and tone; a layer that stands out
 * throws its shadow on the next one, as wide as the sun's angle makes it.
 */
function strataDetail(o: {
  strata: Node<'vec3'>;
  normal: Node<'vec3'>;
  sunDir: Node<'vec3'>;
  camDist: Node<'float'>;
  /** Layers per 5 m bed. */
  perBed: number;
  /** How far neighbouring layers can differ, metres. */
  step: number;
  /** 0-1: how dark the lines between layers are. */
  ink: number;
}): StrataDetail {
  const { strata, normal, sunDir, camDist, perBed } = o;
  const width = BED_THICKNESS / perBed; // mean, metres
  const seed = perBed * 7.7;
  const pinch = valueNoise2D(strata.yz.mul(vec2(0.9 / width, 0.32 / width).mul(0.16)).add(vec2(seed, 3.3))).sub(0.5);
  const m = strata.x.mul(perBed).add(pinch.mul(1.5));

  // Limits at uneven spacing: a layer is between 0.3 and 1.7 times the mean.
  const cell = floor(m);
  const limit = (k: Node<'float'>): Node<'float'> => k.add(hash11(k.add(seed)).sub(0.5).mul(0.7));
  const id = cell.sub(step(m, limit(cell))).add(step(limit(cell.add(1.0)), m));
  const toLow = m.sub(limit(id)).mul(width);
  const toHigh = limit(id.add(1.0)).sub(m).mul(width);
  const height = (k: Node<'float'>): Node<'float'> => hash11(k.add(seed + 91.3)).mul(o.step);
  const here = height(id);
  const riseLow = height(id.sub(1.0)).sub(here);
  const riseHigh = height(id.add(1.0)).sub(here);

  // In-plane direction across the layers, and how much of a step a metre of wall shows.
  const n0 = vec3(BED_NORMAL[0], BED_NORMAL[1], BED_NORMAL[2]);
  const across = n0.sub(normal.mul(dot(n0, normal)));
  const px = pixelSize(camDist).mul(max(dot(across, across).sqrt(), 0.2));
  const seen = smoothstep(width * 0.55, width * 0.2, px);

  // Joints along the layer, at a different height in each.
  const run = hash11(id.add(seed + 17.9)).mul(5.0).add(2.5).mul(width);
  const along = strata.z.div(run).add(hash11(id.add(seed + 33.1)).mul(11.0));
  const block = id.mul(3.17).add(floor(along).mul(7.31)).add(seed);
  const toJoint = min(fract(along), fract(along).oneMinus()).mul(run);

  const bevel = max(px.mul(1.2), width * 0.07);
  const lean = hash11(block.add(5.7)).sub(0.5).mul(0.85);
  const slope = riseHigh
    .mul(smoothstep(bevel, float(0.0), toHigh))
    .sub(riseLow.mul(smoothstep(bevel, float(0.0), toLow)))
    .div(bevel.mul(1.6))
    .clamp(-1.3, 1.3)
    .add(lean);
  const tilt = across.mul(slope.negate()).mul(seen);

  // Shadow of the neighbour on the sun's side.
  const sunAcross = dot(sunDir, across);
  const sunOut = max(dot(sunDir, normal), 0.12);
  const fromHigh = step(0.0, sunAcross);
  const rise = max(mix(riseLow, riseHigh, fromHigh), 0.0);
  const gap = mix(toLow, toHigh, fromHigh);
  const reach = rise.mul(sunAcross.abs().div(sunOut)).min(width * 1.4);
  const shaded = smoothstep(reach.add(px.mul(0.7)), reach.sub(px.mul(0.7)), gap).mul(smoothstep(0.0, o.step * 0.12, reach));

  // Grooves: whatever the sun does, little light reaches the foot of a step.
  const low = max(riseLow, 0.0).mul(smoothstep(width * 0.3, 0.0, toLow));
  const high = max(riseHigh, 0.0).mul(smoothstep(width * 0.3, 0.0, toHigh));
  const groove = clamp(low.add(high).div(o.step), 0.0, 1.0);
  const joint = smoothstep(px.add(width * 0.045), float(0.0), toJoint).mul(step(0.35, hash11(block.add(2.2))));
  const tone = hash11(block.add(41.3))
    .sub(0.5)
    .mul(0.36)
    .add(1.0)
    .mul(float(1.0).sub(groove.mul(0.55 * o.ink)))
    .mul(float(1.0).sub(joint.mul(0.4 * o.ink)));
  return { tilt, tone: mix(float(0.96), tone, seen), sun: float(1.0).sub(shaded.mul(seen).mul(0.88 * o.ink)) };
}

/** Layered rock, colour and fine relief. The layers are of about a metre and, close up, of a hand's width and a finger's. */
export function layeredRock(o: {
  /** 0-1: how much of the pixel is rock. */
  shown: Node<'float'>;
  normal: Node<'vec3'>;
  sunDir: Node<'vec3'>;
  /** Also draw what is lost beyond 120 m: the thinnest layers and, from this scan of cracked rock, the grain. */
  close: Texture | null;
  look: RockLook;
}): { albedo: Node<'vec3'>; tilt: Node<'vec3'>; sun: Node<'float'> } {
  const { sunDir, look } = o;
  const [albedo, tilt, sun] = onlyWhere(
    o.shown,
    () => ({
      normal: o.normal.toVar(),
      look: {
        ...look,
        face: look.face.toVar(),
        detail: look.detail.toVar(),
        strata: look.strata.toVar(),
        wall: look.wall.toVar(),
        spray: look.spray.toVar(),
        camDist: look.camDist.toVar(),
        detailWeight: look.detailWeight.toVar(),
        sunCrevice: look.sunCrevice.toVar(),
      },
      dx: dFdx(look.wPos).toVar(),
      dy: dFdy(look.wPos).toVar(),
    }),
    (ready) => {
      const { strata, camDist, wall } = ready.look;
      const at = { strata, normal: ready.normal, sunDir, camDist };
      const thick = strataDetail({ ...at, perBed: 5.5, step: 0.42, ink: 1 });
      const tone = thick.tone.toVar();
      const tilt = thick.tilt.toVar();
      const sunlit = thick.sun.toVar();
      const add = (layers: StrataDetail): void => {
        tone.mulAssign(layers.tone);
        tilt.addAssign(layers.tilt);
        sunlit.mulAssign(layers.sun);
      };
      const grain = float(1.0).toVar();
      if (o.close) {
        const scan = o.close;
        If(camDist.lessThan(118.0), () => add(strataDetail({ ...at, perBed: 21, step: 0.08, ink: 0.45 })));
        If(camDist.lessThan(24.0), () => {
          add(strataDetail({ ...at, perBed: 77, step: 0.022, ink: 0.5 }));
          grain.assign(rockGrain(scan, ready.look.wPos, ready.normal, ready.dx, ready.dy, camDist));
          // At arm's length the grain of the stone itself is what one sees.
          tone.assign(mix(float(1.0), tone, smoothstep(2.5, 14.0, camDist).mul(0.5).add(0.5)));
        });
      }
      const albedo = layeredRockAlbedo(ready.look).mul(mix(float(1.0), tone, wall)).mul(grain);
      return [albedo, tilt.mul(wall), vec3(mix(float(1.0), sunlit, wall))];
    },
  );
  return { albedo, tilt, sun: sun.x };
}

/** The same scan shrunk to 80 cm, seen on the side the surface faces most: what a hand would feel. About 1 on average. */
function rockGrain(
  scan: Texture,
  p: Node<'vec3'>,
  normal: Node<'vec3'>,
  dx: Node<'vec3'>,
  dy: Node<'vec3'>,
  camDist: Node<'float'>,
): Node<'float'> {
  const n = normal.abs();
  const byX = step(max(n.y, n.z), n.x);
  const byY = step(n.z, n.y).mul(byX.oneMinus());
  const flat = (v: Node<'vec3'>): Node<'vec2'> => mix(mix(v.xy, v.xz, byY), v.zy, byX).div(0.8);
  const read = texture(scan, flat(p).add(vec2(byX, byY).mul(0.37))).grad(flat(dx), flat(dy)).xyz;
  const light = clamp(dot(read, vec3(0.299, 0.587, 0.114)).div(0.36), 0.42, 1.5);
  return mix(float(1.0), light, smoothstep(17.0, 4.0, camDist).mul(0.72));
}

interface RockLook {
  /** Scan of a 20 m face: the overall look at any distance. */
  face: Node<'vec3'>;
  /** Scan of 4.3 m of cracked rock: close-up detail. */
  detail: Node<'vec3'>;
  /** Bed coordinates stored in the mesh (see rockBeds.ts): tones and seams fall exactly on the edges of the slabs. */
  strata: Node<'vec3'>;
  wPos: Node<'vec3'>;
  /** 1 on walls and swept rock, 0 on level ground inland. */
  wall: Node<'float'>;
  /** Reach of the sea on bare rock: 1 level with the beach, 0 from SPRAY_TOP above it. */
  spray: Node<'float'>;
  camDist: Node<'float'>;
  /** 0-1: how much of `detail` to show. */
  detailWeight: Node<'float'>;
  sunCrevice: Node<'float'>;
}

function layeredRockAlbedo(o: RockLook): Node<'vec3'> {
  const { strata, wPos, wall, camDist } = o;
  const q = strata.x;
  const bed = floor(q);
  const inBed = fract(q);
  const hard = hash11(bed.add(0.13));
  const r2 = hash11(bed.add(57.3));
  const r3 = hash11(bed.add(113.9));

  const luma = vec3(0.299, 0.587, 0.114);
  const detailLuma = dot(o.detail, luma);
  // At arm's length the big scan is a blur two centimetres to the pixel: it gives the tone there, and the other the grain.
  const near = smoothstep(75.0, 16.0, camDist);
  const faceLuma = clamp(dot(o.face, luma), 0.02, 1.0);
  const face = o.face.mul(mix(float(1.0), pow(faceLuma.div(0.36), -0.62), near));
  let c: Node<'vec3'> = face.mul(mix(float(1.0), clamp(detailLuma.div(0.42), 0.35, 1.4), o.detailWeight));

  const patch = valueNoise2D(vec2(wPos.x.mul(0.021).add(wPos.y.mul(0.013)), wPos.z.mul(0.021)).add(vec2(4.2, 9.1)));
  // Hard beds are pale quartzite, weak ones grey slate; iron stains some of them.
  c = c.mul(mix(vec3(0.7, 0.715, 0.74), vec3(1.16, 1.13, 1.06), smoothstep(0.1, 0.9, hard.mul(0.62).add(patch.mul(0.38)))));
  const iron = smoothstep(0.52, 0.82, patch.mul(0.62).add(r3.mul(0.45)));
  c = c.mul(mix(vec3(1.0, 1.0, 1.0), vec3(1.14, 0.88, 0.62), iron.mul(0.7)));

  // Blocks between joints: slightly different tones.
  const block = hash11(
    floor(strata.y.div(r2.mul(9.0).add(5.0)).add(r3.mul(7.3)))
      .mul(7.13)
      .add(floor(strata.z.div(r3.mul(12.0).add(5.0)).add(r2.mul(5.1))).mul(3.71))
      .add(bed.mul(1.37)),
  );
  c = c.mul(mix(float(0.84), float(1.12), block));

  // The gap between beds, never drawn thinner than a pixel.
  const seamDist = min(inBed, float(1.0).sub(inBed)).mul(BED_THICKNESS);
  const seam = smoothstep(pixelSize(camDist).add(0.16), float(0.02), seamDist).mul(smoothstep(700.0, 200.0, camDist)).mul(0.5);
  c = c.mul(float(1.0).sub(seam.mul(wall)));

  // Rain and black lichen run down from the edge.
  const across = wPos.x.mul(0.23).add(wPos.z.mul(0.19));
  const stain = smoothstep(0.52, 0.88, valueNoise2D(vec2(across, wPos.y.mul(0.03))))
    .mul(wall)
    .mul(smoothstep(4.0, 22.0, wPos.y));
  c = mix(c, c.mul(vec3(0.4, 0.42, 0.44)), stain.mul(0.5));

  c = c.mul(mix(float(1.0), o.sunCrevice, mix(float(0.4), float(0.12), near)));
  const worn = c.toVar();
  If(o.spray.greaterThan(0.01), () => {
    worn.assign(seaWorn(worn, o, r3));
  });
  return worn;
}

/**
 * The foot of a cliff, from the beach up: damp and bare where storms throw the shingle, a dark belt of lichen black as
 * tar, then the first yellow and grey lichens. Every bed takes it at its own height.
 */
function seaWorn(rock: Node<'vec3'>, o: RockLook, own: Node<'float'>): Node<'vec3'> {
  const { wPos, spray } = o;
  const along = vec2(wPos.x.add(wPos.z.mul(0.6)), wPos.z.sub(wPos.x.mul(0.4)));
  const ragged = valueNoise2D(along.mul(0.37).add(vec2(2.1, 5.6)))
    .mul(0.6)
    .add(valueNoise2D(along.mul(1.9).add(vec2(8.8, wPos.y.mul(1.3)))).mul(0.4));
  // Metres above the beach, or above the sea where there is none.
  const up = spray.oneMinus().mul(SPRAY_TOP).add(ragged.sub(0.5).mul(2.6)).add(own.sub(0.5).mul(1.6));
  const reached = smoothstep(0.02, 0.2, spray);
  const damp = smoothstep(1.9, 0.3, up).mul(reached);
  const tar = smoothstep(0.4, 1.8, up).mul(smoothstep(6.4, 2.9, up)).mul(reached).mul(smoothstep(0.24, 0.5, ragged.mul(0.7).add(own.mul(0.3))));
  // Crusts the size of a hand, in loose colonies.
  const crust = valueNoise3D(wPos.mul(6.3)).mul(0.62).add(valueNoise3D(wPos.mul(17.0).add(3.7)).mul(0.38));
  const yellow = smoothstep(3.0, 4.6, up)
    .mul(smoothstep(10.0, 6.0, up))
    .mul(reached)
    .mul(smoothstep(0.55, 0.64, crust.add(ragged.sub(0.5).mul(0.22))));
  let c: Node<'vec3'> = rock.mul(mix(vec3(1.0), vec3(0.44, 0.4, 0.35), damp));
  c = mix(c, c.mul(0.24).add(vec3(0.004, 0.0045, 0.004)), tar.mul(0.86));
  return mix(c, vec3(0.3, 0.23, 0.07).mul(dot(rock, vec3(0.8))).add(0.03), yellow.mul(0.5));
}

/** Scrub from the air (scripts/paint-canopy.py): width of the painted patch and height of its tallest bush, metres. */
const CANOPY_SIZE = 112;
const CANOPY_TOP = 3.2;

export interface CanopyView {
  /** `cover` of TurfTextures. */
  cover: Texture;
  xz: Node<'vec2'>;
  /** Change of `xz` from one pixel to the next: the GPU cannot work it out inside a branch. */
  dx: Node<'vec2'>;
  dy: Node<'vec2'>;
  camDist: Node<'float'>;
  sunDir: Node<'vec3'>;
}

/**
 * Plants too far away to be drawn one by one, as light and shade on the ground. `fine`: 1 for scrub, n for plants n times
 * smaller. `light` is 1 on average; `tilt` leans the ground's normal like their crowns do.
 */
export function canopyAt(o: CanopyView, fine: Node<'float'>): { light: Node<'float'>; tilt: Node<'vec3'> } {
  const k = fine.div(CANOPY_SIZE);
  const read = (x: Node<'float'>, z: Node<'float'>): Node<'vec2'> =>
    texture(o.cover, o.xz.mul(k).add(vec2(x, z).div(CANOPY_SIZE))).grad(o.dx.mul(k), o.dy.mul(k)).zw;
  const here = read(float(0.0), float(0.0)).toVar();
  const e = max(float(0.3), pixelSize(o.camDist).mul(fine));
  const slope = vec2(read(e, float(0.0)).y, read(float(0.0), e).y).sub(here.y).mul(CANOPY_TOP).div(e);
  // A bush a step towards the sun that reaches above the ray leaves this one in its shade.
  const level = max(length(o.sunDir.xz), 0.05);
  const toSun = o.sunDir.xz.div(level).mul(1.4);
  const climb = max(o.sunDir.y.div(level), 0.3); // near sunset not everything lies in shade: crowns still catch the light
  const over = read(toSun.x, toSun.y).y.sub(here.y).mul(CANOPY_TOP).sub(climb.mul(1.4));
  const sunlit = smoothstep(0.45, -0.25, over);
  return { light: here.x.mul(2.0).mul(mix(float(0.62), float(1.08), sunlit)), tilt: vec3(slope.x.negate(), float(0.0), slope.y.negate()) };
}

/**
 * Ground under and between the plants of real maps, and beyond them, where it stands in for them: the same patches of
 * bracken, gorse and heather, and the same fields.
 */
export function plantedGround(o: {
  /** 0-1: how much of the pixel is planted. */
  shown: Node<'float'>;
  xz: Node<'vec2'>;
  /** 0-1: fields (1) or wild cover (0). */
  pasture: Node<'float'>;
  /** Scan of turf, for the ground at one's feet. */
  scan: Node<'vec3'>;
  cover: Texture;
  sunDir: Node<'vec3'>;
  camDist: Node<'float'>;
}): { albedo: Node<'vec3'>; tilt: Node<'vec3'> } {
  const [albedo, tilt] = onlyWhere(
    o.shown,
    () => ({
      xz: o.xz,
      dx: dFdx(o.xz).toVar(),
      dy: dFdy(o.xz).toVar(),
      cover: o.cover,
      sunDir: o.sunDir,
      pasture: o.pasture.toVar(),
      scan: o.scan.toVar(),
      camDist: o.camDist.toVar(),
    }),
    paintPlants,
  );
  return { albedo, tilt };
}

/** What looking towards the sun adds to grass on level ground, taken off its colour. */
const LIT = 0.86;

function paintPlants(o: CanopyView & { pasture: Node<'float'>; scan: Node<'vec3'> }): Three {
  const { xz, pasture, camDist } = o;
  const cover = wildCoverNode(xz);
  const field = fieldNode(xz, 0.9);
  const { vary, wide } = grassPatches(xz);
  // Bushes push into the openings and fields beside them.
  const bush = texture(o.cover, xz.div(CANOPY_SIZE)).grad(o.dx.div(CANOPY_SIZE), o.dy.div(CANOPY_SIZE)).w.sub(0.16);
  const glade = smoothstep(0.3, 0.7, cover.glade.sub(bush.mul(0.9)));
  const open = mix(glade, field.hedge.oneMinus(), pasture);
  const top = canopyAt(o, mix(float(1.5), float(4.0), step(0.5, open)));

  // Where plants are really there the ground lies between them; past them it stands in for them.
  const planted = step(max(xz.x.abs(), xz.y.abs()), SDF_HALF_XZ + PLANTED_BELT);
  const near = planted.mul(smoothstep(110.0, 40.0, camDist));
  const shade = planted.mul(smoothstep(460.0, 110.0, camDist)).mul(-0.2).add(1.0);
  // Blades, 1 on average. Beyond a few steps they give way: the patch is 1.6 m wide, and repeated it looks like knitting.
  const turf = mix(o.scan.div(TURF_MEAN), vec3(1.0), smoothstep(9.0, 55.0, camDist).mul(0.9));
  const tussocks = mix(float(1.0), top.light, 0.55);

  const meadow = meadowColour(vary, wide).mul(LIT);
  // Dead leaves under old stands, grass in their shade everywhere else.
  const litter = mix(meadow.mul(turf).mul(0.78), vec3(0.054, 0.043, 0.022), cover.thick.mul(vary.mul(0.4).add(0.5)));
  const bushes = scrubColour(cover, xz).mul(top.light).mul(shade).mul(0.74); // as dark as the plants turn from afar
  const wild = mix(mix(bushes, litter, near), meadow.mul(mix(tussocks, turf, near)), glade);
  const worn = cover.glade.sub(cover.thick).mul(0.13).add(1.0); // lighter and darker by tens of metres
  const clumps = tussockNode(xz).mul(step(field.tone, 0.45)).mul(-0.22).add(1.0);
  const sward = fieldColour(field.tone, vary).mul(LIT).mul(worn).mul(clumps).mul(turf).mul(mix(tussocks, float(1.0), near));
  const relief = mix(float(0.75), float(0.34), open).mul(near.oneMinus());
  const towardsSun = o.sunDir.mul(smoothstep(0.0, 0.2, o.sunDir.y));
  // Among real blades of grass the ground is what one sees between them: old leaves in their shade.
  const under = smoothstep(uBladeReach.div(DETAIL), uBladeReach.mul(0.7 / DETAIL), camDist).mul(planted).mul(mix(cover.glade.mul(0.5).add(0.5), float(0.8), pasture));
  return [
    mix(wild, mix(sward, bushes, field.hedge), pasture).mul(mix(vec3(1.0), vec3(0.56, 0.52, 0.48), under)),
    // Leaves let light through, so the plants look a little towards the sun wherever they stand. The ground must do the
    // same, or on slopes that face away from it there would be bright tufts on black soil.
    top.tilt.mul(relief).add(towardsSun),
    vec3(1.0),
  ];
}

/** Grey of the real beach: the sand scan keeps its light and dark, not its warm tone. */
export const toShingleGrey = (sand: Node<'vec3'>): Node<'vec3'> =>
  mix(vec3(dot(sand, vec3(0.299, 0.587, 0.114))), sand, 0.4).mul(vec3(0.8, 0.77, 0.73));

/**
 * Painted stones: one per cell of a grid bent out of shape, some missing, each with its own size, turn and outline; a
 * point shows the highest of the four around it. They stand in for the real ones of BeachStones where those are too
 * far away or too small, because a photograph would repeat and on a flat beach the repeat is all one sees.
 */
function stones(p: Node<'vec2'>, size: number, seed: number) {
  const noise2 = (q: Node<'vec2'>): Node<'vec2'> => vec2(valueNoise2D(q), valueNoise2D(q.add(31.7))).sub(0.5);
  const g = p
    .div(size)
    .add(seed * 13.7)
    .add(noise2(p.mul(0.29 / size)).mul(1.5))
    .add(noise2(p.mul(1.1 / size)).mul(0.5));
  const rough = valueNoise2D(p.mul(4.3 / size)).sub(0.5);
  const base = floor(g.sub(0.5));
  let top: Node<'float'> = float(0.0);
  let slope: Node<'vec2'> = vec2(0.0);
  let id: Node<'float'> = float(0.0);
  for (const [i, j] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
    const cell = base.add(vec2(i, j));
    const r1 = hash21(cell.add(seed));
    const r2 = hash21(cell.add(seed + 37.2));
    const r3 = fract(r1.mul(57.13).add(r2.mul(11.9)));
    const d = g.sub(cell).sub(0.5).sub(vec2(r1, r2).sub(0.5).mul(0.7));
    const turn = r1.mul(17.0).add(r2.mul(5.0));
    const c = cos(turn);
    const s = sin(turn);
    const big = r3.mul(r3).mul(0.55).add(0.5); // a few large, most small
    const long = big.mul(0.68);
    const wide = big.mul(fract(r1.mul(7.31)).mul(0.24).add(0.36));
    const q = vec2(d.x.mul(c).add(d.y.mul(s)).div(long), d.y.mul(c).sub(d.x.mul(s)).div(wide));
    const dome = float(1.0).sub(dot(q, q)).sub(rough.mul(0.75));
    // Some lie on top of others, one in six is not there.
    const height = dome.mul(fract(r2.mul(5.77)).mul(0.6).add(0.7)).mul(step(0.16, fract(r2.mul(23.3))));
    const wins = step(top, height);
    top = mix(top, height, wins);
    id = mix(id, fract(r1.add(r2).mul(9.17)), wins);
    const lean = vec2(q.x.mul(c).div(long).sub(q.y.mul(s).div(wide)), q.x.mul(s).div(long).add(q.y.mul(c).div(wide)));
    slope = mix(slope, lean, wins);
  }
  return { height: top, slope, id };
}

/** Shingle: cobbles towards the cliff, smaller stones and grit towards the water. */
export function shingleBeach(o: {
  /** 0-1: how much of the pixel is beach. */
  shown: Node<'float'>;
  sand: Node<'vec3'>;
  /** Light and dark of a rock scan, about 1 on average: the grain of every stone. */
  grain: Node<'float'>;
  wPos: Node<'vec3'>;
  camDist: Node<'float'>;
}): { albedo: Node<'vec3'>; normal: Node<'vec3'> } {
  const [albedo, normal] = onlyWhere(
    o.shown,
    () => ({ sand: o.sand.toVar(), grain: o.grain.toVar(), wPos: o.wPos, camDist: o.camDist.toVar() }),
    layStones,
  );
  return { albedo, normal };
}

function layStones(o: { sand: Node<'vec3'>; grain: Node<'float'>; wPos: Node<'vec3'>; camDist: Node<'float'> }): Three {
  const { sand, grain, wPos, camDist } = o;
  const px = pixelSize(camDist);
  const patches = valueNoise2D(wPos.xz.mul(0.06).add(vec2(3.3, 8.7)));
  const streaks = valueNoise2D(wPos.xz.mul(vec2(0.31, 0.27)).add(vec2(12.4, 0.9)));
  const coarse = shingleBankNode(wPos);

  // The same mix of stone as BeachStones: grey, slate, warm, rusty and white.
  const tone = (id: Node<'float'>): Node<'vec3'> => {
    const pick = (from: number, c: Node<'vec3'>, rest: Node<'vec3'>): Node<'vec3'> => mix(rest, c, step(from, id));
    const base = pick(
      0.95,
      vec3(0.42, 0.405, 0.37),
      pick(
        0.85,
        vec3(0.225, 0.152, 0.096),
        pick(0.64, vec3(0.262, 0.236, 0.202), pick(0.4, vec3(0.098, 0.101, 0.108), vec3(0.224, 0.227, 0.234))),
      ),
    );
    return base.mul(fract(id.mul(71.3)).mul(0.55).add(0.72));
  };
  const layer = (size: number, seed: number, cover: Node<'float'>) => {
    const st = stones(wPos.xz, size, seed);
    const there = step(fract(st.id.mul(17.3)), cover).mul(smoothstep(0.0, 0.14, st.height));
    // Rounded edges darken towards the gap.
    return { there, albedo: tone(st.id).mul(grain).mul(smoothstep(-0.1, 0.55, st.height).mul(0.7).add(0.38)), slope: st.slope };
  };

  const grit = mix(vec3(dot(sand, vec3(0.299, 0.587, 0.114))), sand, 0.4).mul(vec3(0.74, 0.71, 0.67));
  // What the stones average to once they are too small to tell apart.
  let albedo: Node<'vec3'> = mix(grit, vec3(0.2, 0.193, 0.182), coarse.mul(0.4).add(0.26))
    .mul(mix(float(0.84), float(1.14), patches))
    .mul(mix(float(0.92), float(1.08), streaks));
  // Every storm sorts the stones by size and leaves them in steps along the shore.
  const level = wPos.y.add(patches.sub(0.5).mul(1.3)).add(streaks.sub(0.5).mul(0.5));
  const steps = valueNoise2D(vec2(level.mul(2.3), wPos.x.add(wPos.z).mul(0.021))).mul(0.65).add(valueNoise2D(vec2(level.mul(6.7), wPos.x.sub(wPos.z).mul(0.05))).mul(0.35));
  const mottle = valueNoise2D(wPos.xz.mul(1.9)).mul(0.5).add(valueNoise2D(wPos.xz.mul(4.7).add(3.3)).mul(0.5));
  albedo = albedo.mul(smoothstep(0.22, 0.74, steps).mul(0.52).add(0.68)).mul(mottle.mul(0.5).add(0.75));
  let slope: Node<'vec2'> = vec2(0.0);
  const lay = (l: ReturnType<typeof layer>, seen: Node<'float'>): void => {
    albedo = mix(albedo, l.albedo, l.there.mul(seen));
    slope = mix(slope, l.slope.mul(0.3), l.there.mul(seen));
  };
  const plain = albedo;
  const beyond = (reach: number): Node<'float'> => smoothstep(reach * 0.78, reach * 0.97, camDist);
  const gravel = smoothstep(0.02, 0.007, px);
  albedo = mix(albedo, grit.mul(0.6), gravel.mul(0.8));
  lay(layer(0.05, 9, coarse.mul(0.25).add(0.7)), gravel);
  lay(layer(0.13, 5, coarse.mul(0.35).add(0.6)), smoothstep(0.047, 0.018, px).mul(beyond(PEBBLE_REACH)));
  lay(layer(0.34, 1, coarse.mul(0.78)), smoothstep(0.12, 0.045, px).mul(beyond(STONE_REACH)));
  // From the cliff top the beach is one tone: leave the stones out altogether.
  const drawn = onlyWhere(smoothstep(118.0, 112.0, camDist), () => null, () => [albedo, vec3(slope.x, float(0.0), slope.y), vec3(1.0)]);
  const painted = step(camDist, 112.0);
  // Seaweed: up close its ribbons lie on top (Driftline.ts) and this is the wet mush under them.
  const fibres = valueNoise2D(wPos.xz.mul(5.1)).mul(0.5).add(valueNoise2D(wPos.xz.mul(vec2(19.0, 13.0))).mul(0.5));
  const torn = valueNoise2D(wPos.xz.mul(1.35).add(7.7)).mul(0.6).add(valueNoise2D(wPos.xz.mul(2.9).add(1.9)).mul(0.4));
  const weed = smoothstep(0.62, 1.02, wrackLineNode(wPos).mul(0.62).add(fibres.mul(0.3)).add(torn.mul(0.42)));
  const brown = mix(vec3(0.026, 0.016, 0.009), vec3(0.082, 0.052, 0.022), fibres);
  return [mix(mix(plain, drawn[0], painted), brown, weed.mul(0.8)), drawn[1].mul(painted).mul(weed.oneMinus()), vec3(1.0)];
}
