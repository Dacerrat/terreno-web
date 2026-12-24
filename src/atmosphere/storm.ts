import { shared } from '../core/shared.js';
import { Color, Vector3 } from 'three';
import { cameraPosition, clamp, cos, dot, exp, exp2, float, floor, Fn, fract, If, length, log2, max, mix, normalize, sin, smoothstep, step, vec2, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { hash21, valueNoise2D } from '../terrain/cliffGeology.js';
import { onlyWhere } from '../terrain/onlyWhere.js';

/** How hard it rains, 0-1. */
export const uRain = shared(0);
/** Light that falling rain takes away on average, per metre: some two kilometres of view, and one in the worst downpour. */
export const rainThickness = (): Node<'float'> => uRain.mul(uRain.pow(4.0).mul(0.0012).add(uRain.mul(0.001)).add(0.0007));
/** How soaked everything under the open sky is, and how full the hollows are, 0-1. They lag behind the rain. */
export const uWet = shared(0);
export const uPools = shared(0);
/** Seconds on the clock of the scene. */
export const uRainTime = shared(0);
/** Light of the lightning at this moment (colour times strength, 0 between flashes) and where in the sky it is. */
export const uFlash = shared(new Color(0, 0, 0));
export const uFlashDir = shared(new Vector3(0, 0.4, -1).normalize());

let begun = false;

/**
 * Follows the weather. `rain`: 0-1 falling. Everything is soaked within seconds of a downpour, and takes far longer to dry
 * than to get wet. `still`: for captures, which see how it all ends up.
 */
export function updateStorm(rain: number, time: number, dt: number, still = false): void {
  uRainTime.value = time;
  const at = (u: { value: number }, target: number, up: number, down: number): void => {
    const pace = target > u.value ? up : down;
    u.value = !begun || still ? target : u.value + (target - u.value) * (1 - Math.exp(-dt / pace));
    if (Math.abs(target - u.value) < 0.002) u.value = target;
  };
  at(uRain, rain, 0.9, 1.4);
  const falls = uRain.value;
  at(uWet, falls > 0.01 ? 1 : 0, 9 - 7 * Math.sqrt(falls), 22);
  at(uPools, falls > 0.01 ? 0.35 + 0.65 * falls : 0, 12 - 8 * falls, 34);
  begun = true;
}

/** What the drops do to still water: rings that open and die away. Slope of the surface; one is a drop in twenty. */
export const rainRings = Fn(([xz, amount]: [Node<'vec2'>, Node<'float'>]) => {
  const slope = vec2(0.0).toVar();
  for (const [size, period, turn] of [[0.34, 0.62, 0.0], [0.47, 0.81, 2.1], [0.71, 1.07, 4.4]] as const) {
    const g = vec2(xz.x.mul(Math.cos(turn)).sub(xz.y.mul(Math.sin(turn))), xz.x.mul(Math.sin(turn)).add(xz.y.mul(Math.cos(turn)))).div(size);
    const cell = floor(g);
    const phase = uRainTime.div(period).add(hash21(cell).mul(7.0));
    const drop = cell.add(floor(phase).mod(311.0).mul(1.7));
    const t = fract(phase);
    const luck = vec2(hash21(drop.add(3.1)), hash21(drop.add(17.9)));
    const d = g.sub(cell).sub(0.5).sub(luck.sub(0.5).mul(0.44)).mul(size);
    const r = max(length(d), 0.0005);
    const front = t.mul(size * 0.36);
    // A few crests just behind the front, two or three centimetres apart.
    const crests = sin(r.sub(front).mul(170.0)).mul(exp(r.sub(front).div(0.026).pow(2.0).negate()));
    const strength = t.oneMinus().mul(t.oneMinus()).mul(smoothstep(0.0, 0.06, t)).mul(step(luck.x.mul(0.7).add(luck.y.mul(0.3)), amount));
    const back = d.div(r).mul(crests).mul(strength);
    slope.addAssign(vec2(back.x.mul(Math.cos(turn)).add(back.y.mul(Math.sin(turn))), back.y.mul(Math.cos(turn)).sub(back.x.mul(Math.sin(turn)))));
  }
  return slope;
});

/**
 * Drops bursting on whatever they hit: how much white water there is at a point of a surface, 0-1. Each one throws up a tuft
 * of droplets a couple of centimetres high that is gone in a tenth of a second, so what a pixel sees is looked for at three
 * heights over the surface, along the way to the eye. From a few metres on only the brightest points are left.
 */
export const rainSplashes = Fn(([at, away, amount]: [Node<'vec3'>, Node<'float'>, Node<'float'>]) => {
  const white = float(0.0).toVar();
  const toEye = normalize(cameraPosition.sub(at));
  const grade = toEye.xz.div(max(toEye.y, 0.12)).toVar();
  /** One drop after another in each cell of a grid: where the last one fell, seconds since then, and its luck. */
  const falls = (q: Node<'vec2'>, size: Node<'float'>, period: number, turn: number) => {
    const g = vec2(q.x.mul(Math.cos(turn)).sub(q.y.mul(Math.sin(turn))), q.x.mul(Math.sin(turn)).add(q.y.mul(Math.cos(turn)))).div(size);
    const cell = floor(g);
    const phase = uRainTime.div(period).add(hash21(cell.add(turn)).mul(9.0));
    const drop = cell.add(floor(phase).mod(293.0).mul(1.31));
    const luck = vec2(hash21(drop.add(5.3)), hash21(drop.add(23.7)));
    const off = g.sub(cell).sub(0.5).sub(luck.sub(0.5).mul(0.62)).mul(size);
    return { off, since: fract(phase).mul(period), luck, there: step(fract(luck.x.mul(7.3).add(luck.y.mul(3.1))), amount) };
  };
  If(away.lessThan(9.0), () => {
    const near = smoothstep(9.0, 5.0, away);
    for (const h of [0.002, 0.011, 0.023]) {
      const q = at.xz.add(grade.mul(h));
      for (const [size, period, turn] of [[0.083, 0.37, 0.4], [0.127, 0.53, 1.9]] as const) {
        const { off, since, luck, there } = falls(q, float(size), period, turn);
        const t = since.div(luck.x.mul(0.06).add(0.08));
        // A few big drops among many small ones, each thrown to a side of its own.
        const big = luck.y.mul(luck.y).mul(1.1).add(0.45);
        const thrown = off.sub(vec2(luck.x, luck.y).sub(0.5).mul(t).mul(0.016 + h * 0.7));
        const d = length(thrown).div(big);
        const wide = t.mul(0.013).add(0.0035).add(h * 0.3);
        // Not a ring nor a disc, but beads of water here and there.
        const beads = smoothstep(0.42, 0.78, valueNoise2D(off.mul(290.0).add(luck.mul(97.0)).add(h * 900.0)));
        const reach = smoothstep(t.mul(3.4).mul(t.oneMinus()).mul(0.03).mul(big).add(0.003), 0.0, h);
        const tuft = exp(d.div(wide).pow(2.0).mul(-0.8)).mul(beads.mul(1.15).add(0.06)).mul(reach).mul(t.oneMinus());
        const hit = exp(length(off).div(0.0045).pow(2.0).negate()).mul(smoothstep(0.3, 0.0, t)).mul(h < 0.01 ? 0.8 : 0.0);
        white.addAssign(tuft.add(hit).mul(step(t, 1.0)).mul(there).mul(near));
      }
    }
  });
  // Sparkles: one or two pixels each, whatever the distance, a few here and hardly any there.
  const some = valueNoise2D(at.xz.mul(0.31).add(uRainTime.mul(1.7))).mul(0.5).add(0.06).mul(amount).toVar();
  const step2 = exp2(floor(log2(max(away.div(3.0), 1.0))));
  for (const [size, turn] of [[0.1, 0.9], [0.137, 2.6]] as const) {
    const { off, since, luck, there } = falls(at.xz, step2.mul(size), 0.31, turn);
    const long = grade.x.abs().add(grade.y.abs()).mul(0.16).add(1.0);
    const dot_ = exp(length(off).div(max(away.mul(0.00085).mul(long), 0.0035)).pow(2.0).negate());
    const lucky = step(fract(luck.x.mul(11.7).add(luck.y.mul(5.9))), some);
    white.addAssign(dot_.mul(smoothstep(0.1, 0.02, since)).mul(there).mul(lucky).mul(luck.y.mul(luck.y).mul(0.85).add(0.15)).mul(smoothstep(3.0, 6.0, away)).mul(smoothstep(80.0, 30.0, away)));
  }
  return clamp(white, 0.0, 1.0);
});

export interface Soaked {
  albedo: Node<'vec3'>;
  rough: Node<'float'>;
  /** Water standing in a hollow, 0-1. */
  pool: Node<'float'>;
  /** Film of water on the rest, 0-1. */
  film: Node<'float'>;
  /** Rings on the pools: add to the normal once it has been levelled. */
  tilt: Node<'vec3'>;
}

/**
 * Rain on the ground and on rock. Water fills the pores, and what gets into them comes out less: wet stone, earth and
 * sand are darker and deeper in colour. Over it a film mirrors the sky, runs down the walls in rills and gathers in the
 * hollows of flat ground.
 */
export function soak(o: {
  albedo: Node<'vec3'>;
  rough: Node<'float'>;
  wPos: Node<'vec3'>;
  /** Of the surface as a whole, without its grain. */
  normal: Node<'vec3'>;
  /** Share of the sky it sees: none of this inside a cave. */
  open: Node<'float'>;
  /** 0-1: how much it drinks. Rock little, sand and earth a lot. */
  porous: Node<'float'>;
  /** 0-1: whether water can stand on it. It sinks between pebbles, and nobody sees it under grass. */
  holds: Node<'float'>;
  camDist: Node<'float'>;
  /** Up close: rills and rings. */
  near: boolean;
}): Soaked {
  const [colour, water, rings] = onlyWhere(
    uWet,
    () => ({ albedo: o.albedo.toVar(), rough: o.rough.toVar(), porous: o.porous.toVar(), holds: o.holds.toVar(), camDist: o.camDist.toVar() }),
    ({ albedo, rough, porous, holds, camDist }) => {
      const { wPos, normal, open } = o;
      const xz = wPos.xz;
      const broad = valueNoise2D(xz.mul(0.31).add(vec2(4.7, 19.2))).toVar();
      const fine = valueNoise2D(xz.mul(1.9).add(wPos.y.mul(0.7))).toVar();
      // It neither gets wet nor dries evenly.
      const patch = broad.mul(0.55).add(fine.mul(0.45)).mul(0.72);
      const reached = smoothstep(0.1, 0.32, open).mul(smoothstep(-0.6, -0.1, normal.y));
      const wet = smoothstep(patch, patch.add(0.28), uWet).mul(reached).toVar();

      const level = smoothstep(0.93, 0.985, normal.y);
      const hollow = broad.mul(0.62).add(fine.mul(0.38));
      const brim = uPools.mul(-0.56).add(1.0);
      // At the foot of a wall, or seen from far off, one would mirror a sky that is not there.
      const clear = smoothstep(0.5, 0.82, open).mul(smoothstep(95.0, 45.0, camDist));
      const pool = smoothstep(brim, brim.add(0.07), hollow).mul(level).mul(holds).mul(wet).mul(clear).toVar();

      const film = wet.mul(porous.mul(-0.72).add(1.0)).toVar();
      const running = float(0.0).toVar();
      if (o.near) {
        const steep = smoothstep(0.72, 0.42, normal.y).mul(smoothstep(70.0, 30.0, camDist));
        If(steep.mul(uRain).greaterThan(0.01), () => {
          const strand = valueNoise2D(xz.mul(2.7).add(vec2(sin(wPos.y.mul(0.9)).mul(0.22), cos(wPos.y.mul(0.7)).mul(0.22))));
          const pulse = valueNoise2D(vec2(strand.mul(23.0), wPos.y.mul(0.85).add(uRainTime.mul(2.1))));
          running.assign(smoothstep(0.52, 0.74, strand).mul(pulse.mul(0.7).add(0.3)).mul(steep).mul(wet).mul(uRain));
        });
      }

      const drunk = albedo.mul(mix(float(0.66), float(0.5), porous));
      const deeper = max(mix(vec3(dot(drunk, vec3(0.2126, 0.7152, 0.0722))), drunk, 1.18), vec3(0.0));
      const damp = mix(albedo, deeper, wet);
      const smooth = mix(rough, mix(float(0.19), float(0.6), porous).add(fine.mul(0.13)), wet);
      const ring = vec2(0.0).toVar();
      if (o.near) {
        If(pool.mul(smoothstep(26.0, 14.0, camDist)).greaterThan(0.02), () => {
          ring.assign(rainRings(xz, uRain.mul(0.95)).mul(smoothstep(26.0, 9.0, camDist)).mul(0.34));
        });
      }
      // White water where the drops burst.
      const burst = float(0.0).toVar();
      if (o.near) {
        const upwards = smoothstep(0.2, 0.75, normal.y).mul(reached);
        If(uRain.mul(upwards).mul(smoothstep(60.0, 40.0, camDist)).greaterThan(0.01), () => {
          burst.assign(rainSplashes(wPos, camDist, uRain).mul(upwards));
        });
      }
      const splashed = (c: Node<'vec3'>): Node<'vec3'> => mix(c, vec3(0.82, 0.85, 0.87), burst.mul(0.85));
      return [
        splashed(mix(damp, damp.mul(0.5), pool)),
        vec3(mix(mix(mix(smooth, float(0.15), running), float(0.035), pool), float(0.6), burst), pool, clamp(film.add(running), 0.0, 1.0)),
        vec3(ring.x, 0.0, ring.y).mul(pool),
      ];
    },
  );
  const some = step(0.004, uWet);
  return {
    albedo: mix(o.albedo, colour, some),
    rough: mix(o.rough, water.x, some),
    pool: water.y,
    film: water.z,
    tilt: rings.mul(some),
  };
}
