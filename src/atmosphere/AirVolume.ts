import { ClampToEdgeWrapping, type DirectionalLight, HalfFloatType, type HemisphereLight, LinearFilter, type PerspectiveCamera, RGBAFormat, Vector2, Vector3 } from 'three';
import {
  clamp,
  dot,
  exp,
  float,
  Fn,
  fract,
  If,
  instanceIndex,
  int,
  ivec2,
  ivec3,
  length,
  log,
  Loop,
  max,
  mix,
  normalize,
  pow,
  smoothstep,
  step,
  texture,
  texture3D,
  textureStore,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { type ComputeNode, Storage3DTexture, StorageTexture, type WebGPURenderer } from 'three/webgpu';
import { LIGHT } from '../core/device.js';
import { skyVisibilityAt } from '../lighting/skyVisibility.js';
import type { TerrainGPU } from '../terrain/TerrainGPU.js';
import { BANK_THICK, banksFor, uAirOn, uAirReach, uAirSky, uAirSun, uBanks, uFogDrift } from './air.js';
import type { AtmosphereUniforms } from './atmosphereParams.js';
import type { SkyShaderNodes } from './skyShader.js';
import { rainThickness, uRain, uRainTime } from './storm.js';

/** Cells across, down and into the distance. Those far away are deeper: each reaches some ten per cent further. */
const W = LIGHT ? 72 : 160;
const H = LIGHT ? 72 : 90;
const D = LIGHT ? 40 : 64;
/** Metres to the first cell. */
const NEAR = 1.6;
/** What is stored is this many times the real thing, which is too small for sixteen bits. */
const SCALE = 100;
/** Share of the new picture in each frame: some fifteen of them are averaged. */
const FRESH = 0.06;

/** Side of the map of the land, and the metres it covers (the same as `TerrainGPU`). */
const LAND = 256;
const LAND_SPAN = 920;

function volume(): Storage3DTexture {
  const t = new Storage3DTexture(W, H, D);
  t.format = RGBAFormat;
  t.type = HalfFloatType;
  t.minFilter = t.magFilter = LinearFilter;
  t.wrapS = t.wrapT = t.wrapR = ClampToEdgeWrapping;
  t.generateMipmaps = false;
  return t;
}

/**
 * The air in front of the camera, as a box of cells: how thick the fog and the rain are in each, and how much light gets
 * there. The sun is dimmed by the fog on its way and by the cliffs, so banks have a bright side and a dark one, and
 * shadows can be seen crossing them. Each frame looks at another point of every cell and they are averaged where the
 * cells were before (Wronski 2014; Hillaire 2015). Up to `uAirReach` metres; beyond it, `skyShader`.
 */
export class AirVolume {
  /** There is something in the air worth drawing. */
  public active = false;
  /** Where the wind has taken the banks of fog. */
  public readonly drift = uFogDrift.value;

  private readonly cells = volume();
  private readonly history = volume();
  private readonly air = volume();
  private readonly land: StorageTexture;

  private readonly uEye = uniform(new Vector3());
  /** To the edge of the picture at a metre: right, up; and straight ahead. */
  private readonly uRight = uniform(new Vector3(1, 0, 0));
  private readonly uUp = uniform(new Vector3(0, 1, 0));
  private readonly uAhead = uniform(new Vector3(0, 0, -1));
  private readonly uWasEye = uniform(new Vector3());
  private readonly uWasRight = uniform(new Vector3(1, 0, 0));
  private readonly uWasUp = uniform(new Vector3(0, 1, 0));
  private readonly uWasAhead = uniform(new Vector3(0, 0, -1));
  private readonly uFresh = uniform(1);
  private readonly uJitter = uniform(new Vector3(0.5, 0.5, 0.5));
  private readonly uLandSun = uniform(new Vector3(0, 1, 0));
  /** Metres that the rain leans for each one it falls, and how far its sheets have walked. */
  private readonly uLean = uniform(new Vector2());
  private readonly uRainDrift = uniform(new Vector2());

  private readonly look: ComputeNode;
  private readonly gather: ComputeNode;
  private readonly survey: ComputeNode;

  private frame = 0;
  private known = false;
  private landKey = '';
  private readonly landSun = new Vector3();
  private readonly base;
  private readonly fine;

  constructor(
    private readonly sky: SkyShaderNodes,
    private readonly uniforms: AtmosphereUniforms,
    terrain: TerrainGPU,
  ) {
    this.base = sky.clouds.textures.base3D;
    this.fine = sky.clouds.textures.detail3D;
    this.land = new StorageTexture(LAND, LAND);
    this.land.type = HalfFloatType;
    this.land.minFilter = this.land.magFilter = LinearFilter;
    this.land.generateMipmaps = false;
    this.survey = this.makeSurvey(terrain);
    this.look = this.makeLook();
    this.gather = this.makeGather();
  }

  /** x: height below which the land hides the sun; y: height of the land, softened over some sixty metres; z: as it is. */
  private landAt(xz: Node<'vec2'>): Node<'vec3'> {
    const at = xz.div(LAND_SPAN).add(0.5);
    return texture(this.land, at).level(float(0.0)).xyz;
  }

  /**
   * Fog (x) and rain (y) in the air at a point, per metre, and how light the rain is there (z). `ground`: from `landAt`.
   * `close`: with the wisps, which only show up close.
   */
  private density(p: Node<'vec3'>, ground: Node<'vec3'>, close: boolean): Node<'vec3'> {
    const { uSeaMist, uSeaMistHeight } = this.uniforms;
    const base = (at: Node<'vec3'>): Node<'vec4'> => texture3D(this.base, at, float(0.0)) as unknown as Node<'vec4'>;
    // The even mist that always lies on the sea (as in `skyShader`).
    const thin = uSeaMist.mul(0.0021).mul(exp(max(p.y, 0.0).negate().div(max(uSeaMistHeight, 1.0))));
    const fog = float(0.0).toVar();
    If(uBanks.greaterThan(0.001), () => {
      const q = p.sub(vec3(uFogDrift.x, 0.0, uFogDrift.z));
      const turn = uFogDrift.y;
      // Banks of a couple of hundred metres, and billows on them. Mean 0, spread 1.
      const broad = base(vec3(q.x.div(980.0), p.y.add(turn).div(620.0), q.z.div(980.0))).x.sub(0.223).div(0.169);
      // And wide stretches with more of them or hardly any.
      const wide = base(vec3(q.x.div(3300.0).add(0.31), 0.43, q.z.div(3300.0).add(0.17))).z.sub(0.461).div(0.173);
      const billow = base(vec3(q.x, p.y.mul(1.35).add(turn.mul(1.7)), q.z).div(210.0)).y.sub(0.461).div(0.172);
      // They lie on the sea and climb over the land that stands in their way.
      const top = broad.mul(12.0).add(wide.mul(7.0)).add(32.0).add(ground.y.mul(0.92));
      const under = clamp(top.sub(p.y).div(23.0), -3.0, 1.0);
      const shape = under.add(broad.mul(0.8)).add(wide.mul(0.4)).add(billow.mul(0.5)).toVar();
      if (close) {
        If(shape.greaterThan(-0.6).and(shape.lessThan(2.2)), () => {
          const wisp = texture3D(this.fine, vec3(q.x, p.y.mul(1.2).add(turn.mul(2.6)), q.z).div(58.0), float(0.0)).w.sub(0.46).div(0.118);
          shape.addAssign(wisp.mul(0.27));
        });
      }
      // Next to the ground, which is a little warmer, it thins out.
      const lifted = smoothstep(-2.0, 24.0, p.y.sub(max(ground.z, 0.0))).mul(0.5).add(0.5);
      // Between one bank and the next the air is not clear either.
      const between = smoothstep(-0.6, 1.0, under).mul(0.0017);
      fog.assign(smoothstep(0.55, 2.25, shape).mul(lifted).mul(BANK_THICK).add(between).mul(uBanks));
    });

    const rain = float(0.0).toVar();
    const bright = float(1.0).toVar();
    If(uRain.greaterThan(0.004), () => {
      // It comes down in sheets that lean with the wind and walk with it.
      const lean = this.uLean.mul(p.y);
      const at = p.xz.add(lean).sub(this.uRainDrift);
      const sheets = base(vec3(at.x.div(860.0), uRainTime.mul(0.002), at.y.div(860.0))).x.div(0.223);
      const folds = base(vec3(at.x.div(270.0), uRainTime.mul(0.006).add(p.y.mul(0.0009)), at.y.div(270.0))).y.div(0.461);
      const thick = sheets.mul(0.72).add(folds.mul(folds).mul(0.45)).add(0.02).toVar();
      // Little light gets through the thick ones: they hang dark against the brighter gaps.
      bright.assign(mix(float(1.2), float(0.66), smoothstep(0.35, 2.1, thick)));
      // What the drops throw up where they land, and rags of cloud at the height of the hills.
      const spray = exp(max(p.y.sub(max(ground.z, 0.0)), 0.0).div(-1.1)).mul(uRain).mul(0.01);
      const rags = smoothstep(46.0, 150.0, p.y.sub(ground.y.mul(0.35)).add(folds.sub(1.0).mul(34.0))).mul(folds).mul(0.0028);
      rain.assign(rainThickness().mul(thick).mul(thick.mul(0.2).add(0.8)).add(uRain.mul(rags.add(spray))));
    });
    return vec3(thin.add(fog), rain, bright);
  }

  private makeSurvey(terrain: TerrainGPU): ComputeNode {
    return Fn(() => {
      const i = int(instanceIndex);
      const col = i.mod(int(LAND));
      const row = i.div(int(LAND));
      const xz = vec2(float(col), float(row)).add(0.5).div(LAND).sub(0.5).mul(LAND_SPAN).toVar();
      const height = (at: Node<'vec2'>): Node<'float'> => max(terrain.sampleGroundHeightAtWorldXZ(at), 0.0);
      const own = height(xz).toVar();
      // How high the land in the way of the sun reaches over this point.
      const flat = max(length(this.uLandSun.xz), 0.001);
      const dir = this.uLandSun.xz.div(flat);
      const rise = max(this.uLandSun.y, 0.01).div(flat);
      const hidden = float(-20.0).toVar();
      Loop({ start: 0, end: 72, type: 'int' }, ({ i: k }) => {
        const away = pow(float(k).add(0.5).div(72.0), 1.4).mul(560.0);
        hidden.assign(max(hidden, height(xz.add(dir.mul(away))).sub(rise.mul(away))));
      });
      const soft = own.mul(0.2).toVar();
      Loop({ start: 0, end: 16, type: 'int' }, ({ i: k }) => {
        const a = float(k).mul(2.39996);
        const r = pow(float(k).add(0.5).div(16.0), 0.5).mul(62.0);
        soft.addAssign(height(xz.add(vec2(a.cos(), a.sin()).mul(r))).mul(0.05));
      });
      textureStore(this.land, ivec2(col, row), vec4(hidden, soft, own, 1.0)).toWriteOnly();
    })().compute(LAND * LAND);
  }

  /** Depth (straight ahead, m) of the edge of a slice. */
  private depthOf(slice: Node<'float'>): Node<'float'> {
    return pow(uAirReach.div(NEAR), slice.div(D)).mul(NEAR);
  }

  private makeLook(): ComputeNode {
    const sun = this.uniforms.uSunDir;
    return Fn(() => {
      const i = int(instanceIndex);
      const x = i.mod(int(W));
      const y = i.div(int(W)).mod(int(H));
      const k = i.div(int(W * H));
      const cell = vec3(float(x), float(y), float(k)).toVar();

      // Another point of the cell each time, and not the same one as its neighbours.
      const own = fract(dot(cell.xy, vec2(0.06711056, 0.00583715)).mul(52.9829189)).toVar();
      const at = vec3(this.uJitter.x, this.uJitter.y, fract(this.uJitter.z.add(own)));
      const place = (point: Node<'vec3'>): Node<'vec3'> => {
        const flat = point.xy.div(vec2(W, H)).mul(2.0).sub(1.0);
        const ray = this.uRight.mul(flat.x).add(this.uUp.mul(flat.y.negate())).add(this.uAhead);
        return this.uEye.add(ray.mul(this.depthOf(point.z)));
      };
      const p = place(cell.add(at)).toVar();
      const toPoint = p.sub(this.uEye);
      const dir = normalize(toPoint).toVar();
      const ground = this.landAt(p.xz).toVar();

      const there = this.density(p, ground, true).toVar();
      const seen = vec4(0.0).toVar();
      If(there.x.add(there.y).greaterThan(0.000001), () => {
        const open = skyVisibilityAt(p).toVar();
        // Fog between this point and the sun, and above it.
        const tau = float(0.0).toVar();
        const swing = at.z.mul(0.5).add(0.75);
        for (const [far, thick] of [[7, 13], [22, 21], [52, 42], [115, 80]] as const) {
          const q = p.add(sun.mul(swing.mul(far)));
          tau.addAssign(this.density(q, this.landAt(q.xz), false).x.mul(thick));
        }
        const over = this.density(p.add(vec3(0.0, 16.0, 0.0)), ground, false).x.mul(34.0);
        // The cliffs, with a soft edge, and the clouds.
        const lit = smoothstep(ground.x.sub(3.0), ground.x.add(5.0), p.y)
          .mul(this.sky.computeCloudShadow(p))
          .mul(step(0.0, sun.y));
        // Droplets throw light forwards; what has bounced about in the fog comes out more evenly and gets further in.
        const c = dot(dir, sun).toVar();
        const lobe = (g: number): Node<'float'> => float((1 - g * g) / (4 * Math.PI)).div(pow(max(float(1 + g * g).sub(c.mul(2 * g)), 0.0025), 1.5));
        const sunlight = lobe(0.76).mul(exp(tau.negate()))
          .add(lobe(0.42).mul(exp(tau.mul(-0.42))).mul(0.62))
          .add(lobe(0.12).mul(exp(tau.mul(-0.16))).mul(0.5))
          .mul(lit.mul(0.86).add(open.mul(0.14)));
        const skylight = open.mul(exp(over.mul(-0.75)).mul(0.55).add(0.45));
        const lowest = smoothstep(-1.5, 0.5, p.y);
        const falling = there.y.mul(smoothstep(0.12, 0.45, open));
        // How much light is stopped, and what is thrown back of the sun, of the sky by the fog and of the sky by the rain.
        seen.assign(vec4(there.x.add(falling), there.x.mul(sunlight), there.x.mul(skylight), falling.mul(open).mul(there.z)).mul(SCALE).mul(lowest));
      });

      // Where the middle of this cell was in the last picture.
      const middle = place(cell.add(0.5)).sub(this.uWasEye).toVar();
      const deep = dot(middle, this.uWasAhead).toVar();
      const was = vec3(
        dot(middle, this.uWasRight).div(dot(this.uWasRight, this.uWasRight)).div(deep).mul(0.5).add(0.5),
        dot(middle, this.uWasUp).div(dot(this.uWasUp, this.uWasUp)).div(deep).mul(-0.5).add(0.5),
        log(max(deep, 0.01).div(NEAR)).div(log(uAirReach.div(NEAR))),
      ).toVar();
      const inside = step(0.05, deep)
        .mul(step(0.0, was.x)).mul(step(was.x, 1.0))
        .mul(step(0.0, was.y)).mul(step(was.y, 1.0))
        .mul(step(was.z, 1.0));
      const before = texture3D(this.history, was, float(0.0));
      const fresh = mix(float(1.0), this.uFresh, inside);
      textureStore(this.cells, ivec3(x, y, k), mix(before, seen, fresh)).toWriteOnly();
    })().compute(W * H * D);
  }

  private makeGather(): ComputeNode {
    return Fn(() => {
      const i = int(instanceIndex);
      const x = i.mod(int(W));
      const y = i.div(int(W));
      const flat = vec2(float(x), float(y)).add(0.5).div(vec2(W, H)).mul(2.0).sub(1.0);
      const ray = this.uRight.mul(flat.x).add(this.uUp.mul(flat.y.negate())).add(this.uAhead).toVar();
      const dir = normalize(ray).toVar();
      const light = this.sky.airLight(dir);
      const fogLit = light.fog.toVar();
      const rainLit = light.rain.toVar();
      const long = length(ray);

      const through = float(1.0).toVar();
      const glow = vec3(0.0).toVar();
      Loop({ start: 0, end: D, type: 'int' }, ({ i: k }) => {
        const c = texture3D(this.cells, ivec3(x, y, k), int(0)).setSampler(false) as unknown as Node<'vec4'>;
        const cell = vec4(c).toVar();
        const deep = this.depthOf(float(k).add(1.0)).sub(k.equal(int(0)).select(float(0.0), this.depthOf(float(k)))).mul(long);
        const thick = cell.x.div(SCALE);
        const passes = exp(thick.mul(deep).negate());
        const source = uAirSun.mul(cell.y).add(fogLit.mul(cell.z)).add(rainLit.mul(cell.w)).div(SCALE);
        glow.addAssign(source.div(max(thick, 0.0000001)).mul(passes.oneMinus()).mul(through));
        through.mulAssign(passes);
        textureStore(this.air, ivec3(x, y, k), vec4(glow, through)).toWriteOnly();
        textureStore(this.history, ivec3(x, y, k), cell).toWriteOnly();
      });
    })().compute(W * H);
  }

  /**
   * Lays the air over a picture. `deep`: metres straight ahead to what each pixel shows, or beyond the reach of the volume
   * for the sky. `uv`: from the top left corner.
   */
  public over(colour: Node<'vec3'>, uv: Node<'vec2'>, deep: Node<'float'>): Node<'vec3'> {
    const slice = log(max(deep, 0.01).div(NEAR)).div(log(uAirReach.div(NEAR))).mul(D).toVar();
    const near = clamp(slice, 0.0, 1.0);
    const into = clamp(slice.sub(0.5), 0.0, D - 0.5).div(D);
    // The cells are coarse: read as a smooth surface through them (cubic B-spline), or their edges would show.
    const grid = uv.mul(vec2(W, H)).sub(0.5).toVar();
    const f = fract(grid).toVar();
    const whole = grid.sub(f);
    const g = f.oneMinus();
    const w0 = g.mul(g).mul(g).div(6.0);
    const w1 = f.mul(f).mul(f.mul(0.5).sub(1.0)).add(2.0 / 3.0);
    const w2 = g.mul(g).mul(g.mul(0.5).sub(1.0)).add(2.0 / 3.0);
    const w3 = f.mul(f).mul(f).div(6.0);
    const [s0, s1] = [w0.add(w1).toVar(), w2.add(w3).toVar()];
    const a0 = whole.add(w1.div(s0)).sub(0.5).div(vec2(W, H)).toVar();
    const a1 = whole.add(w3.div(s1)).add(1.5).div(vec2(W, H)).toVar();
    const read = (x: Node<'float'>, y: Node<'float'>): Node<'vec4'> => texture3D(this.air, vec3(x, y, into), float(0.0)) as unknown as Node<'vec4'>;
    const air = read(a0.x, a0.y).mul(s0.x).add(read(a1.x, a0.y).mul(s1.x)).mul(s0.y)
      .add(read(a0.x, a1.y).mul(s0.x).add(read(a1.x, a1.y).mul(s1.x)).mul(s1.y))
      .toVar();
    return colour.mul(mix(float(1.0), air.w, near)).add(air.xyz.mul(near));
  }

  /** Without the effects over the picture there is nobody to lay it: `skyShader` draws all the mist then. */
  public off(): void {
    this.active = this.known = false;
    uAirOn.value = 0;
  }

  /** Once per frame, before the picture. `passes`: seconds that go by in the scene. `revision` changes with the land. */
  public update(
    renderer: WebGPURenderer,
    camera: PerspectiveCamera,
    dt: number,
    passes: number,
    revision: number,
    seaMist: number,
    sun: DirectionalLight,
    throughFog: number,
    sky: HemisphereLight,
    wind: Vector2,
    windSpeed: number,
  ): void {
    const wanted = banksFor(seaMist);
    const pace = 1 - Math.exp(-dt / 2.4);
    uBanks.value += (wanted - uBanks.value) * (this.known ? pace : 1);
    if (Math.abs(wanted - uBanks.value) < 0.004) uBanks.value = wanted;
    this.active = uBanks.value > 0.002 || (uRain.value as number) > 0.004;
    uAirOn.value = this.active ? 1 : 0;
    if (!this.active) {
      this.known = false;
      this.frame = 0;
      return;
    }

    // Fog walks in at a couple of metres a second, and turns over as it goes.
    const pull = (0.9 + 2.6 * windSpeed) * passes;
    uFogDrift.value.x += wind.x * pull;
    uFogDrift.value.z += wind.y * pull;
    uFogDrift.value.y = (uRainTime.value as number) * 0.32;
    this.uRainDrift.value.x += wind.x * (3 + 7 * windSpeed) * passes;
    this.uRainDrift.value.y += wind.y * (3 + 7 * windSpeed) * passes;
    this.uLean.value.copy(wind).multiplyScalar(0.13 + 0.5 * windSpeed);

    const tall = Math.tan((camera.fov * Math.PI) / 360);
    const wide = tall * camera.aspect;
    this.uWasEye.value.copy(this.uEye.value);
    this.uWasRight.value.copy(this.uRight.value);
    this.uWasUp.value.copy(this.uUp.value);
    this.uWasAhead.value.copy(this.uAhead.value);
    const m = camera.matrixWorld.elements;
    this.uEye.value.set(m[12], m[13], m[14]);
    this.uRight.value.set(m[0], m[1], m[2]).multiplyScalar(wide);
    this.uUp.value.set(m[4], m[5], m[6]).multiplyScalar(tall);
    this.uAhead.value.set(-m[8], -m[9], -m[10]);

    const cut = !this.known || this.uEye.value.distanceTo(this.uWasEye.value) > 25;
    if (cut) this.frame = 0;
    this.frame++;
    // The first pictures after a cut count for more, or one would see the fog settle.
    this.uFresh.value = Math.max(FRESH, 1 / this.frame);
    const n = this.frame;
    this.uJitter.value.set((0.5 + n * 0.7548777) % 1, (0.5 + n * 0.5698403) % 1, (0.5 + n * 0.6180340) % 1);
    uAirSun.value.copy(sun.color).multiplyScalar(sun.intensity / throughFog);
    uAirSky.value.copy(sky.color).multiplyScalar(sky.intensity / Math.PI);

    const key = `${revision}`;
    if (key !== this.landKey || this.landSun.distanceToSquared(this.uniforms.uSunDir.value) > 0.00002) {
      this.landKey = key;
      this.landSun.copy(this.uniforms.uSunDir.value);
      this.uLandSun.value.copy(this.uniforms.uSunDir.value);
      renderer.compute(this.survey);
    }
    // One look is grainy: a few in a row after a cut.
    const turns = cut ? 6 : 1;
    for (let t = 0; t < turns; t++) {
      if (t > 0) {
        this.frame++;
        this.uFresh.value = 1 / this.frame;
        this.uJitter.value.set((0.5 + this.frame * 0.7548777) % 1, (0.5 + this.frame * 0.5698403) % 1, (0.5 + this.frame * 0.618034) % 1);
        this.uWasEye.value.copy(this.uEye.value);
        this.uWasRight.value.copy(this.uRight.value);
        this.uWasUp.value.copy(this.uUp.value);
        this.uWasAhead.value.copy(this.uAhead.value);
      }
      renderer.compute(this.look);
      renderer.compute(this.gather);
    }
    this.known = true;
  }
}
