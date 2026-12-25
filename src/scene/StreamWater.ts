import { BufferAttribute, BufferGeometry, Color, type DirectionalLight, DoubleSide, Group, type HemisphereLight, InstancedBufferAttribute, type Light, Mesh, Sprite, type Texture, type Vector2 } from 'three';
import {
  attribute,
  cameraFar,
  cameraNear,
  cameraPosition,
  clamp,
  cos,
  dFdx,
  dFdy,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  fwidth,
  instancedBufferAttribute,
  length,
  lights,
  max,
  min,
  mix,
  normalGeometry,
  normalize,
  perspectiveDepthToViewZ,
  positionGeometry,
  positionView,
  positionWorld,
  pow,
  reflect,
  screenUV,
  select,
  sin,
  smoothstep,
  sqrt,
  texture,
  transformNormalToView,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
  viewportSharedTexture,
} from 'three/tsl';
import { MeshStandardNodeMaterial, SpriteNodeMaterial } from 'three/webgpu';
import type Node from 'three/src/nodes/core/Node.js';
import type { AtmosphereUniforms } from '../atmosphere/atmosphereParams.js';
import type { SkyShaderNodes } from '../atmosphere/skyShader.js';
import { skyVisibilityAt, skyVisibilityVertex } from '../lighting/skyVisibility.js';
import { depthSoFar } from '../core/depthSoFar.js';
import { ROCK_DETAIL_LAYER } from '../rocks/CliffRocksGPU.js';
import type { Splash, StreamShapes } from '../sculpt/streamShapes.js';
import { valueNoise2D } from '../terrain/cliffGeology.js';
import { picture } from '../render/finer.js';
import { mirrored } from '../render/mirrored.js';
import { standingOut } from '../render/standingOut.js';

const MAX_DROPS = 5200;
const UP = vec3(0.0, 1.0, 0.0);

/** From afar the ground is drawn with fewer points and may rise a little over its streams: they come closer, along the line of sight. */
const nearer = (at: Node<'vec3'>, back = 0): Node<'vec3'> => {
  const way = cameraPosition.sub(at);
  const far = length(way);
  return at.add(way.div(far).mul(max(far.sub(45.0), 0.0).mul(0.006).sub(back)));
};

export interface StreamWaterDeps {
  uniforms: AtmosphereUniforms;
  windDir: { value: Vector2 } & Node<'vec2'>;
  skyShader: SkyShaderNodes;
  /** See `createCellularFoamTexture`. */
  foam: Texture;
  /** The pictures of the sea's spray. */
  spray: Texture;
  /** See `SkyEnvironmentIBL.skyLight`. */
  skyLight: Node<'vec3'>;
}

function shapeOf(index: Uint32Array, attributes: Record<string, [Float32Array, number]>): BufferGeometry {
  const g = new BufferGeometry();
  for (const [name, [values, size]] of Object.entries(attributes)) g.setAttribute(name, new BufferAttribute(values, size));
  g.setIndex(new BufferAttribute(index, 1));
  g.computeBoundingSphere();
  g.boundingSphere!.radius += 1;
  return g;
}

/** Running water: the surface of pools and shallows, the veils of every fall, and what splashes where they land. */
export class StreamWater {
  public readonly group = new Group();
  private readonly sheet: MeshStandardNodeMaterial;
  private readonly veils: MeshStandardNodeMaterial;
  /** The thick of the falls, before the surface is drawn: it has to be there to be mirrored. */
  private readonly body: MeshStandardNodeMaterial;
  private readonly shown = new Map<StreamShapes, Mesh[]>();
  private readonly spray: Sprite;
  private readonly from = new InstancedBufferAttribute(new Float32Array(MAX_DROPS * 4), 4);
  private readonly run = new InstancedBufferAttribute(new Float32Array(MAX_DROPS * 4), 4);
  private readonly luck = new InstancedBufferAttribute(new Float32Array(MAX_DROPS * 4), 4);
  private readonly uSunLight = uniform(new Color(1, 1, 1));
  private readonly uSkyLight = uniform(new Color(1, 1, 1));

  constructor(d: StreamWaterDeps) {
    this.group.name = 'Streams';
    this.sheet = this.sheetMaterial(d);
    this.veils = this.veilMaterial(d);
    this.body = this.veilMaterial(d, 0.18);
    this.body.depthWrite = true;
    this.body.alphaTestNode = float(0.5);
    this.spray = new Sprite(this.sprayMaterial(d));
    this.spray.name = 'StreamSpray';
    this.spray.count = 0;
    this.spray.visible = false;
    this.spray.frustumCulled = false;
    this.spray.renderOrder = 3;
    this.group.add(this.spray);
    this.spray.layers.set(ROCK_DETAIL_LAYER);
  }

  /** Lit by these only: the fill light would glint on it like another sun. */
  public setLights(sceneLights: Light[]): void {
    for (const material of [this.sheet, this.veils, this.body]) material.lightsNode = lights(sceneLights);
  }

  public update(sun: DirectionalLight, hemi: HemisphereLight): void {
    this.uSunLight.value.copy(sun.color).multiplyScalar(sun.intensity * 0.26);
    this.uSkyLight.value.copy(hemi.color).multiplyScalar((hemi.intensity * 1.14) / Math.PI);
  }

  private underClouds({ skyShader }: StreamWaterDeps): MeshStandardNodeMaterial['receivedShadowNode'] {
    return Fn(([shadow]: [Node<'vec3'>]) => shadow.mul(skyShader.computeCloudShadow(positionWorld))) as unknown as MeshStandardNodeMaterial['receivedShadowNode'];
  }

  private sheetMaterial(d: StreamWaterDeps): MeshStandardNodeMaterial {
    const material = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false, fog: true });
    material.metalnessNode = float(0.0);
    const { uTime } = d.uniforms;
    material.positionNode = nearer(positionGeometry);
    const flow = varying(attribute('aFlow', 'vec4'), 'vFlow') as unknown as Node<'vec4'>;
    const water = varying(attribute('aWater', 'vec2'), 'vWater') as unknown as Node<'vec2'>;
    const run = flow.xy;
    const [air, boil] = [clamp(flow.z, 0.0, 1.0), clamp(flow.w, 0.0, 1.0)];
    const p = positionWorld.xz;
    const pace = length(run).toVar();
    const ahead = run.div(max(pace, 0.05));
    const toEye = cameraPosition.sub(positionWorld);
    const camDist = length(toEye).toVar();
    const eye = toEye.div(camDist);

    // The current takes the pattern along for a while; two of them take turns, so that neither is ever seen to start over.
    const TURN = 1.1;
    const first = fract(uTime.div(TURN).add(valueNoise2D(p.mul(0.23)))).toVar();
    const second = fract(first.add(0.5));
    const share = first.mul(2.0).sub(1.0).abs();
    const carried = run.mul(min(float(1.0), float(0.75).div(max(pace, 0.05)))).toVar();
    const pa = p.sub(carried.mul(first.sub(0.5).mul(TURN))).toVar();
    const pb = p.sub(carried.mul(second.sub(0.5).mul(TURN))).add(vec2(13.7, 5.1)).toVar();

    const swell = (q: Node<'vec2'>): Node<'float'> => valueNoise2D(q.mul(1.9)).mul(0.6).add(valueNoise2D(q.mul(4.7).add(3.1)).mul(0.3)).add(valueNoise2D(q.mul(11.0).add(8.3)).mul(0.12));
    const slope = (q: Node<'vec2'>): Node<'vec2'> => {
      const e = 0.05;
      const h = swell(q).toVar();
      return vec2(swell(q.add(vec2(e, 0.0))).sub(h), swell(q.add(vec2(0.0, e))).sub(h)).div(e);
    };
    const tremble = sin(uTime.mul(1.9).add(valueNoise2D(p.mul(0.9)).mul(9.0))).mul(0.05);
    // What goes with the water, what stands over the stones of the bed, and what boils up under a fall.
    const going = mix(slope(pa), slope(pb), share);
    const standing = slope(p.mul(0.72).add(tremble));
    const boiling = slope(p.mul(1.2).add(vec2(uTime.mul(0.9), uTime.mul(-0.7))));
    const hurry = smoothstep(0.2, 1.7, pace);
    const near = smoothstep(60.0, 14.0, camDist);
    const flowing = going.mul(hurry.mul(0.075).add(0.005)).add(standing.mul(hurry.mul(0.075))).add(boiling.mul(boil.mul(0.1))).mul(smoothstep(110.0, 25.0, camDist).mul(0.75).add(0.25));

    // Rings that go out from where a fall lands, and what the wind does to open water: trains of waves of every length,
    // each at its own pace. Those too small to be seen only blur what the water mirrors.
    const pixel = max(length(dFdx(p)), length(dFdy(p))).toVar();
    const from = varying(attribute('aFrom', 'vec3'), 'vFrom') as unknown as Node<'vec3'>;
    const off = p.sub(from.xy);
    const away = length(off).toVar();
    const outward = off.div(max(away, 0.05)).toVar();
    const warp = vec2(valueNoise2D(p.mul(0.8)), valueNoise2D(p.mul(0.8).add(37.0))).sub(0.5).toVar();
    const patches = valueNoise2D(p.mul(0.31).add(uTime.mul(0.05))).toVar();
    let waves: Node<'vec2'> = vec2(0.0);
    let unseen: Node<'float'> = float(0.0);
    const train = (way: Node<'vec2'>, along: Node<'float'>, long: number, high: Node<'float'>, turn: number): void => {
      const k = (Math.PI * 2) / long;
      const pace = Math.sqrt(9.8 * k + 7.3e-5 * k ** 3);
      const shown = smoothstep(0.5, 0.16, pixel.div(long)).toVar();
      waves = waves.add(way.mul(cos(along.mul(k).sub(uTime.mul(pace)).add(turn))).mul(high).mul(shown));
      unseen = unseen.add(high.mul(high).mul(shown.oneMinus()).mul(0.5));
    };
    const ringing = from.z.mul(exp(away.mul(-0.13))).div(away.mul(0.22).add(1.0)).mul(smoothstep(0.1, 0.9, away)).toVar();
    const bent = away.add(warp.x.mul(0.7)).add(valueNoise2D(p.mul(3.1)).mul(0.13)).toVar();
    [[0.17, 0.17], [0.27, 0.22], [0.43, 0.24], [0.71, 0.18]].forEach(([long, high], i) => {
      // A few at a time, and then none for a while.
      const group = valueNoise2D(vec2(bent.mul(0.42 / long).sub(uTime.mul(0.7 + i * 0.13)), outward.x.mul(2.1).add(outward.y.mul(3.4)).add(i * 9.7)));
      train(outward, bent, long, ringing.mul(high).mul(smoothstep(0.2, 0.7, group)), i * 2.1);
    });
    const blows = clamp(d.uniforms.uWindSpeed.mul(0.9).add(0.25), 0.0, 1.6).mul(smoothstep(0.03, 0.4, water.x)).mul(patches.mul(0.9).add(0.35)).toVar();
    [[0.13, 0.03, -0.9], [0.19, 0.038, 0.5], [0.29, 0.045, -0.25], [0.46, 0.042, 1.0], [0.8, 0.03, 0.15]].forEach(([long, high, turn], i) => {
      const [c, s] = [Math.cos(turn), Math.sin(turn)];
      const wind = d.windDir;
      const way = vec2(wind.x.mul(c).sub(wind.y.mul(s)), wind.x.mul(s).add(wind.y.mul(c)));
      const along = dot(p.add(warp.mul(long * 1.6 + 0.2)), way);
      const group = valueNoise2D(p.mul(0.32 / long).add(way.mul(uTime.mul(-0.4))).add(i * 13.1));
      train(way, along, long, blows.mul(high).mul(smoothstep(0.15, 0.8, group)), i * 1.7);
    });
    const tilt = flowing.add(waves);
    const sigma = sqrt(unseen).toVar();
    const up = normalize(varying(normalGeometry, 'vStreamUp') as unknown as Node<'vec3'>);
    const smooth = normalize(up.sub(vec3(tilt.x, 0.0, tilt.y))).toVar();

    // Foam, drawn out along the current the faster it runs.
    const speck = (q: Node<'vec2'>): Node<'float'> => {
      const f = picture(d.foam, q.div(2.2));
      return f.a.mul(0.62).add(f.g.mul(0.38));
    };
    const drawn = ahead.mul(pace.mul(0.05).add(0.02));
    const trail = (q: Node<'vec2'>): Node<'float'> => speck(q).mul(0.4).add(speck(q.add(drawn)).mul(0.3)).add(speck(q.sub(drawn)).mul(0.3));
    const fine = mix(valueNoise2D(pa.mul(9.0)), valueNoise2D(pb.mul(9.0)), share).mul(0.6).add(mix(valueNoise2D(pa.mul(23.0)), valueNoise2D(pb.mul(23.0)), share).mul(0.4));
    const lumps = mix(valueNoise2D(pa.mul(2.1)), valueNoise2D(pb.mul(2.1)), share);
    const pattern = mix(trail(pa), trail(pb), share).mul(0.72).add(lumps.mul(0.2)).add(mix(float(0.5), fine, near).sub(0.5).mul(0.22)).add(0.06).toVar();

    // How much water one looks through, to the pixel: that is where its edges are.
    const ground = perspectiveDepthToViewZ(depthSoFar, cameraNear, cameraFar);
    const through = max(ground.div(positionView.z).sub(1.0), 0.0).mul(camDist).toVar();
    const thin = smoothstep(0.16, 0.03, through);
    const cover = clamp(air.mul(1.04).add(thin.mul(hurry).mul(0.4)), 0.0, 1.0);
    const bare = mix(float(0.72), float(0.12), cover);
    const froth = smoothstep(bare, bare.add(mix(float(0.14), float(0.26), cover)), pattern).mul(smoothstep(0.03, 0.16, cover)).toVar();
    // It stands out in heaps, with light and shade of its own.
    const heap = froth.mul(lumps.mul(0.05).add(0.015));
    const normal = mix(smooth, standingOut(smooth, heap), near.mul(0.5).mul(froth)).toVar();
    material.normalNode = transformNormalToView(normalize(normal));

    // Seen through it, bent: the bed, that is lost to sight in less than two metres.
    const bend = smooth.xz.mul(clamp(through, 0.0, 0.7)).mul(float(0.8).div(camDist.add(2.0)));
    const bentUv = screenUV.add(vec2(bend.x, bend.y.negate())).toVar();
    const behind = perspectiveDepthToViewZ(depthSoFar.sample(bentUv), cameraNear, cameraFar);
    // Not what stands in front of the water.
    const inFront = behind.greaterThan(positionView.z.sub(0.01));
    const soFar = viewportSharedTexture();
    const bed = soFar.sample(select(inFront, screenUV, bentUv)).xyz;
    const path = min(select(inFront, through, max(behind.div(positionView.z).sub(1.0), 0.0).mul(camDist)), 14.0);
    // The air a fall beats into it makes it milky long before it is white.
    const milk = exp(air.mul(air).mul(-0.9).sub(boil.mul(1.0))).oneMinus().mul(exp(path.mul(-3.2)).oneMinus()).toVar();
    const left = exp(path.mul(vec3(-1.95, -1.3, -1.75)));
    const murk = mix(vec3(0.03, 0.038, 0.026).mul(exp(path.mul(-1.7)).oneMinus()), vec3(0.2, 0.25, 0.225), milk.mul(0.8));

    // What it mirrors: whatever stands before it, if it can be seen from here, and if not the sky, as far as it is open.
    const facing = clamp(dot(smooth, eye), 0.0, 1.0);
    const fresnel = pow(facing.oneMinus(), exp(sigma.mul(-2.69)).mul(5.0)).div(pow(sigma, 1.5).mul(22.7).add(1.0)).mul(0.98).add(0.02).toVar();
    const bounced = reflect(eye.negate(), smooth);
    const way = normalize(vec3(bounced.x, max(bounced.y, 0.03).add(sigma.mul(0.5)), bounced.z)).toVar();
    const open = skyVisibilityAt(positionWorld, way).toVar();
    const land = d.skyLight.mul(vec3(0.16, 0.18, 0.1));
    const sky = mix(land, d.skyShader.computeSkyRadiance(way, false, false), smoothstep(0.1, 0.75, open));
    const seen = mirrored(positionWorld.add(vec3(0.0, 0.02, 0.0)), way);
    const reflection = mix(sky, min(soFar.sample(seen.xy).xyz, vec3(4.0)), seen.z);
    material.envNode = vec3(0.0);

    const shade = smoothstep(0.12, 0.75, pattern).mul(0.5).add(0.36);
    const white = vec3(0.9, 0.94, 0.95).mul(shade);
    const light = skyVisibilityVertex(positionWorld, UP);
    const under = bed.mul(left).mul(vec3(0.74, 0.76, 0.7)).mul(milk.oneMinus());
    material.emissiveNode = mix(under, reflection, fresnel).mul(froth.oneMinus()).add(mix(murk, white, froth).mul(d.skyLight).mul(light));
    material.colorNode = mix(murk.mul(fresnel.oneMinus()), white, froth);
    material.roughnessNode = mix(clamp(sqrt(sigma.mul(1.4)).add(boil.mul(0.12)), 0.07, 0.6), float(0.85), froth);
    // It gives way to the sea at the shore, and to what falls where the bed drops away.
    const shore = smoothstep(0.03, 0.22, positionWorld.y);
    material.opacityNode = smoothstep(0.0, 0.055, through.add(froth.mul(0.012))).mul(water.y.oneMinus()).mul(shore);
    material.aoNode = light;
    material.receivedShadowNode = this.underClouds(d);
    return material;
  }

  /** `back`: metres further from the eye than it is, so that it does not hide what falls right behind it. */
  private veilMaterial(d: StreamWaterDeps, back = 0): MeshStandardNodeMaterial {
    const material = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide, fog: true });
    material.metalnessNode = float(0.0);
    const { uTime, uSunDir } = d.uniforms;
    const own = attribute('aOwn', 'vec4') as unknown as Node<'vec4'>;
    const has = attribute('aBody', 'vec2') as unknown as Node<'vec2'>;
    // The further it has fallen the more it sways and swells, a lump of water after another.
    const loose = smoothstep(0.1, 1.1, own.y).mul(has.y);
    const lump = valueNoise2D(vec2(own.x.mul(1.3).add(own.z.mul(37.0)), own.y.sub(uTime).mul(1.5))).sub(0.42);
    const sway = valueNoise2D(vec2(own.x.mul(0.45).add(own.z.mul(11.0)), own.y.mul(0.8).sub(uTime.mul(0.9)))).sub(0.5);
    material.positionNode = nearer(positionGeometry.add(normalGeometry.mul(lump.mul(0.2).add(sway.mul(0.24)).mul(loose))), back);
    const v = varying(own, 'vVeil');
    const body = varying(has, 'vVeilBody') as unknown as Node<'vec2'>;
    const [u, t, chance, inside] = [v.x, v.y, v.z, v.w];
    const camDist = length(cameraPosition.sub(positionWorld));
    const near = smoothstep(40.0, 8.0, camDist);

    // Seconds since it left the edge, less the time that goes by: what is painted on it falls as fast as the water does.
    const s = t.sub(uTime);
    const drift = valueNoise2D(vec2(u.mul(0.9).add(chance.mul(23.0)), s.mul(0.9))).sub(0.5).mul(smoothstep(0.1, 1.2, t)).mul(0.5);
    const w = u.add(drift).toVar();
    // What is too fine for the pixels there are is left out.
    const [du, ds] = [fwidth(w).toVar(), fwidth(s).toVar()];
    // Clots of every size, drawn out by the fall. How often they come is the same everywhere: times a clock that never stops,
    // the least difference between two places would tear the picture. Each size leans its own way, or it would show in rows.
    const clots = (across: number, along: number, lean: number): Node<'float'> => {
      const [c, l] = [Math.cos(lean), Math.sin(lean)];
      const [a, b] = [w.mul(across).add(chance.mul(lean * 53 + 17)), s.mul(along).add(chance.mul(3.7))];
      const shown = smoothstep(0.62, 0.26, max(du.mul(across), ds.mul(along)));
      return mix(float(0.5), valueNoise2D(vec2(a.mul(c).sub(b.mul(l)), a.mul(l).add(b.mul(c)))), shown);
    };
    const water = clots(2.4, 1.1, 0.1).mul(0.25).add(clots(6.3, 3.2, -0.35).mul(0.25)).add(clots(14.0, 8.5, 0.55).mul(0.22)).add(clots(31.0, 21.0, -0.8).mul(0.17)).add(clots(66.0, 47.0, 0.4).mul(0.11)).toVar();
    // Rock parts it always in the same places.
    const parted = valueNoise2D(vec2(u.mul(1.55).add(chance.mul(5.0)), chance.mul(9.0).add(t.mul(0.35)))).sub(0.5).add(valueNoise2D(vec2(u.mul(5.2).add(chance.mul(3.0)), t.mul(0.9).add(chance.mul(4.0)))).sub(0.5).mul(0.5));

    // Smooth as glass where it bends over the edge; then it breaks and turns white.
    const broken = smoothstep(0.02, 0.36, t.add(water.sub(0.5).mul(0.5))).toVar();
    const bare = mix(float(0.36), float(0.5), smoothstep(0.1, 1.3, t)).sub(body.x.mul(0.13)).add(parted.mul(0.3)).add(inside.oneMinus().mul(0.22)).toVar();
    const dense = smoothstep(bare, bare.add(0.15), water).toVar();
    const ground = perspectiveDepthToViewZ(depthSoFar, cameraNear, cameraFar);
    const soft = clamp(positionView.z.sub(ground).div(0.05), 0.0, 1.0);
    const sides = smoothstep(0.02, 0.6, inside.add(water.sub(0.5).mul(0.7)));
    const gone = body.x.mul(1.4).min(1.0);
    material.opacityNode = mix(float(0.5), dense.mul(0.8).add(smoothstep(bare.sub(0.12), bare, water).mul(0.14)), broken).mul(sides).mul(smoothstep(0.0, 0.5, gone)).mul(soft);
    const light = smoothstep(bare.sub(0.02), bare.add(0.3), water);
    material.colorNode = mix(vec3(0.07, 0.095, 0.085), mix(vec3(0.3, 0.35, 0.37), vec3(0.86, 0.9, 0.92), light), broken);
    material.roughnessNode = mix(float(0.1), float(0.8), broken);
    const facing = normalize(varying(normalGeometry, 'vVeilNormal') as unknown as Node<'vec3'>);
    const round = standingOut(facing, water.mul(0.2).mul(near.mul(0.8).add(0.2)));
    material.normalNode = transformNormalToView(normalize(round.add(UP.mul(0.2))));
    // Against the sun it lights up from behind.
    const eye = normalize(cameraPosition.sub(positionWorld));
    const against = pow(max(dot(eye.negate(), uSunDir), 0.0), 5.0);
    const open = skyVisibilityVertex(positionWorld, UP);
    material.emissiveNode = this.uSunLight.rgb.mul(against).mul(0.35).mul(smoothstep(0.25, 0.7, open)).mul(broken);
    material.aoNode = open;
    material.receivedShadowNode = this.underClouds(d);
    return material;
  }

  private sprayMaterial({ uniforms, windDir, spray, skyLight }: StreamWaterDeps): SpriteNodeMaterial {
    const material = new SpriteNodeMaterial({ transparent: true, depthWrite: false });
    const from = instancedBufferAttribute(this.from, 'vec4') as unknown as Node<'vec4'>;
    const run = instancedBufferAttribute(this.run, 'vec4') as unknown as Node<'vec4'>;
    const luck = instancedBufferAttribute(this.luck, 'vec4') as unknown as Node<'vec4'>;
    // Drops thrown up where water lands, and the mist that hangs over the tall falls.
    const isMist = from.w;
    const power = run.w;
    const life = mix(run.y.mul(0.204).add(0.16), luck.x.mul(1.8).add(1.9), isMist);
    const turn = uniforms.uTime.div(life).add(luck.y);
    const age = fract(turn);
    // Never the same way twice.
    const other = fract(luck.zw.add(floor(turn).mul(vec2(0.618, 0.755)))).sub(0.5);
    const t = age.mul(life);
    const thrown = vec3(run.x.add(other.x.mul(power)), run.y, run.z.add(other.y.mul(power))).mul(t).sub(UP.mul(t.mul(t).mul(4.9)));
    const slowed = exp(t.mul(-1.3)).oneMinus().div(1.3);
    const outward = run.xyz.add(vec3(other.x.mul(2.4), luck.w.mul(1.3).add(0.45), other.y.mul(2.4))).mul(power);
    const drift = vec3(windDir.x, 0.12, windDir.y).mul(uniforms.uWindSpeed).mul(t).mul(0.9);
    const pos = from.xyz.add(mix(thrown, outward.mul(slowed).add(drift), isMist));
    material.positionNode = pos;
    const size = mix(luck.w.mul(0.12).add(0.07).mul(power.mul(0.3).add(0.7)), age.mul(1.5).add(0.6).mul(power).mul(luck.w.mul(0.7).add(0.8)), isMist);
    material.scaleNode = vec2(size, size);
    material.rotationNode = varying(luck.w.mul(6.283));
    const column = floor(luck.x.mul(1.999)).add(2.0);
    const at = varying(vec4(column, 0.0, isMist, luck.w));
    const look = texture(spray, vec2(uv().x.mul(0.98).add(0.01).add(at.x).div(4.0), uv().y.mul(0.49).add(0.005).add(at.y)));
    const near = perspectiveDepthToViewZ(depthSoFar, cameraNear, cameraFar);
    const soft = clamp(positionView.z.sub(near).div(mix(float(0.08), float(1.4), at.z)), 0.0, 1.0);
    const worn = age.mul(0.5);
    const water = look.x.mul(smoothstep(worn, worn.add(0.42), look.y));
    const presence = varying(mix(smoothstep(0.0, 0.08, age).mul(smoothstep(1.0, 0.6, age)).mul(0.5), smoothstep(0.0, 0.16, age).mul(smoothstep(1.0, 0.35, age)).mul(0.17), isMist));
    material.opacityNode = clamp(water.mul(presence).mul(soft), 0.0, 1.0);
    const open = skyVisibilityAt(pos);
    const viewDir = normalize(pos.sub(cameraPosition));
    const against = pow(max(dot(viewDir, uniforms.uSunDir), 0.0), 6.0).mul(0.7).add(1.0);
    const lit = varying(this.uSunLight.rgb.mul(smoothstep(0.15, 0.6, open)).mul(against).add(this.uSkyLight.rgb.add(skyLight.mul(1.14)).mul(open)));
    material.colorNode = lit.mul(mix(float(0.6), float(1.0), look.z)).mul(0.82);
    material.fog = true;
    return material;
  }

  /** Draws these streams, one mesh of each kind for all that have to do with each other, and no others. */
  public set(all: StreamShapes[]): void {
    for (const [shapes, meshes] of this.shown) {
      if (all.includes(shapes)) continue;
      for (const m of meshes) {
        m.geometry.dispose();
        this.group.remove(m);
      }
      this.shown.delete(shapes);
    }
    for (const shapes of all) {
      if (this.shown.has(shapes)) continue;
      const { sheet, veils } = shapes;
      const surface = shapeOf(sheet.index, { position: [sheet.position, 3], normal: [sheet.normal, 3], aFlow: [sheet.flow, 4], aWater: [sheet.water, 2], aFrom: [sheet.from, 3] });
      const falls = shapeOf(veils.index, { position: [veils.position, 3], normal: [veils.normal, 3], aOwn: [veils.own, 4], aBody: [veils.body, 2] });
      this.shown.set(shapes, [this.add('StreamFallsBody', this.body, 2.1, falls), this.add('StreamWater', this.sheet, 2.2, surface), this.add('StreamFalls', this.veils, 2.4, falls)]);
    }
    this.throwSpray(all.flatMap((s) => s.splashes));
  }

  private add(name: string, material: MeshStandardNodeMaterial, order: number, shape: BufferGeometry): Mesh {
    const mesh = new Mesh(shape, material);
    mesh.name = name;
    mesh.receiveShadow = true;
    mesh.renderOrder = order;
    mesh.visible = shape.index!.count > 0;
    // Left out of what the sea mirrors: they read the picture they are drawn in, and that one is of another size.
    mesh.layers.set(ROCK_DETAIL_LAYER);
    this.group.add(mesh);
    return mesh;
  }

  private throwSpray(splashes: Splash[]): void {
    const [from, run, luck] = [this.from, this.run, this.luck].map((a) => a.array as Float32Array);
    let n = 0;
    const add = (at: number[], going: number[]): void => {
      if (n >= MAX_DROPS) return;
      from.set(at, n * 4);
      run.set(going, n * 4);
      for (let k = 0; k < 4; k++) luck[n * 4 + k] = Math.random();
      n++;
    };
    // The tallest first, in case there is not room for all.
    for (const s of [...splashes].sort((a, b) => b.drop - a.drop)) {
      const hard = Math.sqrt(s.drop);
      const off = (): number => (Math.random() - 0.5) * s.wide;
      for (let i = 0; i < Math.min(70, 5 + hard * s.wide * 34); i++) {
        const o = off();
        const fly = (0.35 + 0.8 * Math.random() ** 2) * (0.9 + hard * 1.1);
        add([s.x - s.dz * o + (Math.random() - 0.5) * 0.4, s.y + 0.03, s.z + s.dx * o + (Math.random() - 0.5) * 0.4, 0], [s.dx * 0.5, fly, s.dz * 0.5, 0.5 + hard * 0.8]);
      }
      for (let i = 0; i < Math.min(90, 4 + s.drop * 2.6 + s.wide * 2.5); i++) {
        const o = off();
        add([s.x - s.dz * o, s.y + 0.06 + 0.08 * hard, s.z + s.dx * o, 1], [s.dx * 0.7, 0, s.dz * 0.7, hard * 0.36]);
      }
    }
    this.spray.count = n;
    this.spray.visible = n > 0;
    for (const a of [this.from, this.run, this.luck]) a.needsUpdate = true;
  }
}
