import { BufferAttribute, BufferGeometry, Color, type DirectionalLight, DoubleSide, Group, type HemisphereLight, InstancedBufferAttribute, type Light, Mesh, Sprite, type Texture, type Vector2 } from 'three';
import {
  attribute,
  cameraFar,
  cameraNear,
  cameraPosition,
  clamp,
  cross,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  instancedBufferAttribute,
  length,
  lights,
  max,
  mix,
  normalGeometry,
  normalize,
  perspectiveDepthToViewZ,
  positionGeometry,
  positionView,
  positionWorld,
  pow,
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

const MAX_DROPS = 5200;
const UP = vec3(0.0, 1.0, 0.0);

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

/** Running water: the surface of pools and shallows, the threads of every fall, and what splashes where they land. */
export class StreamWater {
  public readonly group = new Group();
  private readonly sheet: Mesh;
  private readonly threads: Mesh;
  private readonly spray: Sprite;
  private readonly from = new InstancedBufferAttribute(new Float32Array(MAX_DROPS * 4), 4);
  private readonly run = new InstancedBufferAttribute(new Float32Array(MAX_DROPS * 4), 4);
  private readonly luck = new InstancedBufferAttribute(new Float32Array(MAX_DROPS * 4), 4);
  private readonly uSunLight = uniform(new Color(1, 1, 1));
  private readonly uSkyLight = uniform(new Color(1, 1, 1));

  constructor(d: StreamWaterDeps) {
    this.group.name = 'Streams';
    this.sheet = this.add('StreamWater', this.sheetMaterial(d), 2.2);
    this.threads = this.add('StreamFalls', this.threadMaterial(d), 2.4);
    this.spray = new Sprite(this.sprayMaterial(d));
    this.spray.name = 'StreamSpray';
    this.spray.count = 0;
    this.spray.visible = false;
    this.spray.frustumCulled = false;
    this.spray.renderOrder = 3;
    this.group.add(this.spray);
    // Left out of what the sea mirrors: they read the picture they are drawn in, and that one is of another size.
    for (const o of this.group.children) o.layers.set(ROCK_DETAIL_LAYER);
  }

  private add(name: string, material: MeshStandardNodeMaterial, order: number): Mesh {
    const mesh = new Mesh(new BufferGeometry(), material);
    mesh.name = name;
    mesh.receiveShadow = true;
    mesh.renderOrder = order;
    mesh.visible = false;
    this.group.add(mesh);
    return mesh;
  }

  /** Lit by these only: the fill light would glint on it like another sun. */
  public setLights(sceneLights: Light[]): void {
    for (const mesh of [this.sheet, this.threads]) (mesh.material as MeshStandardNodeMaterial).lightsNode = lights(sceneLights);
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
    const flow = varying(attribute('aFlow', 'vec4'), 'vFlow') as unknown as Node<'vec4'>;
    const depth = (varying(attribute('aWater', 'vec2'), 'vWater') as unknown as Node<'vec2'>).x;
    const run = flow.xy;
    const [white, boil] = [flow.z, flow.w];
    const p = positionWorld.xz;
    const pace = length(run);
    const ahead = run.div(max(pace, 0.05));
    const camDist = length(cameraPosition.sub(positionWorld));

    // The current takes the pattern along for a while; two of them take turns, so that neither is ever seen to start over.
    const TURN = 1.7;
    const first = fract(uTime.div(TURN).add(valueNoise2D(p.mul(0.23)))).toVar();
    const second = fract(first.add(0.5));
    const share = first.mul(2.0).sub(1.0).abs();
    const pa = p.sub(run.mul(first.sub(0.5).mul(TURN))).toVar();
    const pb = p.sub(run.mul(second.sub(0.5).mul(TURN))).add(vec2(13.7, 5.1)).toVar();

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
    const tilt = going.mul(pace.mul(0.034).add(0.007)).add(standing.mul(pace.mul(0.05))).add(boiling.mul(boil.mul(0.085))).mul(smoothstep(110.0, 25.0, camDist).mul(0.75).add(0.25));
    const up = normalize(varying(normalGeometry, 'vStreamUp') as unknown as Node<'vec3'>);
    const normal = normalize(up.sub(vec3(tilt.x, 0.0, tilt.y)));
    material.normalNode = transformNormalToView(normal);

    // Foam, drawn out along the current the faster it runs.
    const speck = (q: Node<'vec2'>): Node<'float'> => {
      const f = picture(d.foam, q.div(2.5));
      return f.a.mul(0.62).add(f.g.mul(0.38));
    };
    const drawn = ahead.mul(pace.mul(0.13).add(0.05));
    const trail = (q: Node<'vec2'>): Node<'float'> => speck(q).mul(0.4).add(speck(q.add(drawn)).mul(0.3)).add(speck(q.sub(drawn)).mul(0.3));
    const pattern = mix(trail(pa), trail(pb), share);
    const cover = clamp(white.add(smoothstep(0.1, 0.02, depth).mul(pace).mul(0.3)), 0.0, 0.98);
    const froth = smoothstep(cover.oneMinus(), cover.oneMinus().add(0.24), pattern.mul(0.95).add(0.03)).mul(smoothstep(0.0, 0.08, cover)).toVar();

    // Seen through it, bent: the bed, that fades away with depth.
    const bend = normal.xz.mul(clamp(depth, 0.0, 0.6)).mul(float(0.9).div(camDist.add(2.0)));
    const bentUv = screenUV.add(vec2(bend.x, bend.y.negate())).toVar();
    const behind = perspectiveDepthToViewZ(depthSoFar.sample(bentUv), cameraNear, cameraFar);
    // Not what stands in front of the water.
    const seenUv = select(behind.lessThan(positionView.z.add(0.02)), bentUv, screenUV);
    const bed = viewportSharedTexture(seenUv).xyz;
    const eye = normalize(cameraPosition.sub(positionWorld));
    const facing = clamp(dot(normal, eye), 0.0, 1.0);
    const fresnel = float(0.02).add(pow(facing.oneMinus(), 5.0).mul(0.98));
    const path = max(depth, 0.0).div(max(eye.y, 0.3));
    const left = exp(path.mul(vec3(-1.75, -1.02, -1.2)));
    material.emissiveNode = bed.mul(left).mul(vec3(0.62, 0.68, 0.64)).mul(fresnel.oneMinus()).mul(froth.oneMinus());
    const murk = vec3(0.034, 0.05, 0.036).mul(exp(path.mul(-1.3)).oneMinus());
    const shade = pattern.mul(0.34).add(0.62);
    material.colorNode = mix(murk, vec3(0.9, 0.94, 0.94).mul(shade), froth);
    material.roughnessNode = mix(boil.mul(0.12).add(0.05), float(0.85), froth);
    material.opacityNode = smoothstep(0.0, 0.06, depth.add(froth.mul(0.02)));
    material.aoNode = skyVisibilityVertex(positionWorld, UP);
    material.receivedShadowNode = this.underClouds(d);
    return material;
  }

  private threadMaterial(d: StreamWaterDeps): MeshStandardNodeMaterial {
    const material = new MeshStandardNodeMaterial({ transparent: true, depthWrite: false, side: DoubleSide, fog: true });
    material.metalnessNode = float(0.0);
    const { uTime, uSunDir } = d.uniforms;
    const own = attribute('aThread', 'vec4') as unknown as Node<'vec4'>;
    const middle = positionGeometry;
    const going = normalize(attribute('aGoing', 'vec3') as unknown as Node<'vec3'>);
    const toEye = normalize(cameraPosition.sub(middle));
    // Seen end on it has no width to turn: there it lies flat, across the stream.
    const turned = cross(going, toEye);
    const level = normalize(cross(going, UP).add(vec3(1e-4, 0.0, 0.0)));
    const flat = smoothstep(0.75, 0.2, length(turned)).mul(1.4).add(smoothstep(0.55, 0.9, length(going.xz)).mul(1.2));
    const across = normalize(turned.add(level.mul(flat).mul(select(dot(turned, level).lessThan(0.0), float(-1.0), float(1.0)))));
    // It swells and narrows as lumps of water go down, and sways the more the further it has come.
    const lump = valueNoise2D(vec2(own.z.mul(61.0), own.y.mul(4.6).sub(uTime.mul(4.6))));
    const sway = valueNoise2D(vec2(own.z.mul(37.0).add(5.0), own.y.mul(1.7).sub(uTime.mul(2.1)))).sub(0.5);
    material.positionNode = middle.add(across.mul(own.x.mul(own.w).mul(lump.mul(0.5).add(0.34)).add(sway.mul(own.y).mul(0.34))));
    const vOwn = varying(own, 'vThread');
    const body = varying(attribute('aBody', 'float'), 'vBody') as unknown as Node<'float'>;
    const vAcross = varying(across, 'vAcrossThread');
    const vToEye = varying(toEye, 'vToEyeThread');

    const round = vOwn.x.mul(vOwn.x).oneMinus();
    const q = vec2(vOwn.x.mul(vOwn.w).mul(4.4).add(vOwn.z.mul(43.0)), vOwn.y.sub(uTime).mul(2.6));
    const grain = valueNoise2D(q).mul(0.5).add(valueNoise2D(q.mul(vec2(2.6, 2.1)).add(7.0)).mul(0.32)).add(valueNoise2D(q.mul(vec2(6.3, 3.9)).add(19.0)).mul(0.18));
    // Smooth as glass where it bends over the lip, then it breaks and turns white.
    const whole = smoothstep(0.3, 0.06, vOwn.y);
    // The further it falls the more it comes apart, in lumps that go down one after another.
    const lumps = valueNoise2D(vec2(vOwn.z.mul(17.0), vOwn.y.sub(uTime).mul(1.35))).mul(0.65).add(valueNoise2D(vec2(vOwn.z.mul(53.0), vOwn.y.sub(uTime).mul(3.3))).mul(0.35));
    const apart = smoothstep(0.35, 1.5, vOwn.y);
    const kept = mix(float(1.0), smoothstep(0.3, 0.62, lumps), apart.mul(0.85));
    const torn = smoothstep(0.2, 0.52, grain.mul(round.mul(0.62).add(0.55))).mul(kept);
    const near = perspectiveDepthToViewZ(depthSoFar, cameraNear, cameraFar);
    const soft = clamp(positionView.z.sub(near).div(0.14), 0.0, 1.0);
    material.opacityNode = mix(torn.mul(0.92), float(0.62), whole).mul(smoothstep(0.0, 0.42, round)).mul(body).mul(soft);
    material.colorNode = mix(vec3(0.93, 0.97, 0.98).mul(grain.mul(0.75).add(0.42)).mul(fract(vOwn.z.mul(7.7)).mul(0.34).add(0.72)).mul(mix(float(1.0), lumps.mul(0.8).add(0.55), apart)), vec3(0.1, 0.125, 0.115), whole);
    material.roughnessNode = mix(float(0.75), float(0.12), whole);
    const normal = normalize(vAcross.mul(vOwn.x.mul(0.9)).add(vToEye.mul(sqrt(max(round, 0.05)))).add(UP.mul(0.25)));
    material.normalNode = transformNormalToView(normal);
    // Against the sun it lights up from behind.
    const against = pow(max(dot(vToEye.negate(), uSunDir), 0.0), 5.0);
    const open = skyVisibilityVertex(positionWorld, UP);
    material.emissiveNode = this.uSunLight.rgb.mul(against).mul(0.35).mul(smoothstep(0.25, 0.7, open)).mul(whole.oneMinus());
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

  public set({ sheet, threads, splashes }: StreamShapes): void {
    this.fill(this.sheet, sheet.index, { position: [sheet.position, 3], normal: [sheet.normal, 3], aFlow: [sheet.flow, 4], aWater: [sheet.water, 2] });
    this.fill(this.threads, threads.index, { position: [threads.position, 3], aGoing: [threads.going, 3], aThread: [threads.thread, 4], aBody: [threads.body, 1] });
    this.throwSpray(splashes);
  }

  private fill(mesh: Mesh, index: Uint32Array, attributes: Record<string, [Float32Array, number]>): void {
    mesh.visible = index.length > 0;
    if (!mesh.visible) return;
    const g = new BufferGeometry();
    for (const [name, [values, size]] of Object.entries(attributes)) g.setAttribute(name, new BufferAttribute(values, size));
    g.setIndex(new BufferAttribute(index, 1));
    g.computeBoundingSphere();
    g.boundingSphere!.radius += 1;
    mesh.geometry.dispose();
    mesh.geometry = g;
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
      for (let i = 0; i < Math.min(70, 6 + hard * s.wide * 9); i++) {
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
