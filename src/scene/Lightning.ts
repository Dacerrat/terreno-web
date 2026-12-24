import { BufferAttribute, BufferGeometry, Color, CustomBlending, DoubleSide, DynamicDrawUsage, Group, Mesh, OneFactor, type PerspectiveCamera, Vector3, ZeroFactor } from 'three';
import { abs, attribute, cameraPosition, clamp, cross, exp, float, length, max, mix, normalize, pow, smoothstep, step, uniform, varying, vec3 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import { uFlash, uFlashDir, uRain } from '../atmosphere/storm.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { SDF_HALF_XZ } from '../sdf/karstTypes.js';

/** Height of the clouds that a bolt comes out of, metres. */
const CLOUDS = 980;
const MAX_POINTS = 1900;
/** From this much storm on there is lightning (0-1). */
const LIGHTNING_FROM = 0.64;

interface Stroke {
  /** Seconds since the bolt began, and how bright. */
  at: number;
  power: number;
  /** Seconds it takes to fade: a flash, or a current that goes on. */
  fade: number;
}

/** What is needed of the sun: for the instant of a flash it takes its place. */
export interface FlashLight {
  /** `null`: the sun is back. */
  setFlash: (dir: Vector3 | null, colour: Color, strength: number) => void;
}

interface Channel {
  points: Vector3[];
  width: number;
  /** Metres of channel from the cloud to its first point. */
  start: number;
  main: boolean;
}

/** Someone who gets ill with flicker gets one soft flash instead of several in a row. */
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/**
 * Lightning. A leader feels its way down from the cloud in some thirty milliseconds, faint and forked; when it touches
 * ground the whole channel lights up, and up to four more strokes run down it within half a second, without the forks. The
 * channel turns some sixteen degrees every few metres, at every scale, which is what makes it look like one. Two flashes
 * in three stay inside the cloud and only light it from within.
 */
export class Lightning {
  public readonly group = new Group();

  private readonly geometry = new BufferGeometry();
  private readonly a = new BufferAttribute(new Float32Array(MAX_POINTS * 2 * 3), 3).setUsage(DynamicDrawUsage);
  private readonly tangent = new BufferAttribute(new Float32Array(MAX_POINTS * 2 * 3), 3).setUsage(DynamicDrawUsage);
  /** Side of the ribbon, width, metres from the cloud, whether it is the main channel. */
  private readonly about = new BufferAttribute(new Float32Array(MAX_POINTS * 2 * 4), 4).setUsage(DynamicDrawUsage);
  private readonly index = new BufferAttribute(new Uint16Array(MAX_POINTS * 6), 1).setUsage(DynamicDrawUsage);

  private readonly uMain = uniform(0);
  private readonly uForks = uniform(0);
  /** Metres down the channel that the leader has got to. */
  private readonly uReached = uniform(0);
  private readonly uPixel = uniform(0.001);

  private wait = 1.2;
  private age = -1;
  private leader = 0;
  private strokes: Stroke[] = [];
  private inCloud = false;
  private longest = 1;
  private strength = 1;
  private lit = false;
  private readonly dir = new Vector3();
  private readonly hit = new Vector3();
  private readonly colour = new Color();
  private readonly tmp = new Vector3();

  constructor(
    private readonly world: KarstSDFWorld,
    private readonly light: FlashLight,
    /** Called when a bolt strikes, or a cloud flashes, at that place. */
    private readonly onStrike: (x: number, y: number, z: number, power: number) => void,
    /** 0-1: whether a point of it is in front of the land. It is drawn with the drops, over the air: so bright a thing shows through. */
    private readonly inFront: () => Node<'float'>,
  ) {
    const g = this.geometry;
    g.setAttribute('position', this.a);
    g.setAttribute('aTangent', this.tangent);
    g.setAttribute('aAbout', this.about);
    g.setIndex(this.index);
    g.setDrawRange(0, 0);

    for (const halo of [true, false]) this.group.add(this.makeRibbon(halo));
    this.group.visible = false;
  }

  /** The channel itself, or the glow that the rain around it gives back. */
  private makeRibbon(halo: boolean): Mesh {
    const m = new MeshBasicNodeMaterial({ transparent: true, depthWrite: false, fog: false, side: DoubleSide });
    // Light and nothing else: it hides none of what lies behind.
    m.blending = CustomBlending;
    m.blendSrc = m.blendDst = m.blendDstAlpha = OneFactor;
    m.blendSrcAlpha = ZeroFactor;
    const p = attribute('position', 'vec3') as unknown as Node<'vec3'>;
    const about = attribute('aAbout', 'vec4') as unknown as Node<'vec4'>;
    const toEye = cameraPosition.sub(p);
    const d = length(toEye);
    const side = normalize(cross(attribute('aTangent', 'vec3') as unknown as Node<'vec3'>, toEye));
    // Some centimetres thick, but too bright to look it: never under two pixels, or thin forks would break into dots.
    const thick = max(about.y.mul(0.55), d.mul(this.uPixel).mul(about.y.mul(1.0).add(1.05)));
    const wide = halo ? about.y.mul(26.0).add(d.mul(0.006)) : thick;
    m.positionNode = p.add(side.mul(about.x.mul(wide)));
    const across = varying(about.x);
    const own = varying(vec3(about.y, about.z, about.w));
    const reached = smoothstep(this.uReached, this.uReached.sub(30.0), own.y);
    const bright = mix(this.uForks, this.uMain, step(0.5, own.z)).mul(own.x.mul(0.85).add(0.15)).mul(reached);
    // It comes out of the cloud, and shows less the more rain there is before it.
    const seen = varying(smoothstep(CLOUDS + 60, CLOUDS - 170, p.y).mul(exp(d.mul(uRain).mul(-0.00042))));
    const off = abs(across);
    const shown = seen.mul(this.inFront());
    if (halo) {
      m.colorNode = vec3(0.42, 0.5, 1.0).mul(pow(clamp(off.oneMinus(), 0.0, 1.0), 2.6)).mul(bright).mul(shown).mul(0.42);
    } else {
      m.colorNode = mix(vec3(0.62, 0.68, 1.0), vec3(1.0, 0.97, 1.0), smoothstep(0.8, 0.2, off)).mul(smoothstep(1.0, 0.45, off)).mul(bright).mul(shown).mul(46.0);
    }
    m.opacityNode = float(1.0);
    const mesh = new Mesh(this.geometry, m);
    mesh.name = halo ? 'LightningGlow' : 'LightningBolt';
    mesh.frustumCulled = false;
    mesh.renderOrder = 4;
    return mesh;
  }

  /** `storm`: 0-1. `thin`: size of a pixel at a metre's distance. */
  public update(camera: PerspectiveCamera, dt: number, storm: number, thin: number): void {
    this.uPixel.value = thin;
    const force = Math.min(1, Math.max(0, (storm - LIGHTNING_FROM) / (1 - LIGHTNING_FROM)));
    if (this.age < 0) {
      if (storm < LIGHTNING_FROM) {
        this.wait = 1.2;
        return;
      }
      this.wait -= dt;
      if (this.wait > 0) return;
      this.begin(camera, force);
      // Sometimes several run together, sometimes one waits a good while.
      const mean = 11 - 7.2 * force;
      this.wait = 0.7 - Math.log(1 - 0.96 * Math.random()) * mean * 0.62;
    }
    this.age += dt;
    this.play(dt);
  }

  /** Strikes now, for trying it out. */
  public strike(camera: PerspectiveCamera, x?: number, z?: number): void {
    this.begin(camera, 1, false, x, z);
  }

  /** Builds a strike and holds it at its peak flash frame (for deterministic still captures via ?bolt=x,z). */
  public freezeStrike(camera: PerspectiveCamera, thin: number, x?: number, z?: number): void {
    this.uPixel.value = thin;
    this.begin(camera, 1, false, x, z);
    this.age = this.leader + 0.004;
    this.play(0.016);
  }

  private begin(camera: PerspectiveCamera, force: number, cloud = Math.random() < 0.56 - 0.16 * force, x?: number, z?: number): void {
    this.age = 0;
    this.inCloud = cloud;
    const eye = camera.position;
    camera.getWorldDirection(this.tmp);
    const heading = Math.atan2(this.tmp.z, this.tmp.x);
    // Most of them where one is looking: the rest are only heard, and seen on the land.
    const turn = Math.random() < 0.72 ? (Math.random() - 0.5) * 1.15 : (Math.random() - 0.5) * 2 * Math.PI;
    const nearest = 900 - 620 * force;
    const far = nearest + (3300 - nearest) * Math.random() ** 1.5;
    this.hit.set(x ?? eye.x + Math.cos(heading + turn) * far, 0, z ?? eye.z + Math.sin(heading + turn) * far);
    if (Math.max(Math.abs(this.hit.x), Math.abs(this.hit.z)) < SDF_HALF_XZ) this.climb();
    this.hit.y = Math.max(0, this.heightAt(this.hit.x, this.hit.z));

    const n = calm ? 0 : Math.floor(Math.random() * 4.4);
    this.leader = cloud || calm ? 0 : 0.022 + 0.026 * Math.random();
    this.strokes = [{ at: this.leader, power: 1, fade: calm ? 0.4 : 0.05 }];
    let at = this.leader;
    for (let k = 0; k < n; k++) {
      at += 0.042 + 0.085 * Math.random();
      this.strokes.push({ at, power: 0.35 + 0.6 * Math.random(), fade: 0.035 + 0.02 * Math.random() });
    }
    if (!calm && Math.random() < 0.4) this.strokes.push({ at: at + 0.004, power: 0.2, fade: 0.16 });

    const away = Math.hypot(this.hit.x - eye.x, this.hit.z - eye.z);
    if (cloud) {
      const up = 330 + 500 * Math.random();
      this.hit.y = up;
      for (const s of this.strokes) s.fade *= 1.7;
      this.strength = (0.35 + 0.5 * Math.random()) * Math.min(1, 1400 / away);
      this.geometry.setDrawRange(0, 0);
      this.dir.set(this.hit.x - eye.x, up + 120, this.hit.z - eye.z).normalize();
    } else {
      this.strength = Math.min(2.2, (1050 / Math.max(260, away)) ** 0.9);
      this.draw();
      this.dir.set(this.hit.x - eye.x, CLOUDS * 0.6, this.hit.z - eye.z).normalize();
    }
    uFlashDir.value.copy(this.dir);
    this.colour.setRGB(0.8, 0.88, 1.0);
    this.onStrike(this.hit.x, cloud ? 700 : CLOUDS * 0.35, this.hit.z, cloud ? 0.45 : 0.8 + 0.5 * Math.random());
  }

  private play(dt: number): void {
    const last = this.strokes[this.strokes.length - 1];
    if (this.age - dt > last.at + last.fade * 6) {
      this.age = -1;
      this.group.visible = false;
      uFlash.value.setRGB(0, 0, 0);
      if (this.lit) this.light.setFlash(null, this.colour, 0);
      this.lit = false;
      return;
    }
    // A picture lasts longer than a stroke: it keeps the brightest there was while it was taken.
    let main = 0;
    let first = 0;
    this.strokes.forEach((s, k) => {
      if (this.age < s.at) return;
      const since = Math.max(0, this.age - dt - s.at);
      const v = s.power * (0.82 * Math.exp(-since / s.fade) + 0.18 * Math.exp(-since / (s.fade * 3)));
      main = Math.max(main, v);
      if (k === 0) first = v;
    });
    const down = this.leader > 0 ? Math.min(1, this.age / this.leader) : 1;
    this.uReached.value = main > 0 ? 1e6 : 40 + this.longest * down;
    this.uMain.value = main > 0 ? main : 0.035;
    this.uForks.value = main > 0 ? first * 0.8 : 0.03;
    this.group.visible = !this.inCloud;
    uFlash.value.copy(this.colour).multiplyScalar(main * this.strength * (this.inCloud ? 0.95 : 0.6));
    if (!this.inCloud) {
      this.light.setFlash(this.dir, this.colour, main * this.strength * 1.5);
      this.lit = true;
    }
  }

  private heightAt(x: number, z: number): number {
    if (Math.max(Math.abs(x), Math.abs(z)) > SDF_HALF_XZ - 2) return this.world.land?.height(x, z) ?? 0;
    return this.world.surfaceNear(x, this.world.sampleBaseHeight2D(x, z), z);
  }

  /** On land it goes for whatever stands out nearby. */
  private climb(): void {
    let best = this.heightAt(this.hit.x, this.hit.z);
    const from = this.hit.clone();
    for (let k = 0; k < 40; k++) {
      const x = from.x + (Math.random() - 0.5) * 150;
      const z = from.z + (Math.random() - 0.5) * 150;
      const h = this.heightAt(x, z);
      if (h > best) {
        best = h;
        this.hit.set(x, h, z);
      }
    }
  }

  /** A crooked way from one point to another: halves that bend, and halves of those, down to a few metres. */
  private crooked(from: Vector3, to: Vector3, bend: number): Vector3[] {
    let points = [from, to];
    let length = from.distanceTo(to);
    while (length > 9 && points.length < 260) {
      const next: Vector3[] = [points[0]];
      for (let i = 1; i < points.length; i++) {
        const [a, b] = [points[i - 1], points[i]];
        const l = a.distanceTo(b) * bend * (0.35 + Math.random());
        const m = a.clone().add(b).multiplyScalar(0.5);
        const [u, v, w] = [Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5];
        m.x += u * l * 2;
        m.y += v * l * 0.9;
        m.z += w * l * 2;
        next.push(m, b);
      }
      points = next;
      length /= 2;
    }
    return points;
  }

  private draw(): void {
    const top = new Vector3(this.hit.x + (Math.random() - 0.5) * 620, CLOUDS + 90, this.hit.z + (Math.random() - 0.5) * 620);
    const channels: Channel[] = [];
    const way = this.crooked(top, this.hit.clone(), 0.17);
    channels.push({ points: way, width: 1, start: 0, main: true });
    let total = 0;
    const lengths = way.map((p, i) => (total += i ? p.distanceTo(way[i - 1]) : 0));
    this.longest = total;
    // Forks lean out and down, long ones near the cloud; most have forks of their own.
    const fork = (from: Vector3, along: Vector3, start: number, size: number, width: number, depth: number): void => {
      const out = new Vector3(Math.random() - 0.5, 0, Math.random() - 0.5).normalize();
      const end = from
        .clone()
        .addScaledVector(along, size * (0.55 + 0.35 * Math.random()))
        .addScaledVector(out, size * (0.45 + 0.5 * Math.random()));
      end.y = Math.max(end.y - size * 0.12, this.hit.y + 25);
      const points = this.crooked(from.clone(), end, 0.2);
      channels.push({ points, width, start, main: false });
      if (depth === 0) return;
      let gone = 0;
      for (let i = 2; i < points.length - 2; i++) {
        gone += points[i].distanceTo(points[i - 1]);
        if (Math.random() > 5.5 / points.length) continue;
        const a = points[i].clone().sub(points[i - 2]).normalize();
        fork(points[i], a, start + gone, size * (0.25 + 0.3 * Math.random()), width * 0.55, depth - 1);
      }
    };
    const forks = 6 + Math.floor(Math.random() * 7);
    for (let k = 0; k < forks; k++) {
      const i = Math.min(way.length - 4, 3 + Math.floor((way.length - 8) * Math.random() ** 1.25));
      const a = way[i + 2].clone().sub(way[i]).normalize();
      const left = 1 - lengths[i] / total;
      fork(way[i], a, lengths[i], (150 + 360 * Math.random()) * (0.35 + left), 0.3 + 0.28 * Math.random(), 2);
    }

    let v = 0;
    let n = 0;
    const [pos, tan, about, index] = [this.a.array, this.tangent.array, this.about.array, this.index.array];
    for (const c of channels) {
      if (v + c.points.length * 2 > MAX_POINTS * 2) break;
      let gone = c.start;
      c.points.forEach((p, i) => {
        const [a, b] = [c.points[Math.max(0, i - 1)], c.points[Math.min(c.points.length - 1, i + 1)]];
        if (i) gone += p.distanceTo(a);
        const taper = c.main ? 1 : 1 - 0.8 * (i / (c.points.length - 1));
        for (const side of [-1, 1]) {
          pos.set([p.x, p.y, p.z], v * 3);
          tan.set([b.x - a.x, b.y - a.y, b.z - a.z], v * 3);
          about.set([side, c.width * taper, gone, c.main ? 1 : 0], v * 4);
          v++;
        }
        if (i) {
          index.set([v - 4, v - 3, v - 2, v - 3, v - 1, v - 2], n);
          n += 6;
        }
      });
    }
    for (const b of [this.a, this.tangent, this.about, this.index]) b.needsUpdate = true;
    this.geometry.setDrawRange(0, n);
  }
}
