import { Color, DataTexture, LinearFilter, LinearMipmapLinearFilter, Matrix3, RepeatWrapping, RGBAFormat, UnsignedByteType, Vector3 } from 'three';
import { atan, clamp, float, Fn, If, length, log2, max, mix, normalize, smoothstep, texture, uniform, vec2, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { uFlash, uRain } from '../atmosphere/storm.js';
import { LIGHT } from '../core/device.js';

const W = 512;
const H = 1024;
/** Metres to a texel: streaks are as long and as thin as those of the drops close by (`Rain`). */
const TEXEL = 0.005;

/** Falling drops as a picture that can be laid side by side: red, one by one; blue, their gusts. */
function paint(): DataTexture {
  const px = new Float32Array(W * H * 3);
  let s = 90210;
  const random = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) | 0;
    return (s >>> 0) / 4294967296;
  };
  for (let k = 0; k < 7000; k++) {
    const x = random() * W;
    const y = random() * H;
    const len = 22 + 13 * random();
    // Hundreds of faint ones to each bright one, and none quite in line with the next.
    const own = 0.09 + 0.9 * Math.pow(random(), 7);
    const lean = (random() - 0.5) * 0.09;
    for (let j = 0; j < len; j++) {
      const t = j / len;
      const v = own * Math.min(1, t * 3.4) * Math.min(1, (1 - t) * 2.6);
      const at = x + lean * j + W;
      const x0 = Math.floor(at);
      const f = at - x0;
      const row = (Math.floor(y) + j) % H;
      for (const [dx, w] of [[0, 1 - f], [1, f]] as const) {
        const i = (row * W + ((x0 + dx) % W)) * 3;
        px[i] = Math.min(1, px[i] + v * w);
      }
    }
  }
  // Soft patches, for sheets of rain thicker here than there.
  const grid = 8;
  const knots = Array.from({ length: grid * grid * 2 }, random);
  const soft = (t: number): number => t * t * (3 - 2 * t);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const gx = (x / W) * grid;
      const gy = (y / H) * grid * 2;
      const [ix, iy] = [Math.floor(gx), Math.floor(gy)];
      const [fx, fy] = [soft(gx - ix), soft(gy - iy)];
      const at = (a: number, b: number): number => knots[((iy + b) % (grid * 2)) * grid + ((ix + a) % grid)];
      px[(y * W + x) * 3 + 2] = (at(0, 0) * (1 - fx) + at(1, 0) * fx) * (1 - fy) + (at(0, 1) * (1 - fx) + at(1, 1) * fx) * fy;
    }
  }
  const data = new Uint8Array(W * H * 4);
  for (let i = 0; i < W * H; i++) {
    for (let c = 0; c < 3; c++) data[i * 4 + c] = Math.round(px[i * 3 + c] * 255);
    data[i * 4 + 3] = 255;
  }
  const t = new DataTexture(data, W, H, RGBAFormat, UnsignedByteType);
  t.wrapS = t.wrapT = RepeatWrapping;
  t.magFilter = LinearFilter;
  t.minFilter = LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.needsUpdate = true;
  return t;
}

/** Metres to each sheet of rain, and how strong it looks. The further, the more drops there are and the less each one shows. */
const SHEETS = [
  { far: 5, strength: 0.24 },
  { far: 10, strength: 0.26 },
  { far: 20, strength: 0.32 },
  { far: 40, strength: 0.4 },
].slice(LIGHT ? 1 : 0);

const uAxes = uniform(new Matrix3());
const uFallen = uniform(0);
const uPixel = uniform(0.001);
const uCovered = uniform(0);
const uLight = uniform(new Color(0.3, 0.32, 0.35));

const _a = new Vector3();
const _u = new Vector3();
const _v = new Vector3();

/** `relative`: velocity of the drops against the camera. `covered`: share of the surroundings under a roof. */
export function moveRainVeil(relative: Vector3, dt: number, pixel: number, covered: number, light: Color): void {
  const speed = Math.max(0.1, relative.length());
  _a.copy(relative).divideScalar(speed);
  _u.set(0, 0, 1).addScaledVector(_a, -_a.z).normalize();
  _v.crossVectors(_a, _u);
  uAxes.value.set(_u.x, _u.y, _u.z, _v.x, _v.y, _v.z, _a.x, _a.y, _a.z);
  uFallen.value = (uFallen.value + Math.min(speed, 30) * dt) % 240;
  uPixel.value = pixel;
  uCovered.value += (covered - uCovered.value) * Math.min(1, dt * 4);
  uLight.value.copy(light);
}

/**
 * Rain too thin to be drawn drop by drop: a few sheets of it around the camera, each hidden by whatever stands nearer. Every
 * streak is its real size, so from some twenty metres on they melt into a shimmer, and into plain haze (`AirVolume`) after
 * that. `view`: what each pixel shows, in the space of the camera, and `away`, how far it is.
 */
export function rainVeil(colour: Node<'vec3'>, view: Node<'vec3'>, away: Node<'float'>, camToWorld: Node<'mat4'>): Node<'vec3'> {
  const picture = paint();
  return Fn(() => {
    const out = colour.toVar();
    If(uRain.greaterThan(0.004), () => {
      const dir = normalize(camToWorld.mul(vec4(normalize(view), 0.0)).xyz);
      const axes = uAxes as unknown as Node<'mat3'>;
      const p = axes.mul(dir).toVar();
      const wide = max(length(p.xy), 0.02).toVar();
      const round = atan(p.y, p.x).div(Math.PI * 2);
      // Straight up or down the rain comes to a point: the drops nearby take care of that.
      const poles = smoothstep(0.1, 0.42, wide);
      const veil = float(0.0).toVar();
      SHEETS.forEach((sheet, i) => {
        const round_ = Math.round((2 * Math.PI * sheet.far) / (W * TEXEL));
        const along = p.z.div(wide).mul(sheet.far).sub(uFallen.mul(1 - 0.05 * i));
        const at = vec2(round.mul(round_).add(i * 0.37), along.div(H * TEXEL));
        const level = max(log2(uPixel.mul(2 * sheet.far).div(TEXEL)), 0.0);
        const drops = texture(picture, at).level(level).r;
        // It never falls evenly: thicker and thinner stretches go by with the wind.
        const gust = texture(picture, vec2(round.mul(2.0).add(uFallen.mul(0.004 + 0.002 * i)), along.div(sheet.far * 2.4))).level(float(1.0)).b;
        const there = smoothstep(0.65, 1.1, away.mul(wide).div(sheet.far));
        const roof = sheet.far < 30 ? uCovered.mul(1.6).oneMinus() : float(1.0);
        veil.addAssign(drops.mul(there).mul(clamp(roof, 0.0, 1.0)).mul(gust.mul(1.3).add(0.3)).mul(sheet.strength));
      });
      const strength = clamp(veil.mul(poles).mul(uRain.mul(0.85).add(0.15)), 0.0, 0.5);
      out.assign(mix(out, uLight.mul(1.12).add(uFlash.mul(0.3)), strength));
    });
    return out;
  })() as unknown as Node<'vec3'>;
}
