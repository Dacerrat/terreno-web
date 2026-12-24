import { Color, DataTexture, LinearFilter, LinearMipmapLinearFilter, Matrix3, RepeatWrapping, RGBAFormat, UnsignedByteType, Vector3 } from 'three';
import { atan, clamp, float, Fn, If, length, log2, max, mix, normalize, smoothstep, texture, uniform, vec2, vec4 } from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { uFlash, uRain } from '../atmosphere/storm.js';

const W = 256;
const H = 512;

/** Falling drops as a picture that can be laid side by side: red, many and thin; green, few and bright; blue, their gusts. */
function paint(): DataTexture {
  const px = new Float32Array(W * H * 3);
  let s = 90210;
  const random = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) | 0;
    return (s >>> 0) / 4294967296;
  };
  const streaks = (channel: number, count: number, short: number, long: number, bright: number): void => {
    for (let k = 0; k < count; k++) {
      const x = random() * W;
      const y = random() * H;
      const len = short + (long - short) * random();
      const own = bright * (0.35 + 0.65 * random());
      for (let j = 0; j < len; j++) {
        const t = j / len;
        const v = own * Math.min(1, t * 5) * Math.min(1, (1 - t) * 3);
        const x0 = Math.floor(x);
        const f = x - x0;
        const row = (((Math.floor(y) + j) % H) + H) % H;
        for (const [dx, w] of [[0, 1 - f], [1, f]] as const) {
          const i = (row * W + ((x0 + dx) % W)) * 3 + channel;
          px[i] = Math.min(1, px[i] + v * w);
        }
      }
    }
  };
  streaks(0, 1500, 14, 34, 0.75);
  streaks(1, 260, 26, 46, 1);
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

/** Metres to each sheet of rain, how many pictures go round it, how high one is, and how strong it looks. */
const SHEETS = [
  { far: 10, round: 26, high: 5, strength: 0.34, bright: true },
  { far: 27, round: 34, high: 10, strength: 0.3, bright: false },
  { far: 75, round: 40, high: 24, strength: 0.26, bright: false },
] as const;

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
 * Rain between some ten and a hundred metres away, where a drop is thinner than a pixel and only their going by shows:
 * three sheets of it around the camera, each hidden by whatever stands nearer. `view`: what each pixel shows, in the space
 * of the camera.
 */
export function rainVeil(colour: Node<'vec3'>, view: Node<'vec3'>, camToWorld: Node<'mat4'>): Node<'vec3'> {
  const picture = paint();
  return Fn(() => {
    const out = colour.toVar();
    If(uRain.greaterThan(0.004), () => {
      const away = length(view);
      const dir = normalize(camToWorld.mul(vec4(view.div(max(away, 0.001)), 0.0)).xyz);
      const axes = uAxes as unknown as Node<'mat3'>;
      const p = axes.mul(dir).toVar();
      const wide = max(length(p.xy), 0.02).toVar();
      const round = atan(p.y, p.x).div(Math.PI * 2);
      // Straight up or down the rain comes to a point: the drops nearby take care of that.
      const poles = smoothstep(0.1, 0.42, wide);
      const veil = float(0.0).toVar();
      SHEETS.forEach((sheet, i) => {
        const along = p.z.div(wide).mul(sheet.far).sub(uFallen.mul(1 - 0.06 * i));
        const at = vec2(round.mul(sheet.round).add(i * 0.37), along.div(sheet.high));
        const texel = (2 * Math.PI * sheet.far) / sheet.round / W;
        const level = max(log2(uPixel.mul(2 * sheet.far).div(texel)), 0.0);
        const drops = texture(picture, at).level(level);
        const gust = texture(picture, vec2(round.mul(2.0).add(uFallen.mul(0.004 + 0.002 * i)), along.div(sheet.high * 7))).level(float(1.0)).b;
        const there = smoothstep(0.7, 1.05, away.mul(wide).div(sheet.far));
        const seen = sheet.bright ? drops.r.mul(0.7).add(drops.g.mul(0.8)) : drops.r;
        const roof = sheet.far < 40 ? uCovered.mul(1.6).oneMinus() : float(1.0);
        veil.addAssign(seen.mul(there).mul(clamp(roof, 0.0, 1.0)).mul(gust.mul(1.1).add(0.35)).mul(sheet.strength));
      });
      const strength = clamp(veil.mul(poles).mul(uRain.mul(0.85).add(0.15)), 0.0, 0.75);
      out.assign(mix(out, uLight.mul(1.2).add(uFlash.mul(0.3)), strength));
    });
    return out;
  })() as unknown as Node<'vec3'>;
}
