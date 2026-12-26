import type { Engraved } from './engraver.js';
import { HALF } from './relief.js';
import { drawSprites, type Sprite, type Sprites } from './sprites.js';
import { type ChartId, clamp, hash, mix, noise, type Point, scaleOf, type Size, smooth, type Voyage, VOYAGES } from './voyages.js';

/**
 * An old sea chart that comes alive: a ship sails along its course as the page loads, and uncovers the coast as it goes
 * by. Nothing is drawn stroke by stroke here: the graphics chip only moves pictures that were made beforehand, and works
 * out the waves and the trembling of the ink. A picture has to cost next to nothing, for the page is loading meanwhile.
 */
export type { ChartId };

export type ChartMessage =
  | ({ kind: 'open'; canvas: OffscreenCanvas; chart: ChartId; engraver: MessagePort; still: boolean } & Size)
  | ({ kind: 'size' } & Size)
  | { kind: 'sail'; fraction: number; hurry?: boolean };

/** Metres from one patch of cloud to the next. */
const CLOUD_GAP = 74;
/** Cells to a side of the grid that says what the ship has seen, and metres it covers. */
const KNOWN = 96;
const KNOWN_SPAN = 2.3 * HALF;
/** Numbers for each sprite: place, half its size, turn, part of the sheet and strength. */
const PER_SPRITE = 11;
const MOST_SPRITES = 1400;

const SHEET_VS = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`;

const SHEET_FS = `#version 300 es
precision highp float;
uniform vec2 uSize;
uniform vec3 uView;   // middle of the picture, metres, and pixels to a metre
uniform vec4 uArea;   // the part of the world that is on the plate
uniform vec3 uRose;   // place and radius, pixels
uniform float uTime, uStep, uPen, uInked, uSway, uFade;
uniform sampler2D uPaper, uPlate, uOffing, uKnown, uGrain;
out vec4 colour;
void main() {
  vec2 p = vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y);
  vec3 c = texture(uPaper, p / uSize).rgb;
  // Lines of the winds, from the rose to every corner.
  vec2 o = p - uRose.xy;
  float r = length(o);
  float turn = (atan(o.y, o.x) + uSway) / 0.19634954;
  float off = abs(fract(turn + 0.5) - 0.5) * 0.19634954 * r;
  c = mix(c, vec3(0.227, 0.149, 0.078), 0.17 * smoothstep(uPen * 0.95, uPen * 0.15, off) * step(uRose.z * 1.25, r));
  if (uInked > 0.0) {
    vec2 w = (p - uSize * 0.5) / uView.z + uView.xy;
    vec4 grain = texture(uGrain, w * 0.0009 + 0.5);
    float seen = smoothstep(0.36, 0.62, texture(uKnown, w / ${KNOWN_SPAN.toFixed(1)} + 0.5).r + (grain.b - 0.5) * 0.4) * uInked;
    if (seen > 0.0) {
      // The hand that draws it again, a few times a second.
      vec2 shake = (texture(uGrain, w * 0.0011 + uStep * vec2(0.371, 0.613)).rg - 0.5) * 3.4 * uPen / uView.z;
      vec2 at = (w + shake - uArea.xy) / uArea.zw;
      vec2 inside = step(vec2(0.0), at) * step(at, vec2(1.0));
      vec4 ink = texture(uPlate, at) * inside.x * inside.y;
      vec3 drawn = c * (1.0 - ink.a + ink.rgb);
      float away = texture(uOffing, (w + shake) / ${(2 * HALF).toFixed(1)} + 0.5).r;
      if (away > 0.5) {
        // Waves that come in, one after the other.
        float line = 0.0;
        for (int i = 0; i < 4; i++) {
          float k = mod(float(i) - uTime * 0.34, 4.0);
          float d = abs(away - 7.0 - k * 21.0) * uView.z;
          float pen = (1.2 - k * 0.19) * uPen;
          line = max(line, smoothstep(pen + 0.7, pen - 0.7, d) * 0.95 * pow(sin(3.14159 * (k + 0.35) / 4.4), 0.7) * (1.0 - k * 0.12));
        }
        drawn *= mix(vec3(1.0), vec3(0.224, 0.345, 0.416), line);
      }
      c = mix(c, drawn, seen);
    }
  }
  colour = vec4(c, 1.0) * uFade;
}`;

const SPRITE_VS = `#version 300 es
layout(location = 0) in vec4 aPlace;  // middle and half size, pixels
layout(location = 1) in vec3 aTurn;   // turn, strength, and where it is held
layout(location = 2) in vec4 aPart;
uniform vec2 uSize;
out vec2 vAt;
out float vStrength;
void main() {
  vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec2 o = (q * 2.0 - 1.0) * aPlace.zw;
  float s = sin(aTurn.x), c = cos(aTurn.x);
  vec2 p = (aPlace.xy + vec2(o.x * c - o.y * s, o.x * s + o.y * c)) / uSize * 2.0 - 1.0;
  gl_Position = vec4(p.x, -p.y, 0.0, 1.0);
  vAt = mix(aPart.xy, aPart.zw, q);
  vStrength = aTurn.y;
}`;

const SPRITE_FS = `#version 300 es
precision mediump float;
uniform sampler2D uSheet;
uniform float uFade;
in vec2 vAt;
in float vStrength;
out vec4 colour;
void main() { colour = texture(uSheet, vAt) * (vStrength * uFade); }`;

type View = [number, number, number];

interface Program {
  program: WebGLProgram;
  names: string[];
  at: Record<string, WebGLUniformLocation | null>;
}

class Chart {
  private readonly gl: WebGL2RenderingContext;
  private readonly voyage: Voyage;
  private readonly sheet: Program;
  private readonly stamp: Program;
  /** Drivers that build shaders on other threads say when they are done. */
  private readonly aside: { COMPLETION_STATUS_KHR: number } | null;
  private ready = false;
  private tried = 0;
  private readonly textures: Record<'paper' | 'plate' | 'offing' | 'known' | 'grain' | 'sprites', WebGLTexture>;
  private readonly buffer: WebGLBuffer;
  private readonly list = new Float32Array(MOST_SPRITES * PER_SPRITE);
  private count = 0;
  private W = 1;
  private H = 1;
  private px = 1;
  private sprites!: Sprites;
  private papered = false;
  private plated = false;
  private area: [number, number, number, number] = [0, 0, 1, 1];
  private inkedAt = -1;
  private ripples: Point[] = [];
  private readonly seen = new Uint8Array(KNOWN * KNOWN);
  private readonly ragged = new Float32Array(KNOWN * KNOWN);
  private readonly puffs: { x: number; z: number; r: number; kind: number; left: number; out: Point }[] = [];
  private readonly way: { at: Point; gone: number }[] = [];
  private wanted = 0;
  private shown = 0;
  private hurry = false;
  private time = 0;
  private last = 0;
  private flip = 1;
  private step = 0;

  constructor(
    private readonly canvas: OffscreenCanvas,
    chart: ChartId,
    size: Size,
    private readonly still: boolean,
  ) {
    const gl = canvas.getContext('webgl2', { alpha: true, antialias: false, depth: false, stencil: false });
    if (!gl) throw new Error('WebGL 2');
    this.gl = gl;
    this.aside = gl.getExtension('KHR_parallel_shader_compile') as { COMPLETION_STATUS_KHR: number } | null;
    this.voyage = VOYAGES[chart];
    this.sheet = this.program(SHEET_VS, SHEET_FS, ['uSize', 'uView', 'uArea', 'uRose', 'uTime', 'uStep', 'uPen', 'uInked', 'uSway', 'uFade', 'uPaper', 'uPlate', 'uOffing', 'uKnown', 'uGrain']);
    this.stamp = this.program(SPRITE_VS, SPRITE_FS, ['uSize', 'uSheet', 'uFade']);
    const texture = (): WebGLTexture => gl.createTexture()!;
    this.textures = { paper: texture(), plate: texture(), offing: texture(), known: texture(), grain: texture(), sprites: texture() };
    this.buffer = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.list.byteLength, gl.DYNAMIC_DRAW);
    for (const [i, n, from] of [[0, 4, 0], [1, 3, 4], [2, 4, 7]]) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, n, gl.FLOAT, false, PER_SPRITE * 4, from * 4);
      gl.vertexAttribDivisor(i, 1);
    }
    this.makeGrain();
    this.layCourse();
    this.layClouds();
    for (let k = 0; k < this.ragged.length; k++) this.ragged[k] = (noise((k % KNOWN) / 5, Math.floor(k / KNOWN) / 5) - 0.5) * 0.4;
    this.resize(size);
  }

  resize({ width, height, ratio }: Size): void {
    this.px = ratio;
    this.W = this.canvas.width = Math.max(1, Math.round(width * ratio));
    this.H = this.canvas.height = Math.max(1, Math.round(height * ratio));
    this.sprites = drawSprites(ratio, this.shipSize(), this.rose()[2]);
    const { gl } = this;
    this.pick(this.textures.sprites, gl.LINEAR_MIPMAP_LINEAR);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.sprites.sheet);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.generateMipmap(gl.TEXTURE_2D);
  }

  sail(fraction: number, hurry = false): void {
    this.wanted = Math.max(this.wanted, fraction);
    this.hurry ||= hurry;
  }

  /** Something from the engraver. */
  take(m: Engraved): void {
    const { gl } = this;
    if (m.kind === 'paper') {
      this.pick(this.textures.paper, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, m.paper);
      m.paper.close();
      this.papered = true;
    } else if (m.kind === 'plate') {
      this.area = m.area;
      this.ripples = m.ripples;
      this.pick(this.textures.plate, gl.LINEAR);
      gl.texStorage2D(gl.TEXTURE_2D, Math.floor(Math.log2(Math.max(m.width, m.height))) + 1, gl.RGBA8, m.width, m.height);
      this.pick(this.textures.offing, gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, m.side, m.side, 0, gl.RED, gl.FLOAT, m.offing);
    } else if (m.kind === 'tile') {
      this.pick(this.textures.plate, gl.LINEAR);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, m.x, m.y, gl.RGBA, gl.UNSIGNED_BYTE, m.tile);
      m.tile.close();
      if (!this.plated) this.inkedAt = this.time;
      this.plated = true;
    } else {
      this.pick(this.textures.plate, gl.LINEAR_MIPMAP_LINEAR);
      gl.generateMipmap(gl.TEXTURE_2D);
    }
  }

  // ---- What is made once ----

  private program(vs: string, fs: string, names: string[]): Program {
    const { gl } = this;
    const program = gl.createProgram()!;
    for (const [type, code] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const shader = gl.createShader(type)!;
      gl.shaderSource(shader, code);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    return { program, names, at: {} };
  }

  /** Whether the shaders are built, without waiting for them. The first time that they are, everything is tried out. */
  private built(): boolean {
    if (this.ready) return true;
    const { gl } = this;
    const pair = [this.sheet, this.stamp];
    if (this.aside && !pair.every(({ program }) => gl.getProgramParameter(program, this.aside!.COMPLETION_STATUS_KHR))) return false;
    for (const p of pair) {
      if (!gl.getProgramParameter(p.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p.program) ?? 'shader');
      for (const n of p.names) p.at[n] = gl.getUniformLocation(p.program, n);
    }
    this.ready = true;
    return true;
  }

  private pick(texture: WebGLTexture, small: number, wrap: number = this.gl.CLAMP_TO_EDGE): void {
    const { gl } = this;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, small);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  }

  private makeGrain(): void {
    const { gl } = this;
    const n = 64;
    const data = new Uint8Array(n * n * 4);
    // Repeats without a seam: each point is the mean of its neighbours round the corner.
    const raw = Float32Array.from({ length: n * n * 4 }, (_, i) => hash(i, 17));
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        for (let c = 0; c < 4; c++) {
          let v = 0;
          for (const j of [0, 1]) for (const i of [0, 1]) v += raw[(((y + j) % n) * n + ((x + i) % n)) * 4 + c] / 4;
          data[(y * n + x) * 4 + c] = 255 * clamp(0.5 + (v - 0.5) * 1.8);
        }
      }
    }
    this.pick(this.textures.grain, gl.LINEAR, gl.REPEAT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  }

  private layCourse(): void {
    const p = this.voyage.course;
    const at = (i: number): Point => p[clamp(i, 0, p.length - 1)];
    let gone = 0;
    let before: Point | null = null;
    for (let i = 0; i < p.length - 1; i++) {
      for (let s = 0; s < 1; s += 1 / 24) {
        const [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
        const q = [0, 1].map((k) => 0.5 * (2 * b[k] + (c[k] - a[k]) * s + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * s * s + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * s ** 3)) as Point;
        if (before) gone += Math.hypot(q[0] - before[0], q[1] - before[1]);
        this.way.push({ at: q, gone });
        before = q;
      }
    }
  }

  private along(f: number): { at: Point; dir: Point } {
    const { way } = this;
    const goal = clamp(f) * way[way.length - 1].gone;
    let [i, j] = [1, way.length - 1];
    while (i < j) {
      const m = (i + j) >> 1;
      if (way[m].gone < goal) i = m + 1;
      else j = m;
    }
    const [a, b] = [way[i - 1], way[i]];
    const k = clamp((goal - a.gone) / Math.max(1e-6, b.gone - a.gone));
    return { at: [mix(a.at[0], b.at[0], k), mix(a.at[1], b.at[1], k)], dir: [b.at[0] - a.at[0], b.at[1] - a.at[1]] };
  }

  private layClouds(): void {
    const n = Math.ceil(KNOWN_SPAN / CLOUD_GAP);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const x = (i - n / 2 + (j % 2) * 0.5 + hash(i, j) * 0.5) * CLOUD_GAP;
        const z = (j - n / 2 + hash(j, i + 9) * 0.5) * CLOUD_GAP;
        this.puffs.push({ x, z, r: 50 + hash(i + 3, j) * 34, kind: Math.floor(hash(i, j + 5) * 4), left: 1, out: [0, 0] });
      }
    }
  }

  // ---- Picture by picture ----

  private shipSize(): number {
    return clamp(Math.min(this.W, this.H) * 0.052, 27 * this.px, 48 * this.px);
  }

  private rose(): [number, number, number] {
    const { W, H, px } = this;
    const small = Math.min(W, H) / px < 560;
    const r = clamp(Math.min(W, H) * 0.125, 40 * px, 104 * px);
    const gap = (small ? 34 : 62) * px;
    return [W - gap - r, gap + r, r];
  }

  private view(): View {
    const { from, to } = this.voyage;
    const k = smooth(0, 1, this.shown);
    const { at } = this.along(this.shown);
    // Evenly to the eye: the scale is what goes from one to the other.
    const scale = mix(scaleOf(this.W, this.H, [from[2], from[3]]), scaleOf(this.W, this.H, [to[2], to[3]]), k);
    // On a narrow screen the ship would sail out of the picture.
    const chase = this.W > this.H ? 0.22 : 0.72;
    const sway = this.still ? 0 : 7;
    return [mix(mix(from[0], to[0], k), at[0], chase) + Math.sin(this.time * 0.31) * sway, mix(mix(from[1], to[1], k), at[1], chase * 0.6) + Math.cos(this.time * 0.23) * sway, scale];
  }

  private reach(): number {
    return mix(150, 330, smooth(0, 0.7, this.shown)) + smooth(0.68, 0.96, this.shown) * 1100;
  }

  frame(now: number): void {
    if (!this.built()) return;
    if (!this.papered || this.tried < 3) {
      // Out of sight, under the page's own paper: the driver finishes its work with the first pictures, which takes a while.
      this.drawSheet(this.view());
      this.count = 0;
      this.addCompass();
      this.drawSprites();
      if (this.papered) this.tried++;
      this.last = now;
      return;
    }
    // After a halt it goes on from where it was, without a leap.
    const dt = Math.min(0.05, this.last ? (now - this.last) / 1000 : 0);
    this.last = now;
    this.time += dt;
    this.step = dt;
    // Never quite still: between one piece of news and the next it goes on a little by itself.
    const goal = this.hurry ? 1 : Math.min(0.985, this.wanted + 0.05);
    const by = (goal - this.shown) * (1 - Math.exp(-dt * (this.hurry ? 5 : 1.5)));
    this.shown = clamp(this.shown + Math.max(0, Math.min(by, dt * (this.hurry ? 1.6 : 0.42))));
    this.uncover(dt);
    const view = this.view();
    this.drawSheet(view);
    this.count = 0;
    this.addRipples(view);
    this.addCourse(view);
    if (!this.still) this.addSerpent(view);
    this.addShip(view);
    this.addClouds(view);
    if (!this.still) {
      this.addWind();
      this.addGulls();
    }
    this.addCompass();
    this.drawSprites();
  }

  private uncover(dt: number): void {
    const { at } = this.along(this.shown);
    const reach = this.reach();
    const cell = KNOWN_SPAN / KNOWN;
    for (let k = 0; k < this.seen.length; k++) {
      if (this.seen[k] === 255) continue;
      const d = Math.hypot(((k % KNOWN) + 0.5) * cell - KNOWN_SPAN / 2 - at[0], (Math.floor(k / KNOWN) + 0.5) * cell - KNOWN_SPAN / 2 - at[1]) / (reach * 1.12);
      const v = 255 * smooth(1.12, 0.8, d + this.ragged[k]);
      if (v > this.seen[k]) this.seen[k] = v;
    }
    for (const p of this.puffs) {
      if (p.left === 0) continue;
      if (p.left === 1) {
        const d = Math.hypot(p.x - at[0], p.z - at[1]);
        if (d >= reach) continue;
        p.out = [(p.x - at[0]) / (d + 1), (p.z - at[1]) / (d + 1)];
      }
      p.left = Math.max(0, p.left - dt * 1.5);
    }
  }

  /** It shows by itself, without a word from the page, which is busy just then and would keep it waiting. */
  private fade(): number {
    return this.tried < 3 ? 0 : smooth(0, 0.3, this.time);
  }

  private drawSheet(view: View): void {
    const { gl, W, H, textures, time } = this;
    const { program, at } = this.sheet;
    this.pick(textures.known, gl.LINEAR);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, KNOWN, KNOWN, 0, gl.RED, gl.UNSIGNED_BYTE, this.seen);
    gl.viewport(0, 0, W, H);
    gl.disable(gl.BLEND);
    gl.useProgram(program);
    for (const [i, name] of (['paper', 'plate', 'offing', 'known', 'grain'] as const).entries()) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, textures[name]);
      gl.uniform1i(at[`u${name[0].toUpperCase()}${name.slice(1)}`], i);
    }
    gl.uniform2f(at.uSize, W, H);
    gl.uniform3f(at.uView, ...view);
    gl.uniform4f(at.uArea, ...this.area);
    gl.uniform3f(at.uRose, ...this.rose());
    gl.uniform1f(at.uTime, time);
    gl.uniform1f(at.uFade, this.fade());
    gl.uniform1f(at.uStep, this.still ? 0 : Math.floor(time * 9) % 64);
    gl.uniform1f(at.uPen, this.px);
    gl.uniform1f(at.uInked, this.tried < 3 ? 1 : this.plated ? smooth(0, 0.6, time - this.inkedAt) : 0);
    gl.uniform1f(at.uSway, this.still ? 0 : Math.sin(time * 0.17) * 0.035);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private add(s: Sprite, x: number, y: number, k = 1, turn = 0, strength = 1, kx = k): void {
    if (this.count >= MOST_SPRITES || strength <= 0.01) return;
    const [w, h] = [s.w * kx, s.h * k];
    // It is placed by its middle, and held by another point.
    const [ox, oy] = [(0.5 - s.x) * w, (0.5 - s.y) * h];
    const [sin, cos] = [Math.sin(turn), Math.cos(turn)];
    const o = this.count++ * PER_SPRITE;
    const l = this.list;
    l[o] = x + ox * cos - oy * sin;
    l[o + 1] = y + ox * sin + oy * cos;
    l[o + 2] = w / 2;
    l[o + 3] = h / 2;
    l[o + 4] = turn;
    l[o + 5] = strength;
    l[o + 7] = s.uv[0];
    l[o + 8] = s.uv[1];
    l[o + 9] = s.uv[2];
    l[o + 10] = s.uv[3];
  }

  private drawSprites(): void {
    const { gl, W, H } = this;
    gl.useProgram(this.stamp.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures.sprites);
    gl.uniform1i(this.stamp.at.uSheet, 0);
    gl.uniform1f(this.stamp.at.uFade, this.fade());
    gl.uniform2f(this.stamp.at.uSize, W, H);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.list, 0, this.count * PER_SPRITE);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
  }

  private place(x: number, z: number, [cx, cz, s]: View): Point {
    return [(x - cx) * s + this.W / 2, (z - cz) * s + this.H / 2];
  }

  /** 0-1: how well a place is known by now. */
  private known(x: number, z: number): number {
    const [i, j] = [Math.floor((x / KNOWN_SPAN + 0.5) * KNOWN), Math.floor((z / KNOWN_SPAN + 0.5) * KNOWN)];
    return i < 0 || j < 0 || i >= KNOWN || j >= KNOWN ? 0 : this.seen[j * KNOWN + i] / 255;
  }

  private addRipples(view: View): void {
    if (!this.plated) return;
    const { px, W, H } = this;
    for (const [i, [x, z]] of this.ripples.entries()) {
      const [u, v] = this.place(x, z, view);
      if (u < -40 || v < -40 || u > W + 40 || v > H + 40) continue;
      const beat = this.still ? 0 : Math.sin(this.time * 1.7 + i * 2.1);
      this.add(this.sprites.ripple, u + beat * 3 * px, v - Math.abs(beat) * 2 * px, 1, 0, smooth(0.4, 0.9, this.known(x, z)));
    }
  }

  private addCourse(view: View): void {
    const { px, shown } = this;
    const total = this.way[this.way.length - 1].gone;
    const gap = (13 * px) / view[2] / total;
    const size = (2.6 * px) / 18;
    for (let f = gap * 0.25; f < shown - gap; f += gap) {
      const { at, dir } = this.along(f);
      this.add(this.sprites.dash, ...this.place(...at, view), size, Math.atan2(dir[1], dir[0]), 0.92);
    }
    // An X where it lands, once that part of the chart is known.
    const mark = smooth(0.58, 0.7, shown);
    if (mark <= 0) return;
    const [x, y] = this.place(...this.along(1).at, view);
    const r = 9 * px * (this.still ? 1 : 1 + Math.sin(this.time * 3.4) * 0.1);
    for (const [side, k] of [[1, clamp(mark * 2)], [-1, clamp(mark * 2 - 1)]]) {
      if (k > 0) this.add(this.sprites.dash, x - side * r * (1 - k), y - r * (1 - k), (4 * px) / 18, (side * Math.PI) / 4, 0.92, (k * r * 2.83) / 58);
    }
  }

  private addShip(view: View): void {
    const { px, time, sprites } = this;
    const { at, dir } = this.along(this.shown);
    const heading = dir[0] < 0 ? -1 : 1;
    this.flip = clamp(this.flip + heading * this.step * 4.5, -1, 1);
    const calm = this.still ? 0 : 1;
    const size = this.shipSize();
    const [x, y] = this.place(...at, view);
    const bob = Math.sin(time * 2.3) * 2.6 * px * calm;
    for (let i = 0; i < 4; i++) {
      const k = (i + ((time * 1.4 * calm) % 1)) / 4;
      this.add(sprites.foam, x - heading * size * (0.65 + k * 1.15), y + bob * 0.4 + size * 0.36, 1 - k * 0.35, 0, 0.8 * Math.sin(Math.PI * (0.12 + k * 0.88)));
    }
    const lean = Math.sin(time * 1.9 + 0.6) * 0.075 * calm - 0.03;
    const wide = Math.max(0.2, Math.abs(this.flip)) * (this.flip < 0 ? -1 : 1);
    this.add(this.loop(sprites.ship, 2.3), x, y + bob, 1, wide < 0 ? -lean : lean, 1, wide);
  }

  /** The picture of a loop that is due; `seconds`: how long it takes. */
  private loop(l: Sprite[], seconds: number, off = 0): Sprite {
    return l[this.still ? 0 : Math.floor(((this.time / seconds + off) % 1) * l.length)];
  }

  private addClouds(view: View): void {
    const { W, H, time } = this;
    const { at } = this.along(this.shown);
    const reach = this.reach();
    const drift = this.still ? 0 : 1;
    for (const [i, p] of this.puffs.entries()) {
      if (p.left <= 0) continue;
      const gone = 1 - p.left;
      const [u, v] = this.place(p.x + p.out[0] * gone * 120 + Math.sin(time * 0.5 + i) * 6 * drift, p.z + p.out[1] * gone * 90, view);
      const w = p.r * 2.1 * view[2] * (1 + Math.sin(time * 0.9 + i * 1.7) * 0.035 * drift) * (1 - gone * 0.35);
      if (u < -w || v < -w || u > W + w || v > H + w) continue;
      // They crowd at the edge of what is known, and thin out further away.
      const strength = p.left < 1 ? Math.min(1, p.left * 1.6) : smooth(620 + hash(i) * 260, 260, Math.hypot(p.x - at[0], p.z - at[1]) - reach);
      this.add(this.sprites.clouds[p.kind], u, v, w / 440, 0, strength);
    }
  }

  /** The Cuélebre comes up to have a look when the ship is not far. */
  private addSerpent(view: View): void {
    const { px, time, sprites } = this;
    const [x, z] = this.voyage.serpent;
    const { at } = this.along(this.shown);
    const near = smooth(this.reach() * 0.95, this.reach() * 0.7, Math.hypot(at[0] - x, at[1] - z));
    const up = near * smooth(-0.15, 0.55, Math.sin(time * 0.75 + 0.4));
    if (up < 0.02) return;
    const [u, v] = this.place(x, z, view);
    const at0 = u + Math.sin(time * 0.6) * 14 * px;
    // Only what is over the water: the top of the picture.
    const s = this.loop(sprites.serpent, 2.4);
    const [u0, v0, u1, v1] = s.uv;
    this.add({ ...s, uv: [u0, v0, u1, mix(v0, v1, up)], h: s.h * up }, at0, v);
    for (let i = -5; i < 5; i++) this.add(sprites.ripple, at0 + (i + ((time * 0.35) % 1)) * 13 * px, v + 4 * px, 0.7, 0, Math.min(1, up * 2));
  }

  /** Curls of wind that cross the chart. */
  private addWind(): void {
    const { W, H, px, time } = this;
    const life = 4.4;
    const thick = (1.5 * px) / 10;
    for (let i = 0; i < 4; i++) {
      const t = time + i * 1.13;
      const n = Math.floor(t / life);
      const k = (t % life) / life;
      const [x0, y0] = [hash(n, i + 3) * W * 0.85, (0.12 + hash(n, i + 8) * 0.72) * H];
      const long = (150 + hash(n, i) * 130) * px;
      const at = (f: number): Point => {
        // Straight on, with one turn of a curl near the end.
        const curl = smooth(0.55, 1, f);
        const a = curl * Math.PI * 2.1;
        const r = 15 * px * (1 - curl * 0.55);
        return [x0 + f * long + Math.sin(a) * r, y0 + Math.sin(f * 7) * 5 * px - (1 - Math.cos(a)) * r];
      };
      const [head, tail] = [smooth(0, 0.62, k), smooth(0.34, 1, k)];
      const strength = 0.5 * Math.sin(Math.PI * k);
      let from = at(tail);
      for (let f = tail; f < head; f += 0.016) {
        const to = at(Math.min(head, f + 0.016));
        const d = Math.hypot(to[0] - from[0], to[1] - from[1]);
        this.add(this.sprites.bar, (from[0] + to[0]) / 2, (from[1] + to[1]) / 2, thick, Math.atan2(to[1] - from[1], to[0] - from[0]), strength, d / 32);
        from = to;
      }
    }
  }

  private addGulls(): void {
    const { W, H, px, time } = this;
    const cross = (time * 0.062 + 0.12) % 1.25;
    for (let i = 0; i < 6; i++) {
      const x = (cross - 0.1) * W - (i % 3) * 34 * px - i * 9 * px + Math.sin(time * 0.8 + i) * 9 * px;
      const y = H * (0.34 - cross * 0.16) + (i - 2) * 17 * px + Math.sin(time * 1.1 + i * 2) * 6 * px;
      // Now and then they glide.
      const glide = Math.sin(time * 0.7 + i) <= -0.2;
      this.add(glide ? this.sprites.gull[1] : this.loop(this.sprites.gull, 0.72 + (i % 3) * 0.1, i * 0.3), x, y, 0.9 + (i % 3) * 0.16);
    }
  }

  private addCompass(): void {
    const { time } = this;
    const [x, y] = this.rose();
    const { dir } = this.along(this.shown);
    const shiver = this.still ? 0 : Math.sin(time * 5.1) * 0.05 * Math.exp(-(time % 4) * 0.8) + Math.sin(time * 0.9) * 0.05;
    this.add(this.sprites.card, x, y, 1, shiver);
    // The needle: where the ship is heading.
    this.add(this.sprites.needle, x, y, 1, Math.atan2(dir[1], dir[0]) + Math.PI / 2 + shiver * 1.6);
  }
}

let chart: Chart | null = null;
const scope = self as unknown as { requestAnimationFrame?: (f: (t: number) => void) => number };

self.onmessage = ({ data }: MessageEvent<ChartMessage>): void => {
  if (data.kind === 'open') {
    const c = (chart = new Chart(data.canvas, data.chart, data, data.still));
    (self as unknown as Worker).postMessage('ready');
    data.engraver.onmessage = (e: MessageEvent<Engraved>) => c.take(e.data);
    const next = scope.requestAnimationFrame?.bind(self) ?? ((f: (t: number) => void) => setTimeout(() => f(performance.now()), 16));
    // Even steps, and no more than a hundred a second: on a fast screen, every other time.
    let drawn = -1e9;
    const loop = (now: number): void => {
      if (now - drawn > 9.5) {
        drawn = now;
        c.frame(now);
      }
      next(loop);
    };
    next(loop);
  } else if (data.kind === 'size') chart?.resize(data);
  else chart?.sail(data.fraction, data.hurry);
};
