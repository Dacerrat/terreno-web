import {
  type Camera,
  type DepthTexture,
  LinearSRGBColorSpace,
  NoToneMapping,
  type Scene,
  SRGBColorSpace,
  type PerspectiveCamera,
  Vector2,
  Vector3,
} from 'three';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { sharpen } from 'three/addons/tsl/display/SharpenNode.js';
import { smaa } from 'three/addons/tsl/display/SMAANode.js';
import {
  clamp,
  convertToTexture,
  dot,
  float,
  Fn,
  fract,
  getViewPosition,
  If,
  length,
  max,
  min,
  mix,
  mrt,
  normalView,
  output,
  packNormalToRGB,
  pass,
  pow,
  renderOutput,
  rtt,
  sample,
  screenSize,
  screenUV,
  select,
  smoothstep,
  sqrt,
  uniform,
  unpackRGBToNormal,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { RenderPipeline, type Node as WebGPUNode, type WebGPURenderer } from 'three/webgpu';
import { uAirOn, uAirReach } from '../atmosphere/air.js';
import type { AirVolume } from '../atmosphere/AirVolume.js';
import { uRain } from '../atmosphere/storm.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import type { Rain } from '../scene/Rain.js';
import { rainVeil } from './rainVeil.js';
import { Temporal } from './Temporal.js';

export interface PostFXSettings {
  enabled: boolean;
  ao: boolean;
  aoIntensity: number;
  bloom: boolean;
  bloomStrength: number;
  /** How jagged edges are smoothed: out of several pictures in a row, within each one, or not at all. */
  antialias: 'temporal' | 'smaa' | 'none';
  saturation: number;
  warmth: number;
  // Photographic Camera & Lens Optical FX (individually toggleable in GUI -> "Cámara & Óptica")
  agxPunchy: boolean;
  autoExposure: boolean;
  autoExposureStrength: number;
  halation: boolean;
  veilingGlare: boolean;
  glareStrength: number;
  vignette: boolean;
  vignetteStrength: number;
  lensDistortion: boolean;
  barrelStrength: number;
  chromaticAberration: boolean;
  caStrength: number;
  sharpen: boolean;
  sharpenStrength: number;
  sensorGrain: boolean;
  grainStrength: number;
}

export const DEFAULT_POSTFX: PostFXSettings = {
  enabled: true,
  ao: true,
  aoIntensity: 1.0,
  bloom: true,
  bloomStrength: 0.12,
  antialias: 'temporal',
  saturation: 0.92,
  warmth: 0.35,
  // Subtle, physically calibrated photographic defaults (1:1 pixel-sharp by default; lens warp opt-in!)
  agxPunchy: true,
  autoExposure: true,
  autoExposureStrength: 0.55,
  halation: true,
  veilingGlare: true,
  glareStrength: 0.22,
  vignette: true,
  vignetteStrength: 0.34,
  lensDistortion: false,
  barrelStrength: 0.015,
  chromaticAberration: false,
  caStrength: 0.001,
  sharpen: true,
  sharpenStrength: 0.28,
  sensorGrain: true,
  grainStrength: 0.011,
};

const _camFwd = new Vector3();
const _size = new Vector2();

/**
 * Screen-space post-processing & physical camera optics:
 * 1) GTAO contact shadows (masked above sea level)
 * 2) Asymmetric eye auto-exposure (adapts smoothly when entering dark sea caves vs bright coastline)
 * 3) Physical Bloom + Halation (per-mip spectral tint) + Sun-facing Veiling Glare (HDR linear)
 * 4) Physical cos^4(theta) lens vignetting (HDR linear, pre-tonemapping) + split-tone grade
 * 5) Tone Mapping + AgX Punchy micro-contrast curve -> FidelityFX RCAS sharpen
 * 6) Fused Brown-Conrady barrel distortion + edge-only r^2 lateral chromatic aberration
 * 7) sRGB output + luminance-weighted Photon Shot/Read sensor grain (24 Hz) & anti-banding dither
 */
export class PostFX {
  private pipeline: RenderPipeline | null = null;
  private scenePass: ReturnType<typeof pass> | null = null;
  private builtKey = '';
  private temporal: Temporal | null = null;
  /** Pixels drawn for each one on screen, side by side. Only with the temporal antialiasing, which fills in the rest. */
  private share = 1;
  private applyShare: () => void = () => {};

  private readonly uAoIntensity = uniform(DEFAULT_POSTFX.aoIntensity);
  private readonly uBloomStrength = uniform(DEFAULT_POSTFX.bloomStrength);
  private readonly uSaturation = uniform(DEFAULT_POSTFX.saturation);
  private readonly uWarmth = uniform(DEFAULT_POSTFX.warmth);

  // Camera & optical uniforms (live-updated with 0 pipeline rebuilds!)
  private readonly uAutoExposureMul = uniform(1.0);
  private readonly uSunGlareFactor = uniform(0.0);
  private readonly uVignetteK = uniform(DEFAULT_POSTFX.vignetteStrength);
  private readonly uBarrelK = uniform(DEFAULT_POSTFX.barrelStrength);
  private readonly uCaStrength = uniform(DEFAULT_POSTFX.caStrength);
  private readonly uRcasSharpness = uniform(1.72);
  private readonly uGrainStrength = uniform(DEFAULT_POSTFX.grainStrength);
  private readonly uTime24Hz = uniform(0.0);
  private readonly uAspect = uniform(16 / 9);

  // Eye adaptation state (0.00 ms GPU; smooth asymmetric EV adaptation for caves <-> sunlight)
  private adaptedExposure = 1.0;

  // By reference: these track the live camera matrices.
  private readonly uProjInv;
  private readonly uCamWorld;

  constructor(
    private readonly renderer: WebGPURenderer,
    private readonly scene: Scene,
    private readonly camera: Camera,
    private readonly air: AirVolume,
    private readonly rain: Rain,
  ) {
    this.uProjInv = uniform(camera.projectionMatrixInverse);
    this.uCamWorld = uniform(camera.matrixWorld);
  }

  /**
   * Computes smooth asymmetric eye adaptation (~0.005 ms CPU, 0 GPU passes):
   * Probes 5 short SDF rays around the camera to detect sea caves / deep arch vaults and
   * adapts exposure slowly into darkness (tau = 1.4 s) and faster into sunlight (tau = 0.55 s).
   */
  private updateEyeAdaptation(
    s: PostFXSettings,
    sunDir: Vector3,
    dtSec: number,
    karstWorld?: KarstSDFWorld,
  ): void {
    if (!s.autoExposure || s.autoExposureStrength <= 0.001) {
      this.adaptedExposure = 1.0;
      this.uAutoExposureMul.value = 1.0;
      return;
    }

    let skyOpen = 1.0;
    if (karstWorld) {
      const cx = this.camera.position.x;
      const cy = this.camera.position.y;
      const cz = this.camera.position.z;
      // 5 cheap macro SDF probes (up + 4 angled sky directions at 10 m)
      const dUp = karstWorld.evalMacroSDF(cx, cy + 10.0, cz, 0.0);
      const d1 = karstWorld.evalMacroSDF(cx + 6.0, cy + 8.0, cz, 0.0);
      const d2 = karstWorld.evalMacroSDF(cx - 6.0, cy + 8.0, cz, 0.0);
      const d3 = karstWorld.evalMacroSDF(cx, cy + 8.0, cz + 6.0, 0.0);
      const d4 = karstWorld.evalMacroSDF(cx, cy + 8.0, cz - 6.0, 0.0);
      const openCount =
        (dUp > 1.5 ? 0.36 : 0.0) +
        (d1 > 1.5 ? 0.16 : 0.0) +
        (d2 > 1.5 ? 0.16 : 0.0) +
        (d3 > 1.5 ? 0.16 : 0.0) +
        (d4 > 1.5 ? 0.16 : 0.0);
      skyOpen = openCount;
    }

    // Subtle boost when entering dark sea caves / under arches (max +1.05 EV clamped so caves stay moody!)
    const caveDarkness = 1.0 - skyOpen;
    const sunElevBoost = Math.max(0.0, 0.35 - Math.max(sunDir.y, 0.0)) * 1.5;
    const targetMul = 1.0 + (caveDarkness * 1.15 + sunElevBoost) * s.autoExposureStrength;
    const clampedTarget = Math.max(0.88, Math.min(2.1, targetMul));

    // Asymmetric adaptation: slower dark adaptation (1.4 s), faster bright adaptation (0.55 s)
    const tau = clampedTarget > this.adaptedExposure ? 1.4 : 0.55;
    const alpha = 1.0 - Math.exp(-Math.max(dtSec, 0.001) / tau);
    this.adaptedExposure += (clampedTarget - this.adaptedExposure) * alpha;
    this.uAutoExposureMul.value = this.adaptedExposure;
  }

  private build(s: PostFXSettings): RenderPipeline {
    // Single-sampled: the water's depth/colour copies can't read an MSAA target.
    const scenePass = (this.scenePass = pass(this.scene, this.camera, { samples: 0 }));
    if (s.ao) {
      scenePass.setMRT(mrt({ output, normal: packNormalToRGB(normalView) }));
    }
    const color = scenePass.getTextureNode('output');
    const depth = scenePass.getTextureNode('depth');

    let rgb = color.rgb;
    let aoPass: ReturnType<typeof ao> | null = null;

    // 1. GTAO contact shadows (masked above sea level)
    if (s.ao) {
      const normalTex = scenePass.getTextureNode('normal');
      const sceneNormal = sample((uv) => unpackRGBToNormal(normalTex.sample(uv)));
      aoPass = ao(depth, sceneNormal, this.camera);
      aoPass.radius.value = 4.2;
      aoPass.thickness.value = 3.2;
      aoPass.distanceFallOff.value = 0.85;
      aoPass.scale.value = 0.85;
      aoPass.samples.value = 12;
      // Taken at half size and with noise: four neighbours together leave no black specks on smooth rock.
      const shade = aoPass.getTextureNode();
      const px = vec2(1.0).div(screenSize);
      const tap = (x: number, y: number): Node<'float'> => shade.sample(screenUV.add(px.mul(vec2(x, y)))).r;
      const aoTerm = tap(-1.5, -0.5).add(tap(0.5, -1.5)).add(tap(1.5, 0.5)).add(tap(-0.5, 1.5)).mul(0.25);
      const isGeometry = depth.r.lessThan(0.99999);
      const viewPos = getViewPosition(screenUV, depth.r, this.uProjInv);
      const worldY = this.uCamWorld.mul(vec4(viewPos, 1.0)).y;
      const aboveSea = smoothstep(-1.4, -0.1, worldY);
      // Kilometres away the depth is too coarse to tell what shades what: it would draw stripes over the hills.
      const within = smoothstep(1000.0, 450.0, viewPos.z.negate());
      const aoMix = mix(
        float(1.0),
        aoTerm,
        this.uAoIntensity.mul(isGeometry.select(float(1.0), float(0.0))).mul(aboveSea).mul(within),
      );
      rgb = rgb.mul(aoMix);
    }

    // What floats in the air in front of everything: fog, and rain (nothing on a clear day).
    const view = getViewPosition(screenUV, depth.r, this.uProjInv);
    const deep = this.depthAhead(view, depth.r).toVar();
    const bare = rgb;
    rgb = Fn(() => {
      const out = bare.toVar();
      If(uAirOn.greaterThan(0.5), () => {
        out.assign(this.air.over(out, screenUV, min(deep, uAirReach)));
      });
      return out;
    })() as unknown as Node<'vec3'>;
    const away = deep.mul(length(view)).div(max(view.z.negate(), 0.0001));

    // Smooth edges, before anything that belongs to the lens. Rain falls too fast for it: it comes after.
    this.temporal?.dispose();
    this.temporal = null;
    let small: ReturnType<typeof rtt> | null = null;
    if (s.antialias === 'temporal') {
      small = rtt(vec4(rgb, 1.0), null, null, { resolutionScale: this.share });
      this.temporal = new Temporal(small as never, depth as never);
      rgb = this.temporal.getTextureNode().rgb;
    }
    const drops = pass(this.rain.scene, this.camera, { samples: 0 });
    rgb = rainVeil(rgb, view, away, this.uCamWorld as unknown as Node<'mat4'>);
    rgb = this.behindDrops(rgb, drops, scenePass.renderTarget.depthTexture as DepthTexture);
    this.applyShare = () => {
      const share = this.temporal ? this.share : 1;
      scenePass.setResolutionScale(share);
      drops.setResolutionScale(share);
      small?.setResolutionScale(share);
      if (aoPass) aoPass.resolutionScale = 0.5 * share;
    };
    this.applyShare();

    // 2. Eye Auto-Exposure (HDR linear)
    if (s.autoExposure) {
      rgb = rgb.mul(this.uAutoExposureMul);
    }

    const beauty = vec4(rgb, color.a);
    let hdr = beauty.rgb;

    // 3. Physical Bloom + Halation (per-mip spectral tint, 0 extra GPU passes!)
    if (s.bloom) {
      const bloomPass = bloom(beauty, this.uBloomStrength, 0.38, 1.35);
      bloomPass.smoothWidth.value = s.halation ? 0.28 : 0.05;
      if (s.halation) {
        // Inner tight mips: warm reddish-orange film/sensor halation; outer wide mips: cool atmospheric glare
        bloomPass.bloomTintColors[0].set(1.15, 0.91, 0.78);
        bloomPass.bloomTintColors[1].set(1.09, 0.94, 0.84);
        bloomPass.bloomTintColors[2].set(1.01, 0.99, 0.97);
        bloomPass.bloomTintColors[3].set(0.96, 0.99, 1.04);
        bloomPass.bloomTintColors[4].set(0.94, 0.98, 1.06);
      } else {
        for (let i = 0; i < 5; i++) bloomPass.bloomTintColors[i].set(1, 1, 1);
      }
      hdr = hdr.add(bloomPass.rgb);
    }

    // 4. Sun-facing Optical Veiling Glare (HDR linear -> lifts backlit cliff shadows naturally!)
    if (s.veilingGlare) {
      const centered = screenUV.sub(0.5).mul(vec2(this.uAspect, 1.0));
      const radialFalloff = float(1.0).div(float(1.0).add(dot(centered, centered).mul(1.8)));
      const warmVeil = vec3(1.05, 0.96, 0.85).mul(this.uSunGlareFactor).mul(radialFalloff).mul(0.09);
      hdr = hdr.add(warmVeil);
    }

    // 5. Physical cos^4(theta) Lens Vignetting in linear HDR (pre-tonemapping: darkens exposure, never muddies color!)
    if (s.vignette) {
      const p = screenUV.sub(0.5).mul(vec2(this.uAspect, 1.0));
      const cos2 = float(1.0).div(float(1.0).add(dot(p, p).mul(this.uVignetteK)));
      const cos4 = cos2.mul(cos2);
      hdr = hdr.mul(cos4);
    }

    // Photographic split-tone & saturation grade (pre-tonemapping)
    const luma = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
    const desat = mix(vec3(luma), hdr, this.uSaturation);
    const hiMask = smoothstep(0.25, 2.5, luma);
    const warmTint = vec3(1.04, 1.0, 0.94);
    const coolTint = vec3(0.96, 1.0, 1.05);
    const tint = mix(coolTint, warmTint, hiMask);
    const graded = clamp(desat.mul(mix(vec3(1.0), tint, this.uWarmth)), 0.0, 65000.0);

    const pipeline = new RenderPipeline(this.renderer);
    pipeline.outputColorTransform = false;

    // 6. Tone Mapping -> optional AgX Punchy micro-contrast curve (linear space)
    let toneMapped: Node<'vec4'> = renderOutput(
      vec4(graded, beauty.a),
      this.renderer.toneMapping,
      LinearSRGBColorSpace,
    );
    if (s.agxPunchy) {
      const tmRgb = max(toneMapped.rgb, vec3(0.0));
      const punchy = pow(tmRgb, vec3(1.075));
      const pLuma = dot(punchy, vec3(0.2126, 0.7152, 0.0722));
      const punchySat = clamp(mix(vec3(pLuma), punchy, float(1.06)), 0.0, 1.0);
      toneMapped = vec4(punchySat, toneMapped.a);
    }

    // 7. SMAA Anti-Aliasing
    let postAA: Node<'vec4'> | WebGPUNode = s.antialias === 'smaa' ? smaa(toneMapped) : toneMapped;

    // 8. FidelityFX RCAS subtle micro-contrast sharpen (restores rock/sand grain softened by SMAA)
    if (s.sharpen) {
      const aaTex = convertToTexture(postAA as Node<'vec4'>);
      postAA = sharpen(aaTex, this.uRcasSharpness, true);
    }

    // 9. Single fused Optical Lens pass: Brown-Conrady barrel distortion + edge-only r^2 lateral CA
    if (s.lensDistortion || s.chromaticAberration) {
      const lensTex = convertToTexture(postAA as Node<'vec4'>);
      const barrelOn = s.lensDistortion ? 1.0 : 0.0;
      const caOn = s.chromaticAberration ? 1.0 : 0.0;
      const lensOpticsFn = Fn(() => {
        const d = screenUV.sub(0.5);
        const r2 = dot(d, d);
        const k1 = this.uBarrelK.mul(barrelOn);
        // Subtle zoom-in factor (1 - k1 * 0.5) prevents black corners at any barrel strength
        const scale = float(1.0).add(r2.mul(k1)).mul(float(1.0).sub(k1.mul(0.45)));
        const uvBase = clamp(d.mul(scale).add(0.5), vec2(0.0005), vec2(0.9995));

        if (caOn > 0.5) {
          // Edge-only r^2 lateral dispersion: 0 in center, ~1 px at extreme corners
          const caOff = d.mul(r2).mul(this.uCaStrength);
          const uvR = clamp(uvBase.add(caOff), vec2(0.0005), vec2(0.9995));
          const uvB = clamp(uvBase.sub(caOff), vec2(0.0005), vec2(0.9995));
          const colR = lensTex.sample(uvR).r;
          const colG = lensTex.sample(uvBase).g;
          const colB = lensTex.sample(uvB).b;
          return vec4(colR, colG, colB, float(1.0));
        }
        return lensTex.sample(uvBase);
      });
      postAA = lensOpticsFn();
    }

    // 10. sRGB encoding + Luminance-weighted Sensor Shot/Read Noise (24 Hz) & 8-bit sky anti-banding dither
    const srgbOut: Node<'vec4'> = renderOutput(postAA as Node<'vec4'>, NoToneMapping, SRGBColorSpace);
    let finalOut: Node<'vec4'> = srgbOut;
    if (s.sensorGrain) {
      const sensorGrainFn = Fn(([inCol]: [Node<'vec4'>]) => {
        const col = inCol.rgb;
        const pix = screenUV.mul(screenSize);
        // Zero-mean triangular-distributed Interleaved Gradient Noise updated at 24 Hz
        const seed1 = pix.add(vec2(this.uTime24Hz.mul(13.7), this.uTime24Hz.mul(7.3)));
        const seed2 = pix.add(vec2(this.uTime24Hz.mul(5.1).add(19.3), this.uTime24Hz.mul(17.9).add(4.7)));
        const n1 = fract(float(52.9829189).mul(fract(dot(seed1, vec2(0.06711056, 0.00583715)))));
        const n2 = fract(float(52.9829189).mul(fract(dot(seed2, vec2(0.06711056, 0.00583715)))));
        const triNoise = n1.sub(n2); // range [-1, +1], exact mean 0.0!

        const lumaSrgb = dot(col, vec3(0.2126, 0.7152, 0.0722));
        const invL = float(1.0).sub(clamp(lumaSrgb, 0.0, 1.0));
        // Physical sensor profile: read noise in shadows + shot noise in midtones, ultra-clean in bright sky + subtle dither
        const sigma = invL.mul(invL).mul(0.85).add(sqrt(max(lumaSrgb, 0.001)).mul(invL).mul(0.45));
        const grainAmt = this.uGrainStrength.mul(sigma).add(0.0022); // +0.0022 kills 8-bit sky gradient banding
        const lumaGrain = triNoise.mul(grainAmt);
        return vec4(clamp(col.add(vec3(lumaGrain)), 0.0, 1.0), inCol.a);
      });
      finalOut = sensorGrainFn(srgbOut);
    }

    pipeline.outputNode = finalOut;
    return pipeline;
  }

  /** Metres straight ahead to what each pixel shows. The sea leaves no depth: it is where the ray meets its level. */
  private depthAhead(view: Node<'vec3'>, depth: Node<'float'>): Node<'float'> {
    const camWorld = this.uCamWorld as unknown as Node<'mat4'>;
    const ahead = max(view.z.negate(), 0.0001);
    const falls = camWorld.mul(vec4(view, 0.0)).y.div(ahead);
    const eye = camWorld.mul(vec4(0.0, 0.0, 0.0, 1.0)).y;
    const land = select(depth.greaterThan(0.999999), float(1e5), ahead);
    return min(land, select(falls.lessThan(-0.0001), max(eye.sub(0.2), 0.5).div(max(falls.negate(), 0.0001)), float(1e5)));
  }

  /** The drops close by go over the air, not behind it: they have a picture of their own (`Rain`). */
  private behindDrops(colour: Node<'vec3'>, drops: ReturnType<typeof pass>, depth: DepthTexture): Node<'vec3'> {
    this.rain.hideBehind(depth);
    const draw = drops.updateBefore.bind(drops);
    drops.updateBefore = (frame) => {
      // Nothing to draw while it is dry.
      if (!this.rain.visible) return undefined;
      const alpha = this.renderer.getClearAlpha();
      this.renderer.setClearAlpha(0);
      draw(frame);
      this.renderer.setClearAlpha(alpha);
      return undefined;
    };
    const seen = drops.getTextureNode('output');
    return Fn(() => {
      const out = colour.toVar();
      If(uRain.greaterThan(0.004), () => {
        const near = seen.sample(screenUV).toVar();
        out.assign(out.mul(near.a.oneMinus()).add(near.rgb));
      });
      return out;
    })() as unknown as Node<'vec3'>;
  }

  /** The chain of effects for these settings, made anew when one of them was switched. */
  private prepare(s: PostFXSettings): RenderPipeline {
    const key = [
      s.ao,
      s.bloom,
      s.antialias,
      s.agxPunchy,
      s.autoExposure,
      s.halation,
      s.veilingGlare,
      s.vignette,
      s.lensDistortion,
      s.chromaticAberration,
      s.sharpen,
      s.sensorGrain,
      this.renderer.toneMapping,
    ].join('|');

    if (!this.pipeline || key !== this.builtKey) {
      this.pipeline?.dispose();
      this.pipeline = this.build(s);
      this.builtKey = key;
    }
    return this.pipeline;
  }

  /**
   * Has the driver build what the scene needs, several things at a time and without stopping the page. It has to be asked
   * for in the buffers the scene is really drawn to: `renderer.compileAsync(scene, camera)` alone builds it for the canvas,
   * and then everything is built once more with the first picture.
   */
  async compile(s: PostFXSettings): Promise<void> {
    if (!s.enabled) return this.renderer.compileAsync(this.scene, this.camera);
    this.prepare(s);
    await this.scenePass?.compileAsync(this.renderer);
  }

  /** Renders a frame. Falls back to a plain render when disabled. */
  render(
    s: PostFXSettings,
    sunDir?: Vector3,
    elapsedSeconds = 0,
    dtSec = 0.016,
    karstWorld?: KarstSDFWorld,
  ): void {
    if (!s.enabled) {
      this.renderer.render(this.scene, this.camera);
      if (this.rain.visible) {
        this.rain.hideBehind(null);
        this.renderer.autoClear = false;
        this.renderer.render(this.rain.scene, this.camera);
        this.renderer.autoClear = true;
        this.builtKey = '';
      }
      return;
    }
    const pipeline = this.prepare(s);

    this.uAoIntensity.value = s.aoIntensity;
    this.uBloomStrength.value = s.bloomStrength;
    this.uSaturation.value = s.saturation;
    this.uWarmth.value = s.warmth;
    this.uVignetteK.value = s.vignetteStrength;
    this.uBarrelK.value = s.barrelStrength;
    this.uCaStrength.value = s.caStrength;
    // Map user-friendly sharpenStrength [0..0.6] -> RCAS sharpness [2.0 (off) .. 1.16]
    this.uRcasSharpness.value = Math.max(0.8, 2.0 - s.sharpenStrength * 1.4);
    this.uGrainStrength.value = s.grainStrength;
    this.uTime24Hz.value = Math.floor(elapsedSeconds * 24.0) % 2048;

    const canvas = this.renderer.domElement;
    if (canvas.height > 0) {
      this.uAspect.value = canvas.width / canvas.height;
    }

    if (sunDir) {
      this.camera.getWorldDirection(_camFwd);
      const sunDot = Math.max(0.0, _camFwd.dot(sunDir));
      const sunAbove = Math.max(0.0, Math.min(1.0, (sunDir.y + 0.04) / 0.25));
      this.uSunGlareFactor.value = Math.pow(sunDot, 5.0) * sunAbove * s.glareStrength;
      this.updateEyeAdaptation(s, sunDir, dtSec, karstWorld);
    }

    if (this.temporal && this.scenePass) {
      this.renderer.getDrawingBufferSize(_size);
      const camera = this.camera as PerspectiveCamera;
      this.temporal.begin(camera, Math.floor(_size.x * this.share), Math.floor(_size.y * this.share));
      pipeline.render();
      this.temporal.end(camera);
    } else {
      pipeline.render();
    }
  }

  /** Whether the scene can be drawn with fewer pixels than there are on screen, and look the same. */
  public static fillsIn(s: PostFXSettings): boolean {
    return s.enabled && s.antialias === 'temporal';
  }

  public setShare(share: number): void {
    if (share === this.share) return;
    this.share = share;
    this.applyShare();
  }

  /** The view has jumped: what was seen before is of no use. */
  public forget(): void {
    this.temporal?.forget();
  }
}
