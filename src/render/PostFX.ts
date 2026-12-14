import { type Camera, LinearSRGBColorSpace, NoToneMapping, type Scene, SRGBColorSpace } from 'three';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { smaa } from 'three/addons/tsl/display/SMAANode.js';
import {
  clamp,
  dot,
  float,
  getViewPosition,
  mix,
  mrt,
  normalView,
  output,
  packNormalToRGB,
  pass,
  renderOutput,
  sample,
  screenUV,
  smoothstep,
  unpackRGBToNormal,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import { RenderPipeline, type WebGPURenderer } from 'three/webgpu';

export interface PostFXSettings {
  enabled: boolean;
  ao: boolean;
  aoIntensity: number;
  bloom: boolean;
  bloomStrength: number;
  smaa: boolean;
  saturation: number;
  warmth: number;
}

export const DEFAULT_POSTFX: PostFXSettings = {
  enabled: true,
  ao: true,
  aoIntensity: 1.0,
  bloom: true,
  bloomStrength: 0.12,
  smaa: true,
  saturation: 0.9,
  warmth: 0.35,
};

/**
 * Screen-space post-processing: GTAO contact shadows, HDR bloom and a gentle photographic grade
 * (split toning + saturation) before tone mapping, then SMAA. (TRAA is not usable: its velocity
 * buffer pushes the instanced rocks past WebGPU's 8 vertex-buffer limit.)
 * The pipeline is rebuilt only when a toggle changes; slider values are uniforms.
 */
export class PostFX {
  private pipeline: RenderPipeline | null = null;
  private builtKey = '';

  private readonly uAoIntensity = uniform(DEFAULT_POSTFX.aoIntensity);
  private readonly uBloomStrength = uniform(DEFAULT_POSTFX.bloomStrength);
  private readonly uSaturation = uniform(DEFAULT_POSTFX.saturation);
  private readonly uWarmth = uniform(DEFAULT_POSTFX.warmth);
  // By reference: these track the live camera matrices.
  private readonly uProjInv;
  private readonly uCamWorld;

  constructor(
    private readonly renderer: WebGPURenderer,
    private readonly scene: Scene,
    private readonly camera: Camera,
  ) {
    this.uProjInv = uniform(camera.projectionMatrixInverse);
    this.uCamWorld = uniform(camera.matrixWorld);
  }

  private build(s: PostFXSettings): RenderPipeline {
    // Single-sampled: the water's depth/colour copies can't read an MSAA target.
    const scenePass = pass(this.scene, this.camera, { samples: 0 });
    if (s.ao) {
      scenePass.setMRT(mrt({ output, normal: packNormalToRGB(normalView) }));
    }
    const color = scenePass.getTextureNode('output');
    const depth = scenePass.getTextureNode('depth');

    let rgb = color.rgb;

    if (s.ao) {
      const normalTex = scenePass.getTextureNode('normal');
      const sceneNormal = sample((uv) => unpackRGBToNormal(normalTex.sample(uv)));
      const aoPass = ao(depth, sceneNormal, this.camera);
      aoPass.resolutionScale = 0.5;
      aoPass.radius.value = 5.0; // metres: gullies, cliff bases, boulders on sand
      aoPass.thickness.value = 4.0;
      aoPass.distanceFallOff.value = 0.8;
      aoPass.scale.value = 1.5;
      aoPass.samples.value = 12;
      // Composite (not a prepass): soften so sunlit faces are only lightly touched; sky (depth 1) untouched.
      const aoTerm = aoPass.getTextureNode().r;
      const isGeometry = depth.r.lessThan(0.99999);
      // The water doesn't write depth, so GTAO sees the seabed and rocks *under* it: those dark blotches
      // would be stamped on top of the sea surface. Fade AO out below sea level (water covers it).
      const viewPos = getViewPosition(screenUV, depth.r, this.uProjInv);
      const worldY = this.uCamWorld.mul(vec4(viewPos, 1.0)).y;
      const aboveSea = smoothstep(-1.4, -0.1, worldY);
      const aoMix = mix(
        float(1.0),
        aoTerm,
        this.uAoIntensity.mul(isGeometry.select(float(1.0), float(0.0))).mul(aboveSea),
      );
      rgb = rgb.mul(aoMix);
    }

    const beauty = vec4(rgb, color.a);

    let hdr = beauty.rgb;
    if (s.bloom) {
      // Threshold in linear HDR: only sun glints, foam highlights and the sun disc bloom.
      const bloomPass = bloom(beauty, this.uBloomStrength, 0.35, 1.4);
      hdr = hdr.add(bloomPass.rgb);
    }

    // Photographic grade (pre tone-mapping): desaturate a touch, warm highlights, cool shadows.
    const luma = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
    const desat = mix(vec3(luma), hdr, this.uSaturation);
    const hiMask = smoothstep(0.25, 2.5, luma);
    const warmTint = vec3(1.04, 1.0, 0.94);
    const coolTint = vec3(0.96, 1.0, 1.05);
    const tint = mix(coolTint, warmTint, hiMask);
    const graded = clamp(desat.mul(mix(vec3(1.0), tint, this.uWarmth)), 0.0, 65000.0);

    const pipeline = new RenderPipeline(this.renderer);
    // Tone map here (linear output), anti-alias, then encode to sRGB ourselves.
    pipeline.outputColorTransform = false;
    const toneMapped = renderOutput(vec4(graded, beauty.a), this.renderer.toneMapping, LinearSRGBColorSpace);
    const aa = s.smaa ? smaa(toneMapped) : toneMapped;
    pipeline.outputNode = renderOutput(aa, NoToneMapping, SRGBColorSpace);
    return pipeline;
  }

  /** Renders a frame. Falls back to a plain render when disabled. */
  render(s: PostFXSettings): void {
    if (!s.enabled) {
      this.renderer.render(this.scene, this.camera);
      return;
    }
    const key = `${s.ao}|${s.bloom}|${s.smaa}|${this.renderer.toneMapping}`;
    if (!this.pipeline || key !== this.builtKey) {
      this.pipeline?.dispose();
      this.pipeline = this.build(s);
      this.builtKey = key;
    }
    this.uAoIntensity.value = s.aoIntensity;
    this.uBloomStrength.value = s.bloomStrength;
    this.uSaturation.value = s.saturation;
    this.uWarmth.value = s.warmth;
    this.pipeline.render();
  }
}
