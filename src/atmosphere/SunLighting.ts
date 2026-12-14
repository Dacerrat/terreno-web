import { type Camera, Color, DirectionalLight, HemisphereLight, Matrix4, Scene, Vector3 } from 'three';
import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import type { AtmosphereState } from '../core/state.js';
import { sunDirectionFromAngles } from '../core/state.js';
import { computeSkyAmbientCPU, computeSunTransmittanceCPU } from './atmosphereParams.js';

export class SunLighting {
  public readonly sunLight: DirectionalLight;
  public readonly skyFillLight: DirectionalLight;
  public readonly hemiLight: HemisphereLight;

  private readonly sunDir = new Vector3();
  private readonly sunColor = new Color();
  private readonly skyAmbient = new Color();
  private readonly groundAmbient = new Color();
  private readonly coolShadowSky = new Color(0x62a8f5);
  private readonly coolShadowGround = new Color(0x284360);
  private readonly fillTint = new Color(0x7cb8fa);

  private lastElevation = Number.NaN;
  private lastAzimuth = Number.NaN;
  private lastHaze = Number.NaN;
  private lastOzone = Number.NaN;
  private lastCloudCoverage = Number.NaN;

  /** Cascaded shadow maps: sharp near the camera, still covering the far cliffs. */
  private readonly csm: CSMShadowNode;
  private readonly lastCameraMatrix = new Matrix4();

  constructor(scene: Scene) {
    this.sunLight = new DirectionalLight(0xffffff, 3.2);
    this.sunLight.name = 'SunDirectionalLight';
    this.sunLight.castShadow = true;
    this.sunLight.shadow.autoUpdate = false;
    this.sunLight.shadow.needsUpdate = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 1;
    this.sunLight.shadow.camera.far = 2400;
    this.sunLight.shadow.bias = -0.00025;
    this.sunLight.shadow.normalBias = 0.08;
    scene.add(this.sunLight);
    scene.add(this.sunLight.target);

    // 3 cascades out to 1.3 km: ~4 cm/texel at the cliff foot, ~0.3 m mid-range, ~1 m on the far headlands.
    this.csm = new CSMShadowNode(this.sunLight, {
      cascades: 3,
      maxFar: 1300,
      mode: 'custom',
      lightMargin: 600,
      customSplitsCallback: (n: number, near: number, far: number, breaks: number[]) => {
        const splits = [70, 320, far];
        for (let i = 0; i < n; i++) breaks.push(Math.min(splits[i], far) / far);
        void near;
      },
    });
    this.csm.fade = true;
    this.sunLight.shadow.shadowNode = this.csm;

    // Shadowless atmospheric sky-bounce fill light from opposite azimuth so shadowed cliff faces show strata
    this.skyFillLight = new DirectionalLight(0x9ac4f5, 0.7);
    this.skyFillLight.name = 'SkyBounceFillLight';
    this.skyFillLight.castShadow = false;
    scene.add(this.skyFillLight);
    scene.add(this.skyFillLight.target);

    this.hemiLight = new HemisphereLight(0x98c2f0, 0x3b4d5a, 1.45);
    this.hemiLight.name = 'SkyHemisphereLight';
    scene.add(this.hemiLight);
  }

  public markShadowDirty(): void {
    this.sunLight.shadow.needsUpdate = true;
    for (const l of this.csm.lights) if (l.shadow) l.shadow.needsUpdate = true;
  }

  /**
   * Cascades follow the camera, so they re-render only when it moves (or when the sun/terrain
   * marks them dirty): a still camera costs no shadow passes at all.
   */
  public updateCascades(camera: Camera): void {
    for (const l of this.csm.lights) if (l.shadow) l.shadow.autoUpdate = false;
    if (!camera.matrixWorld.equals(this.lastCameraMatrix)) {
      this.lastCameraMatrix.copy(camera.matrixWorld);
      this.markShadowDirty();
    }
  }

  /** Call after changing the camera's fov/aspect/far. */
  public onCameraProjectionChange(): void {
    if (this.csm.camera) this.csm.updateFrustums();
    this.markShadowDirty();
  }

  public update(state: AtmosphereState, scene?: Scene): boolean {
    const sunMoved =
      state.sunElevation !== this.lastElevation || state.sunAzimuth !== this.lastAzimuth;
    const atmoChanged =
      state.haze !== this.lastHaze ||
      state.ozone !== this.lastOzone ||
      state.cloudCoverage !== this.lastCloudCoverage;

    if (!sunMoved && !atmoChanged) {
      return false;
    }

    this.lastElevation = state.sunElevation;
    this.lastAzimuth = state.sunAzimuth;
    this.lastHaze = state.haze;
    this.lastOzone = state.ozone;
    this.lastCloudCoverage = state.cloudCoverage;

    if (sunMoved) {
      this.markShadowDirty();
    }

    sunDirectionFromAngles(state.sunElevation, state.sunAzimuth, this.sunDir);
    this.sunLight.position.copy(this.sunDir).multiplyScalar(760);

    computeSunTransmittanceCPU(this.sunDir.y, state.haze, state.ozone, this.sunColor);
    const luma =
      0.2126 * this.sunColor.r + 0.7152 * this.sunColor.g + 0.0722 * this.sunColor.b;
    // Slight warm solar tint for rich photographic contrast against cool Atlantic blue shadows under AgX
    const dayFactor = Math.min(1.0, Math.max(0.0, (this.sunDir.y + 0.05) / 0.45));
    this.sunLight.color.setRGB(
      this.sunColor.r * (1.0 + 0.045 * dayFactor),
      this.sunColor.g,
      this.sunColor.b * (1.0 - 0.065 * dayFactor),
    );
    // Physical ~6:1 Direct Sun : Ambient Sky ratio calibrated for ACESFilmic + physical PBR albedos
    // (~0.12-0.24 rock, ~0.03-0.08 meadow -> deep blacks in shadows, crisp highlights without clipping clouds/foam!)
    const overcastSoften = 1.0 - Math.max(0.0, (state.cloudCoverage - 0.65) / 0.35) * 0.48;
    this.sunLight.intensity = 4.85 * Math.max(0.0, luma) * overcastSoften;

    const { skyIntensity } = computeSkyAmbientCPU(
      this.sunDir.y,
      state.haze,
      state.ozone,
      this.skyAmbient,
      this.groundAmbient,
    );
    // Minimal hemiLight & fill so SDF AO + Lagarde Specular Occlusion carve deep dark crevices!
    this.skyAmbient.lerp(this.coolShadowSky, 0.56);
    this.groundAmbient.lerp(this.coolShadowGround, 0.62).multiplyScalar(0.5);
    this.hemiLight.color.copy(this.skyAmbient);
    this.hemiLight.groundColor.copy(this.groundAmbient);
    this.hemiLight.intensity = skyIntensity * 0.07;

    // Subtle cool sky bounce just enough to preserve limestone strata texture inside deep shadow
    this.skyFillLight.position.set(-this.sunDir.x * 260, 140, -this.sunDir.z * 260);
    this.skyFillLight.color.copy(this.skyAmbient).lerp(this.fillTint, 0.68);
    this.skyFillLight.intensity = 0.015 + 0.045 * dayFactor;

    if (scene) {
      // Calibrated PMREM IBL (~0.38 at midday -> deep dark shadows while wet sand keeps Fresnel mirror!)
      scene.environmentIntensity = 0.18 + 0.2 * dayFactor;
    }

    return true;
  }
}
