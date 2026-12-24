import { type Camera, Color, DirectionalLight, HemisphereLight, Matrix4, Scene, Vector3 } from 'three';
import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import { LIGHT } from '../core/device.js';
import type { AtmosphereState } from '../core/state.js';
import { sunDirectionFromAngles } from '../core/state.js';
import { darknessFor } from './night.js';
import { banksFor } from './air.js';
import { computeSkyAmbientCPU, computeSunTransmittanceCPU, gloomFor, overcastFor, stormLight } from './atmosphereParams.js';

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
  private readonly greySky = new Color(0xb4bcc4);
  private readonly lowSunSky = new Color(0xbdbfd0);

  private lastElevation = Number.NaN;
  private lastAzimuth = Number.NaN;
  private lastHaze = Number.NaN;
  private lastOzone = Number.NaN;
  private lastCloudCoverage = Number.NaN;
  private lastMist = Number.NaN;
  private lastStorm = Number.NaN;

  /** Cascaded shadow maps: sharp near the camera, still covering the far cliffs. */
  private readonly csm: CSMShadowNode;
  private readonly lastCameraMatrix = new Matrix4();
  private readonly cascadePending = [true, true, true];
  private cascadeFrame = 0;

  constructor(scene: Scene) {
    this.sunLight = new DirectionalLight(0xffffff, 3.2);
    this.sunLight.name = 'SunDirectionalLight';
    this.sunLight.castShadow = true;
    this.sunLight.shadow.autoUpdate = false;
    this.sunLight.shadow.needsUpdate = true;
    this.sunLight.shadow.mapSize.setScalar(LIGHT ? 1024 : 2048);
    this.sunLight.shadow.camera.near = 1;
    this.sunLight.shadow.camera.far = 2400;
    this.sunLight.shadow.bias = -0.00025;
    this.sunLight.shadow.normalBias = LIGHT ? 0.16 : 0.08;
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

  /** Share of the sun that gets through the banks of fog, on average. */
  public throughFog = 1;
  private flashing = false;
  private readonly sunPosition = new Vector3();
  private readonly sunOwn = { colour: new Color(), intensity: 0 };

  /**
   * For the instant of a flash the bolt takes the place of the sun, which under those clouds hardly counts: the land gets
   * hard shadows from the side where it strikes, and the sea its glitter. `null`: the sun is back.
   */
  public setFlash(dir: Vector3 | null, colour: Color, strength: number): void {
    const sun = this.sunLight;
    if (dir) {
      if (!this.flashing) {
        this.flashing = true;
        this.sunPosition.copy(sun.position);
        this.sunOwn.colour.copy(sun.color);
        this.sunOwn.intensity = sun.intensity;
        sun.position.copy(dir).multiplyScalar(760);
        this.markShadowDirty();
      }
      sun.color.copy(colour);
      sun.intensity = Math.max(strength, this.sunOwn.intensity * 0.4);
      return;
    }
    if (!this.flashing) return;
    this.flashing = false;
    sun.position.copy(this.sunPosition);
    sun.color.copy(this.sunOwn.colour);
    sun.intensity = this.sunOwn.intensity;
    this.markShadowDirty();
  }

  public markShadowDirty(): void {
    this.sunLight.shadow.needsUpdate = true;
    for (const l of this.csm.lights) if (l.shadow) l.shadow.needsUpdate = true;
  }

  /** Sculpt-drag fast path: marks ONLY Cascade 0 (near 70 m) dirty -> eliminates 6-14 ms 3-cascade GPU spikes! */
  public markNearCascadeDirty(): void {
    this.cascadePending[0] = true;
  }

  /** Staggered post-stroke refresh: spreads the 3 CSM cascades across frames N, N+1, N+2 (zero single-frame spike!). */
  public markShadowsStaggeredDirty(): void {
    this.cascadePending.fill(true);
  }

  /**
   * Cascades follow the camera, so they re-render only when it moves (or when the sun/terrain
   * marks them dirty): a still camera costs no shadow passes at all.
   */
  public updateCascades(camera: Camera): void {
    const lights = this.csm.lights;
    for (const l of lights) if (l.shadow) l.shadow.autoUpdate = false;
    this.cascadeFrame++;
    if (!camera.matrixWorld.equals(this.lastCameraMatrix)) {
      this.lastCameraMatrix.copy(camera.matrixWorld);
      this.cascadePending.fill(true);
    }
    // While the camera moves, the near cascade is redrawn every frame, the middle one every 2nd and the
    // far one every 4th (staggered): they cover 70 m-1.3 km at 0.3-1 m texels, so a few frames of lag
    // doesn't show, and each cascade's lookup matrix is only refreshed together with its map.
    for (let i = 0; i < lights.length; i++) {
      const shadow = lights[i].shadow;
      if (!shadow || !this.cascadePending[i]) continue;
      const period = (i === 0 ? 1 : i === 1 ? 2 : 4) * (LIGHT ? 2 : 1);
      if ((this.cascadeFrame + i) % period !== 0) continue;
      shadow.needsUpdate = true;
      this.cascadePending[i] = false;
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
      state.cloudCoverage !== this.lastCloudCoverage ||
      state.seaMist !== this.lastMist ||
      state.storm !== this.lastStorm;

    // It moves on once the flash is over.
    if ((!sunMoved && !atmoChanged) || this.flashing) {
      return false;
    }

    this.lastElevation = state.sunElevation;
    this.lastAzimuth = state.sunAzimuth;
    this.lastHaze = state.haze;
    this.lastOzone = state.ozone;
    this.lastCloudCoverage = state.cloudCoverage;
    this.lastMist = state.seaMist;
    this.lastStorm = state.storm;

    if (sunMoved) {
      this.markShadowDirty();
    }

    sunDirectionFromAngles(state.sunElevation, state.sunAzimuth, this.sunDir);
    this.sunLight.position.copy(this.sunDir).multiplyScalar(760);

    computeSunTransmittanceCPU(this.sunDir.y, state.haze, state.ozone, this.sunColor);
    const luma =
      0.2126 * this.sunColor.r + 0.7152 * this.sunColor.g + 0.0722 * this.sunColor.b;
    // White is the colour of the sun at midday, as for a camera set to daylight.
    const dayFactor = Math.min(1.0, Math.max(0.0, (this.sunDir.y + 0.05) / 0.45));
    this.sunLight.color.setRGB(this.sunColor.r, this.sunColor.g / 0.894, this.sunColor.b / 0.853);
    // A closed deck lets through almost no direct sun: what is left of the day comes from the whole sky.
    const overcast = overcastFor(state.cloudCoverage);
    const gloom = gloomFor(state.cloudCoverage);
    // Under a storm none at all: a glint of the sun on wet rock would give it away. The light is grey and comes from everywhere.
    const storm = stormLight(state.storm);
    const dims = (dry: number, wet: number): number => 1.0 - gloom * (dry + (wet - dry) * storm);
    // Fog hands much of the sun's light over to the whole of the air, white and from everywhere.
    const fog = banksFor(state.seaMist) * (1.0 - overcast);
    // One opens the lens as the sun goes down, so it dims less than it really does.
    this.sunLight.intensity = 7.9 * Math.sqrt(Math.max(0.0, luma)) * (1.0 - 0.9 * overcast) * dims(0.4, 0.94);
    this.throughFog = 1.0 - 0.52 * fog;
    this.sunLight.intensity *= this.throughFog;

    const { skyIntensity } = computeSkyAmbientCPU(
      this.sunDir.y,
      state.haze,
      state.ozone,
      this.skyAmbient,
      this.groundAmbient,
    );
    // With the sun low the sky is nearly as bright as ever, next to it: shadows turn blue, not black.
    const low = Math.max(0.0, Math.min(1.0, (this.sunDir.y + 0.06) / 0.08)) * Math.max(0.0, 1.0 - this.sunDir.y / 0.4);
    // Crisp cool sky-blue shadow fill (matching real Cantabrian midday skylight!). At sunset half of the sky is warm:
    // what is white, like foam, looks lilac in the shade rather than blue.
    this.skyAmbient.lerp(this.coolShadowSky, 0.52).lerp(this.lowSunSky, 0.6 * low * low).lerp(this.greySky, Math.max(overcast, 0.75 * fog));
    this.groundAmbient.setRGB(0.42, 0.43, 0.4).multiplyScalar(0.72);
    this.hemiLight.color.copy(this.skyAmbient);
    this.hemiLight.groundColor.copy(this.groundAmbient);
    // At sunset itself the glow of the whole sky is all the light there is, and eyes and cameras open up to it.
    // Not so behind clouds: there the light goes down with the day, or what is white, like foam, would shine on its own.
    const open = 1.0 - overcast;
    const deck = Math.min(1.0, Math.max(0.0, (this.sunDir.y + 0.08) / 0.36));
    const grey = overcast * deck * deck * (3.0 - 2.0 * deck);
    const glow = Math.max(0.0, 1.0 - Math.abs(this.sunDir.y) / 0.13) * open;
    // In the dead of night there is next to nothing.
    const awake = 1.0 - 0.9 * darknessFor(state.sunElevation);
    const whole = skyIntensity + (0.12 + 0.88 * deck * deck * (3.0 - 2.0 * deck) - skyIntensity) * overcast;
    this.hemiLight.intensity = (whole * 0.46 * (1.0 + 2.6 * low * open + 2.4 * grey) * (1.0 + 0.9 * fog) * dims(0.4, 0.22) + 0.62 * glow) * awake;

    // Atmospheric sky-bounce fill light from opposite azimuth so shadowed cliff faces reveal full limestone strata
    this.skyFillLight.position.set(-this.sunDir.x * 260, 165, -this.sunDir.z * 260);
    this.skyFillLight.color.copy(this.skyAmbient).lerp(this.fillTint, 0.55);
    // It has a direction, so wet rock would mirror it as a blue sun: not in the rain.
    this.skyFillLight.intensity = (0.14 + 0.24 * dayFactor) * (1.0 - (0.7 + 0.3 * storm) * overcast) * (1.0 - fog) * awake;

    if (scene) {
      // Luminous daytime PMREM IBL (~0.62 at midday -> natural photographic shadow fill!)
      scene.environmentIntensity = (0.28 + 0.34 * dayFactor) * (1.0 + 1.1 * low * open + 1.1 * overcast) * dims(0.4, 0.05) + 0.3 * glow;
    }

    return true;
  }
}
