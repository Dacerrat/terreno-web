import { type PerspectiveCamera, type Vector2, Vector3 } from 'three';
import { LIGHT } from '../core/device.js';
import { type AtmosphereState, rainFor, seaSettings } from '../core/state.js';
import { breakingAt, type CoastalWaves, SWELL_PERIOD, waveSizeAt } from '../scene/CoastalWaves.js';
import type { SeaSpray, SpraySite } from '../scene/SeaSpray.js';
import type { KarstSDFWorld } from '../sdf/KarstSDF.js';
import { valueNoiseAt, wildCover, wildHash } from '../terrain/landCover.js';
import { Listening, type Screen } from './Listening.js';
import { breakerLoudness, coastPower, type SeaState, shoreNear, type ShorePlace } from './shoreline.js';
import { SoundBank, type SoundName, type Take } from './SoundBank.js';
import type { SoundSettings } from './soundSettings.js';

/** Ears hear height and what is behind; it costs too much for a phone. */
const PANNING: PanningModelType = LIGHT ? 'equalpower' : 'HRTF';
/** The longest that any recording of a wave takes to get to its strongest moment, seconds. */
const LEAD = 3.4;
/** Loudness at the ears, decibels, that takes up the whole range. Everything is mixed in decibels at a distance. */
const FULL = 98;
const gainOf = (db: number): number => Math.pow(10, (db - FULL) / 20);
const energyOf = (db: number): number => Math.pow(10, db / 10);
const SOUND_SPEED = 343;
/** Seconds by which sounds are arranged before they are due. */
const AHEAD = 0.4;
/** Metres over which air alone takes the brightness out of a sound. */
const AIR = 45;

const clamp = (v: number, a: number, b: number): number => Math.min(b, Math.max(a, v));
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const ramp = (a: number, b: number, x: number): number => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

export interface SoundSources {
  world: KarstSDFWorld;
  waves: CoastalWaves;
  spray: SeaSpray;
  windDir: { value: Vector2 };
  state: AtmosphereState;
  /** Where rock is being pushed about right now, if anywhere. */
  brush: () => Vector3 | null;
}

/** Glides to a value, without filling the timeline with changes nobody would hear. */
function glide(param: AudioParam, value: number, now: number, seconds: number): void {
  const known = param as AudioParam & { goal?: number };
  if (known.goal !== undefined && Math.abs(known.goal - value) <= Math.abs(value) * 0.015) return;
  known.goal = value;
  param.setTargetAtTime(value, now, seconds);
}

/** Echoes have to come at the rate of the context: the browser converts anything else, but not those. */
function atRate(buffer: AudioBuffer, rate: number): AudioBuffer {
  if (buffer.sampleRate === rate) return buffer;
  const step = buffer.sampleRate / rate;
  const out = new AudioBuffer({ length: Math.floor((buffer.length - 1) / step), numberOfChannels: buffer.numberOfChannels, sampleRate: rate });
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const [from, to] = [buffer.getChannelData(c), out.getChannelData(c)];
    for (let i = 0; i < to.length; i++) {
      const k = Math.floor(i * step);
      to[i] = lerp(from[k], from[k + 1], i * step - k);
    }
  }
  return out;
}

/** A point of the world that sounds: softer and duller with distance, and behind whatever stands in between. */
class Spot {
  public readonly input: GainNode;
  private readonly dull: BiquadFilterNode;
  private readonly pan: PannerNode;
  public screen: Screen = { loss: 0, cut: 20000 };
  /** Context time at which it may go. */
  public until = Infinity;
  private distance = 1;

  constructor(ctx: AudioContext, to: AudioNode, public x: number, public y: number, public z: number) {
    this.input = new GainNode(ctx, { gain: 0 });
    this.dull = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: 8000, Q: 0.4 });
    // Distance is worked out here: the panner only gives direction.
    this.pan = new PannerNode(ctx, { panningModel: PANNING, rolloffFactor: 0, positionX: x, positionY: y, positionZ: z });
    this.input.connect(this.dull).connect(this.pan).connect(to);
  }

  /** Metres to the listener, as of the last `hear`. */
  get far(): number {
    return this.distance;
  }

  public moveTo(x: number, y: number, z: number, now: number): void {
    [this.x, this.y, this.z] = [x, y, z];
    this.pan.positionX.setTargetAtTime(x, now, 0.05);
    this.pan.positionY.setTargetAtTime(y, now, 0.05);
    this.pan.positionZ.setTargetAtTime(z, now, 0.05);
  }

  public hear(ear: Vector3, now: number, quick = false): void {
    this.distance = Math.max(1.4, Math.hypot(this.x - ear.x, this.y - ear.y, this.z - ear.z));
    const pace = quick ? 0.001 : 0.07;
    glide(this.input.gain, Math.pow(10, -this.screen.loss / 20) / this.distance, now, pace);
    glide(this.dull.frequency, Math.min(20000 / (1 + this.distance / AIR), this.screen.cut), now, pace);
  }

  public drop(): void {
    this.input.disconnect();
    this.dull.disconnect();
    this.pan.disconnect();
  }
}

interface Voice {
  source: AudioBufferSourceNode;
  gain: GainNode;
  filter?: BiquadFilterNode;
}

/** A stretch of shore that is being listened to. */
interface Shore {
  place: ShorePlace;
  spot: Spot;
  /** The small water that never rests between one wave and the next. */
  wash: Voice | null;
  /** Numbers of the last waves arranged for, coming in and drawing back. */
  came: number;
  left: number;
  gone: boolean;
}

interface Cricket {
  spot: Spot;
  voice: GainNode;
  source: AudioBufferSourceNode;
  /** Context time until which it keeps quiet because someone came too close. */
  shy: number;
}

/**
 * What the scene sounds like from where the camera is. Nothing plays by itself: every breaker, run-up and blow against
 * rock is arranged for the moment and place in which the water shows it, plus the time that sound takes to arrive.
 */
export class SoundScape {
  private ctx: AudioContext | null = null;
  private bank: SoundBank | null = null;
  private readonly listening: Listening;
  private readonly ear = new Vector3();
  private readonly look = new Vector3();

  // Set in `build`.
  private master!: GainNode;
  /** Ears get used to loud and quiet places. */
  private used!: GainNode;
  private sea!: GainNode;
  private wind!: GainNode;
  private animals!: GainNode;
  private tools!: GainNode;
  private storm!: GainNode;
  private caveSend!: GainNode;
  private baySend!: GainNode;
  private bayDelay!: DelayNode;
  private readonly echoes = new Set<string>();
  private readonly loops = new Map<string, Voice>();
  /** The rest of the coast, towards four sides: a murmur, and the thunder of a heavy sea. */
  private roar: { spot: PannerNode; calm: GainNode; heavy: GainNode; dull: BiquadFilterNode; loud: number }[] = [];
  /** Rain around the head, from three sides: drops, steady rain and downpour. */
  private rain: { spot: PannerNode; dull: BiquadFilterNode; dx: number; dz: number; gains: GainNode[] }[] = [];
  private bushes: { spot: Spot; dx: number; dz: number; grass: GainNode; leaves: GainNode; green: number; stiff: number }[] = [];
  private grind: { spot: Spot; gain: GainNode } | null = null;

  private readonly shores = new Map<string, Shore>();
  private readonly passing: Spot[] = [];
  private rocks: { site: SpraySite; last: number }[] = [];
  private readonly crickets = new Map<string, Cricket>();
  private turn = 0;
  private nextShores = 0;
  private nextRoar = 0;
  private nextCrickets = 0;
  private nextGull = 6;
  private nextDrip = 0;
  private held = false;
  private stopping = 0;
  private bird: { x: number; y: number; z: number; vx: number; vz: number; since: number } | null = null;

  constructor(private readonly from: SoundSources, private settings: SoundSettings) {
    this.listening = new Listening(from.world);
    document.addEventListener('visibilitychange', () => this.pause(document.hidden));
  }

  /** Makes the sounds beforehand, so that they are ready when the browser lets them be heard. */
  public prepare(): void {
    if (!this.bank && this.settings.on) this.bank = new SoundBank();
  }

  /** Browsers allow no sound until the page is clicked or a key is pressed: call it then. */
  public wake(): void {
    if (!this.settings.on) return;
    this.prepare();
    if (!this.ctx) {
      this.ctx = new AudioContext({ latencyHint: 'playback' });
      this.build(this.ctx);
    }
    if (this.ctx.state === 'suspended' && this.audible) void this.ctx.resume();
  }

  public setSettings(settings: SoundSettings): void {
    this.settings = settings;
    if (settings.on) this.wake();
    else this.pause(true);
    this.applyVolumes();
  }

  /** The scene has been paused: not a sound until it goes on. */
  public hold(still: boolean): void {
    this.held = still;
    this.pause(still);
  }

  private pause(still: boolean): void {
    if (!this.ctx) return;
    clearTimeout(this.stopping);
    // Faded out first, or it would click.
    if (still) this.stopping = window.setTimeout(() => void this.ctx?.suspend(), 160);
    else if (this.audible) void this.ctx.resume();
    this.applyVolumes();
  }

  private get audible(): boolean {
    return this.settings.on && !this.held && !document.hidden;
  }

  private build(ctx: AudioContext): void {
    // Nothing gets past the limiter, however hard the sea hits.
    const limiter = new DynamicsCompressorNode(ctx, { threshold: -10, knee: 8, ratio: 12, attack: 0.004, release: 0.25 });
    limiter.connect(ctx.destination);
    this.master = new GainNode(ctx, { gain: 0 });
    this.master.connect(limiter);
    this.used = new GainNode(ctx, { gain: 1 });
    this.used.connect(this.master);
    [this.sea, this.wind, this.animals, this.tools, this.storm] = [0, 1, 2, 3, 4].map(() => {
      const bus = new GainNode(ctx);
      bus.connect(this.used);
      return bus;
    });
    this.caveSend = new GainNode(ctx, { gain: 0 });
    this.baySend = new GainNode(ctx, { gain: 0 });
    this.bayDelay = new DelayNode(ctx, { maxDelayTime: 1.2, delayTime: 0.1 });
    for (const bus of [this.sea, this.animals, this.tools, this.storm]) {
      bus.connect(this.caveSend);
      bus.connect(this.baySend);
    }
    this.applyVolumes();
  }

  private applyVolumes(): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const { volume, sea, wind, animals, storm } = this.settings;
    this.master.gain.setTargetAtTime(this.audible ? volume * volume * 2.4 : 0, now, this.audible ? 0.08 : 0.03);
    this.sea.gain.setTargetAtTime(sea * sea, now, 0.08);
    this.wind.gain.setTargetAtTime(wind * wind, now, 0.08);
    this.animals.gain.setTargetAtTime(animals * animals, now, 0.08);
    this.storm.gain.setTargetAtTime(storm * storm, now, 0.08);
  }

  /** Every frame. `time`: seconds on the water clock. */
  public update(time: number, camera: PerspectiveCamera): void {
    const { ctx, bank } = this;
    if (!ctx || !bank || ctx.state !== 'running') return;
    const now = ctx.currentTime;
    const { state, waves } = this.from;
    this.hearFrom(ctx, camera, now);
    this.furnish(ctx, bank);
    const around = this.listening.update(this.ear);

    const sea: SeaState = { wind: state.windSpeed, height: seaSettings(state).waveHeight };
    let heard = 0;
    if (waves.coast) {
      if (now > this.nextShores) {
        this.nextShores = now + 0.6;
        this.settleShores(ctx, sea);
      }
      for (const s of this.shores.values()) heard += this.waves(ctx, bank, s, sea, time, now);
      this.blows(ctx, bank, time, now);
      heard += this.far(sea, now);
    }
    heard += this.blowing(time, now, around.roof);
    heard += this.raining(ctx, bank, now, around.roof);
    this.wildlife(ctx, bank, now, around.roof);
    this.sculpting(now);

    for (let i = this.passing.length - 1; i >= 0; i--) {
      const s = this.passing[i];
      if (now > s.until) {
        s.drop();
        this.passing.splice(i, 1);
      } else s.hear(this.ear, now);
    }
    this.lookRound();

    glide(this.caveSend.gain, around.roof * around.roof * 1.1, now, 0.3);
    glide(this.baySend.gain, around.walls * (1 - around.roof) * 0.5, now, 0.5);
    glide(this.bayDelay.delayTime, clamp((2 * around.reach) / SOUND_SPEED - 0.12, 0.01, 1.1), now, 1.5);
    // Half of the difference between a gale and a still meadow is lost on the ears.
    const loud = 10 * Math.log10(Math.max(1, heard));
    glide(this.used.gain, Math.pow(10, clamp(-0.42 * (loud - 64), -9, 13) / 20), now, 2.2);
  }

  private hearFrom(ctx: AudioContext, camera: PerspectiveCamera, now: number): void {
    this.ear.copy(camera.position);
    camera.getWorldDirection(this.look);
    const l = ctx.listener;
    if (l.positionX) {
      const set = (p: AudioParam, v: number): void => void p.setTargetAtTime(v, now, 0.03);
      set(l.positionX, this.ear.x);
      set(l.positionY, this.ear.y);
      set(l.positionZ, this.ear.z);
      set(l.forwardX, this.look.x);
      set(l.forwardY, this.look.y);
      set(l.forwardZ, this.look.z);
    } else {
      l.setPosition(this.ear.x, this.ear.y, this.ear.z);
      l.setOrientation(this.look.x, this.look.y, this.look.z, 0, 1, 0);
    }
  }

  // ---------------------------------------------------------------- what never stops

  private loop(ctx: AudioContext, take: Take, to: AudioNode, filter?: BiquadFilterNode): Voice {
    const source = new AudioBufferSourceNode(ctx, { buffer: take.buffer, loop: true, loopStart: take.at, loopEnd: take.at + take.for });
    const even = new GainNode(ctx, { gain: take.gain });
    const gain = new GainNode(ctx, { gain: 0 });
    if (filter) source.connect(even).connect(filter).connect(gain).connect(to);
    else source.connect(even).connect(gain).connect(to);
    source.start(0, take.at + Math.random() * take.for);
    return { source, gain, filter };
  }

  /** Starts each lasting sound as soon as it is there. */
  private furnish(ctx: AudioContext, bank: SoundBank): void {
    if (this.roar.length === 0 && bank.get('roar') && bank.get('surf')) {
      [[1, 0], [0, 1], [-1, 0], [0, -1]].forEach(([x, z], i) => {
        const spot = new PannerNode(ctx, { panningModel: PANNING, rolloffFactor: 0, positionX: x * 300, positionZ: z * 300 });
        const dull = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: 2500, Q: 0.3 });
        dull.connect(spot).connect(this.sea);
        this.roar.push({ spot, calm: this.loop(ctx, bank.get('roar', i)!, dull).gain, heavy: this.loop(ctx, bank.get('surf', i)!, dull).gain, dull, loud: -40 });
      });
    }
    // Wind has no place of its own: each ear hears another stretch of it.
    const pairs: [SoundName, number, () => BiquadFilterNode | undefined][] = [
      ['air', 0, () => new BiquadFilterNode(ctx, { type: 'lowpass', frequency: 600, Q: 0.5 })],
      ['ears', 0, () => undefined],
      ['whistle', 1, () => undefined],
    ];
    for (const [name, step, filter] of pairs) {
      if (this.loops.has(`${name}0`) || !bank.get(name)) continue;
      for (const side of [0, 1]) {
        const pan = new StereoPannerNode(ctx, { pan: side ? 0.75 : -0.75 });
        pan.connect(this.wind);
        const voice = this.loop(ctx, bank.get(name, side * step)!, pan, filter());
        voice.source.playbackRate.value = side ? 0.96 : 1;
        this.loops.set(`${name}${side}`, voice);
      }
    }
    if (this.bushes.length === 0 && bank.get('grass') && bank.get('leaves')) {
      for (let i = 0; i < 4; i++) {
        const angle = 0.6 + (i * Math.PI) / 2;
        const spot = new Spot(ctx, this.wind, this.ear.x, this.ear.y, this.ear.z);
        const [a, b] = [bank.get('grass', i)!, bank.get('leaves', i)!];
        this.bushes.push({ spot, dx: Math.cos(angle) * (3.5 + i), dz: Math.sin(angle) * (3.5 + i), grass: this.loop(ctx, a, spot.input).gain, leaves: this.loop(ctx, b, spot.input).gain, green: 0, stiff: 0.5 });
      }
    }
    for (const [name, send] of [['caveEcho', this.caveSend], ['bayEcho', this.baySend]] as const) {
      const take = this.echoes.has(name) ? null : bank.get(name);
      if (!take) continue;
      this.echoes.add(name);
      const echo = new ConvolverNode(ctx, { buffer: atRate(take.buffer, ctx.sampleRate) });
      if (name === 'bayEcho') send.connect(this.bayDelay).connect(echo);
      else send.connect(echo);
      echo.connect(this.used);
    }
    const grind = this.grind ? null : bank.get('grinding');
    if (grind) {
      const spot = new Spot(ctx, this.tools, 0, 0, 0);
      this.grind = { spot, gain: this.loop(ctx, grind, spot.input).gain };
    }
  }

  // ---------------------------------------------------------------- the sea

  /** `offset`: seconds of it that have already gone by. */
  private play(ctx: AudioContext, take: Take, to: AudioNode, db: number, when: number, rate = 1, offset = 0): void {
    const now = ctx.currentTime;
    const source = new AudioBufferSourceNode(ctx, { buffer: take.buffer, playbackRate: rate });
    const loud = gainOf(db) * take.gain;
    const gain = new GainNode(ctx, { gain: loud });
    // One that had already begun comes up instead of cutting in.
    const missed = Math.max(offset, (now - when) * rate);
    if (missed > 0.02) {
      gain.gain.setValueAtTime(0, now);
      gain.gain.linearRampToValueAtTime(loud, now + 0.5);
    }
    source.connect(gain).connect(to);
    source.onended = () => gain.disconnect();
    const from = missed > 0.02 ? missed : 0;
    if (from < take.for) source.start(Math.max(now, when), take.at + from, take.for - from);
  }

  private settleShores(ctx: AudioContext, sea: SeaState): void {
    const { world, waves, spray } = this.from;
    const now = ctx.currentTime;
    const { x, z } = this.ear;
    const places = shoreNear(waves.coast!, world, x, z, sea, [...this.shores.values()].filter((s) => !s.gone).map((s) => s.place));
    const wanted = new Set<string>();
    for (const place of places) {
      const key = `${place.kind}:${place.cell}`;
      wanted.add(key);
      const known = this.shores.get(key);
      if (known) {
        known.place = place;
        known.gone = false;
        known.spot.until = Infinity;
        continue;
      }
      const spot = new Spot(ctx, this.sea, place.x, place.kind === 'breaker' ? 0.8 : 0.5, place.z);
      spot.screen = this.listening.screen(this.ear, spot);
      spot.hear(this.ear, now, true);
      let wash: Voice | null = null;
      const small = place.kind !== 'breaker' && spot.far < 70 ? this.bank?.get('wash', place.cell) : null;
      if (small) {
        wash = this.loop(ctx, small, spot.input);
        wash.source.playbackRate.value = 0.9 + 0.2 * Math.random();
      }
      this.shores.set(key, { place, spot, wash, came: -1, left: -1, gone: false });
    }
    for (const [key, s] of this.shores) {
      if (wanted.has(key)) continue;
      if (!s.gone) {
        // What is still sounding there may finish.
        s.gone = true;
        s.spot.until = now + 8;
      } else if (now > s.spot.until) {
        s.wash?.source.stop();
        s.spot.drop();
        this.shores.delete(key);
      }
    }
    const near = spray.sites.filter((s) => Math.hypot(s.x - x, s.z - z) < 260);
    const last = new Map(this.rocks.map((r) => [r.site, r.last]));
    this.rocks = near.map((site) => ({ site, last: last.get(site) ?? -1 }));
  }

  /** Arranges the next wave of a stretch of shore. Returns its share of the loudness around. */
  private waves(ctx: AudioContext, bank: SoundBank, s: Shore, sea: SeaState, time: number, now: number): number {
    s.spot.hear(this.ear, now);
    const { place, spot } = s;
    const coast = this.from.waves.coast!;
    const [arrival, energy] = [coast.arrival[place.cell], coast.energy[place.cell]];
    const { height, front } = breakingAt(coast.depth[place.cell], energy, sea.wind, sea.height);
    const late = spot.far / SOUND_SPEED;
    const spread = 10 * Math.log10(place.span / 15);
    const quiet = 20 * Math.log10(spot.far) + spot.screen.loss;

    /** The wave whose sound, which leads its moment by `lead`, has to start next. If none was arranged yet, the one before too. */
    const arrange = (phase: number, lead: number, last: number, each: (idx: number, start: number, behind: number) => void): number => {
      if (s.gone) return last;
      const idx = Math.ceil((time + lead - arrival) / SWELL_PERIOD + 64 - phase);
      const due = arrival + (idx + phase - 64) * SWELL_PERIOD - lead - time;
      if (last < 0) {
        const behind = SWELL_PERIOD - due;
        each(idx - 1, now, behind);
        last = idx - 1;
      }
      if (idx <= last || due > AHEAD) return last;
      each(idx, now + due + late, 0);
      return idx;
    };
    /** Puts the strongest moment of a recording `after` seconds past the moment that was arranged. */
    const sound = (name: SoundName, db: number, start: number, behind: number, after = 0): void => {
      const take = bank.pick(name);
      if (!take) return;
      const rate = 0.93 + 0.14 * Math.random();
      const when = start + LEAD + after - take.lead / rate - behind;
      if (behind > 0 && now - when > (take.for / rate) * 0.7) return;
      this.play(ctx, take, spot.input, db + spread, when, rate);
    };
    const washed = (db: number): void => {
      if (s.wash) glide(s.wash.gain.gain, s.gone ? 0 : gainOf(db), now, 0.8);
    };

    if (place.kind === 'breaker') {
      s.came = arrange(front, LEAD, s.came, (idx, start, behind) => {
        const high = height * waveSizeAt(place.x, place.z, idx);
        const breaking = ramp(0.26, 0.56, high / Math.max(coast.depth[place.cell], 0.12));
        if (breaking < 0.12) return;
        sound(high < 0.62 ? 'breakerSmall' : high < 1.25 ? 'breakerMedium' : 'breakerBig', breakerLoudness(high) + 20 * Math.log10(breaking), start, behind);
      });
      return energyOf(breakerLoudness(height * 0.75) + spread - quiet - 4);
    }

    const strength = (idx: number): number => (0.5 + 0.5 * waveSizeAt(place.x, place.z, idx)) * (0.45 + 0.75 * energy) * (((0.55 + sea.wind) * sea.height) / 1.3);
    if (place.kind === 'rocks') {
      washed(69 + 14 * Math.log10(strength(0) + 0.05));
      s.came = arrange(0.28, LEAD, s.came, (idx, start, behind) => sound('lap', 78 + 20 * Math.log10(strength(idx)), start, behind));
      return energyOf(73 + spread - quiet);
    }
    // The sheet of water runs up for a third of the period and draws back during the rest (`tidalZone` in cliffGeology.ts).
    washed(67 + 14 * Math.log10(strength(0) + 0.05));
    s.came = arrange(0.1, LEAD, s.came, (idx, start, behind) => sound(place.stones > 0.5 ? 'stonesUp' : 'sandUp', 82 + 22 * Math.log10(strength(idx)), start, behind, 1.1));
    if (place.stones > 0.5) {
      s.left = arrange(0.5, LEAD, s.left, (idx, start, behind) => sound('stonesBack', 82 + 26 * Math.log10(strength(idx)), start, behind, 1.0));
    }
    return energyOf(79 + spread - quiet);
  }

  /** Waves that burst against rock, one by one: the very ones that throw up spray. */
  private blows(ctx: AudioContext, bank: SoundBank, time: number, now: number): void {
    if (!this.from.state.water.spray) return;
    for (const rock of this.rocks) {
      const { site } = rock;
      const { at, power } = this.from.spray.blowAt(site, time + LEAD);
      if (at <= rock.last || at - time > LEAD + AHEAD) continue;
      rock.last = at;
      if (power <= 0) continue;
      const far = Math.max(3, Math.hypot(site.x - this.ear.x, 1.5 - this.ear.y, site.z - this.ear.z));
      const loud = 97 + 26 * Math.log10(power);
      // Those that would be lost in the rest are left out.
      if (loud - 20 * Math.log10(far) < 44 || this.passing.length > 14) continue;
      const take = bank.pick(power > 0.75 ? 'blowBig' : 'blowSmall');
      if (!take) continue;
      const rate = (power > 1.3 ? 0.86 : 0.94) + 0.14 * Math.random();
      this.once(ctx, take, this.sea, site.x, 1.5, site.z, loud, now + (at - time) - take.lead / rate, rate);
    }
  }

  /** A sound with a place of its own that goes when it ends. */
  private once(ctx: AudioContext, take: Take, to: AudioNode, x: number, y: number, z: number, db: number, when: number, rate = 1): Spot {
    const spot = new Spot(ctx, to, x, y, z);
    spot.screen = this.listening.screen(this.ear, spot);
    spot.hear(this.ear, ctx.currentTime, true);
    const start = when + spot.far / SOUND_SPEED;
    this.play(ctx, take, spot.input, db, start, rate);
    spot.until = start + take.for / rate + 0.2;
    this.passing.push(spot);
    return spot;
  }

  /** The coast beyond the nearest waves. */
  private far(sea: SeaState, now: number): number {
    if (now > this.nextRoar && this.roar.length > 0) {
      this.nextRoar = now + 1.3;
      const { x, y, z } = this.ear;
      coastPower(this.from.waves.coast!, x, z, y, sea).forEach((side, k) => {
        const r = this.roar[k];
        const screen = this.listening.screen(this.ear, { x: side.x, y: 0.5, z: side.z });
        // The coast goes on beyond the map.
        r.loud = 10 * Math.log10(energyOf(side.loud - screen.loss) + energyOf(33 + 12 * Math.log10(sea.height * (0.55 + sea.wind))));
        // A calm sea murmurs; a heavy one thunders.
        const heavy = ramp(1.1, 2.6, sea.height * (0.55 + sea.wind));
        glide(r.calm.gain, gainOf(r.loud) * Math.sqrt(1 - heavy), now, 0.8);
        glide(r.heavy.gain, gainOf(r.loud) * Math.sqrt(heavy), now, 0.8);
        glide(r.dull.frequency, Math.min(20000 / (1 + side.far / AIR), screen.cut * 1.5, 6000), now, 0.8);
        r.spot.positionX.setTargetAtTime(side.x, now, 0.5);
        r.spot.positionY.setTargetAtTime(0, now, 0.5);
        r.spot.positionZ.setTargetAtTime(side.z, now, 0.5);
      });
    }
    let sum = 0;
    for (const r of this.roar) sum += energyOf(r.loud);
    return sum;
  }

  // ---------------------------------------------------------------- wind and plants

  private blowing(time: number, now: number, roof: number): number {
    const { state, windDir } = this.from;
    // Metres a second, with squalls that last some ten seconds and more of it higher up.
    const squall = 0.62 + 0.76 * (valueNoiseAt(time * 0.12, 3.7) * 0.7 + valueNoiseAt(time * 0.43, 9.1) * 0.3);
    const above = Math.max(1, this.ear.y - Math.max(0, this.listening.ground(this.ear.x, this.ear.z)));
    const open = this.listening.exposure(this.ear, windDir.value) * (1 - 0.85 * roof);
    const speed = Math.max(0.5, (1 + 6 * state.windSpeed) * squall * Math.pow(Math.min(above, 60) / 2, 0.12) * lerp(0.35, 1, open));
    const over = (at: number, slope: number, from = 5): number => at + slope * Math.log10(speed / from);

    for (const side of [0, 1]) {
      const [air, ears, whistle] = ['air', 'ears', 'whistle'].map((k) => this.loops.get(`${k}${side}`));
      // Gusts do not reach both ears at once.
      const own = 1 + 0.18 * (valueNoiseAt(time * 0.6, 21.3 + side * 40) - 0.5);
      if (air) {
        glide(air.gain.gain, gainOf(over(44, 44)) * own, now, 0.35);
        if (air.filter) glide(air.filter.frequency, 320 + 130 * speed, now, 0.4);
      }
      if (ears) glide(ears.gain.gain, gainOf(over(43, 42)) * own, now, 0.25);
      if (whistle) glide(whistle.gain.gain, speed > 7.5 ? gainOf(over(40, 58, 10)) * ramp(7.5, 10, speed) * own : 0, now, 0.5);
    }

    let sum = energyOf(over(42, 44)) + energyOf(over(46, 40) - 14);
    this.turn++;
    this.bushes.forEach((b, i) => {
      const [x, z] = [this.ear.x + b.dx, this.ear.z + b.dz];
      if ((this.turn + i * 7) % 28 === 0) {
        b.green = state.vegetation.enabled ? this.green(x, z) * Math.min(1.2, state.vegetation.density) : 0;
        b.stiff = this.stiff(x, z);
        b.spot.moveTo(x, this.listening.ground(x, z) + 0.5, z, now);
      }
      b.spot.hear(this.ear, now);
      // The very gust that is seen running over the grass (`evalWindWave` in ProceduralGrass.ts).
      const touch = b.green * (0.16 + 1.15 * this.gustAt(x, z, time)) * state.vegetation.windStrength;
      const loud = over(56, 46);
      glide(b.grass.gain, gainOf(loud) * touch * Math.sqrt(1 - b.stiff), now, 0.09);
      glide(b.leaves.gain, gainOf(loud - 1) * touch * Math.sqrt(b.stiff), now, 0.12);
      if (touch > 0.01) sum += energyOf(loud + 20 * Math.log10(touch) - 20 * Math.log10(b.spot.far));
    });
    return sum;
  }

  /** Rain, from single drops to a downpour. Under a roof it is only heard outside. */
  private raining(ctx: AudioContext, bank: SoundBank, now: number, roof: number): number {
    const wet = rainFor(this.from.state.storm);
    if (this.from.state.storm > 0) bank.wantStorm();
    const names: SoundName[] = ['rainSoft', 'rainMid', 'rainHard'];
    if (this.rain.length === 0) {
      if (wet <= 0 || names.some((n) => !bank.get(n))) return 0;
      for (let i = 0; i < 3; i++) {
        const angle = 0.9 + (i * Math.PI * 2) / 3;
        const spot = new PannerNode(ctx, { panningModel: PANNING, rolloffFactor: 0 });
        const dull = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: 16000, Q: 0.3 });
        dull.connect(spot).connect(this.storm);
        const gains = names.map((n) => {
          const voice = this.loop(ctx, bank.get(n, i)!, dull);
          voice.source.playbackRate.value = 0.95 + 0.05 * i;
          return voice.gain;
        });
        this.rain.push({ spot, dull, dx: Math.cos(angle) * 5, dz: Math.sin(angle) * 5, gains });
      }
    }
    const loud = 50 + 25 * Math.pow(wet, 0.8) - 13 * roof;
    const mid = ramp(0.18, 0.42, wet);
    const hard = ramp(0.52, 0.9, wet);
    const share = [1 - mid, mid * (1 - hard), hard];
    for (const r of this.rain) {
      r.gains.forEach((g, k) => glide(g.gain, wet > 0 ? gainOf(loud - 4) * Math.sqrt(share[k]) : 0, now, 0.9));
      glide(r.dull.frequency, lerp(16000, 1500, ramp(0.2, 0.8, roof)), now, 0.6);
      r.spot.positionX.setTargetAtTime(this.ear.x + r.dx, now, 0.05);
      r.spot.positionY.setTargetAtTime(this.ear.y + 1.5, now, 0.05);
      r.spot.positionZ.setTargetAtTime(this.ear.z + r.dz, now, 0.05);
    }
    return wet > 0 ? energyOf(loud) : 0;
  }

  /** A bolt has struck: its thunder sets out from there. `power`: 1 for an ordinary one. */
  public thunder(x: number, y: number, z: number, power: number): void {
    const { ctx, bank } = this;
    if (!ctx || !bank || ctx.state !== 'running') return;
    const far = Math.max(60, Math.hypot(x - this.ear.x, y - this.ear.y, z - this.ear.z));
    const take = bank.pick(far < 1300 ? 'thunderNear' : far < 3400 ? 'thunderMid' : 'thunderFar');
    if (!take) return;
    const now = ctx.currentTime;
    const roof = this.listening.update(this.ear).roof;
    const loud = 101 - 17 * Math.log10(Math.max(far, 250) / 400) + 12 * Math.log10(power) - 8 * roof;
    const dull = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: Math.min(18000, 26000 / (1 + far / 420)) * (1 - 0.7 * roof), Q: 0.3 });
    const out = new GainNode(ctx, { gain: 1 });
    // The channel is kilometres long: it comes from its side of the sky, but not from a point.
    const [px, pz] = [(x - this.ear.x) / far, (z - this.ear.z) / far];
    for (const [turn, share, late] of [[0, 0.8, 0], [0.9, 0.42, 0.031], [-0.9, 0.42, 0.047]]) {
      const [c, s] = [Math.cos(turn), Math.sin(turn)];
      const pan = new PannerNode(ctx, {
        panningModel: PANNING, rolloffFactor: 0,
        positionX: this.ear.x + (px * c - pz * s) * 100, positionY: this.ear.y + 45, positionZ: this.ear.z + (px * s + pz * c) * 100,
      });
      const part = new GainNode(ctx, { gain: share });
      out.connect(new DelayNode(ctx, { delayTime: late, maxDelayTime: 0.1 })).connect(part).connect(pan).connect(this.storm);
    }
    dull.connect(out);
    this.play(ctx, take, dull, loud, now + far / SOUND_SPEED, 0.88 + 0.2 * Math.random());
    window.setTimeout(() => out.disconnect(), (far / SOUND_SPEED + take.for * 1.3 + 1) * 1000);
  }

  private gustAt(x: number, z: number, time: number): number {
    const dir = this.from.windDir.value;
    const wind = this.from.state.windSpeed;
    const speed = 2.2 + 1.85 * wind;
    const along = x * dir.x + z * dir.y;
    const across = -x * dir.y + z * dir.x;
    const warp = valueNoiseAt(x * 0.018 - dir.x * time * 0.08, z * 0.018 - dir.y * time * 0.08) * 4.2;
    const a = Math.sin(along * 0.22 - time * speed + warp) * 0.5 + 0.5;
    const b = Math.sin(along * 0.38 + across * 0.14 - time * speed * 1.42 + warp * 0.65) * 0.5 + 0.5;
    return Math.pow(clamp(a * 0.72 + b * 0.28, 0, 1), 2.15);
  }

  /** 0-1: plants that the wind can move. */
  private green(x: number, z: number): number {
    const { world } = this.from;
    const h = this.listening.ground(x, z);
    if (h < 2) return 0;
    const slope = Math.hypot(this.listening.ground(x + 3, z) - h, this.listening.ground(x, z + 3) - h) / 3;
    const beach = world.land ? Math.max(world.land.beach(x, z), world.land.spray(x, h, z)) : ramp(5, 2.5, h);
    return ramp(1.5, 0.7, slope) * (1 - clamp(beach, 0, 1));
  }

  /** 0: grass, 1: scrub. */
  private stiff(x: number, z: number): number {
    const { land } = this.from.world;
    if (!land) return 0.3;
    if (land.pasture(x, z) > 0.5) return 0.05;
    const c = wildCover(x, z);
    return clamp(0.85 - 0.75 * c.glade + 0.2 * c.thick, 0.1, 1);
  }

  // ---------------------------------------------------------------- animals

  private wildlife(ctx: AudioContext, bank: SoundBank, now: number, roof: number): void {
    const { state } = this.from;
    const day = ramp(-3, 3, state.sunElevation);
    const calm = ({ clear: 1, fair: 1, overcast: 0.8, fog: 0.6, gale: 0.8, storm: 0.8 })[state.weather] * (1 - 0.8 * Math.max(ramp(0.35, 0.8, state.gale), ramp(0, 0.3, state.storm)));
    const { x, y, z } = this.ear;
    if (this.settings.animals > 0 && day > 0.2 && now > this.nextGull) this.gull(ctx, bank, now, calm, y);

    if (roof > 0.45 && now > this.nextDrip) {
      this.nextDrip = now - (0.9 / roof) * Math.log(1 - Math.random());
      const take = bank.pick('drip');
      const angle = Math.random() * Math.PI * 2;
      const far = 2.5 + 7 * Math.random();
      if (take) this.once(ctx, take, this.tools, x + Math.cos(angle) * far, y - 1.2, z + Math.sin(angle) * far, 58 + 8 * Math.random(), now + 0.05, 0.85 + 0.4 * Math.random());
    }

    // Inside a cave by the sea the water never rests.
    if (roof > 0.3 && !this.loops.has('cave') && bank.get('caveSea')) this.loops.set('cave', this.loop(ctx, bank.get('caveSea')!, this.sea));
    const cave = this.loops.get('cave');
    if (cave) glide(cave.gain.gain, roof > 0.3 ? gainOf(58 - 0.6 * Math.max(0, y - 3)) * ramp(0.3, 0.8, roof) : 0, now, 0.8);

    if (now > this.nextCrickets) {
      this.nextCrickets = now + 0.9;
      this.settleCrickets(ctx, bank, now, calm);
    }
    for (const c of this.crickets.values()) {
      c.spot.hear(this.ear, now);
      if (c.spot.far < 3.2) c.shy = now + 6 + 8 * Math.random();
      glide(c.voice.gain, now < c.shy ? 0 : gainOf(65), now, now < c.shy ? 0.03 : 0.8);
    }
  }

  private gull(ctx: AudioContext, bank: SoundBank, now: number, calm: number, height: number): void {
    const { x, z } = this.ear;
    const again = this.bird && Math.random() < 0.6;
    if (!again || !this.bird) {
      const angle = Math.random() * Math.PI * 2;
      const far = 30 * Math.pow(5.5, Math.random());
      const [px, pz] = [x + Math.cos(angle) * far, z + Math.sin(angle) * far];
      const course = Math.random() * Math.PI * 2;
      this.bird = { x: px, y: Math.max(this.listening.ground(px, pz), 0, height - 40) + 14 + 34 * Math.random(), z: pz, vx: Math.cos(course) * 8, vz: Math.sin(course) * 8, since: now };
    }
    const b = this.bird;
    const flown = Math.min(12, now - b.since);
    b.x += b.vx * flown;
    b.z += b.vz * flown;
    b.since = now;
    const luck = Math.random();
    const [name, loud]: [SoundName, number] = luck < 0.6 ? ['gullCall', 97] : luck < 0.82 ? ['gullLong', 99] : ['gullMew', 93];
    const take = bank.pick(name);
    if (take && Math.hypot(b.x - x, b.z - z) < 260) this.once(ctx, take, this.animals, b.x, b.y, b.z, loud, now + 0.05, 0.95 + 0.1 * Math.random());
    // One long call often gets an answer.
    if (name === 'gullLong' && Math.random() < 0.55) {
      this.bird = null;
      this.nextGull = now + 1.5 + 3 * Math.random();
    } else this.nextGull = now + 2.5 - (11 / calm) * Math.log(1 - Math.random());
  }

  /** Field crickets live each in its burrow, always the same ones, and sing most towards evening. */
  private settleCrickets(ctx: AudioContext, bank: SoundBank, now: number, calm: number): void {
    const { state } = this.from;
    const cell = 13;
    const singing = calm > 0.9 ? lerp(0.62, 0.2, ramp(4, 30, state.sunElevation)) : calm > 0.7 ? 0.12 : 0;
    const wanted = new Map<string, { x: number; z: number; far: number; n: number }>();
    const [ci, cj] = [Math.floor(this.ear.x / cell), Math.floor(this.ear.z / cell)];
    if (singing > 0 && this.ear.y - this.listening.ground(this.ear.x, this.ear.z) < 45) {
      for (let j = cj - 4; j <= cj + 4; j++) {
        for (let i = ci - 4; i <= ci + 4; i++) {
          const luck = wildHash(i + 401.7, j + 233.1);
          if (luck > singing) continue;
          const [x, z] = [(i + wildHash(i + 7.3, j + 91.7)) * cell, (j + wildHash(i + 55.1, j + 12.9)) * cell];
          const far = Math.hypot(x - this.ear.x, z - this.ear.z);
          if (far < 52 && this.green(x, z) > 0.6 && this.stiff(x, z) < 0.75) wanted.set(`${i},${j}`, { x, z, far, n: Math.floor(luck * 9973) });
        }
      }
    }
    const nearest = [...wanted].sort((a, b) => a[1].far - b[1].far).slice(0, 5);
    const keep = new Set(nearest.map(([k]) => k));
    for (const [key, c] of this.crickets) {
      if (keep.has(key)) continue;
      c.source.stop();
      c.spot.drop();
      this.crickets.delete(key);
    }
    for (const [key, { x, z, n }] of nearest) {
      const take = bank.get('cricket', n);
      if (this.crickets.has(key) || !take) continue;
      const spot = new Spot(ctx, this.animals, x, this.listening.ground(x, z) + 0.1, z);
      spot.screen = this.listening.screen(this.ear, spot);
      spot.hear(this.ear, now, true);
      const { source, gain } = this.loop(ctx, take, spot.input);
      source.playbackRate.value = 0.965 + 0.07 * ((n % 97) / 97);
      this.crickets.set(key, { spot, voice: gain, source, shy: 0 });
    }
  }

  // ---------------------------------------------------------------- tools

  private sculpting(now: number): void {
    if (!this.grind) return;
    const at = this.from.brush();
    if (at) {
      this.grind.spot.moveTo(at.x, at.y, at.z, now);
      this.grind.spot.hear(this.ear, now);
    }
    glide(this.grind.gain.gain, at ? gainOf(88) : 0, now, at ? 0.12 : 0.35);
  }

  /** What stands between the ears and each source changes slowly: a few at a time will do. */
  private lookRound(): void {
    const spots = [...[...this.shores.values()].map((s) => s.spot), ...this.passing, ...[...this.crickets.values()].map((c) => c.spot)];
    for (let k = 0; k < Math.min(3, spots.length); k++) {
      const s = spots[(this.turn * 3 + k) % spots.length];
      s.screen = this.listening.screen(this.ear, s);
    }
  }
}
