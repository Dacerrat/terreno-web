/** A tool of the terrain as a finger uses it. */
export interface Brush {
  /** Shows where it would work. */
  aim(x: number, y: number): void;
  /** `other`: the second thing the tool does (Shift on a keyboard). */
  press(x: number, y: number, other: boolean): void;
  release(): void;
  /** Nothing is being pointed at any more. */
  leave(): void;
}

export interface TouchDeps {
  scene: HTMLElement;
  /** The view turns by so many pixels. */
  turn: (dx: number, dy: number) => void;
  /** The camera goes forward: pixels that two fingers have parted. */
  advance: (px: number) => void;
  /** Fingers fly the camera. The orbit mode has gestures of its own. */
  flying: () => boolean;
  /** What a single finger does: look around, work the ground, or place something where it is lifted. */
  holding: () => 'nothing' | 'brush' | 'stamp';
  other: () => boolean;
}

interface Finger {
  x: number;
  y: number;
}

/** Time given to a second finger to arrive before the first one starts to work the ground. */
const PATIENCE = 110;
/** Pixels that a finger may tremble. */
const TREMBLE = 8;

/**
 * Fingers on the scene: one looks around or uses the tool in hand, two always look and move. A stick on the left
 * flies, and two buttons on the right rise and sink.
 */
export class TouchControls {
  /** Where the stick is pushed to: right and forward, -1..1. */
  public readonly stick = { x: 0, y: 0 };
  /** 1 rising, -1 sinking. */
  public lift = 0;
  public brush: Brush | null = null;

  private readonly fingers = new Map<number, Finger>();
  private doing: 'nothing' | 'looking' | 'waiting' | 'working' | 'placing' | 'pair' = 'nothing';
  private from: Finger = { x: 0, y: 0 };
  private timer = 0;
  private pair = { x: 0, y: 0, apart: 0, turning: false, parting: false };
  private readonly pad: HTMLElement;

  constructor(private readonly d: TouchDeps) {
    this.pad = this.buildPad();
    const { scene } = d;
    const touch = (f: (e: PointerEvent) => void) => (e: PointerEvent): void => {
      if (e.pointerType === 'touch') f(e);
    };
    scene.addEventListener('pointerdown', touch((e) => this.down(e)));
    scene.addEventListener('pointermove', touch((e) => this.move(e)));
    scene.addEventListener('pointerup', touch((e) => this.up(e, false)));
    scene.addEventListener('pointercancel', touch((e) => this.up(e, true)));
    window.addEventListener('blur', () => this.drop());
    document.addEventListener('visibilitychange', () => this.drop());
  }

  /** Whether the stick or the buttons are moving the camera. */
  public get moving(): boolean {
    return this.stick.x !== 0 || this.stick.y !== 0 || this.lift !== 0;
  }

  public set padVisible(on: boolean) {
    this.pad.classList.toggle('hidden', !on);
    if (!on) this.drop();
  }

  private down(e: PointerEvent): void {
    this.fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.fingers.size === 1) {
      this.from = { x: e.clientX, y: e.clientY };
      const holding = this.brush ? this.d.holding() : 'nothing';
      if (holding === 'nothing') {
        this.doing = 'looking';
        return;
      }
      this.brush?.aim(e.clientX, e.clientY);
      this.doing = holding === 'stamp' ? 'placing' : 'waiting';
      if (this.doing === 'waiting') this.timer = window.setTimeout(() => this.work(), PATIENCE);
    } else if (this.fingers.size === 2) {
      this.putDown();
      this.doing = 'pair';
      this.pair = { ...this.middle(), turning: false, parting: false };
    }
  }

  private move(e: PointerEvent): void {
    const f = this.fingers.get(e.pointerId);
    if (!f) return;
    const [dx, dy] = [e.clientX - f.x, e.clientY - f.y];
    f.x = e.clientX;
    f.y = e.clientY;
    switch (this.doing) {
      case 'looking':
        if (this.d.flying()) this.d.turn(dx, dy);
        break;
      case 'waiting':
        this.brush?.aim(f.x, f.y);
        if (Math.hypot(f.x - this.from.x, f.y - this.from.y) > TREMBLE) this.work();
        break;
      case 'working':
      case 'placing':
        this.brush?.aim(f.x, f.y);
        break;
      case 'pair': {
        if (!this.d.flying()) break;
        const now = this.middle();
        const p = this.pair;
        // Each half of the gesture waits until it is clearly meant.
        if (!p.turning && Math.hypot(now.x - p.x, now.y - p.y) > TREMBLE) {
          p.turning = true;
          [p.x, p.y] = [now.x, now.y];
        }
        if (!p.parting && Math.abs(now.apart - p.apart) > TREMBLE * 1.5) {
          p.parting = true;
          p.apart = now.apart;
        }
        if (p.turning) {
          this.d.turn(now.x - p.x, now.y - p.y);
          [p.x, p.y] = [now.x, now.y];
        }
        if (p.parting) {
          this.d.advance(now.apart - p.apart);
          p.apart = now.apart;
        }
        break;
      }
    }
  }

  private up(e: PointerEvent, cancelled: boolean): void {
    if (!this.fingers.delete(e.pointerId)) return;
    if (this.doing === 'pair') {
      // The finger that stays goes on looking, but never starts to dig.
      this.doing = this.fingers.size === 1 && (!this.brush || this.d.holding() === 'nothing') ? 'looking' : 'nothing';
      return;
    }
    if (!cancelled && this.doing === 'placing') {
      this.brush?.press(e.clientX, e.clientY, this.d.other());
      this.brush?.release();
    } else if (!cancelled && this.doing === 'waiting') {
      // A tap leaves one short touch of the tool.
      this.work();
      window.setTimeout(() => this.putDown(), 90);
      return;
    }
    this.putDown();
  }

  private work(): void {
    window.clearTimeout(this.timer);
    if (this.doing !== 'waiting') return;
    this.doing = 'working';
    const f = [...this.fingers.values()][0] ?? this.from;
    this.brush?.press(f.x, f.y, this.d.other());
  }

  /** Stops whatever the tool was doing. */
  private putDown(): void {
    window.clearTimeout(this.timer);
    if (this.doing === 'working') this.brush?.release();
    if (this.doing !== 'looking') this.brush?.leave();
    this.doing = 'nothing';
  }

  private drop(): void {
    this.fingers.clear();
    this.putDown();
    this.stick.x = this.stick.y = this.lift = 0;
    this.pad.querySelector<HTMLElement>('.stick-knob')?.style.removeProperty('transform');
  }

  private middle(): Finger & { apart: number } {
    const [a, b] = [...this.fingers.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, apart: Math.hypot(a.x - b.x, a.y - b.y) };
  }

  private buildPad(): HTMLElement {
    const pad = document.createElement('div');
    pad.id = 'touch-pad';
    const stick = document.createElement('div');
    stick.className = 'stick';
    const knob = document.createElement('div');
    knob.className = 'stick-knob';
    stick.appendChild(knob);
    const steer = (e: PointerEvent): void => {
      const r = stick.getBoundingClientRect();
      const reach = r.width * 0.36;
      let x = (e.clientX - r.left - r.width / 2) / reach;
      let y = (e.clientY - r.top - r.height / 2) / reach;
      const far = Math.hypot(x, y);
      if (far > 1) [x, y] = [x / far, y / far];
      knob.style.transform = `translate(${x * reach}px, ${y * reach}px)`;
      const still = far < 0.12;
      this.stick.x = still ? 0 : x;
      this.stick.y = still ? 0 : -y;
    };
    const loose = (): void => {
      this.stick.x = this.stick.y = 0;
      knob.style.removeProperty('transform');
    };
    stick.addEventListener('pointerdown', (e) => {
      stick.setPointerCapture(e.pointerId);
      steer(e);
    });
    stick.addEventListener('pointermove', (e) => {
      if (stick.hasPointerCapture(e.pointerId)) steer(e);
    });
    for (const end of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) stick.addEventListener(end, loose);

    const lift = document.createElement('div');
    lift.className = 'lift';
    for (const [sign, face, name] of [[1, '▲', 'up'], [-1, '▼', 'down']] as const) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'cam-btn';
      b.textContent = face;
      b.dataset.lift = name;
      b.addEventListener('pointerdown', (e) => {
        b.setPointerCapture(e.pointerId);
        this.lift = sign;
      });
      for (const end of ['pointerup', 'pointercancel', 'lostpointercapture'] as const) {
        b.addEventListener(end, () => {
          if (this.lift === sign) this.lift = 0;
        });
      }
      lift.appendChild(b);
    }
    pad.append(stick, lift);
    pad.addEventListener('contextmenu', (e) => e.preventDefault());
    document.body.appendChild(pad);
    return pad;
  }
}
