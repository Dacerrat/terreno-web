export interface Pace {
  /** Pictures a second worth giving up every last bit of sharpness for... */
  smooth: number;
  /** ...and those there have to be, whatever it takes. */
  least: number;
  /** Pixels drawn for each one on screen, side by side: down to `good` nobody can tell. */
  start: number;
  good: number;
  min: number;
}

/**
 * How many pixels the scene is drawn with, from how fast it goes. `Temporal` fills in the rest, so that down to `good` it
 * looks the same: up to there speed comes first, as long as it can be noticed. Fewer pixels than that do show, and are
 * only for machines that would not keep up otherwise.
 */
export class DynamicResolution {
  public scale: number;

  private windowStart = -1;
  private pictures = 0;
  private goodWindows = 0;
  /** No more pixels before this time: the last time there were, it was too much. And how long to wait the next time. */
  private holdUntil = 0;
  private patience = 15000;
  private raisedAt = -Infinity;
  /** What it was like before there were fewer pixels. */
  private lowered = { scale: 0, fps: 0 };

  /** `period`: milliseconds between two pictures of the screen itself (see `watchScreen`). */
  constructor(
    private readonly pace: Pace,
    private readonly period: () => number,
  ) {
    this.scale = pace.start;
  }

  public reset(): void {
    this.scale = this.pace.start;
    this.windowStart = -1;
    this.goodWindows = 0;
    this.holdUntil = 0;
    this.patience = 15000;
  }

  /** Once per picture, with the time `requestAnimationFrame` gives. Whether `scale` has changed. */
  public update(now: number): boolean {
    if (this.windowStart < 0) {
      // A scene that has just opened is still being planted.
      this.start(now + 2500);
      return false;
    }
    if (now > this.windowStart) this.pictures++;
    const elapsed = now - this.windowStart;
    if (elapsed < 500) return false;
    const fps = (this.pictures * 1000) / elapsed;
    this.start(now);
    // A long stall or a page out of sight say nothing about the scene.
    if (elapsed > 2000 || document.hidden) return false;

    const next = this.next(now, fps);
    if (next === this.scale) return false;
    if (next < this.scale) this.lowered = { scale: this.scale, fps };
    else this.raisedAt = now;
    this.goodWindows = 0;
    this.scale = next;
    // Making room for another size takes a moment, which is not to count.
    this.start(now + 200);
    return true;
  }

  private start(at: number): void {
    this.windowStart = at;
    this.pictures = 0;
  }

  /** Pictures a second that `scale` is to give. */
  private wanted(scale: number): number {
    return Math.min(scale > this.pace.good ? this.pace.smooth : this.pace.least, 970 / this.period());
  }

  private next(now: number, fps: number): number {
    const { scale } = this;
    const { good, least, min } = this.pace;
    const wanted = this.wanted(scale);
    if (fps < wanted * 0.93) {
      this.goodWindows = 0;
      if (now - this.raisedAt < 3000) {
        this.holdUntil = now + this.patience;
        this.patience = Math.min(this.patience * 2, 240000);
      }
      const floor = scale > good && fps > least * 0.93 ? good : min;
      // Not if fewer pixels brought nothing the last time: then it is something else that takes the time.
      if (scale <= good && this.lowered.scale > scale && fps < this.lowered.fps * 1.02) return scale;
      return Math.max(Math.min(floor, scale), round(scale - (fps < wanted * 0.75 ? 0.1 : 0.05)));
    }

    const next = Math.min(1, round(scale + (scale < good ? 0.05 : 0.1)));
    // As fast as the screen there is no telling how much is left: it takes a try. Otherwise, about a third of the time goes
    // in pixels, and the rest is there whatever their number.
    const free = fps > 950 / this.period();
    const then = fps / (0.65 + 0.35 * (next / scale) ** 2);
    if (scale < 1 && now >= this.holdUntil && (free || then > this.wanted(next) * 1.02)) {
      // In no hurry where it can hardly be told: every change takes a moment.
      if (++this.goodWindows >= (scale < good ? 4 : 8)) return next;
    } else {
      this.goodWindows = 0;
    }
    return scale;
  }
}

const round = (v: number): number => Math.round(v * 100) / 100;

/** Looks at how often the screen takes a picture, from now until `stop` is called: for when the page has little to draw. */
export function watchScreen(): { period: () => number; stop: () => void } {
  // The shortest wait but one: a stall can leave two pictures close together.
  let [shortest, period, last, on] = [Infinity, Infinity, -1, true];
  const look = (now: number): void => {
    const wait = now - last;
    if (last >= 0 && wait > 2) {
      if (wait < shortest) [shortest, period] = [wait, shortest];
      else period = Math.min(period, wait);
    }
    last = now;
    if (on) requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
  return { period: () => (Number.isFinite(period) ? period : 1000 / 60), stop: () => (on = false) };
}
