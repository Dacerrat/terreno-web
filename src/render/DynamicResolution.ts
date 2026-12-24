/**
 * Automatic render resolution: renders below native resolution only when the frame rate falls under
 * the target, and climbs back to native once there is headroom again. Almost all of this scene's GPU
 * cost is per pixel, so a 0.8 scale (64 % of the pixels) buys roughly a third of the frame time.
 *
 * The browser caps the frame rate at the display refresh, so "headroom" is read as: running at the
 * refresh rate (vsync-limited) or well above the target.
 */
export class DynamicResolution {
  /** Current scale applied on top of the device pixel ratio (1 = native). */
  public scale: number;

  private readonly targetFps: number;
  private readonly minScale: number;
  private windowStart = -1;
  private windowFrames = 0;
  private refreshFps = 0;
  private goodWindows = 0;
  /** No raise before this time: set after a raise had to be undone, so the scale doesn't oscillate. */
  private holdUntil = 0;
  private lastRaiseAt = -Infinity;

  constructor(targetFps = 60, minScale = 0.6, private readonly start = 1) {
    this.targetFps = targetFps;
    this.minScale = minScale;
    this.scale = start;
  }

  public reset(): void {
    this.scale = this.start;
    this.windowStart = -1;
    this.goodWindows = 0;
    this.holdUntil = 0;
  }

  /** Call once per frame with the rAF timestamp; returns true when the scale changed. */
  public update(nowMs: number): boolean {
    if (this.windowStart < 0) {
      this.windowStart = nowMs;
      this.windowFrames = 0;
      return false;
    }
    this.windowFrames++;
    const elapsed = nowMs - this.windowStart;
    if (elapsed < 500) return false;

    const fps = (this.windowFrames * 1000) / elapsed;
    this.windowStart = nowMs;
    this.windowFrames = 0;
    // A long stall (shader compile) or a hidden/occluded tab says nothing about the real frame cost.
    if (elapsed > 2000 || document.hidden) return false;
    this.refreshFps = Math.max(this.refreshFps * 0.995, fps);

    if (fps < this.targetFps * 0.92) {
      this.goodWindows = 0;
      if (this.scale <= this.minScale) return false;
      // The last raise is what pushed us under: keep this level for a while.
      if (nowMs - this.lastRaiseAt < 3000) this.holdUntil = nowMs + 15000;
      const step = fps < this.targetFps * 0.75 ? 0.1 : 0.05;
      this.scale = Math.max(this.minScale, Math.round((this.scale - step) * 100) / 100);
      return true;
    }

    const vsyncLimited = fps > this.refreshFps * 0.95;
    if (this.scale < 1 && (vsyncLimited || fps > this.targetFps * 1.25)) {
      this.goodWindows++;
      // Far above the target: climb back in bigger, quicker steps.
      const plenty = fps > this.targetFps * 1.6;
      if (this.goodWindows >= (plenty ? 2 : 4) && nowMs >= this.holdUntil) {
        this.goodWindows = 0;
        this.scale = Math.min(1, Math.round((this.scale + (plenty ? 0.1 : 0.05)) * 100) / 100);
        this.lastRaiseAt = nowMs;
        return true;
      }
    } else {
      this.goodWindows = 0;
    }
    return false;
  }
}
