import type { WebGPURenderer } from 'three/webgpu';

interface Pipelines {
  getForRender(renderObject: object, promises?: Promise<void>[] | null): unknown;
}

/**
 * While it is `on`, the driver builds the code of whatever is drawn on several threads at once and nothing waits for it:
 * what is not ready yet is left out of the picture. For the time the loading screen is up. Three.js would have it built
 * one piece after another, each when it is first needed, and that was half of the start.
 */
export class BuildAside {
  public on = false;
  private readonly under = new Set<Promise<void>>();

  /** `renderer` must have been initialised. */
  constructor(renderer: WebGPURenderer) {
    const pipelines = (renderer as unknown as { _pipelines: Pipelines })._pipelines;
    const build = pipelines.getForRender;
    pipelines.getForRender = (renderObject, promises = null) => {
      if (!this.on || promises) return build.call(pipelines, renderObject, promises);
      const made: Promise<void>[] = [];
      const pipeline = build.call(pipelines, renderObject, made);
      for (const p of made) {
        this.under.add(p);
        void p.finally(() => this.under.delete(p));
      }
      return pipeline;
    };
  }

  /** Pieces still under way. */
  public get left(): number {
    return this.under.size;
  }
}
