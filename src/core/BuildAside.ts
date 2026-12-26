import type { WebGPURenderer } from 'three/webgpu';

interface Pipelines {
  getForRender(renderObject: object, promises?: Promise<void>[] | null): unknown;
  getForCompute(computeNode: object, bindings: object, promises?: Promise<void>[] | null): unknown;
}

interface Backend {
  device: GPUDevice;
  compute(group: object, node: object, bindings: object, pipeline: object, size?: unknown): void;
}

/**
 * While it is `on`, the driver builds the code of whatever is drawn on several threads at once and nothing waits for it:
 * what is not ready yet is left out of the picture. For the time the loading screen is up. Three.js would have it built
 * one piece after another, each when it is first needed, and that was half of the start.
 */
export class BuildAside {
  public on = false;
  private readonly under = new Set<Promise<void>>();
  private rehearsing = false;

  /** `renderer` must have been initialised. */
  constructor(renderer: WebGPURenderer) {
    // The driver reads each piece of code on the thread that also shows the page: one by one, what moves on the page
    // gets its turn in between. All together they would stop it for a good while.
    const backend = renderer.backend as unknown as Backend;
    const { device } = backend;
    const read = device.createShaderModule.bind(device);
    device.createShaderModule = (code) => {
      const module = read(code);
      if (this.on) device.queue.submit([]);
      return module;
    };
    const pipelines = (renderer as unknown as { _pipelines: Pipelines })._pipelines;
    const build = pipelines.getForRender;
    pipelines.getForRender = (renderObject, promises = null) => {
      if (!this.on || promises) return build.call(pipelines, renderObject, promises);
      return this.follow((made) => build.call(pipelines, renderObject, made));
    };
    // Sums are never left out, for others count on them: only when they are rehearsed.
    const buildSum = pipelines.getForCompute;
    pipelines.getForCompute = (node, bindings, promises = null) =>
      this.rehearsing && !promises ? this.follow((made) => buildSum.call(pipelines, node, bindings, made)) : buildSum.call(pipelines, node, bindings, promises);
    const sum = backend.compute;
    backend.compute = (group, node, bindings, pipeline, size) => {
      if (!this.rehearsing) sum.call(backend, group, node, bindings, pipeline, size);
    };
  }

  private follow(build: (made: Promise<void>[]) => unknown): unknown {
    const made: Promise<void>[] = [];
    const pipeline = build(made);
    for (const p of made) {
      this.under.add(p);
      void p.finally(() => this.under.delete(p));
    }
    return pipeline;
  }

  /** Pieces still under way. */
  public get left(): number {
    return this.under.size;
  }

  /** Has the code of whatever `draw` draws built beforehand, on other threads. What it draws this time is of no use. */
  public async prepare(draw: () => void): Promise<void> {
    const before = this.on;
    this.on = this.rehearsing = true;
    draw();
    this.on = before;
    this.rehearsing = false;
    await Promise.allSettled([...this.under]);
  }
}
