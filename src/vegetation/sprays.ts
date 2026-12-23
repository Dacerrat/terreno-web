import { BufferAttribute, BufferGeometry, Vector3 } from 'three';
import { random } from '../rocks/stoneMaterial.js';

/**
 * Bushes for whoever stands beside them or looks down on them: some forty pieces of foliage, each a window on the picture
 * of the whole plant, laid over its crown and facing out. A few large cards look right from the side only; from above one
 * sees their edges, curled like shavings.
 */
interface Spray {
  at: Vector3;
  /** Outwards, and which way its twigs point. */
  out: Vector3;
  up: Vector3;
  /** Half its width and height, metres at scale 1. */
  half: [number, number];
  /** Centre and half size of its window on the picture, 0-1. */
  window: [number, number, number, number];
  /** 0-1: light that gets in there. */
  open: number;
  /** A card with the whole plant, that stretches with it and keeps its corners. */
  whole?: boolean;
}

function build(sprays: Spray[], centreY: number): BufferGeometry {
  const pos: number[] = [];
  const reach: number[] = [];
  const nor: number[] = [];
  const look: number[] = [];
  const meta: number[] = [];
  const idx: number[] = [];
  const side = new Vector3();
  const p = new Vector3();
  const n = new Vector3();
  sprays.forEach((s, i) => {
    side.crossVectors(s.up, s.out).normalize();
    for (const [a, b] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      p.copy(s.at).addScaledVector(side, a * s.half[0]).addScaledVector(s.up, b * s.half[1]);
      // Lit as part of a round crown, not as a flat card.
      n.set(p.x, (p.y - centreY) * 0.85, p.z).normalize().addScaledVector(s.out, 0.28).normalize();
      n.y = Math.max(n.y, 0.22);
      n.normalize();
      // Low, wide plants squash the crown, not the leaves: corners are told apart from the middle of the piece.
      const middle = s.whole ? p : s.at;
      pos.push(middle.x, middle.y, middle.z);
      reach.push(p.x - middle.x, p.y - middle.y, p.z - middle.z);
      nor.push(n.x, n.y, n.z);
      look.push(s.window[0] + a * s.window[2], s.window[1] + b * s.window[3], s.whole ? 0 : a, s.whole ? 0 : b);
      meta.push(Math.min(1, Math.max(0, p.y)), s.open, 1, i * 1.7);
    }
    const v = i * 4;
    idx.push(v, v + 1, v + 2, v + 1, v + 3, v + 2);
  });
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  g.setAttribute('aReach', new BufferAttribute(new Float32Array(reach), 3));
  g.setAttribute('normal', new BufferAttribute(new Float32Array(nor), 3));
  g.setAttribute('aSpray', new BufferAttribute(new Float32Array(look), 4));
  g.setAttribute('aFoliageMeta', new BufferAttribute(new Float32Array(meta), 4));
  g.setIndex(idx);
  g.computeBoundingSphere();
  return g;
}

/** Twigs grow out and up: on top of the crown they fan out from its middle, on its sides they rise. */
function twigsAt(out: Vector3, turn: number): Vector3 {
  const level = Math.hypot(out.x, out.z);
  const grow = out.y > 0.72 ? new Vector3(out.x, 0, out.z) : new Vector3(0, 1, 0);
  if (grow.lengthSq() < 0.01 || level < 0.05) grow.set(Math.cos(turn), 0, Math.sin(turn));
  return grow.addScaledVector(out, -grow.dot(out)).normalize();
}

/** Gorse, heather and bramble: 1.7 m wide and 1.1 m tall at scale 1, like the picture. */
export function moundSprays(): BufferGeometry {
  const rand = random(4711);
  const sprays: Spray[] = [];
  const shell = (count: number, size: number, piece: number, open: number): void => {
    for (let i = 0; i < count; i++) {
      const cos = 1 - ((i + 0.5) / count) * 1.06;
      const sin = Math.sqrt(Math.max(0, 1 - cos * cos));
      const turn = i * 2.39996 + rand() * 0.7;
      const r = size * (0.86 + 0.28 * rand());
      const at = new Vector3(Math.cos(turn) * sin * 0.66 * r, 0.16 + Math.max(cos, -0.05) * 0.64 * r, Math.sin(turn) * sin * 0.66 * r);
      const out = new Vector3(Math.cos(turn) * sin * 1.1, cos + 0.22, Math.sin(turn) * sin * 1.1)
        .normalize()
        // Tilted at random: from any side some of it faces the eye, and nothing is seen along its surface only.
        .add(new Vector3(rand() - 0.5, (rand() - 0.5) * 0.7, rand() - 0.5).multiplyScalar(2.1))
        .normalize();
      if (out.dot(at) < 0) out.negate();
      const half = piece * (0.8 + 0.45 * rand());
      const across = Math.min(0.31, 0.3 * sin + 0.05) * (rand() < 0.5 ? -1 : 1) * (0.55 + 0.45 * rand());
      sprays.push({
        at,
        out,
        up: twigsAt(out, turn),
        half: [half, half * 0.94],
        window: [0.5 + across, 0.4 + 0.34 * Math.max(0, cos) + 0.05 * rand(), half / 1.7, half / 1.1],
        open: open * (0.82 + 0.18 * Math.max(0, cos)),
      });
    }
  };
  shell(16, 0.6, 0.32, 0.78);
  shell(46, 1, 0.24, 1);
  return build(sprays, 0.18);
}

/** Broom and tree heath, one metre tall at scale 1: stems from the ground up that open into a crown of twigs. */
export function uprightSprays(): BufferGeometry {
  const rand = random(1213);
  const sprays: Spray[] = [];
  for (let i = 0; i < 3; i++) {
    const turn = (i / 3) * Math.PI + 0.3;
    sprays.push({
      at: new Vector3(Math.cos(turn) * 0.03, 0.49, Math.sin(turn) * 0.03),
      out: new Vector3(Math.cos(turn), 0, Math.sin(turn)),
      up: new Vector3(0, 1, 0),
      half: [0.56, 0.5],
      window: [0.5, 0.5, 0.47 * (i % 2 ? -1 : 1), 0.49],
      open: 0.72,
      whole: true,
    });
  }
  const count = 17;
  for (let i = 0; i < count; i++) {
    const turn = i * 2.39996 + rand() * 0.8;
    const rim = Math.sqrt((i + 0.5) / count);
    const height = 0.86 - 0.36 * rim * rim - 0.1 * rand();
    const lean = 0.2 + 0.75 * rim;
    // Bundles of twigs that lean out: from above each shows its length.
    const up = new Vector3(Math.cos(turn) * lean, 1 - 0.45 * lean, Math.sin(turn) * lean).normalize();
    const out = new Vector3(Math.cos(turn), 0, Math.sin(turn)).addScaledVector(up, -Math.cos(turn) * up.x - Math.sin(turn) * up.z).normalize();
    if (out.y < 0) out.negate();
    const half = 0.17 + 0.08 * rand();
    sprays.push({
      at: new Vector3(Math.cos(turn) * rim * 0.27, height - half * 0.5, Math.sin(turn) * rim * 0.27),
      out,
      up,
      half: [half * 0.72, half * 1.25],
      window: [0.5 + (rand() - 0.5) * 0.34, 0.6 + 0.12 * rand(), (half * 0.72) / 1.25, half * 1.25],
      open: 0.82 + 0.18 * (1 - rim),
    });
  }
  return build(sprays, 0.3);
}
