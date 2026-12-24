import { type BufferAttribute, type BufferGeometry, Euler, Quaternion, type Texture, Vector3 } from 'three';
import {
  attribute,
  cameraPosition,
  clamp,
  distance,
  dot,
  float,
  mix,
  normalMap,
  positionGeometry,
  positionLocal,
  positionWorld,
  smoothstep,
  uv,
  varying,
  vec2,
  vec3,
} from 'three/tsl';
import type Node from 'three/src/nodes/core/Node.js';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { applyIntertidalZone, valueNoise2D } from '../terrain/cliffGeology.js';
import { soak } from '../atmosphere/storm.js';
import { skyVisibilityVertex } from '../lighting/skyVisibility.js';
import { PEBBLE_REACH, STONE_REACH } from '../terrain/landCover.js';
import { picture } from '../render/finer.js';

/** Height over width of worn stones. */
export const FLAT = 0.62;

/** What the tide zone needs to know. */
export interface StoneLook {
  uTime: Node<'float'>;
  uWindSpeed: Node<'float'>;
  uWindDir: Node<'vec2'>;
  foamTex: Texture;
}

/** Small repeatable generator (mulberry32): the same stones every time one comes back. */
export function random(seed: number): () => number {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Scanned stone with a colour of its own: pebbles and boulders of the beach, worn round, or blocks with the beds of their
 * cliff still showing. Each instance carries `aStone`: its centre and diameter.
 */
export function stoneMaterial(
  albedo: Texture,
  normals: Texture,
  light: number,
  look: StoneLook,
  kind: 'pebble' | 'boulder' | 'block',
): MeshStandardNodeMaterial {
  const m = new MeshStandardNodeMaterial({ fog: true });
  const stone = attribute('aStone', 'vec4') as unknown as Node<'vec4'>;
  if (kind === 'pebble') {
    // They grow out of the painted ground instead of popping up.
    const here = distance(cameraPosition, stone.xyz);
    const reach = mix(float(PEBBLE_REACH), float(STONE_REACH), smoothstep(0.135, 0.145, stone.w));
    m.positionNode = mix(stone.xyz, positionLocal, smoothstep(reach, reach.mul(0.8), here));
  }

  // The photograph gives the grain and the veins; each stone its own colour (the instance's, multiplied by three).
  const scan = picture(albedo, uv() as unknown as Node<'vec2'>).xyz;
  const grain = clamp(dot(scan, vec3(0.299, 0.587, 0.114)).div(light), 0.3, 2.1);
  const chroma = mix(vec3(1.0), scan.div(dot(scan, vec3(0.333))).clamp(0.6, 1.5), 0.22);
  const vStone = varying(stone, 'vStone');
  const fromBase = clamp(positionWorld.y.sub(vStone.y).div(vStone.w.mul(0.6)).add(0.5), 0.0, 1.0);
  let surface: Node<'vec3'> = chroma.mul(grain);
  if (kind === 'block') {
    const across = varying(positionGeometry.y.add(positionGeometry.x.mul(0.18)).mul(stone.w), 'vAcross');
    const beds = valueNoise2D(vec2(across.mul(5.3), vStone.x)).mul(0.6).add(valueNoise2D(vec2(across.mul(17.0), vStone.z)).mul(0.4));
    // Damp and dust gather where they rest.
    surface = surface.mul(smoothstep(0.22, 0.78, beds).mul(0.5).add(0.74)).mul(smoothstep(0.05, 0.5, fromBase).mul(0.5).add(0.5));
  }
  const tidal = applyIntertidalZone(
    surface,
    float(0.86),
    mix(float(0.35), float(1.0), smoothstep(0.0, 0.6, fromBase)),
    positionWorld,
    float(1.0),
    float(1.0),
    look.uTime,
    look.uWindSpeed,
    vec2(0.0, 1.0),
    look.uWindDir,
    look.foamTex,
    undefined,
    0,
  );
  const soaked = soak({
    albedo: tidal.albedo,
    rough: tidal.roughness,
    wPos: positionWorld,
    normal: vec3(0.0, 1.0, 0.0),
    open: skyVisibilityVertex(positionWorld),
    porous: float(0.15),
    holds: float(0.0),
    camDist: float(100.0),
    near: false,
  });
  m.colorNode = soaked.albedo;
  // Worn stone stays dull even when wet: a mirror would give the shape away.
  m.roughnessNode = clamp(soaked.rough, 0.21, 0.95);
  m.metalnessNode = float(0.0);
  m.aoNode = tidal.ao;
  m.normalNode = normalMap(picture(normals, uv() as unknown as Node<'vec2'>), vec2(0.9, 0.9));
  return m;
}

/** Turns a scanned rock over, wears its corners down as the sea does and flattens it a little. */
export function wearRound(source: BufferGeometry, angles: [number, number, number], round: number): BufferGeometry {
  const g = source.clone();
  g.applyQuaternion(new Quaternion().setFromEuler(new Euler(...angles)));
  g.computeBoundingBox();
  const centre = g.boundingBox!.getCenter(new Vector3());
  g.translate(-centre.x, -centre.y, -centre.z);
  const pos = g.getAttribute('position') as BufferAttribute;
  const nor = g.getAttribute('normal') as BufferAttribute;
  const p = new Vector3();
  const n = new Vector3();
  const out = new Vector3();
  let mean = 0;
  for (let i = 0; i < pos.count; i++) mean += p.fromBufferAttribute(pos, i).length() / pos.count;
  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i).divideScalar(mean);
    n.fromBufferAttribute(nor, i);
    out.copy(p).normalize();
    p.lerp(out, round);
    n.lerp(out, round * 0.85);
    pos.setXYZ(i, p.x, p.y * FLAT, p.z);
    n.set(n.x, n.y / FLAT, n.z).normalize();
    nor.setXYZ(i, n.x, n.y, n.z);
  }
  return g;
}
