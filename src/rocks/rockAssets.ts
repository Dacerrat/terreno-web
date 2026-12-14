import {
  BufferGeometry,
  type LoadingManager,
  Mesh,
  MeshStandardMaterial,
  NoColorSpace,
  SRGBColorSpace,
  Texture,
  Vector3,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export type RockAssetKey =
  | 'cliffSlab'
  | 'cliffBlockA'
  | 'cliffBlockB'
  | 'talusRock'
  | 'beachCobbles'
  | 'cragRock'
  | 'angularBlock'
  | 'slabRock';

export interface RockAsset {
  key: RockAssetKey;
  geometry: BufferGeometry;
  albedoMap: Texture;
  normalMap: Texture;
  armMap: Texture | null;
  aspect: Vector3;
}

export type RockAssetMap = Record<RockAssetKey, RockAsset>;

const MODEL_PATHS: Record<RockAssetKey, string> = {
  cliffSlab: `${import.meta.env.BASE_URL}models/cliff_slab.glb`,
  cliffBlockA: `${import.meta.env.BASE_URL}models/cliff_block_a.glb`,
  cliffBlockB: `${import.meta.env.BASE_URL}models/cliff_block_b.glb`,
  talusRock: `${import.meta.env.BASE_URL}models/talus_rock.glb`,
  beachCobbles: `${import.meta.env.BASE_URL}models/beach_cobbles.glb`,
  cragRock: `${import.meta.env.BASE_URL}models/crag_rock.glb`,
  angularBlock: `${import.meta.env.BASE_URL}models/angular_block.glb`,
  slabRock: `${import.meta.env.BASE_URL}models/slab_rock.glb`,
};

function smoothstepJS(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Reshapes a closed photogrammetry boulder scan into a continuous, tapered vertical cliff fin/buttress.
 * Pulls bottom & top forward-protruding edges back into the cliff plane (-Z) so the mesh NEVER exposes
 * flat horizontal black undersides or "climbing hold" overhangs, while keeping the sharp faceted front rock face.
 */
export function createTaperedCliffFinGeometry(source: BufferGeometry): BufferGeometry {
  const geom = source.clone();
  geom.computeBoundingBox();
  const box = geom.boundingBox!;
  const posAttr = geom.getAttribute('position');

  const minY = box.min.y;
  const maxY = box.max.y;
  const spanY = Math.max(maxY - minY, 1e-4);
  const minZ = box.min.z;
  const maxAbsX = Math.max(Math.abs(box.min.x), Math.abs(box.max.x), 1e-4);

  for (let i = 0; i < posAttr.count; i++) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);

    const ty = (y - minY) / spanY; // 0 at bottom, 1 at top
    const tx = Math.min(Math.abs(x) / maxAbsX, 1.0);

    // Gently tuck bottom & top rims back into the cliff plane without distorting rock tangent normals
    const botTaper = smoothstepJS(0.0, 0.2, ty);
    const topTaper = 1.0 - smoothstepJS(0.8, 1.0, ty);
    const sideTaper = 1.0 - smoothstepJS(0.7, 1.0, tx) * 0.3;
    const env = botTaper * topTaper * sideTaper;

    const zFromBack = z - minZ;
    const newZ = minZ + zFromBack * (0.28 + 0.72 * env);

    const widthPinch = 0.84 + 0.16 * (0.5 + 0.5 * botTaper) * (0.5 + 0.5 * topTaper);
    const newX = x * widthPinch;

    posAttr.setXYZ(i, newX, y, newZ);
  }

  posAttr.needsUpdate = true;
  geom.computeVertexNormals();
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

async function loadSingleRock(loader: GLTFLoader, key: RockAssetKey): Promise<RockAsset> {
  const gltf = await loader.loadAsync(MODEL_PATHS[key]);
  let foundMesh: Mesh | null = null;
  gltf.scene.traverse((obj) => {
    if (!foundMesh && obj instanceof Mesh) {
      foundMesh = obj;
    }
  });

  if (!foundMesh) {
    throw new Error(`No mesh found in ${MODEL_PATHS[key]}`);
  }

  const mesh = foundMesh as Mesh;
  const geom = mesh.geometry.clone();

  // Center at origin and normalize maximum half-extent to ~1.0 m so GPU scatter scales predictably
  geom.computeBoundingBox();
  const box = geom.boundingBox!;
  const center = new Vector3();
  const size = new Vector3();
  box.getCenter(center);
  box.getSize(size);

  const maxDim = Math.max(size.x, size.y, size.z, 0.001);
  const invScale = 2.0 / maxDim;
  geom.translate(-center.x, -center.y, -center.z);
  geom.scale(invScale, invScale, invScale);
  geom.computeVertexNormals();
  geom.computeBoundingBox();
  geom.computeBoundingSphere();

  const stdMat = Array.isArray(mesh.material)
    ? (mesh.material[0] as MeshStandardMaterial)
    : (mesh.material as MeshStandardMaterial);

  const albedoMap = stdMat.map!;
  const normalMap = stdMat.normalMap!;
  const armMap = stdMat.roughnessMap ?? stdMat.aoMap ?? null;

  albedoMap.colorSpace = SRGBColorSpace;
  albedoMap.anisotropy = 8;
  normalMap.colorSpace = NoColorSpace;
  normalMap.anisotropy = 8;
  if (armMap) {
    armMap.colorSpace = NoColorSpace;
    armMap.anisotropy = 4;
  }

  const aspect = size.clone().multiplyScalar(invScale);

  return {
    key,
    geometry: geom,
    albedoMap,
    normalMap,
    armMap,
    aspect,
  };
}

export async function loadRockAssets(manager?: LoadingManager): Promise<RockAssetMap> {
  const loader = new GLTFLoader(manager);
  const [
    cliffSlab,
    cliffBlockA,
    cliffBlockB,
    talusRock,
    beachCobbles,
    cragRock,
    angularBlock,
    slabRock,
  ] = await Promise.all([
    loadSingleRock(loader, 'cliffSlab'),
    loadSingleRock(loader, 'cliffBlockA'),
    loadSingleRock(loader, 'cliffBlockB'),
    loadSingleRock(loader, 'talusRock'),
    loadSingleRock(loader, 'beachCobbles'),
    loadSingleRock(loader, 'cragRock'),
    loadSingleRock(loader, 'angularBlock'),
    loadSingleRock(loader, 'slabRock'),
  ]);
  return {
    cliffSlab,
    cliffBlockA,
    cliffBlockB,
    talusRock,
    beachCobbles,
    cragRock,
    angularBlock,
    slabRock,
  };
}
