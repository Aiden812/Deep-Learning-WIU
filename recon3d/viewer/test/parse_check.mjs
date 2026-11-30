/* Node-side parse check for the vendored GLTFLoader + test/box.glb fixture.
 * Run:  node recon3d/viewer/test/parse_check.mjs
 * Proves: vendor/GLTFLoader.js imports cleanly in plain ESM Node against the
 * vendored vendor/three.module.js (rewritten './three.module.js' specifier),
 * parses our GLB framing, and yields a Mesh with 4 verts / 6 indices / UVs /
 * a double-sided MeshStandardMaterial. Browser rendering check lives in
 * recon3d/viewer/meshtest.html. */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const { GLTFLoader } = await import(
  new URL('../vendor/GLTFLoader.js', import.meta.url).href);

let failed = false;
const check = (name, cond) => {
  console.log((cond ? 'PASS  ' : 'FAIL  ') + name);
  if (!cond) failed = true;
};

const buf = readFileSync(path.join(here, 'box.glb'));
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);

const gltf = await new Promise((res, rej) =>
  new GLTFLoader().parse(ab, '', res, rej));

check('gltf.scene returned', !!gltf && !!gltf.scene);
let mesh = null;
gltf.scene.traverse((o) => { if (o.isMesh && !mesh) mesh = o; });
check('a Mesh was created', !!mesh);
const geo = mesh.geometry;
const pos = geo.getAttribute('position');
const uv = geo.getAttribute('uv');
const idx = geo.getIndex();
check('position attribute: 4 vertices', pos && pos.count === 4);
check('uv attribute: 4 vertices', uv && uv.count === 4);
check('index buffer: 6 entries (2 triangles)', idx && idx.count === 6);
check('positions match fixture ([-0.5..0.5] quad)',
  pos.getX(0) === -0.5 && pos.getX(3) === 0.5 && pos.getZ(0) === 0);
check('material is MeshStandardMaterial, DoubleSide',
  mesh.material.type === 'MeshStandardMaterial' && mesh.material.side === 2);
check('bbox is the 1x1x0 quad', (() => {
  geo.computeBoundingBox();
  const b = geo.boundingBox;
  return Math.abs(b.min.x + 0.5) < 1e-6 && Math.abs(b.max.x - 0.5) < 1e-6
    && Math.abs(b.min.y + 0.5) < 1e-6 && Math.abs(b.max.y - 0.5) < 1e-6
    && Math.abs(b.min.z) < 1e-6 && Math.abs(b.max.z) < 1e-6;
})());
console.log(failed ? 'PARSE CHECK FAILED' : 'PARSE CHECK OK (node, three r162 vendored)');
process.exit(failed ? 1 : 0);
