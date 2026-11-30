/* Minimal 3D Gaussian splat renderer on plain three (no gaussian-splats-3d — its
 * entry module build is broken on modern three). Parses binary_little_endian
 * 3DGS PLY and rasterizes splats as screen-space 2D Gaussians projected from
 * their 3D covariance — same math as the original CUDA rasterizer (Kerbl et
 * al.), unlike the earlier circle-sprite approximation (round blobs made the
 * cloud look like random noisy dots). THREE is the importmap global. */
import * as THREE from 'three';

const TYPE_SIZE = { char: 1, uchar: 1, short: 2, ushort: 2, int: 4, uint: 4, float: 4, double: 8 };
const TYPE_GET = { char: 'getInt8', uchar: 'getUint8', short: 'getInt16', ushort: 'getUint16', int: 'getInt32', uint: 'getUint32', float: 'getFloat32', double: 'getFloat64' };

function parseHeader(text) {
  let nVerts = 0;
  const props = [];
  let inVertex = false;
  for (const line of text.split('\n')) {
    const t = line.trim().split(/\s+/);
    if (t[0] === 'property' && t[1] !== 'list' && inVertex) {
      props.push({ name: t[2], type: t[1] });
    } else if (t[0] === 'element') {
      inVertex = t[1] === 'vertex';
      if (inVertex) nVerts = +t[2];
    }
  }
  return { nVerts, props };
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const C0 = 0.2820947917701514; // DC spherical-harmonic term
const srgb2lin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));

/* fetch with a cap on TIME-TO-HEADERS (the body stream is not capped): a
 * stalled server can never hang the viewer forever. AbortController, not
 * AbortSignal.timeout — the WebView baseline that supports import maps
 * (Chrome/WebView 89+) predates AbortSignal.timeout (103). */
async function fetchTimed(url, ms) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), ms);
  try {
    return await fetch(url, { signal: ctrl.signal });
  } catch (e) {
    throw ctrl.signal.aborted ? new Error('timed out after ' + ms + ' ms: ' + url) : e;
  } finally {
    clearTimeout(t);
  }
}

/* Returns Promise<{points: THREE.Points, count: number}> */
export async function loadSplatPly(url, onProgress) {
  const resp = await fetchTimed(url, 20000);
  if (!resp.ok) throw new Error('HTTP ' + resp.status + ' for ' + url);
  const buf = new Uint8Array(await resp.arrayBuffer());
  if (onProgress) onProgress(0.6);
  let hs = 0;
  const head0 = new TextDecoder('latin1').decode(buf.subarray(0, Math.min(buf.length, 65536)));
  const nl = head0.indexOf('end_header');
  if (nl < 0) throw { name: 'BadHeader', message: 'bad ply header' };
  hs = head0.indexOf('\n', nl) + 1;
  const { nVerts, props } = parseHeader(head0.slice(0, nl));

  let stride = 0;
  const off = {};
  for (const p of props) {
    const sz = TYPE_SIZE[p.type];
    if (!sz) throw new Error('unsupported ply property type ' + p.type);
    off[p.name] = { o: stride, get: TYPE_GET[p.type], size: sz };
    stride += sz;
  }
  if (!/^ply\r?\nformat binary_little_endian 1\.0\r?\n/.test(head0) || !hs || !off.x || !off.y || !off.z || !Number.isSafeInteger(nVerts) || nVerts <= 0) throw new Error('Invalid binary PLY vertices');
  if (buf.byteLength < hs + stride * nVerts) throw new Error('truncated ply');
  const dv = new DataView(buf.buffer, buf.byteOffset + hs, stride * nVerts);

  const pos = new Float32Array(nVerts * 3);
  const col = new Float32Array(nVerts * 3);
  const isCloud = !off.scale_0 && !off.radius && off.red && off.green && off.blue;
  if (isCloud) {
    // Sparse RGB previews are opaque samples, not Gaussians. They need neither
    // covariance attributes nor transparency sorting; size is in CSS pixels.
    let n = 0;
    const names = ['x', 'y', 'z', 'red', 'green', 'blue'];
    const fields = names.map(name => off[name]);
    for (let i = 0; i < nVerts; i++) {
      for (let j = 0; j < 6; j++) {
        const f = fields[j], v = dv[f.get](i * stride + f.o, true);
        if (j < 3) pos[n * 3 + j] = v;
        else col[n * 3 + j - 3] = srgb2lin(v / 255);
      }
      if (Number.isFinite(pos[n*3]) && Number.isFinite(pos[n*3+1]) && Number.isFinite(pos[n*3+2])) n++;
    }
    if (!n) throw new Error('The point cloud contains no valid positions.');
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos.subarray(0,n*3),3));
    geo.setAttribute('color', new THREE.BufferAttribute(col.subarray(0,n*3),3));
    const points = new THREE.Points(geo,new THREE.PointsMaterial({vertexColors:true, size:3, sizeAttenuation:false}));
    onProgress?.(1);
    return { points, count:n, isCloud:true };
  }
  const alp = new Float32Array(nVerts);
  const quat = new Float32Array(nVerts * 4);
  const scl = new Float32Array(nVerts * 3);
  const has = (n) => off[n] !== undefined;
  let w = 0;
  for (let i = 0; i < nVerts; i++) {
    const b = i * stride;
    const g = (n) => dv[off[n].get](b + off[n].o, true);
    const x = g('x'), y = g('y'), z = g('z');
    if (!(isFinite(x) && isFinite(y) && isFinite(z))) continue; // brush emits NaN flyaways
    pos[w * 3] = x; pos[w * 3 + 1] = y; pos[w * 3 + 2] = z;
    if (has('f_dc_0')) {
      for (let k = 0; k < 3; k++) {
        let c = 0.5 + C0 * g('f_dc_' + k);
        c = c < 0 ? 0 : c > 1 ? 1 : c;
        col[w * 3 + k] = srgb2lin(c); // SH colors are sRGB; blend in linear, fragment re-encodes via colorspace_fragment
      }
    } else if (has('red')) {
      for (let k = 0; k < 3; k++) col[w * 3 + k] = srgb2lin(g(['red', 'green', 'blue'][k]) / 255);
    } else { col[w * 3] = col[w * 3 + 1] = col[w * 3 + 2] = 0.6; }
    alp[w] = has('opacity') ? sigmoid(g('opacity')) : has('alpha') ? g('alpha') : 1;
    let qw = 1, qx = 0, qy = 0, qz = 0;
    if (has('rot_0')) { qw = g('rot_0'); qx = g('rot_1'); qy = g('rot_2'); qz = g('rot_3'); }
    const qn = Math.hypot(qw, qx, qy, qz) || 1;
    quat[w * 4] = qw / qn; quat[w * 4 + 1] = qx / qn; quat[w * 4 + 2] = qy / qn; quat[w * 4 + 3] = qz / qn;
    if (has('scale_0')) {
      scl[w * 3] = Math.exp(g('scale_0')); scl[w * 3 + 1] = Math.exp(g('scale_1')); scl[w * 3 + 2] = Math.exp(g('scale_2'));
    } else { const r = has('radius') ? g('radius') : 0.002; scl[w * 3] = scl[w * 3 + 1] = scl[w * 3 + 2] = r; }
    w++;
  }
  const n = w;

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos.subarray(0, n * 3), 3));
  geo.setAttribute('acol', new THREE.BufferAttribute(col.subarray(0, n * 3), 3));
  geo.setAttribute('aalpha', new THREE.BufferAttribute(alp.subarray(0, n), 1));
  geo.setAttribute('aquat', new THREE.BufferAttribute(quat.subarray(0, n * 4), 4));
  geo.setAttribute('ascale', new THREE.BufferAttribute(scl.subarray(0, n * 3), 3));
  geo.computeBoundingSphere();

  const mat = new THREE.ShaderMaterial({
    uniforms: { uPx: { value: 900 }, uMinA: { value: 0.02 }, uGain: { value: 1 }, uRadK: { value: 1 } },
    transparent: true,
    depthWrite: false,
    vertexShader: `
      attribute vec3 acol; attribute float aalpha; attribute vec4 aquat; attribute vec3 ascale;
      uniform float uPx; uniform float uRadK;
      varying vec3 vcol; varying float valp;
      varying vec2 vOff;   // quad half-size in px
      varying vec3 vConic; // inverse 2D covariance (a, b, c)
      void main() {
        vcol = acol; valp = aalpha;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        // 3D covariance from quaternion (w,x,y,z) + scale, no transpose():
        // columns of R*S are s_i * col_i(R); then view-rotate each column.
        float qw = aquat.x, qx = aquat.y, qy = aquat.z, qz = aquat.w;
        vec3 c0 = vec3(1.0 - 2.0*(qy*qy + qz*qz), 2.0*(qx*qy + qw*qz), 2.0*(qx*qz - qw*qy));
        vec3 c1 = vec3(2.0*(qx*qy - qw*qz), 1.0 - 2.0*(qx*qx + qz*qz), 2.0*(qy*qz + qw*qx));
        vec3 c2 = vec3(2.0*(qx*qz + qw*qy), 2.0*(qy*qz - qw*qx), 1.0 - 2.0*(qx*qx + qy*qy));
        mat3 V = mat3(modelViewMatrix[0].xyz, modelViewMatrix[1].xyz, modelViewMatrix[2].xyz);
        vec3 w0 = V * (c0 * ascale.x * uRadK);
        vec3 w1 = V * (c1 * ascale.y * uRadK);
        vec3 w2 = V * (c2 * ascale.z * uRadK);
        float fx = uPx, fy = uPx;
        float zn = max(0.001, -mv.z);
        // projection Jacobian rows: J0 = [-fx/zn, 0, fx*mv.x/zn^2], J1 = [0, -fy/zn, fy*mv.y/zn^2]
        float j00 = -fx / zn, j02 = fx * mv.x / (zn * zn);
        float j11 = -fy / zn, j12 = fy * mv.y / (zn * zn);
        // Sig2 = J (W W^T) J^T where (W W^T)[i][j] = dot(w_i, w_j)
        float s00 = dot(w0, w0), s01 = dot(w0, w1), s02 = dot(w0, w2);
        float s11 = dot(w1, w1), s12 = dot(w1, w2), s22 = dot(w2, w2);
        float a = j00*j00*s00 + 2.0*j00*j02*s02 + j02*j02*s22 + 0.3;
        float b = j00*j11*s01 + j02*j11*s12 + j00*j12*s02 + j02*j12*s22;
        float c = j11*j11*s11 + 2.0*j11*j12*s12 + j12*j12*s22 + 0.3;
        float tr = a + c;
        float det = a * c - b * b;
        float disc = sqrt(max(0.0001, tr*tr*0.25 - det));
        float l1 = tr * 0.5 + disc;
        float hsz = clamp(3.0 * sqrt(l1), 1.0, 384.0); // 'half' is RESERVED in GLSL ES
        vConic = vec3(c, -b, a) / max(1e-9, det); // inv([[a,b],[b,c]])
        gl_PointSize = 2.0 * hsz;
        vOff = vec2(hsz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      varying vec3 vcol; varying float valp;
      varying vec2 vOff;
      varying vec3 vConic;
      uniform float uMinA; uniform float uGain;
      void main() {
        if (valp < uMinA) discard;   // clean mode culls the translucent haze
        vec2 d = (gl_PointCoord - vec2(0.5)) * 2.0 * vOff.x;
        float power = -0.5 * (vConic.x * d.x * d.x + vConic.y * d.x * d.y * 2.0 + vConic.z * d.y * d.y);
        if (power < -4.0) discard;
        float a = min(0.99, valp * exp(power) * uGain);
        if (a < 0.008) discard;
        gl_FragColor = vec4(vcol, a);
        // acol is linear (srgb2lin on the CPU); run the SAME output conversion
        // every stock three material uses — the renderer injects
        // linearToOutputTexel into every non-raw fragment prefix.
        #include <colorspace_fragment>
      }`,
  });
  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;
  if (onProgress) onProgress(1);
  return { points, count: n };
}

/* pixels per world unit at unit depth, for the current camera/renderer */
export function pointPxScale(renderer, camera) {
  const h = renderer.domElement.height;
  const fov = THREE.MathUtils.degToRad(camera.fov);
  return h / (2 * Math.tan(fov / 2));
}

/* Back-to-front sort so additive blending composites correctly. Called on
 * load and after the camera settles (debounced). */
export function sortSplats(points, camera) {
  const geo = points.geometry;
  const pos = geo.getAttribute('position');
  const n = pos.count;
  if (!n) return;
  points.updateWorldMatrix(true, false);
  const m = camera.matrixWorldInverse.elements; // world -> view, depth = m[2]x+m[6]y+m[10]z+m[14]
  const z = new Float32Array(n);
  for (let i = 0; i < n; i++) z[i] = m[2] * pos.getX(i) + m[6] * pos.getY(i) + m[10] * pos.getZ(i) + m[14];
  const order = new Uint32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  order.sort((x, y) => z[x] - z[y]); // far first (more negative depth first in view -z space)
  geo.setIndex(new THREE.BufferAttribute(order, 1));
  geo.setIndex(geo.getIndex()); // force upload
}
