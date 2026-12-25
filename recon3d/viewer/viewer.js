/* recon3d viewer — renders the trained 3DGS ply (binary_little_endian, standard
 * 3DGS columns) as a colored point splat cloud on plain three.js, plus wireframe
 * anomaly boxes. Fully offline: three is vendored. gs3d's DropInViewer/Viewer
 * could not load a plain ply in 0.4.7 (resolves undefined / never / freezes the
 * splat-tree build), so we parse + draw ourselves.
 * Served at /recon-assets/<job>/viewer with window.__RECON_BOOT__ = {base, static}. */
import * as THREE from 'three';
import { loadSplatPly, pointPxScale, sortSplats } from '/recon-static/ply3d.js';

const boot = (typeof window.__RECON_BOOT__ === 'object' && window.__RECON_BOOT__) || {};
boot.base = boot.base || location.pathname.replace(/[^/]*$/, '');
boot.static = boot.static || '/recon-static/';
window.__RECON_VIEWER_BOOTED__ = true;   // index.html watchdog: stops the "viewer failed to start" card

/* fetch with a cap on TIME-TO-HEADERS (the body stream stays uncapped). A
 * stalled/dead phone server then produces a bounded error + visible fallback
 * instead of leaving "Opening scan…" on screen forever. AbortController by
 * hand: the import-map-capable WebView baseline (89) predates
 * AbortSignal.timeout (103). */
function fetchTimeout(url, ms, opts) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), ms);
  return fetch(url, Object.assign({}, opts, { signal: ctrl.signal }))
    .finally(() => clearTimeout(t))
    .catch((e) => {
      throw ctrl.signal.aborted ? new Error('timed out after ' + ms + ' ms: ' + url) : e;
    });
}

const CLASSES = {
  Caries: '#ff5d5d', Calculus: '#ffb04d', Mouth_Ulcer: '#ff7ad9',
  Tooth_Discoloration: '#5fb8ff', Hypodontia: '#6fe98f',
};
const colorFor = (c) => CLASSES[c] || '#e8e8e8';

const $ = (s) => document.querySelector(s);
const statusEl = $('#status'), legendEl = $('#legend'), controlsEl = $('#controls');

const options = $('#options'), tools = $('#tools'), notice = $('#notice');
function showDetails(open) {
  tools.hidden = !open;
  options.setAttribute('aria-expanded', String(open));
}
options.onclick = () => showDetails(tools.hidden);
addEventListener('keydown', e => { if (e.key === 'Escape' && !tools.hidden) { showDetails(false); options.focus(); } });
function chip(text) {
  const d = document.createElement('div'); d.textContent = text; statusEl.appendChild(d); return d;
}
function card(title, body, filename) {
  $('#card').style.display = 'grid';
  const heading = document.createElement('h2'), message = document.createElement('p'), link = document.createElement('a');
  heading.textContent = title; message.textContent = body; link.href = boot.base + 'out/' + filename;
  link.textContent = 'Download ' + filename;
  $('#card .inner').replaceChildren(heading, message, link); notice.textContent = '';
}
let metaFails = 0;
const meta = async (name) => {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch(boot.base + 'out/' + name + '.json', {signal: controller.signal});
    return response.ok ? await response.json() : {};
  } catch { metaFails++; return {}; }
  finally { clearTimeout(timeout); }
};
let cameraData;
const readCameras = () => cameraData ||= meta('cameras');

// ---------------------------------------------------------------- data
const [result, metrics, bx] = await Promise.all(['result','metrics','boxes'].map(meta));
const preview = result.representation === 'point_cloud' || result.mode === 'preview';
const surfaceOnly = metrics.trainer === 'surface';   // built straight as a mesh: there are no splats
const file = preview ? 'points.ply' : surfaceOnly ? 'mesh.glb' : 'model.ply';
function downloadLink(filename, label) {
  const link = document.createElement('a');
  link.href = boot.base + 'out/' + filename; link.download = filename; link.textContent = label;
  $('#downloads').appendChild(link);
}
if (!surfaceOnly) downloadLink(file, preview ? 'Point cloud (.ply)' : 'Gaussian model (.ply)');
const boxes = preview ? [] : (bx.boxes || []);
const marks = bx.painted ? await meta('marks') : {};   // painted areas, by box id
const scaleSrc = bx.scale_source || result.scale_source || 'arbitrary';
$('#kind').textContent = preview ? 'Point cloud preview' : 'Detailed reconstruction';
if (preview) chip('Sparse points from the capture. No training or annotations.');
if (metrics.backend) chip(metrics.backend === 'arkit' ? 'LiDAR + video' : 'Video only');
if (metrics.registered_frac != null) chip(`${Math.round(metrics.registered_frac * 100)}% of frames tracked`);
if (metrics.holdout_psnr) chip(`Held-out PSNR: ${metrics.holdout_psnr} dB`);
if (metrics.n_gaussians) chip(`${metrics.n_gaussians.toLocaleString()} Gaussians`);
if (metrics.triangles) chip(`${metrics.triangles.toLocaleString()} triangles`);
if (metaFails) chip('Scan details could not be loaded (phone offline?). The 3D view uses the saved model files directly.');
const sizeUnit = (v) => (scaleSrc === 'metric' ? `${Math.round(v * 1000)} mm`
                         : `${(v * 100).toFixed(0)}%`);

// ---------------------------------------------------------------- three setup
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas: $('#gl'), antialias: true });
} catch (e) {
  card('3D view unavailable', 'This browser could not start WebGL. Your saved scan is still available.', file);
  for (const el of document.querySelectorAll('footer button')) el.disabled = true;
  for (const b of boxes) chip(`${b.display_name} · ${b.n_views} views`);
  throw e;
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
let raf=0, lastFrame=0;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x121110);
const camera = new THREE.PerspectiveCamera(50, 1, 0.001, 2000);

// GPU context loss (RN WebView reclaim, app switch): without preventDefault
// the browser never restores, and with no listener the canvas just goes blank
// while "Opening…" text sits there. Show a real card; if the browser does
// restore the context, three re-uploads every buffer/program on next render.
let contextLost = false, ctxCard = false;
renderer.domElement.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  contextLost = true;
  if (raf) cancelAnimationFrame(raf);
  raf = 0;
  ctxCard = true;
  card('3D view interrupted', 'The graphics context was lost (app switch or GPU reclaim). Your scan is saved — reopen the viewer to continue.', file);
});
renderer.domElement.addEventListener('webglcontextrestored', () => {
  contextLost = false;
  if (ctxCard) { $('#card').style.display = 'none'; notice.textContent = ''; ctxCard = false; }
  syncPx(); scheduleSort(); invalidate();
});

// ---------------------------------------------------------------- camera framing
const fit = { center: new THREE.Vector3(), radius: 0.06 };
// the framing computed at load (ray-intersection or percentile fit) — what
// "reset view" returns to
const home = { center: null, radius: 0.06, dist: 0.1, theta: 0.6, phi: 1.25 };
home.set = function (c, r, d) { this.center = c.clone(); this.radius = r; this.dist = d; };
if (metrics.bbox_center && metrics.bbox_radius) {
  fit.center.fromArray(metrics.bbox_center);
  fit.radius = Math.max(metrics.bbox_radius, 1e-3);
} else if (boxes.length) {
  for (const b of boxes) fit.center.add(new THREE.Vector3(...b.center));
  fit.center.multiplyScalar(1 / boxes.length);
  fit.radius = Math.max(fit.radius, ...boxes.map((b) =>
    Math.hypot(...b.half_extents) + Math.hypot(...b.center)));
}
const orbit = { theta: 0.6, phi: 1.25, dist: fit.radius * 3.1, autorot: false };
// Which way is up comes from the recording: COLMAP worlds usually have y pointing down (and can
// be tilted), ARKit ones have it up. The orbit angles live in a frame whose +y is that direction.
const worldUp = new THREE.Vector3(0, 1, 0), tilt = new THREE.Quaternion(), untilt = new THREE.Quaternion();
{
  const sum = new THREE.Vector3();
  for (const f of (await readCameras()).frames || []) {
    if (!f.qvec) continue;
    const [w, x, y, z] = f.qvec;             // world->camera; image "up" is camera -y
    sum.add(new THREE.Vector3(0, -1, 0).applyQuaternion(new THREE.Quaternion(-x, -y, -z, w)));
  }
  if (sum.length() > 1e-3) worldUp.copy(sum).normalize();
  tilt.setFromUnitVectors(new THREE.Vector3(0, 1, 0), worldUp);
  untilt.copy(tilt).invert();
  camera.up.copy(worldUp);
}
function applyCam() {
  camera.position.setFromSphericalCoords(orbit.dist, orbit.phi, orbit.theta).applyQuaternion(tilt).add(fit.center);
  camera.lookAt(fit.center);
}
function orbitFrom(x, y, z) {      // stand on this side of the subject
  const v = new THREE.Vector3(x, y, z).normalize().applyQuaternion(untilt);
  orbit.theta = Math.atan2(v.x, v.z);
  orbit.phi = Math.acos(Math.max(-1, Math.min(1, v.y)));
}

// ---------------------------------------------------------------- model (splat path)
// Mesh mode (out/mesh.glb, TSDF triangle mesh) lives in its own section
// below and shares fit/orbit/boxes. The splat ply loads lazily so
// ?mode=mesh never downloads a possibly huge model.ply it will not show.
const meshProbe = preview ? Promise.resolve(false) : fetchTimeout(boot.base + 'out/mesh.glb', 8000, { method: 'HEAD' })
  .then((r) => !!r.ok).catch(() => false);
const wantMesh = new URLSearchParams(location.search).get('mode') !== 'splat' || surfaceOnly;
let meshKnown = false;        // HEAD result; resolved for real in the boot block
let splatPts = null;
let solidFrac = 1;   // fraction of splats with alpha >= 0.15 (fog detector)
let camOrigins = null;   // training-camera centers, kept for auto-capture view
let splatStarted = false, splatFailed = false;
const splatFit = { center: null, radius: 0.06, dist: 0.1 };  // framing to restore when toggling back from mesh
function startSplatLoad() {
  if (splatStarted) return;
  splatStarted = true;
  notice.textContent = preview ? 'Opening point cloud…' : 'Opening model…';
  loadSplatPly(boot.base + 'out/' + file)
    .then(async ({ points, count, isCloud }) => {
    splatPts = points;
    scene.add(points);
    points.visible = !meshMode;
    notice.textContent = '';
    if (isCloud || !metrics.n_gaussians) chip(`${count.toLocaleString()} ${isCloud ? 'points' : 'Gaussians'}`);
    // Robust framing. Primary: triangulate where the CAMERAS converged — the
    // least-squares intersection of all view rays is the subject the person
    // filmed, immune to splat haze. Fallback: percentile bbox of splats with
    // alpha >= 0.15. Anomaly boxes pull the frame so they stay visible.
    try {
      const posAttr = points.geometry.getAttribute('position');
      const p = posAttr.array, al = points.geometry.getAttribute('aalpha')?.array;
      const n = posAttr.count;
      const vis = [];
      const step = Math.max(1, Math.ceil(n / 16384));
      for (let k = 0; k < n; k += step) if (!al || al[k] >= 0.15) vis.push(k);
      solidFrac = n ? vis.length / Math.ceil(n / step) : 0;
      const at = (k, ax) => p[k * 3 + ax];
      let c = null, rad = 0.01, orbitDistOverride = null;
      try {
        const cj = await readCameras();
        const frames = (cj.frames || []).filter((f) => f.qvec && f.tvec);
        if (!isCloud && frames.length >= 4) {
          // Σ (I − d dᵀ) x = Σ (I − d dᵀ) o  →  point closest to every view ray
          const A = [0, 0, 0, 0, 0, 0, 0, 0, 0], b = [0, 0, 0];
          const origins = [];
          camOrigins = origins;
          for (const f of frames) {
            const [w, x, y, z] = f.qvec;
            const R = new THREE.Matrix4().makeBasis(
              new THREE.Vector3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
              new THREE.Vector3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
              new THREE.Vector3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)));
            const Rt = R.clone().transpose();                       // c2w rotation
            const o = new THREE.Vector3(...f.tvec).applyMatrix4(Rt).negate();
            const d = new THREE.Vector3(0, 0, 1).applyMatrix4(Rt);  // COLMAP z-forward
            origins.push(o);
            for (let r = 0; r < 3; r++) for (let k2 = 0; k2 < 3; k2++) {
              const P = (r === k2 ? 1 : 0) - d.getComponent(r) * d.getComponent(k2);
              A[r * 3 + k2] += P;
              b[r] += P * o.getComponent(k2);
            }
          }
          // gaussian elimination on 3x3
          const M = [A.slice(0, 3).concat(b[0]), A.slice(3, 6).concat(b[1]), A.slice(6, 9).concat(b[2])];
          for (let col = 0; col < 3; col++) {
            let piv = col;
            for (let r2 = col + 1; r2 < 3; r2++) if (Math.abs(M[r2][col]) > Math.abs(M[piv][col])) piv = r2;
            if (Math.abs(M[piv][col]) < 1e-9) throw new Error('rays diverge');
            [M[col], M[piv]] = [M[piv], M[col]];
            for (let r2 = 0; r2 < 3; r2++) {
              if (r2 === col) continue;
              const f2 = M[r2][col] / M[col][col];
              for (let k2 = col; k2 < 4; k2++) M[r2][k2] -= f2 * M[col][k2];
            }
          }
          const x = [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
          if (!x.every(Number.isFinite) || x.some((v) => Math.abs(v) > 1e4)) throw new Error('bad intersect');
          // Snap onto real geometry: when cameras slide along a corridor the
          // rays are nearly collinear and the least-squares point floats in
          // empty space. Re-center on the densest patch of solid splats
          // nearest that point, so the view always lands ON the subject.
          // Degeneracy guard shared by both snap branches: when the capture
          // was a corridor (all view dirs nearly parallel) the least-squares
          // point slides along the ray axis and can float far away from
          // anything filmed. If even the NEAREST solid splat sits a large
          // fraction of the capture's origin-spread away, the snap target is
          // an unrelated blob — reject the intersect and fall back to the
          // conservative geometry percentile fit below.
          let spread = 0;
          for (let i = 0; i < origins.length; i++)
            for (let j = i + 1; j < origins.length; j++)
              spread = Math.max(spread, origins[i].distanceTo(origins[j]));
          const floatLimit = Math.max(0.25 * spread, 0.05);
          if (vis.length >= 40) {
            const d2 = vis.map((k) => [
              (at(k, 0) - x[0]) ** 2 + (at(k, 1) - x[1]) ** 2 + (at(k, 2) - x[2]) ** 2, k]);
            d2.sort((a2, b2) => a2[0] - b2[0]);
            if (Math.sqrt(d2[0][0]) > floatLimit) throw new Error('intersect floats off geometry');
            const near = d2.slice(0, 60).map((e) => e[1]);
            const c2 = [0, 0, 0];
            for (const k of near) { c2[0] += at(k, 0); c2[1] += at(k, 1); c2[2] += at(k, 2); }
            c2[0] /= near.length; c2[1] /= near.length; c2[2] /= near.length;
            x[0] = c2[0]; x[1] = c2[1]; x[2] = c2[2];
            // Stand where the phone stood: capture distance keeps every splat
            // at the angular size it had in the video (no inside-the-cloud
            // bokeh), while the snapped center aims at the subject itself.
            const ds2 = origins.map((o) => Math.hypot(o.x - x[0], o.y - x[1], o.z - x[2])).sort((a2, b2) => a2 - b2);
            c = x;
            orbitDistOverride = Math.max(0.05, ds2[Math.floor(ds2.length / 2)]);
          } else {
            // Fewer than 40 solid samples to snap onto: still refuse a
            // floating intersect; without one, the metrics-based framing is
            // more honest than orbiting empty space.
            if (vis.length) {
              let nd = Infinity;
              for (const k of vis) {
                const dd = (at(k, 0) - x[0]) ** 2 + (at(k, 1) - x[1]) ** 2 + (at(k, 2) - x[2]) ** 2;
                if (dd < nd) nd = dd;
              }
              if (Math.sqrt(nd) > floatLimit) throw new Error('intersect floats off geometry');
            }
            const ds2 = origins.map((o) => Math.hypot(o.x - x[0], o.y - x[1], o.z - x[2])).sort((a2, b2) => a2 - b2);
            c = x;
            rad = Math.max(0.05, ds2[Math.floor(ds2.length / 2)] * 1.15); // sit at capture distance
          }
        }
      } catch { /* no/odd cameras.json → splat-based fit below */ }
      if (!c && vis.length) {
        const q = (ax, fq) => {
          const col = vis.map((k) => at(k, ax)).sort((a2, b2) => a2 - b2);
          return col[Math.min(col.length - 1, Math.floor(col.length * fq))];
        };
        c = [0, 0, 0];
        for (let ax = 0; ax < 3; ax++) {
          const lo = q(ax, 0.1), hi = q(ax, 0.9);
          c[ax] = (lo + hi) / 2;
          rad = Math.max(rad, (hi - lo) / 2);
        }
      }
      if (!c) throw new Error('nothing to frame');
      if (boxes.length) {
        const bc = [0, 0, 0];
        for (const b of boxes) { bc[0] += b.center[0]; bc[1] += b.center[1]; bc[2] += b.center[2]; }
        bc[0] /= boxes.length; bc[1] /= boxes.length; bc[2] /= boxes.length;
        let br = 0;
        for (const b of boxes) {
          const dd = Math.hypot(b.center[0] - bc[0], b.center[1] - bc[1], b.center[2] - bc[2]);
          br = Math.max(br, dd + Math.hypot(...b.half_extents));
        }
        const gap = Math.hypot(bc[0] - c[0], bc[1] - c[1], bc[2] - c[2]);
        if (gap + br > rad) {
          c[0] = (c[0] + bc[0]) / 2; c[1] = (c[1] + bc[1]) / 2; c[2] = (c[2] + bc[2]) / 2;
          rad = gap + br;
        }
      }
      const sDist = orbitDistOverride || Math.max(0.01, rad) * (isCloud ? 3.8 / Math.min(1, camera.aspect) : 1.7);
      const sC = new THREE.Vector3(c[0], c[1], c[2]);
      const sR = Math.max(0.01, rad);
      // While the mesh owns the screen (mesh boot/toggle), only RECORD the splat
      // framing — applying it here would yank the camera off the mesh fit when
      // the lazy splat load resolves after the mesh boot.
      splatFit.center = sC; splatFit.radius = sR; splatFit.dist = sDist;
      if (!meshMode && !meshIntent) {
        fit.center.copy(sC);
        fit.radius = orbitDistOverride ? orbitDistOverride / 2.0 : sR;   // labels/clamps scale with the standing distance
        orbit.dist = sDist;
        home.set(fit.center, fit.radius, orbit.dist);
        if (camOrigins && camOrigins.length) {
          // Look from the side the phone actually filmed from: that's where the
          // splats were fitted and where the subject reads as a subject.
          let mx = 0, my = 0, mz = 0;
          for (const o of camOrigins) {
            const vx = o.x - fit.center.x, vy = o.y - fit.center.y, vz = o.z - fit.center.z;
            const l = Math.max(1e-6, Math.hypot(vx, vy, vz));
            mx += vx / l; my += vy / l; mz += vz / l;
          }
          orbitFrom(mx, my, mz);
          home.theta = orbit.theta; home.phi = orbit.phi;
        }
        if (!camMode) applyCam();
      }
    } catch { /* keep the metrics-based framing */ }
    syncPx();
    setClean(clean);
    scheduleSort();
    buildBoxesOnce();
    // Hazy scan (moving subject → mostly fog splats): an orbit is just a fog
    // bank, so start from the capture view where splats compose the face.
    // Prefer the camera that stood FARTHEST from the subject — the widest,
    // least macro shot, where the mouth is actually recognizable.
    if (!camMode && solidFrac < 0.03 && !new URLSearchParams(location.search).has('cam') && !new URLSearchParams(location.search).has('orbit')) {
      chip('hazy scan — showing capture view (drag/wheel to orbit)');
      const pick = () => {
        let best = Math.floor(((window.__camFrames || []).length - 1) / 2);
        if (camOrigins && camOrigins.length) {
          let bd = -1;
          camOrigins.forEach((o, i) => {
            const d = (o.x - fit.center.x) ** 2 + (o.y - fit.center.y) ** 2 + (o.z - fit.center.z) ** 2;
            if (d > bd) { bd = d; best = i; }
          });
        }
        useCamFrame(best);
      };
      if (camOrigins && camOrigins.length) pick();
      else readCameras()
        .then((cj) => { window.__camFrames = cj.frames || []; pick(); }).catch(() => {});
    }
    })
    // A missing/failed model.ply is not an error when the scan has a mesh:
    // fall back to mesh mode silently (mesh-only jobs must render cleanly).
    .catch(async (e) => {

      splatFailed = true;
      meshKnown = await meshProbe;
      if (meshKnown && !meshMode) setMeshMode(true);
      else card('Could not open this scan', 'Try reopening the viewer or download the saved model.', file);
      console.error(e);
      buildBoxesOnce(); invalidate();
    });
}
function syncPx() { if (splatPts?.material.uniforms) splatPts.material.uniforms.uPx.value = pointPxScale(renderer, camera); }
// Back-to-front sort once the camera settles: the correct alpha composite is
// what turns a fog bank of transparent splats into something photo-like.
let sortT = 0;
function scheduleSort() {
  invalidate();
  if (meshMode || preview) return;          // splat sorting is pointless while the mesh shows
  clearTimeout(sortT);
  sortT = setTimeout(() => { if (!meshMode && splatPts?.material.uniforms) { sortSplats(splatPts, camera); invalidate(); } }, 150);
}

// ---------------------------------------------------------------- mesh mode (out/mesh.glb)
// TSDF triangle mesh, GLB with embedded png textures (no draco/morph), parsed
// by the vendored r162 GLTFLoader (vendor/GLTFLoader.js → ./three.module.js).
// Toggling flips visibility of the splat cloud vs the mesh group; both are
// loaded at most once and kept alive, so nothing leaks between modes and
// switching back is instant. Orbit/pan/zoom, ?cam=N, boxes and labels are
// shared with splat mode — the mesh only replaces the point cloud + fit.
let meshMode = false, meshIntent = false;
let meshGroup = null, meshPromise = null;
const meshFit = { center: null, radius: 0.06, dist: 0.1 };
function loadMesh() {
  if (meshPromise) return meshPromise;
  meshPromise = (async () => {
    notice.textContent = 'Opening mesh…';
    try {
      const { GLTFLoader } = await import(boot.static + 'vendor/GLTFLoader.js');

      const resp = await fetchTimeout(boot.base + 'out/mesh.glb', 25000);
      if (!resp.ok) throw new Error('HTTP ' + resp.status + ' for out/mesh.glb');
      const buf = await resp.arrayBuffer();

      // parse() on the bytes: a GLB has no external resources to resolve,
      // so no path handling and no loader.load() network dance.
      const gltf = await new Promise((res, rej) => new GLTFLoader().parse(buf, '', res, rej));

      gltf.scene.updateMatrixWorld(true);
      const shells = [];
      gltf.scene.traverse((o) => {
        if (!o.isMesh) return;
        // Unlit: the colours come from the video, so the room's light is already in them.
        // Both sides: inside-the-mouth scans show walls from behind too.
        const { map, color, vertexColors } = o.material;
        o.material.dispose();
        if (map) map.anisotropy = renderer.capabilities.getMaxAnisotropy();
        o.material = new THREE.MeshBasicMaterial({ map, color, vertexColors, side: surfaceOnly ? THREE.FrontSide : THREE.DoubleSide });
        if (surfaceOnly) shells.push(o);
      });
      // A face seen from inside looks like a second, inside-out face. Plain dark reads as "the back".
      for (const o of shells) o.add(new THREE.Mesh(o.geometry, new THREE.MeshBasicMaterial({ color: 0x2b2725, side: THREE.BackSide })));
      gltf.scene.visible = false;
      scene.add(gltf.scene);                  // the single merged group we toggle
      meshGroup = gltf.scene;
      return true;
    } catch (e) {
      console.error(e);
      notice.textContent = 'Could not open mesh.';
      if (surfaceOnly) card('Could not open this scan', 'Try reopening the viewer or download the saved model.', file);
      else if (!splatStarted) startSplatLoad();
      meshPromise = null;                     // allow a retry on the next toggle
      return false;
    } finally {
      if (notice.textContent === 'Opening mesh…') notice.textContent = ''; 
    }
  })();
  return meshPromise;
}
async function applyMeshFit() {
  // bbox from geometry with world matrices applied, then a 2..98 percentile
  // per axis (same flyaway immunity as the splat path's alpha-filtered fit).
  meshGroup.updateMatrixWorld(true);
  const v = new THREE.Vector3();
  const s = [];
  meshGroup.traverse((o) => {
    if (!o.isMesh) return;
    const pa = o.geometry.getAttribute('position');
    const stride = Math.max(1, Math.floor(pa.count / 65536));  // cap sampling on dense meshes
    for (let i = 0; i < pa.count; i += stride) {
      v.fromBufferAttribute(pa, i).applyMatrix4(o.matrixWorld);
      s.push(v.x, v.y, v.z);
    }
  });
  const n = (s.length / 3) | 0;
  if (n < 4) return;
  const lo = [0, 0, 0], hi = [0, 0, 0];
  for (let ax = 0; ax < 3; ax++) {
    const col = new Float64Array(n);
    for (let i = 0; i < n; i++) col[i] = s[i * 3 + ax];
    col.sort();
    lo[ax] = col[Math.floor(n * 0.02)];
    hi[ax] = col[Math.min(n - 1, Math.ceil(n * 0.98) - 1)];
  }
  let c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  let rad = Math.max(0.01, (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2);
  // Prefer the subject: least-squares intersection of the training view rays,
  // snapped onto nearby mesh vertices, viewed from the real capture distance
  // (same recipe as the splat path — frames the FACE, not head+background).
  let meshDist = rad * 1.7;
  let meshViewDir = null;   // mean direction subject→cameras (view from filmed side)
  let bestCamIdx = null;    // frame whose view is most on-axis with the fit center
  try {
    const cj = await readCameras();
    const frames = (cj.frames || []).filter((f) => f.qvec && f.tvec);
    if (frames.length >= 4) {
      const A = [0, 0, 0, 0, 0, 0, 0, 0, 0], b = [0, 0, 0];
      const origins = [], dirs = [];
      for (const f of frames) {
        const [w, x, y, z] = f.qvec;
        const R = new THREE.Matrix4().makeBasis(
          new THREE.Vector3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
          new THREE.Vector3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
          new THREE.Vector3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)));
        const Rt = R.clone().transpose();
        const o = new THREE.Vector3(...f.tvec).applyMatrix4(Rt).negate();
        const d = new THREE.Vector3(0, 0, 1).applyMatrix4(Rt);
        origins.push(o);
        dirs.push(d);
        for (let r = 0; r < 3; r++) for (let k2 = 0; k2 < 3; k2++) {
          const P = (r === k2 ? 1 : 0) - d.getComponent(r) * d.getComponent(k2);
          A[r * 3 + k2] += P;
          b[r] += P * o.getComponent(k2);
        }
      }
      const M = [A.slice(0, 3).concat(b[0]), A.slice(3, 6).concat(b[1]), A.slice(6, 9).concat(b[2])];
      for (let col = 0; col < 3; col++) {
        let piv = col;
        for (let r2 = col + 1; r2 < 3; r2++) if (Math.abs(M[r2][col]) > Math.abs(M[piv][col])) piv = r2;
        if (Math.abs(M[piv][col]) < 1e-9) throw new Error('rays diverge');
        [M[col], M[piv]] = [M[piv], M[col]];
        for (let r2 = 0; r2 < 3; r2++) {
          if (r2 === col) continue;
          const f2 = M[r2][col] / M[col][col];
          for (let k2 = col; k2 < 4; k2++) M[r2][k2] -= f2 * M[col][k2];
        }
      }
      const xi = [M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]];
      const cPerc = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
      // Frame the mesh like the CAPTURE: the subject lives where the cameras
      // pointed, at the distance they stood. Aiming at the mesh's own box
      // center frames empty space whenever shell fragments inflate the bbox.
      {
        const ls = [];
        let best = null, bestCos = -2;
        for (let i = 0; i < origins.length; i++) {
          const o = origins[i], d = dirs[i];
          const vx = cPerc[0] - o.x, vy = cPerc[1] - o.y, vz = cPerc[2] - o.z;
          const l = Math.hypot(vx, vy, vz);
          if (l < 1e-4) continue;
          ls.push(l);
          const cos = (vx * d.x + vy * d.y + vz * d.z) / l;
          if (cos > bestCos) { bestCos = cos; best = { o, d, l, idx: i }; }
        }
        if (best) {
          ls.sort((a, b2) => a - b2);
          const medL = ls[ls.length >> 1];
          bestCamIdx = best.idx;
          const d = best.d;
          c = [best.o.x + d.x * medL, best.o.y + d.y * medL, best.o.z + d.z * medL];
          meshViewDir = [-d.x, -d.y, -d.z];
          // no farther than it takes to fill the view, on a phone held upright too
          meshDist = Math.min(Math.max(medL * 1.15, rad * 1.2), camera.aspect < 1 ? rad * 3 / camera.aspect : rad * 2.5);
        } else {
          meshDist = rad * 2.5;
        }
      }
    }
  } catch { /* no cameras.json → percentile fit below */ }
  if (boxes.length) {                         // keep anomaly boxes in frame (as the splat fit does)
    const bc = [0, 0, 0];
    for (const bx of boxes) { bc[0] += bx.center[0]; bc[1] += bx.center[1]; bc[2] += bx.center[2]; }
    bc[0] /= boxes.length; bc[1] /= boxes.length; bc[2] /= boxes.length;
    let br = 0;
    for (const bx of boxes) {
      const dd = Math.hypot(bx.center[0] - bc[0], bx.center[1] - bc[1], bx.center[2] - bc[2]);
      br = Math.max(br, dd + Math.hypot(...bx.half_extents));
    }
    const gap = Math.hypot(bc[0] - c[0], bc[1] - c[1], bc[2] - c[2]);
    if (gap + br > rad) {
      c = [(c[0] + bc[0]) / 2, (c[1] + bc[1]) / 2, (c[2] + bc[2]) / 2];
      rad = gap + br;
    }
  }
  fit.center.set(c[0], c[1], c[2]);
  fit.radius = rad;
  orbit.dist = meshDist;
  meshFit.center = fit.center.clone(); meshFit.radius = fit.radius; meshFit.dist = orbit.dist;
  home.set(fit.center, fit.radius, orbit.dist);
  if (meshViewDir) {   // view from the filmed side (same as splat path)
    orbitFrom(...meshViewDir);
    home.theta = orbit.theta; home.phi = orbit.phi;
  }
  if (!camMode) applyCam();
  buildBoxesOnce(); invalidate();
}
function applySavedFit(f) {
  if (!f.center) return;
  fit.center.copy(f.center); fit.radius = f.radius; orbit.dist = f.dist;
  home.set(f.center, f.radius, f.dist);
  if (!camMode) applyCam();
}
async function setMeshMode(on) {
  meshIntent = on;
  if (on) {
    if (!(await loadMesh())) { meshIntent = false; return; }
    if (!meshIntent) return;   // user already toggled away while the GLB downloaded
    meshMode = true;
    if (splatPts) splatPts.visible = false;
    meshGroup.visible = true;
    if (meshFit.center) applySavedFit(meshFit); else await applyMeshFit();
  } else {
    if (splatFailed) { chip('the splat model failed for this scan — staying in mesh mode'); meshIntent = true; return; }
    meshMode = false;
    if (meshGroup) meshGroup.visible = false;
    if (splatPts) splatPts.visible = true; else startSplatLoad();  // lazy first load when mesh won boot
    applySavedFit(splatFit);
    scheduleSort();
  }
  paintViewBtn(); invalidate();
}

// ?cam=N puts the camera at training view N (COLMAP w2c → c2w)
let camMode = false;
function useCamFrame(idx) {
  return readCameras().then((cj) => {
    const f = (cj.frames || [])[idx]; if (!f) { camMode=false; invalidate(); return; }
    const [w, x, y, z] = f.qvec;
    const R = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
      new THREE.Vector3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
      new THREE.Vector3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)));
    const Rt = R.clone().transpose();   // c2w rotation
    const t = new THREE.Vector3(...f.tvec);
    const pos = t.applyMatrix4(Rt).negate();  // -Rᵀ·t  (COLMAP w2c → camera center)
    camera.position.copy(pos);
    camera.quaternion.setFromRotationMatrix(Rt).multiply(new THREE.Quaternion(1, 0, 0, 0)); // flip y/z: COLMAP (y-down,z-fwd) → three (y-up,z-back)
    camera.fov = 2 * Math.atan(f.height / (2 * f.fy)) * 180 / Math.PI;
    camera.aspect = cv.clientWidth / Math.max(1, cv.clientHeight);
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    camMode = true;
    // From the real capture view the splats compose the way the trainer saw
    // them: render faithfully (no gain), any boost just inflates the haze.
    if (splatPts?.material.uniforms) {
      splatPts.material.uniforms.uGain.value = 1;
      splatPts.material.uniforms.uRadK.value = 1;
    }
    scheduleSort();
  });
}
if (new URLSearchParams(location.search).has('cam')) {
  camMode = true;
  useCamFrame(+(new URLSearchParams(location.search).get('cam') || 0));
}

// ---------------------------------------------------------------- boxes
const boxGroup = new THREE.Group();
scene.add(boxGroup);
const labels = [], fills = [];
let boxesBuilt = false;
// splat-loaded, mesh-fallback and splat-failed paths all call this; boxes +
// labels are created exactly once, sized to whichever fit landed first
function buildBoxesOnce() { if (boxesBuilt) return; boxesBuilt = true; buildBoxes(); }
function buildBoxes() {          // called after framing so labels get sized right
  for (const b of boxes) {
    const color = new THREE.Color(colorFor(b.class));
    const center = new THREE.Vector3(...b.center), mark = marks[b.id];
    const glow = btns.glow?.getAttribute('aria-pressed') === 'true';
    const { mesh, edge, fill } = mark ? paintedArea(mark, color, glow) : flatOutline(b, color, glow);
    boxGroup.add(mesh); fills.push(fill);

    const label = makeLabel(b);      // stands on the top edge of the area
    const mid = edge.reduce((m, p) => m.add(p), new THREE.Vector3()).multiplyScalar(1 / edge.length);
    const top = edge.reduce((m, p) => {          // the highest point, not far off the middle
      const d = p.clone().sub(mid), h = d.dot(worldUp);
      const score = h - 1.5 * Math.sqrt(Math.max(0, d.lengthSq() - h * h));
      return score > m.score ? { score, p } : m;
    }, { score: -Infinity }).p;
    label.center.set(0.5, 0);
    label.position.copy(top).addScaledVector(worldUp, fit.radius * 0.02);
    scene.add(label);
    if (mark) {                    // fade the label once the finding faces away from the viewer
      const out = new THREE.Vector3(...mark.facing), ray = new THREE.Vector3();
      mesh.onBeforeRender = () => {
        const facing = ray.copy(camera.position).sub(center).normalize().dot(out);
        label.material.opacity = Math.min(1, Math.max(0, (facing + 0.05) / 0.2));
      };
    }
    label.visible = btns.labels?.getAttribute('aria-pressed') === 'true';
    labels.push(label);
    makeLegend(b, center);
  }
}
// The finding drawn on the model itself: the triangles it covers once more, coloured along the
// edge of the area. Being the surface, it can't slide over the teeth when the model turns.
function paintedArea(mark, color, glow) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(mark.points.flat(), 3));
  geo.setAttribute('dist', new THREE.Float32BufferAttribute(mark.dist, 1));
  geo.setIndex(mark.faces.flat());
  const mat = new THREE.ShaderMaterial({
    uniforms: { uColor: { value: color }, uWidth: { value: mark.width }, uFill: { value: glow ? 0.3 : 0 } },
    vertexShader: `attribute float dist; varying float vDist;
      void main() { vDist = dist; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform vec3 uColor; uniform float uWidth, uFill; varying float vDist;
      void main() {
        float px = max(fwidth(vDist), 1e-6);
        float line = 1.0 - smoothstep(-0.5, 0.5, (abs(vDist) - max(uWidth * 0.5, px)) / px);
        float a = max(line, uFill * smoothstep(-px, px, vDist));
        if (a < 0.01) discard;
        gl_FragColor = vec4(uColor, a);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 5;
  const near = mark.points.filter((_, i) => Math.abs(mark.dist[i]) < mark.width * 2);
  return { mesh, edge: (near.length ? near : mark.points).map((p) => new THREE.Vector3(...p)),
    fill: (on) => { mat.uniforms.uFill.value = on ? 0.3 : 0; } };
}
// Scans from before that only have a solid box: its flat middle section, drawn on top
function flatOutline(b, color, glow) {
  const q = new THREE.Quaternion(b.quat[1], b.quat[2], b.quat[3], b.quat[0]);   // stored wxyz
  const [hx, hy] = b.half_extents, c = new THREE.Vector3(...b.center);
  const at = (x, y) => new THREE.Vector3(x * hx, y * hy, 0).applyQuaternion(q).add(c);
  const corners = [at(-1, -1), at(1, -1), at(1, 1), at(-1, 1)];
  const edge = corners.flatMap((p, i) => Array.from({ length: 12 }, (_, k) => p.clone().lerp(corners[(i + 1) % 4], k / 12)));
  const mesh = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3(edge, true), 96, fit.radius * 0.004, 8, true),
    new THREE.MeshBasicMaterial({ color, depthTest: false }));
  mesh.renderOrder = 6;
  const sheet = new THREE.BufferGeometry().setFromPoints(corners); sheet.setIndex([0, 1, 2, 0, 2, 3]);
  const area = new THREE.Mesh(sheet, new THREE.MeshBasicMaterial({
    color, transparent: true, opacity: 0.28, depthTest: false, depthWrite: false, side: THREE.DoubleSide }));
  area.visible = glow; mesh.add(area);
  return { mesh, edge, fill: (on) => { area.visible = on; } };
}
function makeLabel(b) {
  const text = b.display_name;
  const cnv = document.createElement('canvas');
  const ctx = cnv.getContext('2d');
  const dpr = 2, fs = 15 * dpr;
  ctx.font = `600 ${fs}px system-ui`;
  const w = Math.ceil(ctx.measureText(text).width) + fs;
  cnv.width = w; cnv.height = fs + fs * 0.8;
  ctx.font = `600 ${fs}px system-ui`;
  ctx.fillStyle = 'rgba(10,14,19,.78)';
  const r = cnv.height / 2;
  roundRect(ctx, 0, 0, cnv.width, cnv.height, r); ctx.fill();
  ctx.fillStyle = colorFor(b.class); ctx.textBaseline = 'middle';
  ctx.fillText(text, fs / 2, cnv.height / 2 + 1);
  const tex = new THREE.CanvasTexture(cnv);
  tex.colorSpace = THREE.SRGBColorSpace;
  const spr = new THREE.Sprite(new THREE.SpriteMaterial({
    map: tex, depthTest: false, transparent: true }));
  const k = fit.radius * 0.085;
  spr.scale.set(k * (cnv.width / cnv.height), k, 1);
  spr.renderOrder = 10;
  return spr;
}
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function makeLegend(b, center) {
  const el = document.createElement('button');
  el.className = 'leg';
  const dot = document.createElement('span'); dot.className = 'dot'; dot.style.background = colorFor(b.class);
  el.append(dot, `${b.display_name} · ${b.n_views} views` + (b.metric ? ` · ${sizeUnit(2 * Math.max(...b.half_extents))} across` : ''));
  $('#annotations').hidden = false;
  el.onclick = () => {                       // focus: frame this box
    exitCamToOrbit(); showDetails(false); options.focus();
    fit.center.copy(center);
    orbit.dist = Math.max(Math.hypot(...b.half_extents) * 6, 0.02);
    orbit.autorot = false;
    syncButtons(); scheduleSort();
  };
  legendEl.appendChild(el);
}

// ---------------------------------------------------------------- input
const cv = renderer.domElement;
const pointers = new Map();
const separation = (a,b) => Math.hypot(a.x-b.x,a.y-b.y);
const right = new THREE.Vector3(), up = new THREE.Vector3();
function pan(dx,dy) {
  const k = 2 * orbit.dist * Math.tan(camera.fov * Math.PI/360) / Math.max(1, cv.clientHeight);
  fit.center.addScaledVector(right.setFromMatrixColumn(camera.matrixWorld,0), -dx*k);
  fit.center.addScaledVector(up.setFromMatrixColumn(camera.matrixWorld,1), dy*k);
}
function rotate(dx,dy) {
  orbit.theta -= dx*.0075; orbit.phi = Math.min(Math.PI-.05,Math.max(.05,orbit.phi-dy*.006));
}
function zoom(factor) {
  exitCamToOrbit(); syncButtons(); orbit.dist = clampDist(orbit.dist * factor); scheduleSort();
}
function exitCamToOrbit() {        // first drag/zoom hands control back to orbit
  if (!camMode) return;
  const v = camera.position.clone().sub(fit.center);
  const d = Math.max(1e-4, v.length());
  orbit.dist = d;
  orbitFrom(v.x, v.y, v.z);
  camMode = false; camera.fov=50; camera.updateProjectionMatrix(); syncPx();
  scheduleSort();
}
cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('pointerdown', e => {
  cv.setPointerCapture(e.pointerId); exitCamToOrbit(); syncButtons(); showDetails(false);
  pointers.set(e.pointerId,{x:e.clientX,y:e.clientY,pan:e.button===2 || e.shiftKey});
});
cv.addEventListener('pointermove', e => {
  const prev = pointers.get(e.pointerId); if (!prev) return;
  const next = {x:e.clientX,y:e.clientY,pan:prev.pan}, dx=next.x-prev.x, dy=next.y-prev.y;
  pointers.set(e.pointerId,next);
  if (pointers.size===2) {
    const other = [...pointers.entries()].find(([id]) => id!==e.pointerId)[1];
    orbit.dist=clampDist(orbit.dist*Math.max(1,separation(prev,other))/Math.max(1,separation(next,other)));
    pan(dx/2,dy/2);
  } else if (pointers.size===1) {
    if (prev.pan) pan(dx,dy); else rotate(dx,dy);
  }
  scheduleSort();
});
for (const event of ['pointerup','pointercancel','lostpointercapture']) cv.addEventListener(event,e => pointers.delete(e.pointerId));
cv.addEventListener('wheel',e => { e.preventDefault(); zoom(Math.exp(Math.max(-2,Math.min(2,e.deltaY*.0012)))); },{passive:false});
cv.addEventListener('keydown', e => {
  const arrows={ArrowLeft:[-12,0],ArrowRight:[12,0],ArrowUp:[0,-12],ArrowDown:[0,12]};
  if (arrows[e.key]) {exitCamToOrbit(); syncButtons(); rotate(...arrows[e.key]); scheduleSort();}
  else if (['+','=','-'].includes(e.key)) zoom(e.key==='-' ? 1.22 : 1/1.22);
  else return;
  e.preventDefault();
});
$('#zin').onclick = () => zoom(1/1.22); $('#zout').onclick = () => zoom(1.22);
function clampDist(d) { return Math.min(Math.max(d, fit.radius * 0.3), Math.min(fit.radius * 30, 5000)); }

// ---------------------------------------------------------------- controls bar
const btns = {};
function toggleBtn(key, label, on, onClick) {
  const b = document.createElement('button');
  b.className = 'chip'; b.textContent = label; b.setAttribute('aria-pressed', String(on));
  b.onclick = () => { const v = !(b.getAttribute('aria-pressed') === 'true');
    b.setAttribute('aria-pressed', String(v)); onClick(v); invalidate(); };
  controlsEl.appendChild(b); btns[key] = b;
  return b;
}
if (boxes.length) {
  toggleBtn('labels','Labels',true,v => labels.forEach(l => l.visible = v));
  toggleBtn('glow','Highlight',false,v => fills.forEach(f => f(v)));
}
const auto = toggleBtn('spin','Auto-orbit',false,v => {exitCamToOrbit(); orbit.autorot=v; if (!v) scheduleSort();});
// clean mode: cull the near-transparent haze splats. Off by default (on a
// bad scan the solid subset can be most of the subject). ?clean=1 starts on.
let clean = new URLSearchParams(location.search).has('clean');
function setClean(on) {
  const u = splatPts && splatPts.material.uniforms;
  if (!u) return;
  u.uMinA.value = on ? 0.12 : 0.02;
  // Proper anisotropic Gaussian shading: faithful gain unless cleaning.
  u.uGain.value = on ? 1.4 : 1.0;
  u.uRadK.value = 1.0;
}
const bHaze = document.createElement('button');
bHaze.className = 'chip';
const paintHaze = () => { bHaze.textContent = 'Reduce haze';
  bHaze.setAttribute('aria-pressed', String(clean)); };
bHaze.onclick = () => { clean = !clean; setClean(clean); paintHaze(); invalidate(); };
if (!preview && !surfaceOnly) { controlsEl.appendChild(bHaze); paintHaze(); }
const bReset = $('#reset');
bReset.onclick = () => {
  exitCamToOrbit(); syncButtons(); showDetails(false);
  if (home.center) { fit.center.copy(home.center); fit.radius = home.radius; Object.assign(orbit, { theta: home.theta, phi: home.phi, dist: home.dist }); scheduleSort(); return; }
  fit.center.copy(metrics.bbox_center ? new THREE.Vector3(...metrics.bbox_center) : new THREE.Vector3());
  if (metrics.bbox_radius) fit.radius = Math.max(metrics.bbox_radius, 1e-3);
  Object.assign(orbit, { theta: 0.6, phi: 1.25, dist: fit.radius * 3.1 });
  scheduleSort();
};

function syncButtons() { orbit.autorot = false; auto.setAttribute('aria-pressed', 'false'); }
if (!preview && !boxes.length) chip('No 3D annotations on this scan.');

// ---------------------------------------------------------------- boot: choose the mode
// The cleaned surface mesh is the default; scans without out/mesh.glb show their splats.
// ?mode=splat starts on the splats, and the view chip switches between the two.
let viewBtn = null;
function paintViewBtn() {
  if (!viewBtn) return;
  viewBtn.textContent = 'Mesh view';
  viewBtn.setAttribute('aria-pressed', String(meshMode));
}
function addViewBtn() {
  if (viewBtn) return;
  downloadLink('mesh.glb', 'Surface mesh (.glb)');
  if (surfaceOnly) return;   // nothing to switch to
  viewBtn = document.createElement('button');
  viewBtn.className = 'chip';
  viewBtn.onclick = () => setMeshMode(!meshIntent);
  controlsEl.appendChild(viewBtn);
  paintViewBtn();
}
resize();
new ResizeObserver(resize).observe(cv.parentElement);
document.addEventListener('visibilitychange',invalidate);
if (wantMesh && !preview) {
  // The (bounded) HEAD is on the critical path.
  meshKnown = await meshProbe;
  if (meshKnown) { addViewBtn(); setMeshMode(true); }
  else if (surfaceOnly) card('Could not open this scan', 'The model file is missing or could not be reached.', file);
  else chip('No surface mesh in this scan. Showing the splats.');
} else {
  // Splat view: never queue the model.ply download behind the mesh
  // HEAD round-trip — the splat fetch starts now and the Mesh button simply
  // appears when the probe lands.
  meshProbe.then((ok) => { meshKnown = ok; if (ok) addViewBtn(); });
}
if (!meshIntent && !surfaceOnly) startSplatLoad();

// Render only after changes (or while auto-orbit is explicitly enabled).
function resize() {
  const w = Math.max(1, cv.clientWidth), h = Math.max(1, cv.clientHeight);
  renderer.setSize(w,h,false); camera.aspect=w/h; camera.updateProjectionMatrix(); syncPx(); invalidate();
}
function invalidate() {
  if (!raf && !document.hidden) raf=requestAnimationFrame(draw);
}
function draw(now) {
  raf=0;
  if (contextLost) return;
  if (orbit.autorot && !camMode) orbit.theta += Math.min(.05,(now-lastFrame)/1000)*.35;
  lastFrame=now;
  if (!camMode) applyCam();
  renderer.render(scene,camera);
  if (orbit.autorot && !camMode) invalidate();
}
