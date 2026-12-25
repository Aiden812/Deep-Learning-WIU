# recon3d — 3D anomaly boxes in a gaussian splat of the mouth

Turns a mouth video (or an iPhone ARKit recording) into an interactive 3D view. New
uploads default to a **point cloud preview** from registered geometry; a **detailed**
build keeps the trained Gaussian model and approximate screening overlays. Runs next to
the existing screening servers; nothing changes unless you turn it on.

The app asks before building. Preview runs extract → poses → publish, skipping detection,
dense geometry, training, meshing and finding placement. It caps processing at 36 views,
768 px and 100,000 points (or lower configured limits). This removes the expensive fitting
stages, but video camera registration can still take time or fail. Preview is not a surface
mesh or a screening result. ARKit preview requires actual depth; it never publishes random
training-initializer points as captured geometry. Existing jobs without a mode stay detailed.

## Run it

```powershell
# one-time env (py 3.10 for the prebuilt gsplat wheel):
py -3.10 -m venv recon3d\.venv
recon3d\.venv\Scripts\pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
recon3d\.venv\Scripts\pip install --index-url https://docs.gsplat.studio/whl --no-deps gsplat==1.5.3+pt24cu124 packaging
recon3d\.venv\Scripts\pip install pycolmap plyfile tqdm pillow opencv-python scikit-learn scipy jaxtyping rich ninja
recon3d\.venv\Scripts\python -m recon3d.tools.get_brush    # fallback trainer binary
recon3d\.venv\Scripts\python -m recon3d.tools.get_spirula  # preferred fallback trainer binary

torch must be a **cu128** build (RTX 50-series sm_120 kernels). The prebuilt gsplat wheel
tops out at torch-2.4/CUDA-12.4, so on Blackwell its kernels can't load — that's fine:
`stage_train` probes gsplat and **auto-falls back** to the preferred binary trainer,
**Spirula Studio** (Vulkan, MCMC densification, distraction-robust — best on the moving
mouth scene), then to Brush. Keep gsplat anyway — it's the fastest trainer on
GTX/RTX-20/30/40 GPUs. Building gsplat from source would need Visual Studio + CUDA
toolkit (nvcc), which this setup deliberately avoids. All trainers run locally; no APIs.

# then just set one variable before starting either server as usual:
$env:RECON = 1
.\run.ps1 web        # or: python "prototype\Daniel Expo\server.py"
```

`/api/meta` then carries `recon: true`, and the app shows a **3D check** card after any
flagged video result. Without `RECON=1` (or `RECON=0`) the apps behave exactly as before.

Jobs also run headless: `python -m recon3d.tools.run_job <video.mp4> [--arkit <rec.zip>]`
(default preview; add `--mode detailed` for a trained model). `POST /api/recon` accepts
`mode=preview|detailed`; legacy `fast` remains detailed with 15,000 iterations.
Outputs stay under `data/recon/<job>/`: preview uses `out/points.ply`, detailed uses
`out/model.ply`; both publish `out/result.json`, metrics and stage logs. The viewer is
`http://<pc>:8713/recon-assets/<job>/viewer`. It opens on the cleaned surface mesh; add `?mode=splat` for the splats.

Optional VGGT (feed-forward cameras/point-maps for clips too blurry for COLMAP — still
experimental here): `git clone --depth 1 https://github.com/facebookresearch/vggt recon3d/vendor/vggt`
then `recon3d\.venv\Scripts\python -m recon3d.tools.vggt_smoke.py "data/recon/<job>/frames/*.jpg"`.

## How to capture (this decides everything)

The wet inside of a mouth is the worst possible subject for 3D reconstruction — moving
highlights and glossy teeth have no texture to track. The two paths:

- **iPhone Pro with LiDAR, dev build** (best): the app offers *Record a 3D scan*. Poses come
  from ARKit and the metric scale from the depth sensor, so matching failures don't kill the
  job. Hold ~15–20 cm from the teeth, move in a slow short arc for 30–45 s, keep the
  teeth filling half the frame, blot the teeth with a tissue first, use a second light source.
- **Any phone, plain video**: slow, short overlapping arcs around the mouth, one steady light, lock
  exposure/focus (AE/AF lock) before recording, don't walk around the person — move the phone
  around the head. 20–40 s is plenty; the sharpest ~200 frames are picked automatically.
  Expect the model to fail on a fair share of clips — the card then says why and the 2D
  result stands. That failure rate is the real research question this prototype measures.
  Validated with a real hand-held 480p WhatsApp clip: all 101 frames registered at 0.90 px
  mean reproj, but the model is a hazy smear — the phone slid along one axis AND the mouth
  moved (talking selfie), violating the static-scene assumption twice. The viewer frames on
  the least-squares intersection of the training view rays (the subject), so even bad scans
  present centered. Braced, still, well-lit captures are the fix; the LiDAR path above is
  the answer for metric scale.

## Pipeline (one subprocess per stage, logs under `data/recon/<job>/logs/`)

| stage | what it does |
| --- | --- |
| `stage_extract` | sharpest ~200 frames (Laplacian blur filter), or ARKit frames + depth |
| `stage_detect`  | the existing YOLO detector, per frame, in the server env |
| `stage_poses`   | **path L**: ARKit poses + LiDAR-scale point cloud (metric mm). **path V**: pycolmap SfM (arbitrary scale). Gate: ≥60% of frames registered |
| `stage_geometry`| soft (default on, spirula only): MoGe-2 per-frame depth + surface normals into the dataset (`--depth`, 1024 px) — trains the mesh-quality model and feeds TSDF fusion. `RECON_GEOMETRY=0` disables |
| `stage_train`   | 3DGS trainer: gsplat when its wheel loads (depth loss on path L), otherwise **Spirula Studio** (preferred, `recon3d/bin/spirula/`), otherwise Brush (`recon3d/bin/brush/`); force with `RECON_TRAINER=spirula|brush|gsplat`. The spirula path trains the `meshing` preset with `--primitive 2dgs`, depth/normal supervision, distortion regularisers, haze suppression flags, and segment-masks when `masks/` exists |
| `stage_mesh`    | soft (default on, spirula runs only): `spirula mesh --method tsdf` fuses the per-camera depths into a surface mesh → `out/mesh.ply` + `out/mesh.glb` (textured), floater culling + unseen culling; then `tools/filter_ply_by_mesh.py` keeps only splats within ~3 mean radii of the mesh (back-up saved as `model_presurf.ply`). `RECON_MESH=0` disables |
| `stage_lift`    | IoU-tracks 2D boxes across frames → per-track 3D points — **ray-cast onto the TSDF mesh** when present (`recon3d/mesh_ray.py`, exact surface hits) else rendered/ARKit depth → PCA oriented boxes, capped at plausible tooth size, ranked by confidence × views × viewing angles; stamps an `anomaly` property onto the splat |
| `stage_mask`    | optional (`RECON_MASK=1`): BiRefNet-lite subject masks per frame (`brush_data/masks/`) — helps when the background matters; for extreme close-ups the subject fills the frame so masks change little |

The viewer uses SmileCheck's Outfit typography, warm surfaces and large touch controls.
Drag to orbit, pinch/scroll to zoom; keyboard arrows and +/− work too. **Scan details**
contains optional viewing controls, findings and downloads. For detailed builds with a
mesh, the surface toggle (or `?mode=mesh`) switches to `mesh.glb`. Preview never shows
screening markers or a nonexistent surface toggle. The canvas renders on demand instead
of continuously repainting while idle.

Env knobs (defaults in `recon3d/config.py`): `RECON_PY`, `RECON_MAX_VIEWS=200`,
`RECON_ITERS=30000`, `RECON_REG_MIN=0.6`, `RECON_TRAINER`, `RECON_SPIRULA` / `RECON_BRUSH`
(path to the trainer binary), `RECON_SPIRULA_PRESET=meshing`, `RECON_SPIRULA_PRIMITIVE=2dgs`,
`RECON_GEOMETRY=1`, `RECON_MESH=1`, `RECON_MASK=0`, `RECON_SURF_TOL_SCALE=3.0`,
`RECON_MOUTH_PAD=1` (how much of the face around the mouth is kept; larger keeps more), `RECON_MOUTH_ONLY=1` (0 keeps everything),
`RECON_TIMEOUT=18000` (a 30k-iteration meshing train takes ~60–90 min),
`RECON_BOX_MAX_MM=15`, `RECON_PORT=8714` (standalone service).
Spirula stores downloaded models + license state under `%LOCALAPPDATA%\spirula-studio`;
`config.spirula_env()` redirects `APPDATA`/`LOCALAPPDATA` to `recon3d\.appdata\` for every
spawn (the models dir must be writable; BiRefNet weights + gui.conf live there once accepted).

Tests: `python tests/test_recon_unit.py` (CPU: pose maths, unprojection, IoU, OBB, tracking,
and extract→poses→preview / lift on a synthetic ARKit job). Also run
`python tests/test_recon_preview.py` for mode planning, measured-point publishing,
invalid geometry rejection and legacy detailed-job compatibility. Synthetic fixtures do
not establish real dental scan quality or device-to-device latency.

## iOS recorder (`modules/mouth-lidar`)

Expo module; needs a development build (see its README). Frames are saved **upright** with
matching intrinsics and poses rotated by the same transform — see the long comment at the top
of `MouthLidarModule.swift` before touching that code.
