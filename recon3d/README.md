# recon3d — a 3D model of the mouth from a phone video, with findings placed on it

Turns a mouth video (or an iPhone ARKit recording) into an interactive 3D view. New
uploads default to a **point cloud preview** from registered geometry; a **detailed**
build makes one clean, textured surface with approximate screening overlays. Runs next to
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
recon3d\.venv\Scripts\pip install "numpy<2" open3d scikit-image trimesh xatlas mediapipe safetensors omegaconf addict einops
recon3d\.venv\Scripts\python recon3d\tools\get_da3.py      # surface pipeline: depth model (5.4 GB) + person segmenter

# only for the older splat pipeline (RECON_SURFACE=0, or no depth model installed):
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
(default preview; add `--mode fast` or `--mode detailed` for a full model). `POST /api/recon` accepts
`mode=preview|fast|detailed`. Without the surface pipeline, `fast` is the splat pipeline with 15,000 iterations.
Outputs stay under `data/recon/<job>/`: preview uses `out/points.ply`, detailed uses
`out/mesh.glb` (`out/model.ply` with the splat pipeline); both publish `out/result.json`, metrics and stage logs. The viewer is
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

## The surface pipeline (default)

extract → detect → poses → surface → lift, about 2 to 5 minutes on an RTX 5070 Ti. This is the
**detailed** build; see below for the fast one.

1. **Only the person counts.** `tools/subject_mask.py` outlines the head in every frame. The
   head moves against the room, so background points bend the camera path, and background
   depth turns into debris.
2. **One camera for the whole clip.** `stage_poses` solves a single focal length and radial
   term. COLMAP's default gives every frame its own focal length, and those drifted by up to
   19% within a clip, which was the main cause of the shattered flat models.
3. **Depth that agrees between views.** `depth_model.py` runs Depth Anything 3 on ~36 sharp
   views together, conditioned on the solved cameras. Each depth map is then scaled to the
   triangulated points (or to LiDAR depth); in test clips the views then differed by 1% or less.
4. **One surface.** `surface.py` fuses the depth maps (TSDF), weighted by confidence, viewing
   angle and agreement with neighbouring views. It closes gaps no camera saw, irons out folds
   and trims the edge to a smooth outline.
5. **Texture from the photos.** Colour is averaged over all frames, fine detail comes from the
   three best frames per point, so there are no exposure seams and no double teeth.

What it can't do: closed gaps (behind the last teeth, deep in the throat) are a smooth guess,
not a measurement. A tongue or jaw that moves during the clip is averaged. Scale is arbitrary
without LiDAR.

The GIANT and LARGE depth weights are **CC BY-NC 4.0**: fine for coursework, not for a
commercial product. `RECON_DA3_MODEL=DA3-BASE` is Apache-2.0 with less detail.

Knobs: `RECON_SURFACE=1`, `RECON_DA3_MODEL`, `RECON_DEPTH_VIEWS=36`, `RECON_DEPTH_SIDE=728`,
`RECON_SURFACE_RES=640`, `RECON_SURFACE_FACES=80000`, `RECON_TEXTURE=4096`. 36 views need about
10 GB of graphics memory; with less it retries with fewer views.

## The fast build

The same steps in 38 to 53 seconds on an RTX 5070 Ti and Ryzen 7 9700X, with other programs running. The app has a
Fast / Detailed switch and starts on Fast. What makes it quicker:

- One process (`stage_fast.py`) does everything but the detector, which runs next to it. The depth
  model loads while the cameras are being solved.
- 40 frames instead of up to 200, matched on the GPU.
- `quick.py` does the slow surface maths (agreement, fusion, smoothing) on the GPU.
  `tests/test_recon_fast.py` holds it to the same results as `surface.py`.
- Depth maps of 700 px instead of 728, a 420 grid instead of 640, 60,000 triangles instead of 80,000.
- `warm_up.py`: the graphics driver converts PyTorch's kernels for the card on first use, about 20 s
  per build, and stores only part of the result each time. The server therefore does this once by
  itself while it has nothing to build, after the first start and after a driver or PyTorch update.
  It takes a few minutes and steps aside for real jobs; builds before it is done take about 60 to
  70 s. The result is in `recon3d/.appdata/cuda-cache` (not in git). `RECON_WARM_UP=0` turns it off.

`POST /api/recon/<job>/method {"method": "fast"|"detailed"}` switches a finished view. The other
build is kept in `<job>/kept/`, so each is made only once. Knobs: `RECON_FAST_VIEWS=40`,
`RECON_FAST_DEPTH_SIDE=700`, `RECON_FAST_SURFACE_RES=420`, `RECON_FAST_FACES=60000`.

## Stages (one subprocess per stage, logs under `data/recon/<job>/logs/`)

| stage | what it does |
| --- | --- |
| `stage_extract` | sharpest ~200 frames (Laplacian blur filter), or ARKit frames + depth |
| `stage_detect`  | the existing YOLO detector, per frame, in the server env |
| `stage_poses`   | **path L**: ARKit poses + LiDAR-scale point cloud (metric mm). **path V**: pycolmap SfM (arbitrary scale). Gate: ≥60% of frames registered |
| `stage_surface` | surface pipeline: depth, fusion, clean-up and texture → `out/mesh.glb`, `out/mesh.ply`. Replaces the mask, geometry, train and mesh stages below |
| `stage_geometry`| soft (default on, spirula only): MoGe-2 per-frame depth + surface normals into the dataset (`--depth`, 1024 px) — trains the mesh-quality model and feeds TSDF fusion. `RECON_GEOMETRY=0` disables |
| `stage_train`   | 3DGS trainer: gsplat when its wheel loads (depth loss on path L), otherwise **Spirula Studio** (preferred, `recon3d/bin/spirula/`), otherwise Brush (`recon3d/bin/brush/`); force with `RECON_TRAINER=spirula|brush|gsplat`. The spirula path trains the `meshing` preset with `--primitive 2dgs`, depth/normal supervision, distortion regularisers, haze suppression flags, and segment-masks when `masks/` exists |
| `stage_mesh`    | soft (default on, spirula runs only): `spirula mesh --method tsdf` fuses the per-camera depths into a surface mesh → `out/mesh.ply` + `out/mesh.glb` (textured), floater culling + unseen culling; then `tools/filter_ply_by_mesh.py` keeps only splats within ~3 mean radii of the mesh (back-up saved as `model_presurf.ply`). `RECON_MESH=0` disables |
| `stage_lift`    | IoU-tracks 2D boxes across frames → per-track 3D points — **ray-cast onto the TSDF mesh** when present (`recon3d/mesh_ray.py`, exact surface hits) else rendered/ARKit depth → PCA oriented boxes, capped at plausible tooth size, ranked by confidence × views × viewing angles; stamps an `anomaly` property onto the splat. With a mesh, every frame that saw a finding also votes on which surface points were in its box; that area goes to `out/marks.json` and the viewer paints it onto the model |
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

Tests: `tests/test_recon_fast.py` (run it with both `python` and `recon3d\.venv\Scripts\python`: the
switch, failures, and the GPU maths against the original). `recon3d\.venv\Scripts\python tests/test_recon_surface.py` (fusion, hole closing, edge
cut and texture on a synthetic ball, CPU). `python tests/test_recon_unit.py` (CPU: pose maths, unprojection, IoU, OBB, tracking,
and extract→poses→preview / lift on a synthetic ARKit job). Also run
`python tests/test_recon_preview.py` for mode planning, measured-point publishing,
invalid geometry rejection and legacy detailed-job compatibility. Synthetic fixtures do
not establish real dental scan quality or device-to-device latency.

## iOS recorder (`modules/mouth-lidar`)

Expo module; needs a development build (see its README). Frames are saved **upright** with
matching intrinsics and poses rotated by the same transform — see the long comment at the top
of `MouthLidarModule.swift` before touching that code.
