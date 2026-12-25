"""stage_poses — camera poses + init point cloud from the extracted frames.

Path L (manifest backend == "arkit"): ARKit already gives poses and metric depth. No
matching runs. Poses convert ARKit c2w -> COLMAP w2c; the init cloud is LiDAR depth
unprojected through the calibrated poses (this is what makes the LiDAR path robust where
COLMAP dies: wet, textureless enamel). Metric scale.

Path V (video): pycolmap SIFT on the head only (masks/), matched between nearby frames, with
one shared camera (focal length + one radial term, "k1" in cameras.json) for the whole clip.
Quality gate RECON_REG_MIN / REPROJ_MAX — failure is a documented fallback, not a crash.

Outputs: out/cameras.json, out/points.ply, out/tracks.npz (which frame saw which point),
out/colmap/{cameras,images,points3D}.txt, out/pose_metrics.json, masks/<frame>.png.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import colmap_io, config, jobstore
from .geometry import arkit_c2w_to_colmap


# ---------- shared bits ----------

def _w2c_qt(im) -> tuple[list, list]:
    """(qvec wxyz, tvec) world->camera for a pycolmap Image across 0.6 -> 4.x API shapes."""
    cfw = getattr(im, "cam_from_world", None)
    if cfw is not None and callable(cfw):
        cfw = cfw()
    if cfw is not None and hasattr(cfw, "rotation"):
        r = cfw.rotation
        try:
            q = r.quat                # pycolmap/Eigen stores quaternion coefficients xyzw
            if callable(q):
                q = q()
            x, y, z, w = q
            q = [w, x, y, z]
        except AttributeError:
            try:
                q = list(r.wxyz())
            except AttributeError:
                q = [r.w, r.x, r.y, r.z]
        return [float(x) for x in q], [float(x) for x in cfw.translation]
    return [float(x) for x in im.qvec], [float(x) for x in im.tvec]


def _camera_params(cam) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) from any COLMAP model we accept (k1 is read separately)."""
    p = [float(x) for x in cam.params]
    model = str(getattr(cam, "model", "")).upper()
    if "SIMPLE" in model:
        return p[0], p[0], p[1], p[2]
    return p[0], p[1], p[2], p[3]


def _registered(rec) -> list:
    for name in ("reg_image_ids", "reg_frame_ids"):
        fn = getattr(rec, name, None)
        if callable(fn):
            ids = list(fn())
            if name == "reg_frame_ids":
                return [rec.frame(i).image_id for i in ids]
            return ids
    return [im.image_id for im in rec.images.values() if im.registered]


# ---------- Path L: ARKit ----------

def poses_arkit(job: Path, man: dict) -> int:
    frames = []
    pts, cols = [], []
    for fr in man["frames"]:
        q, t = arkit_c2w_to_colmap(np.asarray(fr["pose"]).reshape(4, 4))
        entry = {"id": len(frames), "file": fr["file"], "width": man["width"],
                 "height": man["height"], "fx": fr["fx"], "fy": fr["fy"],
                 "cx": fr["cx"], "cy": fr["cy"], "qvec": list(map(float, q)),
                 "tvec": list(map(float, t)),
                 "secs": fr.get("secs")}
        dfile = fr.get("depth_file")
        if dfile:
            entry["depth"] = dfile  # relative to frames/
            entry.update({"depth_w": fr["depth_w"], "depth_h": fr["depth_h"],
                          "depth_fx": fr["depth_fx"], "depth_fy": fr["depth_fy"],
                          "depth_cx": fr["depth_cx"], "depth_cy": fr["depth_cy"]})
        frames.append(entry)

        if dfile:  # unproject LiDAR depth (16-bit PNG, millimetres) for the init cloud
            import cv2
            dp = cv2.imread(str(job / "frames" / dfile), cv2.IMREAD_UNCHANGED)
            if dp is None:
                continue
            d = dp.astype(np.float64) / 1000.0
            step = 2
            vv, uu = np.mgrid[0:dp.shape[0]:step, 0:dp.shape[1]:step]
            dd = d[vv, uu]
            okm = np.isfinite(dd) & (dd > 0.03) & (dd < 1.5)
            if okm.sum() == 0:
                continue
            from .geometry import unproject_pixels
            p = unproject_pixels(uu[okm], vv[okm], dd[okm], fr["depth_fx"], fr["depth_fy"],
                                 fr["depth_cx"], fr["depth_cy"], q, t)
            rgb = cv2.imread(str(job / "frames" / fr["file"]))
            if rgb is not None:
                rgb = cv2.resize(rgb, (dp.shape[1], dp.shape[0]), interpolation=cv2.INTER_AREA)
                c = rgb[vv, uu][okm][:, ::-1]
            else:
                c = np.full((okm.sum(), 3), 128, np.uint8)
            pts.append(p)
            cols.append(c)
    if len(frames) < 6:
        print("ERROR: poses: ARKit poses usable on fewer than 6 frames", file=sys.stderr)
        return 1
    xyz = np.concatenate(pts) if pts else np.zeros((0, 3))
    rgb = np.concatenate(cols) if cols else np.zeros((0, 3), np.uint8)
    if len(xyz) > config.INIT_POINTS:
        keep = np.random.default_rng(0).choice(len(xyz), config.INIT_POINTS, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    if len(xyz) < 500 and jobstore.read_meta(job).get("mode") == "preview":
        print("ERROR: Too few measured LiDAR points. Rescan with valid depth or upload a video.",
              file=sys.stderr)
        return 1
    if len(xyz) < 500:  # detailed training initializer only; never publish as a preview
        xyz = np.random.default_rng(0).uniform(-0.05, 0.05, (2000, 3))
        rgb = np.full((2000, 3), 128, np.uint8)
    return _finish(job, frames, xyz, rgb, scale_source="metric", backend="arkit",
                   registered_frac=1.0, mean_reproj=None)


# ---------- Path V: pycolmap ----------

def _solve(job: Path, files: list[str], masks: Path | None, single: bool, exhaustive: bool):
    """Features -> matches -> cameras. Returns the reconstruction with most frames, or None."""
    import pycolmap as pc
    frames_dir = job / "frames"
    work = job / "colmap"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    db = str(work / "database.db")

    jobstore.write_progress(job, "poses", 0.1, 1, "finding details to follow")
    ro = pc.ImageReaderOptions()
    # One phone, one lens: a single camera for the clip. Left to itself COLMAP gives every
    # frame its own focal length, and each error in one is answered by a wrong depth.
    ro.camera_model = "SIMPLE_RADIAL" if single else "SIMPLE_PINHOLE"
    if masks is not None:
        ro.mask_path = str(masks)
    xo = pc.FeatureExtractionOptions()
    xo.max_image_size = config.FRAME_SIDE
    xo.sift.max_num_features = 6000
    xo.sift.peak_threshold = 0.002           # skin and enamel have little contrast
    xo.sift.estimate_affine_shape = True     # and are seen at a slant
    xo.sift.domain_size_pooling = True
    pc.extract_features(db, str(frames_dir), image_names=files, camera_mode=pc.CameraMode.SINGLE,
                        reader_options=ro, extraction_options=xo)

    jobstore.write_progress(job, "poses", 0.25, 1, "matching frames")
    mo = pc.FeatureMatchingOptions()
    mo.guided_matching = True
    if exhaustive or len(files) <= 30:
        pc.match_exhaustive(db, mo)
    else:
        po = pc.SequentialPairingOptions()
        po.overlap = 12
        po.quadratic_overlap = True          # and 16, 32, 64... frames apart
        pc.match_sequential(db, mo, po)

    jobstore.write_progress(job, "poses", 0.5, 1, "solving the camera path")
    o = pc.IncrementalPipelineOptions()
    o.random_seed = 0
    o.max_num_models = 5
    o.mapper.init_min_tri_angle = 8          # a clip moves slowly; the default 16 may never occur
    o.ba_global_frames_ratio = o.ba_global_points_ratio = 1.3
    maps = pc.incremental_mapping(db, str(frames_dir), str(work), options=o)
    return max(maps.values(), key=lambda r: len(_registered(r))) if maps else None


def poses_colmap(job: Path, man: dict) -> int:
    try:
        import pycolmap  # noqa: F401
    except ImportError as e:
        print(f"ERROR: poses: pycolmap not importable in {config.RECON_PY}: {e}", file=sys.stderr)
        return 1
    files = [fr["file"] for fr in man["frames"]]
    masks = job / "masks"
    shutil.rmtree(masks, ignore_errors=True)
    jobstore.write_progress(job, "poses", 0.02, 1, "finding the person")
    try:
        from .tools import subject_mask
        masks = masks if subject_mask.build(job / "frames", files, masks) else None
    except Exception as e:  # noqa: BLE001  no masks is worse, not fatal
        print(f"poses: no subject masks: {e}")
        masks = None

    single = config.surface_ready() or jobstore.read_meta(job).get("mode") == "preview"
    n_frames = len(files)
    rec, frac, mean_reproj = None, 0.0, None
    for attempt in range(2):
        r = _solve(job, files, masks, single, exhaustive=attempt > 0)
        n = len(_registered(r)) / max(n_frames, 1) if r is not None else 0
        if r is not None and n > frac:
            errs = np.array([p.error for p in r.points3D.values() if p.error > 0])
            rec, frac, mean_reproj = r, n, float(np.median(errs)) if len(errs) else None
        if frac >= max(config.REG_MIN, 0.8) or n_frames <= 30:
            break
        print(f"poses: {frac:.0%} of frames tracked, trying every pair")
    if rec is None:
        print("ERROR: poses: SfM could not register any frames (video too blurry/flat?)",
              file=sys.stderr)
        return 1
    if frac < config.REG_MIN or (mean_reproj is not None and mean_reproj > config.REPROJ_MAX):
        print(f"ERROR: poses: only {frac:.0%} of frames tracked"
              + (f", median reproj {mean_reproj:.2f}px" if mean_reproj else "")
              + " — film slowly, in a circle, with the light on the teeth", file=sys.stderr)
        return 1
    return export(job, man, rec, frac, mean_reproj, single)


def export(job: Path, man: dict, rec, frac: float, mean_reproj: float | None, single: bool = True) -> int:
    """A solved reconstruction -> the files the later stages read."""
    by_name = {fr["file"]: fr for fr in man["frames"]}
    order = {im_id: by_name[Path(str(rec.image(im_id).name)).name]["i"] for im_id in _registered(rec)}
    frames, obs_f, obs_p = [], [], []
    pid = {p: k for k, p in enumerate(rec.points3D)}
    good = {p for p, q in rec.points3D.items() if q.track.length() >= 4 and q.error < 1.5}
    for im_id in sorted(order, key=order.get):       # capture order
        im = rec.image(im_id)
        cam = rec.camera(im.camera_id)
        name = Path(str(im.name)).name
        fx, fy, cx, cy = _camera_params(cam)
        q, t = _w2c_qt(im)
        ids = [p.point3D_id for p in im.points2D if p.has_point3D() and p.point3D_id in good]
        obs_f += [len(frames)] * len(ids)
        obs_p += [pid[i] for i in ids]
        frames.append({"id": len(frames), "file": name, "width": int(cam.width),
                       "height": int(cam.height), "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                       "k1": float(cam.params[3]) if single else 0.0,
                       "qvec": q, "tvec": t, "secs": by_name[name].get("secs")})
    pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64).reshape(-1, 3)
    rgb = np.array([p.color for p in rec.points3D.values()], dtype=np.uint8).reshape(-1, 3)
    np.savez_compressed(job / "out" / "tracks.npz", xyz=pts, frame=np.array(obs_f, int),
                        point=np.array(obs_p, int))
    return _finish(job, frames, pts, rgb, scale_source="arbitrary", backend="colmap",
                   registered_frac=frac, mean_reproj=mean_reproj)


def _finish(job, frames, xyz, rgb, scale_source, backend, registered_frac, mean_reproj) -> int:
    out = job / "out"
    colmap_io.write_cameras_json(out / "cameras.json", frames, scale_source, backend)
    colmap_io.write_points_ply(out / "points.ply", xyz, rgb)
    if jobstore.read_meta(job).get("mode") != "preview":
        colmap_io.write_colmap_txt(out / "colmap", frames, xyz, rgb)
    (out / "pose_metrics.json").write_text(json.dumps(
        {"backend": backend, "registered_frac": round(registered_frac, 3),
         "mean_reproj_px": mean_reproj, "n_frames": len(frames),
         "init_points": int(len(xyz))}), encoding="utf-8")
    jobstore.write_progress(job, "poses", 1, 1,
                            f"{backend}: {len(frames)} poses, {len(xyz)} init points")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    args = ap.parse_args()
    man = json.loads((args.job / "frames_manifest.json").read_text(encoding="utf-8"))
    if man["backend"] == "arkit":
        return poses_arkit(args.job, man)
    return poses_colmap(args.job, man)


if __name__ == "__main__":
    raise SystemExit(main())
