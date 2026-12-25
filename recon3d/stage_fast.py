"""stage_fast — the whole surface build in one process, in under a minute.

Same method as the thorough build (extract, poses, surface, lift), and the same files come out.
The time goes away by
  * waiting for less: the depth model loads while the cameras are solved, and the orchestrator
    runs the finding detector next to this process instead of before it
  * matching picture details on the graphics card (pycolmap's Windows build only has the CPU)
  * keeping the depth maps, volume and mesh smoothing on the graphics card (quick.py)
  * using about 40 frames instead of up to 200

python -m recon3d.stage_fast --job data/recon/<id>      (needs detect_boxes.json, or a
stage_detect --wait running alongside)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import config, jobstore, stage_extract, stage_poses

DETECT_WAIT = 180     # seconds the finished surface waits for the detector


class Failed(Exception):
    """The reason was already printed as an ERROR: line."""


class Background(threading.Thread):
    """Runs fn in a thread; result() waits for it and raises what it raised."""

    def __init__(self, fn):
        super().__init__(daemon=True)
        self.fn, self.out, self.err = fn, None, None
        self.start()

    def run(self):
        try:
            self.out = self.fn()
        except BaseException as e:  # noqa: BLE001  handed to whoever asks for the result
            self.err = e

    def result(self):
        self.join()
        if self.err is not None:
            raise self.err
        return self.out


# ---------- cameras ----------

def match(descriptors, pairs, ratio: float = 0.8, dist: float = 0.7) -> list[np.ndarray]:
    """COLMAP's own matching rule (mutual nearest, ratio test), on the graphics card."""
    import torch
    D = [torch.from_numpy(np.array(d)).cuda().float() for d in descriptors]
    D = [d / d.norm(dim=1, keepdim=True).clamp(min=1e-6) for d in D]

    def nearest(s):
        top, k = s.topk(2, 1)
        a = torch.arccos(top.clamp(-1, 1))
        return k[:, 0], (a[:, 0] < dist) & (a[:, 0] < ratio * a[:, 1])

    out = []
    for i, j in pairs:
        if min(len(D[i]), len(D[j])) < 2:
            out.append(torch.zeros((0, 2), dtype=torch.int64, device="cuda"))
            continue
        s = D[i] @ D[j].T
        (ab, good), (ba, back) = nearest(s), nearest(s.T)
        r = torch.arange(len(ab), device="cuda")
        m = good & back[ab] & (ba[ab] == r)
        out.append(torch.stack([r[m], ab[m]], 1))
    ends = np.cumsum([len(o) for o in out])[:-1]
    return np.split(torch.cat(out).cpu().numpy().astype(np.uint32), ends) if out else []


def solve(job: Path, files: list[str], masks: Path | None, every_pair: bool, say=print):
    """Like stage_poses._solve, with the matching on the graphics card."""
    import pycolmap as pc
    work = job / "colmap"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    db, frames = str(work / "database.db"), str(job / "frames")
    jobstore.write_progress(job, "poses", 0.2, 1, "finding details to follow")
    ro = pc.ImageReaderOptions()
    ro.camera_model = "SIMPLE_RADIAL"
    if masks is not None:
        ro.mask_path = str(masks)
    xo = pc.FeatureExtractionOptions()
    xo.max_image_size = config.FRAME_SIDE
    xo.sift.max_num_features = 4000
    xo.sift.peak_threshold = 0.002
    xo.sift.estimate_affine_shape = True
    pc.extract_features(db, frames, image_names=files, camera_mode=pc.CameraMode.SINGLE,
                        reader_options=ro, extraction_options=xo)
    say("details")
    jobstore.write_progress(job, "poses", 0.4, 1, "matching frames")
    with pc.Database.open(db) as d:
        ims = sorted(d.read_all_images(), key=lambda i: i.name)
        desc = [d.read_descriptors(i.image_id) for i in ims]
        n = len(ims)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if every_pair or j - i <= 12 or j - i in (16, 32)]
        found = [(p, m) for p, m in zip(pairs, match([getattr(x, "data", x) for x in desc], pairs)) if len(m) >= 15]
        for (i, j), m in found:
            d.write_matches(ims[i].image_id, ims[j].image_id, m)
    if not found:
        return None
    listed = work / "pairs.txt"
    listed.write_text("\n".join(f"{ims[i].name} {ims[j].name}" for (i, j), _ in found), encoding="utf-8")
    pc.verify_matches(db, str(listed), pc.TwoViewGeometryOptions())
    say(f"matches for {len(found)} of {len(pairs)} pairs")
    jobstore.write_progress(job, "poses", 0.6, 1, "solving the camera path")
    o = pc.IncrementalPipelineOptions()
    o.random_seed = 0
    o.max_num_models = 5
    o.mapper.init_min_tri_angle = 8
    o.ba_global_frames_ratio = o.ba_global_points_ratio = 1.3
    maps = pc.incremental_mapping(db, frames, str(work), options=o)
    return max(maps.values(), key=lambda r: len(stage_poses._registered(r))) if maps else None


def poses(job: Path, man: dict, say=print) -> None:
    if man["backend"] == "arkit":
        if stage_poses.poses_arkit(job, man):
            raise Failed
        return
    files = [fr["file"] for fr in man["frames"]]
    masks = job / "masks"
    shutil.rmtree(masks, ignore_errors=True)
    jobstore.write_progress(job, "poses", 0.02, 1, "finding the person")
    try:
        from .tools import subject_mask
        masks = masks if subject_mask.build(job / "frames", files, masks, workers=4) else None
    except Exception as e:  # noqa: BLE001  no masks is worse, not fatal
        print(f"fast: no subject masks: {e}")
        masks = None
    say("masks")
    best, frac, err = None, 0.0, None
    for every_pair in (False, True):
        r = solve(job, files, masks, every_pair, say)
        got = len(stage_poses._registered(r)) / len(files) if r is not None else 0
        if got > frac:
            errs = [p.error for p in r.points3D.values() if p.error > 0]
            best, frac, err = r, got, float(np.median(errs)) if errs else None
        if frac >= max(config.REG_MIN, 0.8):
            break
        print(f"fast: {frac:.0%} of frames tracked" + ("" if every_pair else ", trying every pair"))
    if best is None or frac < config.REG_MIN or (err is not None and err > config.REPROJ_MAX):
        print(f"ERROR: poses: only {frac:.0%} of frames tracked — film slowly, in a circle, "
              "with the light on the teeth", file=sys.stderr)
        raise Failed
    if stage_poses.export(job, man, best, frac, err):
        raise Failed


# ---------- the build ----------

def warm_up():
    """What the later steps wait for, done while the processor is busy with the cameras."""
    t = time.time()
    from . import depth_model
    print(f"fast: imports {time.time() - t:.1f}s", flush=True)
    net = depth_model.load()
    print(f"fast: depth model loaded in {time.time() - t:.1f}s", flush=True)
    return net


def build(job: Path) -> None:
    t0 = time.time()
    log = lambda msg: print(f"fast: {time.time() - t0:6.1f}s {msg}", flush=True)      # noqa: E731
    step = lambda p, msg: jobstore.write_progress(job, "surface", p, 1, msg)          # noqa: E731
    boxes = job / "detect_boxes.json"

    def finished(stage):
        jobstore.write_progress(job, stage, 1, 1, "done", state="done")
        if boxes.is_file():
            jobstore.write_progress(job, "detect", 1, 1, "done", state="done")

    jobstore.write_progress(job, "extract", 0, 1, "picking frames")
    model = Background(warm_up)
    if stage_extract.run(job):
        raise Failed
    finished("extract")
    if not boxes.is_file():
        jobstore.write_progress(job, "detect", 0, None, "running alongside")
    log("frames")
    man = json.loads((job / "frames_manifest.json").read_text(encoding="utf-8"))
    poses(job, man, log)
    finished("poses")
    log("cameras")

    from . import quick, stage_lift, stage_surface, surface
    step(0.02, "measuring depth")
    cams, views = stage_surface.load_views(job)
    idx = stage_surface.pick(views, config.DEPTH_VIEWS)
    if len(idx) < 4:
        raise ValueError("too few frames show the subject")
    net = model.result()
    log("depth model ready")
    idx, (depths, conf, Ks) = stage_surface.run_depth(views, idx, net)
    del net, model
    import torch
    torch.cuda.empty_cache()
    log(f"depth for {len(idx)} views at {depths.shape[2]}x{depths.shape[1]}")
    w2cs = [views[i]["w2c"] for i in idx]
    depths, weights, slack, share = stage_surface.weigh(job, views, idx, depths, conf, Ks, quick.agreement, log)
    step(0.4, "building the surface")
    # Not much coarser than the final one: consensus() then takes the roof of the mouth, which a
    # coarse surface misses by more than its tolerance, for something that moved and drops it.
    v, f = quick.reconstruct(depths, weights, Ks, w2cs, config.SURFACE_RES * 3 // 4, None, slack)
    log("first surface")
    weights = surface.consensus(v, f, depths, weights, Ks, w2cs)
    v, f = quick.reconstruct(depths, weights, Ks, w2cs, config.SURFACE_RES, config.SURFACE_FACES, slack, log)
    if len(f) < 500:
        raise ValueError("almost no surface came out of the depth maps")
    step(0.7, "painting the surface")
    use = [x for x in views if x["share"] > 0.05]
    baked = surface.bake(v, f, [x["image"] for x in use], [x["mask"] for x in use], [x["K"] for x in use],
                         [x["w2c"] for x in use], config.TEXTURE, [x["sharp"] for x in use], pieces=200)
    log(f"texture from {len(use)} photos, {100 * baked[-1]:.1f}% of the surface seen")
    stage_surface.publish(job, cams, v, f, baked, len(idx), share)
    finished("surface")
    log("surface saved")

    until = time.time() + DETECT_WAIT
    while not boxes.is_file():
        if time.time() > until:
            raise ValueError("the check for findings did not finish")
        time.sleep(0.05)
    if stage_lift.run(job):
        raise Failed
    finished("lift")
    log("done")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    try:
        build(ap.parse_args().job)
    except Failed:
        return 1
    except (ValueError, RuntimeError, OSError, cv2.error) as e:
        print(f"ERROR: fast: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
