"""stage_lift — back-project the 2D detector boxes into 3D oriented boxes on the splat model.

For each tracked finding (greedy IoU>=0.5 across frames, >= MIN_TRACK_VIEWS views):
sample pixels inside each 2D box, read their depth (rendered from the trained splats, or the
recorded LiDAR map when available), unproject to world, filter outliers by depth percentile,
fit a PCA OBB (+-2 sigma). Metric-scale jobs clamp boxes to <= 15 mm; arbitrary-scale jobs
clamp relative to the arch extent. Rank by conf x sqrt(views) x viewing-angle spread, keep
<= MAX_BOXES. Also stamps a per-Gaussian "anomaly" attribute into model.ply so the viewer can
glow the splats near each box.

Emits out/boxes.json + out/result.json (the app's done-payload) and patches out/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from . import colmap_io, config, geometry, jobstore

ANOM_PLY_PROP = "anomaly"


def _depth_for(cam, job: Path, depth_cache: dict):
    """(H,W) metres for a frame: rendered splat depth preferred, ARKit depth fallback."""
    stem = Path(cam["file"]).stem
    if stem in depth_cache:
        return depth_cache[stem]
    d = None
    p = job / "out" / "depth" / f"{stem}.npy"
    if p.exists():
        d = np.load(p).astype(np.float32)
    elif "depth" in cam:  # brush fallback / train skipped renders: use LiDAR map
        import cv2
        raw = cv2.imread(str(job / "frames" / cam["depth"]), cv2.IMREAD_UNCHANGED)
        if raw is not None:
            d = cv2.resize(raw.astype(np.float32) / 1000.0, (cam["width"], cam["height"]),
                           interpolation=cv2.INTER_NEAREST)
    if d is not None:
        depth_cache[stem] = d
    return d


def _world_points(cam, box01, job, depth_cache, mesh=None):
    """3D points for a 2D box: ray-cast onto the V2 TSDF surface mesh when we have
    one (true surface hits, no depth maps needed); else depth-map unprojection."""
    from . import mesh_ray
    H, W = cam["height"], cam["width"]
    if mesh is not None:
        u, v = geometry.pixels_in_box(box01, W, H)
        uv = np.stack([u, v], 1)
        origins, dirs = mesh_ray.camera_rays(cam, uv)
        t, hit = mesh_ray.ray_cast(mesh, origins, dirs)
        if not hit.any():
            return np.zeros((0, 3), np.float32)
        # world-space surface hits — same frame as unproject_pixels output, which
        # main()'s percentile cut + fit_obb + boxes.json all operate in
        return (origins[hit] + dirs[hit] * t[hit][:, None]).astype(np.float32)
    d = _depth_for(cam, job, depth_cache)
    if d is None:
        return np.zeros((0, 3), np.float32)
    H, W = d.shape
    u, v = geometry.pixels_in_box(box01, W, H)
    ui = np.clip(u.astype(np.int64), 0, W - 1)
    vi = np.clip(v.astype(np.int64), 0, H - 1)
    z = d[vi, ui].astype(np.float64)
    ok = np.isfinite(z) & (z > 0.005)
    if not ok.any():
        return np.zeros((0, 3), np.float32)
    return geometry.unproject_pixels(u[ok], v[ok], z[ok], cam["fx"], cam["fy"],
                                     cam["cx"], cam["cy"], cam["qvec"], cam["tvec"]
                                     ).astype(np.float32)


def _tracks(detect, min_views):
    """Greedy IoU tracker over frames in capture order -> list of [(frame_i, box)].

    Each frame's boxes first extend the oldest unmatched track whose LAST box overlaps
    (IoU > 0.5); leftovers become new tracks. Tracks are pruned only at the end, so a
    finding hidden by a tongue for a few frames can resume where its last sighting was.
    Same-class constraint: a calculus box may not extend an ulcer track.
    """
    tracks = []
    for fr in sorted(detect["frames"], key=lambda f: f["i"]):
        free = list(fr["boxes"])
        for tr in tracks:
            if not free:
                break
            last_box, last_cls = tr[-1][1]["box"], tr[-1][1]["class"]
            best, best_iou = None, 0.5
            for b in free:
                if b["class"] != last_cls:
                    continue
                v = geometry.iou(last_box, b["box"])
                if v > best_iou:
                    best, best_iou = b, v
            if best is not None:
                tr.append((fr["i"], best))
                free.remove(best)
        tracks.extend([[(fr["i"], b)] for b in free])
    return [tr for tr in tracks if len({i for i, _ in tr}) >= min_views]


def _score(track, spread_bins):
    conf = np.mean([b["conf"] for _, b in track])
    nviews = len({i for i, _ in track})
    return float(conf * math.sqrt(nviews) * (1 + 0.15 * spread_bins))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    args = ap.parse_args()
    job = args.job
    det_p = job / "detect_boxes.json"
    if not det_p.exists():
        print("ERROR: lift: no detect_boxes.json", file=sys.stderr)
        return 1
    detect = json.loads(det_p.read_text(encoding="utf-8"))
    cams = colmap_io.read_cameras_json(job / "out" / "cameras.json")
    by_file = {c["file"]: c for c in cams["frames"]}
    file_of = {f["i"]: f["file"] for f in detect["frames"]}
    metric = cams.get("scale_source") == "metric"
    depth_cache: dict = {}
    mesh = None
    try:
        from . import mesh_ray
        mesh = mesh_ray.load_mesh(job / "out" / "mesh.ply")
        if mesh is not None:
            print(f"lift: ray-casting onto TSDF mesh ({len(mesh)} triangles)")
    except Exception as e:
        print(f"lift: mesh unavailable ({e}), using depth unprojection")

    tracks = [tr for tr in _tracks(detect, config.MIN_TRACK_VIEWS)
              if all(file_of.get(i) in by_file for i, _ in tr)]
    if not tracks:
        metrics = json.loads((job / "out" / "metrics.json").read_text(encoding="utf-8"))
        metrics["tracks"] = 0
        (job / "out" / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        (job / "out" / "boxes.json").write_text(json.dumps(
            {"scale_source": cams.get("scale_source", "arbitrary"), "boxes": []}),
            encoding="utf-8")
        (job / "out" / "result.json").write_text(json.dumps(
            {"status": "done", "boxes": [], "note": "the detector saw nothing steady enough "
             "to place in 3D on these frames"}), encoding="utf-8")
        return 0

    centers_all = np.array([geometry.cam_center(c["qvec"], c["tvec"]) for c in cams["frames"]])
    boxes_out = []
    for tr in tracks:
        pts = [_world_points(by_file[file_of[fi]], b["box"], job, depth_cache, mesh)
               for fi, b in tr]
        pts = [p for p in pts if len(p)]
        if not pts:
            continue
        P = np.concatenate(pts, 0)
        lo, hi = np.percentile(P[:, 2], [15, 85])  # depth-outlier cut: specular spikes
        P = P[(P[:, 2] >= lo) & (P[:, 2] <= hi)]
        if len(P) < 30:
            continue
        obb = geometry.fit_obb(P)
        span = 2 * np.array(obb["half"])
        if metric:
            if span.max() > config.BOX_MAX_M:
                scale = config.BOX_MAX_M / span.max()
                obb["half"] = (np.array(obb["half"]) * scale).tolist()
        else:
            arch = np.percentile(np.linalg.norm(centers_all - centers_all.mean(0), axis=1), 95)
            if span.max() > 0.12 * arch:
                scale = 0.12 * arch / span.max()
                obb["half"] = (np.array(obb["half"]) * scale).tolist()
        bins = geometry.angle_bins(centers_all, np.array(obb["center"]))
        boxes_out.append({
            "id": len(boxes_out) + 1,
            "class": tr[0][1]["class"], "display_name": tr[0][1].get("display_name",
                                                                      tr[0][1]["class"]),
            "center": [float(x) for x in obb["center"]],
            "half_extents": [float(x) for x in obb["half"]],
            "quat": [float(x) for x in obb["quat"]],
            "score": round(_score(tr, bins), 4), "n_views": len({i for i, _ in tr}),
            "frames": sorted({int(i) for i, _ in tr}),
            "metric": bool(metric),
        })
    boxes_out.sort(key=lambda b: -b["score"])
    boxes_out = boxes_out[: config.MAX_BOXES]
    for i, b in enumerate(boxes_out, 1):
        b["id"] = i

    (job / "out" / "boxes.json").write_text(json.dumps(
        {"scale_source": cams.get("scale_source", "arbitrary"), "boxes": boxes_out},
        indent=1), encoding="utf-8")

    _stamp_anomaly(job, boxes_out)

    metrics = json.loads((job / "out" / "metrics.json").read_text(encoding="utf-8"))
    metrics["tracks"] = len(boxes_out)
    (job / "out" / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    result = {"status": "done", "boxes": boxes_out,
              "scale_source": cams.get("scale_source", "arbitrary"),
              "pose_backend": metrics.get("backend"), "trainer": metrics.get("trainer"),
              "registered_pct": round(100 * (metrics.get("registered_frac") or 0), 1),
              "holdout_psnr": metrics.get("holdout_psnr")}
    (job / "out" / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


def _stamp_anomaly(job: Path, boxes: list):
    """Append an `anomaly` float property to model.ply: 1 inside a box, decaying with distance
    to the nearest box surface (viewer uses it for a soft glow). Best-effort; 3DGS plies are
    all-float so a structured-array reframe is enough."""
    ply = job / "out" / "model.ply"
    if not ply.exists() or not boxes:
        return
    try:
        with open(ply, "rb") as f:
            head = b""
            while not head.endswith(b"end_header\n"):
                head += f.readline()
            n = int(re.search(rb"element vertex (\d+)", head).group(1))
            props = re.findall(rb"property (\S+) (\S+)", head)
            if any(p[0] != b"float" for p in props):
                return
            names = [p[1].decode() for p in props]
            if not {"x", "y", "z"} <= set(names):
                return
            dtype = [(nm, "<f4") for nm in names]
            arr = np.frombuffer(f.read(), dtype=np.dtype(dtype), count=n)
        pts = np.stack([arr["x"], arr["y"], arr["z"]], 1)
        near = np.zeros(len(pts), np.float32)
        for b in boxes:
            R = geometry.quat_wxyz_to_matrix(b["quat"])
            local = (pts - np.array(b["center"])) @ R          # world -> box frame
            d = np.maximum(np.abs(local) - np.array(b["half_extents"]), 0).max(1)
            rad = max(np.array(b["half_extents"]).mean() * 2.5, 1e-4)
            near = np.maximum(near, np.clip(1 - d / rad, 0, 1).astype(np.float32))
        dtype2 = dtype + [(ANOM_PLY_PROP, "<f4")]
        out = np.zeros(len(arr), dtype=np.dtype(dtype2))
        for nm in names:
            out[nm] = arr[nm]
        out[ANOM_PLY_PROP] = near
        new_head = head.replace(b"end_header\n",
                                f"property float {ANOM_PLY_PROP}\n".encode() + b"end_header\n")
        tmp = ply.with_suffix(".ply.tmp")
        with open(tmp, "wb") as f:
            f.write(new_head)
            f.write(out.tobytes())
        tmp.replace(ply)
    except Exception as e:  # never fail the job over a cosmetic attribute
        print(f"WARN: anomaly stamp skipped: {e}")


if __name__ == "__main__":
    raise SystemExit(main())
