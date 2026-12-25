"""stage_lift — back-project the 2D detector boxes into 3D oriented boxes on the splat model.

For each tracked finding (greedy IoU>=0.5 across frames, >= MIN_TRACK_VIEWS views):
sample pixels inside each 2D box, read their depth (rendered from the trained splats, or the
recorded LiDAR map when available), unproject to world, filter outliers by depth percentile,
fit a PCA OBB (+-2 sigma). With a surface mesh, also the area of the
surface it covers (paint -> out/marks.json), which is what the viewer draws. Metric-scale jobs clamp boxes to <= 15 mm; arbitrary-scale jobs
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
        # A box over a tooth also catches some lip in front and throat behind: keep the hits
        # around the middle distance of this view
        lo, hi = np.percentile(t[hit], [15, 85])
        hit &= (t >= lo) & (t <= hi)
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


def _smooth_boundary(v, s, seen, facing):
    """The votes as one smooth function of space instead of a value per point.

    The surface jumps in depth between a lip and the teeth behind it, and folds beside the last
    teeth are hardly seen, so the raw edge is ragged there. A low-order polynomial fitted to the
    votes has a smooth zero surface, and where that meets the model the edge is clean. Keeps the
    votes as they are when the fit doesn't cover the same area."""
    core = s > 0
    if core.sum() < 60:
        return s
    mid, size = v[core].mean(0), np.ptp(v[core], axis=0).max()
    near = np.nonzero(np.linalg.norm(v - mid, axis=1) < 1.1 * size)[0]
    z = facing / np.linalg.norm(facing)
    flat = (v[core] - mid) - ((v[core] - mid) @ z)[:, None] * z
    x = np.linalg.svd(flat, full_matrices=False)[2][0]
    q = (v[near] - mid) @ np.stack([x, np.cross(z, x), z], 1)
    q /= np.abs(q[core[near]]).max(0) + 1e-12             # the area spans -1..1 along each axis
    px, py, pz = q.clip(-3, 3).T
    # Rich across the area, simple in depth: the edge may lean with depth but not wiggle
    A = np.stack([px ** i * py ** j * pz ** k for k in range(3) for i in range(7) for j in range(7)
                  if i + j <= (6, 2, 0)[k]], 1)
    w = seen[near] * np.where((np.abs(q[:, :2]) < 1.8).all(1), 1, 0)
    if (w > 0).sum() < 3 * A.shape[1]:
        return s
    A /= np.sqrt((w[:, None] * A ** 2).sum(0) / w.sum()) + 1e-12
    M = A.T @ (w[:, None] * A) / w.sum() + 1e-3 * np.eye(A.shape[1])
    fit = A @ np.linalg.solve(M, A.T @ (w * s[near]) / w.sum())
    out = np.full(len(v), -1.0)
    out[near] = np.where((np.abs(q[:, :2]) < 1.4).all(1), fit, -1)
    both, either = (seen * (core & (out > 0))).sum(), (seen * (core | (out > 0))).sum()
    print(f"lift: smooth edge covers {100 * both / max(either, 1e-9):.0f}% of the voted area")
    return out if both > 0.8 * either else s


def paint(track, by_file, file_of, v, f) -> dict | None:
    """The part of the surface a finding covers, to be drawn on the model like paint.

    Every frame that saw the finding votes on each surface point it can see: inside its box or
    not. The area is where the votes agree, so it belongs to the teeth themselves and is the
    same from every side, which an outline floating in front of them is not.
    Returns {points, faces, dist: signed distance to the edge (inside > 0), width, center,
    half, facing}, or None when nothing is left."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from . import mesh_ray, surface
    n = surface.vertex_normals(v, f)
    tri = v[f]
    votes, seen = np.zeros(len(v)), np.zeros(len(v))
    for i, b in track:
        cam = by_file[file_of[i]]
        R, eye = geometry.quat_wxyz_to_matrix(cam["qvec"]), geometry.cam_center(cam["qvec"], cam["tvec"])
        p = (v - eye) @ R.T
        z = np.maximum(p[:, 2], 1e-9)
        x = p[:, :2] / z[:, None]
        x = x * (1 + cam.get("k1", 0) * (x ** 2).sum(1, keepdims=True))
        uv = x * [cam["fx"], cam["fy"]] + [cam["cx"], cam["cy"]]
        ray = v - eye
        far = np.linalg.norm(ray, axis=1)
        cos = -(ray * n).sum(1) / far
        look = np.nonzero((p[:, 2] > 0) & (cos > 0.1) & (uv >= 0).all(1)
                          & (uv[:, 0] < cam["width"]) & (uv[:, 1] < cam["height"]))[0]
        if not len(look):
            continue
        t, _ = mesh_ray.ray_cast(tri, np.tile(eye, (len(look), 1)), ray[look])   # 1 = this point
        look = look[t > 0.995]
        x0, y0, x1, y1 = np.asarray(b["box"], float) * np.array([cam["width"], cam["height"]] * 2)
        q = uv[look]
        inside = np.minimum.reduce([q[:, 0] - x0, x1 - q[:, 0], q[:, 1] - y0, y1 - q[:, 1]])
        soft = np.clip(inside / (0.12 * max(min(x1 - x0, y1 - y0), 1)), -1, 1)
        votes[look] += cos[look] * soft
        seen[look] += cos[look]
    s = np.where(seen > 0, votes / np.maximum(seen, 1e-9), -1.0)
    if (s > 0).any():
        s = _smooth_boundary(v, s, seen, n[s > 0].mean(0))
    soften = int(np.clip(0.03 * (s > 0).sum(), 1, 40))    # a small finding must not be smoothed away
    s = surface.smooth_field(f, len(v), s, soften)

    # One area without pinholes: the largest piece inside, and all but the largest outside
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    for sign in (1, -1):
        on = s * sign > 0
        if not on.any():
            return None
        k = e[on[e].all(1)]
        _, lab = connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), (len(v), len(v))), directed=False)
        main = np.bincount(lab[on]).argmax()
        s = np.where(on & (lab != main), -sign * 0.05, s)
    s = surface.smooth_field(f, len(v), s, max(1, soften // 3))
    if (s > 0).sum() < 3:
        return None

    # Votes -> distance to the edge, so the line is equally wide everywhere
    ends = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = f[:, i], f[:, j]
        cross = (s[a] > 0) != (s[b] > 0)
        w = np.where(cross, s[a] / np.where(cross, s[a] - s[b], 1), np.nan)[:, None]
        ends.append(v[a] + w * (v[b] - v[a]))
    ends = np.stack(ends, 1)
    ends = ends[np.isfinite(ends).all(2).sum(1) == 2]
    if not len(ends):
        return None
    ends = ends[np.isfinite(ends).all(2)].reshape(-1, 2, 3)
    edge = np.concatenate([ends[:, 0] + (ends[:, 1] - ends[:, 0]) * k for k in np.linspace(0, 1, 6)])
    dist = cKDTree(edge).query(v)[0] * np.where(s > 0, 1, -1)

    area = v[s > 0]
    mid = area.mean(0)
    axes = np.linalg.svd(area - mid, full_matrices=False)[2]
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    half = np.abs((area - mid) @ axes.T).max(0)
    width = min(0.018 * float(half.max()), 0.002 * float(np.linalg.norm(np.ptp(v, axis=0))))
    keep = f[(dist[f] > -4 * width).any(1)]
    pts, faces = surface.compact(np.arange(len(v)), keep)
    face = n[s > 0].mean(0)
    return {"points": np.round(v[pts], 5).tolist(), "faces": faces.tolist(),
            "dist": np.round(dist[pts], 5).tolist(), "width": width,
            "center": mid.tolist(), "half": half.tolist(),
            "quat": geometry.quat_wxyz_from_matrix(axes.T).tolist(),
            "facing": (face / max(np.linalg.norm(face), 1e-9)).tolist()}


def merge_same(boxes: list) -> list:
    """The tracker can start a second track on a finding it already follows. Boxes come best
    first; one of the same kind, place and rough size as a better one adds its frames to it."""
    out = []
    for b in boxes:
        s = max(b["half_extents"])
        for a in out:
            sa = max(a["half_extents"])
            if (a["class"] == b["class"] and min(s, sa) > 0.5 * max(s, sa)
                    and np.linalg.norm(np.subtract(a["center"], b["center"])) < 0.6 * max(s, sa)):
                a["frames"] = sorted(set(a["frames"]) | set(b["frames"]))
                a["n_views"] = len(a["frames"])
                break
        else:
            out.append(b)
    return out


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
    return run(ap.parse_args().job)


def run(job: Path) -> int:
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
            pv, pf = mesh_ray.read_ply(job / "out" / "mesh.ply")
            verts = np.stack([pv["x"], pv["y"], pv["z"]], 1).astype(np.float64)
            faces = np.asarray(pf).astype(np.int64)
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
        if mesh is None:
            lo, hi = np.percentile(P[:, 2], [15, 85])  # depth-outlier cut: specular spikes
            P = P[(P[:, 2] >= lo) & (P[:, 2] <= hi)]
        else:  # views that landed elsewhere (a wrong match, or a grazing look past the lip)
            r = np.linalg.norm(P - np.median(P, 0), axis=1)
            P = P[r <= 2.5 * np.median(r) + 1e-12]
        if len(P) < 30:
            continue
        obb = geometry.fit_obb(P)
        span = 2 * np.array(obb["half"])
        mark = None
        if mesh is not None:
            try:
                mark = paint(tr, by_file, file_of, verts, faces)
            except Exception as e:  # noqa: BLE001 - the plain box still marks the place
                print(f"lift: could not paint {tr[0][1]['class']}: {e}")
        if mark:                    # measured on the surface: the size needs no clamp
            obb = {"center": mark["center"], "half": mark["half"], "quat": mark["quat"]}
        elif metric:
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
            "mark": mark,
        })
    boxes_out.sort(key=lambda b: -b["score"])
    boxes_out = merge_same(boxes_out)[: config.MAX_BOXES]
    for i, b in enumerate(boxes_out, 1):
        b["id"] = i

    # The painted areas are large and only the viewer needs them: a file of their own, by box id
    marks = {b["id"]: b.pop("mark") for b in boxes_out}
    (job / "out" / "marks.json").write_text(json.dumps(
        {k: {n: m[n] for n in ("points", "faces", "dist", "width", "facing")} for k, m in marks.items() if m}),
        encoding="utf-8")
    (job / "out" / "boxes.json").write_text(json.dumps(
        {"scale_source": cams.get("scale_source", "arbitrary"), "painted": any(marks.values()),
         "boxes": boxes_out}, indent=1), encoding="utf-8")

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
