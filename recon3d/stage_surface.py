"""stage_surface — posed frames -> one clean textured surface mesh.

1. pick ~36 sharp views spread along the capture
2. depth for all of them together (Depth Anything 3, told where the cameras are)
3. scale each depth map to the points the camera solver triangulated (or the LiDAR depth)
4. fuse, clean, trim the edge (surface.reconstruct)
5. texture from all frames (surface.bake)

Outputs: out/mesh.glb (viewer), out/mesh.ply (same surface, for placing findings),
out/metrics.json.

python -m recon3d.stage_surface --job data/recon/<id>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import colmap_io, config, jobstore, surface
from .geometry import w2c_matrix

MIN_CONF = 2.0


def load_views(job: Path) -> tuple[dict, list[dict]]:
    """Every registered frame, undistorted, with its subject mask."""
    cams = colmap_io.read_cameras_json(job / "out" / "cameras.json")
    if not (job / "masks").is_dir():       # LiDAR captures: the pose stage had no use for them
        try:
            from .tools import subject_mask
            subject_mask.build(job / "frames", [c["file"] for c in cams["frames"]], job / "masks")
        except Exception as e:  # noqa: BLE001
            print(f"surface: no subject masks: {e}")
    views = []
    for c in cams["frames"]:
        im = cv2.imread(str(job / "frames" / c["file"]))
        if im is None:
            continue
        K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
        m = cv2.imread(str(job / "masks" / f"{c['file']}.png"), 0)
        if m is None:
            m = np.full(im.shape[:2], 255, np.uint8)
        if c.get("k1"):
            dist = np.array([c["k1"], 0, 0, 0], float)
            m = cv2.undistort(m, K, dist)
            im = cv2.undistort(im, K, dist)
        grey = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(cv2.GaussianBlur(grey, (0, 0), 1.0), cv2.CV_32F)
        on = m > 127
        views.append({"file": c["file"], "cam": c, "image": im, "mask": np.where(on, 255, 0).astype(np.uint8),
                      "K": K, "w2c": np.vstack([w2c_matrix(c["qvec"], c["tvec"])[:3], [0, 0, 0, 1]]),
                      "sharp": float(lap[on].var()) if on.sum() > 100 else 0.0,
                      "share": float(on.mean())})
    return cams, views


def pick(views: list[dict], n: int) -> list[int]:
    """The sharpest usable frame of each of n equal steps along the camera's path."""
    ok = [i for i, v in enumerate(views) if v["share"] > 0.05]
    if len(ok) <= n:
        return ok
    c = np.array([-views[i]["w2c"][:3, :3].T @ views[i]["w2c"][:3, 3] for i in ok])
    step = np.linalg.norm(np.diff(c, axis=0), axis=1)
    step = np.minimum(step, 4 * np.median(step) + 1e-12) + 0.3 * step.mean()   # some by time too
    s = np.concatenate([[0], np.cumsum(step)])
    bins = np.minimum((s / s[-1] * n).astype(int), n - 1)
    return [max((ok[j] for j in np.nonzero(bins == b)[0]), key=lambda i: views[i]["sharp"])
            for b in np.unique(bins)]


def anchor_scale(job: Path, views, idx, depths, Ks) -> np.ndarray:
    """Per-view factor from model depth to the scale of the cameras."""
    out = np.full(len(idx), np.nan)
    tracks = job / "out" / "tracks.npz"
    obs = np.load(tracks) if tracks.exists() else None
    for k, i in enumerate(idx):
        v, d, K = views[i], depths[k], Ks[k]
        h, w = d.shape
        if obs is not None:
            X = obs["xyz"][obs["point"][obs["frame"] == v["cam"]["id"]]]
        elif v["cam"].get("depth"):
            c = v["cam"]
            raw = cv2.imread(str(job / "frames" / c["depth"]), cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            z = raw[::3, ::3].astype(float) / 1000
            vv, uu = np.mgrid[0:raw.shape[0]:3, 0:raw.shape[1]:3]
            z = np.where((z > 0.03) & (z < 1.5), z, 0)
            p = np.stack([(uu - c["depth_cx"]) / c["depth_fx"] * z, (vv - c["depth_cy"]) / c["depth_fy"] * z, z], -1)
            X = (p[z > 0] - v["w2c"][:3, 3]) @ v["w2c"][:3, :3]
        else:
            continue
        if len(X) < 15:
            continue
        p = X @ v["w2c"][:3, :3].T + v["w2c"][:3, 3]
        q = p @ K.T
        uv = (q[:, :2] / q[:, 2:]).astype(np.float32)
        inside = (uv > 1).all(1) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1) & (p[:, 2] > 0)
        m = cv2.resize(v["mask"], (w, h), interpolation=cv2.INTER_NEAREST)
        uv, z = uv[inside], p[inside, 2]
        on = m[uv[:, 1].astype(int), uv[:, 0].astype(int)] > 0
        if on.sum() < 15:
            continue
        got = cv2.remap(d, uv[on, 0][:, None] - 0.5, uv[on, 1][:, None] - 0.5, cv2.INTER_LINEAR)[:, 0]
        r = z[on][got > 0] / got[got > 0]
        if len(r):
            out[k] = np.median(r)
    if not np.isfinite(out).any():
        raise ValueError("no reference points to scale the depth with")
    mid = np.nanmedian(out)
    # A view far off the others was scaled on bad points: trust the group instead
    return np.where(np.isfinite(out) & (np.abs(out / mid - 1) < 0.03), out, mid)


def filled(ok: np.ndarray) -> np.ndarray:
    """The model is unsure outside the head, and deep in a dark mouth. Only the first is to go:
    whatever trusted surface encloses stays in, with the low weight its confidence gives it."""
    m = cv2.morphologyEx(np.pad(ok.astype(np.uint8), 8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    outer, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(m), outer, -1, 1, -1)[8:-8, 8:-8] > 0


def agreement(depths, valid, Ks, w2cs, tol: float = 0.012, others: int = 10):
    """(share, better): share of the nearby views that see the same surface at each pixel (1
    where none overlap), low where the subject moved or where one view guessed; and the depth
    maps moved to the median of what those views say, which removes the dents that a moving
    highlight leaves in a few of them."""
    n = len(depths)
    ctr = np.array([-E[:3, :3].T @ E[:3, 3] for E in w2cs])
    out, better = [], []
    for i in range(n):
        d, K, E = depths[i], Ks[i], w2cs[i]
        h, w = d.shape
        v, u = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        p = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)
        X = (p - E[:3, 3]) @ E[:3, :3]
        yes, seen, hidden = (np.zeros((h, w), np.float32) for _ in range(3))
        said = [np.ones((h, w), np.float32)]
        for j in np.argsort(np.linalg.norm(ctr - ctr[i], axis=1))[1:others + 1]:
            q = X @ w2cs[j][:3, :3].T + w2cs[j][:3, 3]
            z = q[..., 2]
            uv = q @ Ks[j].T
            x = (uv[..., 0] / np.maximum(z, 1e-9) - 0.5).astype(np.float32)
            y = (uv[..., 1] / np.maximum(z, 1e-9) - 0.5).astype(np.float32)
            dj = cv2.remap(depths[j], x, y, cv2.INTER_LINEAR, borderValue=0)
            vj = cv2.remap(valid[j].astype(np.uint8), x, y, cv2.INTER_NEAREST, borderValue=0) > 0
            # hidden behind something nearer in view j says nothing about this pixel
            can = vj & (z > 0) & (dj > z * (1 - 3 * tol))
            seen += can
            hidden += vj & (z > 0) & ~can
            yes += can & (np.abs(dj - z) < tol * z)
            r = dj / np.maximum(z, 1e-9)
            said.append(np.where(can & (np.abs(r - 1) < 4 * tol), r, np.nan).astype(np.float32))
        out.append(np.where(seen > 0, yes / np.maximum(seen, 1),
                            np.where(hidden > 0, 0.4, 1.0)))   # 0.4: perhaps a crevice, perhaps wrong
        better.append(d * np.nanmedian(np.stack(said), 0))
    return np.stack(out), np.stack(better).astype(np.float32)


def run_depth(views, idx, net=None):
    import torch
    from . import depth_model
    net = net or depth_model.load()
    try:
        while True:
            try:
                sub = [views[i] for i in idx]
                return idx, depth_model.predict(net, [v["image"] for v in sub], [v["K"] for v in sub],
                                                [v["w2c"] for v in sub], config.DEPTH_SIDE)
            except torch.cuda.OutOfMemoryError:
                if len(idx) <= 10:
                    raise
                keep = np.unique(np.linspace(0, len(idx) - 1, int(len(idx) * 0.75)).round().astype(int))
                idx = [idx[k] for k in keep]
                print(f"surface: graphics memory is short, using {len(idx)} views", flush=True)
            torch.cuda.empty_cache()
    finally:
        del net
        torch.cuda.empty_cache()


def run(job: Path) -> None:
    t0 = time.time()
    log = lambda msg: print(f"surface: {time.time() - t0:6.1f}s {msg}", flush=True)  # noqa: E731
    step = lambda p, msg: jobstore.write_progress(job, "surface", p, 1, msg)          # noqa: E731
    cams, views = load_views(job)
    idx = pick(views, config.DEPTH_VIEWS)
    if len(idx) < 4:
        raise ValueError("too few frames show the subject")
    step(0.03, f"measuring depth in {len(idx)} views")
    idx, (depths, conf, Ks) = run_depth(views, idx)
    log(f"depth for {len(idx)} views at {depths.shape[2]}x{depths.shape[1]}")

    w2cs = [views[i]["w2c"] for i in idx]
    depths, weights, slack, share = weigh(job, views, idx, depths, conf, Ks, agreement, log)
    step(0.35, "building the surface")
    v, f = surface.reconstruct(depths, weights, Ks, w2cs, config.SURFACE_RES // 2, config.SURFACE_FACES, slack)
    log("first surface")
    weights = surface.consensus(v, f, depths, weights, Ks, w2cs)
    v, f = surface.reconstruct(depths, weights, Ks, w2cs, config.SURFACE_RES, config.SURFACE_FACES,
                               slack,
                               progress=lambda p, m: step(0.35 + 0.25 * p, m))
    if len(f) < 500:
        raise ValueError("almost no surface came out of the depth maps")
    log(f"surface with {len(f)} triangles")

    step(0.6, "painting the surface")
    use = [x for x in views if x["share"] > 0.05]
    baked = surface.bake(
        v, f, [x["image"] for x in use], [x["mask"] for x in use], [x["K"] for x in use],
        [x["w2c"] for x in use], config.TEXTURE, [x["sharp"] for x in use],
        progress=lambda a, b: step(0.65 + 0.3 * a / b, f"painting from photo {a} of {b}"))
    log(f"texture from {len(use)} photos, {100 * baked[-1]:.1f}% of the surface seen")
    publish(job, cams, v, f, baked, len(idx), share)
    log("done")


def weigh(job: Path, views, idx, depths, conf, Ks, agree_fn, log):
    """Depth in the cameras' scale, and how far each pixel is to be trusted.
    Returns (depths, weights, slack, share of the surface the views agree on)."""
    sc = anchor_scale(job, views, idx, depths, Ks)
    log(f"scale spread {100 * np.std(sc / np.median(sc)):.2f}%")
    depths = depths * sc[:, None, None].astype(np.float32)
    w2cs = [views[i]["w2c"] for i in idx]
    h, w = depths.shape[1:]
    valid = np.stack([cv2.resize(views[i]["mask"], (w, h), interpolation=cv2.INTER_NEAREST) > 0 for i in idx])
    conf_ok = conf > min(MIN_CONF, float(np.percentile(conf[valid], 10)))
    valid &= np.stack([filled(c) for c in conf_ok & valid]) & (depths > 0)
    agree, better = agree_fn(depths, valid, Ks, w2cs)
    depths = agree_fn(better, valid, Ks, w2cs)[1]
    share = float((agree[valid] >= 0.5).mean())
    log(f"views agree on {100 * share:.1f}% of the surface")
    # A view taken while the mouth moved disagrees with the rest: let the steady ones decide
    steady = np.array([agree[k][valid[k]].mean() if valid[k].any() else 0 for k in range(len(idx))])
    steady = (steady / steady.max()) ** 4
    slack = 1 + 4 * np.maximum(np.clip((3.5 - conf) / 1.5, 0, 1), np.clip((0.7 - agree) / 0.4, 0, 1))
    weights = []
    for k in range(len(idx)):
        ok = valid[k] & (agree[k] > 0.25)
        cos = surface.view_cosine(depths[k], Ks[k])
        weights.append(surface.edge_weight(depths[k], ok) * (cos > 0.08) * cos
                       * np.clip(conf[k] - 1, 0.1, 9) * agree[k] * steady[k]
                       * surface.feather(ok, 0.06 * max(h, w)))
    return depths, weights, slack, share


def publish(job: Path, cams: dict, v, f, baked, n_views: int, share: float) -> None:
    """The model's files and its numbers."""
    vm, fi, uv, tex, seen = baked
    out, size = job / "out", len(tex)
    n = surface.vertex_normals(v, f)
    surface.write_glb(out / "mesh.glb", v[vm], fi, uv, tex, n[vm])
    xy = np.clip((uv * size).astype(int), 0, size - 1)
    rgb = np.zeros((len(v), 3), np.uint8)
    rgb[vm] = tex[xy[:, 1], xy[:, 0]][:, ::-1]
    surface.write_ply(out / "mesh.ply", v, f, rgb)

    lo, hi = np.percentile(v, 1, 0), np.percentile(v, 99, 0)
    pm = json.loads((out / "pose_metrics.json").read_text(encoding="utf-8"))
    pm.update({"trainer": "surface", "representation": "mesh", "triangles": int(len(f)),
               "depth_model": config.DA3_MODEL, "depth_views": n_views,
               "view_agreement": round(share, 3),
               "texture_seen": round(seen, 3), "scale_source": cams.get("scale_source"),
               "bbox_center": ((lo + hi) / 2).tolist(),
               "bbox_radius": float(np.linalg.norm(hi - lo) / 2)})
    (out / "metrics.json").write_text(json.dumps(pm, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    job = ap.parse_args().job
    try:
        run(job)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"ERROR: surface: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
