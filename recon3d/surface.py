"""Depth maps + cameras -> one clean, textured surface mesh.

Used by stage_surface. Everything here works on plain arrays (no job folders), so it can be
tested on synthetic shapes:

  fuse()      truncated signed distance (TSDF) fusion of many depth maps on the GPU
  clean()     largest piece, small holes closed, light smoothing that keeps volume
  crop()      cut with a smooth outline instead of a ragged one
  bake()      UV atlas + texture: colour averaged over all views, fine detail from the best view
  write_glb() / write_ply()

Conventions: COLMAP/OpenCV cameras (x right, y down, z forward), w2c 4x4, K 3x3, with pixel
centres at +0.5. depth is z-depth, 0 = unknown.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# ---------- fusion ----------

def _grid(uv: torch.Tensor, w: int, h: int) -> torch.Tensor:
    return torch.stack([uv[..., 0] / w * 2 - 1, uv[..., 1] / h * 2 - 1], -1)


def edge_weight(depth: np.ndarray, valid: np.ndarray, rel: float = 0.03) -> np.ndarray:
    """1 on smooth surface, 0 next to a depth jump: pixels there mix two surfaces, and are
    what makes the 'curtains' between a lip and the teeth behind it."""
    k = np.ones((3, 3), np.uint8)
    far = np.where(valid, depth, 0).astype(np.float32)
    near = np.where(valid, depth, 1e9).astype(np.float32)
    jump = (cv2.dilate(far, k) - cv2.erode(near, k)) / np.maximum(depth, 1e-9)
    bad = ((jump > rel) & valid).astype(np.uint8)
    return (cv2.dilate(bad, k) == 0).astype(np.float32) * valid


def feather(valid: np.ndarray, width: float) -> np.ndarray:
    """Fades to almost nothing towards the edge of what a view saw. Without it the surface has a
    small step wherever one view ends and the others carry on."""
    d = cv2.distanceTransform(np.pad(valid.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return np.clip(d / width, 0.01, 1.0) * valid


def view_cosine(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Cosine between the surface normal and the ray to the camera, per pixel."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    p = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    p = cv2.GaussianBlur(p.astype(np.float32), (0, 0), 1.5)
    n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    r = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-12)
    return np.abs((n * r).sum(-1))


def fuse(depths, weights, Ks, w2cs, lo, hi, voxel: float, trunc: float,
         device: str = "cuda", min_weight: float = 0.0, slack=None):
    """slack: optional maps >= 1 that widen trunc where a view is unsure, so that views which
    disagree by more than trunc still average into one sheet instead of leaving several.
    Returns (sdf, weight) volumes as numpy, indexed [x, y, z], and voxel positions are
    lo + (i + 0.5) * voxel. sdf is in units of trunc, clamped to [-1, 1], +1 = free space."""
    dims = np.maximum(np.ceil((np.asarray(hi) - np.asarray(lo)) / voxel).astype(int), 2)
    nx, ny, nz = (int(d) for d in dims)
    tsdf = torch.ones((nx, ny, nz), device=device)
    wsum = torch.zeros((nx, ny, nz), device=device)
    ys = torch.arange(ny, device=device) + 0.5
    zs = torch.arange(nz, device=device) + 0.5
    gy, gz = torch.meshgrid(ys, zs, indexing="ij")
    lo_t = torch.tensor(np.asarray(lo), dtype=torch.float32, device=device)
    D = [torch.from_numpy(np.asarray(d, np.float32)).to(device) for d in depths]
    Wt = [torch.from_numpy(np.asarray(w, np.float32)).to(device) for w in weights]
    T = [None] * len(D) if slack is None else [
        torch.from_numpy(np.asarray(t, np.float32) * trunc).to(device) for t in slack]
    P = [torch.tensor(np.asarray(k) @ np.asarray(m)[:3], dtype=torch.float32, device=device)
         for k, m in zip(Ks, w2cs)]
    step = max(1, int(6_000_000 // (ny * nz)))
    for x0 in range(0, nx, step):
        xs = torch.arange(x0, min(nx, x0 + step), device=device) + 0.5
        pts = torch.stack([xs[:, None, None].expand(-1, ny, nz),
                           gy.expand(len(xs), -1, -1), gz.expand(len(xs), -1, -1)], -1) * voxel + lo_t
        num = torch.zeros(pts.shape[:-1], device=device)
        den = torch.zeros_like(num)
        for d, w, p, tr in zip(D, Wt, P, T):
            h_, w_ = d.shape
            cam = pts @ p[:, :3].T + p[:, 3]
            z = cam[..., 2]
            uv = cam[..., :2] / z.clamp(min=1e-6)[..., None]
            g = _grid(uv, w_, h_).view(1, len(xs), -1, 2)
            # Nearest for validity, bilinear for the value: a blend across an edge is not a depth
            ww = F.grid_sample(w[None, None], g, mode="nearest", align_corners=False)
            dd = F.grid_sample(d[None, None], g, mode="bilinear", align_corners=False)
            ww, dd = ww.view(z.shape), dd.view(z.shape)
            tt = trunc if tr is None else F.grid_sample(
                tr[None, None], g, mode="nearest", align_corners=False).view(z.shape).clamp(min=trunc)
            s = (dd - z) / tt
            ok = (ww > 0) & (z > 1e-6) & (s > -1)
            ww = torch.where(ok, ww, 0.0)
            # behind the surface the evidence fades out, so thin parts aren't eaten from behind
            ww = ww * (1 - (-s).clamp(0, 1) * 0.9)
            num += ww * s.clamp(max=1)
            den += ww
        good = den > min_weight
        tsdf[x0:x0 + len(xs)] = torch.where(good, num / den.clamp(min=1e-9), 1.0)
        wsum[x0:x0 + len(xs)] = den
    return tsdf.cpu().numpy(), wsum.cpu().numpy()


def smooth_volume(tsdf: np.ndarray, wsum: np.ndarray, sigma: float, device: str = "cuda"):
    """Weight-aware Gaussian smoothing of the distance field: removes the staircase and the
    grain of single views, without moving well-observed surface."""
    if sigma <= 0:
        return tsdf
    r = max(1, int(np.ceil(2.5 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=device, dtype=torch.float32) / sigma) ** 2)
    t = torch.from_numpy(tsdf).to(device)
    w = (torch.from_numpy(wsum).to(device) > 0).float()
    a, b = t * w, w
    for ax in range(3):
        shp = [1, 1, 1, 1, 1]
        shp[ax + 2] = -1
        pad = [0, 0, 0]
        pad[ax] = r
        a = F.conv3d(a[None, None], (k / k.sum()).view(shp), padding=pad)[0, 0]
        b = F.conv3d(b[None, None], (k / k.sum()).view(shp), padding=pad)[0, 0]
    out = torch.where(w > 0, a / b.clamp(min=1e-6), t)
    return out.cpu().numpy()


def diffuse(tsdf: np.ndarray, wsum: np.ndarray, min_weight: float, steps: int, device: str = "cuda"):
    """Grow the distance field into the unobserved gaps next to it (volumetric diffusion), so a
    crevice no camera could see closes with a smooth continuation of its two sides.
    Returns (field, known) where known also covers the grown voxels."""
    t = torch.from_numpy(tsdf).to(device)
    obs = torch.from_numpy(wsum).to(device) > min_weight
    known = obs.clone()
    t = torch.where(known, t, 0.0)
    for i in range(steps * 2):
        w = known.float()
        a = F.avg_pool3d((t * w)[None, None], 3, 1, 1)[0, 0]
        b = F.avg_pool3d(w[None, None], 3, 1, 1)[0, 0]
        grown = known | (b > 0.05) if i < steps else known
        t = torch.where(obs, t, torch.where(grown, a / b.clamp(min=1e-6), 0.0))
        known = grown
    return t.cpu().numpy(), known.cpu().numpy()


def sample(vol: np.ndarray, v, lo, voxel) -> np.ndarray:
    i = np.floor((v - np.asarray(lo)) / voxel).astype(int)
    i = np.clip(i, 0, np.array(vol.shape) - 1)
    return vol[i[:, 0], i[:, 1], i[:, 2]]


def drop_open_unseen(v, f, seen):
    """Remove invented surface that hangs off the edge; keep it where it bridges a gap."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    bad = ~seen
    g = f[bad[f].all(1)]
    if not len(g):
        return v, f
    e = np.concatenate([g[:, [0, 1]], g[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])),
                                             (len(v), len(v))), directed=False)
    rim = np.concatenate([np.asarray(lp) for lp in boundary_loops(f)] or [np.zeros(0, int)])
    hang = np.zeros(lab.max() + 1, bool)
    hang[lab[rim[bad[rim]]]] = True
    kill = bad & hang[lab]
    return compact(v, f[~kill[f].any(1)])


def even_rim(v, f, margin: float, smooth: int = 60):
    """Cut the outer edge back by about margin along a smooth line: no fringe, no steps."""
    from scipy.spatial import cKDTree
    loops = boundary_loops(f)
    if not loops:
        return v, f
    big = max(len(lp) for lp in loops)
    rim = np.concatenate([lp for lp in loops if len(lp) > 0.25 * big])
    d = np.minimum(cKDTree(v[rim]).query(v)[0], 4 * margin)
    d = smooth_field(f, len(v), d, smooth)
    if (d > margin).mean() < 0.3:
        return v, f
    v, f = cut(v, f, d - margin)
    return largest_piece(v, f)


def round_rim(v, f, bins: int = 120, spread_deg: float = 9.0):
    """Trim to a smooth oval-like outline: seen from inside the head, the edge becomes a slowly
    varying function of direction that never leaves the measured surface."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d
    loops = boundary_loops(f)
    if not loops:
        return v, f
    a = vertex_normals(v, f).mean(0)
    a /= np.linalg.norm(a) + 1e-12
    size = np.linalg.norm(np.percentile(v, 98, 0) - np.percentile(v, 2, 0))
    c = v.mean(0) - a * 0.45 * size
    e1 = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    d = v - c
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    phi = np.arccos(np.clip(d @ a, -1, 1))
    pos = ((np.arctan2(d @ e2, d @ e1) + np.pi) / (2 * np.pi) * bins) % bins
    rim = np.asarray(max(loops, key=len))
    lim = np.full(bins, np.nan)
    b = pos[rim].astype(int) % bins
    for i in np.unique(b):
        lim[i] = phi[rim[b == i]].min()
    ok = np.isfinite(lim)
    if ok.mean() < 0.5:      # not a cap around the axis: leave it
        return v, f
    lim = np.interp(np.arange(bins), np.nonzero(ok)[0], lim[ok], period=bins)
    k = spread_deg / 360 * bins
    lim = gaussian_filter1d(minimum_filter1d(lim, 2 * int(round(k)) + 1, mode="wrap"), k, mode="wrap")
    s = np.interp(pos, np.arange(bins) + 0.5, lim, period=bins) - phi
    if (s > 0).mean() < 0.6:  # the outline is too irregular to round without losing real surface
        return v, f
    return largest_piece(*cut(v, f, s))


def relax(v, f, amount, iters: int):
    """Laplacian smoothing scaled per vertex by amount (0 = fixed, 1 = free)."""
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
    A.data[:] = 1
    L = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    a = 0.6 * np.asarray(amount, float)[:, None]
    for _ in range(iters):
        v = v + a * (L @ v - v)
    return v


def reconstruct(depths, weights, Ks, w2cs, resolution: int = 640, faces: int = 80000,
                slack=None, progress=None, device: str = "cuda"):
    """Depth maps -> clean open surface (verts, faces). weights: 0 = ignore this pixel."""
    say = progress or (lambda *_: None)
    pts, px = [], []
    for d, w, K, E in zip(depths, weights, Ks, w2cs):
        v, u = np.nonzero(w > 0)
        if len(u) < 100:
            continue
        u, v = u[::29], v[::29]
        z = d[v, u]
        c = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        pts.append((c - E[:3, 3]) @ E[:3, :3])
        px.append(np.median(z) / K[0, 0])
    if not pts:
        raise ValueError("no usable depth")
    P = np.concatenate(pts)
    lo, hi = np.percentile(P, 0.3, 0), np.percentile(P, 99.7, 0)
    pad = 0.03 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    voxel = max((hi - lo).max() / resolution, 0.8 * float(np.median(px)))
    # keep the volume within a memory budget (cells x two float volumes)
    voxel = max(voxel, float((np.prod(hi - lo) / 2.2e8) ** (1 / 3)))
    say(0.0, "fusing depth")
    ts, ws = fuse(depths, weights, Ks, w2cs, lo, hi, voxel, 5 * voxel, device, slack=slack)
    if not (ws > 0).any():
        raise ValueError("no surface in the fused volume")
    mw = max(0.03 * float(np.percentile(ws[ws > 0], 25)), 1e-4)
    # Where the evidence is thin (deep in the mouth, a tongue that moved) smooth much more
    sure = 0.25 * float(np.median(ws[(ws > 0) & (np.abs(ts) < 0.5)]))
    thin = np.clip(1 - ws / sure, 0, 1)
    ts = smooth_volume(ts, ws, 1.0, device) * (1 - thin) + smooth_volume(ts, ws, 3.5, device) * thin
    ts, known = diffuse(ts, ws, mw, 5, device)   # pinholes; larger gaps get a membrane
    if device == "cuda":
        torch.cuda.empty_cache()
    say(0.5, "extracting the surface")
    v, f = extract(ts, known.astype(np.float32), lo, voxel, 0.5)
    v, f = largest_piece(v, f)
    v, f = drop_open_unseen(v, f, sample(ws, v, lo, voxel) > mw)
    v, f = largest_piece(v, f)
    v, f, _ = fill_holes(v, f)
    w = sample(ws, v, lo, voxel)
    weak = smooth_field(f, len(v), np.clip(1.3 - w / sure, 0, 1), 10)
    v = relax(taubin(v, f, 10), f, weak, 150)
    say(0.7, "trimming the edge")
    size = np.linalg.norm(np.percentile(v, 98, 0) - np.percentile(v, 2, 0))
    v, f = even_rim(v, f, 0.02 * size)
    v, f = round_rim(v, f)
    v, f = simplify(unfold(v, f), f, faces)
    v, f = largest_piece(v, f)
    v, f, _ = fill_holes(v, f)               # pinholes left by the simplifier
    v, f = heal(unfold(v, f), f)
    say(1.0, "surface ready")
    return v, f


def consensus(v, f, depths, weights, Ks, w2cs, tol: float = 0.012):
    """Weights again, now by how well each pixel fits a first surface. When a tongue or lip moved
    during the clip the depth maps hold several versions of it; one is kept, not a stack."""
    cast = Caster(v, f)
    out = []
    for d, w, K, E in zip(depths, weights, Ks, w2cs):
        m = cast.depth(K, E, d.shape[1], d.shape[0])
        off = np.where(m > 0, np.abs(d - m) / np.maximum(m, 1e-9), 0)
        fit = np.exp(-(off / tol) ** 2)
        out.append((w * np.where(fit > 0.02, fit, 0)).astype(np.float32))
    return out


def extract(tsdf, wsum, lo, voxel, min_weight: float):
    """Zero crossing -> (verts, faces), only where all corners of the cube were observed."""
    from skimage.measure import marching_cubes
    seen = wsum > min_weight
    m = seen.copy()
    for ax in range(3):  # a cube needs its +1 neighbours too
        m &= np.roll(seen, -1, ax)
    if not m.any() or tsdf[m].min() > 0:
        raise ValueError("no surface in the fused volume")
    v, f, _, _ = marching_cubes(tsdf, 0.0, mask=seen, gradient_direction="descent",
                                allow_degenerate=False)
    return (v + 0.5) * voxel + np.asarray(lo), f.astype(np.int64)


# ---------- mesh ----------

def compact(v, f):
    used = np.zeros(len(v), bool)
    used[f] = True
    return v[used], (np.cumsum(used) - 1)[f]


def largest_piece(v, f, keep_frac: float = 1.0):
    """Biggest connected piece (keep_frac < 1 also keeps others at least that fraction of it)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    n, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])),
                                             (len(v), len(v))), directed=False)
    size = np.bincount(lab[f[:, 0]], minlength=n)
    keep = size >= max(1, size.max() * keep_frac)
    return compact(v, f[keep[lab[f[:, 0]]]])


def taubin(v, f, iters: int):
    if iters <= 0:
        return v
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
    A.data[:] = 1
    L = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(iters):
        v = v + 0.5 * (L @ v - v)
        v = v - 0.53 * (L @ v - v)
    return v


def boundary_loops(f):
    """Vertex loops along edges that belong to one face only."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, 1)
    _, idx, cnt = np.unique(key[:, 0].astype(np.int64) * (int(f.max()) + 1) + key[:, 1],
                            return_index=True, return_counts=True)
    nxt: dict[int, list[int]] = {}
    for a, b in e[idx[cnt == 1]]:
        nxt.setdefault(int(a), []).append(int(b))
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, cur = [start], start
        while cur in nxt:
            n = nxt[cur].pop()
            if not nxt[cur]:
                del nxt[cur]
            if n == start:
                break
            loop.append(n)
            cur = n
        loops.append(loop)
    return loops


def fill_holes(v, f, max_share: float = 0.4):
    """Close every hole except the outer rim with a smooth membrane: rings of triangles from the
    hole's edge to its middle, relaxed until they continue the surface around them.
    Loops longer than max_share of the rim are another real edge, and stay open."""
    loops = sorted((lp for lp in boundary_loops(f) if len(lp) >= 3), key=len, reverse=True)
    nv, nf = [v], [f]
    count, n = len(v), 0
    for lp in loops[1:]:
        if len(lp) > max_share * len(loops[0]):
            continue
        ring = np.asarray(lp)
        mid = v[ring].mean(0)
        k = min(60, max(1, len(ring) // 6))
        for i in range(1, k):
            nv.append(v[np.asarray(lp)] + (mid - v[np.asarray(lp)]) * (i / k))
            new = np.arange(count, count + len(ring))
            a, b, c, d = ring, np.roll(ring, -1), new, np.roll(new, -1)
            nf += [np.stack([b, a, c], 1), np.stack([b, c, d], 1)]
            ring, count = new, count + len(ring)
        nv.append(mid[None])
        nf.append(np.stack([np.roll(ring, -1), ring, np.full(len(ring), count)], 1))
        count += 1
        n += 1
    if not n:
        return v, f, 0
    v2, f2 = np.concatenate(nv), np.concatenate(nf)
    return membrane(v2, f2, np.arange(len(v2)) >= len(v)), f2, n


def membrane(v, f, free):
    """Put the free vertices where each is the average of its neighbours, the rest fixed."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr()
    A.data[:] = 1
    L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()[free]
    out = v.copy()
    out[free] = splu(L[:, free].tocsc()).solve(-(L[:, ~free] @ v[~free]))
    return out


def folded(v, f, limit: float = 0.25):
    """Faces turned away from the surface around them."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20
    around = np.zeros_like(v)
    for i in range(3):
        np.add.at(around, f[:, i], fn)
    mean = smooth_field(f, len(v), around, 3)[f].mean(1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True) + 1e-20
    return (fn * mean).sum(1) < limit


def unfold(v, f, rounds: int = 12):
    """Iron out folded triangles."""
    for _ in range(rounds):
        bad = folded(v, f)
        if not bad.any():
            break
        m = np.zeros(len(v))
        m[f[bad]] = 1
        v = relax(v, f, np.clip(2 * smooth_field(f, len(v), m, 2), 0, 1), 8)
    return v


def heal(v, f, rounds: int = 4):
    """Cut out what ironing could not fix, with a little around it, and close the hole. Stops
    with the best version when a patch would fold again."""
    best = (int(folded(v, f, 0.0).sum()), v, f)
    for i in range(rounds):
        bad = folded(v, f, 0.0)
        if not bad.any():
            break
        m = np.zeros(len(v), bool)
        m[f[bad]] = True
        for _ in range(i):
            m[f[m[f].any(1)]] = True
        v, f = largest_piece(v, f[~m[f].any(1)])
        v, f, _ = fill_holes(v, f)
        v = unfold(v, f, 4)
        left = int(folded(v, f, 0.0).sum())
        if left < best[0]:
            best = (left, v, f)
    return best[1], best[2]


def cut(v, f, s):
    """Keep the part of the mesh where the per-vertex value s >= 0, slicing through triangles
    so the rim follows the zero line exactly instead of zig-zagging along triangle edges."""
    inside = s >= 0
    k = inside[f].sum(1)
    out = [f[k == 3]]
    new_v, cache = [], {}

    def mid(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            t = s[a] / (s[a] - s[b])
            cache[key] = len(v) + len(new_v)
            new_v.append(v[a] + t * (v[b] - v[a]))
        return cache[key]
    extra = []
    for tri in f[(k == 1) | (k == 2)]:
        ins = inside[tri]
        r = int(np.argmax(ins)) if ins.sum() == 1 else int(np.argmin(ins))
        a, b, c = (int(tri[(r + i) % 3]) for i in range(3))
        ab, ac = mid(a, b), mid(a, c)
        if ins.sum() == 1:
            extra.append((a, ab, ac))
        else:
            extra += [(ab, b, c), (ab, c, ac)]
    if extra:
        out.append(np.asarray(extra, np.int64))
    v2 = np.concatenate([v, np.asarray(new_v).reshape(-1, 3)])
    return compact(v2, np.concatenate(out))


def smooth_field(f, n, s, iters: int):
    """Diffuse per-vertex values over the mesh (for a rim without wiggles)."""
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    A.data[:] = 1
    L = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(iters):
        s = 0.5 * s + 0.5 * (L @ s)
    return s


def simplify(v, f, target: int):
    if len(f) <= target:
        return v, f
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),
                                  o3d.utility.Vector3iVector(f.astype(np.int32)))
    m = m.simplify_quadric_decimation(target, boundary_weight=3.0)
    m.remove_degenerate_triangles()
    m.remove_duplicated_triangles()
    m.remove_non_manifold_edges()
    return np.asarray(m.vertices), np.asarray(m.triangles).astype(np.int64)


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)


class Caster:
    """Depth of the mesh as each camera sees it."""

    def __init__(self, v, f):
        import open3d as o3d
        self.o3d = o3d
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(v, np.float32)),
                                 o3d.core.Tensor(np.asarray(f, np.uint32)))

    def depth(self, K, w2c, w: int, h: int) -> np.ndarray:
        v, u = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
        R, t = np.asarray(w2c)[:3, :3], np.asarray(w2c)[:3, 3]
        rays = np.concatenate([np.broadcast_to(-R.T @ t, d.shape), d @ R], -1).astype(np.float32)
        t_hit = self.scene.cast_rays(self.o3d.core.Tensor(rays))["t_hit"].numpy()
        return np.where(np.isfinite(t_hit), t_hit, 0).astype(np.float32)  # dirs have z = 1


# ---------- texture ----------

def ahead(fn, n: int, workers: int = 6):
    """fn(0), fn(1), ... in order, worked out a few at a time so memory stays small."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as pool:
        due = deque()
        for i in range(n):
            due.append(pool.submit(fn, i))
            if len(due) > workers:
                yield due.popleft().result()
        while due:
            yield due.popleft().result()


def unwrap(v, f, pieces: int = 50):
    """UV atlas -> (vertex index per new vertex, new faces, uv in [0, 1], y down). Charts cover at
    most 1/pieces of the surface: more is quicker, fewer leaves fewer seams."""
    import xatlas
    atlas = xatlas.Atlas()
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32), vertex_normals(v, f).astype(np.float32))
    co = xatlas.ChartOptions()
    co.max_iterations = 1       # more hardly changes the layout and takes minutes
    co.max_cost = 8.0          # fewer, larger charts: fewer seams
    co.normal_seam_weight = 1.0
    # Flattening one huge chart can take many minutes
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2
    co.max_chart_area = float(area) / pieces
    po = xatlas.PackOptions()
    po.padding = 4
    po.bilinear = True
    po.resolution = 2048
    atlas.generate(co, po)
    vm, fi, uv = atlas[0]
    return vm.astype(np.int64), fi.astype(np.int64), uv.astype(np.float64)


def raster_uv(uv, f, size: int):
    """Per texel: face index (-1 = empty) and barycentric coordinates."""
    import open3d as o3d
    p = np.concatenate([uv * size, np.zeros((len(uv), 1))], 1).astype(np.float32)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(p), o3d.core.Tensor(f.astype(np.uint32)))
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    rays = np.stack([x, y, np.full_like(x, -1), np.zeros_like(x), np.zeros_like(x),
                     np.ones_like(x)], -1)
    r = sc.cast_rays(o3d.core.Tensor(rays))
    face = r["primitive_ids"].numpy().astype(np.int64)
    face[~np.isfinite(r["t_hit"].numpy())] = -1
    bc = r["primitive_uvs"].numpy()
    return face, np.stack([1 - bc.sum(-1), bc[..., 0], bc[..., 1]], -1)


def bake(v, f, images, masks, Ks, w2cs, size: int = 2048, sharp=None, device: str = "cuda",
         detail_sigma: float = 6.0, progress=None, pieces: int = 50):
    """Texture from the photos. images: BGR uint8; masks: uint8, 0 = not this subject.

    Colour below detail_sigma pixels is averaged over every view that sees the point (no
    exposure seams, highlights fade). Finer detail comes from the few best views only (no
    ghosting from the pixel or two that a living face moves between frames).
    Returns (vertex map, faces, uv, texture BGR uint8, fraction of texels seen)."""
    vm, fi, uv = unwrap(v, f, pieces)
    face, bary = raster_uv(uv, fi, size)
    on = face >= 0
    tri = fi[face[on]]
    b = bary[on][..., None]
    vn = vertex_normals(v, f)
    P = torch.tensor((v[vm][tri] * b).sum(1), dtype=torch.float32, device=device)
    N = torch.tensor((vn[vm][tri] * b).sum(1), dtype=torch.float32, device=device)
    N = F.normalize(N, dim=1)
    sharp = np.ones(len(images)) if sharp is None else np.asarray(sharp, float)
    sharp = np.clip(sharp / np.median(sharp), 0.3, 2.0)
    cast = Caster(v, f)
    n = len(P)
    low = torch.zeros((n, 3), device=device)
    low_w = torch.zeros(n, device=device)
    hi_acc = torch.zeros((n, 3), device=device)
    hi_w = torch.zeros(n, device=device)
    K_TOP = 3
    top_w = torch.zeros((n, K_TOP), device=device)
    top_c = torch.zeros((n, K_TOP, 3), device=device)
    diag = float(np.linalg.norm(v.max(0) - v.min(0)))

    def prepare(i):
        """The processor's share of one photo: (detail and colour, depth and trust)."""
        im, m = images[i], masks[i]
        h, w = im.shape[:2]
        dm = cast.depth(Ks[i], w2cs[i], w, h)
        ok = ((m > 0) & (dm > 0)).astype(np.uint8)
        # stay away from the outline: a pixel there is part background
        inner = cv2.distanceTransform(np.pad(ok, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        far = cv2.dilate(dm, np.ones((5, 5), np.uint8))
        near = cv2.erode(np.where(dm > 0, dm, 1e9).astype(np.float32), np.ones((5, 5), np.uint8))
        step = cv2.dilate(((far - near) > 0.02 * diag).astype(np.uint8), np.ones((3, 3), np.uint8))
        inner = np.clip((inner - 2) / 12, 0, 1) * np.where(step > 0, 0.05, 1.0)
        x = im.astype(np.float32)
        ow = ok[..., None].astype(np.float32)   # blur inside the subject only
        bw = cv2.GaussianBlur(ow, (0, 0), detail_sigma)
        bl = cv2.GaussianBlur(x * ow, (0, 0), detail_sigma) / np.maximum(bw.reshape(h, w, 1), 1e-4)
        return np.concatenate([x - bl, bl], -1), np.stack([dm, inner.astype(np.float32)])

    for i, (maps, aux) in enumerate(ahead(prepare, len(images))):
        (h, w), K, E = images[i].shape[:2], Ks[i], w2cs[i]
        maps = torch.from_numpy(maps).to(device).permute(2, 0, 1)
        aux = torch.from_numpy(aux).to(device)
        R = torch.tensor(E[:3, :3], dtype=torch.float32, device=device)
        t = torch.tensor(E[:3, 3], dtype=torch.float32, device=device)
        Kt = torch.tensor(K, dtype=torch.float32, device=device)
        c = P @ R.T + t
        z = c[:, 2]
        uvp = (c @ Kt.T)[:, :2] / z.clamp(min=1e-6)[:, None]
        g = _grid(uvp, w, h).view(1, 1, -1, 2)
        a = F.grid_sample(aux[None], g, mode="bilinear", align_corners=False)[0, :, 0]
        cos = -(F.normalize(c, dim=1) * (N @ R.T)).sum(1)
        vis = (z > 0) & (a[0] > 0) & ((z - a[0]).abs() < 0.006 * diag) & (cos > 0.12)
        q = torch.where(vis, a[1] * cos.clamp(min=0) ** 2, 0.0)
        s = F.grid_sample(maps[None], g, mode="bicubic", align_corners=False)[0, :, 0].T
        wl = q + 1e-6 * vis
        low += wl[:, None] * s[:, 3:]
        low_w += wl
        res = float(K[0, 0]) / z.clamp(min=1e-6) * diag / 1000
        qh = (q * cos.clamp(min=0) ** 2 * res * float(sharp[i])).float()
        j = top_w.argmin(1)
        r = torch.arange(n, device=device)
        better = qh > top_w[r, j]
        top_w[r[better], j[better]] = qh[better]
        top_c[r[better], j[better]] = s[better, :3]
        if progress:
            progress(i + 1, len(images))
    wt = (top_w / top_w.max(1, keepdim=True).values.clamp(min=1e-9)) ** 8 * (top_w > 0)
    hi_acc = (top_c * wt[..., None]).sum(1) / wt.sum(1, keepdim=True).clamp(min=1e-9)
    seen = low_w > 0
    col = low / low_w.clamp(min=1e-9)[:, None] + hi_acc
    tex = np.zeros((size, size, 3), np.float32)
    good = np.zeros((size, size), bool)
    tex[on] = col.clamp(0, 255).cpu().numpy()
    good[on] = seen.cpu().numpy()
    return vm, fi, uv, pad_texture(tex, good), float(good.sum() / max(on.sum(), 1))


def pad_texture(tex: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Fill texels no camera saw, and the gaps between charts, from their nearest neighbours
    (push-pull pyramid), so no black shows through when the texture is minified."""
    levels = [(tex * good[..., None], good.astype(np.float32))]
    while min(levels[-1][1].shape) > 1:
        c, w = levels[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        c2 = cv2.resize(c, (w2, h2), interpolation=cv2.INTER_AREA)
        w3 = cv2.resize(w, (w2, h2), interpolation=cv2.INTER_AREA)
        c2 = np.where(w3[..., None] > 0, c2 / np.maximum(w3, 1e-6)[..., None], 0)
        w3 = (w3 > 0).astype(np.float32)
        levels.append((c2 * w3[..., None], w3))
    out = levels[-1][0]
    for c, w in reversed(levels[:-1]):
        up = cv2.resize(out, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = np.where(w[..., None] > 0, c, up)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------- files ----------

def write_glb(path: Path, v, f, uv, tex_bgr, normals) -> None:
    import trimesh
    from PIL import Image
    im = Image.fromarray(tex_bgr[..., ::-1])
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=93, subsampling=0)
    buf.seek(0)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(buf), metallicFactor=0.0,
                                              roughnessFactor=0.6, doubleSided=True)
    m = trimesh.Trimesh(v, f, vertex_normals=normals, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=np.stack([uv[:, 0], 1 - uv[:, 1]], 1),
                                                             material=mat))
    Path(path).write_bytes(m.export(file_type="glb", include_normals=True))


def write_ply(path: Path, v, f, rgb) -> None:
    n = len(v)
    vt = np.zeros(n, [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, k in enumerate("xyz"):
        vt[k] = v[:, i]
    for i, k in enumerate(("red", "green", "blue")):
        vt[k] = rgb[:, i]
    ft = np.zeros(len(f), [("n", "u1"), ("i", "<i4", (3,))])
    ft["n"] = 3
    ft["i"] = f
    head = ("ply\nformat binary_little_endian 1.0\ncomment recon3d surface\n"
            f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(head.encode("ascii"))
        fh.write(vt.tobytes())
        fh.write(ft.tobytes())
