"""The fast build's versions of the heavy steps in stage_surface and surface.

Same maths, but the arrays stay on the GPU from the depth maps to the last smoothing step. The
thorough build keeps its own CPU versions, so a change here can't alter it.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import surface


def _t(x, device="cuda"):
    return torch.as_tensor(np.asarray(x, np.float32), device=device)


# ---------- depth maps ----------

def agreement(depths, valid, Ks, w2cs, tol: float = 0.012, others: int = 10, device: str = "cuda"):
    """stage_surface.agreement on the GPU: (share of nearby views that agree, depths moved to
    the median of what those views say)."""
    D, V = _t(depths, device), _t(valid, device)
    K, E = _t(Ks, device), _t(w2cs, device)
    n, h, w = D.shape
    ctr = np.array([-m[:3, :3].T @ m[:3, 3] for m in w2cs])
    v, u = torch.meshgrid(torch.arange(h, device=device) + 0.5, torch.arange(w, device=device) + 0.5, indexing="ij")
    out, better = [], []
    for i in range(n):
        d = D[i]
        p = torch.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * d, (v - K[i, 1, 2]) / K[i, 1, 1] * d, d], -1)
        X = (p - E[i, :3, 3]) @ E[i, :3, :3]
        near = np.argsort(np.linalg.norm(ctr - ctr[i], axis=1))[1:others + 1]
        j = torch.as_tensor(near.copy(), device=device)
        q = torch.einsum("hwc,jrc->jhwr", X, E[j, :3, :3]) + E[j, None, None, :3, 3]
        z = q[..., 2]
        uv = torch.einsum("jhwc,jrc->jhwr", q, K[j])[..., :2] / z.clamp(min=1e-9)[..., None]
        g = surface._grid(uv, w, h)
        dj = F.grid_sample(D[j, None], g, mode="bilinear", align_corners=False)[:, 0]
        vj = F.grid_sample(V[j, None], g, mode="nearest", align_corners=False)[:, 0] > 0.5
        # hidden behind something nearer in view j says nothing about this pixel
        can = vj & (z > 0) & (dj > z * (1 - 3 * tol))
        seen = can.sum(0)
        hidden = (vj & (z > 0) & ~can).any(0)
        yes = (can & ((dj - z).abs() < tol * z)).sum(0)
        r = dj / z.clamp(min=1e-9)
        said = torch.where(can & ((r - 1).abs() < 4 * tol), r, torch.nan)
        said = torch.cat([torch.ones_like(d)[None], said])
        out.append(torch.where(seen > 0, yes / seen.clamp(min=1), torch.where(hidden, 0.4, 1.0)))
        # PyTorch's median is the lower of the two middle values, which pulls towards the camera
        better.append(d * (said.nanmedian(0).values - (-said).nanmedian(0).values) / 2)
    return torch.stack(out).cpu().numpy(), torch.stack(better).cpu().numpy()


# ---------- smoothing on a mesh ----------

class Neighbours:
    """Averages over the neighbours of each vertex."""

    def __init__(self, f, n: int, device: str = "cuda"):
        f = torch.as_tensor(np.asarray(f), dtype=torch.int64, device=device)
        a = torch.cat([f[:, 0], f[:, 1], f[:, 2]])
        b = torch.cat([f[:, 1], f[:, 2], f[:, 0]])
        key = torch.unique(torch.cat([a * n + b, b * n + a]))
        a, b = key // n, key % n
        deg = torch.bincount(a, minlength=n)
        self.f, self.n, self.device = f, n, device
        self.L = torch.sparse_csr_tensor(torch.cat([deg.new_zeros(1), deg.cumsum(0)]), b,
                                         1.0 / deg[a].double(), (n, n), dtype=torch.float64)

    def on(self, x):
        t = torch.as_tensor(x, dtype=torch.float64, device=self.device)
        return t[:, None] if t.ndim == 1 else t

    def taubin(self, v, iters: int):
        v = self.on(v)
        for _ in range(iters):
            v = v + 0.5 * (self.L @ v - v)
            v = v - 0.53 * (self.L @ v - v)
        return v

    def relax(self, v, amount, iters: int):
        v, a = self.on(v), 0.6 * self.on(amount)
        for _ in range(iters):
            v = v + a * (self.L @ v - v)
        return v

    def smooth(self, s, iters: int):
        s = self.on(s)
        for _ in range(iters):
            s = 0.5 * s + 0.5 * (self.L @ s)
        return s

    def folded(self, v, limit: float = 0.25):
        f = self.f
        fn = torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        fn = fn / (fn.norm(dim=1, keepdim=True) + 1e-20)
        around = torch.zeros_like(v)
        for i in range(3):
            around.index_add_(0, f[:, i], fn)
        mean = self.smooth(around, 3)[f].mean(1)
        mean = mean / (mean.norm(dim=1, keepdim=True) + 1e-20)
        return (fn * mean).sum(1) < limit

    def unfold(self, v, rounds: int = 12):
        v = self.on(v)
        for _ in range(rounds):
            bad = self.folded(v)
            if not bad.any():
                break
            m = torch.zeros(self.n, dtype=torch.float64, device=self.device)
            m[self.f[bad].ravel()] = 1
            v = self.relax(v, (2 * self.smooth(m, 2)).clamp(0, 1), 8)
        return v


# ---------- surface ----------

def fuse(D, W, P, T, lo, dims, voxel: float, trunc: float):
    """surface.fuse for tensors already on the GPU, with the volumes left there."""
    device = D.device
    nx, ny, nz = (int(d) for d in dims)
    h, w = D.shape[1:]
    tsdf = torch.ones((nx, ny, nz), device=device)
    wsum = torch.zeros((nx, ny, nz), device=device)
    gy, gz = torch.meshgrid(torch.arange(ny, device=device) + 0.5, torch.arange(nz, device=device) + 0.5, indexing="ij")
    lo_t = torch.as_tensor(np.asarray(lo, np.float32), device=device)
    maps = torch.stack([W, T], 1)
    step = max(1, int(8_000_000 // (ny * nz)))
    for x0 in range(0, nx, step):
        xs = torch.arange(x0, min(nx, x0 + step), device=device) + 0.5
        pts = torch.stack([xs[:, None, None].expand(-1, ny, nz), gy.expand(len(xs), -1, -1),
                           gz.expand(len(xs), -1, -1)], -1).reshape(-1, 3) * voxel + lo_t
        num = torch.zeros(len(pts), device=device)
        den = torch.zeros_like(num)
        for k in range(len(D)):
            cam = pts @ P[k, :, :3].T + P[k, :, 3]
            z = cam[:, 2]
            g = surface._grid(cam[:, :2] / z.clamp(min=1e-6)[:, None], w, h).view(1, 1, -1, 2)
            # Nearest for validity, bilinear for the value: a blend across an edge is not a depth
            ww, tt = F.grid_sample(maps[k][None], g, mode="nearest", align_corners=False)[0, :, 0]
            dd = F.grid_sample(D[k][None, None], g, mode="bilinear", align_corners=False)[0, 0, 0]
            s = (dd - z) / (tt * trunc).clamp(min=trunc)
            ok = (ww > 0) & (z > 1e-6) & (s > -1)
            # behind the surface the evidence fades out, so thin parts aren't eaten from behind
            ww = torch.where(ok, ww, 0.0) * (1 - (-s).clamp(0, 1) * 0.9)
            num += ww * s.clamp(max=1)
            den += ww
        shape = (len(xs), ny, nz)
        tsdf[x0:x0 + len(xs)] = torch.where(den > 0, num / den.clamp(min=1e-9), 1.0).view(shape)
        wsum[x0:x0 + len(xs)] = den.view(shape)
    return tsdf, wsum


def smooth_volume(t, w, sigma: float):
    r = max(1, int(np.ceil(2.5 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=t.device, dtype=torch.float32) / sigma) ** 2)
    k = k / k.sum()
    on = (w > 0).float()
    a, b = t * on, on
    for ax in range(3):
        shp, pad = [1] * 5, [0] * 3
        shp[ax + 2], pad[ax] = -1, r
        a = F.conv3d(a[None, None], k.view(shp), padding=pad)[0, 0]
        b = F.conv3d(b[None, None], k.view(shp), padding=pad)[0, 0]
    return torch.where(on > 0, a / b.clamp(min=1e-6), t)


def diffuse(t, w, min_weight: float, steps: int):
    obs = w > min_weight
    known = obs
    t = torch.where(known, t, 0.0)
    for i in range(steps * 2):
        k = known.float()
        a = F.avg_pool3d((t * k)[None, None], 3, 1, 1)[0, 0]
        b = F.avg_pool3d(k[None, None], 3, 1, 1)[0, 0]
        grown = known | (b > 0.05) if i < steps else known
        t = torch.where(obs, t, torch.where(grown, a / b.clamp(min=1e-6), 0.0))
        known = grown
    return t, known


def quantile(x, q: float) -> float:
    """torch.quantile refuses large inputs; a regular sample of them is as good."""
    return float(torch.quantile(x[::max(1, len(x) // 2_000_000)], q))


def reconstruct(depths, weights, Ks, w2cs, resolution: int, faces: int | None, slack, log=None,
                device: str = "cuda"):
    """surface.reconstruct with the volume and the smoothing on the GPU. faces None: a rough one
    to compare the depth maps with, neither trimmed nor simplified."""
    say = log or (lambda *_: None)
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
    voxel = max((hi - lo).max() / resolution, 0.8 * float(np.median(px)),
                float((np.prod(hi - lo) / 1.2e8) ** (1 / 3)))
    dims = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 2)
    proj = np.stack([np.asarray(k) @ np.asarray(m)[:3] for k, m in zip(Ks, w2cs)])
    ts, ws = fuse(_t(depths, device), _t(np.stack(weights), device), _t(proj, device), _t(slack, device),
                  lo, dims, voxel, 5 * voxel)
    on = ws[ws > 0]
    if not len(on):
        raise ValueError("no surface in the fused volume")
    mw = max(0.03 * quantile(on, 0.25), 1e-4)
    # Where the evidence is thin (deep in the mouth, a tongue that moved) smooth much more
    sure = 0.25 * quantile(ws[(ws > 0) & (ts.abs() < 0.5)], 0.5)
    thin = (1 - ws / sure).clamp(0, 1)
    ts = smooth_volume(ts, ws, 1.0) * (1 - thin) + smooth_volume(ts, ws, 3.5) * thin
    ts, known = diffuse(ts, ws, mw, 5)
    say(f"fused {dims.tolist()}")
    v, f = surface.extract(ts.cpu().numpy(), known.float().cpu().numpy(), lo, voxel, 0.5)
    ws = ws.cpu().numpy()
    del ts, known, thin, on
    say(f"extracted {len(f)} triangles")
    v, f = surface.largest_piece(v, f)
    v, f = surface.drop_open_unseen(v, f, surface.sample(ws, v, lo, voxel) > mw)
    v, f = surface.largest_piece(v, f)
    v, f, _ = surface.fill_holes(v, f)
    say("closed holes")
    nb = Neighbours(f, len(v), device)
    weak = nb.smooth(np.clip(1.3 - surface.sample(ws, v, lo, voxel) / sure, 0, 1), 10)
    v = nb.relax(nb.taubin(v, 10), weak, 150).cpu().numpy()
    say("smoothed")
    if faces is None:
        return v, f
    size = np.linalg.norm(np.percentile(v, 98, 0) - np.percentile(v, 2, 0))
    v, f = surface.even_rim(v, f, 0.02 * size)
    v, f = surface.round_rim(v, f)
    say("trimmed")
    v, f = surface.simplify(Neighbours(f, len(v), device).unfold(v).cpu().numpy(), f, faces)
    say("simplified")
    v, f = surface.largest_piece(v, f)
    v, f, _ = surface.fill_holes(v, f)               # pinholes left by the simplifier
    v, f = surface.heal(Neighbours(f, len(v), device).unfold(v).cpu().numpy(), f)
    say(f"surface with {len(f)} triangles")
    return v, f
