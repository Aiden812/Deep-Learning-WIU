"""stage_train — 3D Gaussian Splatting on the posed frames (gsplat backend).

Self-contained trainer (no dependency on gsplat's examples/ layout): stock 3DGS optimisation
with the original adaptive densification (clone/split/prune + opacity resets), a normalised
SSIM+L1 loss, and — only on the ARKit/LiDAR path — a log-depth loss against the recorded
depth maps, which is where LiDAR actually helps (it pulls geometry onto the wet teeth that
photo loss alone smears).

Outputs: out/model.ply (viewer-compatible 3DGS layout), out/depth/<stem>.npy (rendered depth
metres, float16, frame resolution), out/metrics.json.

RECON_TRAINER=brush runs Brush instead (pure-PyTorch fallback for machines where gsplat
wheels won't install); its ply columns get converted to the same layout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import colmap_io, config, jobstore

C0 = 0.2820947910873852
DEG = 3  # SH degree kept for the shipped .ply (45 f_rest floats, max viewer compatibility)


def inverse_sigmoid(x):
    return math.log(x / (1 - x))


def rgb2sh0(rgb):  # rgb in [0,1] -> DC band
    return (rgb - 0.5) / C0


def sh02rgb(sh):
    return sh * C0 + 0.5


# --------------------------------------------------------------------------- data

class SplatData:
    def __init__(self, job: Path):
        cams = colmap_io.read_cameras_json(job / "out" / "cameras.json")
        self.job, self.cams = job, cams
        import cv2
        from PIL import Image
        self.frames = []
        for f in cams["frames"]:
            im = Image.open(job / "frames" / f["file"]).convert("RGB")
            if (im.width, im.height) != (f["width"], f["height"]):
                f["width"], f["height"] = im.width, im.height
            self.frames.append({**f, "img": torch.from_numpy(
                np.asarray(im, dtype=np.float32) / 255.0).cuda(),
                "depth_gt": None})
        self.eval_idx = list(range(0, len(self.frames), 8))
        self.train_idx = [i for i in range(len(self.frames)) if i not in set(self.eval_idx)]
        if not self.train_idx:
            self.train_idx, self.eval_idx = self.eval_idx, []

    def gt_depth(self, frame):
        """Cached LiDAR depth (metres) upscaled to frame size, or None."""
        if "depth" not in frame:
            return None
        if frame["depth_gt"] is None:
            import cv2
            d = cv2.imread(str(self.job / "frames" / frame["depth"]), cv2.IMREAD_UNCHANGED)
            if d is None:
                return None
            d = d.astype(np.float32) / 1000.0
            d = cv2.resize(d, (frame["width"], frame["height"]), interpolation=cv2.INTER_NEAREST)
            frame["depth_gt"] = torch.from_numpy(d).cuda()
        return frame["depth_gt"]


def scene_scale(frames):
    from .geometry import cam_center
    c = np.array([cam_center(f["qvec"], f["tvec"]) for f in frames])
    if len(c) < 2:
        return 1.0
    far = np.max(np.linalg.norm(c - c.mean(0), axis=1))
    return float(max(far * 1.1, 0.1))


# --------------------------------------------------------------------------- model

class Splats:
    def __init__(self, pts: np.ndarray, cols: np.ndarray, ss: float):
        dev = "cuda"
        n = len(pts)
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        dist, _ = tree.query(pts, k=min(6, len(pts)))
        nn = dist[:, 1:].mean(1) if dist.shape[1] > 1 else np.full(n, 0.01)
        nn = np.clip(nn, 1e-5, None)
        self.means = torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32, device=dev))
        self.log_scales = torch.nn.Parameter(
            torch.tensor(np.log(np.repeat(nn[:, None], 3, 1)), dtype=torch.float32, device=dev))
        q = torch.randn(n, 4, device=dev)
        self.quats = torch.nn.Parameter(q / q.norm(dim=-1, keepdim=True))
        self.opacities = torch.nn.Parameter(
            torch.full((n, 1), inverse_sigmoid(0.1), device=dev))
        sh = torch.zeros(n, (DEG + 1) ** 2, 3, device=dev)
        sh[:, 0] = torch.tensor(rgb2sh0(cols.astype(np.float32)), device=dev)
        self.sh0 = torch.nn.Parameter(sh[:, :1])
        self.shN = torch.nn.Parameter(sh[:, 1:])
        self.scene_scale = ss
        self._build_optim()

    _LR = {"means": 1.6e-4, "log_scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}

    def _build_optim(self):
        groups = []
        for name in ("means", "log_scales", "quats", "opacities", "sh0", "shN"):
            lr = self._LR[name]
            if name == "means":
                lr *= self.scene_scale
            p = getattr(self, name)
            groups.append({"params": [p], "name": name, "lr": lr})
        self.optim = torch.optim.Adam(groups, eps=1e-15)
        # Densification replaces parameters; callers move Adam moments via
        # snapshot_adam()/restore_adam(keepmap).

    # state save/restore: Adam moments keyed by param-group name
    def snapshot_adam(self):
        out = {}
        for g in self.optim.param_groups:
            out[g["name"]] = {k: v.detach().clone() for k, v in
                              self.optim.state[g["params"][0]].items() if k != "step"}
        return out

    def restore_adam(self, snap, keep: torch.Tensor):
        for g in self.optim.param_groups:
            st = self.optim.state[g["params"][0]]
            old = snap[g["name"]]
            st["step"] = torch.tensor(0.0)
            for k, v in old.items():
                if len(v) == snap["_n"]:
                    st[k] = v[keep].contiguous()
                else:
                    st[k] = v

    def render(self, frame, sh_deg=DEG):
        from gsplat import rasterization
        from .geometry import w2c_matrix
        vm = torch.tensor(w2c_matrix(frame["qvec"], frame["tvec"]),
                          dtype=torch.float32, device="cuda")[None]
        K = torch.tensor([[frame["fx"], 0, frame["cx"]], [0, frame["fy"], frame["cy"]],
                          [0, 0, 1]], dtype=torch.float32, device="cuda")[None]
        colors = torch.cat([self.sh0, self.shN], dim=1)
        try:
            out = rasterization(self.means, F.normalize(self.quats, dim=-1),
                                torch.exp(self.log_scales), torch.sigmoid(self.opacities[:, 0]),
                                colors, vm, K, frame["width"], frame["height"], sh_degree=sh_deg,
                                near_plane=0.01, far_plane=10.0, render_mode="RGB+D")
        except TypeError:  # older gsplat without render_mode: ask for depth the 1.0 way
            out = rasterization(self.means, F.normalize(self.quats, dim=-1),
                                torch.exp(self.log_scales), torch.sigmoid(self.opacities[:, 0]),
                                colors, vm, K, frame["width"], frame["height"], sh_degree=sh_deg,
                                render_depth=True)
        render, alphas, info = out
        rgb, depth = render[0, ..., :3], (render[0, ..., 3] if render.shape[-1] == 4
                                          else info.get("depth", [None])[0])
        if isinstance(depth, torch.Tensor):
            depth = depth[0] if depth.ndim == 3 else depth
        return rgb, depth, info

    # -------- densification (original 3DGS rules, own optimizer-state surgery) --------

    def densify(self, info, thresh_grad=2e-4, thresh_big=0.01, prune_opa=5e-2,
                max_screen_size_frac=0.15):
        with torch.no_grad():
            n = self.means.shape[0]
            grads = self._grads / self._counts.clamp_min(1)
            gmask = (grads[:, 0] > thresh_grad) | (grads[:, 1] > thresh_grad)
            scale_max = torch.exp(self.log_scales).max(1).values
            scene = self.scene_scale
            do_clone = gmask & (scale_max < thresh_big * scene)
            do_split = gmask & (scale_max >= thresh_big * scene)
            opa = torch.sigmoid(self.opacities[:, 0])
            too_big = scale_max > max_screen_size_frac * 10 * scene
            keep = ~(opa < prune_opa) & ~too_big
            do_clone &= keep
            do_split &= keep
            n_new = int(do_clone.sum()) + 2 * int(do_split.sum())
            if n_new == 0 and keep.all():
                return False
            keep_idx = torch.nonzero(keep).flatten()

            def grow(t, clone_src, split_src, split_fn):
                if t.ndim == 1:
                    t = t[:, None]
                parts = [t[keep_idx]]
                if clone_src.any():
                    parts.append(t[clone_src[keep_idx]])
                if split_src.any():
                    s = t[split_src[keep_idx]]
                    parts.append(split_fn(s))
                    parts.append(split_fn(s))
                r = torch.cat(parts, 0)
                return r[:, 0] if r.shape[1] == 1 else r

            phi = 1 / 0.8
            new_means = grow(self.means.data, do_clone, do_split, lambda s: s)
            new_logs = grow(self.log_scales.data, do_clone, do_split,
                            lambda s: s - math.log(phi))
            new_quats = grow(self.quats.data, do_clone, do_split, lambda s: s)
            new_opa = grow(self.opacities.data, do_clone, do_split, lambda s: s)
            new_sh0 = grow(self.sh0.data, do_clone, do_split, lambda s: s)
            new_shN = grow(self.shN.data, do_clone, do_split, lambda s: s)

            # index map old -> new for Adam moment transfer (splits inherit the parent's)
            keepmap = torch.cat([keep_idx, torch.nonzero(do_clone).flatten(),
                                 torch.nonzero(do_split).flatten(),
                                 torch.nonzero(do_split).flatten()])

            snap = self.snapshot_adam()
            snap["_n"] = n
            self.means = torch.nn.Parameter(new_means)
            self.log_scales = torch.nn.Parameter(new_logs)
            self.quats = torch.nn.Parameter(new_quats)
            self.opacities = torch.nn.Parameter(new_opa)
            self.sh0 = torch.nn.Parameter(new_sh0)
            self.shN = torch.nn.Parameter(new_shN)
            self._build_optim()
            self.restore_adam(snap, keepmap)
            return True

    def reset_opacity(self):
        with torch.no_grad():
            n = self.opacities.shape[0]
            snap = self.snapshot_adam()
            snap["_n"] = n
            self.opacities = torch.nn.Parameter(
                torch.full_like(self.opacities, inverse_sigmoid(0.1)))
            self._build_optim()
            self.restore_adam(snap, torch.arange(n, device=self.opacities.device))

    def prepare_grads(self):
        n = self.means.shape[0]
        dev = self.means.device
        self._grads = torch.zeros(n, 2, device=dev)
        self._counts = torch.zeros(n, 1, device=dev)

    def accumulate(self, info):
        with torch.no_grad():
            m2 = info.get("means2d")
            if m2 is None or m2.grad is None:
                return
            g = m2.grad.squeeze(0)[..., :2].abs()          # (N,2) projected-pixel grads
            n = g.shape[0]
            radii = info.get("radii")
            if radii is not None:
                vis = (radii.squeeze(0) > 0).to(g.dtype)
                g = g * vis[:, None]
            else:
                vis = torch.ones(n, dtype=g.dtype, device=g.device)
            self._grads[:n] += g
            self._counts[:n, 0] += vis


# --------------------------------------------------------------------------- loss

class SSIM:
    """Standard 11x11 gaussian-window SSIM (1 - ssim is the 3DGS term)."""

    def __init__(self, device):
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        self.c1, self.c2 = c1, c2
        g = torch.tensor([math.exp(-(x - 5) ** 2 / (2 * 1.5 ** 2)) for x in range(11)],
                         device=device)
        self.win = (g / g.sum())[:, None] @ (g / g.sum())[None, :]

    def __call__(self, a, b):  # a,b: (H,W,3) in [0,1]
        a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
        pads = self.win.shape[-1] // 2
        mu_a = F.conv2d(F.pad(a, (pads,) * 4), self.win[None, None])
        mu_b = F.conv2d(F.pad(b, (pads,) * 4), self.win[None, None])
        va = F.conv2d(F.pad(a * a, (pads,) * 4), self.win[None, None]) - mu_a * mu_a
        vb = F.conv2d(F.pad(b * b, (pads,) * 4), self.win[None, None]) - mu_b * mu_b
        vab = F.conv2d(F.pad(a * b, (pads,) * 4), self.win[None, None]) - mu_a * mu_b
        l = ((2 * mu_a * mu_b + self.c1) * (2 * vab + self.c2)) / \
            ((mu_a ** 2 + mu_b ** 2 + self.c1) * (va + vb + self.c2))
        return l.mean()


# --------------------------------------------------------------------------- export

def save_ply_3dgs(path: Path, sp: Splats):
    with torch.no_grad():
        n = sp.means.shape[0]
        props = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
                 + [f"f_rest_{i}" for i in range(45)] + ["opacity"]
                 + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
        rec = np.zeros(n, dtype=[(p, "<f4") for p in props])
        m = sp.means.detach().cpu().numpy()
        for i, nm in enumerate("xyz"):
            rec[nm] = m[:, i]
        rec["f_dc_0"] = sp.sh0.detach().cpu().numpy()[:, 0, 0]
        rec["f_dc_1"] = sp.sh0.detach().cpu().numpy()[:, 0, 1]
        rec["f_dc_2"] = sp.sh0.detach().cpu().numpy()[:, 0, 2]
        rest = sp.shN.detach().cpu().numpy()          # (N, 45/3? bands, 3) -> (N,45) channel-major
        bands = rest.shape[1]
        flat = np.zeros((n, 45), np.float32)
        flat[:, : bands * 3] = rest.transpose(0, 2, 1).reshape(n, -1)
        for i in range(45):
            rec[f"f_rest_{i}"] = flat[:, i]
        rec["opacity"] = sp.opacities.detach().cpu().numpy()[:, 0]
        sc = sp.log_scales.detach().cpu().numpy()
        for i in range(3):
            rec[f"scale_{i}"] = sc[:, i]
        q = F.normalize(sp.quats.detach(), dim=-1).cpu().numpy()
        for i in range(4):
            rec[f"rot_{i}"] = q[:, i]
    header = ("ply\nformat binary_little_endian 1.0\ncomment 3DGS recon3d\n"
              f"element vertex {n}\n" + "".join(f"property float {p}\n" for p in props)
              + "end_header\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


# --------------------------------------------------------------------------- main

def train_gsplat(job: Path) -> int:
    try:
        from gsplat import rasterization  # noqa: F401  (probe early: wheel works?)
        from gsplat.cuda import _backend as _gb
        if getattr(_gb, "_C", None) is None:  # import ok but extension disabled (needs nvcc)
            raise RuntimeError("gsplat CUDA extension is disabled (prebuilt wheel not "
                               "loadable on this GPU/torch pair and no CUDA toolkit to JIT)")
    except (ImportError, RuntimeError) as e:
        print(f"WARN: train: gsplat not usable: {e} — auto-falling back to Brush",
              file=sys.stderr)
        return 2
    torch.manual_seed(0)
    np.random.default_rng(0)
    data = SplatData(job)
    pose_metrics = json.loads((job / "out" / "pose_metrics.json").read_text(encoding="utf-8"))
    pts, cols = colmap_io.read_points_ply(job / "out" / "points.ply")
    if len(pts) > config.INIT_POINTS:
        keep = np.random.default_rng(0).choice(len(pts), config.INIT_POINTS, replace=False)
        pts, cols = pts[keep], cols[keep]
    ss = scene_scale([data.frames[i] for i in data.train_idx])
    sp = Splats(pts, cols, ss)
    ssim = SSIM("cuda")

    iters = config.ITERS
    dens_start, dens_stop, dens_every = 500, min(15000, iters // 2), 100
    reset_every = 3000
    t0 = time.time()
    sp.prepare_grads()
    rng = np.random.default_rng(0)
    for step in range(iters):
        fi = int(rng.choice(data.train_idx))
        frame = data.frames[fi]
        rgb, depth, info = sp.render(frame)
        if info.get("means2d") is not None:
            info["means2d"].retain_grad()
        gt = frame["img"]
        l1 = F.l1_loss(rgb.clamp(0, 1), gt)
        loss = 0.8 * l1 + 0.2 * (1 - ssim(rgb.clamp(0, 1), gt))
        if depth is not None and pose_metrics["backend"] == "arkit":
            dgt = data.gt_depth(frame)
            if dgt is not None:
                ok = torch.isfinite(dgt) & (dgt > 0.02) & (dgt < 2.0) & (depth > 0.001)
                if ok.sum() > 500:
                    loss = loss + config.DEPTH_LOSS * F.l1_loss(
                        torch.log(depth[ok].clamp_min(1e-4)), torch.log(dgt[ok]))
        for o in sp.optim.param_groups:
            o["params"][0].grad = None
        loss.backward()
        sp.accumulate(info)
        sp.optim.step()
        if dens_start <= step < dens_stop and step % dens_every == dens_every - 1:
            sp.densify(info)
            sp.prepare_grads()
        if step < dens_stop and step > 0 and step % reset_every == 0:
            sp.reset_opacity()
            sp.prepare_grads()
        if step % 1000 == 0 or step == iters - 1:
            jobstore.write_progress(job, "train", step + 1, iters,
                                    f"loss {loss.item():.3f}, {sp.means.shape[0]//1000}k gaussians")
    with torch.no_grad():
        errs = []
        for fi in (data.eval_idx or data.train_idx[:1]):
            rgb, _, _ = sp.render(data.frames[fi])
            errs.append(F.mse_loss(rgb.clamp(0, 1), data.frames[fi]["img"]).item())
        psnr = -10 * math.log10(np.mean(errs)) if errs else None

        jobstore.write_progress(job, "train", iters, iters, "exporting model.ply + depth")
        save_ply_3dgs(job / "out" / "model.ply", sp)
        for frame in data.frames:
            _, depth, _ = sp.render(frame)
            stem = Path(frame["file"]).stem
            if depth is not None:
                np.save(job / "out" / "depth" / f"{stem}.npy",
                        depth.float().cpu().numpy().astype(np.float16))
        metrics = dict(pose_metrics)
        m = sp.means.detach().cpu().numpy()
        bc = (m.min(0) + m.max(0)) / 2
        metrics.update({"trainer": "gsplat", "iters": iters,
                        "n_gaussians": int(sp.means.shape[0]), "holdout_psnr": round(psnr, 2)
                        if psnr else None, "train_s": round(time.time() - t0, 1),
                        "bbox_center": [float(x) for x in bc],
                        "bbox_radius": float(np.linalg.norm((m.max(0) - m.min(0)) / 2) or 0.1)})
        (job / "out" / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    return 0


def _prepare_brush_data(job: Path) -> Path:
    """Brush expects <data_path>/images + <data_path>/sparse/0 (text or binary COLMAP).
    Lay that out from what stage_poses wrote, hardlinking frames where possible."""
    import os
    import shutil
    data = job / "out" / "brush_data"
    (data / "images").mkdir(parents=True, exist_ok=True)
    (data / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    cams = json.loads((job / "out" / "cameras.json").read_text(encoding="utf-8"))
    for fr in cams["frames"]:
        src, dst = job / "frames" / fr["file"], data / "images" / fr["file"]
        if src.exists() and not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
    for f in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copyfile(job / "out" / "colmap" / f, data / "sparse" / "0" / f)
    return data


def _run_brush(cmd: list, cwd: str) -> int:
    """Run a brush command; the iteration-count flag name differs between brush versions,
    so on failure retry once with any iterations flag (and its value) dropped."""
    import subprocess
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode == 0:
        return 0
    drop = {"--num_iterations", "--num-iterations", "--config.num_iterations"}
    bare, skip = [], 0
    for i, a in enumerate(cmd):
        if skip:
            skip = 0
            continue
        if a in drop:
            skip = 1
            continue
        bare.append(a)
    return r.returncode if bare == cmd else subprocess.run(bare, cwd=cwd).returncode


def train_brush(job: Path) -> int:
    """Fallback trainer for machines where gsplat won't run (e.g. RTX 50-series, no
    matching gsplat wheel): Brush trains from the same COLMAP poses and exports
    splats.ply whose columns get mapped to the 3DGS layout. Brush has no per-frame depth
    export — the LiDAR path falls back to recorded depth maps in stage_lift when
    depth/*.npy is missing."""
    import importlib.util
    import shutil
    out = job / "out"
    brush_out = out / "brush"
    brush_out.mkdir(exist_ok=True)
    data = _prepare_brush_data(job)
    ply_out = brush_out / "splats.ply"
    cands = []
    if config.BRUSH_EXE.exists():  # universal prebuilt CLI (recon3d/tools/get_brush.py)
        cands.append([str(config.BRUSH_EXE), str(data), "--total-steps", str(config.ITERS),
                      "--export-path", str(brush_out)])
    scripts = Path(sys.executable).parent
    if importlib.util.find_spec("brush") is not None:  # old python wheel (google-research)
        cands.append([sys.executable, "-m", "brush.main", "train", "--data_path", str(data),
                      "--result_dir", str(brush_out), "--num_iterations", str(config.ITERS)])
    if not cands:
        print("ERROR: train: neither gsplat nor brush usable — run "
              "`python -m recon3d.tools.get_brush` (see recon3d/README.md)", file=sys.stderr)
        return 1
    for cmd in cands:
        if _run_brush(cmd, str(config.REPO)) == 0:
            break
    plies = sorted(brush_out.rglob("*.ply"), key=lambda p: p.stat().st_size, reverse=True)
    if not plies:
        print("ERROR: train: brush exited without writing a .ply (see logs)", file=sys.stderr)
        return 1
    rec = _brush_ply_to_3dgs(plies[0], out / "model.ply")
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], 1)
    mn, mx = xyz.min(0), xyz.max(0)
    pm = json.loads((out / "pose_metrics.json").read_text(encoding="utf-8"))
    pm.update({"trainer": "brush", "iters": config.ITERS, "n_gaussians": int(len(rec)),
               "holdout_psnr": None, "train_s": None,
               "bbox_center": [float(x) for x in (mn + mx) / 2],
               "bbox_radius": float(np.linalg.norm((mx - mn) / 2) or 0.1)})
    (out / "metrics.json").write_text(json.dumps(pm, indent=1), encoding="utf-8")
    return 0


def _brush_ply_to_3dgs(src: Path, dst: Path, prune_min_alpha: float = 0.12):
    def _read(p):
        with open(p, "rb") as f:
            n = 0
            props = []
            while True:
                line = f.readline().decode("ascii").strip()
                if line.startswith("element vertex"):
                    n = int(line.split()[-1])
                elif line.startswith("property"):
                    props.append((line.split()[2], {"float": "<f4", "uchar": "u1"}[line.split()[1]]))
                elif line == "end_header":
                    break
            return np.frombuffer(f.read(n * np.dtype(props).itemsize),
                                 dtype=np.dtype(props), count=n)
    d = _read(src)
    n = len(d)
    props = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(45)] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    rec = np.zeros(n, dtype=[(p, "<f4") for p in props])
    names = set(d.dtype.names)

    def cols(prefix, k, zero_if_missing=False):
        if zero_if_missing and f"{prefix}_0" not in names:
            return np.zeros((n, k), np.float32)  # e.g. Spirula SH-0 export: bands stay 0
        return np.stack([d[f"{prefix}_{i}"] for i in range(k)], 1)

    def put(arr, prefix, k):
        for i in range(k):
            rec[f"{prefix}_{i}"] = arr[:, i]

    if "x" in names:  # Brush >=0.3 exports the standard 3DGS column set: near copy
        xyz = np.stack([d["x"], d["y"], d["z"]], 1)
        for i, f in enumerate(("x", "y", "z")):
            rec[f] = xyz[:, i]
        put(cols("f_dc", 3), "f_dc", 3)
        put(cols("f_rest", 45, zero_if_missing=True), "f_rest", 45)
        rec["opacity"] = d["opacity"]
        put(cols("scale", 3), "scale", 3)
        put(cols("rot", 4), "rot", 4)
    else:  # older brush naming (centers_/scales_/quaternions_/sh_)
        xyz = cols("centers", 3)
        for i, f in enumerate(("x", "y", "z")):
            rec[f] = xyz[:, i]
        sc = cols("scales", 3)
        put(np.log(np.clip(sc, 1e-7, None)) if (sc > 0).all() else sc, "scale", 3)
        q = cols("quaternions", 4)
        put(q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None), "rot", 4)
        opa = d["opacity"] if "opacity" in names else cols("opacity", 1)[:, 0]
        rec["opacity"] = opa if (opa.min() < 0 or opa.max() > 1) else np.log(
            np.clip(opa, 1e-6, 1 - 1e-6) / (1 - np.clip(opa, 1e-6, 1 - 1e-6)))
        sh = cols("sh", sum(nm.startswith("sh_") for nm in names))
        put(sh[:, :3], "f_dc", 3)
        rest = sh[:, 3:].reshape(n, -1, 3).transpose(0, 2, 1).reshape(n, -1) \
            if sh.shape[1] > 3 else np.zeros((n, 0), np.float32)
        flat = np.zeros((n, 45), np.float32)
        flat[:, : rest.shape[1]] = rest
        put(flat, "f_rest", 45)
    if prune_min_alpha:
        # post-prune translucent haze: MCMC trainers keep a large low-alpha fog shell
        # around dynamic scenes; dropping it makes the model legible and 3-4x faster
        # to load. Skipped when it would gut the model (kept < 10% of splats).
        a = 1.0 / (1.0 + np.exp(-np.clip(rec["opacity"], -30.0, 30.0)))
        keep = a >= prune_min_alpha
        if keep.sum() >= 0.10 * n:
            rec = rec[keep]
            n = int(keep.sum())
            print(f"train: haze-pruned {len(keep)} -> {n} splats (alpha >= {prune_min_alpha})",
                  file=sys.stderr)
    header = ("ply\nformat binary_little_endian 1.0\ncomment 3DGS recon3d\n"
              f"element vertex {n}\n" + "".join(f"property float {p}\n" for p in props)
              + "end_header\n")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())
    return rec


def train_spirula(job: Path) -> int:
    """Preferred trainer on GPUs where the gsplat CUDA wheel can't run: Spirula Studio is a
    single Vulkan binary (recon3d/bin/spirula/spirula.exe) that reads the same COLMAP layout
    and exports a standard-3DGS .ply. Its --distraction-robustness / --floater-suppression /
    --alpha-reg-weight knobs are what we use against the moving, wet intraoral scene. Like
    brush it exports no per-frame depth, so stage_lift falls back to recorded ARKit depth."""
    import subprocess
    out = job / "out"
    spir_out = out / "spirula"
    spir_out.mkdir(exist_ok=True)
    data = _prepare_brush_data(job)  # identical COLMAP images/ + sparse/0 layout
    # Mouth-only reconstruction (user request): every frame gets a mouth mask
    # (MediaPipe + optical-flow interpolation), black is trained as empty space,
    # so the splat spends 100% of its capacity inside the mouth. Opt out with
    # RECON_MOUTH_ONLY=0.
    if os.environ.get("RECON_MOUTH_ONLY", "1") == "1":
        masks_dir = data / "masks"
        n_img = sum(1 for p in data.glob("images/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not (masks_dir.exists() and len(list(masks_dir.glob("*.png"))) >= n_img):
            subprocess.run([sys.executable, "-m", "recon3d.tools.make_mouth_masks", str(data)],
                           capture_output=True, cwd=str(config.REPO))
    cmd = [str(config.SPIRULA_EXE), "train", config.SPIRULA_PRESET, "--data", str(data),
           "--output-dir-prefix", str(spir_out), "--output-dir-name", "run",
           "--num-iterations", str(config.ITERS),
           "--primitive", config.SPIRULA_PRIMITIVE,
           "--distraction-robustness", "strong",
           "--floater-suppression", "strong",
           "--densify-score-mode", "median",
           "--alpha-reg-weight", "0.05",
           "--max-screen-size", "0.1",
           "--depth-distortion-reg", "1.0",
           "--normal-distortion-reg", "1.0",
           "--accept-license", "birefnet=yes",
           "--cache-images", "cpu"]
    if any((data / "masks").glob("*.png")):
        # black (background) pixels are TRAINED AS EMPTY SPACE, not just ignored
        cmd += ["--mask-mode", "segment", "--apply-loss-for-mask", "1"]
    # spirula finishes with "Training complete. Viewer still running -- press Ctrl-C",
    # so a plain subprocess.run would hang until the orchestrator timeout kills us and
    # orphan the spirula.exe (which would keep holding the GPU). Watch for the final
    # run.json, then terminate the process ourselves.
    subprocess.run(["taskkill", "/F", "/IM", "spirula.exe"], capture_output=True)  # stale orphans
    marker = spir_out / "run" / "run.json"
    marker.unlink(missing_ok=True)  # stale run.json from a prior attempt would false-complete
    # stdin must be a live PIPE, never DEVNULL: spirula's "press Ctrl-C" watcher treats
    # stdin EOF as Ctrl-C and shuts training down a minute after step 1 (observed).
    proc = subprocess.Popen(cmd, cwd=str(config.REPO), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            env=config.spirula_env())

    step_re = re.compile(r"step\s+(\d+)/(\d+)")
    eta_re = re.compile(r"ETA\s+(\d+:\d+:\d+)")
    psnr_re = re.compile(r"psnr=([\d.]+)")

    def _tee():
        # forward every line to our stdout (the orchestrator's stage log) and mirror
        # spirula's own step counter into progress.json so the UI can show a real bar
        last = -10_000
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            m = step_re.search(line)
            if m:
                step, tot = int(m[1]), int(m[2])
                em, pm = eta_re.search(line), psnr_re.search(line)
                msg = f"{step // 1000}k / {tot // 1000}k steps"
                if pm:
                    msg += f", psnr {pm[1]}"
                if em:
                    msg += f", {em[1]} left"
                if step - last >= 500 or step >= tot:
                    jobstore.write_progress(job, "train", step, tot, msg)
                    last = step

    threading.Thread(target=_tee, daemon=True).start()

    def _spir_done() -> bool:
        # run.json is written at START with status "running" and rewritten on
        # completion ("completed"/"failed"/...). Treating mere existence as done
        # killed every in-pipeline run ~10 s after step 1 — check the status field.
        try:
            st = json.loads(marker.read_text(encoding="utf-8")).get("status")
        except Exception:
            return False  # file being rewritten mid-poll
        return st in ("completed", "failed", "error", "stopped", "interrupted")
    deadline = time.time() + max(900.0, config.ITERS / 30000 * 14400)  # 4 h per 30k iters (medium/full-res ~3.7 h)
    while proc.poll() is None:
        time.sleep(5)
        if marker.exists() and _spir_done():
            time.sleep(5)  # let the ply/tar flush
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        if time.time() > deadline:
            proc.kill()
            print("ERROR: train: spirula exceeded its iteration deadline", file=sys.stderr)
            break
    plies = sorted((p for p in spir_out.rglob("*.ply") if not p.name.endswith(".tar")),
                   key=lambda p: p.stat().st_size, reverse=True)
    if not plies:
        print("ERROR: train: spirula exited without writing a .ply (see logs)", file=sys.stderr)
        return 1
    rec = _brush_ply_to_3dgs(plies[0], out / "model.ply")
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], 1)
    mn, mx = xyz.min(0), xyz.max(0)
    pm = json.loads((out / "pose_metrics.json").read_text(encoding="utf-8"))
    pm.update({"trainer": "spirula", "iters": config.ITERS, "n_gaussians": int(len(rec)),
               "holdout_psnr": None, "train_s": None,
               "bbox_center": [float(x) for x in (mn + mx) / 2],
               "bbox_radius": float(np.linalg.norm((mx - mn) / 2) or 0.1)})
    (out / "metrics.json").write_text(json.dumps(pm, indent=1), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, type=Path)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("ERROR: train: no CUDA device — recon training needs the RTX GPU",
              file=sys.stderr)
        return 1
    if config.TRAINER == "spirula":
        return train_spirula(args.job)
    if config.TRAINER == "brush":
        return train_brush(args.job)
    rc = train_gsplat(args.job)
    if rc == 2:  # gsplat wheel/GPU mismatch (e.g. Blackwell): spirula > brush, same contract
        if config.SPIRULA_EXE.exists():
            return train_spirula(args.job)
        return train_brush(args.job)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
