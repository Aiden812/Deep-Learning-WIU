"""warm_up — gets the graphics card's driver ready for the fast build, ahead of time.

The driver converts PyTorch's kernels for the exact card the first time they are used, which adds
about 20 s to a build. It keeps the result (config.CUDA_CACHE), but only about 200 MB per process
of the more than 1 GB there is, so the first several builds would all be slow. orchestrator.warm()
runs these two parts instead, as often as it takes, while the server has nothing to build.

python -m recon3d.warm_up --part build      (recon venv)
python -m recon3d.warm_up --part detect     (server python)
"""
from __future__ import annotations

import argparse

import numpy as np


def ball(yaw: float, w: int, h: int):
    """A ball seen from 4 units away: (depth, K, w2c, picture)."""
    f = 1.4 * max(w, h)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    E = np.eye(4)
    E[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    E[2, 3] = 4.0
    y, x = np.mgrid[0:h, 0:w]
    ray = np.stack([(x + 0.5 - w / 2) / f, (y + 0.5 - h / 2) / f, np.ones((h, w))], -1)
    a, b = (ray ** 2).sum(-1), -8.0 * ray[..., 2]
    disc = b * b - 4 * a * 15.0
    depth = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), 0).astype(np.float32)
    p = (ray * depth[..., None] - E[:3, 3]) @ E[:3, :3]
    im = np.clip(127 + 60 * np.sin(9 * p) + 40 * np.sin(31 * p[..., [1, 2, 0]]), 0, 255)
    return depth, K, E, (im * (depth > 0)[..., None]).astype(np.uint8)


def build() -> None:
    from . import config, depth_model, quick, stage_fast, surface
    rng = np.random.default_rng(0)
    stage_fast.match([rng.integers(0, 255, (3000, 128), dtype=np.uint8) for _ in range(3)], [(0, 1), (1, 2)])
    net = depth_model.load()
    side = config.DEPTH_SIDE
    short = round(side * 9 / 16 / 14) * 14
    for n, w, h in ((config.DEPTH_VIEWS, side, short), (config.DEPTH_VIEWS - 3, short, side)):
        D, K, E, ims = zip(*(ball(a, w, h) for a in np.linspace(-40, 40, n)))
        depth_model.predict(net, ims, K, E, side)
    del net
    import torch
    torch.cuda.empty_cache()
    D = np.stack(D)
    D = np.where(D > 0, D * (1 + rng.normal(0, 0.002, D.shape)), 0).astype(np.float32)
    quick.agreement(D, D > 0, K, E)
    W = np.stack([surface.edge_weight(d, d > 0) * (surface.view_cosine(d, k) > 0.2) for d, k in zip(D, K)])
    W = W.astype(np.float32)
    slack = np.ones_like(D)
    v, f = quick.reconstruct(D, W, K, E, config.SURFACE_RES * 3 // 4, None, slack)
    W = surface.consensus(v, f, D, W, K, E)
    v, f = quick.reconstruct(D, W, K, E, config.SURFACE_RES, config.SURFACE_FACES, slack)
    surface.bake(v, f, ims, [(d > 0).astype(np.uint8) * 255 for d in D], K, E, config.TEXTURE, [1.0] * len(D),
                 pieces=200)


def detect() -> None:
    from PIL import Image

    from .stage_detect import load_demo
    demo = load_demo()
    for size in ((960, 540), (540, 960), (960, 720), (720, 960)):
        demo.DETECTOR(Image.fromarray(np.random.default_rng(0).integers(0, 255, (*size, 3), dtype=np.uint8)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("build", "detect"))
    {"build": build, "detect": detect}[ap.parse_args().part]()
