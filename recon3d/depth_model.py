"""Depth Anything 3 on a handful of posed views (GPU, ~9 GB for 36 views at 700 px).

All views go through the network together with their solved cameras, so the depth maps agree
with each other to a fraction of a percent. That agreement is what fuses into a clean surface.
"""
from __future__ import annotations

import contextlib
import functools
import sys

import cv2
import numpy as np
import torch

from . import config

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def _to_float(x):
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    return type(x)(_to_float(y) for y in x) if isinstance(x, (list, tuple)) else x


@contextlib.contextmanager
def _no_memory():
    """Builds a network without filling its billion parameters with random numbers first."""
    real = torch.linspace                     # its values are read while building
    torch.linspace = lambda *a, **k: real(*a, **{"device": "cpu", **k})
    try:
        with torch.device("meta"):
            yield
    finally:
        torch.linspace = real


def load():
    if str(config.DA3_SRC) not in sys.path:
        sys.path.insert(0, str(config.DA3_SRC))
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from safetensors import safe_open
    name = "-".join(config.DA3_MODEL.lower().split("-")[:2])     # DA3-GIANT-1.1 -> da3-giant
    cfg = load_config(MODEL_REGISTRY[name])
    for k in ("gs_head", "gs_adapter"):       # the splat branch is not used
        cfg.pop(k, None)
    with _no_memory():
        net = create_object(cfg).eval()
    # half precision for the transformer only; the depth head keeps full precision
    sd = {}
    with safe_open(str(config.DA3_WEIGHTS / "model.safetensors"), "pt", device="cuda") as fh:
        for key in fh.keys():
            k = key.removeprefix("model.")
            if not k.startswith("gs_"):
                v = fh.get_tensor(key)
                sd[k] = v.to(torch.bfloat16) if k.startswith("backbone.") and v.is_floating_point() else v
    missing, _ = net.load_state_dict(sd, strict=False, assign=True)
    bad = [k for k in missing if "output_conv2_aux" not in k]
    bad += [k for k, b in net.named_buffers() if b.is_meta]
    if bad:
        raise RuntimeError(f"depth model weights do not fit: {bad[:3]}")
    for k in missing:                         # an extra output nobody reads
        layer, _, what = k.rpartition(".")
        blank = torch.zeros(net.get_parameter(k).shape, device="cuda")
        setattr(net.get_submodule(layer), what, torch.nn.Parameter(blank, requires_grad=False))
    inner = net.backbone.forward
    net.backbone.forward = lambda *a, **k: _to_float(inner(*a, **{
        q: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v
        for q, v in k.items()}))
    # 4 views at a time instead of 8: with 8 the head filled 14 GB, Windows moved part of it to main
    # memory whenever other programs used the card too, and a 9 s step took up to 27 s
    net.head.forward = functools.partial(net.head.forward, chunk_size=4)
    return net


def predict(net, images, Ks, w2cs, side: int):
    """images: BGR uint8, undistorted, one size. Returns (depth, confidence, K per depth map);
    depth is up to one unknown scale."""
    xs, ks = [], []
    for im, K in zip(images, Ks):
        h, w = im.shape[:2]
        s = side / max(h, w)
        nw, nh = max(1, round(w * s / 14)) * 14, max(1, round(h * s / 14)) * 14
        x = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        xs.append((x[..., ::-1] / 255.0 - MEAN) / STD)
        k = np.array(K, float)
        k[0] *= nw / w
        k[1] *= nh / h
        ks.append(k)
    x = torch.tensor(np.stack(xs), dtype=torch.float32).permute(0, 3, 1, 2)[None].cuda()
    K = torch.tensor(np.stack(ks), dtype=torch.float32)[None].cuda()
    E = torch.tensor(np.stack(w2cs), dtype=torch.float64)[None]
    E = E @ torch.linalg.inv(E[:, :1])        # as the model was trained: first view is the
    E[..., :3, 3] /= torch.linalg.inv(E)[..., :3, 3].norm(dim=-1).median().clamp(min=1e-6)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        o = net(x, E.float().cuda(), K, [], False, False, "saddle_balanced")
    return (o["depth"][0].float().cpu().numpy(), o["depth_conf"][0].float().cpu().numpy(), np.stack(ks))
