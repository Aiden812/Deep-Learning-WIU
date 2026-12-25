"""Depth Anything 3 on a handful of posed views (GPU, ~10 GB for 36 views at 728 px).

All views go through the network together with their solved cameras, so the depth maps agree
with each other to a fraction of a percent. That agreement is what fuses into a clean surface.
"""
from __future__ import annotations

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


def load():
    if str(config.DA3_SRC) not in sys.path:
        sys.path.insert(0, str(config.DA3_SRC))
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    from safetensors.torch import load_file
    name = "-".join(config.DA3_MODEL.lower().split("-")[:2])     # DA3-GIANT-1.1 -> da3-giant
    cfg = load_config(MODEL_REGISTRY[name])
    for k in ("gs_head", "gs_adapter"):       # the splat branch is not used
        cfg.pop(k, None)
    net = create_object(cfg).eval()
    sd = load_file(str(config.DA3_WEIGHTS / "model.safetensors"))
    sd = {k.removeprefix("model."): v for k, v in sd.items()}
    missing, _ = net.load_state_dict({k: v for k, v in sd.items() if not k.startswith("gs_")}, strict=False)
    bad = [k for k in missing if "output_conv2_aux" not in k]
    if bad:
        raise RuntimeError(f"depth model weights do not fit: {bad[:3]}")
    # half precision for the transformer only; the depth head keeps full precision
    inner = net.backbone.forward
    net.backbone.forward = lambda *a, **k: _to_float(inner(*a, **{
        q: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v
        for q, v in k.items()}))
    net.backbone.to(torch.bfloat16)
    return net.cuda()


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
