"""Time how long the gsplat PTX-JIT path takes on this GPU. Prints per-phase timing."""
import os
import time

t = time.time()
torch_import = time.time() - t
t = time.time()
import torch  # noqa
torch_s = time.time() - t
t = time.time()
import gsplat  # noqa
gsplat_s = time.time() - t
print(f"torch import {torch_import:.1f}s + {torch_s:.1f}s, gsplat import {gsplat_s:.1f}s", flush=True)

torch.cuda.init()
x = torch.randn(4, device="cuda")
torch.cuda.synchronize()
print(f"first cuda op ok", flush=True)

means = torch.randn(500, 3, device="cuda") * 0.1
quats = torch.nn.functional.normalize(torch.randn(500, 4, device="cuda"), dim=-1)
scales = torch.rand(500, 3, device="cuda") * 0.01 + 1e-3
opas = torch.rand(500, device="cuda")
shs = torch.randn(500, 4, 3, device="cuda")
K = torch.tensor([[[60., 0, 40], [0, 60., 30], [0, 0, 1]]], device="cuda")
view = torch.eye(4, device="cuda")[None]
view[0, 2, 3] = 0.4

t = time.time()
colors, alpha, info = gsplat.rasterization(means, quats, scales, opas, shs, view, K,
                                           80, 60, sh_degree=1, render_mode="RGB+D")
torch.cuda.synchronize()
print(f"forward ok in {time.time() - t:.1f}s", flush=True)

t = time.time()
colors[..., :3].sum().backward()
torch.cuda.synchronize()
print(f"backward ok in {time.time() - t:.1f}s", flush=True)

t = time.time()
for _ in range(50):
    gsplat.rasterization(means, quats, scales, opas, shs, view, K, 80, 60,
                         sh_degree=1, render_mode="RGB+D")
torch.cuda.synchronize()
print(f"50x forward in {time.time() - t:.1f}s -> GO", flush=True)
