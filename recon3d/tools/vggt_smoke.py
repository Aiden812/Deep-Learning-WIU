"""Smoke: import VGGT heads, load facebook/VGGT-1B, run 8 frames on GPU bf16.

Run with the recon venv interpreter. First execution downloads ~2.5 GB of
weights from Hugging Face into the HF cache.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vendor", "vggt"))

t0 = time.time()
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

print(f"imports ok in {time.time()-t0:.1f}s, cuda={torch.cuda.is_available()}, "
      f"dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

t0 = time.time()
model = VGGT.from_pretrained("facebook/VGGT-1B")
model = model.to("cuda").eval()
print(f"weights loaded in {time.time()-t0:.1f}s", flush=True)

import glob
import os
import sys
frames = sorted(glob.glob(sys.argv[1]))[:8]
print("frames:", len(frames), flush=True)
images = load_and_preprocess_images(frames).to("cuda")
print("images", tuple(images.shape), flush=True)

dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
t0 = time.time()
with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
    preds = model(images)
print(f"inference {len(frames)} frames in {time.time()-t0:.1f}s", flush=True)
print("keys:", sorted(preds.keys()), flush=True)
poses = preds["pose_enc"]
extr, intr = pose_encoding_to_extri_intri(poses, images.shape[-2:])
print("extr", tuple(extr.shape), "intr", tuple(intr.shape), flush=True)
print("world_points", tuple(preds["world_points"].shape), flush=True)
print("conf", tuple(preds["world_points_conf"].shape),
      "depth", tuple(preds["depth"].shape) if "depth" in preds else "-", flush=True)
e = extr[0].float().cpu().numpy()
print("cam centers (first 3):", e[:3, :3] @ -e[:3, 3:4], flush=True)
print("SMOKE OK", flush=True)
