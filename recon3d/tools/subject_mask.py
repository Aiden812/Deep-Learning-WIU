"""Which pixels are the person being filmed.

The camera moves around a head while the head itself moves a little too, so the room behind it
follows a different motion. One background corner used for the camera poses bends the whole
model, and background in the depth maps becomes debris around the face. Every later step looks
only at these pixels. Hair and clothes are left out as well: they move on their own.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import config

HAIR, BODY, FACE, OTHER = 1, 2, 3, 5   # classes of the selfie multiclass model


def from_classes(c: np.ndarray) -> np.ndarray:
    """Class map -> uint8 mask (255 = the head). Teeth and the dark inside of an open mouth are
    often labelled hair or 'other', so whatever the skin encloses counts as skin."""
    m = np.isin(c, [HAIR, BODY, FACE, OTHER]).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros_like(m)
    m = (lab == 1 + int(stats[1:, 4].argmax())).astype(np.uint8)
    skin = np.isin(c, [BODY, FACE]).astype(np.uint8) & m
    filled = np.zeros_like(m)
    # A border of one pixel, so an open mouth cut by the picture edge stays open there
    outer, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, outer, -1, 1, -1)
    other = (m & (c == OTHER).astype(np.uint8)) | filled
    n, lab, stats, _ = cv2.connectedComponentsWithStats(other)
    if n < 2:
        return np.zeros_like(m)
    out = (lab == 1 + int(stats[1:, 4].argmax())).astype(np.uint8)
    r = max(3, round(max(out.shape) / 110)) | 1
    out = cv2.erode(np.pad(out, r, mode="edge"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))[r:-r, r:-r]
    return out * 255


def build(frames_dir: Path, files: list[str], out_dir: Path, workers: int = 1) -> bool:
    """Write out_dir/<file>.png (the name COLMAP expects) for every frame. False, and no masks,
    when there is no person in most of the clip: then the whole picture is the subject."""
    if not config.SEGMENTER.is_file():
        print(f"masks: {config.SEGMENTER} missing, run recon3d/tools/get_da3.py", file=sys.stderr)
        return False
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_buffer=config.SEGMENTER.read_bytes()),
        output_category_mask=True)

    def some(part: list[str]) -> list[np.ndarray]:
        out = []
        with vision.ImageSegmenter.create_from_options(opts) as seg:
            for f in part:
                im = cv2.imread(str(frames_dir / f))
                r = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
                out.append(from_classes(r.category_mask.numpy_view().reshape(im.shape[:2]).copy()))
        return out

    size = -(-len(files) // workers)
    with ThreadPoolExecutor(workers) as pool:
        masks = sum(pool.map(some, [files[i:i + size] for i in range(0, len(files), size)]), [])
    share = np.array([(m > 0).mean() for m in masks])
    if np.median(share) < 0.12:
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    for f, m in zip(files, masks):
        cv2.imwrite(str(out_dir / f"{f}.png"), m)
    return True
