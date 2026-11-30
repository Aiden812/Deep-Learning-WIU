"""Prune a standard 3DGS .ply: drop translucent haze and oversized bokeh splats.

Noise in our viewer is dominated by two populations: near-transparent splats
(sigmoid(opacity) < --min-alpha) and gigantic flat splats stretched over the
lens (--max-scale-pct drops the fattest percentile of mean-exp(scale)). The
header is rewritten with the new vertex count; every other property is copied
untouched, so the result stays loadable by the viewer and by spirula/brush.

    python -m recon3d.tools.prune_ply out/model.ply            # in place
    python -m recon3d.tools.prune_ply in.ply out_clean.ply --min-alpha 0.05
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def prune(src: Path, dst: Path, min_alpha: float, max_scale_pct: float) -> None:
    raw = src.read_bytes()
    header_end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:header_end].decode("ascii", "replace")
    props: list[tuple[str, str]] = []
    n = 0
    for line in header.splitlines():
        t = line.split()
        if t[:2] == ["property", "float"]:
            props.append((t[2], "<f4"))
        elif t[:2] == ["element", "vertex"]:
            n = int(t[2])
    if not props or n == 0:
        raise SystemExit(f"ERROR: {src} is not a standard float-property 3DGS ply")
    dt = np.dtype(props)
    v = np.frombuffer(raw[header_end:header_end + n * dt.itemsize], dtype=dt, count=n)
    if "opacity" not in dt.names:
        raise SystemExit("ERROR: ply has no opacity property")
    a = 1.0 / (1.0 + np.exp(-v["opacity"]))
    keep = a >= min_alpha
    if {"scale_0", "scale_1", "scale_2"} <= set(dt.names):
        r = np.exp((v["scale_0"] + v["scale_1"] + v["scale_2"]) / 3.0)
        cap = np.percentile(r, max_scale_pct)
        keep &= r <= cap
    out = v[keep]
    hdr_lines = [ln for ln in header.splitlines() if ln.split()[:2] != ["element", "vertex"]]
    for i, ln in enumerate(header.splitlines()):
        if ln.split()[:2] == ["element", "vertex"]:
            hdr_lines.insert(i, f"element vertex {len(out)}")
            break
    new_header = "\n".join(hdr_lines).encode("ascii") + b"\n"
    dst.write_bytes(new_header + out.tobytes())
    print(f"pruned {src.name}: {n} -> {len(out)} splats "
          f"(min_alpha={min_alpha}, max_scale_pct={max_scale_pct}) -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path, nargs="?", help="defaults to overwriting src")
    ap.add_argument("--min-alpha", type=float, default=0.05)
    ap.add_argument("--max-scale-pct", type=float, default=99.5,
                    help="drop splats whose mean radius exceeds this percentile (100 disables)")
    a = ap.parse_args()
    prune(a.src, a.dst or a.src, a.min_alpha, a.max_scale_pct)
