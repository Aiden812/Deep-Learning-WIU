"""Write mouth-region masks for a COLMAP-style dataset so Spirula trains the
mouth at full splat capacity (--mask-dir masks --mask-mode ignore).

Uses MediaPipe Face Mesh lip landmarks; the mask is an ellipse around the lips
with a margin of the surrounding face (RECON_MOUTH_PAD scales it: 1 = default,
larger keeps more of the face). White = keep, black = ignore. Masks land in
<dataset>/masks/<image stem>.png.

Frames where FaceMesh misses the mouth are not thrown away: the lip points are
optical-flow-tracked forward/backward from the nearest detected frame, so
EVERY frame ends with a mouth mask. Where tracking loses the mouth, the mask
covers the mouth's last and next known positions and everything between them,
so a side view keeps its teeth instead of a patch of cheek.

    python -m recon3d.tools.make_mouth_masks <dataset dir>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

# outer + inner lip rings (MediaPipe face_mesh landmark indices)
LIP_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
           78, 191, 80, 81, 82, 13, 312, 311, 308, 415, 310, 315, 17]


def _pad() -> float:
    try:
        return min(3.0, max(0.5, float(os.environ.get("RECON_MOUTH_PAD", "1"))))
    except ValueError:
        return 1.0


def ellipse_for(pts: np.ndarray, w: int, h: int, pad: float = 1.0) -> np.ndarray | None:
    """Mouth ellipse with a margin, from lip points (Nx2 pixel coords) -> uint8 mask."""
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    # sanity: tracked point clusters that collapse to a speck are LK drift -> reject
    if (x1 - x0) < 0.06 * w or (y1 - y0) < 0.015 * h:
        return None
    mask = np.zeros((h, w), np.uint8)
    half_w, half_h = (x1 - x0) / 2, (y1 - y0) / 2
    # The margin comes from the larger of the two sizes, so a narrow side view or a barely
    # open mouth gets as much room as a wide smile seen from the front.
    margin = 0.7 * max(half_w, half_h) * pad + 8
    cv2.ellipse(mask, (int((x0 + x1) / 2), int((y0 + y1) / 2)),
                (int(half_w + margin), int(half_h + margin)), 0, 0, 360, 255, -1)
    return mask


def _follow(prev_gray: np.ndarray, gray: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    """Lip points moved from one frame to the next, or None when most of them are lost."""
    new, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts.reshape(-1, 1, 2).astype(np.float32), None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    if new is None:
        return None
    ok = st.reshape(-1).astype(bool)
    if ok.mean() < 0.6:
        return None
    new = new.reshape(-1, 2)
    # a few lost points (a lip corner turning out of view) move with the others
    new[~ok] = pts[~ok] + np.median(new[ok] - pts[ok], axis=0)
    return new


def bridge(a: np.ndarray, b: np.ndarray, w: int, h: int, pad: float = 1.0) -> np.ndarray | None:
    """Mask covering the mouth at `a`, at `b` and anywhere on the way between them."""
    masks = [ellipse_for(a + (b - a) * t, w, h, pad) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    masks = [m for m in masks if m is not None]
    return np.maximum.reduce(masks) if masks else None


def build(dataset: Path) -> int:
    import mediapipe as mp  # noqa: PLC0415
    img_dir = dataset / "images"
    mask_dir = dataset / "masks"
    mask_dir.mkdir(exist_ok=True)
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    bgrs = [cv2.imread(str(p)) for p in images]
    n, h, w = len(images), *(bgrs[0].shape[:2] if bgrs[0] is not None else (0, 0))

    pts_by_idx: dict[int, np.ndarray] = {}
    with mp.solutions.face_mesh.FaceMesh(  # type: ignore[attr-defined]
            static_image_mode=True, max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=0.3) as fm:
        for i, bgr in enumerate(bgrs):
            if bgr is None:
                continue
            res = fm.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                pts_by_idx[i] = np.array([[lm[k].x * w, lm[k].y * h] for k in LIP_IDX])

    if not pts_by_idx:
        print("no mouth detected in any frame — writing all-white (keep-everything) masks")
        for p, bgr in zip(images, bgrs):
            m = np.ones_like(bgr[..., 0], np.uint8) * 255 if bgr is not None else np.zeros((h, w), np.uint8)
            cv2.imwrite(str(mask_dir / (p.stem + ".png")), m)
        return 0

    # fill gaps by LK-tracking lip points forward, then backward, from each detection
    grays = [None if b is None else cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) for b in bgrs]
    tracked = dict(pts_by_idx)
    for order in (range(n), range(n - 1, -1, -1)):
        cur, prev = None, None
        for i in order:
            if grays[i] is None:
                continue
            if i in pts_by_idx:
                cur = pts_by_idx[i].copy()
            elif cur is not None:
                cur = _follow(prev, grays[i], cur)
                if cur is not None:
                    tracked.setdefault(i, cur.copy())
            prev = grays[i]

    n_det = len(pts_by_idx)
    n_ok = n_all = 0
    pad = _pad()
    # positions the mouth is known at, for the frames where it isn't
    anchors = sorted(i for i, pts in tracked.items() if ellipse_for(pts, w, h, pad) is not None)
    for i, p in enumerate(images):
        mask = None
        if i in tracked:
            mask = ellipse_for(tracked[i], w, h, pad)
        if mask is None and anchors:
            before = max((k for k in anchors if k < i), default=None)
            after = min((k for k in anchors if k > i), default=None)
            first = before if before is not None else after
            last = after if after is not None else before
            # one-sided (the start or end of the clip): nothing to bridge to, so keep more
            mask = bridge(tracked[first], tracked[last], w, h, pad if first != last else pad * 2)
        if mask is None:
            mask = np.full((h, w), 255, np.uint8)  # no usable mouth anywhere
            n_all += 1
        else:
            n_ok += 1
        cv2.imwrite(str(mask_dir / (p.stem + ".png")), mask)
    print(f"masks: {n_ok}/{n} frames mouth-masked ({n_det} detected, "
          f"{n_ok - n_det} interpolated/tracked), {n_all} all-white -> {mask_dir}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m recon3d.tools.make_mouth_masks <dataset dir>")
    sys.exit(build(Path(sys.argv[1])))
