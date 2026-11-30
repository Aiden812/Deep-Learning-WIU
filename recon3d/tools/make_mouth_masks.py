"""Write mouth-region masks for a COLMAP-style dataset so Spirula trains the
mouth at full splat capacity (--mask-dir masks --mask-mode ignore).

Uses MediaPipe Face Mesh lip landmarks; the mask is a dilated ellipse around
the lips (biased downward to include an open mouth / tongue). White = keep,
black = ignore. Masks land in <dataset>/masks/<image stem>.png.

Frames where FaceMesh misses the mouth are not thrown away: the lip points are
optical-flow-tracked forward/backward from the nearest detected frame, so
EVERY frame ends with a mouth mask. Tracking that loses the mouth (drift past
a sanity check) keeps the whole frame instead of masking the wrong area.

    python -m recon3d.tools.make_mouth_masks <dataset dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# outer + inner lip rings (MediaPipe face_mesh landmark indices)
LIP_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
           78, 191, 80, 81, 82, 13, 312, 311, 308, 415, 310, 315, 17]


def ellipse_for(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    """Dilated mouth ellipse from lip points (Nx2 pixel coords) -> uint8 mask."""
    mask = np.zeros((h, w), np.uint8)
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    # sanity: real FaceMesh lip rings span only a few percent of frame width;
    # tracked point clusters that collapse to a speck are LK drift -> reject
    if (x1 - x0) < 0.06 * w or (y1 - y0) < 0.015 * h:
        return None
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    ax = (x1 - x0) / 2 * 1.25 + 8   # widen just past the lips
    ay = (y1 - y0) / 2 * 1.7 + 8    # tall enough for open mouth + tongue
    cv2.ellipse(mask, (int(cx), int(cy + ay * 0.12)),
                (int(ax), int(ay)), 0, 0, 360, 255, -1)
    return mask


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

    # fill gaps by LK-tracking lip points forward/backward from each detection
    tracked = dict(pts_by_idx)
    cur, prev_gray, have = None, None, False
    for i in range(n):
        if i in pts_by_idx:
            cur, prev_gray, have = pts_by_idx[i].copy(), cv2.cvtColor(bgrs[i], cv2.COLOR_BGR2GRAY), True
        elif have and bgrs[i] is not None:
            g = cv2.cvtColor(bgrs[i], cv2.COLOR_BGR2GRAY)
            pts, st, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, g, cur.reshape(-1, 1, 2).astype(np.float32), None, winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            if pts is None or not np.all(st):
                have = False
            else:
                cur, prev_gray = pts.reshape(-1, 2), g
                tracked[i] = cur.copy()
    prev_gray = None
    cur, have, prev_frame = None, False, None
    for i in range(n - 1, -1, -1):
        if i in pts_by_idx:
            cur, have = pts_by_idx[i].copy(), True
            prev_frame = bgrs[i]
        elif have and bgrs[i] is not None and prev_frame is not None:
            g0 = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(bgrs[i], cv2.COLOR_BGR2GRAY)
            pts, st, _ = cv2.calcOpticalFlowPyrLK(
                g0, g1, cur.reshape(-1, 1, 2).astype(np.float32), None, winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            if pts is None or not np.all(st):
                have = False
            else:
                cur = pts.reshape(-1, 2)
                tracked.setdefault(i, cur.copy())
                prev_frame = bgrs[i]

    n_det = len(pts_by_idx)
    n_ok = n_all = 0
    anchors = sorted(pts_by_idx)
    for i, p in enumerate(images):
        mask = None
        if i in tracked:
            mask = ellipse_for(tracked[i], w, h)
        if mask is None and anchors:
            # drifted track (or never tracked): nearest detected mouth is far
            # better than keeping the whole frame
            j = min(anchors, key=lambda k: abs(k - i))
            mask = ellipse_for(pts_by_idx[j], w, h)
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
