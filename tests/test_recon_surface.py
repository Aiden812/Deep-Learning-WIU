"""Surface pipeline on a synthetic head: a bumpy ball photographed from an arc, with perfect
depth maps, so every fault in the result comes from recon3d.surface itself. CPU only.
Needs the recon venv:  recon3d/.venv/Scripts/python tests/test_recon_surface.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recon3d import mesh_ray, stage_lift, stage_surface, surface  # noqa: E402
from recon3d.geometry import quat_wxyz_from_matrix  # noqa: E402
from recon3d.tools import subject_mask  # noqa: E402

K = np.array([[220.0, 0, 120], [0, 220, 120], [0, 0, 1]])


def _view(yaw, pitch=0.0, dist=4.0):
    a, b = np.radians([yaw, pitch])
    c = dist * np.array([np.sin(a) * np.cos(b), np.sin(b), -np.cos(a) * np.cos(b)])
    z = -c / np.linalg.norm(c)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R, -R @ c
    return E


def _ball_depth(E, r=1.0, size=240):
    v, u = np.mgrid[0:size, 0:size] + 0.5
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    c = E[:3, 3]      # ball centre in camera space
    b, a = (d @ c), (d * d).sum(-1)
    disc = b * b - a * (c @ c - r * r)
    return np.where(disc > 0, (b - np.sqrt(np.maximum(disc, 0))) / a, 0).astype(np.float32)


def _scene():
    Es = [_view(y, p) for y in range(-50, 51, 20) for p in (-15, 15)]
    return Es, [_ball_depth(E) for E in Es]


def test_reconstruct_is_accurate_and_clean():
    Es, D = _scene()
    rng = np.random.default_rng(0)
    noisy = [np.where(d > 0, d * (1 + rng.normal(0, 0.003, d.shape)), 0).astype(np.float32) for d in D]
    W = [surface.edge_weight(d, d > 0) * (surface.view_cosine(d, K) > 0.2) for d in noisy]
    v, f = surface.reconstruct(noisy, W, [K] * len(D), Es, resolution=128, faces=20000, device="cpu")
    r = np.linalg.norm(v, axis=1)
    assert abs(np.median(r) - 1) < 0.01 and np.abs(r - 1).max() < 0.05, (np.median(r), np.abs(r - 1).max())
    assert len(surface.boundary_loops(f)) == 1, "holes or stray edges"
    assert len(surface.largest_piece(v, f)[1]) == len(f), "loose pieces"
    n = surface.vertex_normals(v, f)
    assert ((n * v).sum(1) > 0).mean() > 0.999, "faces must point outwards, towards the cameras"


def test_crevice_and_holes_close():
    Es, D = _scene()
    W = []
    for d in D:
        ok = d > 0
        W.append(ok.astype(np.float32))
    # nobody measured a patch around the pole that faces the cameras
    for d, w, E in zip(D, W, Es):
        yy, xx = np.nonzero(d)
        z = d[yy, xx]
        p = np.stack([(xx + 0.5 - K[0, 2]) / K[0, 0] * z, (yy + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        X = (p - E[:3, 3]) @ E[:3, :3]
        near = np.linalg.norm(X - [0, 0, -1], axis=1) < 0.22
        w[yy[near], xx[near]] = 0
    v, f = surface.reconstruct(D, W, [K] * len(D), Es, resolution=128, faces=20000, device="cpu")
    assert len(surface.boundary_loops(f)) == 1
    pole = np.linalg.norm(v - [0, 0, -1], axis=1) < 0.2
    assert pole.any() and np.abs(np.linalg.norm(v[pole], axis=1) - 1).max() < 0.1


def test_cut_follows_the_line():
    g = np.linspace(-1, 1, 21)
    x, y = np.meshgrid(g, g)
    v = np.stack([x.ravel(), y.ravel(), np.zeros(441)], 1)
    q = (np.arange(20)[:, None] * 21 + np.arange(20)).ravel()
    f = np.concatenate([np.stack([q, q + 1, q + 21], 1), np.stack([q + 1, q + 22, q + 21], 1)])
    v2, f2 = surface.cut(v, f, 0.63 - v[:, 0])
    assert abs(v2[:, 0].max() - 0.63) < 1e-9
    area = np.linalg.norm(np.cross(v2[f2[:, 1]] - v2[f2[:, 0]], v2[f2[:, 2]] - v2[f2[:, 0]]), axis=1).sum() / 2
    assert abs(area - 2 * 1.63) < 1e-9


def test_bake_and_files():
    Es, D = _scene()
    v, f = surface.reconstruct(D, [(d > 0).astype(np.float32) for d in D], [K] * len(D), Es,
                               resolution=96, faces=6000, device="cpu")
    ims, masks = [], []
    for E, d in zip(Es, D):          # red on the left half of the ball, green on the right
        u = (np.arange(240) + 0.5 - 120) / 220
        X = (np.stack([u[None] * d, u[:, None] * d, d], -1) - E[:3, 3]) @ E[:3, :3]
        im = np.zeros((240, 240, 3), np.uint8)
        im[..., 2] = np.where(X[..., 0] < 0, 200, 0)
        im[..., 1] = np.where(X[..., 0] < 0, 0, 200)
        ims.append(im)
        masks.append((d > 0).astype(np.uint8) * 255)
    vm, fi, uv, tex, seen = surface.bake(v, f, ims, masks, [K] * len(D), Es, 512, device="cpu")
    assert seen > 0.95, seen
    xy = np.clip((uv * 512).astype(int), 0, 511)
    c = tex[xy[:, 1], xy[:, 0]].astype(int)
    X = v[vm]
    left, right = X[:, 0] < -0.2, X[:, 0] > 0.2
    assert (c[left, 2] > 150).mean() > 0.95 and (c[right, 1] > 150).mean() > 0.95
    with tempfile.TemporaryDirectory() as td:
        surface.write_glb(Path(td) / "m.glb", X, fi, uv, tex, surface.vertex_normals(v, f)[vm])
        surface.write_ply(Path(td) / "m.ply", v, f, np.zeros((len(v), 3), np.uint8))
        assert (Path(td) / "m.glb").read_bytes()[:4] == b"glTF"
        assert mesh_ray.load_mesh(Path(td) / "m.ply").shape == (len(f), 3, 3)


def test_agreement_flags_the_odd_view():
    Es, D = _scene()
    D = [d.copy() for d in D]
    D[3][D[3] > 0] *= 1.05                       # one view of twelve saw something else
    a, _ = stage_surface.agreement(np.stack(D), np.stack([d > 0 for d in D]), [K] * len(D), Es)
    on = [d > 0 for d in D]
    assert np.median(a[3][on[3]]) < 0.5 and np.median(a[6][on[6]]) > 0.8, [float(np.median(x[o])) for x, o in zip(a, on)]


def test_dent_in_one_view_is_removed():
    Es, D = _scene()
    D = [d.copy() for d in D]
    clean = D[5].copy()
    D[5][110:130, 110:130] *= 1.02
    valid = np.stack([d > 0 for d in D])
    better, worst = np.stack(D), []
    for _ in range(2):      # twice, as stage_surface.run does: the first pass looks up a wrong point
        _, better = stage_surface.agreement(better, valid, [K] * len(D), Es)
        worst.append(float(np.abs(better[5][112:128, 112:128] / clean[112:128, 112:128] - 1).max()))
    assert worst[1] < 0.004, worst

def test_rays_undo_lens_distortion():
    cam = {"qvec": [1, 0, 0, 0], "tvec": [0, 0, 0], "fx": 700, "fy": 700, "cx": 400, "cy": 240, "k1": -0.06}
    x = np.array([0.4, -0.25])
    uv = x * (1 + cam["k1"] * (x @ x)) * 700 + [400, 240]
    _, d = mesh_ray.camera_rays(cam, uv[None])
    assert np.allclose(d[0, :2] / d[0, 2], x, atol=1e-6)


def test_finding_is_painted_on_the_surface():
    """Boxes around the same patch of a ball, from many sides, must give that patch."""
    Es, D = _scene()
    v, f = surface.reconstruct(D, [(d > 0).astype(np.float32) for d in D], [K] * len(D), Es,
                               resolution=96, faces=12000, device="cpu")
    for r in (0.3, 0.06):          # a row of teeth, and a small ulcer of a few triangles
        _check_paint(r, Es, v, f)


def _check_paint(r, Es, v, f):
    a = np.linspace(0, 2 * np.pi, 40)
    ring = np.stack([r * np.cos(a), r * np.sin(a), -np.full(40, np.sqrt(1 - r * r))], 1)
    cams, track = {}, []
    for i, E in enumerate(Es):
        q = (ring @ E[:3, :3].T + E[:3, 3]) @ K.T
        uv = q[:, :2] / q[:, 2:] / 240
        cams[i] = {"qvec": quat_wxyz_from_matrix(E[:3, :3]), "tvec": E[:3, 3], "fx": 220, "fy": 220,
                   "cx": 120, "cy": 120, "width": 240, "height": 240}
        track.append((i, {"box": [*uv.min(0), *uv.max(0)]}))
    m = stage_lift.paint(track, cams, {i: i for i in cams}, v, f)
    P, d = np.asarray(m["points"]), np.asarray(m["dist"])
    assert np.abs(np.linalg.norm(P, axis=1) - 1).max() < 0.03, "must lie on the ball"
    off = np.linalg.norm(P[:, :2], axis=1)
    assert (d[off < 0.6 * r] > 0).all() and (d[off > 1.55 * r + 0.03] < 0).all() and (P[:, 2] < 0).all()
    assert 0.6 * r < m["half"][0] < 1.55 * r + 0.03, (r, m["half"])


def test_repeated_finding_is_merged():
    b = {"class": "ulcer", "center": [0, 0, 0], "half_extents": [1, 0.4, 0.1], "frames": [1, 2], "n_views": 2}
    out = stage_lift.merge_same([b, b | {"center": [0.3, 0, 0], "frames": [2, 3]}, b | {"class": "calculus"},
                                 b | {"center": [3, 0, 0]}])
    assert len(out) == 3 and out[0]["frames"] == [1, 2, 3] and out[0]["n_views"] == 3


def test_mask_keeps_the_mouth():
    c = np.zeros((200, 200), np.uint8)
    c[30:170, 40:160] = subject_mask.FACE
    c[100:130, 70:130] = subject_mask.HAIR       # dark open mouth, mislabelled
    c[0:30, 40:160] = subject_mask.HAIR
    c[150:200, 0:30] = subject_mask.BODY         # somebody else
    m = subject_mask.from_classes(c)
    assert m[115, 100] and m[60, 100] and not m[10, 100] and not m[180, 10]


if __name__ == "__main__":
    for name, test in sorted(list(globals().items())):
        if name.startswith("test_"):
            test()
            print("ok", name)
