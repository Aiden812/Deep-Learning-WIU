"""Sculpts the condition pictures as meshes, for render.py to light and render in Blender.

    python shapes.py OUT_DIR [name ...]      needs numpy, scipy, scikit-image

Every object is a signed distance field (negative inside) turned into a mesh, with a colour and a
roughness per vertex. x runs along the teeth, -y faces the viewer, z is up; the gum line is near z = 0.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

STEP = 0.018
RNG = np.random.default_rng(7)

ENAMEL = np.array([0.86, 0.80, 0.69])
NECK = np.array([0.80, 0.66, 0.46])
GUM = np.array([0.72, 0.235, 0.215])
GUM_EDGE = np.array([0.80, 0.33, 0.30])


def smin(a, b, k):
    return np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)


def smax(a, b, k):
    return -smin(-a, -b, k)


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)  # b < a runs downhill
    return t * t * (3 - 2 * t)


def bump(x, w):
    return np.exp(-((x / w) ** 2))


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


class Noise:
    """Smooth random values, about -1 to 1, that can be read at any point."""

    def __init__(self, size, n=72, span=6.0):
        v = gaussian_filter(RNG.standard_normal((n,) * 3), size * n / span, mode="wrap")
        self.v, self.n, self.span = v / np.abs(v).max(), n, span

    def __call__(self, x, y, z):
        return map_coordinates(self.v, [np.ravel(c) / self.span * self.n for c in (x, y, z)], order=1, mode="grid-wrap").reshape(np.shape(x))


FINE, MID, WIDE = Noise(0.05), Noise(0.13), Noise(0.4)


def arch(x):
    return 0.13 * x**2  # the row curves away from the viewer at both ends


class Tooth:
    def __init__(self, x, width, kind, height=None, lean=0.0):
        self.x, self.w, self.kind, self.lean = x, width, kind, lean
        self.h = height or (1.02 if kind == "molar" else 1.32)
        self.turn = np.arctan(0.26 * x)

    def local(self, x, y, z):
        dx, dy = x - self.x - self.lean * z, y - arch(self.x)
        c, s = np.cos(self.turn), np.sin(self.turn)
        return dx * c + dy * s, dy * c - dx * s, z

    def field(self, x, y, z):
        u, v, w = self.local(x, y, z)
        t = w / self.h
        if self.kind == "molar":
            a = self.w / 2 * (0.80 + 0.20 * ramp(t, -0.1, 0.55) - 0.10 * ramp(t, 0.6, 1.1))
            b = 0.60 * (0.84 + 0.16 * ramp(t, -0.1, 0.4) - 0.22 * ramp(t, 0.45, 1.15))
            un, vn = u / (self.w / 2), v / 0.6
            r = (np.abs(u / a) ** 2.7 + np.abs(v / b) ** 2.7) ** (1 / 2.7)
            # Four cusps round a hollow, with the grooves running between them.
            top = self.h - 0.17 + sum(0.24 * np.exp(-(((un - p) / 0.42) ** 2) - ((vn - q) / 0.42) ** 2) for p in (-0.5, 0.48) for q in (-0.5, 0.5))
            top = top - 0.055 * bump(un + 0.06 * np.sin(5 * vn), 0.09) - 0.06 * bump(vn + 0.07 * np.sin(6 * un), 0.09)
            side = (r - 1) * np.minimum(a, b) + 0.045 * bump(un, 0.17) * ramp(t, 0.35, 0.8) * (vn < 0)
            return smax(side, (w - top) * 0.85, 0.20)
        # Front tooth: a flat face that narrows to the gum, and thins to a biting edge.
        a = self.w / 2 * (0.85 + 0.15 * ramp(t, -0.1, 0.65))
        b = 0.40 - 0.27 * ramp(t, 0.0, 1.05)
        back = v - 0.10 * t**2 - 0.03
        r = (np.abs(u / a) ** 2.8 + np.abs(back / b) ** 2.2) ** (1 / 2.6)
        side = (r - 1) * np.minimum(a, b) * 0.9
        side = side + 0.012 * (bump(u / a - 0.33, 0.12) + bump(u / a + 0.33, 0.12)) * ramp(t, 0.45, 1)
        return smax(side, w - self.h + 0.06 * (u / a) ** 4, 0.17)

    def colour(self, p):
        t = p[2] / self.h
        c = mix(NECK, ENAMEL, ramp(t + 0.05 * WIDE(*p), -0.15, 0.55))
        if self.kind == "molar":
            u, v, _ = self.local(*p)
            pits = np.maximum(bump(u / self.w * 2, 0.07), bump(v / 0.6, 0.07)) * (p[2] > self.h * 0.72)
            c = mix(c, np.array([0.60, 0.44, 0.27]), 0.35 * pits)
        return c


def row(kind):
    if kind == "molar":
        return [Tooth(-1.13, 0.98, "molar", 0.94), Tooth(0, 1.22, "molar", 1.06), Tooth(1.13, 0.98, "molar", 0.94)]
    xs, ws, hs = (-1.24, -0.42, 0.42, 1.24), (0.82, 0.84, 0.84, 0.82), (1.12, 1.20, 1.20, 1.12)
    return [Tooth(x, w, "front", h) for x, w, h in zip(xs, ws, hs)]


def gum_line(teeth, x):
    """Low in the middle of each tooth, rising to a point between neighbours."""
    d = np.min([np.abs(x - t.x) / (t.w / 2) for t in teeth], axis=0)
    outer = np.maximum(teeth[0].x - x, x - teeth[-1].x)  # past the last tooth, a lower shoulder
    return -0.03 + (0.30 - 0.19 * ramp(outer, 0.05, 0.42)) * ramp(d, 0.25, 1.12)


def gum_field(teeth, x, y, z, line=None, half=1.86, drop=0.0):
    line = gum_line(teeth, x) if line is None else line
    back = y - arch(x)
    deep = 0.74 + 0.12 * ramp(-z, 0, 0.7)
    # `drop` makes the block that much taller, downwards.
    pad = ((np.abs(x / half) ** 3.4 + np.abs(back / deep) ** 2.6 + np.abs((z + 0.46 + drop / 2) / (0.62 + drop / 2)) ** 2.8) ** (1 / 2.9) - 1) * 0.6
    # The gum swells round each tooth and its root, then thins to an edge against the enamel.
    for t in teeth:
        u, v, w = t.local(x, y, z)
        root = (np.sqrt((u / (t.w * 0.52)) ** 2 + (v / 0.62) ** 2) - 1) * 0.45
        pad = smin(pad, smax(root, np.abs(z + 0.42) - 0.42, 0.25), 0.22)
        pad = smin(pad, smax(smax(t.field(x, y, z) - 0.085, z - line, 0.09), -z - 0.45, 0.25), 0.12)
    return smax(pad, z - line - 0.02, 0.10)


def gum_colour(teeth, p, line=None):
    line = gum_line(teeth, p[0]) if line is None else line
    c = mix(GUM, GUM_EDGE, ramp(p[2] - line, -0.30, 0.02))
    return c * (1 + 0.07 * WIDE(*p))[..., None]


def mesh(field, lo, hi, step=STEP):
    axes = [np.arange(a, b, step, dtype=np.float32) for a, b in zip(lo, hi)]
    f = field(*np.meshgrid(*axes, indexing="ij"))
    v, faces, _, _ = marching_cubes(f, 0, spacing=(step,) * 3)
    return v + np.array(lo), faces[:, ::-1]


def tooth_mesh(t, field=None):
    r = t.w * 0.5 + 0.35
    return mesh(field or t.field, (t.x - r, arch(t.x) - 1.0, -0.7), (t.x + r, arch(t.x) + 1.0, t.h + 0.3))


GUM_BOX = ((-2.3, -1.5, -1.5), (2.3, 1.6, 0.6))


class Scene:
    def __init__(self):
        self.parts = {}

    def add(self, name, vf, colour, material, rough=None):
        v, f = vf
        rough = np.full(len(v), -1.0) if rough is None else rough
        self.parts[name] = dict(v=v, f=f, c=np.column_stack([np.clip(colour, 0, 1), rough]), m=material)

    def add_teeth(self, teeth):
        for i, t in enumerate(teeth):
            vf = tooth_mesh(t)
            self.add(f"tooth{i}", vf, t.colour(vf[0].T), "enamel")

    def add_gum(self, teeth, **k):
        vf = mesh(lambda *p: gum_field(teeth, *p, **k), *GUM_BOX)
        self.add("gum", vf, gum_colour(teeth, vf[0].T), "gum")

    def save(self, path):
        np.savez_compressed(path, **{f"{n}|{k}": v for n, p in self.parts.items() for k, v in p.items()})


def normal():
    s, teeth = Scene(), row("molar")
    s.add_teeth(teeth)
    s.add_gum(teeth)
    return s


def check():
    s = normal()
    s.parts["lens"] = dict(v=np.zeros((0, 3)), f=np.zeros((0, 3), int), c=np.zeros((0, 4)), m="lens")
    return s


def caries():
    s, teeth = Scene(), row("molar")
    s.add_teeth([teeth[0], teeth[2]])
    s.parts["tooth2"] = s.parts.pop("tooth1")
    t = teeth[1]

    def hole(x, y, z):
        """An irregular pit where the biting surface meets the front face, with a smaller one beside it."""
        wob = 0.10 * MID(x, y, z) + 0.035 * FINE(x, y, z)
        a = np.sqrt(((x - 0.14) / 0.30) ** 2 + ((y + 0.47) / 0.26) ** 2 + ((z - 0.80) / 0.25) ** 2)
        b = np.sqrt(((x + 0.25) / 0.10) ** 2 + ((y + 0.50) / 0.12) ** 2 + ((z - 0.93) / 0.08) ** 2)
        return np.minimum((a - 1) * 0.25, (b - 1) * 0.09) + wob

    vf = tooth_mesh(t, lambda *p: smax(t.field(*p), -hole(*p), 0.035))
    p = vf[0].T
    d, deep = hole(*p), -t.field(*p)
    c = t.colour(p)
    c = mix(c, np.array([0.90, 0.86, 0.78]), 0.6 * bump(d - 0.13, 0.06))      # chalky, weakened enamel
    c = mix(c, np.array([0.42, 0.21, 0.08]), 0.95 * (1 - ramp(d, 0.0, 0.10)))  # brown edge
    c = mix(c, np.array([0.10, 0.038, 0.014]), ramp(deep, 0.02, 0.15))        # dark floor
    s.add("tooth1", vf, c, "enamel", np.where(d < 0.03, 0.62, -1.0))
    s.add_gum(teeth)
    return s


def calculus():
    s, teeth = Scene(), row("front")
    s.add_teeth(teeth)
    for i, t in enumerate(teeth):
        def crust(x, y, z, t=t):
            line = gum_line(teeth, x)
            up = z - line
            side = np.abs(x - t.x) / (t.w / 2)
            reach = 0.17 + 0.24 * ramp(side, 0.3, 1.0) + 0.24 * MID(x * 1.5, y, 0 * z + i) + 0.07 * FINE(x, y, 0 * z)
            thick = 0.105 * (1 - ramp(up, reach * 0.45, reach)) * (0.75 + 0.9 * MID(x, y, z)) + 0.06 * FINE(x, y, z)
            thick = thick - 0.12 * ramp(up, reach * 0.8, reach * 1.1)
            thick = thick - 0.10 * ramp(np.maximum(teeth[0].x - x, x - teeth[-1].x), 0.24, 0.40)  # none on the far ends
            return t.field(x, y, z) - thick

        vf = tooth_mesh(t, crust)
        p = vf[0].T
        c = mix(np.array([0.40, 0.20, 0.05]), np.array([0.70, 0.47, 0.18]), ramp(MID(*p) + 0.9 * FINE(*p), -0.6, 0.6))
        c = mix(c, np.array([0.36, 0.19, 0.06]), 0.8 * (1 - ramp(p[2] - gum_line(teeth, p[0]), 0.0, 0.17)))
        s.add(f"crust{i}", vf, c, "enamel", np.full(len(c), 0.68))
    s.add_gum(teeth)
    g = s.parts["gum"]  # sore, redder edge
    p = g["v"].T
    g["c"][:, :3] = mix(g["c"][:, :3], np.array([0.66, 0.10, 0.10]), 0.65 * ramp(p[2] - gum_line(teeth, p[0]), -0.26, -0.02))
    return s


def discolouration():
    s, teeth = Scene(), row("front")
    s.add_teeth(teeth)
    for i, amount in enumerate((0.80, 1.0, 0.9, 0.75)):
        part = s.parts[f"tooth{i}"]
        p = part["v"].T
        t = p[2] / teeth[i].h
        u = (p[0] - teeth[i].x) / (teeth[i].w / 2)
        streak = MID(p[0] * 1.6 + i, p[1], p[2] * 0.35)
        stain = np.clip((1.05 - 0.75 * ramp(t, 0.1, 1.05) + 0.35 * u**2 + 0.35 * streak) * amount, 0, 1)
        c = mix(part["c"][:, :3], np.array([0.70, 0.45, 0.15]), 0.85 * ramp(stain, 0.05, 0.75))
        c = mix(c, np.array([0.33, 0.16, 0.05]), 0.75 * ramp(stain, 0.60, 1.0))
        part["c"][:, :3] = c
    s.add_gum(teeth)
    return s


def hypodontia():
    s, teeth = Scene(), row("front")
    gap = teeth.pop(2)
    s.add_teeth(teeth)

    def line(x, y):
        """The usual gum line, but a low rounded ridge where the tooth is missing."""
        healed = ramp(np.abs(x - gap.x), 0.60, 0.24)
        ridge = 0.12 - 0.42 * (y - arch(x)) ** 2
        usual = gum_line(teeth + [gap], x)
        usual = np.where(np.abs(x - gap.x) < 0.6, np.minimum(usual, 0.17), usual)
        return usual * (1 - healed) + ridge * healed

    vf = mesh(lambda x, y, z: gum_field(teeth, x, y, z, line=line(x, y)), *GUM_BOX)
    p = vf[0].T
    s.add("gum", vf, gum_colour(teeth, p, line(p[0], p[1])), "gum")
    return s


def ulcer():
    s, teeth = Scene(), row("front")
    s.add_teeth(teeth)
    cx, cz = 0.06, -0.72

    def around(x, z):
        return np.sqrt(((x - cx) / 0.50) ** 2 + ((z - cz) / 0.33) ** 2) + 0.13 * MID(x, 0 * x, z)

    def field(x, y, z):
        f = gum_field(teeth, x, y, z, drop=0.62)
        r = around(x, z)
        return f + (y < -0.2) * (0.085 * (1 - ramp(r, 0.55, 1.0)) - 0.05 * bump(r - 1.12, 0.22))

    vf = mesh(field, (-2.3, -1.6, -2.1), (2.3, 1.6, 0.6))
    p = vf[0].T
    c = gum_colour(teeth, p)
    r, front = around(p[0], p[2]), p[1] < -0.2
    c = mix(c, np.array([0.60, 0.035, 0.05]), front * 0.9 * (1 - ramp(r, 1.05, 1.75)))
    c = mix(c, np.array([0.90, 0.75, 0.47]) * (1 + 0.12 * FINE(*p))[..., None], front * (1 - ramp(r, 0.78, 1.0)))
    s.add("gum", vf, c, "gum")
    return s


SCENES = dict(normal=normal, check=check, caries=caries, calculus=calculus, discolouration=discolouration, hypodontia=hypodontia, ulcer=ulcer)

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or SCENES:
        SCENES[name]().save(out / f"{name}.npz")
        print("sculpted", name)