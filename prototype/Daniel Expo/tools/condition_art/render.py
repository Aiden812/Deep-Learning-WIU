"""Lights and renders the meshes from shapes.py as transparent PNGs.

    python shapes.py MESH_DIR
    blender -b --factory-startup -P render.py -- MESH_DIR OUT_DIR [name ...] [--size 1280] [--samples 320]

Made with Blender 4.5. The files in assets/conditions are these, scaled down to 720 px with Lanczos.
"""
import argparse
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ap = argparse.ArgumentParser()
ap.add_argument("meshes", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("names", nargs="*")
ap.add_argument("--size", type=int, default=1280)
ap.add_argument("--samples", type=int, default=320)
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

# Where each picture is looked at from: height angle, turn, the point aimed at, and the width shown.
VIEWS = dict(
    normal=(30, -14, (0, 0, 0.02), 3.95), check=(30, -14, (0.10, 0, 0.0), 4.1), caries=(36, -12, (0, 0, 0.02), 3.95),
    calculus=(12, -14, (0, 0, 0.08), 3.95), discolouration=(12, -14, (0, 0, 0.08), 3.95), hypodontia=(20, -14, (0, 0, 0.06), 3.95),
    ulcer=(10, -10, (0, 0, -0.25), 3.95),
)


def material(name, rough, sss, radius, scale, coat):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n["Principled BSDF"]
    a = n.new("ShaderNodeAttribute")
    a.attribute_name = "col"
    l.new(a.outputs["Color"], b.inputs["Base Color"])
    # The attribute's alpha is the roughness, or below zero for the material's own.
    less = n.new("ShaderNodeMath"); less.operation = "LESS_THAN"; less.inputs[1].default_value = 0
    pick = n.new("ShaderNodeMix"); pick.data_type = "FLOAT"
    l.new(a.outputs["Alpha"], less.inputs[0]); l.new(less.outputs[0], pick.inputs[0])
    l.new(a.outputs["Alpha"], pick.inputs[2]); pick.inputs[3].default_value = rough
    l.new(pick.outputs[0], b.inputs["Roughness"])
    # Rough patches lose the wet coat too.
    wet = n.new("ShaderNodeMath"); wet.operation = "MULTIPLY_ADD"; wet.inputs[1].default_value = coat - 0.05; wet.inputs[2].default_value = 0.05
    l.new(less.outputs[0], wet.inputs[0]); l.new(wet.outputs[0], b.inputs["Coat Weight"])
    b.inputs["Coat Roughness"].default_value = 0.22 if name == "gum" else 0.10
    b.inputs["Subsurface Weight"].default_value = sss
    b.inputs["Subsurface Radius"].default_value = radius
    b.inputs["Subsurface Scale"].default_value = scale
    if name == "gum":  # faint orange-peel texture
        t = n.new("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 9; t.inputs["Detail"].default_value = 3
        c = n.new("ShaderNodeTexCoord"); bp = n.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.10; bp.inputs["Distance"].default_value = 0.05
        l.new(c.outputs["Object"], t.inputs["Vector"]); l.new(t.outputs["Fac"], bp.inputs["Height"]); l.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def plain(name, colour, rough, metal=0.0, **inputs):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    for k, v in inputs.items():
        b.inputs[k.replace("_", " ")].default_value = v
    return m


def add_mesh(name, v, f, c, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist())
    me.attributes.new("col", "FLOAT_COLOR", "POINT").data.foreach_set("color", c.astype(np.float32).ravel())
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    sm = ob.modifiers.new("smooth", "SMOOTH"); sm.factor = 0.5; sm.iterations = 3
    return ob


def light(name, where, size, watts, colour, aim=(0, 0, 0)):
    d = bpy.data.lights.new(name, "AREA")
    d.shape, d.size, d.energy, d.color = "DISK", size, watts, colour
    o = bpy.data.objects.new(name, d)
    o.location = where
    o.rotation_euler = (Vector(aim) - Vector(where)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(o)


def add_lens(cam):
    """A magnifying glass held up to the middle tooth, square to the camera."""
    turn = cam.matrix_world.to_quaternion()
    centre = Vector((0.18, -0.2, 0.55)) + turn @ Vector((0, 0, 1.9))
    dark, brass = plain("handle", (0.022, 0.019, 0.017), 0.28, Coat_Weight=0.6), plain("rim", (0.80, 0.50, 0.27), 0.22, 1.0)
    glass = plain("glass", (1, 1, 1), 0.0, Transmission_Weight=1.0, IOR=1.12)

    def put(ob, at, mat, extra=None):
        ob.rotation_mode = "QUATERNION"
        ob.location = centre + turn @ Vector(at)
        ob.rotation_quaternion = turn @ (extra or Vector((0, 0, 1)).to_track_quat("Z", "Y"))
        ob.data.materials.append(mat)
        ob.data.shade_smooth()
        return ob

    bpy.ops.mesh.primitive_torus_add(major_radius=0.80, minor_radius=0.075, major_segments=128, minor_segments=32)
    put(bpy.context.object, (0, 0, 0), brass)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.79, segments=128, ring_count=64)
    lens = bpy.context.object
    lens.scale = (1, 1, 0.16)
    put(lens, (0, 0, 0), glass)
    along = Vector((0.74, -0.67, 0)).normalized()
    q = along.to_track_quat("Z", "Y")
    for start, length, radius, mat in ((0.84, 0.22, 0.06, brass), (1.02, 0.85, 0.115, dark)):
        bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=length, vertices=64)
        o = put(bpy.context.object, along * (start + length / 2), mat, q)
        bv = o.modifiers.new("round", "BEVEL"); bv.width = radius * 0.6; bv.segments = 8


def build(name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mats = dict(
        enamel=material("enamel", 0.20, 0.22, (1.0, 0.75, 0.5), 0.10, 0.55),
        gum=material("gum", 0.34, 0.30, (1.0, 0.28, 0.2), 0.16, 0.45),
    )
    data = np.load(args.meshes / f"{name}.npz")
    parts = {k.split("|")[0] for k in data.files}
    for p in sorted(parts):
        if len(data[f"{p}|v"]):
            add_mesh(p, data[f"{p}|v"], data[f"{p}|f"], data[f"{p}|c"], mats[str(data[f"{p}|m"])])

    up, turn, aim, wide = VIEWS[name]
    up, turn, aim = math.radians(up), math.radians(turn), Vector(aim)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    dist = 16
    cam.location = aim + dist * Vector((math.sin(turn) * math.cos(up), -math.cos(turn) * math.cos(up), math.sin(up)))
    cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_width = 36
    cam.data.lens = 36 * dist / wide
    sc.camera = cam
    bpy.context.view_layer.update()
    if "lens" in parts:
        add_lens(cam)

    # One big soft window from the upper left, a warm bounce from the right, and a rim behind.
    light("key", (-4.5, -5.5, 6.5), 4.5, 620, (1.0, 0.965, 0.92))
    light("fill", (6, -5, 1.5), 5, 150, (1.0, 0.86, 0.76))
    light("rim", (2.5, 6, 4.5), 3, 90 if name == "hypodontia" else 380, (1.0, 0.95, 0.9))  # softer on the bare ridge
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.95, 0.90, 0.86, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.42

    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.samples, cy.use_denoising, cy.film_transparent_glass = args.samples, True, True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type == kind
            cy.device = "GPU"
            break
        except TypeError:
            continue
    sc.render.film_transparent = True
    sc.render.resolution_x = sc.render.resolution_y = args.size
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.compression = 100
    sc.render.filepath = str((args.out / f"{name}.png").resolve())
    bpy.ops.render.render(write_still=True)


args.out.mkdir(parents=True, exist_ok=True)
for name in args.names or VIEWS:
    build(name)