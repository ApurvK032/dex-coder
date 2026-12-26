"""Draw a recorded episode in Blender. Shapes and poses come only from the recording; materials, room and lights are decoration.

    python render_blender.py SCENE.npz OUT.png --time 14.3 [--size 1920 1080] [--samples 256]
"""

import argparse
import json
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector


def material(name, color, rough=0.5, metal=0.0, coat=0.0, bump=0.0, bump_scale=300.0, rough_var=0.0):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.12
    if bump or rough_var:
        co = nt.nodes.new("ShaderNodeTexCoord")
        if bump:
            n = nt.nodes.new("ShaderNodeTexNoise")
            n.inputs["Scale"].default_value = bump_scale
            nt.links.new(co.outputs["Object"], n.inputs["Vector"])
            k = nt.nodes.new("ShaderNodeBump")
            k.inputs["Strength"].default_value = bump
            k.inputs["Distance"].default_value = 0.0005
            nt.links.new(n.outputs[0], k.inputs["Height"])
            nt.links.new(k.outputs["Normal"], b.inputs["Normal"])
        if rough_var:
            n = nt.nodes.new("ShaderNodeTexNoise")
            n.inputs["Scale"].default_value = 6
            n.inputs["Detail"].default_value = 6
            nt.links.new(co.outputs["Object"], n.inputs["Vector"])
            r = nt.nodes.new("ShaderNodeMapRange")
            r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = 0.3, 0.7
            r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = rough - rough_var, rough + rough_var
            nt.links.new(n.outputs[0], r.inputs["Value"])
            nt.links.new(r.outputs[0], b.inputs["Roughness"])
    return mat


def wood(name, dark, light, along):
    """Fine grain: noise stretched along one axis of the part."""
    mat = material(name, light, rough=0.42, coat=0.15)
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    co, mp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = [1.2 if i == along else 22 for i in range(3)]
    nt.links.new(co.outputs["Object"], mp.inputs["Vector"])
    big, fine = nt.nodes.new("ShaderNodeTexNoise"), nt.nodes.new("ShaderNodeTexNoise")
    big.inputs["Scale"].default_value, big.inputs["Detail"].default_value, big.inputs["Distortion"].default_value = 1.0, 8, 0.6
    fine.inputs["Scale"].default_value, fine.inputs["Detail"].default_value = 9.0, 10
    for n in (big, fine):
        nt.links.new(mp.outputs[0], n.inputs["Vector"])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    add.inputs[1].default_value = 0.35
    nt.links.new(fine.outputs[0], add.inputs[0])
    nt.links.new(big.outputs[0], add.inputs[2])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.45, (*dark, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.85, (*light, 1)
    nt.links.new(add.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    k = nt.nodes.new("ShaderNodeBump")
    k.inputs["Strength"].default_value, k.inputs["Distance"].default_value = 0.12, 0.0006
    nt.links.new(add.outputs[0], k.inputs["Height"])
    nt.links.new(k.outputs["Normal"], b.inputs["Normal"])
    return mat


def concrete():
    mat = material("floor", (0.3, 0.3, 0.3), rough=0.34, rough_var=0.1)
    nt = mat.node_tree
    b = nt.nodes["Principled BSDF"]
    co = nt.nodes.new("ShaderNodeTexCoord")
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = 1.6, 12, 0.62
    nt.links.new(co.outputs["Object"], n.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.3, (0.17, 0.17, 0.175, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.72, (0.36, 0.355, 0.345, 1)
    nt.links.new(n.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    return mat


def box(name, half, mat, at=(0, 0, 0), bevel=0.0, turn=0.0):
    me = bpy.data.meshes.new(name)
    v = [(x * half[0], y * half[1], z * half[2]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    me.from_pydata(v, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    me.materials.append(mat)
    ob.matrix_world = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, "Z")
    if bevel:
        m = ob.modifiers.new("bevel", "BEVEL")
        m.width, m.segments = bevel, 4
        me.shade_smooth()
        m.harden_normals = True
    return ob


def light(name, at, target, size, power, color=(1, 1, 1)):
    d = bpy.data.lights.new(name, "AREA")
    d.shape, d.size, d.size_y, d.energy, d.color = "RECTANGLE", size[0], size[1], power, color
    ob = bpy.data.objects.new(name, d)
    bpy.context.collection.objects.link(ob)
    ob.location = at
    ob.rotation_euler = (Vector(target) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    return ob


def build(scene_file):
    """The recorded parts, each with its look. Returns the parts and the arrays that move them."""
    with np.load(scene_file) as z:
        data = {k: z[k] for k in z.files}
    parts = json.loads(str(data["parts"]))
    shell = material("shell", (0.56, 0.57, 0.585), rough=0.36, metal=0.45, coat=0.25, bump=0.05, bump_scale=900)
    dark = material("dark", (0.018, 0.018, 0.02), rough=0.3, coat=0.5)
    joint = material("joint", (0.2, 0.205, 0.215), rough=0.4, metal=0.6, bump=0.05, bump_scale=900)
    looks = {
        "table_top": wood("top", (0.30, 0.165, 0.075), (0.62, 0.40, 0.22), 1), "table_leg": material("leg", (0.03, 0.03, 0.032), rough=0.45, bump=0.1),
        "bin": material("bin", (0.80, 0.80, 0.78), rough=0.42, bump=0.06, bump_scale=700),
        "block_red": material("red", (0.50, 0.028, 0.022), rough=0.33, coat=0.3, bump=0.05), "block_green": material("green", (0.02, 0.30, 0.055), rough=0.33, coat=0.3, bump=0.05),
        "block_blue": material("blue", (0.018, 0.09, 0.55), rough=0.33, coat=0.3, bump=0.05),
    }
    objects = []
    for i, p in enumerate(parts):
        if "half_size" in p:
            look = next(m for k, m in looks.items() if p["name"].startswith(k))
            bevel = 0.0035 if p["name"].startswith("block") else 0.004 if p["name"].startswith("table") else 0.0012
            objects.append(box(p["name"], p["half_size"], look, bevel=bevel))
            continue
        me = bpy.data.meshes.new(p["name"])
        me.from_pydata(data[f"vert_{i}"].tolist(), [], data[f"face_{i}"].tolist())
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(32))
        me.materials.append(dark if p["material"] == "black" else joint if "hand" in p["name"] and "palm" not in p["name"] else shell)
        ob = bpy.data.objects.new(p["name"], me)
        bpy.context.collection.objects.link(ob)
        objects.append(ob)
    return objects, data


def pose(objects, data, step):
    for i, ob in enumerate(objects):
        ob.matrix_world = Matrix.Translation(data["pos"][step, i]) @ Matrix(data["rot"][step, i].reshape(3, 3).tolist()).to_4x4()


def room():
    wall = material("wall", (0.50, 0.50, 0.485), rough=0.85, bump=0.15, bump_scale=120)
    box("floor", (6, 6, 0.05), concrete(), (0, 0, -0.05))
    box("back wall", (0.05, 6, 2), wall, (-2.6, 0, 2))
    box("skirting", (0.01, 6, 0.05), material("skirting", (0.08, 0.08, 0.085), rough=0.5), (-2.54, 0, 0.05))
    # A plain workbench and shelf far behind, out of focus
    metal, ply = material("rack", (0.05, 0.055, 0.06), rough=0.4, metal=0.5), wood("ply", (0.36, 0.22, 0.11), (0.62, 0.44, 0.27), 1)
    for y in (0.75, 2.35):
        for x in (-2.45, -2.05):
            box("post", (0.02, 0.02, 1.0), metal, (x, y, 1.0))
    for z in (0.35, 0.85, 1.35, 1.9):
        box("shelf", (0.22, 0.82, 0.015), ply, (-2.25, 1.55, z), bevel=0.003)
    tones = [(0.03, 0.12, 0.2), (0.45, 0.42, 0.36), (0.35, 0.09, 0.04), (0.08, 0.08, 0.09), (0.5, 0.5, 0.5), (0.05, 0.16, 0.12)]
    rng = np.random.default_rng(3)
    for z in (0.35, 0.85, 1.35):
        y = 0.85
        while y < 2.2:
            w, h = rng.uniform(0.07, 0.17), rng.uniform(0.08, 0.17)
            box("crate", (0.12, w, h), material("crate", tones[rng.integers(len(tones))], rough=0.55), (-2.25, y + w, z + 0.015 + h), bevel=0.008)
            y += 2 * w + rng.uniform(0.02, 0.12)
    box("bench", (0.3, 0.9, 0.025), ply, (-2.2, -1.6, 0.88), bevel=0.004)
    for y in (-2.45, -0.75):
        box("bench leg", (0.27, 0.03, 0.43), metal, (-2.2, y, 0.43))
    box("monitor", (0.015, 0.31, 0.18), material("screen", (0.01, 0.012, 0.016), rough=0.15), (-2.3, -1.45, 1.26), bevel=0.004)
    box("stand", (0.03, 0.04, 0.1), metal, (-2.33, -1.45, 1.0))


def stage(eye, look, lens, focus, fstop, size, samples):
    """Room, lights, camera and render settings, the same for stills and video."""
    scene = bpy.context.scene
    room()
    world = bpy.data.worlds.new("world")
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.85, 1.0, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.16
    scene.world = world
    target = (0.15, 0, 0.95)
    light("window", (1.1, -2.6, 2.3), target, (1.5, 1.3), 105, (1.0, 0.94, 0.86))
    light("ceiling", (0.4, 0.5, 3.1), target, (2.4, 1.2), 17, (0.93, 0.965, 1.0))
    light("rim", (-1.7, 1.7, 2.5), (0, 0, 1.15), (1.0, 1.0), 60, (0.84, 0.92, 1.0))

    cam = bpy.data.cameras.new("camera")
    cam.lens = lens
    ob = bpy.data.objects.new("camera", cam)
    bpy.context.collection.objects.link(ob)
    eye, look = Vector(eye), Vector(look)
    ob.location = eye
    ob.rotation_euler = (look - eye).to_track_quat("-Z", "Y").to_euler()
    cam.dof.use_dof, cam.dof.focus_distance, cam.dof.aperture_fstop = True, (Vector(focus) - eye).dot((look - eye).normalized()), fstop
    scene.camera = ob

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.image_settings.file_format = "PNG"
    return scene


def main():
    a = argparse.ArgumentParser()
    a.add_argument("scene")
    a.add_argument("out")
    a.add_argument("--time", type=float, default=14.3)
    a.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    a.add_argument("--samples", type=int, default=256)
    a.add_argument("--eye", type=float, nargs=3, default=(1.55, -0.66, 1.46))
    a.add_argument("--look", type=float, nargs=3, default=(0.14, 0.0, 0.985))
    a.add_argument("--lens", type=float, default=38)
    a = a.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects, data = build(a.scene)
    step = int(np.abs(data["t"] - a.time).argmin())
    pose(objects, data, step)
    names = [p["name"] for p in json.loads(str(data["parts"]))]
    scene = stage(a.eye, a.look, a.lens, data["pos"][step, names.index("block_red")], 5.6, a.size, a.samples)
    scene.render.filepath = a.out
    bpy.ops.render.render(write_still=True)
    print("step", step, "time", float(data["t"][step]))


if __name__ == "__main__":
    main()
