"""Builds demo/key_scene.blend: a small animated key scene to try the extension on.

    Blender -b --factory-startup --python tests/make_demo.py

A hero walks a circle through a set with real depth while an artist's camera watches. The file
opens with the sidebar showing, the hero already chosen, and draft quality selected.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "addon"))

import bpy

import hologram_stage

FRAMES = 48


def material(name, color, glow=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Roughness"].default_value = 0.55
    if glow:
        shader.inputs["Emission Color"].default_value = (*color, 1.0)
        shader.inputs["Emission Strength"].default_value = glow
    return mat


def add(op, mat, **kwargs):
    op(**kwargs)
    obj = bpy.context.active_object
    obj.data.materials.append(mat)
    return obj


def main():
    bpy.ops.wm.read_factory_settings(use_empty=False)
    hologram_stage.register()
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.frame_start, scene.frame_end, scene.render.fps = 1, FRAMES, 24
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.012, 0.016, 0.03, 1.0)

    mesh = bpy.ops.mesh
    add(mesh.primitive_plane_add, material("Floor", (0.10, 0.12, 0.16)), size=30.0, location=(0.0, 4.0, 0.0))
    add(mesh.primitive_plane_add, material("Wall", (0.05, 0.10, 0.22)), size=30.0, location=(0.0, 12.0, 0.0), rotation=(math.radians(90.0), 0.0, 0.0))
    pillar = material("Pillar", (0.95, 0.45, 0.12), glow=0.6)
    for x, y in ((-2.2, 2.5), (2.2, 2.5), (-3.2, 6.0), (3.2, 6.0), (-4.2, 9.5), (4.2, 9.5)):
        add(mesh.primitive_cylinder_add, pillar, radius=0.25, depth=4.0, location=(x, y, 2.0))

    skin = material("Hero", (0.92, 0.86, 0.74))
    body = add(mesh.primitive_cone_add, skin, radius1=0.34, radius2=0.16, depth=1.25, location=(0.0, 0.0, 0.625))
    body.name = "Hero"
    head = add(mesh.primitive_monkey_add, material("Hero Head", (0.25, 0.85, 0.80), glow=0.25), size=0.62, location=(0.0, 0.0, 1.55))
    head.name = "Hero Head"
    bpy.ops.object.shade_smooth()
    bpy.context.view_layer.update()
    head.parent, head.matrix_parent_inverse = body, body.matrix_world.inverted()
    # One lap of a circle, facing along the path, so the display shows the hero from every side.
    for step in range(9):
        frame, angle = 1 + step * (FRAMES - 1) / 8.0, step * math.tau / 8.0
        body.location = (0.9 * math.sin(angle), 1.0 - 0.9 * math.cos(angle), 0.625)
        body.rotation_euler = (0.0, 0.0, angle)
        body.keyframe_insert("location", frame=frame)
        body.keyframe_insert("rotation_euler", frame=frame)

    for name, kind, location, energy, color in (("Key", "AREA", (-3.0, -3.0, 4.5), 900.0, (1.0, 0.95, 0.9)),
                                                ("Rim", "AREA", (3.5, 4.5, 3.5), 500.0, (0.55, 0.7, 1.0))):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, kind))
        scene.collection.objects.link(light)
        light.location, light.data.energy, light.data.color, light.data.size = location, energy, color, 3.0
        aim = light.constraints.new("TRACK_TO")
        aim.target, aim.track_axis, aim.up_axis = body, "TRACK_NEGATIVE_Z", "UP_Y"

    camera = bpy.data.objects.new("Artist Camera", bpy.data.cameras.new("Artist Camera"))
    scene.collection.objects.link(camera)
    camera.location, camera.rotation_euler, camera.data.lens = (0.0, -7.0, 1.25), (math.radians(89.0), 0.0, 0.0), 80.0
    scene.camera = camera

    st = scene.hologram_stage
    st.hero, st.quality, st.output_dir = body, "DRAFT", "//hologram"
    for obj in bpy.data.objects:
        obj.select_set(obj == body)
    bpy.context.view_layer.objects.active = body
    scene.frame_set(1)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces[0].show_region_ui = True
                area.spaces[0].region_3d.view_perspective = "CAMERA"
                area.spaces[0].shading.type = "MATERIAL"
    out = ROOT / "demo" / "key_scene.blend"
    out.parent.mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print("saved", out)


main()
