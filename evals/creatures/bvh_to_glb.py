# SPDX-License-Identifier: GPL-3.0-or-later
"""SOMA BVH -> animated GLB for UniMate's rig_preprocess (pip bpy). Drops bones by regex (SOMA-77 fingers: the
UniML3D models take at most 71 joints).
Usage: python -I bvh_to_glb.py <in.bvh> <out.glb> [--drop regex]"""
import argparse, re
import bpy

ap = argparse.ArgumentParser()
ap.add_argument("bvh"); ap.add_argument("out"); ap.add_argument("--drop", default=r"Hand(Thumb|Index|Middle|Ring|Pinky)")
a = ap.parse_args()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_anim.bvh(filepath=a.bvh, global_scale=0.01, axis_forward="-Z", axis_up="Y", update_scene_fps=True)
o = next(o for o in bpy.data.objects if o.type == "ARMATURE")
rx = re.compile(a.drop)
bpy.context.view_layer.objects.active = o
bpy.ops.object.mode_set(mode="EDIT")
for eb in list(o.data.edit_bones):
    if rx.search(eb.name):
        o.data.edit_bones.remove(eb)
bpy.ops.object.mode_set(mode="OBJECT")
print("bones", len(o.data.bones), "frames", bpy.context.scene.frame_end)
bpy.ops.export_scene.gltf(filepath=a.out, export_format="GLB", export_animations=True, export_yup=True)
