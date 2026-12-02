# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert Morrowind NIF rigs to GLB for UniMate's rig_preprocess, with the pip `bpy` module and the Morrowind
Blender Plugin (Greatness7/io_scene_mw, GPL-3.0, cloned outside every repo; read at ad56d1a).

Usage: python -I nif_to_glb.py --addon_parent C:/mbtest --out rig.glb --nif a.nif [--nif b.nif ...] [--keep_anim]
      [--drop_bones regex]
The first NIF gives the armature; later NIFs (skins, body parts) are imported into the same scene. Output stays local:
Bethesda meshes are never committed or shipped.
"""
import argparse, re, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addon_parent", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--nif", action="append", required=True); ap.add_argument("--keep_anim", action="store_true")
    ap.add_argument("--drop_bones", default="", help="regex of bone names to delete (e.g. fingers) before export")
    ap.add_argument("--list", action="store_true", help="print the armature bones and stop")
    a = ap.parse_args()
    sys.path.insert(0, a.addon_parent)
    import bpy, addon_utils
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable("io_scene_mw", default_set=True)
    for i, nif in enumerate(a.nif):
        bpy.ops.import_scene.mw(filepath=nif, ignore_animations=not a.keep_anim)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    print("armatures", [(o.name, len(o.data.bones)) for o in arms], "meshes", len(meshes))
    if a.list:
        for o in arms:
            for b in o.data.bones:
                print(o.name, b.name, b.parent.name if b.parent else "-")
        return
    if a.drop_bones:
        rx = re.compile(a.drop_bones, re.I)
        for o in arms:
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.mode_set(mode="EDIT")
            for eb in list(o.data.edit_bones):
                if rx.search(eb.name):
                    o.data.edit_bones.remove(eb)
            bpy.ops.object.mode_set(mode="OBJECT")
    # unskinned helper meshes (collision, shadow, effects) would confuse the skin-weight pruning: drop meshes with no armature modifier
    for m in meshes:
        if not any(md.type == "ARMATURE" for md in m.modifiers):
            bpy.data.objects.remove(m, do_unlink=True)
    bpy.ops.export_scene.gltf(filepath=a.out, export_format="GLB", export_animations=a.keep_anim, export_skins=True,
                              export_yup=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
