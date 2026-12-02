# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake a Morrowind creature's keyframe animation (x<name>.nif + x<name>.kf, from the user's own install) to world
joint positions at 30 fps, split into its animation groups by the text keys. Pip `bpy` + the Morrowind Blender Plugin
(Greatness7/io_scene_mw, GPL-3.0). Output stays local (Bethesda data, `private_only`).

Usage: python -I nif_anim_positions.py --addon_parent C:/mbtest --nif <xname.nif> --out <npz> [--scale 0.01]
npz: names [J], parents [J], groups (name, start_frame, stop_frame) [G], pos [F,J,3] (metres, Y up, as exported),
fps.
"""
import argparse, re, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addon_parent", required=True); ap.add_argument("--nif", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    sys.path.insert(0, a.addon_parent)
    import bpy, addon_utils
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable("io_scene_mw", default_set=True)
    bpy.ops.import_scene.mw(filepath=a.nif, attach_keyframe_data=True)
    sc = bpy.context.scene
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bones = list(arm.pose.bones)
    names = [b.name for b in bones]; idx = {n: i for i, n in enumerate(names)}
    parents = [idx[b.parent.name] if b.parent else -1 for b in bones]
    # text keys arrive as timeline markers ("Walk: Start", ...), at the scene frame rate
    rx = re.compile(r"^\s*([^:]+):\s*(start|stop)\s*$", re.I)
    opened, groups = {}, []
    for m in sorted(sc.timeline_markers, key=lambda m: m.frame):
        for line in m.name.replace("\r", "").split("\n"):
            g = rx.match(line)
            if not g:
                continue
            n, k = g.group(1).strip().lower(), g.group(2).lower()
            if k == "start":
                opened[n] = m.frame
            elif n in opened:
                groups.append((n, opened.pop(n), m.frame))
    src_fps = sc.render.fps / sc.render.fps_base
    f0, f1 = sc.frame_start, sc.frame_end
    ts = np.arange(f0 / src_fps, f1 / src_fps, 1.0 / a.fps)
    pos = np.zeros((len(ts), len(bones), 3))
    for i, t in enumerate(ts):
        fr = t * src_fps; sc.frame_set(int(fr), subframe=fr - int(fr))
        for j, b in enumerate(bones):
            p = arm.matrix_world @ b.head
            pos[i, j] = (p.x, p.z, -p.y)          # Blender Z-up -> Y-up, forward -Y -> +Z
    groups = [(n, int(round(s / src_fps * a.fps)) - int(round(f0 / src_fps * a.fps)),
               int(round(e / src_fps * a.fps)) - int(round(f0 / src_fps * a.fps))) for n, s, e in groups]
    np.savez(a.out, names=np.array(names), parents=np.array(parents), pos=pos, fps=a.fps,
             groups=np.array(groups, dtype=object), src_fps=src_fps)
    print("bones", len(bones), "frames", len(ts), "groups", len(groups), "src_fps", src_fps, "frame range", f0, f1)
    for g in groups:
        print(" ", g)


if __name__ == "__main__":
    main()
