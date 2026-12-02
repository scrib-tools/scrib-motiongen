# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender side of `motiongen creature` (MQ25): runs in a Python that has pip `bpy` and can load the Morrowind
Blender Plugin (Greatness7/io_scene_mw, GPL-3.0, read at ad56d1a; cloned outside every repo). The UniMate venv has
both. Reads the user's own Morrowind files; everything it writes stays local (Bethesda data is never committed).

  dump:   import <mesh.nif> with <x.kf> attached, write an npz: Blender bone names, parent indices, rest world
          matrices (bone head + orientation, Blender world, Z up), world matrices per frame at --fps over the whole
          keyframe timeline, and the text-key groups (start / loop start / loop stop / stop, frames at --fps).
  refglb: same import; for each clip of --refs ({name: {times, cycles, loop}}) build an action by sampling the
          keyframe pose at those times (one output frame per time, 30 fps; a frame in a later loop cycle adds that
          many loop travels to the root so the reference keeps moving forward), drop the source action and export a
          GLB with the skinned mesh and those actions (UniMate's rig_preprocess turns each into a clip).

Usage: python -I creatures_bpy.py dump|refglb --addon_parent C:/mbtest --nif <mesh.nif> --kf <x.kf> --out <file>
       [--refs refs.json] [--fps 30]
"""
import argparse, json, re, shutil, sys, tempfile
from pathlib import Path

import numpy as np

KEY = re.compile(r"^\s*([^:]+):\s*(start|stop|loop start|loop stop)\s*$", re.I)


def load(a):
    sys.path.insert(0, a.addon_parent)
    import bpy, addon_utils
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable("io_scene_mw", default_set=True)
    # the importer attaches <stem>.kf next to the NIF it imports (conversion/importer.py import_keyframe_data)
    tmp = Path(tempfile.mkdtemp(prefix="mq25-"))
    nif = tmp / Path(a.nif).name
    shutil.copy(a.nif, nif); shutil.copy(a.kf, nif.with_suffix(".kf"))
    bpy.ops.import_scene.mw(filepath=str(nif), attach_keyframe_data=True)
    shutil.rmtree(tmp, ignore_errors=True)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    # the armature object is the NIF root bone (Bip01): its own transform carries the root motion. Its rest is the
    # NIF's static transform, read before any frame is evaluated.
    return bpy, arm, np.array(arm.matrix_world)


def groups(sc, arm):
    """text keys -> {group: {start|loop start|loop stop|stop: seconds}}; this io_scene_mw keeps them as the action's
    pose markers (conversion/import_animation.py create_text_keys), older ones as timeline markers"""
    src_fps = sc.render.fps / sc.render.fps_base
    out = {}
    act = arm.animation_data.action if arm.animation_data else None
    for m in list(sc.timeline_markers) + (list(act.pose_markers) if act else []):
        for line in m.name.replace("\r", "").split("\n"):
            g = KEY.match(line)
            if g:
                out.setdefault(g.group(1).strip().lower(), {})[g.group(2).lower()] = m.frame / src_fps
    return out, src_fps


def set_time(sc, src_fps, t):
    fr = t * src_fps
    sc.frame_set(int(np.floor(fr)), subframe=float(fr - np.floor(fr)))


def dump(a):
    bpy, arm, arm_rest = load(a)
    sc = bpy.context.scene
    g, src_fps = groups(sc, arm)
    bones = list(arm.pose.bones)
    # joint 0 = the armature object (root-motion node), then the bones
    names = [arm.name] + [b.name for b in bones]; idx = {n: i for i, n in enumerate(names)}
    parents = [-1] + [idx[b.parent.name] if b.parent else 0 for b in bones]
    # rest = the pose right after import, before any frame is evaluated: the NIF scene-graph transforms (what the
    # game skeleton holds). The bones' edit rest is the skin bind pose, which differs on some rigs.
    rest = np.stack([arm_rest] + [arm_rest @ np.array(b.matrix) for b in bones])
    bind = np.stack([arm_rest] + [arm_rest @ np.array(b.bone.matrix_local) for b in bones])
    t0, t1 = sc.frame_start / src_fps, sc.frame_end / src_fps
    ts = np.arange(t0, t1 + 1e-9, 1.0 / a.fps)
    mats = np.zeros((len(ts), len(names), 4, 4))
    for i, t in enumerate(ts):
        set_time(sc, src_fps, t)
        mw = np.array(arm.matrix_world)
        mats[i] = np.stack([mw] + [mw @ np.array(b.matrix) for b in bones])
    np.savez(a.out, names=np.array(names), parents=np.array(parents), rest=rest, bind=bind, mats=mats, fps=a.fps, t0=t0,
             groups=json.dumps({k: {kk: round(vv - t0, 6) for kk, vv in v.items()} for k, v in g.items()}),
             meshes=np.array([o.name for o in bpy.data.objects if o.type == "MESH"]))
    print(f"dump: {len(names)} bones, {len(ts)} frames at {a.fps} fps (source {src_fps}), {len(g)} groups -> {a.out}")


def refglb(a):
    bpy, arm, arm_rest = load(a)
    from mathutils import Matrix
    sc = bpy.context.scene
    _, src_fps = groups(sc, arm)
    rest_inv = Matrix(arm_rest.tolist()).inverted()
    refs = json.loads(Path(a.refs).read_text())   # {name: {times, cycles, loop: [start, stop]}}
    src_action = arm.animation_data.action
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    # sample every pose first (under the source action), then key the new actions
    def root_space(pb):
        # the armature object stays at rest in the GLB: its motion moves into the parentless bones
        return rest_inv @ arm.matrix_world @ pb.matrix

    # the pose right after import is the NIF node rest (what the game skeleton holds); keep it to make it the GLB's
    # rest below, so UniMate's rest ("T-pose") is the creature as the game shows it, never the skin bind pose (which
    # is scattered on some rigs: nix-hound limbs metres apart)
    node_rest = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    order = []
    def visit(pb):
        order.append(pb)
        for c in pb.children:
            visit(c)
    for pb in arm.pose.bones:
        if pb.parent is None:
            visit(pb)
    def root_of(pb):
        while pb.parent is not None:
            pb = pb.parent
        return pb

    poses = {}
    for name, spec in refs.items():
        roots = [pb for pb in arm.pose.bones if pb.parent is None]
        ends = []
        for t in spec["loop"]:
            set_time(sc, src_fps, t)
            ends.append({pb.name: root_space(pb).translation.copy() for pb in roots})
        travel = {pb.name: ends[1][pb.name] - ends[0][pb.name] for pb in roots}
        frames = []
        for t, cyc in zip(spec["times"], spec["cycles"]):
            set_time(sc, src_fps, t)
            # every bone in the armature's rest frame; later loop cycles continue the travel (on the whole pose)
            fr = {pb.name: root_space(pb) for pb in arm.pose.bones}
            for pb in arm.pose.bones:
                fr[pb.name].translation = fr[pb.name].translation + cyc * travel[root_of(pb).name]
            frames.append(fr)
        poses[name] = frames
    apply_node_rest(bpy, arm, node_rest, src_action)
    basis = {}
    for name, frames in poses.items():
        out = []
        for fr in frames:
            b = {}
            for pb in order:
                R = pb.bone.matrix_local
                if pb.parent is None:
                    b[pb.name] = R.inverted() @ fr[pb.name]
                else:
                    Rp = pb.parent.bone.matrix_local
                    b[pb.name] = (fr[pb.parent.name] @ Rp.inverted() @ R).inverted() @ fr[pb.name]
            out.append(b)
        basis[name] = out
    sc.render.fps, sc.render.fps_base = int(a.fps), 1.0
    for name, frames in basis.items():
        act = bpy.data.actions.new(name)
        arm.animation_data.action = act
        for k, fr in enumerate(frames):
            for pb in arm.pose.bones:
                pb.matrix_basis = fr[pb.name]
                for path in ("location", "rotation_quaternion", "scale"):
                    pb.keyframe_insert(path, frame=k)
        act.use_fake_user = True
    arm.animation_data.action = None
    arm.matrix_world = Matrix(arm_rest.tolist())
    sc.timeline_markers.clear()
    # unskinned helper meshes (collision, shadow, effects) would confuse the skin-weight pruning
    for m in [o for o in bpy.data.objects if o.type == "MESH"]:
        if not any(md.type == "ARMATURE" for md in m.modifiers):
            bpy.data.objects.remove(m, do_unlink=True)
    bpy.ops.export_scene.gltf(filepath=a.out, export_format="GLB", export_animations=True, export_skins=True,
                              export_yup=True, export_animation_mode="ACTIONS", export_force_sampling=True,
                              export_frame_step=1)
    print(f"refglb: {len(basis)} clips -> {a.out}")


def apply_node_rest(bpy, arm, node_rest, src_action):
    """make the NIF node rest the armature's rest: pose = node rest, every skinned mesh's armature modifier applied
    (the mesh as the game shows it), pose applied as rest, the armature modifiers added back"""
    arm.animation_data.action = None
    bpy.data.actions.remove(src_action)
    for pb in arm.pose.bones:
        pb.matrix_basis = node_rest[pb.name]
    bpy.context.view_layer.update()
    skinned = []
    for m in [o for o in bpy.data.objects if o.type == "MESH"]:
        for md in [md for md in m.modifiers if md.type == "ARMATURE" and md.object == arm]:
            bpy.context.view_layer.objects.active = m
            bpy.ops.object.modifier_apply(modifier=md.name)
            skinned.append(m)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in skinned:
        md = m.modifiers.new("Armature", "ARMATURE")
        md.object = arm
    bpy.context.view_layer.update()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dump", "refglb"])
    ap.add_argument("--addon_parent", required=True); ap.add_argument("--nif", required=True)
    ap.add_argument("--kf", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--refs"); ap.add_argument("--fps", type=float, default=30.0)
    a = ap.parse_args()
    (dump if a.mode == "dump" else refglb)(a)


if __name__ == "__main__":
    main()
