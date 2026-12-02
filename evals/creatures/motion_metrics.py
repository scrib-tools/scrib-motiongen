# SPDX-License-Identifier: GPL-3.0-or-later
"""Simple numeric checks on generated motion, for any rig: foot slide, ground penetration, jitter, root travel.
Numbers only (the look is the owner's). Works on UniMate samples (.npy features + the asset's cond.npy, FK through
UniMate's own recover_unimate_joint_pos_from_rot) and on BVH files (own FK, channel order as written), so UniMate,
Kimodo and MotionBricks takes are measured the same way.

Units: BH = the rig's rest height (max - min joint height in its rest pose); seconds at the clip's frame rate.
- slide_bhps: mean horizontal speed of foot joints while in contact (height < floor + 0.04 BH; floor = 5th percentile
  of the lowest foot per frame), BH/s
- hover_bh: that floor minus the ground (feet floating above, or below if negative), BH
- contact_share: share of foot-frames in contact
- skate_ratio: of foot-frames lower than floor + 0.03 BH (about 5 cm on a 1.8 m human), the share moving faster than
  0.42 BH/s horizontally (about 2.5 cm per frame at 30 fps); our own threshold pair, the same for every take
- pen_bh: lowest joint height below the ground (0 = none), BH; ground = 0 for UniMate (its canonical frame is
  grounded), the BVH's floor (y = 0) for BVH
- jitter_bhps2: mean joint acceleration magnitude, BH/s^2
- travel_bh: horizontal root displacement first -> last frame, BH

Usage:
  python -I motion_metrics.py unimate <samples_dir> --asset <name>=<asset_dir> [...] --feet <name>=<regex> [...] [--unimate C:/mbtest/unimate]
  python -I motion_metrics.py bvh <file.bvh> [...] --feet any=<regex>
Prints one JSON line per take.
"""
import argparse, glob, json, os, re, sys
import numpy as np


def measures(pos, feet, fps, H, ground=0.0, root=0):
    """pos [T,J,3] Y up; feet joint ids; H rest height (same unit)."""
    p = pos / H; g = ground / H
    f = p[:, feet]
    floor = float(np.percentile(f[..., 1].min(1), 5))   # the clip's own floor: where its feet actually stand
    h = f[..., 1] - floor
    contact = h < 0.04
    v = np.linalg.norm(f[1:, :, [0, 2]] - f[:-1, :, [0, 2]], axis=-1) * fps
    c = contact[1:] & contact[:-1]
    acc = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=-1) * fps * fps
    low = (h[1:] < 0.03) & (h[:-1] < 0.03)
    skate = float((v[low] > 0.42).mean()) if low.any() else None
    return dict(frames=len(p), skate_ratio=None if skate is None else round(skate, 3), slide_bhps=round(float(v[c].mean()), 4) if c.any() else None,
                contact_share=round(float(c.mean()), 3), pen_bh=round(float(max(0.0, g - p[..., 1].min())), 4), hover_bh=round(floor - g, 4),
                jitter_bhps2=round(float(acc.mean()), 3),
                travel_bh=round(float(np.linalg.norm(p[-1, root, [0, 2]] - p[0, root, [0, 2]])), 3))


# ---------------------------------------------------------------- BVH
def euler_to_mat(angles_deg, order):
    R = np.broadcast_to(np.eye(3), angles_deg.shape[:-1] + (3, 3)).copy()
    for k, ax in enumerate(order):
        a = np.radians(angles_deg[..., k]); c, s = np.cos(a), np.sin(a)
        M = np.zeros(a.shape + (3, 3)); i = "XYZ".index(ax)
        M[..., i, i] = 1
        j, l = [(1, 2), (0, 2), (0, 1)][i]
        M[..., j, j] = c; M[..., l, l] = c
        if ax == "Y":
            M[..., j, l] = s; M[..., l, j] = -s
        else:
            M[..., j, l] = -s; M[..., l, j] = s
        R = R @ M
    return R


def read_bvh(path):
    toks = open(path).read().split()
    names, parents, offsets, chans = [], [], [], []
    stack, i = [], 0
    while toks[i] != "MOTION":
        t = toks[i]
        if t in ("ROOT", "JOINT"):
            names.append(toks[i + 1]); parents.append(stack[-1] if stack else -1); i += 2
        elif t == "End":
            names.append(names[stack[-1]] + "_end"); parents.append(stack[-1]); i += 2
            # End Site: { OFFSET x y z }
            offsets.append([float(x) for x in toks[i + 2:i + 5]]); chans.append([]); i += 6
            continue
        elif t == "{":
            stack.append(len(names) - 1); i += 1
        elif t == "}":
            stack.pop(); i += 1
        elif t == "OFFSET":
            offsets.append([float(x) for x in toks[i + 1:i + 4]]); i += 4
        elif t == "CHANNELS":
            n = int(toks[i + 1]); chans.append(toks[i + 2:i + 2 + n]); i += 2 + n
        else:
            i += 1
    n_frames = int(toks[i + 2]); ft = float(toks[i + 5]); data = np.array(toks[i + 6:], float).reshape(n_frames, -1)
    J = len(names); off = np.array(offsets); par = np.array(parents)
    G = np.zeros((n_frames, J, 3, 3)); P = np.zeros((n_frames, J, 3)); col = 0
    for j in range(J):
        ch = chans[j]; pos = np.tile(off[j], (n_frames, 1)); rot = np.zeros((n_frames, 3)); order = ""
        for c in ch:
            if c.endswith("position"):
                pos[:, "XYZ".index(c[0])] = data[:, col]
            else:
                rot[:, len(order)] = data[:, col]; order += c[0]
            col += 1
        L = euler_to_mat(rot[:, :len(order)], order) if order else np.broadcast_to(np.eye(3), (n_frames, 3, 3))
        if par[j] < 0:
            G[:, j] = L; P[:, j] = pos
        else:
            G[:, j] = G[:, par[j]] @ L; P[:, j] = P[:, par[j]] + np.einsum("tij,tj->ti", G[:, par[j]], pos)
    # rest positions (all channels zero, offsets only) for the body height
    R = np.zeros((J, 3))
    for j in range(J):
        R[j] = off[j] + (R[par[j]] if par[j] >= 0 else 0)
    return names, P, 1.0 / ft, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["unimate", "bvh"]); ap.add_argument("inputs", nargs="+")
    ap.add_argument("--asset", action="append", default=[]); ap.add_argument("--feet", action="append", default=[])
    ap.add_argument("--unimate", default="C:/mbtest/unimate"); ap.add_argument("--root", default="Hips")
    a = ap.parse_args()
    feet_rx = dict(x.split("=", 1) for x in a.feet)
    if a.mode == "bvh":
        rx = re.compile(feet_rx.get("any", r"Foot|ToeBase"))
        for path in a.inputs:
            for f in sorted(glob.glob(path)):
                names, P, fps, R = read_bvh(f)
                feet = [j for j, n in enumerate(names) if rx.search(n) and not n.endswith("_end")]
                H = R[:, 1].max() - R[:, 1].min()
                root = names.index(a.root) if a.root in names else 0
                print(json.dumps(dict(take=os.path.basename(f), **measures(P, feet, fps, H, 0.0, root))))
        return
    sys.path.insert(0, a.unimate); os.chdir(a.unimate)
    from unimate.utils.motion_utils import recover_unimate_joint_pos_from_ric, recover_unimate_joint_pos_from_rot
    assets = {}  # file-name prefix (asset name or in-betweening case id) -> cond entry
    for x in a.asset:
        name, d = x.split("=", 1)
        e = np.load(os.path.join(d, "cond.npy"), allow_pickle=True).item(); assets[name] = list(e.values())[0]
    for sd in a.inputs:
        for f in sorted(glob.glob(os.path.join(sd, "**", "*.npy"), recursive=True)):
            base = os.path.basename(f)
            name = next((n for n in sorted(assets, key=len, reverse=True) if base.startswith(n + "-")), None)
            if name is None or "-gt_" in base:
                continue
            e = assets[name]; data = np.load(f)
            # the feature rotations are relative to the canonical T-pose: FK takes `tpos_offsets` (with `offsets`, the
            # rig's own bone frames, FK is wrong even on ground-truth features)
            par, off = np.array(e["parents"]), np.array(e["tpos_offsets"], np.float64)
            # positions: the model's own joint-position channels (RIC); FK of its rotation channels (what drives a mesh)
            # is reported as its mean distance from them
            pos = recover_unimate_joint_pos_from_ric(data.astype(np.float64))
            fk = recover_unimate_joint_pos_from_rot(data.astype(np.float64), par, off.copy())
            rest = np.zeros_like(off)
            for j in range(len(par)):
                rest[j] = off[j] + (rest[par[j]] if par[j] >= 0 else 0)
            H = rest[:, 1].max() - rest[:, 1].min()
            labels = [str(n) for n in e["clean_joint_names"]]
            rx = re.compile(feet_rx.get(name, r"Foot|Toe"))
            feet = [j for j, n in enumerate(labels) if rx.search(n)]
            out = dict(take=base, asset=name, feet=len(feet), **measures(pos, feet, 30, H, 0.0, 0),
                       fk_vs_ric_bh=round(float(np.linalg.norm(fk - pos, axis=-1).mean() / H), 4))
            print(json.dumps(out))


if __name__ == "__main__":
    main()
