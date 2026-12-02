# SPDX-License-Identifier: GPL-3.0-or-later
"""UniMate side of `motiongen creature build` (MQ25): runs in the UniMate venv (Python 3.10), imports the clone's own
decoder (unimate/utils/motion_utils.py, read at b78c780) so the motion is read exactly as UniMate drives a mesh.

  decode --asset <rig dir> --samples <samples dir> --out <dir>
    per generated take (not the `-gt_` clamped references): world rotations W [T,J,3,3] (deltas from UniMate's rest),
    FK positions from the rotation channels with the cond's `tpos_offsets` (what drives a mesh), the model's own
    joint-position channels (RIC), and the cond's rest positions / names / which joints carry a rotation. FK with
    `offsets` instead is wrong even on ground truth (MQ17 finding); FK vs RIC is reported in body heights.
"""
import argparse, glob, json, os, sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["decode"])
    ap.add_argument("--unimate", required=True); ap.add_argument("--asset", required=True)
    ap.add_argument("--samples", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gt", action="store_true", help="decode the clamped references (`-gt_`) instead of the takes")
    a = ap.parse_args()
    sys.path.insert(0, a.unimate); os.chdir(a.unimate)
    from unimate.utils.motion_utils import (hml_rotations_to_bvh_quaternions, recover_unimate_joint_pos_from_ric,
                                            recover_unimate_joint_pos_from_rot, recover_unimate_root_quat_and_pos)
    e = np.load(os.path.join(a.asset, "cond.npy"), allow_pickle=True).item()
    name = list(e.keys())[0]; c = e[name]
    par = np.array(c["parents"]); off = np.array(c["tpos_offsets"], np.float64)
    tpos = np.array(c["tpos_first_frame"], np.float64)
    J = len(par)
    has_child = np.zeros(J, bool)
    for j, p in enumerate(par[1:], 1):
        has_child[p] = True
    rest = np.zeros_like(off)
    for j in range(J):
        rest[j] = off[j] + (rest[par[j]] if par[j] >= 0 else 0)
    H = rest[:, 1].max() - rest[:, 1].min()
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(os.path.join(a.samples, "**", "motions", "*.npy"), recursive=True)):
        base = os.path.basename(f)
        if ("-gt_" in base) != a.gt:
            continue
        data = np.load(f).astype(np.float64)
        q = hml_rotations_to_bvh_quaternions(data[:, :, 3:9], par)          # local, BVH order, rest = identity
        L = q.transforms()                                                   # [T,J,3,3]
        W = np.zeros_like(L)
        for j in range(J):
            W[:, j] = L[:, j] if par[j] < 0 else W[:, par[j]] @ L[:, j]
        _, r_pos = recover_unimate_root_quat_and_pos(data[:, 0])
        P = np.zeros(L.shape[:2] + (3,))
        for j in range(J):
            P[:, j] = r_pos if par[j] < 0 else P[:, par[j]] + np.einsum("tij,j->ti", W[:, par[j]], off[j])
        fk = recover_unimate_joint_pos_from_rot(data, par, off.copy())
        ric = recover_unimate_joint_pos_from_ric(data)
        own_fk_err = float(np.abs(P - fk).max())
        if own_fk_err > 1e-6:
            raise SystemExit(f"{base}: world-rotation FK differs from UniMate's own by {own_fk_err}")
        np.savez(os.path.join(a.out, base.replace(".npy", ".npz")), W=W, P=P, ric=ric, tpos=tpos,
                 names=np.array([str(x) for x in c["joint_names"]]), labels=np.array([str(x) for x in c["clean_joint_names"]]),
                 parents=par, has_child=has_child, rest_height=H,
                 fk_vs_ric_bh=float(np.linalg.norm(P - ric, axis=-1).mean() / H),
                 tpos_vs_rest=float(np.abs(rest - (tpos - tpos[0] + rest[0])).max()))
        n += 1
    print(f"decode: {n} takes -> {a.out}")


if __name__ == "__main__":
    main()
