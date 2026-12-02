# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a motionbricks-anything `dataset.npz` + `creature.json` from one Morrowind creature's own clips
(MQ18 smoke run only: the result is Bethesda-derived, stays local, `private_only`).

In: the npz of nif_anim_positions.py (world joint positions at 30 fps) and the creature's .kf (text keys, via es3).
Y is up as baked; forward is tail -> head; positions are scaled to metres.
Train split: every animation group. Held-out split: the locomotion cycles looped to >= 128 frames (the library
wants held-out windows of 128 frames or more; no Morrowind creature group is that long).

Usage: python -I mw_creature_dataset.py --anim guar_anim.npz --kf xguar.kf --es3 <io_scene_mw/lib> --mb <creatures dir>
       --out <work dir> --root "Bip01 Spine" --front "Bip01 Head" --back "Bip01 Tail" --feet "Bip01 Toe" [--metres_per_unit 0.0142]
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    for k in ("anim", "kf", "es3", "mb", "out", "root", "front", "back", "feet"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--metres_per_unit", type=float, default=1.0)
    ap.add_argument("--loco", default=r"^(walk|run)forward$")
    a = ap.parse_args()
    sys.path.insert(0, a.es3); sys.path.insert(0, a.mb); sys.path.insert(0, str(Path(__file__).parent))
    from es3 import nif
    from creature.features import features
    import mw_creature_motion as mcm
    z = np.load(a.anim, allow_pickle=True)
    names = [str(n) for n in z["names"]]; parents = [int(p) for p in z["parents"]]; pos = z["pos"] * a.metres_per_unit
    J = len(names); ix = {n: i for i, n in enumerate(names)}
    feet = [i for i, n in enumerate(names) if n.startswith(a.feet) and not any(names[c].startswith(a.feet) and parents[c] == i for c in range(J))]
    root, front, back = ix[a.root], ix[a.front], ix[a.back]
    # orientation: up = mean(spine) - mean(feet) over all frames; forward = back -> front, made orthogonal to up
    # the baked positions are already Y up (nif_anim_positions.py); forward = tail -> head over the first second,
    # flattened (the first group is an idle on every Morrowind creature seen)
    q = pos[:30]
    up = np.array([0.0, 1.0, 0.0])
    fw = (q[:, front] - q[:, back]).mean(0); fw -= up * (fw @ up); fw /= np.linalg.norm(fw)
    left = np.cross(up, fw)          # Y up, Z forward -> +X is left
    R = np.stack([left, up, fw])     # rows: new X, Y, Z
    pos = pos @ R.T
    s = nif.NiStream(); s.load(a.kf)
    keys = []
    for o in s.objects_of_type(nif.NiTextKeyExtraData):
        keys += [(k[0], k[1]) for k in o.keys]
    groups = mcm.groups(sorted(keys, key=lambda k: k[0]))
    t0 = min(t for t, _ in keys)
    spec = dict(root=root, front=front, feet=feet)
    out = dict(pose=[], root=[], local=[], starts=[], lens=[], names=[], split=[]); n = 0
    loco = re.compile(a.loco)

    def add(clip, name, split):
        nonlocal n
        f = features(clip, spec)
        L = len(f["pose"])
        for k in ("pose", "root", "local"):
            out[k].append(f[k])
        out["starts"].append(n); out["lens"].append(L); out["names"].append(name); out["split"].append(split); n += L

    report = []
    for g, (s0, s1) in sorted(groups.items()):
        i0, i1 = int(round((s0 - t0) * 30)) + 1, int(round((s1 - t0) * 30))   # one frame in from each key: no seam frames
        clip = pos[i0:min(i1, len(pos))]
        if len(clip) < 8:
            continue
        add(clip, g, "train")
        report.append((g, len(clip)))
        if loco.match(g.replace(" ", "")):
            reps = int(np.ceil(140 / max(1, len(clip) - 1)))
            # loop the cycle: each repeat continues from where the previous one ended (root moved on)
            parts = [clip]
            for _ in range(reps - 1):
                d = parts[-1][-1] - clip[0]; d[:, 1] = 0
                parts.append(clip[1:] + d[0])
            add(np.concatenate(parts), g + "_looped", "val")
    pose = np.concatenate(out["pose"]); rootv = np.concatenate(out["root"])
    pm, ps = pose.mean(0), pose.std(0) + 1e-3; C = len(feet); pm[-C:] = 0; ps[-C:] = 1
    wd = Path(a.out); wd.mkdir(parents=True, exist_ok=True)
    np.savez(wd / "dataset.npz", pose=pose, root=rootv, local=np.concatenate(out["local"]), starts=np.array(out["starts"]),
             lens=np.array(out["lens"]), names=np.array(out["names"]), split=np.array(out["split"]), pose_mean=pm, pose_std=ps,
             root_mean=rootv.mean(0), root_std=rootv.std(0) + 1e-3)
    # mirror map from .L/.R names
    def mate(nm):
        return nm.replace(".L", ".#").replace(".R", ".L").replace(".#", ".R")
    mirror = [ix.get(mate(nm), i) for i, nm in enumerate(names)]
    lf = next(i for i, nm in enumerate(names) if nm.endswith("Thigh.L")); rf = mirror[lf]
    cfg = dict(name=Path(a.anim).stem, data="dataset.npz", out="train", fps=30, heads=5, levels=[8, 8],
               skeleton=dict(joints=names, parents=parents, contacts=feet, root=root, front=front, mirror=mirror,
                             orient=dict(left=names[lf], right=names[rf], front=names[front], back=names[back])),
               eval=dict(walk=1.0, trot=2.0, back=-0.3, slow=0.5, turn=0.6, turn_trot=0.5, turn_stand=0.6))
    json.dump(cfg, open(wd / "creature.json", "w"), indent=1)
    tr = sum(l for l, sp in zip(out["lens"], out["split"]) if sp == "train"); va = sum(l for l, sp in zip(out["lens"], out["split"]) if sp == "val")
    speed = np.hypot(rootv[:, 0], rootv[:, 1])
    print(json.dumps(dict(joints=J, feet=[names[f] for f in feet], train_frames=tr, train_seconds=round(tr / 30, 1), val_frames=va,
                          groups=report, height_m=round(float(pos[0, :, 1].max() - pos[0, :, 1].min()), 3),
                          root_speed_pct_50_90_max=[round(float(x), 2) for x in np.percentile(speed, [50, 90, 100])])))


if __name__ == "__main__":
    main()
