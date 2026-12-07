# SPDX-License-Identifier: GPL-3.0-or-later
# Scrib OU5 use3 / use3b floor and low-top clips (2026-12-07). Pick by rule, never by eye.
"""usage: pick.py <generated root> <run folder> [--old <run folder>]   (env SCRIB_OBJECT_USE for grip poses)
Needs `motiongen grade` and `hubcheck` already run on the folder. Per take (30 fps): worst wrist error to the contact key
pose (cm), ankle drift over the take (cm, max of both feet) and at the end, lowest body joint (m), wrong-way knee / elbow
bend (deg), skate and whole-take jerk p99 (grades.json) and jerk p99 (third difference of joint positions, m/s^3) of
the Hips, Chest and RightHand in the window contact +- 0.3 s.
Rule: not gated, wrist error <= 1 cm, lowest >= -0.01, no wrong-way bend >= 5 deg; then (when any take has it) drift <=
2.5 cm; then the least worse of hips and chest window jerk p99, then whole-take jerk p99. Writes <run>/picks.json and
<run>/evals.json; with --old prints the same measures for the picks of that folder (old vs new)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

from motiongen import poses as P, soma

root = Path(sys.argv[1])
run = sys.argv[2]
old = sys.argv[sys.argv.index("--old") + 1] if "--old" in sys.argv else None
book = P.PoseBook(root, P.default_poses())
ix = P._ix
LIMBS = {"knee_l": ("LeftLeg", "LeftShin", "LeftFoot"), "knee_r": ("RightLeg", "RightShin", "RightFoot"),
         "elbow_l": ("LeftArm", "LeftForeArm", "LeftHand"), "elbow_r": ("RightArm", "RightForeArm", "RightHand")}
WIN_S = 0.3


def lm(local, rt):
    p = P.positions(local, rt)
    return p, P.heading(local, rt, p)


def char(p, h, rt, j):
    return P.to_char(p[ix(j)], (rt[0], rt[2]), h)


def bend(p, h, rt, ch):
    a, b, c = (char(p, h, rt, j) for j in ch)
    u, v = a - b, c - b
    return math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))), np.cross(u, v)


def refn(pose, ch):
    b = book.build(pose)
    p, h = lm(b.local, b.root)
    n = bend(p, h, b.root, ch)[1]
    return n / np.linalg.norm(n)


REF = {"knee_l": refn("floor.reach.r", LIMBS["knee_l"]), "knee_r": refn("floor.reach.r", LIMBS["knee_r"]),
       "elbow_l": refn("carry.bucket.two", LIMBS["elbow_l"]), "elbow_r": refn("carry.bucket.two", LIMBS["elbow_r"])}


def jerk_p99(pos, joint, lo, hi, fps):
    x = pos[:, ix(joint), :]
    j = np.diff(x, 3, axis=0) * fps ** 3  # frame k of j = third difference centred on k + 1.5
    a, b = max(0, lo - 2), min(len(j), hi - 1)
    return float(np.percentile(np.linalg.norm(j[a:b], axis=1), 99)) if b > a else float("nan")


def measure(path, grades):
    prov = json.loads(path.with_suffix(".prov.json").read_text(encoding="utf-8"))
    local, rt, _, fps = soma.read_soma_bvh(path)
    n = len(local)
    key = next(v for k, v in sorted(prov["constraints"].items()) if k.startswith("key_pose_") and "reach" in v["hub"])  # the contact key (not a half-way key)
    fr = key["frames"]
    kb = book.build(key["hub"][5:])
    kp, kh = lm(kb.local, kb.root)
    herr = 0.0
    for f in fr:
        p, h = lm(local[f], rt[f])
        for e, j in (("hand_r", "RightHand"), ("hand_l", "LeftHand")):
            if e in kb.ik:
                herr = max(herr, float(np.linalg.norm(char(p, h, rt[f], j) - char(kp, kh, kb.root, j))) * 100)
    pos = np.array([P.positions(local[k], rt[k]) for k in range(n)])
    drift, enddrift = [], []
    for j in ("LeftFoot", "RightFoot"):
        xz = pos[:, ix(j), [0, 2]]
        drift.append(float(np.max(np.linalg.norm(xz - xz[0], axis=1))) * 100)
        enddrift.append(float(np.linalg.norm(xz[-1] - xz[0])) * 100)
    low = float(pos[:, [ix(b) for b in P.BODY], 1].min())
    hyp = 0.0
    for k, ch in LIMBS.items():
        for f in range(n):
            p, h = lm(local[f], rt[f])
            ang, nn = bend(p, h, rt[f], ch)
            if nn @ REF[k] < 0:
                hyp = max(hyp, 180 - ang)
    c = sum(fr) / len(fr)
    lo, hi = int(round(c - WIN_S * fps)), int(round(c + WIN_S * fps))
    g = grades[path.stem]
    return dict(clip=path.stem, gated=bool(g["gates"]), herr=round(herr, 2), snap=prov.get("key_snap_cm"),
                drift=round(max(drift), 1), enddrift=round(max(enddrift), 1), low=round(low, 3), hyp=round(hyp, 1),
                skate=g["metrics"]["skate_cm_s"], jerk=g["metrics"]["jerk_p99"], contact=round(c / fps, 2),
                dur=round(n / fps, 2), pelvis_min=round(float(pos[:, ix("Hips"), 1].min()), 2),
                hips_j=round(jerk_p99(pos, "Hips", lo, hi, fps)), chest_j=round(jerk_p99(pos, "Chest", lo, hi, fps)),
                hand_j=round(jerk_p99(pos, "RightHand", lo, hi, fps)),
                hips_j_all=round(jerk_p99(pos, "Hips", 0, n, fps)), chest_j_all=round(jerk_p99(pos, "Chest", 0, n, fps)))


def evaluate(folder):
    U = root / folder
    grades = json.loads((U / "grades.json").read_text(encoding="utf-8"))
    return {d.name: [measure(t, grades) for t in sorted((d / "act").glob("*.bvh"))]
            for d in sorted(U.iterdir()) if d.name.startswith("use.")}


def pick(rows):
    ok = [r for r in rows if not r["gated"] and r["herr"] <= 1.0 and r["low"] >= -0.01 and r["hyp"] < 5]
    tight = [r for r in ok if r["drift"] <= 2.5]
    ok = tight or ok
    ok.sort(key=lambda r: (max(r["hips_j"], r["chest_j"]), r["jerk"]))
    return ok[0] if ok else None


res = evaluate(run)
(root / run / "evals.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
picks = {a: pick(r) for a, r in res.items()}
(root / run / "picks.json").write_text(json.dumps(picks, indent=1), encoding="utf-8")
oldpicks = None
if old:
    pf = root / old / "picks.json"  # a folder this script picked (its measures); else use3's first-batch picks file
    if pf.exists():
        oldpicks = json.loads(pf.read_text(encoding="utf-8"))
    else:
        og = json.loads((root / old / "grades.json").read_text(encoding="utf-8"))
        pf = root / old / "picks-object-use-batch3.json"
        oldpicks = {a: measure(root / v["file"], og) for a, v in json.loads(pf.read_text(encoding="utf-8")).items()}
print("| clip | take | dur | contact s | hand cm (pre-snap) | drift / end cm | skate | jerk p99 | hips/chest/hand jerk +-0.3 s | old hips/chest/hand |")
print("|---|---|---|---|---|---|---|---|---|---|")
for a, p in picks.items():
    if p is None:
        print(f"| {a} | NONE |")
        continue
    o = oldpicks.get(a) if oldpicks else None
    ot = f"{o['hips_j']}/{o['chest_j']}/{o['hand_j']}" if o else "-"
    print(f"| {a} | {p['clip'][-2:]} | {p['dur']} | {p['contact']} | {p['herr']} ({max(p['snap'].values()) if p['snap'] else '-'}) | "
          f"{p['drift']} / {p['enddrift']} | {p['skate']} | {p['jerk']} | {p['hips_j']}/{p['chest_j']}/{p['hand_j']} | {ot} |" + (f" {o['drift']}/{o['herr']}" if o else ""))
