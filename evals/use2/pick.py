# SPDX-License-Identifier: GPL-3.0-or-later
# Scrib AN27 / AN29 use clips (2026-12-03), kept as written by the batch so the picks can be re-run and audited.
"""Use-take pick by rule (no eye). Per take: the wrist error (cm) of every hand the key poses hold (grip or carry IK),
in the character frame (pelvis XZ, heading) of each frame, against the key pose the recipe pins on that frame (ends,
mid-take keys) and, for carries, against the carry pose on every frame. Rule: not gated (grade), then the worst wrist
error at the keyed frames under MAX_KEY_CM if any take makes it, then least skate, then jerk p99.

usage: pick.py <recipe.toml> <generated root> <run folder> [--hub-root <root>]
Needs SCRIB_OBJECT_USE (the game's export) for the grip poses. Writes <run>/picks-<recipe stem>.json and prints the table."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from motiongen import poses as P, soma
from motiongen.recipe import load_bands, parse_recipe_text, plan, pose_entry_keys

MAX_KEY_CM = 5.0  # pick-rule threshold (cm): a take whose keyed wrists miss more is used only when none does better
HANDS = {"hand_l": "LeftHand", "hand_r": "RightHand"}

recipe, root, run = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
hub_root = Path(sys.argv[sys.argv.index("--hub-root") + 1]) if "--hub-root" in sys.argv else root
book = P.PoseBook(hub_root)
bands = load_bands(Path(P.__file__).parent / "default_bands.json")
jobs = plan(parse_recipe_text(recipe.read_text(encoding="utf-8"), str(recipe)), bands)
grades = json.loads((root / run / "grades.json").read_text(encoding="utf-8"))


def char_wrists(local, rootp, hands):
    p = P.positions(local, rootp)
    h = P.heading(local, rootp, p)
    return {e: P.to_char(p[P._ix(HANDS[e])], (rootp[0], rootp[2]), h) for e in hands}


picks, rows = {}, []
for j in jobs:
    act = j.activity if hasattr(j, "activity") else j.id.split(".act.")[0]
    keyed = []  # (frames, pose wrists in char frame)
    hands = set()
    for k in pose_entry_keys(j.constraints):
        e = j.constraints[k]
        if not e["hub"].startswith("pose:"):
            continue
        b = book.build(e["hub"][5:])
        hs = {x for x in b.ik if x in HANDS}
        hands |= hs
        keyed.append((e["frames"], b, hs))
    carry = act.startswith("use.carry.")
    takes = sorted((root / run / act / "act").glob("*.bvh"))
    res = []
    for t in takes:
        stem = t.stem
        g = grades.get(stem, {})
        local, rp, _, _ = soma.read_soma_bvh(t)
        n = len(local)
        worst_key, all_err = 0.0, []
        for frames, b, hs in keyed:
            want = char_wrists(b.local, b.root, hs)
            for f in frames:
                f = min(f, n - 1)
                got = char_wrists(local[f], rp[f], hs)
                worst_key = max(worst_key, *(float(np.linalg.norm(got[e] - want[e])) * 100 for e in hs))
        if carry and keyed:
            b, hs = keyed[0][1], keyed[0][2]
            want = char_wrists(b.local, b.root, hs)
            for f in range(n):
                got = char_wrists(local[f], rp[f], hs)
                all_err.append(max(float(np.linalg.norm(got[e] - want[e])) * 100 for e in hs))
        m = g.get("metrics", {})
        res.append({"clip": stem, "file": f"{run}/{act}/act/{t.name}", "gated": bool(g.get("gates")),
                    "key_cm": round(worst_key, 1), "hold_mean_cm": round(float(np.mean(all_err)), 1) if all_err else None,
                    "hold_max_cm": round(float(np.max(all_err)), 1) if all_err else None,
                    "skate": m.get("skate_cm_s", 9e9), "jerk_p99": m.get("jerk_p99", 9e9)})
    ok = [r for r in res if not r["gated"]]
    near = [r for r in ok if r["key_cm"] <= MAX_KEY_CM] or ok
    near.sort(key=lambda r: (r["skate"], r["jerk_p99"]) if r["key_cm"] <= MAX_KEY_CM else (r["key_cm"],))
    if not near:
        rows.append(f"| {act} | {len(res)} | {len(res)} | NONE | | | | |")
        continue
    p = near[0]
    p["sha256"] = hashlib.sha256((root / p["file"]).read_bytes()).hexdigest()
    p["runner_ups"] = [r["clip"] for r in near[1:4]]
    p["takes"], p["gated_n"] = len(res), len(res) - len(ok)
    p["hands"] = sorted(hands)
    p["key_cm_all"] = sorted(r["key_cm"] for r in res)
    picks[act] = p
    hold = f"{p['hold_mean_cm']}/{p['hold_max_cm']}" if p["hold_mean_cm"] is not None else "-"
    rows.append(f"| {act} | {len(res)} | {len(res) - len(ok)} | {p['clip'].split('.')[-1]} | {p['key_cm']} | {hold} | "
                f"{p['skate']} | {p['jerk_p99']} | {min(r['key_cm'] for r in res)}-{max(r['key_cm'] for r in res)} |")
print("| action | takes | gated | pick | key wrist cm (worst) | hold wrist cm mean/max | skate cm/s | jerk p99 | key cm all takes |")
print("|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
(root / run / f"picks-{recipe.stem}.json").write_text(json.dumps(picks, indent=1), encoding="utf-8")
