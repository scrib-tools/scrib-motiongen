# SPDX-License-Identifier: GPL-3.0-or-later
# MQ23 life batch 1 (2026-12-03), kept as written by the batch so the picks can be re-run and audited.
"""MQ23 take pick by rule (no eye): Kimodo takes = ungated, then fewest posture flags, then least skate, then jerk p99;
link pieces = fewest frames over 2 cm inside any solid (floor excluded), then the shallowest. Prints the table + picks.json."""
import glob
import hashlib
import json
import os
import sys

root = sys.argv[1]  # animation packs/generated
picks = {}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


g = json.load(open(f"{root}/life1/grades.json"))
acts = {}
for stem, v in g.items():
    if stem.startswith("_"):
        continue
    acts.setdefault(stem.split(".act.")[0], []).append((stem, v))
print("| action | takes | gated | flagged | pick | skate cm/s | jerk p99 | runner-ups |")
print("|---|---|---|---|---|---|---|---|")
for act, takes in sorted(acts.items()):
    ok = [(s, v) for s, v in takes if not v.get("gates")]
    ok.sort(key=lambda sv: (len(sv[1].get("flags") or []), sv[1]["metrics"].get("skate_cm_s", 9e9),
                            sv[1]["metrics"].get("jerk_p99", 9e9)))
    nflag = sum(1 for _, v in takes if v.get("flags"))
    if not ok:
        print(f"| {act} | {len(takes)} | {len(takes)} | {nflag} | NONE | | | |")
        continue
    s, v = ok[0]
    f = f"life1/{act}/act/{s}.bvh"
    picks[act] = {"file": f, "clip": s, "sha256": sha(f"{root}/{f}"), "runner_ups": [x for x, _ in ok[1:4]],
                  "flags": v.get("flags") or [], "gated": len(takes) - len(ok), "takes": len(takes)}
    print(f"| {act} | {len(takes)} | {len(takes)-len(ok)} | {nflag} | {s.split('.')[-1]} | {v['metrics'].get('skate_cm_s')} "
          f"| {v['metrics'].get('jerk_p99')} | {', '.join(x.split('.')[-1] for x, _ in ok[1:4])} |")
for d in sorted(glob.glob(f"{root}/lifechain/*/")):
    pid = os.path.basename(d.rstrip("/\\"))
    if pid.startswith("_"):
        continue
    rows = []
    for pj in glob.glob(f"{d}/*.prov.json"):
        p = json.load(open(pj))
        pen = [x for x in p.get("penetration", []) if x["solid"] != "floor"]
        over = sum(x["frames_over"] for x in pen)
        deep = max([x["max_cm"] for x in pen] or [0])
        rows.append((over, deep, os.path.basename(pj)[: -len(".prov.json")]))
    if not rows:
        continue
    rows.sort()
    over, deep, s = rows[0]
    f = f"lifechain/{pid}/{s}.bvh"
    picks[pid] = {"file": f, "clip": s, "sha256": sha(f"{root}/{f}"), "frames_over_2cm": over, "deepest_cm": deep,
                  "runner_ups": [r[2] for r in rows[1:]], "takes": len(rows)}
    print(f"| {pid} | {len(rows)} | | | {s.split('.')[-1]} | over2cm {over} | deepest {deep} cm | "
          f"{', '.join(r[2].split('.')[-1] for r in rows[1:])} |")
json.dump(picks, open(f"{root}/life1/picks.json", "w"), indent=1)
