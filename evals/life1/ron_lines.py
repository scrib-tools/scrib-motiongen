# SPDX-License-Identifier: GPL-3.0-or-later
# MQ23 life batch 1 (2026-12-03), kept as written by the batch so the picks can be re-run and audited.
"""picks.json -> the sources.ron file entries and slot rows (printed, pasted by apply_ron.py)."""
import json
import sys

picks = json.load(open(sys.argv[1]))
files, slots = [], []
# Slot bases follow Scrib's pose clip contract `<family>[.b<cm>][.<style>].<part>`, the family being one the
# furniture defs name (Scrib 2026-12-07, wt/pose-slots): a style segment needs a band before it, or it is read as
# part of the family (`lean.wall.auto.loop` would be family `lean.wall.auto`, which no def names).
FURN = {  # piece id prefix -> (slot base, pelvis_fit target or None, enter/exit side suffix)
    "lean.wall.": ("lean.wall", None, ""),
    "lean.counter.": ("counter.bar", None, ""),
    "seat.bench.front.b48.": ("seat.bench.b48.auto", 0.53, ".front"),
    "seat.bed_edge.left.b52.": ("seat.bed_edge.b52", 0.57, ".left"),
}
for pid, p in picks.items():
    files.append(f'        (name: "{p["file"]}", sha256: "{p["sha256"]}"),')
    cand = f'candidates: [(source: "generated", file: Some("{p["file"]}"), clip: "{p["clip"]}")]'
    if pid.startswith("life."):
        slots.append(f'    "{pid}": (graph: "humanoid", {cand}, fallback: Drop),')
        continue
    for pre, (base, fit, side) in FURN.items():
        if pid.startswith(pre):
            phase = pid[len(pre):].split(".")[0]  # enter | loop | exit
            name = f"{base}.{phase}{side if phase != 'loop' else ''}"
            extra = ", looping: Whole" if phase == "loop" else ""
            if fit is not None:
                hub = "Last" if phase == "enter" else "First"
                extra += f", pelvis_fit: Some((target_m: {fit}, hub: {hub}))"
            slots.append(f'    "{name}": (graph: "humanoid", {cand}{extra}, fallback: Drop),')
            break
    else:
        raise SystemExit(f"no slot rule for {pid}")
open(sys.argv[2], "w", newline="\n").write("\n".join(files) + "\n####\n" + "\n".join(sorted(slots)) + "\n")
print(len(files), "files,", len(slots), "slots")
