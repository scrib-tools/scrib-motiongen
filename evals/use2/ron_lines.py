# SPDX-License-Identifier: GPL-3.0-or-later
# Scrib AN27 / AN29 use clips (2026-12-03), kept as written by the batch so the picks can be re-run and audited.
"""picks.json -> the Scrib `sources.ron` file entries and slot rows with their marks (printed between markers)."""
import json
import sys

picks = json.load(open(sys.argv[1]))
CHAIR = '(time: 1.0, end: None, name: "attach", payload: ""), (time: 1.0, end: None, name: "contact.left", payload: ""), ' \
        '(time: 1.0, end: None, name: "contact.right", payload: ""), (time: 1.9, end: None, name: "release", payload: "")'
EVENTS = {  # slot -> marks (s), from the recipes' key times
    "use.pick_up.cup": '(time: 1.3, end: None, name: "attach", payload: "")',
    "use.put_down.cup": '(time: 0.0, end: None, name: "attach", payload: ""), (time: 1.5, end: None, name: "release", payload: "")',
    "use.drink.cup": '(time: 0.0, end: None, name: "attach", payload: ""), (time: 1.4, end: Some(2.6), name: "tilt", payload: "")',
    "use.pull_out.chair": CHAIR,
    "use.push_in.chair": CHAIR,
}
files, slots = [], []
for act, p in sorted(picks.items()):
    files.append(f'        (name: "{p["file"]}", sha256: "{p["sha256"]}"),')
    cand = f'candidates: [(source: "generated", file: Some("{p["file"]}"), clip: "{p["clip"]}")]'
    if act.startswith("use.carry."):
        ev, extra = '(time: 0.0, end: None, name: "attach", payload: "")', ", looping: Whole"
    else:
        ev, extra = EVENTS[act], ""
    slots.append(f'    "{act}": (graph: "humanoid", {cand}, in_place: true{extra}, events: [{ev}], fallback: Drop),')
print("\n".join(files) + "\n####\n" + "\n".join(slots))
