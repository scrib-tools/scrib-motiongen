# SPDX-License-Identifier: GPL-3.0-or-later
"""How much motion does each Morrowind creature skeleton hold? Reads the animation text keys of every creature
keyframe file (`meshes/r/x*.kf`) in the user's BSAs with es3 (Greatness7/io_scene_mw lib, GPL-3.0) and prints, per
file: seconds over all animation groups, seconds of locomotion groups (walk/run/swim/fly forward/back/left/right),
and the group count. Numbers only; nothing is extracted to disk.

Usage: python -I mw_creature_motion.py --es3 C:/mbtest/io_scene_mw/lib --data "<Morrowind>/Data Files" [--json out.json]
"""
import argparse, json, re, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import bsa  # noqa: E402

LOCO = re.compile(r"^(walk|run|swim|swimwalk|swimrun|fly)(forward|back|left|right)$")
KEY = re.compile(r"^\s*([^:]+):\s*(start|stop|loop start|loop stop)\s*$", re.I)


def groups(keys):
    """text keys [(time, text)] -> {group: (start, stop)}"""
    out, open_ = {}, {}
    for t, text in keys:
        for line in str(text).replace("\r", "").split("\n"):
            m = KEY.match(line)
            if not m:
                continue
            g, k = m.group(1).strip().lower(), m.group(2).lower()
            if k == "start":
                open_[g] = float(t)
            elif k == "stop" and g in open_:
                out[g] = (open_.pop(g), float(t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--es3", required=True); ap.add_argument("--data", required=True); ap.add_argument("--json", default="")
    a = ap.parse_args()
    sys.path.insert(0, a.es3)
    from es3 import nif
    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="mwkf_"))
    for arc in ("Morrowind.bsa", "Tribunal.bsa", "Bloodmoon.bsa"):
        p = Path(a.data) / arc
        if not p.exists():
            continue
        data, idx = bsa.read_index(p)
        for name, (off, size) in sorted(idx.items()):
            if not (name.startswith("meshes/r/x") and name.endswith(".kf")):
                continue
            f = tmp / "a.kf"; f.write_bytes(data[off:off + size])
            s = nif.NiStream(); s.load(f)
            keys = []
            for o in s.objects_of_type(nif.NiTextKeyExtraData):
                keys += [(k[0], k[1]) for k in o.keys]
            g = groups(sorted(keys, key=lambda k: k[0]))
            total = sum(b - a_ for a_, b in g.values())
            loco = sum(b - a_ for n, (a_, b) in g.items() if LOCO.match(n.replace(" ", "")))
            rows.append(dict(file=f"{arc}:{name}", groups=len(g), seconds=round(total, 2), loco_seconds=round(loco, 2)))
    rows.sort(key=lambda r: -r["seconds"])
    for r in rows:
        print(f"{r['seconds']:7.1f} s  loco {r['loco_seconds']:6.1f} s  {r['groups']:3d} groups  {r['file']}")
    tot = [r["seconds"] for r in rows]
    if tot:
        import statistics as st
        print(f"files {len(rows)}  median {st.median(tot):.1f} s  max {max(tot):.1f} s  sum {sum(tot)/60:.1f} min")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
