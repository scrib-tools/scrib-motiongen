# SPDX-License-Identifier: GPL-3.0-or-later
"""sit2 pick script (Scrib 2026-12-07): numbers per take and the written pick rule, no images.

    PYTHONPATH=<repo> python evals/sit2/pick.py <sit2 dir> --hub-root <generated dir> [--json out.json]

Takes: any <dir>/**/<piece>.<nn>.bvh (a Kimodo take is <piece>.<phase>.<nn>.bvh). A piece id is `seat.<kind>.<band>.<enter|exit>.<variant>` (the table PIECES
names its start / end poses and seat). Per take:
- end_deg / end_cm: worst local rotation (26 body joints) and worst joint position (character frame: pelvis XZ at 0,
  heading aligned) miss of the first and last frame against the poses the piece asserts (poses.toml `*.stand`,
  `*.loop0` = frame 0 of the loop the game plays);
- slide_cm: the most one ankle or toe travels over frames where it is on the floor (ankle < 0.10 m, toe < 0.05 m);
  a foot that lifts and steps does not count, a foot that drags does;
- travel_m: pelvis XZ displacement first -> last; back_cm: the worst backtrack along it (monotonic when <= 1);
- seat_cm: the pelvis height of the sit end minus the loop's target (seat + 0.05, sources.ron pelvis_fit); the game
  adds that to the whole take, so it is the same for every take of a piece and printed once, as `fit_cm`; pen_cm: the
  deepest a hip / thigh / spine joint sinks into the seat box once the take is lifted by fit (linear in the travel);
  floor_cm: the deepest joint below the floor;
- jerk_p99 (m/s^3, 26 body joints, all frames) and jerk_win (the 0.3 s at the sit end of an enter, at the start of
  an exit: landing / lift-off);  gate = grade's `jerk` gate (5000).

Pick rule (first that fails is the reason a take is out; then the best of what passes):
  PASS = end_deg <= 1.0 on the sit end and <= 1.0 on the stand end (stand.idle's own error is reported apart: the
         stand key is the hub with its ankles on the loop's, see `stand_shift_cm`), ankle and toe drift <= 8.5 cm (calibrated on the feetchain pieces the game's cook accepts: ankle 3.7-9.7, toe 5-8.3; the rejected sit1 chair takes 11-19),
         0.35 <= travel_m <= 0.75, back_cm <= 1.0, floor_cm <= 1.0, pen_cm <= 2.0, jerk_p99 < 5000.
  BEST = lowest jerk_win, then lowest slide_cm, then fewest frames.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from motiongen import poses as P
from motiongen import soma

JERK_GATE = 5000.0
SLIDE_MAX_CM = 8.5  # ankle drift while on the floor; the feetchain pieces the game accepts measure 3.7-9.7 (ankle, same metric)
TOE_MAX_CM = 8.5  # toe drift (pivot about the ball of the foot included); accepted feetchain pieces 5.0-8.3, rejected sit1 15-19
SEAT = {  # band -> (pose start/end, seat top, box half x, box half z, box z centre)
    "stool.b64": dict(stand="stool.stand", loop="stool.loop0", top=0.64, hx=0.18, hz=0.18, cz=0.0),
    "bed_edge.b52": dict(stand="bed.edge.stand", loop="bed.edge.loop0", top=0.52, hx=0.45, hz=0.25, cz=0.0),
    "chair.b54": dict(stand="chair54.stand", loop="chair54.loop0", top=0.54, hx=0.25, hz=0.25, cz=-0.03),
}
SIT_OFFSET = 0.05
BODY = [P._ix(n) for n in P.BODY]
SEAT_JOINTS = [P._ix(n) for n in ("Hips", "LeftLeg", "RightLeg", "Spine1")]


def band_of(piece: str):
    for k, v in SEAT.items():
        if f"seat.{k}." in piece + ".":
            return k, v
    raise KeyError(piece)


def char_pts(pos: np.ndarray, local, root) -> np.ndarray:
    h = P.heading(local, root, pos)
    return P.to_char(pos[BODY], (root[0], root[2]), h)


def end_err(local, root, ref: P.BuiltPose):
    deg = 0.0
    for j in BODY:
        a = local[j] @ ref.local[j].T
        deg = max(deg, math.degrees(math.acos(float(np.clip((np.trace(a) - 1) / 2, -1, 1)))))
    a = char_pts(P.positions(local, root), local, root)
    b = char_pts(P.positions(ref.local, ref.root), ref.local, ref.root)
    cm = float(np.abs(a - b).max() * 100)
    return deg, cm


def runs_len(xz: np.ndarray, grounded: np.ndarray) -> float:
    """Worst drift (cm) from where a grounded run began, over all runs (net slide; wobble that returns counts once)."""
    worst, start = 0.0, None
    for t in range(len(xz)):
        if grounded[t]:
            start = xz[t] if start is None else start
            worst = max(worst, float(np.linalg.norm(xz[t] - start)) * 100)
        else:
            start = None
    return worst


def _old_runs_len(xz: np.ndarray, grounded: np.ndarray) -> float:
    d = np.linalg.norm(np.diff(xz, axis=0), axis=1)
    both = grounded[1:] & grounded[:-1]
    return float(d[both].sum() * 100)


def jerk(pos: np.ndarray, fps: float):
    j = np.diff(pos, n=3, axis=0) * fps ** 3  # (T-3, J, 3)
    return np.linalg.norm(j, axis=2)


def measure(path: Path, kind: str, cfg: dict, book: P.PoseBook) -> dict:
    local, root, _rk, fps = soma.read_soma_bvh(path)
    pos = soma.world_positions(local, root)
    T = len(pos)
    stand = book.build(cfg["stand"])
    loop = book.build(cfg["loop"])
    s_ref, e_ref = (stand, loop) if kind == "enter" else (loop, stand)
    ds, cs = end_err(local[0], root[0], s_ref)
    de, ce = end_err(local[-1], root[-1], e_ref)
    sit_deg, sit_cm = (de, ce) if kind == "enter" else (ds, cs)
    stand_deg, stand_cm = (ds, cs) if kind == "enter" else (de, ce)
    slide = toe = 0.0
    for side in ("Left", "Right"):
        for jn, thr in ((f"{side}Foot", 0.10), (f"{side}ToeBase", 0.05)):
            p = pos[:, P._ix(jn)]
            d = runs_len(p[:, [0, 2]], p[:, 1] < thr)
            if jn.endswith("Foot"):
                slide = max(slide, d)
            else:
                toe = max(toe, d)
    xz = root[:, [0, 2]]
    net = xz[-1] - xz[0]
    travel = float(np.linalg.norm(net))
    u = net / travel if travel > 1e-6 else np.zeros(2)
    s = (xz - xz[0]) @ u
    back = float(np.max(np.maximum.accumulate(s) - s) * 100)
    sit_i = -1 if kind == "enter" else 0
    fit = SIT_OFFSET + cfg["top"] - float(root[sit_i][1])  # lift the game adds (pelvis_fit)
    prog = np.clip(s / max(travel, 1e-6), 0, 1)
    sit_w = prog if kind == "enter" else 1 - prog  # 0 at the stand end, 1 at the sit end, linear in the travel
    lift = fit * sit_w
    floor = float(-(pos[:, BODY, 1].min()) * 100)
    pen = 0.0
    # seat box lives in the sit pose's frame: pelvis XZ of the sit end = the box centre (+ cz)
    c = np.array([root[sit_i][0], root[sit_i][2] + cfg["cz"]])
    for t in range(T):
        for j in SEAT_JOINTS:
            x, y, z = pos[t, j]
            if abs(x - c[0]) <= cfg["hx"] and abs(z - c[1]) <= cfg["hz"]:
                pen = max(pen, (cfg["top"] - (y + lift[t])) * 100)
    jk = jerk(pos[:, BODY], fps)
    n = int(round(0.3 * fps))
    win = jk[-n:] if kind == "enter" else jk[:n]
    return dict(file=str(path), frames=T, secs=round(T / fps, 2), end_sit_deg=round(sit_deg, 2), end_sit_cm=round(sit_cm, 2),
                end_stand_deg=round(stand_deg, 2), end_stand_cm=round(stand_cm, 2), slide_cm=round(slide, 2), toe_cm=round(toe, 2),
                travel_m=round(travel, 3), back_cm=round(back, 2), fit_cm=round(fit * 100, 1), pen_cm=round(max(pen, 0.0), 2),
                floor_cm=round(max(floor, 0.0), 2), jerk_p99=round(float(np.percentile(jk, 99)), 0),
                jerk_win=round(float(np.percentile(win, 99)), 0))


def passes(m: dict) -> list[str]:
    why = []
    if max(m["end_sit_deg"], m["end_stand_deg"]) > 1.0:
        why.append("ends")
    if m["slide_cm"] > SLIDE_MAX_CM or m["toe_cm"] > TOE_MAX_CM:
        why.append("slide")
    if not 0.35 <= m["travel_m"] <= 0.75:
        why.append("travel")
    if m["back_cm"] > 1.0:
        why.append("backtrack")
    if m["floor_cm"] > 1.0:
        why.append("floor")
    if m["pen_cm"] > 2.0:
        why.append("seat")
    if m["jerk_p99"] >= JERK_GATE:
        why.append("jerk")
    return why


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--hub-root", required=True)
    ap.add_argument("--json")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    book = P.PoseBook(Path(a.hub_root))
    out: dict[str, list] = {}
    for bvh in sorted(Path(a.dir).rglob("*.bvh")):
        piece = bvh.name.rsplit(".", 2)[0]
        if a.only and not re.search(a.only, piece):
            continue
        kind = "enter" if ".enter." in piece else "exit"
        band, cfg = band_of(piece)
        m = measure(bvh, kind, cfg, book)
        m["fail"] = passes(m)
        out.setdefault(piece, []).append(m)
    for piece, ms in out.items():
        print(f"\n== {piece}")
        for m in ms:
            print(f"{Path(m['file']).name[-8:]:>8} f={m['frames']:3d} {m['secs']:.2f}s sit={m['end_sit_deg']:5.2f}deg/{m['end_sit_cm']:5.2f}cm "
                  f"stand={m['end_stand_deg']:5.2f}/{m['end_stand_cm']:5.2f} slide={m['slide_cm']:5.2f}/toe {m['toe_cm']:5.2f} travel={m['travel_m']:.3f} back={m['back_cm']:.1f} "
                  f"fit={m['fit_cm']:.1f} pen={m['pen_cm']:.1f} floor={m['floor_cm']:.1f} jerk={m['jerk_p99']:.0f}/win {m['jerk_win']:.0f} "
                  f"{'OK' if not m['fail'] else 'x:' + ','.join(m['fail'])}")
        ok = [m for m in ms if not m["fail"]]
        if ok:
            b = min(ok, key=lambda m: (m["jerk_win"], m["slide_cm"], m["frames"]))
            print("PICK", b["file"])
        else:
            print("PICK none")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
