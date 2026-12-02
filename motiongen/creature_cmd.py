# SPDX-License-Identifier: GPL-3.0-or-later
"""`python -m motiongen creature <step> <recipe>` (MQ25): the steps of the creature pipeline (creatures.py docstring).

Runs in the Kimodo venv (Python 3.11, numpy + scipy); the Blender and UniMate parts run as subprocesses in the UniMate
venv (creatures_bpy.py, creatures_unimate.py, UniMate's own rig_preprocess and sampler). Local folders only: the
recipe's `work` (dumps, reference GLBs, rigs, samples, every take) and `out` (the picked takes + picks.json/.md).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

from . import creatures as C

HERE = Path(__file__).resolve().parent


def load_recipe(path) -> dict:
    rc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    for cr in rc["creature"]:
        cr["work"] = Path(rc["paths"]["work"]) / cr["id"]
    return rc


def run(cmd: list, cwd=None) -> None:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode:
        raise SystemExit(f"step failed ({r.returncode}): {cmd[:4]}")


def ref_actions(cr: dict) -> dict:
    """actions that get their own reference clip (a trial `of` another action shares that action's clip)"""
    return {a: s for a, s in cr["actions"].items() if "of" not in s}


def load_dump(cr: dict) -> dict:
    d = np.load(cr["work"] / "mw_dump.npz")
    return dict(names=[C.nif_name(str(n)) for n in d["names"]], parents=d["parents"], mats=d["mats"],
                # the reference GLB's rest (UniMate's rest) is the NIF node rest, the pose at import (creatures_bpy refglb)
                bind=d["rest"],
                fps=float(d["fps"]), groups=json.loads(str(d["groups"])))


# ------------------------------------------------------------------------------------------------- export, rig


def export(rc: dict, cr: dict) -> None:
    p, w = rc["paths"], cr["work"]
    w.mkdir(parents=True, exist_ok=True)
    py, bpy_script = p["unimate_python"], HERE / "creatures_bpy.py"
    nif, kf = Path(p["meshes"]) / cr["nif"], Path(p["meshes"]) / cr["kf"]
    if not (w / "mw_dump.npz").exists():
        run([py, "-I", bpy_script, "dump", "--addon_parent", p["addon_parent"], "--nif", nif, "--kf", kf, "--out", w / "mw_dump.npz"])
    groups = load_dump(cr)["groups"]
    acts = {a: dict(s, group=s["group"]) for a, s in ref_actions(cr).items()}
    refs = C.plan_refs(groups, acts)
    (w / "refs.json").write_text(json.dumps(refs, indent=1))
    run([py, "-I", bpy_script, "refglb", "--addon_parent", p["addon_parent"], "--nif", nif, "--kf", kf,
         "--refs", w / "refs.json", "--out", w / f"{cr['id']}.glb"])


def rig(rc: dict, cr: dict, build: bool) -> None:
    p, w = rc["paths"], cr["work"]
    cmd = [p["unimate_python"], HERE / "creatures_rig.py", "run", "--input", w / f"{cr['id']}.glb",
           "--output_dir", w / "rig", "--save_clips", "--annotate", "rule", "--overwrite"]
    if cr.get("rest_rotation"):
        cmd += ["--rest_rotation", cr["rest_rotation"]]
    if build:
        # the reviewed labels (annotation.json, checked by hand: README "Creatures")
        if not (w / "annotation.reviewed.json").exists():
            shutil.copy(w / "rig" / "annotation.json", w / "annotation.reviewed.json")
        cmd += ["--annotation", w / "annotation.reviewed.json"]
    run(cmd, cwd=p["unimate"])


def clip_ids(cr: dict) -> dict:
    """action -> the rig's saved clip id (`<asset>-<clip>.npz` in rig/motions)"""
    out = {}
    stems = [f.stem for f in (cr["work"] / "rig" / "motions").glob("*.npz")]
    for a in ref_actions(cr):
        hit = [s.split("-", 1)[1] for s in stems if s.split("-", 1)[1].split("-")[0] == a]
        if len(hit) != 1:
            raise SystemExit(f"{cr['id']}: action {a}: clips {hit} in rig/motions (want one)")
        out[a] = hit[0]
    return out


def wait_for_vram(need_mb: int, poll_s: float = 30.0) -> None:
    """the GPU is shared (other generators): wait until `need_mb` MiB are free, never crowd another job out"""
    import time
    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        free = int(out.split()[0]) if out.strip() else 0
        if free >= need_mb:
            return
        print(f"  GPU: {free} MiB free < {need_mb}; waiting", flush=True)
        time.sleep(poll_s)


def generate(rc: dict, cr: dict) -> None:
    p, g, w = rc["paths"], rc["generate"], cr["work"]
    ids = clip_ids(cr)
    by_reps: dict = {}
    for a, s in cr["actions"].items():
        by_reps.setdefault(int(s["reps"]), []).append(
            dict(asset=str(w / "rig"), clip=ids[s.get("of", a)], id=a, prompt=s["prompts"][0]))
    for reps, cases in sorted(by_reps.items()):
        f = w / f"cases.r{reps}.json"
        f.write_text(json.dumps(cases, indent=1))
        wait_for_vram(int(g.get("vram_mb", 2500)))   # MQ17 peak: 1.6 GB reserved
        run([p["unimate_python"], "-m", "unimate.inference.sample", "--exp_dir", p["exp_dir"], "--test_cases_json", f,
             "--inbetween", "--keep_frames", g["keep_frames"], "--num_repetitions", reps, "--cfg_scale", g["cfg_scale"],
             "--seed", g["seed"], "--only_save_motion", "--output_dir", w / "samples"], cwd=p["unimate"])


# ------------------------------------------------------------------------------------------------- build


def mw_clip(sk: C.Skeleton, dump: dict, t0: float, t1: float):
    """Morrowind's own clip between t0 and t1 (seconds, dump frames at its fps) as game locals and FK positions"""
    fps = dump["fps"]
    a, b = max(int(round(t0 * fps)), 0), int(round(t1 * fps))
    q, t = C.mw_locals(sk, dump["names"], dump["parents"], dump["mats"][a:b + 1])
    _, P = C.fk(sk, q, t)
    return q, t, P


def mw_reference(rc: dict, cr: dict, sk: C.Skeleton, dump: dict) -> dict:
    """per action: Morrowind's clip metrics, loop travel and the game forward (from the walk)"""
    rm = sk.index(sk.root_motion)
    feet, H = sk.feet(), sk.height()
    out = {}
    for a, s in ref_actions(cr).items():
        g = dump["groups"][s["group"]]
        t0, t1 = C.loop_range(g) if s.get("kind", "loop") == "loop" else (g["start"], g["stop"])
        q, t, P = mw_clip(sk, dump, t0, t1)
        m = C.measures(P, feet, H, P[:, rm])
        d = P[-1, rm] - P[0, rm]
        out[a] = dict(metrics=m, travel_xz=[float(d[0]), float(d[2])], **C.seam(q, P, rm))
    walk = np.array(out["walk"]["travel_xz"])
    out["_forward"] = [float(walk[0]), 0.0, float(walk[1])] / max(np.linalg.norm(walk), 1e-9)
    return out


def self_check(sk: C.Skeleton, dump: dict) -> float:
    """mw_locals + FK vs the dump's own world positions (game axes, metres): max cm over a few frames"""
    q, t = C.mw_locals(sk, dump["names"], dump["parents"], dump["mats"][:5])
    _, P = C.fk(sk, q, t)
    W0, _ = C.rest_world(sk)                          # the NIF root node's rest (180 deg about Y on these rigs)
    D = (W0[0] @ C.NIF_TO_GAME @ dump["mats"][:5, :, :3, 3].transpose(0, 2, 1)).transpose(0, 2, 1) / 0.7
    gi = [sk.index(n) for n in dump["names"] if n in sk.names]
    di = [i for i, n in enumerate(dump["names"]) if n in sk.names]
    off = P[0, gi[0]] - D[0, di[0]]
    return float(np.linalg.norm(P[:, gi] - (D[:, di] + off), axis=-1).max() * 100)


def build(rc: dict, cr: dict) -> None:
    p, w = rc["paths"], cr["work"]
    dec = w / "decoded"
    run([p["unimate_python"], "-I", HERE / "creatures_unimate.py", "decode", "--unimate", p["unimate"],
         "--asset", w / "rig", "--samples", w / "samples", "--out", dec])
    sk = C.load_skeleton(Path(p["skeletons"]) / f"{cr['skeleton']}.skeleton.json")
    if not np.allclose(sk.s, 1.0, atol=1e-4):
        raise SystemExit(f"{cr['id']}: joint scale != 1 on the game skeleton (fk assumes 1)")
    dump = load_dump(cr)
    refs = json.loads((w / "refs.json").read_text())
    mw = mw_reference(rc, cr, sk, dump)
    fwd = np.array(mw.pop("_forward"))
    rm, feet, H = sk.index(sk.root_motion), sk.feet(), sk.height()
    filt, gates = rc["filter"], rc["gates"]
    takes = []
    for f in sorted(dec.glob("*.npz")):
        d = np.load(f)
        _, tag, rep = f.stem.split("-")[:3]
        spec = cr["actions"][tag]
        base = spec.get("of", tag)
        ref, loop = refs[base], spec.get("kind", "loop") == "loop"
        travel = base in gates["travel_actions"]
        names = [C.nif_name(str(n)) for n in d["names"]]
        mv = C.unimate_moved(sk, names, d["W"], d["P"], d["tpos"], d["has_child"], dump["names"], dump["bind"], fwd)
        # in-betweens pin the poses at the kept frames but not the root's ground position: a travelling loop lands
        # on Morrowind's own travel for those cycles (UniMate's own share is gated), anything else back on its start
        need = ref["n_cycles"] * float(np.hypot(*mw[base]["travel_xz"])) if travel else 0.0
        fix = C.fix_heading_and_root(mv, sk, fwd, travel, sk.model[mv.anchor, [0, 2]], target_along=need if travel else None)
        q, t = C.solve_locals(sk, mv)
        if loop and abs(ref["factor"] - 1) > 1e-3:
            q, t = C.resample(q, t, ref["factor"])
        _, P0 = C.fk(sk, q, t)
        raw = C.seam(q, P0, rm) if loop else {}
        if loop:
            q, t, closed = C.close_loop(q, t, rm, travel)
        cut = filt.get(base)
        q = C.smooth_rotations(q, cut, periodic=loop)
        t[:, rm] = C.smooth_translation(t[:, rm], cut, periodic=loop, travel=travel)
        if loop:
            q[-1] = q[0]
        _, P = C.fk(sk, q, t)
        name = f"{cr['id']}.{tag}.{rep}"
        glb = w / "takes" / f"{name}.glb"
        info = C.write_glb(glb, sk, name, q, t)
        qg, tg = C.glb_pose(sk, C.read_glb(glb))
        _, Pg = C.fk(sk, qg, tg)
        verify = float(np.linalg.norm(Pg - P, axis=-1).max() * 100)
        m = C.measures(P, feet, H, P[:, rm])
        takes.append(dict(file=str(glb), name=name, action=tag, base=base, bh=H, metrics=m, fit=mv.fit | fix, **info,
                          seam_raw_cm=raw.get("seam_cm"), own_travel_share=(fix["travel_along_m"] / need) if need else None,
                          verify_max_cm=verify, fk_vs_ric_bh=float(d["fk_vs_ric_bh"])))
        print(f"  {name}: {m['duration_s']:.2f} s speed {m['speed_mps']:.2f} m/s skate {m['skate_ratio']} jitter "
              f"{m['jitter_bhps2']:.2f} seam {raw.get('seam_cm')} own travel {takes[-1]['own_travel_share']} "
              f"verify {verify:.4f} cm", flush=True)
    (w / "takes.json").write_text(json.dumps(dict(morrowind=mw, self_check_cm=self_check(sk, dump), takes=takes), indent=1,
                                              default=float))
    print(f"{cr['id']}: {len(takes)} takes -> {w / 'takes.json'}")


# ------------------------------------------------------------------------------------------------- pick


def pick(rc: dict, crs: list) -> None:
    out = Path(rc["paths"]["out"])
    allp, md = {}, ["# MQ25 creature picks (rule: gates, then the lowest jitter; **bold** = pick, *italic* = least bad when no",
                    "take passes: fewest failed gates, then skate, then jitter)", ""]
    for cr in crs:
        data = json.loads((cr["work"] / "takes.json").read_text())
        takes = [dict(t, metrics=t["metrics"]) for t in data["takes"]]
        # a trial action (`of`) is measured beside its base, never picked for the game
        res = C.pick([t for t in takes if t["action"] == t["base"]], {a: m["metrics"] for a, m in data["morrowind"].items()},
                     rc["gates"] | {"own_travel_min": rc["gates"]["min_speed_share"]})
        model = cr["nif"].replace("\\", "/")
        allp[cr["id"]] = {}
        md += [f"## {cr['id']} (meshes/{model}; self check {data['self_check_cm']:.3f} cm)", "",
               "| action | take | speed m/s | skate | jitter BH/s^2 | own travel | dropped |", "|---|---|---|---|---|---|---|"]
        for act, r in res.items():
            mwm = r["morrowind"]
            md.append(f"| {act} | Morrowind | {mwm.get('speed_mps', 0):.2f} | {mwm.get('skate_ratio')} | {mwm.get('jitter_bhps2', 0):.2f} | | |")
            for t in r["takes"]:
                mark = ("**" if not r["below_gates"] else "*") if r["pick"] and t["name"] == r["pick"]["name"] else ""
                share = "" if t["own_travel_share"] is None else f"{t['own_travel_share']:.2f}"
                md.append(f"| {act} | {mark}{t['name']}{mark} | {t['metrics']['speed_mps']:.2f} | {t['metrics']['skate_ratio']} | "
                          f"{t['metrics']['jitter_bhps2']:.2f} | {share} | {'; '.join(t['dropped'])} |")
            for t in [t for t in takes if t["base"] == act and t["action"] != act]:
                md.append(f"| {t['action']} (trial) | {t['name']} | {t['metrics']['speed_mps']:.2f} | {t['metrics']['skate_ratio']} | "
                          f"{t['metrics']['jitter_bhps2']:.2f} | {t['own_travel_share'] or 0:.2f} | not picked (trial) |")
            if r["pick"]:
                dst = out / cr["id"] / f"{cr['id']}.{act}.glb"
                dst.parent.mkdir(parents=True, exist_ok=True)
                # the pick under a stable clip name (`<creature>.<action>`, what the Scrib manifest names)
                sk = C.load_skeleton(Path(rc["paths"]["skeletons"]) / f"{cr['skeleton']}.skeleton.json")
                q, t = C.glb_pose(sk, C.read_glb(r["pick"]["file"]))
                C.write_glb(dst, sk, f"{cr['id']}.{act}", q, t)
                allp[cr["id"]][act] = dict(file=dst.relative_to(out).as_posix(), take=r["pick"]["name"],
                                           sha256=C.sha256(dst), skeleton=f"meshes/{model}", metrics=r["pick"]["metrics"],
                                           below_gates=r["below_gates"], dropped=r["pick"]["dropped"],
                                           morrowind=mwm)
        md.append("")
    (out / "picks.json").write_text(json.dumps(allp, indent=1))
    # the Scrib manifest lines (animation/sources.ron: the native source's files, the slots' candidates)
    ron = ["      files: ["]
    ron += [f'        (name: "{v["file"]}", sha256: "{v["sha256"]}", skeleton: Some("{v["skeleton"]}")),'
            for c in allp.values() for v in c.values()]
    ron += ["      ],"]
    for act in sorted({a for c in allp.values() for a in c}):
        cands = ", ".join(f'(source: "unimate_creatures", file: Some("{c[act]["file"]}"), clip: "{Path(c[act]["file"]).stem}")'
                          for c in allp.values() if act in c)
        ron.append(f'    "creature.{act}.unimate": (graph: "creature", candidates: [{cands}], fallback: Drop),')
    (out / "picks.ron.txt").write_text("\n".join(ron) + "\n", encoding="utf-8")
    (out / "picks.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def cmd_creature(a) -> int:
    rc = load_recipe(a.recipe)
    crs = [c for c in rc["creature"] if not a.only or c["id"] in a.only.split(",")]
    if a.step == "pick":
        pick(rc, crs)
        return 0
    for cr in crs:
        print(f"== {a.step} {cr['id']}", flush=True)
        if a.step == "export":
            export(rc, cr)
        elif a.step == "rig":
            rig(rc, cr, a.build)
        elif a.step == "generate":
            generate(rc, cr)
        elif a.step == "build":
            build(rc, cr)
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("creature", help="MQ25 UniMate creature clips on the game's creature skeletons")
    p.add_argument("step", choices=["export", "rig", "generate", "build", "pick"])
    p.add_argument("recipe")
    p.add_argument("--only", help="comma-separated creature ids")
    p.add_argument("--build", action="store_true", help="rig: build from the reviewed annotation.json")
    p.set_defaults(fn=cmd_creature)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="motiongen")
    add_parser(ap.add_subparsers(dest="cmd", required=True))
    args = ap.parse_args()
    sys.exit(args.fn(args))
