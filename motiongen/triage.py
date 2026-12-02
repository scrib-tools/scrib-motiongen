# SPDX-License-Identifier: GPL-3.0-or-later
"""Recipe triage (MQ9; Scrib spec motion-quality.md "Recipe triage"): judge the recipe before its takes.

Generation runs in two rounds: `motiongen run --round 1` makes the first `--round1-seeds` (default 4) takes of every
prompt group (activity + phase + band); `motiongen triage <out>` grades them (gates + posture flags) and writes
`<out>/recipes.status.toml`; `motiongen run --round 2` makes the rest, skipping every group marked `failing` whose
recipe hash is unchanged. A group fails when >= 2/3 of its takes are gated (AG1's rule: 3 of 4) or when the owner rated
a batch of it (>= `OWNER_BATCH` takes) and kept nothing (no keep, no maybe). A group with >= 2/3 of its takes carrying
posture flags (MQ1) is `suspect`: listed right after the failing ones, never skipped (flags are advisory). Changing the prompt, constraints, length,
band or cfg changes the hash, so the group generates again; `--ignore-status` overrides.

The printed table (keep rate per recipe, worst first) is the work list: fix recipes, not takes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tomllib
from pathlib import Path

from .grade import GROUP_FAIL_DEN, GROUP_FAIL_NUM, grade_dir, group_of_stem, load_verdicts, write_json_atomic

STATUS_FILE = "recipes.status.toml"
ROUND1_SEEDS = 4  # takes per prompt group in round 1 (spec: "4 seeds, grade, then the rest")
OWNER_BATCH = 4  # rated takes after which "the owner kept none" fails a group (one round's worth)


def recipe_hash(activity: str, phase: str, band: str, prompt: str, constraints: dict, num_frames: int,
                cfg_weight) -> str:
    """What makes a prompt group: change any of these and its takes differ, so a failing status no longer applies."""
    blob = json.dumps({"activity": activity, "phase": phase, "band": band, "prompt": prompt, "constraints": constraints,
                       "num_frames": num_frames, "cfg_weight": cfg_weight}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def job_group(job) -> str:
    return f"{job.activity}.{job.phase}.{job.band}"


def job_hash(job) -> str:
    return recipe_hash(job.activity, job.phase, job.band, job.prompt, job.constraints, job.num_frames, job.cfg_weight)


def prov_hash(prov: dict) -> str | None:
    if not all(k in prov for k in ("activity", "phase", "band", "prompt", "constraints", "num_frames")):
        return None  # a link take or an old provenance: no recipe hash
    cfg = prov.get("cfg_weight") if prov.get("cfg_weight_source") == "recipe" else None
    return recipe_hash(prov["activity"], prov["phase"], prov["band"], prov["prompt"], prov["constraints"],
                       prov["num_frames"], cfg)


# ---------------------------------------------------------------- status file


def load_status(out: Path) -> dict[str, dict]:
    p = Path(out) / STATUS_FILE
    if not p.exists():
        return {}
    with p.open("rb") as fh:
        return tomllib.load(fh).get("group", {})


def _toml_str(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)  # a JSON string is a valid TOML basic string


def write_status(out: Path, groups: dict[str, dict]) -> Path:
    lines = ["# motiongen triage (MQ9): prompt-group status. A `failing` group makes no more takes in `run` until its",
             "# recipe hash changes (prompt, constraints, length, band, cfg). Written by `motiongen triage`; edit `status`",
             "# by hand to force a group back on: status = 'ok' plus forced = true (kept while the hash is the same).", ""]
    for name in sorted(groups):
        g = groups[name]
        lines.append(f"[group.{_toml_str(name)}]")
        for k in ("status", "forced", "hash", "reasons", "takes", "gated", "flagged", "rated", "keep", "maybe", "reject", "date"):
            v = g.get(k)
            if v is None:
                continue
            if isinstance(v, str):
                lines.append(f"{k} = {_toml_str(v)}")
            elif isinstance(v, list):
                lines.append(f"{k} = [{', '.join(_toml_str(x) for x in v)}]")
            else:
                lines.append(f"{k} = {v}")
        lines.append("")
    p = Path(out) / STATUS_FILE
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, p)
    return p


def skip_failing(jobs: list, status: dict[str, dict]) -> tuple[list, list]:
    """(jobs to run, jobs skipped): a job is skipped when its group is `failing` with the same recipe hash."""
    run, skipped = [], []
    for j in jobs:
        s = status.get(job_group(j))
        (skipped if s and s.get("status") == "failing" and s.get("hash") == job_hash(j) else run).append(j)
    return run, skipped


# ---------------------------------------------------------------- triage


def triage(grades: dict, verdicts: dict[str, str], hashes: dict[str, str | None]) -> dict[str, dict]:
    """Per prompt group: counts, status and reasons (module doc for the rules)."""
    by: dict[str, list[tuple[str, dict]]] = {}
    for stem, g in grades.items():
        if not stem.startswith("_"):
            by.setdefault(group_of_stem(stem), []).append((stem, g))
    out = {}
    today = dt.date.today().isoformat()
    for name, takes in by.items():
        n = len(takes)
        gated = sum(bool(g["gates"]) for _, g in takes)
        flagged = sum(bool(g.get("flags")) for _, g in takes)
        v = [verdicts.get(s) for s, _ in takes]
        keep, maybe, reject = (sum(x == k for x in v) for k in ("keep", "maybe", "reject"))
        rated = keep + maybe + reject
        reasons = []
        if gated * GROUP_FAIL_DEN >= n * GROUP_FAIL_NUM:
            counts: dict[str, int] = {}
            for _, g in takes:
                for x in g["gates"]:
                    counts[x] = counts.get(x, 0) + 1
            reasons.append(f"gated {gated}/{n} (" + ", ".join(f"{k} {c}" for k, c in sorted(counts.items())) + ")")
        if rated >= OWNER_BATCH and keep + maybe == 0:
            reasons.append(f"owner kept none of {rated}")
        status = "failing" if reasons else "ok"
        if not reasons and flagged * GROUP_FAIL_DEN >= n * GROUP_FAIL_NUM:
            fl: dict[str, int] = {}
            for _, g in takes:
                for x in g.get("flags", []):
                    fl[x] = fl.get(x, 0) + 1
            status = "suspect"  # posture flags are advisory: listed first for a recipe fix, never skipped
            reasons.append(f"flagged {flagged}/{n} (" + ", ".join(f"{k[8:]} {c}" for k, c in sorted(fl.items())) + ")")
        hs = {hashes.get(s) for s, _ in takes} - {None}
        out[name] = {"status": status, "hash": next(iter(hs)) if len(hs) == 1 else None,
                     "reasons": reasons, "takes": n, "gated": gated, "flagged": flagged, "rated": rated,
                     "keep": keep, "maybe": maybe, "reject": reject, "date": today}
        if len(hs) > 1:
            out[name]["reasons"] = reasons + ["takes from several recipe versions (no hash recorded)"]
    return out


def keep_rate(g: dict) -> float | None:
    return (g["keep"] + g["maybe"]) / g["rated"] if g["rated"] else None


def table(groups: dict[str, dict]) -> list[str]:
    """Worst first: failing, then lowest keep rate, then most gated."""
    def order(item):
        name, g = item
        kr = keep_rate(g)
        rank = {"failing": 0, "suspect": 1}.get(g["status"], 2)
        return (rank, kr if kr is not None else 2.0, -g["gated"] / max(1, g["takes"]), -g["flagged"] / max(1, g["takes"]), name)
    rows = ["| group | status | takes | gated | flagged | rated: keep / maybe / reject | keep rate | reasons |",
            "|---|---|---|---|---|---|---|---|"]
    for name, g in sorted(groups.items(), key=order):
        kr = keep_rate(g)
        rows.append(f"| {name} | {g['status'].upper() if g['status'] != 'ok' else 'ok'} | {g['takes']} | {g['gated']} | "
                    f"{g['flagged']} | {g['rated']}: {g['keep']} / {g['maybe']} / {g['reject']} | "
                    f"{'-' if kr is None else f'{kr:.0%}'} | {'; '.join(g['reasons']) or '-'} |")
    fail = sum(g["status"] == "failing" for g in groups.values())
    sus = sum(g["status"] == "suspect" for g in groups.values())
    rows.append(f"{fail} of {len(groups)} prompt groups failing (no more takes), {sus} suspect (posture flags; fix the recipe)")
    return rows


def cmd_triage(args) -> int:
    from .clipstats import collect
    from .posture import DEFAULT_POSTURES, load_postures

    root = Path(args.dir)
    files = collect([str(root)])
    if not files:
        print(f"motiongen triage: no .bvh files under {root}")
        return 1
    grades = grade_dir(root, None if args.no_posture else load_postures(Path(args.postures) if args.postures else DEFAULT_POSTURES))
    write_json_atomic(root / "grades.json", grades)
    hashes = {}
    for f in files:
        p = f.with_suffix(".prov.json")
        hashes[f.stem] = prov_hash(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None
    vp = Path(args.verdicts) if args.verdicts else root / "verdicts.toml"
    verdicts = load_verdicts(vp) if vp.exists() else {}
    groups = triage(grades, verdicts, hashes)
    old = load_status(root)
    for name, g in groups.items():  # a hand-forced 'ok' with the same hash stays ok
        o = old.get(name)
        if o and o.get("status") == "ok" and o.get("forced") and o.get("hash") == g["hash"]:
            g["status"], g["forced"], g["reasons"] = "ok", True, g["reasons"] + ["forced ok by hand"]
    print("\n".join(table(groups)))
    p = write_status(root, groups)
    print(f"wrote {p} and {root / 'grades.json'}" + (f"; verdicts from {vp}" if verdicts else "; no verdicts file"))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("triage", help="grade a run, mark failing prompt groups (recipes.status.toml), keep rate per recipe (MQ9)")
    p.add_argument("dir", help="the run's --out folder")
    p.add_argument("--verdicts", help="owner verdicts TOML (default <dir>/verdicts.toml when present)")
    p.add_argument("--postures", help="posture rules TOML (default motiongen/recipes/postures.toml)")
    p.add_argument("--no-posture", action="store_true", help="skip the posture checks")
    p.set_defaults(fn=cmd_triage)
