# SPDX-License-Identifier: GPL-3.0-or-later
"""motiongen CLI: `plan`, `run`, `bench`, `selftest`, `stats`, `grade`, `critic`, `hubcheck`, `link`, `joints`. See README.md."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

from . import TOOL_VERSION, supervise
from .hubs import HubError
from .recipe import Job, RecipeError, load_bands, load_recipes, materialize_pose_ends, plan, plan_line
from .triage import ROUND1_SEEDS, load_status, skip_failing

HERE = Path(__file__).resolve().parent
DEFAULT_STEPS = 50
DEFAULT_BATCH = 8


def _bands_path(args) -> Path:
    if args.bands:
        return Path(args.bands)
    census = Path(args.out) / "bands.json" if getattr(args, "out", None) else None
    if census and census.exists():
        return census
    return HERE / "default_bands.json"


def _plan(args) -> tuple[list[Job], object]:
    bands = load_bands(_bands_path(args))
    acts = load_recipes([Path(p) for p in args.recipes])
    rnd = getattr(args, "round", None)
    first = getattr(args, "round1_seeds", ROUND1_SEEDS) if rnd else None
    jobs = plan(acts, bands, only=args.only, max_batch=args.batch, first_chunk=first)
    if rnd == 1:
        jobs = [j for j in jobs if j.variants[0] == 0]
    return jobs, bands


def cmd_plan(args) -> int:
    jobs, bands = _plan(args)
    out = Path(args.out) if args.out else None
    clips = 0
    for j in jobs:
        state = "done" if out and j.done(out) else "todo"
        clips += len(j.variants)
        print(plan_line(j, state))
    print(f"{len(jobs)} jobs, {clips} clips, bands {bands.source}{' (PLACEHOLDER)' if bands.placeholder else ''}")
    return 0


def _cfg_prov(job: Job, worker) -> dict:
    """Guidance actually used: the recipe's `cfg_weight` [text, constraint], or Kimodo's default read from the model."""
    d = worker.cfg_default()
    if job.cfg_weight is None:
        return {"cfg_type": d["cfg_type"], "cfg_weight": d["cfg_weight"], "cfg_weight_source": "kimodo default"}
    return {"cfg_type": d["cfg_type"], "cfg_weight": job.cfg_weight, "cfg_weight_source": "recipe"}


def _hub_prov(job: Job) -> dict:
    """`from_hub` / `to_hub` (AN43 piece metadata) when the phase has a start_pose / end_pose; nothing otherwise."""
    out = {}
    for (hk, ck), key in ((("from_hub", "from_clip"), "start_pose"), (("to_hub", "to_clip"), "end_pose")):
        e = job.constraints.get(key)
        if not e:
            continue
        if str(e["hub"]).startswith("pose:"):  # a key pose (BG-201): its written frame, as a clip end for hubcheck
            out[ck] = {"path": e["source"], "frame": int(e["source_frame"]), "pose": e["hub"][len("pose:"):]}
        else:
            out[hk] = e["hub"]
    return out


def _write_prov(path: Path, job: Job, n: int, worker, args, bands, metrics: dict, timings: dict) -> None:
    prov = {
        "tool": "motiongen",
        "tool_version": TOOL_VERSION,
        **worker.provenance,
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "id": job.stem(n),
        "activity": job.activity,
        "phase": job.phase,
        "band": job.band,
        "point": job.point,
        "props": job.props,
        "prompt": job.prompt,
        "duration_s": job.duration_s,
        "num_frames": job.num_frames,
        "fps": worker.fps,
        "seed": job.seed,
        "sample_index": job.variants.index(n),
        "batch_variants": job.variants,
        "reproduce": "same seed, same batch_variants, same steps/precision/postprocess",
        "diffusion_steps": args.steps,
        "precision": args.precision,
        "postprocess": not args.no_postprocess,
        **_cfg_prov(job, worker),
        **_hub_prov(job),
        "constraints": job.constraints,
        "recipe": job.source,
        "bands": bands.source,
        "bands_placeholder": bands.placeholder,
        "bvh": {"skeleton": "somaskel77", "units": "cm", "up": "+Y", "facing": "+Z",
                "rest_pose": "standard T-pose" if args.bvh_rest == "tpose" else "BONES-SEED rest",
                "hips_translation": "absolute (cm); the Hips OFFSET is a dummy (0,100,0)"},
        "metrics": metrics,
        "batch_timings_s": timings,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _make_worker(args):
    from .kimodo_backend import KimodoWorker

    cache = Path(args.cache or os.environ.get("MOTIONGEN_CACHE") or Path(args.out) / "_cache" / "text-embeddings")
    return KimodoWorker(cache, encoder_device=args.encoder_device, precision=args.precision,
                        postprocess=not args.no_postprocess, bvh_rest=args.bvh_rest,
                        hub_root=Path(args.hub_root or args.out))


def run_jobs(jobs: list[Job], worker, args, bands, out: Path, log_path: Path | None) -> dict:
    """Generate every job; returns totals. One GPU batch per job."""
    from .kimodo_backend import clip_metrics

    tot = {"clips": 0, "clip_s": 0.0, "wall_s": 0.0, "encode_s": 0.0, "diffusion_s": 0.0, "postprocess_s": 0.0, "export_s": 0.0}
    for i, job in enumerate(jobs):
        t0 = time.perf_counter()
        res, tm = worker.generate(job.prompt, job.num_frames, len(job.variants), args.steps, job.seed, job.constraints,
                                  job.cfg_weight)
        t1 = time.perf_counter()
        metrics = clip_metrics(res["posed_joints"], worker.skel77, worker.fps, job.constraints)
        tm["metrics_s"] = time.perf_counter() - t1
        bvhs = [job.outputs(out, n)[0] for n in job.variants]
        tm["export_s"] = worker.export(res, bvhs)
        wall = time.perf_counter() - t0
        tm = {k: round(v, 3) for k, v in tm.items()}
        for n, m in zip(job.variants, metrics):
            _write_prov(job.outputs(out, n)[1], job, n, worker, args, bands, m, tm)
        if "start_pose" in job.constraints or "end_pose" in job.constraints:  # pinned ends are exact (snap.py)
            from .snap import snap_take

            for bvh in bvhs:
                snap_take(bvh, Path(args.hub_root or args.out))
        rec = {
            "ts": dt.datetime.now().isoformat(timespec="seconds"),
            "job": job.key,
            "activity": job.activity,
            "phase": job.phase,
            "band": job.band,
            "samples": len(job.variants),
            "frames": job.num_frames,
            "steps": args.steps,
            "precision": args.precision,
            "postprocess": not args.no_postprocess,
            "seed": job.seed,
            "timings_s": tm,
            "wall_s": round(wall, 3),
            "s_per_clip": round(wall / len(job.variants), 3),
            "vram_peak_mb": round(worker.vram_peak_mb()),
            "metrics": metrics,
        }
        if log_path:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        skate = sum(m["foot_skate_mps"] for m in metrics) / len(metrics)
        extra = "".join(
            f" {k}={sum(m[k] for m in metrics) / len(metrics):.3f}" for k in metrics[0] if k.endswith("_err_m") or k.startswith("root_drift")
        )
        print(
            f"[{i + 1}/{len(jobs)}] {job.key}: {len(job.variants)} x {job.num_frames}f in {wall:.1f} s "
            f"({wall / len(job.variants):.2f} s/clip; enc {tm['encode_s']:.2f} diff {tm['diffusion_s']:.2f} "
            f"pp {tm['postprocess_s']:.2f} bvh {tm['export_s']:.2f}) skate {skate:.3f} m/s{extra}",
            flush=True,
        )
        tot["clips"] += len(job.variants)
        tot["clip_s"] += job.duration_s * len(job.variants)
        tot["wall_s"] += wall
        for k in ("encode_s", "diffusion_s", "postprocess_s", "export_s"):
            tot[k] += tm[k]
    return tot


def _expected(args) -> list[Path]:
    """The files a `run`, `link` or `moves` command must leave (the same plan as the worker's; no GPU)."""
    out = Path(args.out)
    if args.cmd == "run":
        jobs, _ = _plan(args)
        if not args.ignore_status:
            jobs, _ = skip_failing(jobs, load_status(out))
        return [j.outputs(out, n)[0] for j in jobs for n in j.variants]
    from .links import load_links, plan_links
    poses = getattr(args, "poses", None)
    if poses:
        from .poses import load_poses
        poses = load_poses(Path(poses))
    jobs = plan_links(load_links([Path(p) for p in args.recipes], poses=poses), Path(args.hub_root or args.out), args.only, poses=poses)
    if args.cmd == "moves":
        jobs = [j for j in jobs if j.kind == "move"]
    return [j.outputs(out)[0] for j in jobs]


def cmd_run(args) -> int:
    out = Path(args.out)
    jobs, bands = _plan(args)
    if not args.ignore_status:
        jobs, skipped = skip_failing(jobs, load_status(out))
        for g in sorted({f"{j.activity}.{j.phase}.{j.band}" for j in skipped}):
            print(f"[motiongen] skip failing prompt group {g} (recipes.status.toml; change the recipe or --ignore-status)")
    todo = [j for j in jobs if args.force or not j.done(out)]
    print(f"[motiongen] {len(jobs)} jobs planned, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"(steps {args.steps}, batch <= {args.batch}, {args.precision}, postprocess {'off' if args.no_postprocess else 'on'})")
    if bands.placeholder:
        print(f"[motiongen] bands: {bands.source} is a PLACEHOLDER (MG4 census pending)")
    if not todo:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for p in materialize_pose_ends(todo, Path(args.hub_root or args.out), out):
        print(f"[motiongen] key pose written: {p}")
    t_start = time.perf_counter()
    worker = _make_worker(args)
    warm = worker.warm_embeddings([j.prompt for j in todo])
    print(f"[motiongen] embeddings: {warm}")
    tot = run_jobs(todo, worker, args, bands, out, out / "jobs.jsonl")
    total = time.perf_counter() - t_start
    c = max(1, tot["clips"])
    print(
        f"[motiongen] measurement: {tot['clips']} clips ({tot['clip_s']:.0f} s of motion) in {total:.1f} s wall "
        f"(startup {worker.load_s:.1f} s model + {warm['s']:.1f} s embeddings); generation {tot['wall_s'] / c:.2f} s/clip, "
        f"{tot['wall_s'] / max(1e-6, tot['clip_s']) * 6:.2f} s per 6 s clip"
    )
    return 0


def cmd_bench(args) -> int:
    """Speed matrix on the given recipes (one process). Writes BVH under <out>/_bench/<setting>/."""
    import torch

    out = Path(args.out)
    bands = load_bands(_bands_path(args))
    acts = load_recipes([Path(p) for p in args.recipes])
    if args.fresh_cache:
        import tempfile

        args.cache = tempfile.mkdtemp(prefix="motiongen-emb-")
    worker = _make_worker(args)
    jobs1 = plan(acts, bands, only=args.only, max_batch=64)
    warm = worker.warm_embeddings([j.prompt for j in jobs1])
    print(f"[bench] model load {worker.load_s:.1f} s; embeddings {warm}")
    rows = []

    def one(label, steps, batch, precision, postprocess):
        worker.precision = precision
        worker.postprocess = postprocess
        worker._install_precision(precision)
        a = argparse.Namespace(**vars(args))
        a.steps, a.precision, a.no_postprocess = steps, precision, not postprocess
        jobs = plan([dataclasses.replace(x, variants=batch) for x in acts], bands, only=args.only, max_batch=batch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        tot = run_jobs(jobs, worker, a, bands, out / "_bench" / label, None)
        m = _metric_means(out / "_bench" / label, jobs)
        row = {"setting": label, "steps": steps, "batch": batch, "precision": precision, "postprocess": postprocess,
               "clips": tot["clips"], "s_per_clip": tot["wall_s"] / tot["clips"],
               "s_per_6s_clip": tot["wall_s"] / tot["clip_s"] * 6, "diff_s_per_clip": tot["diffusion_s"] / tot["clips"],
               "pp_s_per_clip": tot["postprocess_s"] / tot["clips"], "bvh_s_per_clip": tot["export_s"] / tot["clips"],
               "vram_peak_mb": round(worker.vram_peak_mb()), **m}
        rows.append(row)
        print("[bench] " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    # warm-up (CUDA kernels, allocator) not counted
    one("warmup", 10, 2, "fp32", True)
    rows.clear()
    for s in args.steps_list:
        one(f"steps{s}_b4_fp32", s, 4, "fp32", True)
    for b in args.batch_list:
        if b != 4:
            one(f"steps{args.steps}_b{b}_fp32", args.steps, b, "fp32", True)
    for p in ("fp16", "bf16"):
        one(f"steps{args.steps}_b4_{p}", args.steps, 4, p, True)
    one(f"steps{args.steps}_b4_fp32_nopp", args.steps, 4, "fp32", False)
    (out / "_bench").mkdir(parents=True, exist_ok=True)
    (out / "_bench" / "bench.json").write_text(json.dumps({"embeddings": warm, "model_load_s": worker.load_s, "rows": rows}, indent=2), encoding="utf-8")
    print("\n| setting | s/clip | s per 6 s clip | diffusion s/clip | postproc s/clip | bvh s/clip | VRAM MB | foot skate m/s | jerk m/s^3 | pelvis err m |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['setting']} | {r['s_per_clip']:.2f} | {r['s_per_6s_clip']:.2f} | {r['diff_s_per_clip']:.2f} | {r['pp_s_per_clip']:.2f} | "
              f"{r['bvh_s_per_clip']:.2f} | {r['vram_peak_mb']} | {r.get('foot_skate_mps', 0):.3f} | {r.get('jerk_mps3', 0):.0f} | {r.get('pelvis_height_err_m', float('nan')):.3f} |")
    return 0


def _metric_means(root: Path, jobs: list[Job]) -> dict:
    acc: dict[str, list[float]] = {}
    for j in jobs:
        for n in j.variants:
            p = j.outputs(root, n)[1]
            if p.exists():
                for k, v in json.loads(p.read_text(encoding="utf-8"))["metrics"].items():
                    acc.setdefault(k, []).append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def cmd_selftest(args) -> int:
    from .selftest import main as selftest_main

    return selftest_main()


def cmd_joints(args) -> int:
    """Write the SOMA-77 joint list (name, parent, rest offset cm) that the BVH files use."""
    os.environ.setdefault("LOCAL_CACHE", "true")
    from kimodo.skeleton import SOMASkeleton77

    sk = SOMASkeleton77()
    names = list(sk.bone_order_names)
    parents = sk.joint_parents.tolist()
    lines = ["# SOMA-77 joints in Kimodo BVH order (name parent). Generated by `python -m motiongen joints`.",
             "# BVH: extra wrapper joint 'Root' (6 channels, always zero) above Hips; Hips 6 channels; others ZYX rotation."]
    for i, n in enumerate(names):
        p = parents[i]
        lines.append(f"{n} {names[p] if p >= 0 else '-'}")
    Path(args.path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(names)} joints to {args.path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="motiongen", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_out: bool):
        p.add_argument("recipes", nargs="+", help="recipe TOML files")
        p.add_argument("--out", required=need_out, help="output root (e.g. 'animation packs/generated')")
        p.add_argument("--bands", help="bands.json (default: <out>/bands.json if present, else motiongen/default_bands.json)")
        p.add_argument("--only", action="append", help="activity id glob (repeatable), e.g. 'sit.*'")
        p.add_argument("--batch", type=int, default=DEFAULT_BATCH, help=f"max samples per GPU batch (default {DEFAULT_BATCH})")
        p.add_argument("--round", type=int, choices=[1, 2], help="MQ9 two-round generation: 1 = the first --round1-seeds "
                       "takes per prompt group, 2 = the rest (after `motiongen triage`); omit for one pass")
        p.add_argument("--round1-seeds", type=int, default=ROUND1_SEEDS, help=f"round-1 takes per group (default {ROUND1_SEEDS})")

    def gen(p):
        p.add_argument("--steps", type=int, default=DEFAULT_STEPS, help=f"diffusion steps (default {DEFAULT_STEPS}; Kimodo's CLI uses 100)")
        p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32", help="denoiser precision (autocast)")
        p.add_argument("--no-postprocess", action="store_true", help="skip Kimodo's foot-skate / constraint post-process")
        p.add_argument("--encoder-device", default="cpu", help="LLM2Vec device on a cache miss (default cpu; 8B bf16 = 16 GB)")
        p.add_argument("--bvh-rest", choices=["tpose", "seed"], default="tpose",
                       help="BVH rest pose: standard T-pose (default, world-axis offsets) or the BONES-SEED rest")
        p.add_argument("--cache", help="embedding cache dir (default $MOTIONGEN_CACHE or <out>/_cache/text-embeddings)")
        p.add_argument("--hub-root", help="root that relative hub sources of recipes/hubs.toml resolve against "
                                          "(default --out; e.g. 'animation packs/generated' for an --out sub-folder)")

    p = sub.add_parser("plan", help="dry run: list jobs")
    common(p, False)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run", help="generate clips (resumable)")
    common(p, True)
    gen(p)
    p.add_argument("--force", action="store_true", help="regenerate jobs whose outputs exist")
    p.add_argument("--ignore-status", action="store_true", help="also run prompt groups marked failing (recipes.status.toml)")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("bench", help="speed matrix (steps, batch, precision, postprocess)")
    common(p, True)
    gen(p)
    p.add_argument("--steps-list", type=int, nargs="+", default=[100, 50, 25])
    p.add_argument("--batch-list", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--fresh-cache", action="store_true", help="empty embedding cache (measures encoder load + encode)")
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("selftest", help="parse recipes and plan (no GPU)")
    p.set_defaults(fn=cmd_selftest)
    from .clipstats import add_parser as add_stats

    add_stats(sub)
    from .grade import add_parser as add_grade

    add_grade(sub)
    from .hubcheck import add_parser as add_hubcheck

    add_hubcheck(sub)
    from .snap import add_parser as add_snap

    add_snap(sub)
    from .link_worker import add_parser as add_link

    add_link(sub)
    from .moves import add_parser as add_moves
    add_moves(sub)
    from .strokes import add_parser as add_strokes

    add_strokes(sub)
    from .clean import add_parser as add_clean

    add_clean(sub)
    from .poses import add_parser as add_poses

    add_poses(sub)
    from .critic import add_parser as add_critic

    add_critic(sub)
    from .triage import add_parser as add_triage

    add_triage(sub)
    from .creature_cmd import add_parser as add_creature

    add_creature(sub)
    p = sub.add_parser("joints", help="write the SOMA-77 joint list file")
    p.add_argument("--path", default=str(HERE / "soma77_joints.txt"))
    p.set_defaults(fn=cmd_joints)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = ap.parse_args(argv)
    try:
        if args.cmd in supervise.COMMANDS and not getattr(args, "plan", False) and not os.environ.get(supervise.ENV):
            if not _expected(args):  # a wrong --only must not look like a finished run
                raise RecipeError(f"nothing to make from {', '.join(args.recipes)}"
                                  + (f" with --only {' '.join(args.only)}" if args.only else "")
                                  + ": no take matches, or every group is marked failing (recipes.status.toml)")
            return supervise.supervise(argv, args.cmd, lambda: _expected(args))
        return args.fn(args)
    except (RecipeError, HubError) as e:
        print(f"motiongen: recipe error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
