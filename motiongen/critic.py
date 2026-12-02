# SPDX-License-Identifier: GPL-3.0-or-later
"""`python -m motiongen critic <dir> [--verdicts]`: MotionCritic scores per take, advisory (MQ3 trial).

MotionCritic (Wang et al., ICLR 2025, arXiv 2407.02272, github.com/ou524u/MotionCritic) is a learned scalar "looks
right" score trained on human better/worse choices among MDM generations. This module is our adapter only: the model
code and weights are NOT part of this repo (the code repo has no licence file; the weights' HuggingFace card says MIT).
Install it outside every repo and point `--critic-home` or `MOTIONCRITIC_HOME` at the clone (the folder holding
`MotionCritic/`); weights default to `<home>/MotionCritic/pretrained/motioncritic_pre.pth` (`--weights` /
`MOTIONCRITIC_WEIGHTS`). Needs torch: run it with the critic's own venv, e.g.
`C:/mbtest/motioncritic/.venv/Scripts/python.exe -m motiongen critic <dir>`.

Input format (read from the MotionCritic repo at commit 71e9f52, `docs/dataset.md`, `MotionCritic/parsedata.py`
`into_critic`, `MDMCritic/sample/critic_generate.py` `outof_mdm`, `MDMCritic/data_loaders/a2m/dataset.py` `_load`;
paper section 3.1): `[batch, 60, 25, 3]` float = 60 frames at 24 fps; rows 0-23 = SMPL joint rotations as axis-angle,
local to the parent, joint 0 global (SMPL order, `MDMCritic/data_loaders/humanml_utils.py`); row 24 = root (pelvis)
translation in m relative to the first frame. Frame: Y up (the critic-side renderer floors the mesh at min Y), facing
free (HumanAct12 is not front-aligned).

Mapping (SOMA-77 -> SMPL 24). Both rest poses are T-poses, Y up, facing +Z, left on +X, so with SOMA's standard T-pose
convention (identity = T-pose) a joint's global rotation transfers as is: SMPL global = SOMA global of the matching
joint, SMPL local = parent^T global (`rot` mode, exact up to bone-direction differences of the two rests; Neck2 and
the fingers are dropped, SMPL hands identity). `pos` mode rebuilds rotations from joint positions (swing only; root and
chest from a frame) so any BVH (LaFAN1 for the sanity check) maps the same way.

Score per take: sliding 60-frame windows (stride `STRIDE_FRAMES`), mean and min of the window scores. Written to
grades.json as `critic` = {mean, min, windows, mode} — advisory, never a gate, never hides a take (spec
motion-quality.md "Judges": only a judge measured at the agreement bar may hide takes).

Trial result (MQ3, 2026-12-02, loco1 + loco2, 360 rated takes): within-prompt-group AUC 0.52, below the 0.65 bar;
real mocap (LaFAN1) does not score above Kimodo, and pinning the root (feet skating) raises the score. Not adopted as a
pre-filter; details in Scrib docs/research/anim-2026-12-02/motioncritic.md.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from . import soma
from .clipstats import collect, forward_kinematics, parse_bvh
from .grade import group_of_stem, load_verdicts, write_json_atomic

CRITIC_FPS = 24.0  # MotionCritic input rate (paper 3.1: "60 frames, 24 fps"); format
CRITIC_LEN = 60  # frames per window (docs/dataset.md); format
STRIDE_FRAMES = 12  # window hop at 24 fps (0.5 s); tunables: const (offline dev tool, not shipped)

# SMPL 24 joints (humanml_utils.py HML_JOINT_NAMES + the two hand joints) and their parents (SMPL kinematic tree).
SMPL = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
        "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
        "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand"]
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
# Source joint per SMPL body joint (0-21); hands (22, 23) stay identity.
SOMA_MAP = ["Hips", "LeftLeg", "RightLeg", "Spine1", "LeftShin", "RightShin", "Spine2", "LeftFoot", "RightFoot",
            "Chest", "LeftToeBase", "RightToeBase", "Neck1", "LeftShoulder", "RightShoulder", "Head", "LeftArm",
            "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
LAFAN_MAP = ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot", "RightFoot",
             "Spine2", "LeftToe", "RightToe", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
             "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
# pos mode: child whose direction sets each joint's swing; None = frame-built (root, chest) or leaf (identity local).
SWING_CHILD = {3: 6, 6: 9, 12: 15, 13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21, 1: 4, 2: 5, 4: 7, 5: 8, 7: 10, 8: 11}


# ---------------------------------------------------------------- rotations


def mats_to_axis_angle(m: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 3) axis-angle (rad)."""
    q = soma.mat_to_quat(m)  # x y z w, w >= 0
    v = q[..., :3]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(s, q[..., 3:4])
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(s > 1e-9, ang / s, 2.0)
    return v * k


def _between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(T, 3, 3) minimal rotations taking unit vectors a to b (rows)."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    v = np.cross(a, b)
    c = np.sum(a * b, -1)
    vx = np.zeros(a.shape[:-1] + (3, 3))
    vx[..., 0, 1], vx[..., 0, 2], vx[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    vx[..., 1, 0], vx[..., 2, 0], vx[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    k = 1.0 / np.maximum(1.0 + c, 1e-9)
    return np.eye(3) + vx + vx @ vx * k[..., None, None]


def _frame(lateral: np.ndarray, up: np.ndarray) -> np.ndarray:
    """(T, 3, 3) orthonormal frame, columns x = lateral (left), y = up, z = forward."""
    x = lateral / np.linalg.norm(lateral, axis=-1, keepdims=True)
    z = np.cross(x, up)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, y, z], -1)


def locals_from_smpl_globals(g: np.ndarray) -> np.ndarray:
    loc = np.empty_like(g)
    for i, p in enumerate(SMPL_PARENTS):
        loc[:, i] = g[:, i] if p < 0 else np.swapaxes(g[:, p], -1, -2) @ g[:, i]
    return loc


def soma_rest22() -> np.ndarray:
    r = soma.rest()
    return np.array([r["tpose"][r["index"][n]] for n in SOMA_MAP])


def ik_from_positions(pos: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """(T, 22, 3) SMPL-order body joint positions -> (T, 24, 3, 3) SMPL local rotations relative to `rest` (22, 3)."""
    T = pos.shape[0]
    g = np.zeros((T, 24, 3, 3))
    up_r = np.broadcast_to(rest[9] - rest[0], (T, 3))
    f_rest = _frame(np.broadcast_to(rest[1] - rest[2], (T, 3)), up_r)
    g[:, 0] = _frame(pos[:, 1] - pos[:, 2], pos[:, 9] - pos[:, 0]) @ np.swapaxes(f_rest, -1, -2)
    for j in range(1, 24):
        p = SMPL_PARENTS[j]
        if j == 9:  # chest: frame from the shoulders and the neck (keeps torso twist)
            fr = _frame(np.broadcast_to(rest[16] - rest[17], (T, 3)), np.broadcast_to(rest[12] - rest[9], (T, 3)))
            g[:, j] = _frame(pos[:, 16] - pos[:, 17], pos[:, 12] - pos[:, 9]) @ np.swapaxes(fr, -1, -2)
        elif j in SWING_CHILD:
            c = SWING_CHILD[j]
            rd = np.einsum("tij,j->ti", g[:, p], rest[c] - rest[j])
            g[:, j] = _between(rd, pos[:, c] - pos[:, j]) @ g[:, p]
        else:
            g[:, j] = g[:, p]
    return locals_from_smpl_globals(g)


# ---------------------------------------------------------------- sources


def smpl_from_soma(path: Path, mode: str = "rot") -> tuple[np.ndarray, np.ndarray, float]:
    """SOMA-77 BVH -> (SMPL local rotations (T, 24, 3, 3), root (T, 3) m, fps)."""
    local, root, _, fps = soma.read_soma_bvh(path)
    idx = [soma.rest()["index"][n] for n in SOMA_MAP]
    if mode == "pos":
        pos = soma.world_positions(local, root)[:, idx]
        return ik_from_positions(pos, soma_rest22()), pos[:, 0], fps
    gs = soma.globals_from_locals(local)
    g = np.empty((local.shape[0], 24, 3, 3))
    g[:, :22] = gs[:, idx]
    g[:, 22], g[:, 23] = g[:, 20], g[:, 21]
    return locals_from_smpl_globals(g), root, fps


def smpl_from_bvh(path: Path, joint_map: list[str], unit: float = 0.01) -> tuple[np.ndarray, np.ndarray, float]:
    """Any BVH with the named joints -> `pos`-mode SMPL locals (rest = SOMA's T-pose), root positions, fps."""
    b = parse_bvh(path)
    pos = forward_kinematics(b, unit, "channels")[:, [b.names.index(n) for n in joint_map]]
    return ik_from_positions(pos, soma_rest22()), pos[:, 0], 1.0 / b.frame_time


def resample(loc: np.ndarray, root: np.ndarray, fps: float, out_fps: float = CRITIC_FPS) -> tuple[np.ndarray, np.ndarray]:
    """Linear root, normalized-lerp quaternion joints (sign-aligned) from `fps` to `out_fps`."""
    T = loc.shape[0]
    n = int(math.floor((T - 1) / fps * out_fps)) + 1
    t = np.arange(n) * fps / out_fps
    i0 = np.clip(np.floor(t).astype(int), 0, T - 1)
    i1 = np.clip(i0 + 1, 0, T - 1)
    w = (t - i0)[:, None]
    r = root[i0] * (1 - w) + root[i1] * w
    q = soma.mat_to_quat(loc)
    q0, q1 = q[i0], q[i1]
    q1 = np.where(np.sum(q0 * q1, -1, keepdims=True) < 0, -q1, q1)
    qi = q0 * (1 - w[..., None]) + q1 * w[..., None]
    return soma.quat_to_mat(qi), r


def to_windows(loc: np.ndarray, root: np.ndarray, fps: float, face: bool = True, inplace: bool = False) -> np.ndarray:
    """(N, L, 25, 3) critic inputs: 24 fps, windows of CRITIC_LEN (one shorter window if the clip is short).
    `face`: turn each window about Y so its first frame faces +Z (the demo motions all start facing ~+Z, and the score
    moves by ~1-2 under a 90-180 deg yaw of the same take, measured). `inplace`: drop the horizontal root travel (the
    critic's training motions barely travel: median 0.07 m per window), keep the height."""
    m, r = resample(loc, root, fps)
    T = m.shape[0]
    L = min(CRITIC_LEN, T)
    starts = list(range(0, T - L + 1, STRIDE_FRAMES))
    if starts[-1] != T - L:
        starts.append(T - L)
    out = []
    for s in starts:
        w = m[s:s + L].copy()
        rr = r[s:s + L] - r[s]
        if face:
            f = w[0, 0][:, 2]  # pelvis forward (+Z column) of the first frame
            ry = soma.rot_y(-math.atan2(f[0], f[2]))
            w[:, 0] = ry @ w[:, 0]
            rr = rr @ ry.T
        if inplace:
            rr[:, [0, 2]] = 0.0
        out.append(np.concatenate([mats_to_axis_angle(w), rr[:, None]], 1))
    return np.stack(out).astype(np.float32)


# ---------------------------------------------------------------- model


def critic_home(arg: str | None) -> Path:
    h = arg or os.environ.get("MOTIONCRITIC_HOME")
    if not h:
        raise SystemExit("motiongen critic: set --critic-home or MOTIONCRITIC_HOME to the MotionCritic clone")
    return Path(h)


class Critic:
    """MotionCritic loaded from its clone (code imported from `<home>/MotionCritic`, never vendored), CPU by default."""

    def __init__(self, home: Path, weights: Path | None = None, device: str = "cpu"):
        import torch

        sys.path.insert(0, str(home / "MotionCritic"))
        from lib.model.critic import MotionCritic  # noqa: E402  (the clone's code)

        w = weights or Path(os.environ.get("MOTIONCRITIC_WEIGHTS", home / "MotionCritic" / "pretrained" / "motioncritic_pre.pth"))
        # load_critic.py's model shape; its torch.load has no map_location, so load the state dict here
        model = MotionCritic(depth=3, dim_feat=256, dim_rep=512, mlp_ratio=4)
        ck = torch.load(str(w), map_location=device, weights_only=True)
        sd = {k.removeprefix("module."): v for k, v in ck["model_state_dict"].items()}
        model.load_state_dict(sd)
        self.model = model.to(device).eval()
        self.torch, self.device = torch, device
        self.weights = str(w)

    def score(self, windows: np.ndarray, batch: int = 32) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(windows), batch):
                x = self.torch.from_numpy(windows[i:i + batch]).to(self.device)
                out.append(self.model.batch_critic(x).reshape(-1).cpu().numpy())
        return np.concatenate(out)


def score_take(critic: Critic, path: Path, mode: str = "rot", root_mode: str = "full",
               joint_map: list[str] | None = None) -> dict:
    if joint_map is None:
        loc, root, fps = smpl_from_soma(path, mode)
    else:
        loc, root, fps = smpl_from_bvh(path, joint_map)
    s = critic.score(to_windows(loc, root, fps, inplace=root_mode == "inplace"))
    return {"mean": round(float(s.mean()), 3), "min": round(float(s.min()), 3), "windows": len(s), "mode": mode,
            "root": root_mode}


# ---------------------------------------------------------------- evaluation (vs the owner's verdicts)


def auc(bad: list[float], ok: list[float]) -> float | None:
    """P(a reject scores below an ok take), ties 1/2 (low critic score = worse)."""
    if not bad or not ok:
        return None
    b, o = np.array(bad)[:, None], np.array(ok)[None, :]
    return float(np.mean((b < o) + 0.5 * (b == o)))


def within_group_auc(rows: list[dict], key: str) -> tuple[float | None, int, int]:
    """Pooled within-prompt-group AUC over all (reject, ok) pairs of the same group; (auc, pairs, groups used)."""
    hits, pairs, used = 0.0, 0, 0
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    for rs in by.values():
        bad = [r[key] for r in rs if r["reject"]]
        ok = [r[key] for r in rs if not r["reject"]]
        if bad and ok:
            used += 1
            a = auc(bad, ok)
            hits += a * len(bad) * len(ok)
            pairs += len(bad) * len(ok)
    return (hits / pairs if pairs else None), pairs, used


def _logit_fit(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 200) -> np.ndarray:
    """L2 logistic regression by Newton steps; x already standardized, intercept added here."""
    xa = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(xa.shape[1])
    reg = np.eye(xa.shape[1]) * l2
    reg[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-xa @ w))
        g = xa.T @ (p - y) + reg @ w
        h = xa.T @ (xa * (p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def logo_auc(rows: list[dict], feats: list[str]) -> float:
    """Leave-one-prompt-group-out logistic model on `feats` (as in AG0): AUC of the held-out predictions."""
    x = np.array([[r[f] for f in feats] for r in rows], dtype=float)
    y = np.array([float(r["reject"]) for r in rows])
    groups = np.array([r["group"] for r in rows])
    pred = np.zeros(len(rows))
    for gname in sorted(set(groups)):
        te = groups == gname
        tr = ~te
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
        w = _logit_fit((x[tr] - mu) / sd, y[tr])
        pred[te] = np.hstack([(x[te] - mu) / sd, np.ones((te.sum(), 1))]) @ w
    bad = [p for p, yy in zip(pred, y) if yy]
    ok = [p for p, yy in zip(pred, y) if not yy]
    return auc([-p for p in bad], [-p for p in ok])  # high predicted reject = low "score"


def eval_rows(grades: dict, verdicts: dict[str, str]) -> list[dict]:
    rows = []
    for k, v in verdicts.items():
        g = grades.get(k)
        if v not in ("keep", "maybe", "reject") or not g or "critic" not in g:
            continue
        m = g.get("metrics", {})
        rows.append({"id": k, "group": group_of_stem(k), "type": g.get("type", "other"), "verdict": v,
                     "reject": v == "reject", "mean": g["critic"]["mean"], "min": g["critic"]["min"],
                     "gated": bool(g.get("gates")), "flagged": bool(g.get("flags")),
                     "skate": m.get("skate_cm_s", 0.0), "jerk": math.log1p(m.get("jerk_p99", 0.0)),
                     "flight": m.get("flight_s", 0.0)})
    return rows


def report(rows: list[dict]) -> list[str]:
    out = []
    nb = sum(r["reject"] for r in rows)
    out.append(f"rated {len(rows)}: reject {nb}, keep {sum(r['verdict'] == 'keep' for r in rows)}, "
               f"maybe {sum(r['verdict'] == 'maybe' for r in rows)}")
    out += ["| score | global AUC (= LOGO, unfitted) | within-group AUC (pairs, groups) | within-group, AG1-ungated only |",
            "|---|---|---|---|"]
    ung = [r for r in rows if not r["gated"]]
    for key in ("mean", "min"):
        ga = auc([r[key] for r in rows if r["reject"]], [r[key] for r in rows if not r["reject"]])
        wa, pairs, used = within_group_auc(rows, key)
        wu, pu, gu = within_group_auc(ung, key)
        out.append(f"| critic {key} | {_f(ga)} | {_f(wa)} ({pairs}, {used}) | {_f(wu)} ({pu}, {gu}) |")
    out += ["", "| per type | n rej / ok | global AUC (mean) | within-group AUC (mean) |", "|---|---|---|---|"]
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t]
        ga = auc([r["mean"] for r in rs if r["reject"]], [r["mean"] for r in rs if not r["reject"]])
        wa, pairs, _ = within_group_auc(rs, "mean")
        out.append(f"| {t} | {sum(r['reject'] for r in rs)} / {sum(not r['reject'] for r in rs)} | {_f(ga)} | {_f(wa)} ({pairs}) |")
    out += ["", "| LOGO logistic features | AUC |", "|---|---|"]
    for feats in (["skate", "jerk", "flight"], ["mean"], ["skate", "jerk", "flight", "mean"]):
        out.append(f"| {' + '.join(feats)} | {_f(logo_auc(rows, feats))} |")
    out += ["", "| threshold (global, on mean) | keep+maybe hidden | keeps hidden | rejects caught | of them not AG1-gated | not gated nor flagged |",
            "|---|---|---|---|---|---|"]
    ok_scores = np.sort([r["mean"] for r in rows if not r["reject"]])
    for frac in (0.10, 0.20):
        thr = float(np.quantile(ok_scores, frac)) if len(ok_scores) else 0.0
        hid = [r for r in rows if r["mean"] < thr]
        caught = [r for r in hid if r["reject"]]
        out.append(f"| < {thr:.2f} (hides <= {int(frac * 100)} % of ok) | {sum(not r['reject'] for r in hid)} / {len(ok_scores)} | "
                   f"{sum(r['verdict'] == 'keep' for r in hid)} / {sum(r['verdict'] == 'keep' for r in rows)} | {len(caught)} / {nb} | "
                   f"{sum(not r['gated'] for r in caught)} / {sum(not r['gated'] and r['reject'] for r in rows)} | "
                   f"{sum(not r['gated'] and not r['flagged'] for r in caught)} / {sum(not r['gated'] and not r['flagged'] and r['reject'] for r in rows)} |")
    return out


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


# ---------------------------------------------------------------- command


def cmd_critic(args) -> int:
    root = Path(args.dir)
    files = collect([str(root)])
    if not files:
        print(f"motiongen critic: no .bvh files under {root}")
        return 1
    critic = Critic(critic_home(args.critic_home), Path(args.weights) if args.weights else None, args.device)
    gpath = Path(args.out) if args.out else root / "grades.json"
    grades = json.loads(gpath.read_text(encoding="utf-8")) if gpath.exists() else {}
    for f in files:
        c = score_take(critic, f, args.mode, args.root)
        grades.setdefault(f.stem, {})["critic"] = c
        if args.verbose:
            print(f"{f.stem}: mean {c['mean']:.2f} min {c['min']:.2f} ({c['windows']} windows)")
    write_json_atomic(gpath, grades)
    rows = sorted(((k, g["critic"]) for k, g in grades.items() if not k.startswith("_") and "critic" in g),
                  key=lambda kv: kv[0])
    by: dict[str, list[float]] = {}
    for k, c in rows:
        by.setdefault(group_of_stem(k), []).append(c["mean"])
    print("| group | takes | critic mean (min .. max) |\n|---|---|---|")
    for gname in sorted(by):
        v = by[gname]
        print(f"| {gname} | {len(v)} | {np.mean(v):.2f} ({min(v):.2f} .. {max(v):.2f}) |")
    print(f"wrote critic scores ({args.mode} mode, root {args.root}, weights {critic.weights}) into {gpath}")
    if args.verdicts is not None:
        vp = Path(args.verdicts) if args.verdicts else root / "verdicts.toml"
        print(f"\nagreement vs {vp} (reject vs keep+maybe; low score = worse)")
        print("\n".join(report(eval_rows(grades, load_verdicts(vp)))))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("critic", help="MotionCritic scores per take (advisory) -> grades.json `critic`")
    p.add_argument("dir", help="folder of generated SOMA-77 clips (recursive)")
    p.add_argument("--critic-home", help="MotionCritic clone (else MOTIONCRITIC_HOME); never vendored here")
    p.add_argument("--weights", help="checkpoint (else MOTIONCRITIC_WEIGHTS or <home>/MotionCritic/pretrained/motioncritic_pre.pth)")
    p.add_argument("--mode", choices=["rot", "pos"], default="rot", help="SOMA->SMPL mapping: rotations (default) or positions")
    p.add_argument("--root", choices=["full", "inplace"], default="full",
                   help="root translation as generated (default) or without horizontal travel")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", help="grades file to update (default <dir>/grades.json)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--verdicts", nargs="?", const="", default=None,
                   help="also print agreement with the owner's verdicts (default <dir>/verdicts.toml)")
    p.set_defaults(fn=cmd_critic)
