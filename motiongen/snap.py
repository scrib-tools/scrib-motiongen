# SPDX-License-Identifier: GPL-3.0-or-later
"""Endpoint snap for Kimodo takes pinned to poses (Scrib BG-201, B4; numpy only).

Kimodo's full-body pose constraint keys joint positions, so a take lands on its start / end pose within a few cm but
with the wrists (and sometimes a shin) up to 50-67 deg off in twist (`hubcheck` on holds1: RightHand on the counter
lean). Scrib joins the next piece on that pose with no blend, so the take's end frames must BE the pose. This spreads
the end error over a window, as MotionBricks' endpoint correction does for its links: per joint the local rotation
that takes the take's end frame onto the pose is applied in full at the end and eased to none (smoothstep) over
`window` frames inward; the pelvis height the same way. The pose is turned to the take's own facing at that frame
(`poses.heading`, the same function on both, so no spin is added) and keeps the take's pelvis XZ, so only the body
shape snaps, never where the take stands. A take whose two ends name the same pose (a loop) snaps its last frame to
its first frame's placement, so it closes exactly; its start correction applies to every frame (the two ends' errors
are nearly equal, so the end only eases in the small rest).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import soma
from .poses import heading

HIPS = 0  # SOMA-77 root joint
LOOP_TURN_DEG = 30.0  # a take turning less than this between two copies of one pose is a loop
LOOP_DRIFT_M = 0.2  # ... and standing less than this far from where it started


def _log(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (rad)."""
    c = max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))
    a = math.acos(c)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if a < 1e-6:
        return 0.5 * v
    if math.pi - a < 1e-4:  # near 180 deg: axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(r) + 1.0) / 2.0, 0.0))
        i = int(np.argmax(ax))
        ax[np.arange(3) != i] = (r[i] + r[:, i])[np.arange(3) != i] / (4.0 * ax[i])
        return a * ax / np.linalg.norm(ax)
    return a / (2.0 * math.sin(a)) * v


def _exp(v: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * kx + (1.0 - math.cos(a)) * kx @ kx


def placed(pose_local: np.ndarray, pose_root: np.ndarray, yaw: float, xz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`pose` turned about +Y to face `yaw` (rad, `poses.heading` convention) with its pelvis at `xz` (height kept)."""
    loc = pose_local.copy()
    loc[HIPS] = soma.rot_y(yaw - heading(pose_local, pose_root)) @ loc[HIPS]
    return loc, np.array([xz[0], pose_root[1], xz[1]])


def snap_ends(local: np.ndarray, root: np.ndarray, start=None, end=None, window: int = 15) -> tuple[np.ndarray, np.ndarray, dict]:
    """`local` (T, 77, 3, 3) T-pose locals and `root` (T, 3) pelvis (m) with each given end snapped onto its pose
    (`start` / `end` = (pose locals (77, 3, 3), pose pelvis (3,)) or None). Returns the new arrays and the largest
    correction per end (deg, the joint; pelvis height cm)."""
    local, root = local.copy(), root.astype(np.float64).copy()
    n = len(local)
    w = max(1, min(window, n - 1))
    report = {}
    # A loop: the same pose at both ends, standing where it started and facing the same way (a turn in place between
    # two copies of one hub is not a loop: its end keeps its own facing).
    same = (start is not None and end is not None and np.allclose(start[0], end[0]) and np.allclose(start[1], end[1])
            and abs(math.remainder(heading(local[-1], root[-1]) - heading(local[0], root[0]), math.tau)) < math.radians(LOOP_TURN_DEG)
            and float(np.linalg.norm((root[-1] - root[0])[[0, 2]])) < LOOP_DRIFT_M)
    first = None
    for key, pose, k in (("start", start, 0), ("end", end, n - 1)):
        if pose is None:
            continue
        if key == "end" and same and first is not None:
            tgt_l, tgt_r = first  # a loop: close on the first frame exactly
        else:
            tgt_l, tgt_r = placed(pose[0], pose[1], heading(local[k], root[k]), root[k][[0, 2]])
            if key == "start":
                first = (tgt_l, tgt_r)
        corr = [_log(tgt_l[j] @ local[k][j].T) for j in range(local.shape[1])]
        dy = tgt_r[1] - root[k][1]
        dxz = (tgt_r - root[k])[[0, 2]] if key == "end" and same else np.zeros(2)
        # A loop's start correction holds over the whole take (its end has nearly the same error: a wrist twist eased
        # in and out every pass would show), then the end's residual eases in as usual.
        whole = key == "start" and same
        frames = range(n) if whole else range(0, w + 1) if k == 0 else range(n - 1 - w, n)
        for f in frames:
            u = 1.0 if whole else 1.0 - abs(f - k) / w
            s = u * u * (3.0 - 2.0 * u)
            for j, c in enumerate(corr):
                local[f][j] = _exp(s * c) @ local[f][j]
            root[f][1] += s * dy
            root[f][[0, 2]] += s * dxz
        worst = int(np.argmax([np.linalg.norm(c) for c in corr]))
        report[key] = {"rot_max_deg": round(math.degrees(float(np.linalg.norm(corr[worst]))), 2),
                       "joint": soma.rest()["names"][worst], "pelvis_dy_cm": round(float(dy) * 100, 2)}
    return local, root, report


HANDS = (("hand_l", ("LeftArm", "LeftForeArm", "LeftHand")), ("hand_r", ("RightArm", "RightForeArm", "RightHand")))


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def snap_keys(local: np.ndarray, root: np.ndarray, keys: list, window: int = 15) -> tuple[np.ndarray, dict]:
    """Scrib OU5: the hands onto mid-take key poses. Kimodo's full-body key lands the wrists a few cm off (8-13 cm on a
    hand at the mouth), and a use clip's hand must be on the game's grip at its marks. `keys` = [(pose locals, pose
    pelvis, frames)]: per hand the wrist error (character frame: pelvis XZ, heading) at the keyed frames, held across
    the keyed span and eased (smoothstep) to none over `window` frames on each side, is put back by two-bone IK of the
    arm on every frame it covers (the wrist keeps its world rotation). The take's first and last frames are never
    touched (its ends are snapped by `snap_ends`). Returns the new locals and {hand: max correction cm}."""
    from .poses import IK_CHAINS, STRAIGHT_HINT, _ix, heading, positions, to_char, to_world, two_bone_ik

    n = len(local)
    local = local.copy()
    off = {e: np.zeros((n, 3)) for e, _ in HANDS}
    wsum = np.zeros(n)
    for pl, pr, frames in keys:
        frames = sorted(f for f in frames if 0 < f < n - 1)
        if not frames:
            continue
        pp = positions(pl, pr)
        want = {e: to_char(pp[_ix(c[2])], (pr[0], pr[2]), heading(pl, pr, pp)) for e, c in HANDS}
        err = {}
        for f in frames:
            p = positions(local[f], root[f])
            h = heading(local[f], root[f], p)
            for e, c in HANDS:
                err.setdefault(e, []).append(want[e] - to_char(p[_ix(c[2])], (root[f][0], root[f][2]), h))
        a, b = frames[0], frames[-1]
        for f in range(1, n - 1):
            if a <= f <= b:
                w = 1.0
            elif f < a:
                w = _smooth(1.0 - (a - f) / window)
            else:
                w = _smooth(1.0 - (f - b) / window)
            if w <= 0.0:
                continue
            k = int(np.argmin([abs(f - g) for g in frames]))  # the nearest keyed frame's error
            for e, _ in HANDS:
                off[e][f] += w * err[e][k]
            wsum[f] += w
    report = {e: 0.0 for e, _ in HANDS}
    for f in range(1, n - 1):
        if wsum[f] <= 0.0:
            continue
        p = positions(local[f], root[f])
        h = heading(local[f], root[f], p)
        for e, c in HANDS:
            d = off[e][f] / max(1.0, wsum[f])
            if float(np.linalg.norm(d)) < 1e-4:
                continue
            tgt = to_world(to_char(p[_ix(c[2])], (root[f][0], root[f][2]), h) + d, (root[f][0], root[f][2]), h)
            hint = soma.rot_y(h) @ np.array(STRAIGHT_HINT["hand"])
            local[f], _ = two_bone_ik(local[f], root[f], IK_CHAINS[e], tgt, hint)
            report[e] = max(report[e], round(float(np.linalg.norm(d)) * 100, 1))
    return local, report


def snap_file(path: Path, start=None, end=None, window: int = 15) -> dict:
    """Snaps a SOMA-77 BVH in place (its rest kind and frame rate kept); returns `snap_ends`' report."""
    local, root, rest, fps = soma.read_soma_bvh(path)
    local, root, report = snap_ends(local, root, start, end, window)
    soma.write_bvh(path, local, root, fps, rest)
    return report


def _end_pose(prov: dict, end: str, hubs, hub_root: Path):
    """The (locals, pelvis) a take's `from` / `to` end names in its provenance (`*_hub` or `*_clip`), else None."""
    if prov.get(f"{end}_hub"):
        hub = hubs[prov[f"{end}_hub"]]
        path, k = hub.source_path(hub_root), hub.frame
    elif isinstance(prov.get(f"{end}_clip"), dict):
        c = prov[f"{end}_clip"]
        path, k = Path(c["path"]), int(c["frame"])
    else:
        return None
    local, root, _rest, _fps = soma.read_soma_bvh(path)
    return local[k], root[k]


def snap_take(bvh: Path, hub_root: Path, hubs=None, window: int = 15) -> dict | None:
    """Snaps one generated take onto the poses its `.prov.json` names (and records the report there as `end_snap`);
    None when it names none. Idempotent: a snapped take's correction is ~0."""
    import json

    from .hubs import default_hubs

    prov_path = bvh.with_suffix(".prov.json")
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    hubs = default_hubs() if hubs is None else hubs
    start, end = _end_pose(prov, "from", hubs, hub_root), _end_pose(prov, "to", hubs, hub_root)
    keys = []
    for k, e in sorted(prov.get("constraints", {}).items()):
        if k.startswith("key_pose_") and e.get("source"):
            kl, kr, _r, _f = soma.read_soma_bvh(Path(e["source"]))
            keys.append((kl[int(e.get("source_frame", 0))], kr[int(e.get("source_frame", 0))], e["frames"]))
    if start is None and end is None and not keys:
        return None
    report = snap_file(bvh, start, end, window) if start is not None or end is not None else {}
    if keys:
        local, root, rest, fps = soma.read_soma_bvh(bvh)
        local, kr = snap_keys(local, root, keys, window)
        soma.write_bvh(bvh, local, root, fps, rest)
        prov["key_snap_cm"] = kr
    prov["end_snap"] = {**report, "window_frames": window}
    tmp = prov_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    tmp.replace(prov_path)
    return report


def cmd_snap(args) -> int:
    root = Path(args.dir)
    hub_root = Path(args.hub_root or root)
    n = 0
    for bvh in sorted(root.rglob("*.bvh")):
        if bvh.parent.name == "_poses" or not bvh.with_suffix(".prov.json").exists():
            continue
        r = snap_take(bvh, hub_root, window=args.window)
        if r is not None:
            n += 1
            print(f"{bvh.stem}: " + "; ".join(f"{k} {v['rot_max_deg']} deg ({v['joint']}), pelvis {v['pelvis_dy_cm']:+} cm" for k, v in r.items()))
    print(f"[motiongen] snapped {n} takes")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("snap", help="snap generated takes' ends exactly onto the hub / key poses their provenance names")
    p.add_argument("dir", help="a run's output folder (recursive)")
    p.add_argument("--hub-root", help="root that relative hub sources resolve against (default: dir)")
    p.add_argument("--window", type=int, default=15, help="frames the end correction eases over (default 15 = 0.5 s)")
    p.set_defaults(fn=cmd_snap)
