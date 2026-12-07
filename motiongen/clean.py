# SPDX-License-Identifier: GPL-3.0-or-later
"""`motiongen clean`: calm a MotionBricks pose piece on planted feet (Scrib tankard, 2026-12-07).

The raw link output shakes: on the tankard pieces the hand's jerk was 2-3x a Kimodo take's, its speed rose and fell 25-50
times in 2-4 s, and planted feet drifted 5-8 cm. The usual mocap clean-up, zero phase, offline:

1. every joint rotation (and the pelvis) low-passed (`--cut-hz`, a Gaussian with that -3 dB point);
2. each stop (a held key, the take's ends) eased into and out of: the filtered motion still arrives with speed and would
   stop dead on the hold, so the playhead slows over `EASE` of the segment there (a passed key keeps its speed);
3. the key poses put back exactly, held frames included (provenance `keys`): what the filter took from them is spread
   over the segments each side with a minimum-jerk weight;
4. `--feet <pose>`: both feet stay where that pose has them (two-bone IK, foot rotation kept).

Writes `<out>/<piece>/<take>.bvh` + `.prov.json` (the source's, with a `clean` table).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import poses, soma

EASE = 0.3  # share of a segment over which the playhead starts from, or comes to, rest
HALF = 12  # filter half width, frames (format: 3 sigma at the lowest useful cut)


def _rotvec(m: np.ndarray) -> np.ndarray:
    q = soma.mat_to_quat(m)
    n = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    return np.where(n > 1e-9, q[..., :3] / np.maximum(n, 1e-9) * 2.0 * np.arctan2(n, q[..., 3:]), 0.0)


def _exp(v: np.ndarray) -> np.ndarray:
    a = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = np.where(a > 1e-9, v / np.maximum(a, 1e-9), 0.0)
    return soma.quat_to_mat(np.concatenate([axis * np.sin(a / 2), np.cos(a / 2)], -1))


def _low_pass(x: np.ndarray, sigma: float) -> np.ndarray:
    k = np.arange(-HALF, HALF + 1)
    w = np.exp(-(k**2) / (2 * sigma * sigma))
    w /= w.sum()
    pad = np.pad(x, [(HALF, HALF)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.stack([np.tensordot(w, pad[i : i + 2 * HALF + 1], 1) for i in range(len(x))])


def min_jerk(t):
    t = np.clip(t, 0.0, 1.0)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def eased(t: np.ndarray, start: bool, end: bool) -> np.ndarray:
    """Segment time 0-1 -> source time 0-1 with no speed at a stopped end: speed ramps up over `EASE` (smoothstep),
    level between."""
    grid = np.linspace(0.0, 1.0, 513)
    up = np.clip(grid / EASE, 0, 1) if start else np.ones_like(grid)
    down = np.clip((1 - grid) / EASE, 0, 1) if end else np.ones_like(grid)
    v = (up * up * (3 - 2 * up)) * (down * down * (3 - 2 * down))
    s = np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2)])
    return np.interp(t, grid, s / s[-1])


def clean(local: np.ndarray, root: np.ndarray, fps: float, holds: list[tuple[int, int]], cut_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Steps 1 to 3; `holds` = each key's first and last frame in the take, where the source is exact already."""
    sigma = 0.1325 / cut_hz * fps  # -3 dB of a Gaussian of sigma seconds is at 0.1325 / sigma Hz
    q = soma.mat_to_quat(local)
    for i in range(1, len(q)):  # one hemisphere along time
        q[i] *= np.where((q[i] * q[i - 1]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    q, at = _low_pass(q, sigma), _low_pass(root, sigma)
    when = np.arange(len(q), dtype=float)
    for k, (a, b) in enumerate(zip(holds, holds[1:])):
        f = np.arange(a[1], b[0] + 1)
        stops = (k == 0 or a[1] > a[0], k + 2 == len(holds) or b[1] > b[0])
        when[f] = a[1] + (b[0] - a[1]) * eased((f - a[1]) / (b[0] - a[1]), *stops)
    i = np.minimum(when.astype(int), len(q) - 2)
    w = when - i
    q, at = q[i] * (1 - w)[:, None, None] + q[i + 1] * w[:, None, None], at[i] * (1 - w)[:, None] + at[i + 1] * w[:, None]
    out = soma.quat_to_mat(q / np.linalg.norm(q, axis=-1, keepdims=True))
    miss = [[(_rotvec(np.swapaxes(out[f], -1, -2) @ local[f]), root[f] - at[f]) for f in h] for h in holds]
    for (a, b), left, right in zip(zip(holds, holds[1:]), miss, miss[1:]):
        for f in range(a[1] + 1, b[0]):
            t = min_jerk((f - a[1]) / (b[0] - a[1]))
            out[f] = out[f] @ _exp(left[1][0] * (1 - t) + right[0][0] * t)
            at[f] += left[1][1] * (1 - t) + right[0][1] * t
    for a, b in holds:
        out[a : b + 1], at[a : b + 1] = local[a], root[a]
    return out, at


def plant(local: np.ndarray, root: np.ndarray, stand: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Step 4 on every frame."""
    p, g = poses.positions(*stand), soma.globals_from_locals(stand[0][None])[0]
    parents = soma.rest()["parents"]
    out = []
    for lo, r in zip(local, root):
        for eff in ("foot_l", "foot_r"):
            chain = poses.IK_CHAINS[eff]
            end = poses._ix(chain[2])
            lo, _ = poses.two_bone_ik(lo, r, chain, p[end], np.array(poses.STRAIGHT_HINT["foot"]))
            lo[end] = soma.globals_from_locals(lo[None])[0][parents[end]].T @ g[end]
        out.append(lo)
    return np.stack(out)


def cmd_clean(args) -> int:
    book = poses.PoseBook(Path(args.hub_root), poses.default_poses()) if args.feet else None
    stand = None
    if book:
        lo, r, *_ = book.frame(args.feet)
        stand = poses.place(lo, r, {"x": 0.0, "z": 0.0, "yaw": 0.0})
    for take in map(Path, args.takes):
        prov = json.loads(take.with_suffix(".prov.json").read_text(encoding="utf-8"))
        local, root, _rest, fps = soma.read_soma_bvh(take)
        local, root = local.copy(), root.copy()
        holds = [(k["frame"], min(k["frame"] + k["hold"], len(local) - 1)) for k in prov["keys"]]
        local, root = clean(local, root, fps, holds, args.cut_hz)
        if stand:
            local = plant(local, root, stand)
        out = Path(args.out) / take.parent.name / take.name
        out.parent.mkdir(parents=True, exist_ok=True)
        soma.write_bvh(out, local, root, fps)
        prov["clean"] = {"cut_hz": args.cut_hz, "feet": args.feet, "from": take.name}
        out.with_suffix(".prov.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
        print(f"[motiongen clean] {out}: keys at " + ", ".join(f"{k['name']} {a / fps:.2f}-{b / fps:.2f} s" for k, (a, b) in zip(prov["keys"], holds)))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("clean", help="calm MotionBricks pose pieces: low pass, exact key poses, planted feet")
    p.add_argument("takes", nargs="+", help="link takes (.bvh with their .prov.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--hub-root", default=".")
    p.add_argument("--cut-hz", type=float, default=2.6, help="low-pass -3 dB point (default 2.6: the owner's pick on the tankard, 2026-12-07)")
    p.add_argument("--feet", default="", help="a standing pose both feet stay on for the whole take, e.g. hub:stand.idle")
    p.set_defaults(fn=cmd_clean)
