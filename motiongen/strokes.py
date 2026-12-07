# SPDX-License-Identifier: GPL-3.0-or-later
"""`motiongen strokes`: the turning points of the work in a Kimodo take, as key poses to paste (2026-12-07).

A Kimodo take of a job (recipes/work-postures.toml) holds several strokes. Each stroke turns round where the hands do: the
back and the end of a push, the top and the bottom of a blow. This finds those frames and prints, per take, how much the
body works (trunk, twist, knees, pelvis) and, with `--toml`, the `[[pose]]` tables of the strokes: the take's own pelvis
path and spine (`place.base`), its feet put flat where they stand, and the middle of the two wrists as a first guess for
the tool. It measures; it never ranks takes by look.
"""

from __future__ import annotations

import glob
import math
from pathlib import Path

import numpy as np

from . import clean as cl
from . import poses, soma

SIGMA = 3.0  # frames: strokes are slow next to it
MIN_GAP_S, MIN_STROKE_M = 0.35, 0.10  # two turning points closer than this are one
HEEL_FLAT_DEG = 6.0


def _angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    c = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def signals(local: np.ndarray, root: np.ndarray, base: int) -> dict[str, np.ndarray]:
    """Per frame, in the frame of `base`'s pelvis and heading (+Z ahead, m and deg)."""
    w, ix = soma.world_positions(local, root), soma.rest()["index"]
    h = poses.heading(local[base], root[base])
    p = (w - np.array([root[base][0], 0.0, root[base][2]])) @ soma.rot_y(h)
    at = lambda n: p[:, ix[n]]
    trunk, hips, chest = at("Neck1") - at("Hips"), at("LeftLeg") - at("RightLeg"), at("LeftArm") - at("RightArm")
    yaw = lambda v: np.degrees(np.unwrap(np.arctan2(-v[:, 2], v[:, 0])))
    out = {"hands": (at("LeftHand") + at("RightHand")) / 2, "apart": np.linalg.norm(at("LeftHand") - at("RightHand"), axis=1),
           "pelvis": at("Hips"), "pitch": np.degrees(np.arctan2(trunk[:, 2], trunk[:, 1])), "twist": yaw(chest) - yaw(hips), "hip_yaw": yaw(hips),
           "ball_l": at("LeftToeBase"), "ball_r": at("RightToeBase")}
    for s in ("Left", "Right"):
        out["knee_" + s[0].lower()] = _angle(at(f"{s}Shin") - at(f"{s}Leg"), at(f"{s}Foot") - at(f"{s}Shin"))
    return out


def turns(hands: np.ndarray, fps: float) -> list[int]:
    """Frames where the hands turn round: the ends of their longest direction, MIN_STROKE_M apart."""
    x = cl._low_pass(hands, SIGMA)
    d = x - x.mean(0)
    v = np.linalg.svd(d, full_matrices=False)[2][0]
    s = d @ v
    out: list[int] = []
    for f in range(1, len(s) - 1):
        if (s[f] - s[f - 1]) * (s[f + 1] - s[f]) > 0:
            continue
        if out and (abs(s[f] - s[out[-1]]) < MIN_STROKE_M or f - out[-1] < MIN_GAP_S * fps):
            prev = s[out[-2]] if len(out) > 1 else s[0]
            if abs(s[f] - prev) > abs(s[out[-1]] - prev):
                out[-1] = f
            continue
        out.append(f)
    return out


def foot(local: np.ndarray, root: np.ndarray, base: int, f: int, side: str) -> list[float]:
    """`feet` entry [x, z, yaw, heel] of frame `f` in `base`'s frame."""
    h, eff = poses.heading(local[base], root[base]), f"foot_{side}"
    ball, rot, _ = poses.foot_state(local[f], root[f], eff)
    p = (ball - np.array([root[base][0], 0.0, root[base][2]])) @ soma.rot_y(h)
    toes = soma.rot_y(h).T @ rot @ np.array([0.0, 0.0, 1.0])
    heel = math.degrees(math.asin(float(np.clip(-toes[1], -1, 1))))
    return [round(float(p[0]), 3), round(float(p[2]), 3), round(math.degrees(math.atan2(toes[0], toes[2]))),
            round(heel) if heel > HEEL_FLAT_DEG else 0]


def pose_toml(name: str, rel: str, local: np.ndarray, root: np.ndarray, base: int, f: int, sig: dict) -> str:
    ft = {s: foot(local, root, base, f, s) for s in "lr"}
    hand = [round(float(v), 2) for v in sig["hands"][f]]
    return (f'[[pose]]\nid = "{name}"\nfrom = "clip:{rel}#{f}"\nplace = {{ base = {base}, x = 0.0, z = 0.0, yaw = 0 }}\n'
            f'feet = {{ l = {ft["l"]}, r = {ft["r"]} }}\n# the wrists\' middle is at {hand}, {sig["apart"][f]:.2f} m apart\n')


def cmd_strokes(args) -> int:
    files = [Path(f) for p in args.takes for f in (sorted(glob.glob(p, recursive=True)) or [p])]
    for path in files:
        local, root, _rest, fps = soma.read_soma_bvh(path)
        base = args.base if args.base is not None else 0
        sig = signals(local, root, base)
        fr = args.frames or turns(sig["hands"], fps)
        print(f"{path.stem}: {len(local)} frames, {len(fr)} turns; feet travel "
              f"{np.ptp(sig['ball_l'][:, [0, 2]], axis=0).max():.2f} / {np.ptp(sig['ball_r'][:, [0, 2]], axis=0).max():.2f} m, "
              f"trunk {sig['pitch'].min():.0f}..{sig['pitch'].max():.0f}, twist {sig['twist'].min():.0f}..{sig['twist'].max():.0f}, "
              f"knee {min(sig['knee_l'].min(), sig['knee_r'].min()):.0f}..{max(sig['knee_l'].max(), sig['knee_r'].max()):.0f} deg, "
              f"pelvis {sig['pelvis'][:, 1].min():.2f}..{sig['pelvis'][:, 1].max():.2f} m, hands apart {sig['apart'].min():.2f}..{sig['apart'].max():.2f} m")
        if args.brief:
            continue
        for f in fr:
            hx, hy, hz = sig["hands"][f]
            px, py, pz = sig["pelvis"][f]
            print(f"  #{f:3d}  hands {hx:+.2f} {hy:.2f} {hz:+.2f}  pelvis {px:+.2f} {py:.2f} {pz:+.2f}  trunk {sig['pitch'][f]:3.0f}  "
                  f"hips {sig['hip_yaw'][f]:+4.0f}  twist {sig['twist'][f]:+4.0f}  knees {sig['knee_l'][f]:3.0f} {sig['knee_r'][f]:3.0f}")
        if args.toml:
            rel = path.resolve().relative_to(Path(args.hub_root).resolve()).as_posix() if args.hub_root else path.as_posix()
            print("\n" + "\n".join(pose_toml(f"{args.toml}.{i + 1}", rel, local, root, base, f, sig) for i, f in enumerate(fr)))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("strokes", help="the turning points of the work in Kimodo takes, as key poses to paste (no GPU)")
    p.add_argument("takes", nargs="+", help=".bvh files or globs")
    p.add_argument("--base", type=int, help="the frame whose pelvis and heading are the origin (default 0)")
    p.add_argument("--frames", type=lambda s: [int(x) for x in s.split(",")], help="these frames instead of the turning points")
    p.add_argument("--toml", metavar="NAME", help="also print [[pose]] tables NAME.1, NAME.2, ...")
    p.add_argument("--hub-root", help="the `clip:` paths are relative to it")
    p.add_argument("--brief", action="store_true", help="one line per take")
    p.set_defaults(fn=cmd_strokes)
