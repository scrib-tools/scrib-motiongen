# SPDX-License-Identifier: GPL-3.0-or-later
"""`motiongen moves`: whole moves (enter, loop, exit) from `[[move]]` recipes, ready for Scrib (2026-12-07).

A move is generated as one MotionBricks chain over its key poses (enter, two laps of the loop, exit) and then finished.
The first clips made from key poses had three faults, each fixed here at its cause:

1. **Hands left the tool between the keys** (a rolling pin's hands wandered 29-41 cm apart): only the keys were on the
   grips. Here the tool has one rigid path through its key frames, and every hand that holds it at both ends of a segment
   is put on its grip in every frame (`tool_track`, `put_hands`).
2. **Loops stopped at their seam:** the chain started from a still pose and the clean-up eased both ends to rest. Here the
   loop is the chain's second lap (the body already moving), filtered and timed as a periodic signal, and the enter's last
   and the exit's first frames take the loop's own motion (`finish`).
3. **Feet slid to a new place:** here a foot whose ball is elsewhere at the next key lifts, travels and lands inside that
   segment; a foot that isn't stays on its ball, heel free (`foot_track`).

Clean-up of the body as in `clean.py`: low-pass, key poses put back exactly. Output per take: `<out>/<id>/<id>.<nn>.bvh`
(enter + loops + exit, to watch), `<out>/_parts/<id>/<id>.<part>.<nn>.bvh`, `<id>.<nn>.sources.ron` (the game's rows) and
`<out>/moves.json` (the checks that throw a broken take out; they never rank takes).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import clean as cl
from . import fit as fitmod
from . import objectuse, poses, soma
from .links import MB_FPS, load_links, plan_links
from .recipe import RecipeError

HIT_SPEED = 2.0  # a `hit` key is reached at this many times the segment's mean speed (a hammer does not brake)
STOP_M, STOP_DEG = 0.01, 4.0  # a ball that moves less than this between two keys is planted
LIFT_SHARE, LIFT_MIN, LIFT_MAX = 0.3, 0.035, 0.10  # step height over its length, m
SEAM_FRAMES = 10  # the enter's last and the exit's first frames that join the loop's own motion
PREVIEW_LAPS, LONG_LOOP_S = 3, 4.0  # a loop longer than this (several strokes) is shown twice
LEG_REACH = 0.995
ARM_REACH = 0.99  # share of a straight arm before the body goes along
# Checks: a take over one of these is broken (hand off its tool, sliding foot, pop, limb through the body, seam).
LIMITS = {"hand_off_cm": 1.0, "foot_slide_cm": 1.0, "joint_step_deg": 32.0, "body_cm": 5.0, "solid_cm": 5.0,
          "wrist_deg": 80.0, "seam_pose_cm": 0.5, "seam_speed_m_s": 0.15}


# ---------------------------------------------------------------- curves


def tangents(h: np.ndarray, d: np.ndarray, periodic: bool, first=None, last=None, stops=(), hits=()) -> tuple[np.ndarray, np.ndarray]:
    """Slopes before and after each of n+1 knots for n segments (lengths `h`, mean slopes `d` (n, dims)): monotone
    (Fritsch-Carlson), so a path that turns round at a key stops there and never overshoots. `first` / `last`: given end
    slopes (default rest); `stops`: knots at rest; `hits`: knots reached at speed."""
    n, dims = d.shape
    m = np.zeros((n + 1, dims))
    for k in range(0 if periodic else 1, n):
        a, b, ha, hb = d[k - 1], d[k], h[k - 1], h[k]
        same = a * b > 0
        m[k][same] = (3 * (ha + hb) / ((2 * hb + ha) / np.where(same, a, 1) + (hb + 2 * ha) / np.where(same, b, 1)))[same]
    if periodic:
        m[n] = m[0]
    if first is not None:
        m[0] = first
    if last is not None:
        m[n] = last
    for k in stops:
        m[k] = 0.0
    before, after = m.copy(), m.copy()
    for k in hits:
        before[k], after[k] = HIT_SPEED * d[k - 1], 0.0
        if periodic and k == n:
            after[0] = 0.0
    return before, after


def hermite(t: float, h: float, x0, x1, m0, m1):
    """Cubic from x0 to x1 over `h`, slopes m0 and m1, at t in 0-1."""
    t2, t3 = t * t, t * t * t
    return (2 * t3 - 3 * t2 + 1) * x0 + (t3 - 2 * t2 + t) * h * m0 + (3 * t2 - 2 * t3) * x1 + (t3 - t2) * h * m1


_log = cl._rotvec


# ---------------------------------------------------------------- a part (enter, loop, exit or act)


class Part:
    """One output clip: its keys, their output frames and, per key, the tools and the feet."""

    def __init__(self, name: str, keys: list, raw: list[tuple[int, int]], book, pace: float, periodic: bool = False):
        self.name, self.keys, self.raw, self.periodic = name, keys, raw, periodic
        self.built = [book.build(k.ref.pose) for k in keys]
        self.holds = [book.holds(k.ref.pose) for k in keys]
        shared = {0, len(keys) - 1} if periodic else {len(keys) - 1} if name == "enter" else {0} if name == "exit" else set()
        at, self.out = 0, []  # first and last output frame of each key; a key shared by two parts is never held
        for i, (k, (a, _b)) in enumerate(zip(keys, raw)):
            if i:
                play = k.extra.get("play_s")
                at += max(round((play * MB_FPS if play else a - raw[i - 1][1]) / pace), 3)
            self.out.append((at, at + (0 if i in shared else k.hold)))
            at = self.out[-1][1]
        self.n = at + 1

    def stops(self) -> list[int]:
        return [i for i, (a, b) in enumerate(self.out) if b > a]

    def hits(self) -> list[int]:
        return [i for i, k in enumerate(self.keys) if k.extra.get("hit") and i > 0]

    def h(self) -> np.ndarray:
        return np.array([b[0] - a[1] for a, b in zip(self.out, self.out[1:])], float)

    def playhead(self, ends=(None, None)):
        """Source frames per output frame before and after each key."""
        d = np.array([[(b[0] - a[1]) / hh] for a, b, hh in zip(self.raw, self.raw[1:], self.h())])
        return tangents(self.h(), d, self.periodic, *ends, stops=self.stops(), hits=self.hits())


def body(part: Part, q: np.ndarray, root: np.ndarray, ends=(None, None)) -> tuple[np.ndarray, np.ndarray]:
    """The filtered chain sampled on the part's own timing, with the key poses exact. `ends`: the playhead's speed at the
    part's ends (None = rest)."""
    h = part.h()
    before, after = part.playhead(ends)
    out, at = np.empty((part.n, 77, 3, 3)), np.empty((part.n, 3))
    key_l, key_r = [b.local for b in part.built], [b.root for b in part.built]

    def sample(x: float):
        i = int(min(max(math.floor(x), 0), len(q) - 2))
        w = x - i
        v = q[i] * (1 - w) + q[i + 1] * w
        return soma.quat_to_mat(v / np.linalg.norm(v, axis=-1, keepdims=True)), root[i] * (1 - w) + root[i + 1] * w

    def miss(i: int, x: float):
        lo, r = sample(x)
        return _log(np.swapaxes(lo, -1, -2) @ key_l[i]), key_r[i] - r

    for k in range(len(h)):
        (f0, f1), (x0, x1) = (part.out[k][1], part.out[k + 1][0]), (part.raw[k][1], part.raw[k + 1][0])
        ml, mr = miss(k, x0), miss(k + 1, x1)
        for f in range(f0, f1 + 1):
            t = (f - f0) / (f1 - f0)
            lo, r = sample(float(np.clip(hermite(t, h[k], x0, x1, after[k][0], before[k + 1][0]), x0, x1)))
            w = cl.min_jerk(t)
            out[f] = lo @ cl._exp(ml[0] * (1 - w) + mr[0] * w)
            at[f] = r + ml[1] * (1 - w) + mr[1] * w
    for i, (a, b) in enumerate(part.out):
        out[a : b + 1], at[a : b + 1] = key_l[i], key_r[i]
    return out, at


# ---------------------------------------------------------------- tools and hands


def _frames(part: Part, prop: str) -> list:
    """The prop's frame at each key (None where no hand holds it)."""
    return [next((h.frame for h in hs.values() if h.prop == prop), None) for hs in part.holds]


def tool_slopes(part: Part, prop: str, first=None, last=None):
    """Velocities (position, rotation vector) of the prop before and after each key, per run of keys that hold it."""
    fr, h, n = _frames(part, prop), part.h(), len(part.keys) - 1
    before, after = np.zeros((n + 1, 6)), np.zeros((n + 1, 6))
    k = 0
    while k <= n:
        if fr[k] is None:
            k += 1
            continue
        e = k
        while e < n and fr[e + 1] is not None:
            e += 1
        if e > k:
            d = np.array([np.concatenate([(fr[i + 1].t - fr[i].t), _log((fr[i].r.T @ fr[i + 1].r)[None])[0]]) / h[i]
                          for i in range(k, e)])
            b, a = tangents(h[k:e], d, part.periodic and k == 0 and e == n, first if k == 0 else None, last if e == n else None,
                            [i - k for i in part.stops() if k <= i <= e], [i - k for i in part.hits() if k < i <= e])
            before[k : e + 1], after[k : e + 1] = b, a
        k = e + 1
    return before, after


def tool_track(part: Part, prop: str, slopes) -> list:
    """The prop's frame in every output frame (None while nothing holds it)."""
    fr, h, (before, after) = _frames(part, prop), part.h(), slopes
    out: list = [None] * part.n
    for k in range(len(h)):
        if fr[k] is None or fr[k + 1] is None:
            continue
        f0, f1 = part.out[k][1], part.out[k + 1][0]
        turn = _log((fr[k].r.T @ fr[k + 1].r)[None])[0]
        arc = np.array(part.keys[k + 1].extra.get("arc", (0.0, 0.0, 0.0)))
        *shake, hz = part.keys[k + 1].extra.get("shake", (0.0, 0.0, 0.0, 0.0))
        for f in range(f0, f1 + 1):
            t = (f - f0) / (f1 - f0)
            s = float(hermite(t, h[k], 0.0, 1.0, 0.0, HIT_SPEED / h[k] if k + 1 in part.hits() else 0.0))
            p = hermite(t, h[k], fr[k].t, fr[k + 1].t, after[k][:3], before[k + 1][:3]) + arc * 16 * s * s * (1 - s) ** 2
            fade = float(cl.min_jerk(min(t, 1 - t) / 0.2))  # the small strokes start and end at rest
            p = p + np.array(shake) * math.sin(2 * math.pi * hz * (f - f0) / MB_FPS) * fade
            v = hermite(t, h[k], np.zeros(3), turn, after[k][3:], before[k + 1][3:])
            out[f] = objectuse.Frame(p, fr[k].r @ cl._exp(v))
    for i, (a, b) in enumerate(part.out):
        if fr[i] is not None:
            out[a : b + 1] = [fr[i]] * (b + 1 - a)
    return out


def held(part: Part, eff: str) -> list:
    """Per output frame: the hand's `Hold`, at its keys and where the keys on both sides have it on the same grip."""
    out: list = [None] * part.n
    for i, (a, b) in enumerate(part.out):
        x, y = part.holds[i].get(eff), part.holds[i + 1].get(eff) if i + 1 < len(part.keys) else None
        if x:
            end = part.out[i + 1][0] if y and (x.prop, x.use, x.grip) == (y.prop, y.use, y.grip) else b
            out[a : end + 1] = [x] * (end + 1 - a)
    return out


def _between_keys(part: Part, x: np.ndarray) -> np.ndarray:
    """A body shift (frames,) made smooth, never smaller than asked for, and 0 at the keys."""
    wide = np.array([x[max(0, f - 4) : f + 5].max() for f in range(part.n)])
    keys = [f for a, b in part.out for f in range(a, b + 1)]
    return np.maximum(cl._low_pass(wide, 2.0), x) * np.array([min(1.0, min(abs(f - k) for k in keys) / 5) for f in range(part.n)])


def lean_after(part: Part, local: np.ndarray, root: np.ndarray, tracks: dict) -> tuple[np.ndarray, float]:
    """Between keys the tool may run ahead of the trunk: where an arm would not reach its grip, the body goes along (level).
    -> root, the largest shift (cm)."""
    if not any(part.holds):
        return root, 0.0
    ou, off, w = objectuse.from_env(), soma.bone_offsets("tpose"), soma.world_positions(local, root)
    far, way = np.zeros(part.n), np.zeros((part.n, 3))
    for eff in ("hand_l", "hand_r"):
        arm, fore, hand = (poses._ix(n) for n in poses.IK_CHAINS[eff])
        reach = (np.linalg.norm(off[fore]) + np.linalg.norm(off[hand])) * ARM_REACH
        for f, hold in enumerate(held(part, eff)):
            if hold is None:
                continue
            d = ou.grip_on(hold.use, hold.grip, hold.side, hold.lo, hold.hi, tracks[hold.prop][f])[0] - w[f, arm]
            flat = math.hypot(d[0], d[2])
            need = flat - math.sqrt(max(reach * reach - d[1] * d[1], 0.0))
            if need > far[f]:
                far[f], way[f] = need, np.array([d[0], 0.0, d[2]]) / flat
    if far.max() < 1e-4:
        return root, 0.0
    way = cl._low_pass(way, 2.0)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    shift = _between_keys(part, far)
    return root + way * shift[:, None], float(shift.max()) * 100


def put_hands(part: Part, local: np.ndarray, root: np.ndarray, tracks: dict) -> tuple[np.ndarray, dict]:
    """Every hand on its grip of the moving prop, position and rotation."""
    ou = objectuse.from_env() if any(part.holds) else None
    worst = {"hand_off_cm": 0.0, "wrist_deg": 0.0}
    local = local.copy()
    for eff in ("hand_l", "hand_r"):
        chain, end = poses.IK_CHAINS[eff], poses._ix(poses.IK_CHAINS[eff][2])
        for f, hold in enumerate(held(part, eff)):
            if hold is None:
                continue
            target, palm = ou.grip_on(hold.use, hold.grip, hold.side, hold.lo, hold.hi, tracks[hold.prop][f])
            lo, _ = poses.two_bone_ik(local[f], root[f], chain, target, np.array(poses.STRAIGHT_HINT["hand"]))
            local[f], bend = poses.turn_hand(lo, root[f], eff, palm, 0.0)
            off = float(np.linalg.norm(poses.positions(local[f], root[f])[end] - target)) * 100
            worst = {"hand_off_cm": max(worst["hand_off_cm"], off), "wrist_deg": max(worst["wrist_deg"], bend)}
    return local, worst


# ---------------------------------------------------------------- feet


def foot_track(part: Part, eff: str) -> tuple[list, list]:
    """The foot's state (ball, rotation, toe) in every output frame, and per frame whether it is planted."""
    states = {e: [poses.foot_state(b.local, b.root, e) for b in part.built] for e in poses.FOOT_JOINTS}
    moves = {e: [float(np.linalg.norm(a[0] - b[0])) for a, b in zip(s, s[1:])] for e, s in states.items()}
    st, other = states[eff], "foot_r" if eff == "foot_l" else "foot_l"
    out, planted = [None] * part.n, [True] * part.n
    for k in range(len(part.keys) - 1):
        f0, f1 = part.out[k][1], part.out[k + 1][0]
        (p0, r0, t0), (p1, r1, t1) = st[k], st[k + 1]
        rel = r0.T @ r1
        turn, toe = _log(rel[None])[0], _log((t0.T @ t1)[None])[0]
        dist, pivot = moves[eff][k], math.degrees(abs(math.atan2(rel[0, 2], rel[2, 2])))
        step, lo, hi = dist > STOP_M or pivot > STOP_DEG, 0.0, 1.0
        if step:
            order = part.keys[k + 1].extra.get("step", "lr" if moves["foot_l"][k] >= moves["foot_r"][k] else "rl")
            alone = moves[other][k] <= STOP_M or order == "both"
            lo, hi = (0.15, 0.85) if alone else (0.06, 0.52) if order[0] == eff[-1] else (0.48, 0.94)
        lift = float(np.clip(LIFT_SHARE * dist, LIFT_MIN, LIFT_MAX))
        for f in range(f0, f1 + 1):
            t = min(max(((f - f0) / (f1 - f0) - lo) / (hi - lo), 0.0), 1.0)
            w = float(cl.min_jerk(t))
            p = p0 + (p1 - p0) * w
            if step:
                p = p + np.array([0.0, lift * 16 * t * t * (1 - t) ** 2, 0.0])
                planted[f] = planted[f] and t in (0.0, 1.0)
            out[f] = (p, r0 @ cl._exp(turn * w), t0 @ cl._exp(toe * w))
    for i, (a, b) in enumerate(part.out):
        out[a : b + 1] = [st[i]] * (b + 1 - a)
    return out, planted


def put_feet(part: Part, local: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Both feet on their tracks; the pelvis gives way (down) where a leg would not reach."""
    tracks = {e: foot_track(part, e) for e in poses.FOOT_JOINTS}
    w = soma.world_positions(local, root)
    off = soma.bone_offsets("tpose")
    drop = np.zeros(part.n)
    for eff, (st, _) in tracks.items():
        hip, shin, ankle = (poses._ix(n) for n in poses.IK_CHAINS[eff])
        leg = (np.linalg.norm(off[shin]) + np.linalg.norm(off[ankle])) * LEG_REACH
        for f, (ball, rot, _) in enumerate(st):
            a = ball - rot @ off[poses._ix(poses.FOOT_JOINTS[eff][1])]
            flat = math.hypot(*(w[f, hip] - a)[[0, 2]])
            drop[f] = max(drop[f], w[f, hip, 1] - a[1] - math.sqrt(max(leg * leg - flat * flat, 0.0)))
    if drop.max() > 1e-4:
        root = root - np.stack([np.zeros(part.n), _between_keys(part, drop), np.zeros(part.n)], 1)
    local, slide, lift = local.copy(), 0.0, 0.0
    for eff, (st, planted) in tracks.items():
        toe = poses._ix(poses.FOOT_JOINTS[eff][1])
        for f in range(part.n):
            local[f], _ = poses.put_foot(local[f], root[f], eff, st[f])
        p = soma.world_positions(local, root)[:, toe]
        home = p[0]
        for f in range(1, part.n):
            if planted[f]:  # how far a planted ball gets from where it was put down
                home = home if planted[f - 1] else p[f]
                slide = max(slide, float(np.linalg.norm((p[f] - home)[[0, 2]])) * 100)
            else:
                lift = max(lift, float(p[f, 1] - poses.BALL_HEIGHT) * 100)
    return local, root, {"foot_slide_cm": slide, "step_lift_cm": lift}


# ---------------------------------------------------------------- finish a chain


def cut(job) -> list[tuple[str, int, int, bool]]:
    """(part, first key, last key, periodic) of a move job's unrolled keys."""
    e, n = job.move["enter"], job.move["loop"]
    if not n:
        return [("act", 0, len(job.keys) - 1, False)]
    return [("enter", 0, e, False), ("loop", e + n, e + 2 * n, True), ("exit", e + 2 * n, len(job.keys) - 1, False)]


def finish(job, local: np.ndarray, root: np.ndarray, frames: list[tuple[int, int]], book, cut_hz: float) -> dict[str, dict]:
    """part name -> {local, root, part, checks}. `frames`: first and last raw frame of every key."""
    sigma = 0.1325 / cut_hz * MB_FPS
    quats = soma.mat_to_quat(local)
    for i in range(1, len(quats)):
        quats[i] *= np.where((quats[i] * quats[i - 1]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    fq, fr = cl._low_pass(quats, sigma), cl._low_pass(root, sigma)
    parts = {name: Part(name, job.keys[a : b + 1], frames[a : b + 1], book, job.move["pace"], per) for name, a, b, per in cut(job)}
    seam, done = None, {}
    for name in ["loop", "enter", "exit"] if "loop" in parts else ["act"]:
        part = parts[name]
        props = sorted({h.prop for hs in part.holds for h in hs.values()})
        if part.periodic:
            a, b = part.raw[0][1], part.raw[-1][0]
            idx = np.arange(a - cl.HALF, b + cl.HALF + 1)
            lap = (idx - a) // (b - a)
            sign = np.where((quats[b] * quats[a]).sum(-1, keepdims=True) < 0, -1.0, 1.0)  # a lap may end on -q
            src = quats[a + (idx - a) % (b - a)] * np.where((lap % 2 != 0)[:, None, None], sign[None], 1.0)
            wq, wr = fq.copy(), fr.copy()
            wq[a : b + 1] = cl._low_pass(src, sigma)[cl.HALF : -cl.HALF]
            wr[a : b + 1] = cl._low_pass(root[a + (idx - a) % (b - a)], sigma)[cl.HALF : -cl.HALF]
            lo, ro = body(part, wq, wr)
            slopes = {p: tool_slopes(part, p) for p in props}
            seam = (lo, ro, slopes, part.playhead())
        else:
            ends = (None, None)
            if seam:
                before, after = seam[3]
                ends = (None, before[-1]) if name == "enter" else (after[0], None)
            lo, ro = body(part, fq, fr, ends)
            slopes = {}
            for p in props:
                s = seam[2].get(p) if seam else None
                slopes[p] = tool_slopes(part, p, s[1][0] if s and name == "exit" else None, s[0][-1] if s and name == "enter" else None)
            if seam:  # the frames next to the loop become the loop's
                ll, lr = seam[:2]
                n = min(SEAM_FRAMES, part.n - 1, len(ll) - 1)
                for i in range(n):
                    w = float(cl.min_jerk(1 - i / n))
                    f, g = (part.n - 1 - i, len(ll) - 1 - i) if name == "enter" else (i, i)
                    lo[f] = lo[f] @ cl._exp(_log(np.swapaxes(lo[f], -1, -2) @ ll[g]) * w)
                    ro[f] = ro[f] * (1 - w) + lr[g] * w
        tracks = {p: tool_track(part, p, slopes[p]) for p in props}
        ro, lean = lean_after(part, lo, ro, tracks)
        lo, ro, feet = put_feet(part, lo, ro)
        lo, hands = put_hands(part, lo, ro, tracks)
        done[name] = {"local": lo, "root": ro, "part": part, "tracks": tracks, "checks": {**feet, **hands, "lean_cm": lean}}
    return {name: done[name] for name in parts}


# ---------------------------------------------------------------- checks


def _seg_dist(a0, a1, b0, b1) -> float:
    """Distance between two segments (sampled: 7 x 7 points, enough for limbs)."""
    t = np.linspace(0, 1, 7)[:, None]
    return float(np.linalg.norm((a0 + (a1 - a0) * t)[:, None] - (b0 + (b1 - b0) * t)[None], axis=-1).min())


def _strikes(part: Part) -> set[int]:
    """The frames around a `hit`, fast on purpose."""
    return {f for k in part.hits() for f in range(part.out[k][0] - 4, part.out[k][0] + 3)}


def measure_part(d: dict, solids) -> tuple[dict, dict]:
    """The checks that need no look: limbs through the body or the furniture, joints that jump; and where the worst is."""
    ix, names = soma.rest()["index"], [poses._ix(n) for n in poses.BODY]
    local, root, part = d["local"], d["root"], d["part"]
    w = soma.world_positions(local, root)
    hit = _strikes(part)
    step = np.array([soma.angle_deg(a[names], b[names]) for a, b in zip(local, local[1:])])
    step[[f for f in range(len(step)) if f in hit]] = 0.0
    worst, where = {"joint_step_deg": float(step.max()), "body_cm": 0.0, "solid_cm": 0.0}, {}
    f, j = np.unravel_index(int(step.argmax()), step.shape)
    where["joint_step_deg"] = f"{poses.BODY[j]} @{f}"
    trunk = [("Spine1", "Chest", 0.11), ("Chest", "Neck1", 0.10), ("Head", "HeadEnd", 0.09), ("LeftLeg", "LeftShin", 0.06),
             ("RightLeg", "RightShin", 0.06)]
    bd = fitmod.default_body()
    for f in range(0, part.n, 2):
        for side in ("Left", "Right"):
            a, b = w[f, ix[f"{side}ForeArm"]], w[f, ix[f"{side}HandMiddle1"]]
            for i, j, r in trunk:
                pen = (r + 0.035 - _seg_dist(a + (b - a) * 0.25, b, w[f, ix[i]], w[f, ix[j]])) * 100
                if pen > worst["body_cm"]:
                    worst["body_cm"], where["body_cm"] = pen, f"{side} arm in {i} @{f}"
        pts, rad, cap = fitmod.samples(w[f], soma.globals_from_locals(local[f][None])[0], bd)
        for box in solids:
            pen = (np.minimum(rad, 0.02) - fitmod.sd_box(pts, np.array(box[0]), np.array(box[1]))) * 100
            k = int(np.argmax(pen))
            if pen[k] > worst["solid_cm"]:
                worst["solid_cm"], where["solid_cm"] = float(pen[k]), f"{bd.caps[cap[k]][3]} @{f}"
    gap = np.linalg.norm(w[:, ix["LeftHand"]] - w[:, ix["RightHand"]], axis=1) * 100
    both = [f for f, (l, r) in enumerate(zip(held(part, "hand_l"), held(part, "hand_r"))) if l and r and l.prop == r.prop]
    if both:
        worst["hands_apart_cm"] = [round(float(gap[both].min()), 2), round(float(gap[both].max()), 2)]
    return worst, where


def seam_checks(done: dict) -> dict:
    """The loop's end against its start, and the enter's end / exit's start against the loop: pose (cm) and speed (m/s,
    beyond the loop's own largest frame-to-frame change, which any two neighbouring frames may have)."""
    w = {k: soma.world_positions(d["local"], d["root"])[:, [poses._ix(n) for n in poses.BODY]] for k, d in done.items()}
    lp, far = w["loop"], lambda a, b: float(np.linalg.norm(a - b, axis=-1).max())
    start, end = (lp[1] - lp[0]) * MB_FPS, (lp[-1] - lp[-2]) * MB_FPS
    into, out = (w["enter"][-1] - w["enter"][-2]) * MB_FPS, (w["exit"][1] - w["exit"][0]) * MB_FPS
    change, hits = np.linalg.norm(np.diff(lp, 2, axis=0), axis=-1).max(-1), _strikes(done["loop"]["part"])
    usual = float(max(c for f, c in enumerate(change) if f + 1 not in hits)) * MB_FPS  # an impact would excuse any seam
    hit = done["loop"]["part"].keys[-1].extra.get("hit")
    hand = poses.BODY.index("RightHand")
    return {"seam_pose_cm": max(far(lp[0], lp[-1]), far(w["enter"][-1], lp[0]), far(w["exit"][0], lp[0])) * 100,
            "seam_speed_m_s": 0.0 if hit else max(0.0, max(far(start, end), far(into, start), far(end, out)) - usual),
            "seam_change_m_s": far(start, end), "usual_change_m_s": usual,
            "seam_hand_m_s": [round(float(np.linalg.norm(x[hand])), 2) for x in (end, start)]}


def verdict(checks: dict) -> list[str]:
    return [f"{k} {checks[k]:.1f} > {v:g} ({checks.get(k + '_at', '')})" for k, v in LIMITS.items() if checks.get(k, 0.0) > v]


# ---------------------------------------------------------------- the game's rows


def _events(key) -> list[str]:
    ev = key.extra.get("event", [])
    return [ev] if isinstance(ev, str) else ev


def in_hand(job) -> dict[str, bool]:
    """part -> whether the tool is in the hand when it starts, from the keys' `attach` and `release`. A loop must end as it
    started: the next lap begins there."""
    out, now = {}, False
    for name, a, b, periodic in cut(job):
        out[name] = now
        for k in job.keys[a if name in ("enter", "act") else a + 1 : b + 1]:
            for e in _events(k):
                now = {"attach": True, "release": False}.get(e, now)
        if periodic and now != out[name]:
            raise RecipeError(f"{job.id}: the loop starts with the tool {'in hand' if out[name] else 'down'} and ends the other way: "
                              "`attach` belongs in `enter` and `release` in `exit`, or both in `loop`")
    if now:
        raise RecipeError(f"{job.id}: the tool is still in the hand at the end: no key has the event `release`")
    return out


def marks(part: Part, attached: bool) -> list[tuple[float, str]]:
    """(seconds, name): `attach` at 0 when the part starts with the tool in hand, then every key's `event` (the middle of a
    held key). A key shared by two parts marks the one it ends."""
    out = [(0.0, "attach")] if attached else []
    for i, (k, (a, b)) in enumerate(zip(part.keys, part.out)):
        if i or part.name in ("enter", "act"):
            out += [(round((a + b) / 2 / MB_FPS, 3), e) for e in _events(k)]
    return out


def ron_rows(rows: list[dict]) -> str:
    """`sources.ron` text: the generated source's `files` lines, then the slot lines."""
    files = [f'        (name: "{r["file"]}", sha256: "{r["sha256"]}"),' for r in rows]
    slots = []
    for r in rows:
        ev = ", ".join(f'(time: {float(t)!r}, end: None, name: "{n}", payload: "")' for t, n in r["marks"])
        slots.append(f'    "{r["slot"]}": (graph: "humanoid", candidates: [(source: "generated", file: Some("{r["file"]}"), '
                     f'clip: "{r["clip"]}")]' + (", in_place: true" if r["in_place"] else "") + (", looping: Whole" if r["loop"] else "")
                     + (f", events: [{ev}]" if ev else "") + ", fallback: Drop),")
    return ("// Written by `motiongen moves`: the rows of this take for Scrib's animation/sources.ron.\n// files of the `generated` source:\n"
            + "\n".join(files) + "\n// slots:\n" + "\n".join(slots) + "\n")


# ---------------------------------------------------------------- command


def _write(path: Path, local, root, prov: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    soma.write_bvh(path, local, root, MB_FPS)
    path.with_suffix(".prov.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")


def finish_take(job, raw_dir: Path, out: Path, pack_root: Path, book, cut_hz: float) -> dict:
    """One raw chain -> its clips, rows and checks."""
    bvh, prov_path = job.outputs(raw_dir)
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    local, root, _rest, _fps = soma.read_soma_bvh(bvh)
    frames = [(0 if i == 0 else k["frame"], k["frame"] + (0 if i == 0 else k["hold"])) for i, k in enumerate(prov["keys"])]
    done = finish(job, local, root, frames, book, cut_hz)
    checks: dict = {}
    for name, d in done.items():
        m, where = measure_part(d, job.solids)
        if "hands_apart_cm" in m:
            v, old = m.pop("hands_apart_cm"), checks.get("hands_apart_cm")
            checks["hands_apart_cm"] = v if old is None else [min(v[0], old[0]), max(v[1], old[1])]
        for k, v in {**d["checks"], **m}.items():
            if v > checks.get(k, -1.0):
                checks[k] = v
                if where.get(k):
                    checks[k + "_at"] = f"{name} {where[k]}"
    if "loop" in done:
        checks.update(seam_checks(done))
    rows, seconds, attached = [], {}, in_hand(job)
    base = {k: prov[k] for k in ("tool", "tool_version", "model", "motionbricks_git", "date", "recipe") if k in prov}
    for name, d in done.items():
        part = d["part"]
        stem = job.stem() if name == "act" else f"{job.id}.{name}.{job.take:02d}"
        path = (out / job.id if name == "act" else out / "_parts" / job.id) / f"{stem}.bvh"
        keys = [{"name": k.name, "pose": k.ref.label(), "s": [round(a / MB_FPS, 3), round(b / MB_FPS, 3)]}
                for k, (a, b) in zip(part.keys, part.out)]
        mk = marks(part, attached[name])
        _write(path, d["local"], d["root"], {**base, "id": stem, "kind": "move", "move": job.id, "part": name, "keys": keys, "marks": mk,
                                             "pace": job.move["pace"], "cut_hz": cut_hz})
        rows.append({"slot": job.id if name == "act" else f"{job.id}.{name}", "file": path.relative_to(pack_root).as_posix(),
                     "clip": stem, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "marks": mk, "loop": part.periodic,
                     "in_place": job.move["in_place"]})
        seconds[name] = round((part.n - 1) / MB_FPS, 2)
    if "loop" in done:
        laps = PREVIEW_LAPS if seconds["loop"] < LONG_LOOP_S else 2
        chain = ["enter"] + ["loop"] * laps + ["exit"]
        cat = lambda f: np.concatenate([done[n][f][0 if i == 0 else 1 :] for i, n in enumerate(chain)])
        _write(out / job.id / f"{job.stem()}.bvh", cat("local"), cat("root"),
               {**base, "id": job.stem(), "kind": "move", "move": job.id, "part": f"enter + {laps} loops + exit", "seconds": seconds})
    (out / job.id / f"{job.stem()}.sources.ron").write_text(ron_rows(rows), encoding="utf-8")
    return {"take": job.stem(), "broken": verdict(checks), "seconds": seconds,
            "checks": {k: round(v, 3) if isinstance(v, float) else v for k, v in checks.items()}}


def cmd_moves(args) -> int:
    out, hub_root = Path(args.out), Path(args.hub_root)
    if not os.environ.get(objectuse.ENV):
        os.environ[objectuse.ENV] = str(hub_root.parent / "object-use.toml")  # where Scrib's export lives
    jobs = [j for j in plan_links(load_links([Path(p) for p in args.recipes]), hub_root, args.only) if j.kind == "move"]
    for j in jobs:
        in_hand(j)  # a wrong recipe stops here, before the GPU
    book, raw_dir, t0 = poses.PoseBook(hub_root), out / "_raw", time.perf_counter()
    todo = [] if args.finish_only else [j for j in jobs if args.force or not j.done(raw_dir)]
    if todo:
        from .link_worker import DEFAULT_MB_ROOT, MotionBricksWorker, Sources, run_pose_piece
        worker = MotionBricksWorker("fp16", Path(os.environ.get("MOTIONGEN_MOTIONBRICKS") or DEFAULT_MB_ROOT) / ".trt-cache")
        try:
            for j in todo:
                run_pose_piece(j, worker, Sources(hub_root, book), raw_dir)
        finally:
            worker.close()
    t1 = time.perf_counter()
    log = out / "moves.json"
    table = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
    for j in jobs:
        r = table[j.stem()] = finish_take(j, raw_dir, out, hub_root, book, args.cut_hz)
        show = {k: v for k, v in r["checks"].items() if not k.endswith("_at")}
        print(f"{'BROKEN' if r['broken'] else 'ok'} {j.stem()} {r['seconds']} "
              + " ".join(f"{k}={v if isinstance(v, list) else round(v, 1)}" for k, v in show.items()), flush=True)
        for b in r["broken"]:
            print("   ", b)
    log.write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"[motiongen moves] {len(jobs)} takes: {len(todo)} generated in {t1 - t0:.1f} s, finished in {time.perf_counter() - t1:.1f} s -> {out}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("moves", help="whole moves (enter, loop, exit) from [[move]] recipes: generate, finish, check, write the game's rows")
    p.add_argument("recipes", nargs="+")
    p.add_argument("--out", required=True, help="a folder under --hub-root (the game's rows name files relative to it)")
    p.add_argument("--hub-root", required=True, help="Scrib's animation packs/generated (pose sources; the rows' paths)")
    p.add_argument("--only", action="append", help="move id glob (repeatable)")
    p.add_argument("--force", action="store_true", help="generate again (after a pose or token change)")
    p.add_argument("--finish-only", action="store_true", help="no GPU: finish the raw takes again (timing, tool path, steps)")
    p.add_argument("--cut-hz", type=float, default=2.6, help="low-pass -3 dB point, as `clean`")
    p.set_defaults(fn=cmd_moves)
