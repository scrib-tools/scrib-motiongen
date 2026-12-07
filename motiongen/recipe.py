# SPDX-License-Identifier: GPL-3.0-or-later
"""Recipe TOML parsing and job planning. Pure Python (no torch), so `plan` and `selftest` need no GPU.

Recipe format: https://github.com/scrib-tools/Scrib/blob/main/bevyrrowind/docs/specs/motion-generation.md, "Recipes (MG1)". All heights are meters,
Kimodo canonical space: Y up, the character starts at XZ (0, 0) facing +Z, left hand on +X.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hubs import Hub, HubError, default_hubs

KIMODO_FPS = 30  # Kimodo-SOMA-RP-v1.2 config (`fps: 30`); checked against the model at run time.
MAX_DURATION_S = 10.0  # Kimodo limit per prompt (docs/source/key_concepts/limitations.md).
MAX_KEYFRAMES = 19  # Kimodo: fewer than 20 constrained frames per constraint type.
DEFAULT_KEY_SPACING_S = 0.5

ACTIVITY_KEYS = {"id", "point", "props", "phases", "variants", "duration", "prompt", "constraints", "notes", "seed", "cfg_weight"}
PHASE_CONSTRAINT_KEYS = {"pelvis_height", "root", "hand_l", "hand_r", "start_pose", "end_pose", "pose_frames", "keys", "pose_keys", "prop"}
HEIGHT_TABLE_KEYS = {"height", "at"}
HAND_KEYS = {"height", "forward", "side", "at", "grip", "slide"}
# `prop = { use, furniture, stand = [x, z], yaw, params, lift }` (Scrib OU4): the object use whose grips place `grip` hand keys.
PROP_KEYS = {"use", "furniture", "stand", "yaw", "params", "lift"}
ID_RE = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)*$")
PHASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
BAND_REF_RE = re.compile(r"^band\.([a-z_]+)\s*(?:([+-])\s*([0-9]*\.?[0-9]+))?$")
# `root = "profile:..."` fields: seconds for the segments, m/s for speed, degrees for turn, seconds
# between heading keys for face. Every field but `speed`
# defaults to 0; `steady` is not a field, it fills whatever the phase duration leaves.
PROFILE_KEYS = ("hold", "ramp", "speed", "decel", "rest", "turn", "face")
PROFILE_SUBSTEPS = 8  # integration substeps per frame for a turning profile (numerics, not a tunable)


class RecipeError(ValueError):
    """A recipe or bands file is invalid; the message names the file and the key."""


# ---------------------------------------------------------------- bands


@dataclass(frozen=True)
class Band:
    kind: str
    id: str
    height: float | None  # meters in the game's space; None for kinds without a height


@dataclass
class Bands:
    points: dict[str, list[Band]]
    reference_height_m: float | None  # actor height the bands were measured for; None = no scaling
    placeholder: bool
    source: str

    def bands_for(self, kind: str) -> list[Band]:
        if kind in self.points:
            return self.points[kind]
        return [Band(kind, "any", None)]  # a point kind without measured heights (wall, door...)


def load_bands(path: Path) -> Bands:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise RecipeError(f"{path}: cannot read bands: {e}") from e
    unknown = set(data) - {"placeholder", "note", "reference_height_m", "points"}
    if unknown:
        raise RecipeError(f"{path}: unknown top-level keys {sorted(unknown)}")
    points: dict[str, list[Band]] = {}
    for kind, rows in (data.get("points") or {}).items():
        if not isinstance(rows, list) or not rows:
            raise RecipeError(f"{path}: points.{kind} must be a non-empty list")
        bands = []
        for row in rows:
            if set(row) - {"id", "height", "refs"}:
                raise RecipeError(f"{path}: points.{kind}: unknown keys {sorted(set(row) - {'id', 'height', 'refs'})}")
            bands.append(Band(kind, str(row["id"]), float(row["height"])))
        points[kind] = bands
    ref = data.get("reference_height_m")
    return Bands(points, float(ref) if ref else None, bool(data.get("placeholder", False)), str(path))


# ---------------------------------------------------------------- recipes


@dataclass
class HeightSpec:
    value: float | str  # meters or "band.<kind>[+-offset]"
    at: Any  # "all" | "start" | "end" | list of seconds


@dataclass
class HandSpec:
    height: float | str
    forward: float
    side: float
    at: Any
    # Scrib OU4: `grip = "<grip name>"` (default: `left` / `right` by the hand) of the phase's `prop` use: the wrist
    # goes where the game's grip puts the hand bone (objectuse.py), `slide` (0-1) along the use's prop slide;
    # height / forward / side are then unused.
    grip: str | None = None
    slide: float = 0.0


@dataclass
class PhaseConstraints:
    pelvis_height: list[HeightSpec] | None = None  # one or more keyframe groups, each with its own height
    # "fixed" | "fixed_xz" | "turn:<deg>" (in place, heading keyed at the end, + = left) |
    # "path:x,z;x,z" | "path:x,z@t;x,z@t" (t in seconds) |
    # "profile:hold=0.5,ramp=1.5,speed=1.6,decel=0.9,rest=0.8,turn=90": a dense root path, one key per frame, from a
    # speed profile over the phase: hold (still) -> ramp (smoothstep 0 -> speed) -> steady (fills the rest of the
    # duration) -> decel (smoothstep speed -> 0) -> rest (still). Segments in seconds (default 0), speed in m/s
    # (required, > 0), along +Z; turn (degrees, + = left, default 0, needs ramp > 0) swings the travel direction over
    # the ramp (smoothstep) and keys the root heading at the last frame. Distance = integral of the speed.
    # `face` (seconds, default 0 = off) keys the facing on the travel direction that often over the whole phase, first
    # and last frames included: the body faces where it goes (Scrib BG-38). 0.0333 = every frame.
    root: str | None = None
    hands: dict[str, list[HandSpec]] = field(default_factory=dict)  # "l" / "r" -> keyframe groups
    keys: float = DEFAULT_KEY_SPACING_S
    # Hub poses (AN43): `start_pose = "hub:<id>"` / `end_pose = "hub:<id>"`, full-body keyframes held for
    # `pose_frames` frames at the phase's first / last frames (see `resolve_constraints`).
    start_pose: Hub | None = None
    end_pose: Hub | None = None
    pose_frames: int = 1
    # Scrib BG-201: seconds inside the phase where the start pose is keyed again (a hold on furniture Kimodo cannot
    # see: the counter lean's forearms sank 14-27 cm with only its ends pinned, hand keys were not followed).
    pose_keys: list[float] = field(default_factory=list)
    # Scrib OU5: other poses keyed inside the phase, `pose_keys = [{ pose = "pose:<id>" | "hub:<id>", at = [s, ...] }]`
    # (a list may mix them with plain seconds): a use's grasp or tilt between its ends (Kimodo ignores hand keys).
    key_poses: list = field(default_factory=list)  # [(Hub, [seconds])]
    # Scrib OU4: the object use the `grip` hand keys follow, the furniture box it is on and where the actor stands
    # in that box's frame: `{ use, furniture, stand = [x, z], yaw = 0, params = {}, lift = 0 }` (`lift`: metres the
    # piece is held above the floor, a carried stool).
    prop: dict | None = None

    def is_empty(self) -> bool:
        return (self.pelvis_height is None and self.root is None and not self.hands
                and self.start_pose is None and self.end_pose is None)


@dataclass
class Activity:
    id: str
    point: str
    props: list[str]
    phases: list[str]
    variants: int
    duration: dict[str, float]
    prompt: dict[str, str]
    constraints: dict[str, PhaseConstraints]
    seed: int
    source: str
    # Kimodo classifier-free guidance [text, constraint] (separated CFG); None = Kimodo's own default (2.0, 2.0).
    cfg_weight: list[float] | None = None


def _err(src: str, where: str, msg: str) -> RecipeError:
    return RecipeError(f"{src}: {where}: {msg}")


def _check_keys(src: str, where: str, table: dict, allowed: set[str]) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise _err(src, where, f"unknown keys {sorted(unknown)} (allowed: {sorted(allowed)})")


def _height_value(src: str, where: str, v: Any) -> float | str:
    if isinstance(v, bool):
        raise _err(src, where, "height must be meters or 'band.<kind>[+offset]'")
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and BAND_REF_RE.match(v.strip()):
        return v.strip()
    raise _err(src, where, f"height {v!r} must be meters or 'band.<kind>[+offset]' (e.g. 'band.seat+0.10')")


def _at_value(src: str, where: str, v: Any) -> Any:
    if v in ("all", "start", "end"):
        return v
    if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return [float(x) for x in v]
    raise _err(src, where, f"at = {v!r}: expected 'all', 'start', 'end' or a list of seconds")


def _hub_ref(src: str, where: str, v: Any, hubs) -> Hub:
    """`"hub:<id>"` -> the Hub from hubs.toml (`hubs` = None loads the default table on first use).

    `"pose:<id>[@name=<m>,...]"` (Scrib BG-201) -> a key pose of recipes/poses.toml (a furniture pose, MQ22): a Hub
    with id `pose:<ref>`, family "pose" and no source yet; `materialize_pose_ends` builds the pose at run time (it
    needs --hub-root) and writes it as a one-frame BVH, which then serves exactly as a hub's source frame."""
    if isinstance(v, str) and v.startswith("pose:"):
        from .poses import PoseError, default_poses, split_ref

        try:
            pid, over = split_ref(v[len("pose:"):])
            known = default_poses()
        except PoseError as e:
            raise _err(src, where, str(e)) from e
        if pid not in known:
            raise _err(src, where, f"no pose '{pid}' in recipes/poses.toml")
        if set(over) - set(known[pid].params):
            raise _err(src, where, f"pose '{pid}' has no parameters {sorted(set(over) - set(known[pid].params))} "
                                   f"(has {sorted(known[pid].params)})")
        return Hub(id=v.strip(), family="pose", body="", hands={}, source="", frame=0, file="poses.toml")
    if not isinstance(v, str) or not v.startswith("hub:"):
        raise _err(src, where, f"{v!r}: expected 'hub:<id>' (a hub of recipes/hubs.toml) or 'pose:<id>' (recipes/poses.toml)")
    try:
        table = default_hubs() if hubs is None else hubs
    except HubError as e:
        raise _err(src, where, f"cannot load the hub table: {e}") from e
    hid = v[len("hub:"):].strip()
    if hid not in table:
        files = sorted({h.file for h in table.values()}) or ["hubs.toml"]
        raise _err(src, where, f"no hub '{hid}' in {', '.join(files)} (hubs: {sorted(table)})")
    return table[hid]


def _parse_phase_constraints(src: str, where: str, t: Any, hubs=None) -> PhaseConstraints:
    if not isinstance(t, dict):
        raise _err(src, where, "must be a table")
    _check_keys(src, where, t, PHASE_CONSTRAINT_KEYS)
    pc = PhaseConstraints()
    for key in ("start_pose", "end_pose"):
        if key in t:
            setattr(pc, key, _hub_ref(src, f"{where}.{key}", t[key], hubs))
    if "pose_frames" in t:
        n = t["pose_frames"]
        if pc.start_pose is None and pc.end_pose is None:
            raise _err(src, f"{where}.pose_frames", "needs start_pose or end_pose")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise _err(src, f"{where}.pose_frames", "must be an integer >= 1 (frames the hub pose is held)")
        pc.pose_frames = n
    if "pose_keys" in t:
        v, w = t["pose_keys"], f"{where}.pose_keys"

        def secs(x):
            return isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
        if not isinstance(v, list) or not v:
            raise _err(src, w, "must be a list of seconds > 0 inside the phase (or { pose, at = [s] } tables)")
        for i, x in enumerate(v):
            if isinstance(x, dict):
                _check_keys(src, f"{w}[{i}]", x, {"pose", "at"})
                at = x.get("at")
                if not isinstance(at, list) or not at or not all(secs(y) for y in at):
                    raise _err(src, f"{w}[{i}]", "at = [seconds > 0, ...] inside the phase")
                pc.key_poses.append((_hub_ref(src, f"{w}[{i}].pose", x.get("pose"), hubs), [float(y) for y in at]))
            elif secs(x):
                if pc.start_pose is None:
                    raise _err(src, w, "plain seconds need start_pose (the pose they key again)")
                pc.pose_keys.append(float(x))
            else:
                raise _err(src, w, "must be a list of seconds > 0 inside the phase (or { pose, at = [s] } tables)")
    if "keys" in t:
        k = t["keys"]
        if not isinstance(k, (int, float)) or isinstance(k, bool) or k <= 0:
            raise _err(src, where, "keys must be a positive keyframe spacing in seconds")
        pc.keys = float(k)
    if "prop" in t:
        v, w = t["prop"], f"{where}.prop"
        if not isinstance(v, dict):
            raise _err(src, w, "must be a table { use, furniture, stand = [x, z], yaw = 0, params = {} }")
        _check_keys(src, w, v, PROP_KEYS)
        if not isinstance(v.get("use"), str) or not isinstance(v.get("furniture"), str):
            raise _err(src, w, "needs 'use' (an object use id, `chair.pull_out`) and 'furniture' (a furniture.toml id)")
        st = v.get("stand", [0.0, 0.0])
        if not (isinstance(st, list) and len(st) == 2 and all(isinstance(x, (int, float)) for x in st)):
            raise _err(src, w, "stand = [x, z] (metres, in the furniture frame)")
        pc.prop = {"use": v["use"], "furniture": v["furniture"], "stand": [float(x) for x in st],
                   "yaw": float(v.get("yaw", 0.0)), "params": dict(v.get("params", {})),
                   "lift": float(v.get("lift", 0.0))}
    if "pelvis_height" in t:
        v = t["pelvis_height"]
        w = f"{where}.pelvis_height"
        if isinstance(v, list):  # several keyframe groups: [{ height, at }, ...]
            if not v or not all(isinstance(x, dict) for x in v):
                raise _err(src, w, "a list must hold { height = ..., at = ... } tables")
            pc.pelvis_height = []
            for i, x in enumerate(v):
                _check_keys(src, f"{w}[{i}]", x, HEIGHT_TABLE_KEYS)
                if "height" not in x or "at" not in x:
                    raise _err(src, f"{w}[{i}]", "each table in a list needs 'height' and 'at'")
                pc.pelvis_height.append(HeightSpec(_height_value(src, w, x["height"]), _at_value(src, w, x["at"])))
        elif isinstance(v, dict):
            _check_keys(src, w, v, HEIGHT_TABLE_KEYS)
            if "height" not in v:
                raise _err(src, w, "missing 'height'")
            pc.pelvis_height = [HeightSpec(_height_value(src, w, v["height"]), _at_value(src, w, v.get("at", "all")))]
        else:
            pc.pelvis_height = [HeightSpec(_height_value(src, w, v), "all")]
    if "root" in t:
        r = t["root"]
        if r in ("fixed", "fixed_xz"):
            pc.root = r
        elif isinstance(r, str) and r.startswith("turn:"):
            _parse_turn(src, f"{where}.root", r)
            pc.root = r
        elif isinstance(r, str) and r.startswith("path:"):
            _parse_path(src, f"{where}.root", r)
            pc.root = r
        elif isinstance(r, str) and r.startswith("profile:"):
            _parse_profile(src, f"{where}.root", r)
            pc.root = r
        else:
            raise _err(src, f"{where}.root", f"{r!r}: expected 'fixed', 'fixed_xz', 'turn:<deg>', 'path:x,z;x,z;...' or 'profile:speed=...'")
    for side in ("l", "r"):
        key = f"hand_{side}"
        if key not in t:
            continue
        hs = t[key]
        w = f"{where}.{key}"
        many = isinstance(hs, list)
        if not many:
            hs = [hs]
        if not hs or not all(isinstance(h, dict) for h in hs):
            raise _err(src, w, "must be a table { height = ..., forward = 0.35, side = 0.2, at = 'all' } or a list of them")
        pc.hands[side] = []
        for i, h in enumerate(hs):
            wi = f"{w}[{i}]" if many else w
            _check_keys(src, wi, h, HAND_KEYS)
            if "grip" in h:
                if pc.prop is None:
                    raise _err(src, wi, "a 'grip' key needs the phase's 'prop' (which use, which furniture)")
                if not isinstance(h["grip"], str):
                    raise _err(src, wi, "grip = '<grip name>' ('' = left / right by the hand)")
            elif "height" not in h:
                raise _err(src, wi, "missing 'height'")
            if many and "at" not in h:
                raise _err(src, wi, "each table in a list needs 'at'")
            pc.hands[side].append(HandSpec(
                _height_value(src, wi, h["height"]) if "height" in h else 0.0,
                float(h.get("forward", 0.35)),
                float(h.get("side", 0.2)),
                _at_value(src, wi, h.get("at", "all")),
                (h["grip"] or ("left" if side == "l" else "right")) if "grip" in h else None,
                float(h.get("slide", 0.0)),
            ))
    return pc


def _parse_path(src: str, where: str, r: str) -> list[tuple[float, float, float | None]]:
    """`path:x,z;x,z` (points spread evenly over the clip) or `path:x,z@t;x,z@t` (t = seconds, increasing)."""
    pts = []
    for chunk in r[len("path:"):].split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        xz, _, ts = chunk.partition("@")
        try:
            x, z = (float(c) for c in xz.split(","))
            t = float(ts) if ts else None
        except ValueError as e:
            raise _err(src, where, f"bad path point {chunk!r} (expected 'x,z' or 'x,z@seconds')") from e
        pts.append((x, z, t))
    if not pts:
        raise _err(src, where, "path has no points")
    timed = [p[2] is not None for p in pts]
    if any(timed) and not all(timed):
        raise _err(src, where, "either every path point has '@seconds' or none does")
    if all(timed) and any(b[2] <= a[2] for a, b in zip(pts, pts[1:])):
        raise _err(src, where, "path times must increase")
    return pts


def _parse_turn(src: str, where: str, r: str) -> float:
    """`"turn:<deg>"` (Scrib B4 turns in place): root XZ fixed at the origin, the facing turned by <deg> (+ = left,
    toward +X as the profile's `turn`) at the last frame. Returns the degrees."""
    try:
        deg = float(r[len("turn:"):])
    except ValueError:
        deg = float("nan")
    if not math.isfinite(deg) or deg == 0 or abs(deg) > 180:
        raise _err(src, where, f"{r!r}: expected 'turn:<degrees>' with 0 < |degrees| <= 180 (+ = left)")
    return deg


def _parse_profile(src: str, where: str, r: str) -> dict[str, float]:
    """`profile:name=value,...` -> {hold, ramp, speed, decel, rest, turn, face} (see `PhaseConstraints.root`)."""
    out: dict[str, float] = {}
    for chunk in r[len("profile:"):].split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, eq, val = (x.strip() for x in chunk.partition("="))
        if not eq or name not in PROFILE_KEYS:
            raise _err(src, where, f"bad profile field {chunk!r} (expected name=value, names {list(PROFILE_KEYS)})")
        if name in out:
            raise _err(src, where, f"profile field '{name}' given twice")
        try:
            out[name] = float(val)
        except ValueError as e:
            raise _err(src, where, f"profile field {chunk!r}: {val!r} is not a number") from e
        if not math.isfinite(out[name]) or (name != "turn" and out[name] < 0):
            raise _err(src, where, f"profile field {chunk!r} must be a finite number" + ("" if name == "turn" else " >= 0"))
    if out.get("speed", 0.0) <= 0:
        raise _err(src, where, "profile needs speed=<m/s> > 0")
    prof = {k: out.get(k, 0.0) for k in PROFILE_KEYS}
    if prof["turn"] and not prof["ramp"]:
        raise _err(src, where, "profile turn needs ramp > 0 (the travel direction swings over the ramp)")
    return prof


def _profile_steady(prof: dict[str, float], duration_s: float, where: str) -> float:
    """Steady-speed seconds left once the other segments are placed; an error if they overrun the phase."""
    used = prof["hold"] + prof["ramp"] + prof["decel"] + prof["rest"]
    if used > duration_s + 1e-9:
        raise RecipeError(f"{where}: profile segments hold+ramp+decel+rest = {used:g} s exceed the phase duration {duration_s:g} s")
    return max(0.0, duration_s - used)


def _smoothstep_integral(u: float) -> float:
    """Integral of the smoothstep 3u^2 - 2u^3 from 0 to u (u clamped to 0..1); 0.5 at u = 1."""
    u = min(1.0, max(0.0, u))
    return u**3 - u**4 / 2


def profile_distance(prof: dict[str, float], steady_s: float, t: float) -> float:
    """Distance travelled (m) at time t (s): the exact integral of the profile's speed."""
    v, h, r, dc = prof["speed"], prof["hold"], prof["ramp"], prof["decel"]
    t1, t2 = h + r, h + r + steady_s
    d = v * r * _smoothstep_integral((t - h) / r) if r > 0 else 0.0
    d += v * min(max(t - t1, 0.0), steady_s)
    if dc > 0 and t > t2:
        u = min(1.0, (t - t2) / dc)
        d += v * dc * (u - _smoothstep_integral(u))
    return d


def _profile_heading(prof: dict[str, float], t: float) -> float:
    """Travel direction (radians, 0 = +Z, + = left toward +X) at time t."""
    if not prof["turn"]:
        return 0.0
    u = min(1.0, max(0.0, (t - prof["hold"]) / prof["ramp"]))
    return math.radians(prof["turn"]) * (3 * u * u - 2 * u**3)


def resolve_profile(prof: dict[str, float], duration_s: float, num_frames: int, where: str) -> dict:
    """One root XZ key per frame (frame f at f / fps), integrated from the speed profile; heading keys if it turns
    (at the end) or has `face` (along the whole path)."""
    steady = _profile_steady(prof, duration_s, where)

    def dist(t: float) -> float:
        return profile_distance(prof, steady, t)

    x = z = 0.0
    pts = [[0.0, 0.0]]
    for f in range(1, num_frames):
        if prof["turn"]:  # midpoint rule on the heading, exact distance per substep
            for k in range(PROFILE_SUBSTEPS):
                ta = (f - 1 + k / PROFILE_SUBSTEPS) / KIMODO_FPS
                tb = (f - 1 + (k + 1) / PROFILE_SUBSTEPS) / KIMODO_FPS
                th = _profile_heading(prof, (ta + tb) / 2)
                dd = dist(tb) - dist(ta)
                x += math.sin(th) * dd
                z += math.cos(th) * dd
        else:
            z = dist(f / KIMODO_FPS)
        pts.append([round(x, 4), round(z, 4)])
    out = {"type": "path", "frames": list(range(num_frames)), "points": pts,
           "profile": {**{k: v for k, v in prof.items() if v}, "steady": round(steady, 4)}}
    if prof["face"]:
        step = max(1, round(prof["face"] * KIMODO_FPS))
        frames = sorted({*range(0, num_frames, step), num_frames - 1})
        ths = [_profile_heading(prof, f / KIMODO_FPS) for f in frames]
        out["heading"] = {"frames": frames, "cos_sin": [[round(math.cos(th), 6), round(math.sin(th), 6)] for th in ths]}
    elif prof["turn"]:
        th = math.radians(prof["turn"])
        out["heading"] = {"frames": [num_frames - 1], "cos_sin": [[round(math.cos(th), 6), round(math.sin(th), 6)]]}
    return out


def _per_phase(src: str, where: str, v: Any, phases: list[str], kind: type) -> dict:
    """`v` is one value for every phase, or a table phase -> value."""
    if isinstance(v, dict):
        _check_keys(src, where, v, set(phases))
        missing = [p for p in phases if p not in v]
        if missing:
            raise _err(src, where, f"missing phases {missing}")
        out = v
    else:
        out = {p: v for p in phases}
    for p, x in out.items():
        if kind is float and (isinstance(x, bool) or not isinstance(x, (int, float))):
            raise _err(src, f"{where}.{p}", "must be a number")
        if kind is str and (not isinstance(x, str) or not x.strip()):
            raise _err(src, f"{where}.{p}", "must be a non-empty string")
    return {p: (float(x) if kind is float else x.strip()) for p, x in out.items()}


def _default_seed(activity_id: str) -> int:
    return int(hashlib.sha256(activity_id.encode()).hexdigest()[:8], 16)


def parse_recipe_text(text: str, src: str, hubs=None) -> list[Activity]:
    """`hubs` = hub id -> Hub for `start_pose` / `end_pose` refs; None = recipes/hubs.toml (loaded only if referenced)."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise RecipeError(f"{src}: TOML error: {e}") from e
    if "hub" in data and "activity" not in data:
        raise RecipeError(f"{src}: a hubs file (motiongen.hubs), not a recipe")
    if "pose" in data and "activity" not in data:
        raise RecipeError(f"{src}: a key pose file (motiongen.poses), not a recipe")
    if ("link" in data or "loop_seam" in data or "hub_loop" in data or "pose_piece" in data) and "activity" not in data:
        raise RecipeError(f"{src}: a link recipe (run it with `motiongen link`), not an activity recipe")
    _check_keys(src, "top level", data, {"activity"})
    rows = data.get("activity", [])
    if not isinstance(rows, list) or not rows:
        raise RecipeError(f"{src}: no [[activity]] tables")
    out = []
    for i, a in enumerate(rows):
        where = f"activity[{i}]"
        _check_keys(src, where, a, ACTIVITY_KEYS)
        for req in ("id", "point", "phases", "prompt", "duration"):
            if req not in a:
                raise _err(src, where, f"missing '{req}'")
        aid = a["id"]
        if not isinstance(aid, str) or not ID_RE.match(aid):
            raise _err(src, where, f"id {aid!r} must be dotted lowercase (kind.family.variant)")
        where = f"activity '{aid}'"
        phases = a["phases"]
        if not isinstance(phases, list) or not phases or not all(isinstance(p, str) and PHASE_RE.match(p) for p in phases):
            raise _err(src, where, "phases must be a non-empty list of lowercase names")
        if len(set(phases)) != len(phases):
            raise _err(src, where, "duplicate phases")
        variants = a.get("variants", 1)
        if not isinstance(variants, int) or isinstance(variants, bool) or not 1 <= variants <= 64:
            raise _err(src, where, "variants must be an integer 1..64")
        duration = _per_phase(src, f"{where}.duration", a["duration"], phases, float)
        for p, d in duration.items():
            if not 0.5 <= d <= MAX_DURATION_S:
                raise _err(src, f"{where}.duration.{p}", f"{d} s outside 0.5..{MAX_DURATION_S} (Kimodo limit)")
        prompt = _per_phase(src, f"{where}.prompt", a["prompt"], phases, str)
        cons_t = a.get("constraints", {})
        if not isinstance(cons_t, dict):
            raise _err(src, f"{where}.constraints", "must be a table phase -> constraints")
        _check_keys(src, f"{where}.constraints", cons_t, set(phases))
        constraints = {p: _parse_phase_constraints(src, f"{where}.constraints.{p}", cons_t[p], hubs) for p in cons_t}
        for p, pc in constraints.items():
            n_pose = pc.pose_frames * ((pc.start_pose is not None) + (pc.end_pose is not None))
            if n_pose and n_pose > min(MAX_KEYFRAMES, int(duration[p] * KIMODO_FPS)):
                raise _err(src, f"{where}.constraints.{p}.pose_frames",
                           f"{n_pose} held pose frames: more than the phase's frames or Kimodo's {MAX_KEYFRAMES} keyframes")
            if pc.root and pc.root.startswith("profile:"):
                w = f"{src}: {where}.constraints.{p}.root"
                _profile_steady(_parse_profile(src, f"{where}.constraints.{p}.root", pc.root), duration[p], w)
        cfg = a.get("cfg_weight")
        if cfg is not None:
            if (not isinstance(cfg, list) or len(cfg) != 2
                    or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 for x in cfg)):
                raise _err(src, f"{where}.cfg_weight", f"{cfg!r}: expected [text, constraint], two numbers >= 0 (Kimodo separated CFG)")
            cfg = [float(x) for x in cfg]
        props = a.get("props", [])
        if not isinstance(props, list) or not all(isinstance(x, str) for x in props):
            raise _err(src, f"{where}.props", "must be a list of prop class names")
        point = a["point"]
        if not isinstance(point, str) or not PHASE_RE.match(point):
            raise _err(src, f"{where}.point", "must be a lowercase point kind (seat, table, ground, wall...)")
        seed = a.get("seed", _default_seed(aid))
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise _err(src, f"{where}.seed", "must be an integer")
        out.append(Activity(aid, point, props, phases, variants, duration, prompt, constraints, seed, src, cfg))
    ids = [x.id for x in out]
    dups = {x for x in ids if ids.count(x) > 1}
    if dups:
        raise RecipeError(f"{src}: duplicate activity ids {sorted(dups)}")
    return out


def load_recipes(paths: list[Path], hubs=None) -> list[Activity]:
    acts: list[Activity] = []
    seen: dict[str, str] = {}
    for p in paths:
        try:
            text = Path(p).read_text(encoding="utf-8")
        except OSError as e:
            raise RecipeError(f"{p}: {e}") from e
        for a in parse_recipe_text(text, str(p), hubs):
            if a.id in seen:
                raise RecipeError(f"{p}: activity '{a.id}' already defined in {seen[a.id]}")
            seen[a.id] = str(p)
            acts.append(a)
    return acts


# ---------------------------------------------------------------- planning


@dataclass
class Job:
    activity: str
    phase: str
    band: str
    point: str
    prompt: str
    duration_s: float
    num_frames: int
    variants: list[int]  # sample indices this job writes (a chunk of the activity's variants)
    seed: int
    constraints: dict  # resolved, JSON-serializable (see resolve_constraints)
    props: list[str]
    source: str
    cfg_weight: list[float] | None = None  # [text, constraint]; None = Kimodo's default

    def stem(self, n: int) -> str:
        return f"{self.activity}.{self.phase}.{self.band}.{n:02d}"

    def out_dir(self, root: Path) -> Path:
        return Path(root) / self.activity / self.phase

    def outputs(self, root: Path, n: int) -> tuple[Path, Path]:
        d = self.out_dir(root)
        return d / f"{self.stem(n)}.bvh", d / f"{self.stem(n)}.prov.json"

    def done(self, root: Path) -> bool:
        return all(p.exists() for n in self.variants for p in self.outputs(root, n))

    @property
    def key(self) -> str:
        return f"{self.activity}.{self.phase}.{self.band}[{self.variants[0]}-{self.variants[-1]}]"


def _resolve_height(v: float | str, band: Band, bands: Bands, scale: float, where: str) -> float:
    if isinstance(v, float):
        return v
    m = BAND_REF_RE.match(v)
    assert m, v
    kind, sign, off = m.group(1), m.group(2), m.group(3)
    if kind == band.kind:
        h = band.height
    elif kind in bands.points:
        h = bands.points[kind][0].height
    else:
        raise RecipeError(f"{where}: '{v}': no band kind '{kind}' in {bands.source}")
    if h is None:
        raise RecipeError(f"{where}: '{v}': band kind '{kind}' has no height")
    offset = float(off) * (1 if sign == "+" else -1) if off else 0.0
    # Band heights are game-world measurements (scaled to the SOMA actor); the offset is a body
    # measurement already in SOMA space, so it is not scaled.
    return round(h * scale + offset, 4)


def _frames(at: Any, num_frames: int, spacing_s: float) -> list[int]:
    last = num_frames - 1
    if at == "start":
        return [0]
    if at == "end":
        return [last]
    if at == "all":
        step = max(1, round(spacing_s * KIMODO_FPS))
        n = last // step + 1
        if n > MAX_KEYFRAMES:  # widen the spacing to stay under Kimodo's keyframe budget
            step = math.ceil(last / (MAX_KEYFRAMES - 1))
        frames = list(range(0, last + 1, step))
        if frames[-1] != last:
            frames.append(last)
        if len(frames) > MAX_KEYFRAMES:
            frames = frames[:-2] + [last]
        return frames
    frames = sorted({min(last, max(0, round(t * KIMODO_FPS))) for t in at})
    return frames[:MAX_KEYFRAMES]


def _keyed(groups: list, num_frames: int, spacing_s: float, where: str, value) -> tuple[list[int], list]:
    """Merge keyframe groups into one sorted (frames, values) pair; a frame keyed twice is an error."""
    keyed: dict[int, Any] = {}
    for g in groups:
        v = value(g)
        for f in _frames(g.at, num_frames, spacing_s):
            if f in keyed:
                raise RecipeError(f"{where}: frame {f} is keyed by two groups")
            keyed[f] = v
    frames = sorted(keyed)
    if len(frames) > MAX_KEYFRAMES:
        raise RecipeError(f"{where}: {len(frames)} keyframes, Kimodo handles < 20 per constraint type")
    return frames, [keyed[f] for f in frames]


def _path_at(frames: list[int], points: list[list[float]], f: int) -> list[float]:
    """Root XZ on a keyed path at frame `f` (linear between keys, clamped at the ends)."""
    if f <= frames[0]:
        return list(points[0])
    for (f0, p0), (f1, p1) in zip(zip(frames, points), zip(frames[1:], points[1:])):
        if f <= f1:
            a = (f - f0) / max(1, f1 - f0)
            return [round(p0[0] + (p1[0] - p0[0]) * a, 4), round(p0[1] + (p1[1] - p0[1]) * a, 4)]
    return list(points[-1])


def resolve_constraints(pc: PhaseConstraints, band: Band, bands: Bands, scale: float, num_frames: int, where: str,
                        duration_s: float | None = None) -> dict:
    """Turn a recipe's phase constraints into numbers + frame indices (Kimodo canonical space).

    Values are per keyed frame: `pelvis_height.y[i]` and `hand_*.pos[i]` / `hand_*.root_xz[i]` belong to `frames[i]`.
    Hand keys also key the root XZ (Kimodo's hand target is global): the origin, or the root path at that frame.
    """
    out: dict[str, Any] = {}
    last = num_frames - 1
    if pc.pelvis_height is not None:
        frames, ys = _keyed(pc.pelvis_height, num_frames, pc.keys, f"{where}.pelvis_height",
                            lambda g: _resolve_height(g.value, band, bands, scale, f"{where}.pelvis_height"))
        out["pelvis_height"] = {"y": ys, "frames": frames}
    if pc.root is not None:
        frames = _frames("all", num_frames, pc.keys)
        if pc.root in ("fixed", "fixed_xz"):
            out["root"] = {"type": pc.root, "frames": frames, "points": [[0.0, 0.0]] * len(frames)}
        elif pc.root.startswith("turn:"):  # in place, the heading keyed at the last frame (an end_pose turns with it)
            th = math.radians(_parse_turn(where, "root", pc.root))
            out["root"] = {"type": "fixed_xz", "frames": frames, "points": [[0.0, 0.0]] * len(frames),
                           "heading": {"frames": [num_frames - 1], "cos_sin": [[round(math.cos(th), 6), round(math.sin(th), 6)]]}}
        elif pc.root.startswith("profile:"):
            prof = _parse_profile(where, "root", pc.root)
            out["root"] = resolve_profile(prof, duration_s if duration_s is not None else num_frames / KIMODO_FPS,
                                          num_frames, f"{where}.root")
        else:
            pts = _parse_path(where, "root", pc.root)
            timed = pts[0][2] is not None
            if pts[0][:2] != (0.0, 0.0) or (timed and pts[0][2] > 0):
                pts.insert(0, (0.0, 0.0, 0.0 if timed else None))  # Kimodo canonical: the root starts at the origin
            n = min(len(pts), MAX_KEYFRAMES)
            pts = pts[:n]
            if timed:
                frames = [min(last, max(0, round(p[2] * KIMODO_FPS))) for p in pts]
                if len(set(frames)) != len(frames):
                    raise RecipeError(f"{where}.root: two path points fall on the same frame")
            else:
                frames = [round(i * last / max(1, n - 1)) for i in range(n)]
            out["root"] = {"type": "path", "frames": frames, "points": [[p[0], p[1]] for p in pts]}
    for side, groups in sorted(pc.hands.items()):
        def pos(h, side=side):
            if h.grip is not None:
                return grip_target(pc.prop, h.grip, "left" if side == "l" else "right", h.slide, f"{where}.hand_{side}")
            y = _resolve_height(h.height, band, bands, scale, f"{where}.hand_{side}")
            x = h.side if side == "l" else -h.side  # canonical frame: facing +Z, left hand on +X
            return [round(x, 4), y, round(h.forward, 4)]

        frames, poss = _keyed(groups, num_frames, pc.keys, f"{where}.hand_{side}", pos)
        r = out.get("root")
        root_xz = [_path_at(r["frames"], r["points"], f) if r and r["type"] == "path" else [0.0, 0.0] for f in frames]
        out[f"hand_{side}"] = {"pos": poss, "frames": frames, "root_xz": root_xz}
    _resolve_poses(pc, out, num_frames, where)
    return out


def grip_target(prop: dict, grip: str, side: str, slide: float, where: str) -> list[float]:
    """Kimodo canonical wrist target of one grip of the prop's use (Scrib OU4): the game's grip on the furniture box
    (the union of its solids, furniture.toml), slid `slide` (0-1) along the use's prop slide, seen from the actor
    standing at `stand` = [x, z] facing `yaw` (deg, 0 = +Z, + toward +X) in the furniture frame. The box is SOMA
    space like `fit.py`'s (unscaled); the export is read from `SCRIB_OBJECT_USE`."""
    import numpy as np

    from . import fit, objectuse, poses
    try:
        ou = _object_use()
        furn = fit.default_furniture().get(prop["furniture"])
        if furn is None:
            raise RecipeError(f"{where}: no furniture '{prop['furniture']}' in furniture.toml")
        solids = fit.resolve_solids(furn, prop["params"], poses.resolve)
        lo = np.min([a for a, _ in solids.values()], axis=0)
        hi = np.max([b for _, b in solids.values()], axis=0)
        w = ou.wrist(prop["use"], grip, lo, hi, side=side)
        p = w.t + ou.slide(prop["use"]) * slide
    except (objectuse.ObjectUseError, fit.FitError) as e:
        raise RecipeError(f"{where}: {e}") from e
    d = p - np.array([prop["stand"][0], -prop.get("lift", 0.0), prop["stand"][1]])
    th = math.radians(prop["yaw"])
    c, s_ = math.cos(th), math.sin(th)
    # Ry(yaw) maps the actor's +Z (canonical forward) to the stand heading; its transpose maps back.
    x, z = c * d[0] - s_ * d[2], s_ * d[0] + c * d[2]
    return [round(float(x), 4), round(float(d[1]), 4), round(float(z), 4)]


def _object_use():
    from . import objectuse
    return objectuse.from_env()


def _resolve_poses(pc: PhaseConstraints, out: dict, num_frames: int, where: str) -> None:
    """Hub poses -> `out["start_pose"]` / `out["end_pose"]`: the hub reference plus where the pose goes.

    The pose itself (SOMA joints) is read from the hub's BVH frame by `kimodo_backend.HubPoseConstraint`, which puts
    the hub's pelvis at `root_xz[i]` on `frames[i]`, turned to face `heading_cos_sin` (Kimodo heading [cos, sin]:
    [1, 0] = +Z), at the hub's own pelvis height. Placement (Kimodo's full-body constraint needs the root XZ keyed,
    so XZ is never left free): start_pose at the canonical start (XZ origin, facing +Z); end_pose on the root path
    at those frames (its end) when the phase has a `root` path or profile, else at the origin; facing +Z, or the
    profile's final heading when it turns.
    """
    last = num_frames - 1
    n = pc.pose_frames
    r = out.get("root")
    hand_frames = set(out.get("hand_l", {}).get("frames", [])) | set(out.get("hand_r", {}).get("frames", []))
    used: set[int] = set()
    for key in ("start_pose", "end_pose"):
        hub = getattr(pc, key)
        if hub is None:
            continue
        frames = list(range(n)) if key == "start_pose" else list(range(last - n + 1, last + 1))
        for other in ("pelvis_height", "hand_l", "hand_r"):
            clash = sorted(set(frames) & set(out.get(other, {}).get("frames", [])))
            if clash:
                raise RecipeError(f"{where}.{key}: frames {clash} are also keyed by {other} (a hub pose fixes the whole body there)")
        if r and r["type"] == "path":
            xz = [_path_at(r["frames"], r["points"], f) for f in frames]
        else:
            xz = [[0.0, 0.0] for _ in frames]
        heading = [1.0, 0.0]
        if key == "end_pose" and r and "heading" in r:
            heading = list(r["heading"]["cos_sin"][-1])
        out[key] = {"hub": hub.id, "family": hub.family, "source": hub.source, "source_frame": hub.frame,
                    "frames": frames, "root_xz": xz, "heading_cos_sin": heading}
        used |= set(frames)
    if pc.pose_keys and "start_pose" in out:
        frames = sorted({min(last - 1, max(1, round(t * KIMODO_FPS))) for t in pc.pose_keys} - used)
        r_xz = [_path_at(r["frames"], r["points"], f) if r and r["type"] == "path" else [0.0, 0.0] for f in frames]
        out["mid_pose"] = {**out["start_pose"], "frames": frames, "root_xz": r_xz}
        used |= set(frames)
    for i, (hub, secs) in enumerate(pc.key_poses):
        frames = sorted({min(last - 1, max(1, round(t * KIMODO_FPS))) for t in secs} - used)
        if not frames:
            raise RecipeError(f"{where}.pose_keys[{i}]: its frames are already keyed by another pose")
        r_xz = [_path_at(r["frames"], r["points"], f) if r and r["type"] == "path" else [0.0, 0.0] for f in frames]
        out[f"key_pose_{i}"] = {"hub": hub.id, "family": hub.family, "source": hub.source, "source_frame": hub.frame,
                                "frames": frames, "root_xz": r_xz, "heading_cos_sin": [1.0, 0.0]}
        used |= set(frames)
    if used and len(used | hand_frames) > MAX_KEYFRAMES:  # hands and poses share Kimodo's joint-position keys
        raise RecipeError(f"{where}: hub pose + hand keys use {len(used | hand_frames)} frames, Kimodo handles < 20")


def pose_entry_keys(resolved: dict) -> list[str]:
    """The keys of a resolved phase that hold a full-body pose entry (ends, the start pose again, keyed poses)."""
    return [k for k in ("start_pose", "end_pose", "mid_pose") if k in resolved] + sorted(
        k for k in resolved if k.startswith("key_pose_"))


def materialize_pose_ends(jobs: list, hub_root: Path, out: Path) -> list[Path]:
    """Every `pose:` start_pose / end_pose of these jobs -> built (poses.PoseBook on `hub_root`) and written once as a
    one-frame SOMA-77 BVH under `<out>/_poses/`, its path set as the entry's `source` (frame 0): the Kimodo constraint
    and hubcheck then read it like a hub's frame. Returns the files written."""
    from . import soma
    from .poses import PoseBook

    book, done = None, {}
    for j in jobs:
        for key in pose_entry_keys(j.constraints):
            e = j.constraints.get(key)
            if not e or not str(e.get("hub", "")).startswith("pose:") or e.get("source"):
                continue
            ref = e["hub"][len("pose:"):]
            if ref not in done:
                book = book or PoseBook(hub_root)
                b = book.build(ref)
                safe = re.sub(r"[^A-Za-z0-9._=-]", "_", ref)
                path = (Path(out) / "_poses" / f"{safe}.bvh").resolve()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(soma.bvh_text(b.local[None], b.root[None], float(KIMODO_FPS)), encoding="utf-8")
                done[ref] = path
            e["source"], e["source_frame"] = str(done[ref]), 0
    return sorted(set(done.values()))


def job_hubs(constraints: dict) -> tuple[str | None, str | None]:
    """(from_hub, to_hub) of a resolved job: the start_pose / end_pose hub ids, None where unset."""
    return tuple(constraints[k]["hub"] if k in constraints else None for k in ("start_pose", "end_pose"))


def plan(
    activities: list[Activity],
    bands: Bands,
    only: list[str] | None = None,
    max_batch: int = 8,
    soma_height_m: float | None = None,
    first_chunk: int | None = None,
) -> list[Job]:
    """Jobs = activity x phase x band, each holding up to `max_batch` variants (one GPU batch)."""
    scale = 1.0
    if bands.reference_height_m and soma_height_m:
        scale = soma_height_m / bands.reference_height_m
    jobs = []
    for a in activities:
        if only and not any(fnmatch.fnmatchcase(a.id, pat) for pat in only):
            continue
        for phase in a.phases:
            nf = int(a.duration[phase] * KIMODO_FPS)
            pc = a.constraints.get(phase, PhaseConstraints())
            for band in bands.bands_for(a.point):
                where = f"{a.source}: activity '{a.id}'.constraints.{phase} (band {band.id})"
                cons = resolve_constraints(pc, band, bands, scale, nf, where, a.duration[phase])
                base_seed = (a.seed + int(hashlib.sha256(f"{phase}.{band.id}".encode()).hexdigest()[:8], 16)) % (2**31)
                idx = list(range(a.variants))
                # MQ9 rounds: `first_chunk` makes the first batch exactly the round-1 takes (seeds follow the chunks)
                if first_chunk:
                    head = [idx[:first_chunk]] if idx[:first_chunk] else []
                    chunks = head + [idx[s : s + max_batch] for s in range(first_chunk, len(idx), max_batch)]
                else:
                    chunks = [idx[s : s + max_batch] for s in range(0, len(idx), max_batch)]
                for c, chunk in enumerate(chunks):
                    jobs.append(
                        Job(a.id, phase, band.id, a.point, a.prompt[phase], a.duration[phase], nf, chunk,
                            (base_seed + c) % (2**31), cons, a.props, a.source, a.cfg_weight)
                    )
    return jobs


def plan_line(j: Job, state: str = "todo") -> str:
    """One `motiongen plan` row; `cfg [text,constraint]` appears only when the recipe sets `cfg_weight`,
    `hubs a->b` only when the phase has a start_pose / end_pose (`none` for the unset end)."""
    cfg = f" cfg {json.dumps(j.cfg_weight, separators=(',', ':'))}" if j.cfg_weight is not None else ""
    a, b = job_hubs(j.constraints)
    hubs = f" hubs {a or 'none'}->{b or 'none'}" if a or b else ""
    return f"{state:4}  {j.key:48} {j.num_frames:4}f seed {j.seed:<10}{cfg}{hubs} {json.dumps(j.constraints, separators=(',', ':'))}"
