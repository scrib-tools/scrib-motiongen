# SPDX-License-Identifier: GPL-3.0-or-later
"""The game's resolved object-use table (Scrib OU4, superfargoth interaction-object-use.md "Generator side").

Scrib writes it with `bevyrrowind data export object-use <file>` (code defaults + every enabled mod's layer); this
module reads that file on every run, from `SCRIB_OBJECT_USE` (a path; never a copy in this repo), so a generated use
clip puts its hands where the game's grips are. No grip, keypoint or palm number lives here: only the maths the
export's schema defines (keypoint expressions over a box, palm frames, the skeleton's hand bone -> palm frame),
checked against the export's own `[reference]` section (`selftest`).

Frames (the game's): class frame +Y up, metres; rotations `[x, y, z]` Euler degrees applied X, then Y, then Z
(glam `EulerRot::XYZ`, intrinsic: R = Rx @ Ry @ Rz). The hand frame: palm centre, +Y toward the middle fingertip,
+Z out of the palm. Seats: front along +Z, backrest on the -Z side (motiongen's furniture frames are the same).
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ENV = "SCRIB_OBJECT_USE"
SCHEMA = 1


class ObjectUseError(ValueError):
    pass


def rot_xyz_deg(r) -> np.ndarray:
    """Euler degrees applied X, then Y, then Z (intrinsic), as a 3x3 matrix."""
    a, b, c = (math.radians(float(v)) for v in r)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rx @ ry @ rz


def _axis_angle(axis, angle: float) -> np.ndarray:
    """Rotation matrix of `angle` (rad) about the unit `axis` (right-handed)."""
    x, y, z = (float(v) for v in axis)
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


_AXES = {"x": 0, "y": 1, "z": 2}


def parse_axis(text: str) -> np.ndarray:
    """A signed unit axis: `+x`, `-z`, `y`."""
    t = text.strip()
    sign = -1.0 if t.startswith("-") else 1.0
    name = t.lstrip("+-")
    if name not in _AXES:
        raise ObjectUseError(f"axis {text!r}: expected [+-]x|y|z")
    v = np.zeros(3)
    v[_AXES[name]] = sign
    return v


def resolve_expr(text: str, lo, hi, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """A bounds expression (`anchor(&anchor)* (+-metres[axis])*`, Scrib `BoundsExpr`) on the box `lo`..`hi`."""
    lo, hi, up = np.asarray(lo, float), np.asarray(hi, float), np.asarray(up, float)
    t = text.strip()
    cut = min([i for i in (t.find("+"), t.find("-")) if i >= 0], default=len(t))
    p = (lo + hi) * 0.5
    ua = int(np.argmax(np.abs(up)))
    upos = up[ua] > 0
    for name in t[:cut].split("&"):
        name = name.strip()
        if name in ("centre", "center"):
            continue
        if name == "top":
            p[ua] = hi[ua] if upos else lo[ua]
        elif name == "bottom":
            p[ua] = lo[ua] if upos else hi[ua]
        else:
            side, _, axis = name.partition("_")
            if side not in ("min", "max") or axis not in _AXES:
                raise ObjectUseError(f"keypoint {text!r}: unknown anchor {name!r}")
            a = _AXES[axis]
            p[a] = hi[a] if side == "max" else lo[a]
    rest = t[cut:]
    while rest:
        sign = -1.0 if rest[0] == "-" else 1.0
        body = rest[1:]
        end = min([i for i in (body.find("+"), body.find("-")) if i >= 0], default=len(body))
        term = body[:end].strip()
        if term and term[-1] in _AXES:
            p[_AXES[term[-1]]] += sign * float(term[:-1])
        else:
            p += up * sign * float(term)
        rest = body[end:]
    return p


@dataclass
class Frame:
    t: np.ndarray  # (3,)
    r: np.ndarray  # (3, 3)

    def inverse(self) -> "Frame":
        return Frame(-(self.r.T @ self.t), self.r.T)

    def __mul__(self, o: "Frame") -> "Frame":
        return Frame(self.t + self.r @ o.t, self.r @ o.r)


def _frame(d) -> Frame:
    return Frame(np.asarray(d.get("t", [0, 0, 0]), float), d["m"] if "m" in d else rot_xyz_deg(d.get("r", [0, 0, 0])))


class ObjectUse:
    """The exported table: classes, uses, hand frames."""

    def __init__(self, data: dict, path: str = "<memory>"):
        if data.get("schema") != SCHEMA:
            raise ObjectUseError(f"{path}: schema {data.get('schema')!r}, this reader knows {SCHEMA}")
        self.path = path
        self.data = data
        self.classes = data.get("prop_class", {})
        self.uses = data.get("use", {})
        self.frames = data.get("hand_frame", {})

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "ObjectUse":
        p = path or os.environ.get(ENV)
        if not p:
            raise ObjectUseError(f"no object-use export: set {ENV} to the file `bevyrrowind data export object-use` wrote")
        return cls(tomllib.loads(Path(p).read_text(encoding="utf-8")), str(p))

    def use(self, use_id: str) -> dict:
        if use_id not in self.uses:
            raise ObjectUseError(f"{self.path}: no use {use_id!r} (have {sorted(self.uses)})")
        return self.uses[use_id]

    def class_of(self, use_id: str) -> tuple[str, dict]:
        cid = use_id.split(".", 1)[0]
        if cid not in self.classes:
            raise ObjectUseError(f"{self.path}: use {use_id!r}: no class {cid!r}")
        return cid, self.classes[cid]

    def up(self, cls: dict) -> np.ndarray:
        return parse_axis(cls.get("up", "+y"))

    def keypoint(self, cls: dict, ref: str, lo, hi) -> np.ndarray:
        """A grip's `at`: a keypoint name of the class, an inline expression, or `[x, y, z]`."""
        if isinstance(ref, list):
            return np.asarray(ref, float)
        k = cls.get("keypoints", {}).get(ref, ref)
        if isinstance(k, list):
            return np.asarray(k, float)
        return resolve_expr(k, lo, hi, self.up(cls))

    def grip(self, use_id: str, hand: str) -> dict:
        grips = self.use(use_id).get("grips", {})
        if hand not in grips:
            raise ObjectUseError(f"{self.path}: use {use_id!r} has no grip {hand!r} (has {sorted(grips)})")
        return grips[hand]

    def palm(self, use_id: str, hand: str, lo, hi, holder=None) -> Frame:
        """The palm frame in the class frame on the box `lo`..`hi` (Scrib `UseGrip::palm_in_object`). With `holder`
        (the holder's position in the class frame) a grip with a `twist` swings about its pivot to face the holder,
        as the game does (Scrib `use_run::faced_grip`)."""
        _, cls = self.class_of(use_id)
        g = self.grip(use_id, hand)
        at = self.keypoint(cls, g["at"], lo, hi)
        pf = _frame(g.get("palm", {}))
        palm = Frame(at + pf.t, pf.r)
        twist = math.radians(float(g.get("twist", 0.0)))
        if holder is None or twist <= 0.0:
            return palm
        pivot = self.keypoint(cls, g["pivot"], lo, hi) if g.get("pivot") else at
        up = self.up(cls)

        def flat(v):
            v = np.asarray(v, float) - up * float(np.dot(v, up))
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-9 else None

        a, b = flat(palm.t - pivot), flat(np.asarray(holder, float))
        if a is None or b is None:
            return palm
        ang = max(-twist, min(twist, math.atan2(float(np.dot(np.cross(a, b), up)), float(np.dot(a, b)))))
        turn = _axis_angle(up, ang)
        return Frame(pivot + turn @ (palm.t - pivot), turn @ palm.r)

    def wrist(self, use_id: str, hand: str, lo, hi, family: str = "humanoid", side: str | None = None,
              holder=None) -> Frame:
        """The hand bone's frame (the wrist, where Kimodo's hand target goes) in the class frame: palm * (bone ->
        palm)^-1, with the skeleton family's hand frame of `side` (`left` / `right`; default: the grip's hand).
        `holder`: see `palm`."""
        hf = self.frames.get(family)
        if hf is None:
            raise ObjectUseError(f"{self.path}: no hand frame for skeleton family {family!r}")
        side = side or hand
        if side not in ("left", "right"):
            raise ObjectUseError(f"use {use_id!r} grip {hand!r}: name the side (left / right) of a one-hand grip")
        return self.palm(use_id, hand, lo, hi, holder) * _frame(hf.get(side, {})).inverse()

    def wrist_in_slot(self, use_id: str, grip: str, side: str, lo, hi, at=(0.0, 0.0, 0.0), yaw: float = 0.0,
                      slide: float = 0.0, holder=None) -> np.ndarray:
        """The wrist position (m) in a slot frame where the prop's class frame is turned `yaw` (deg about +Y, 0 = the
        slot's axes, + toward +X from +Z) and moved to `at`, the prop slid `slide` (0-1) along its use's slide.
        `holder` = the holder's position in the slot frame (faces twisting grips toward it)."""
        r = _axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(yaw))
        at = np.asarray(at, float)
        moved = at + r @ (self.slide(use_id) * float(slide))
        h = None if holder is None else r.T @ (np.asarray(holder, float) - moved)
        w = self.wrist(use_id, grip, lo, hi, side=side, holder=h)
        return moved + r @ w.t

    def grip_in_slot(self, use_id: str, grip: str, side: str, lo, hi, at=(0.0, 0.0, 0.0), yaw: float = 0.0,
                     tilt: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The wrist position (m) and the palm's rotation (hand frame: +X thumb side of the right hand, +Y fingers,
        +Z out of the palm) in a slot frame, the prop's class frame turned `yaw` about +Y, then tipped `tilt` (deg, +
        tips its top toward the user, -Z) about the slot's X axis, its origin at `at`."""
        return self.grip_on(use_id, grip, side, lo, hi, Frame(np.asarray(at, float), yaw_tilt(yaw, tilt)))

    def grip_on(self, use_id: str, grip: str, side: str, lo, hi, prop: Frame) -> tuple[np.ndarray, np.ndarray]:
        """`grip_in_slot` for a prop whose class frame is `prop` in the slot frame."""
        return (prop.t + prop.r @ self.wrist(use_id, grip, lo, hi, side=side).t, prop.r @ self.palm(use_id, grip, lo, hi).r)

    def slide(self, use_id: str) -> np.ndarray:
        """The prop's full slide in the class frame (zero when the use does not slide)."""
        pm = self.use(use_id).get("prop_motion")
        if isinstance(pm, dict) and "slide" in pm:
            s = pm["slide"]
            return parse_axis(s["axis"]) * float(s["distance"])
        return np.zeros(3)


def yaw_tilt(yaw: float, tilt: float) -> np.ndarray:
    """A prop's rotation in the slot frame: turned `yaw` (deg) about +Y, then tipped `tilt` (deg) about the slot's X."""
    return _axis_angle(np.array([1.0, 0.0, 0.0]), math.radians(-tilt)) @ _axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(yaw))


def basis(second, third) -> np.ndarray:
    """The rotation whose +Y is along `second` and whose +Z is as near `third` as that allows."""
    y = np.asarray(second, float) / np.linalg.norm(second)
    z = np.asarray(third, float) - y * float(np.dot(y, third))
    if np.linalg.norm(z) < 1e-6:
        raise ObjectUseError(f"directions {list(second)} and {list(third)} are parallel")
    z = z / np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z], 1)


DEFAULT_TOOLS = Path(__file__).resolve().parent / "recipes" / "tools.toml"
TOOL_KEYS = {"id", "min", "max", "grips", "notes"}
TOOL_GRIP_KEYS = {"at", "fingers", "out", "curl"}


def load_tools(path: Path = DEFAULT_TOOLS) -> dict[str, dict]:
    """`recipes/tools.toml`: work tools the game's export does not have yet, as a box and its grips (`at` = the palm's
    centre, `fingers` and `out` = the directions of the fingers and out of the palm, tool frame)."""
    out: dict[str, dict] = {}
    for t in tomllib.loads(Path(path).read_text(encoding="utf-8")).get("tool", []):
        bad = set(t) - TOOL_KEYS or {k for g in t.get("grips", {}).values() for k in set(g) - TOOL_GRIP_KEYS}
        if bad or not isinstance(t.get("id"), str) or t["id"] in out or not t.get("grips"):
            raise ObjectUseError(f"{path}: tool {t.get('id')!r}: needs a new id, min, max and grips; unknown keys {sorted(bad)}")
        out[t["id"]] = t
    return out


def add_tools(ou: ObjectUse, tools: dict[str, dict]) -> ObjectUse:
    """The tools as classes and uses of the table (the use id = the tool id); an id the game has is the game's."""
    for tid, t in tools.items():
        if tid not in ou.classes:
            ou.classes[tid] = {}
            ou.uses[tid] = {"grips": {h: {"at": g["at"], "curl": g.get("curl", 0.9), "palm": {"m": basis(g["fingers"], g["out"])}}
                                      for h, g in t["grips"].items()}}
    return ou


_CACHE: dict = {}


def from_env() -> ObjectUse:
    """The export named by `SCRIB_OBJECT_USE`, read again when the file changes."""
    path = os.environ.get(ENV)
    if not path:
        raise ObjectUseError(f"set {ENV} to the file `bevyrrowind data export object-use` wrote")
    key = (path, Path(path).stat().st_mtime_ns)
    if _CACHE.get("key") != key:
        _CACHE["key"], _CACHE["ou"] = key, add_tools(ObjectUse.load(path), load_tools())
    return _CACHE["ou"]


def reference_mismatches(ou: ObjectUse, tol: float = 1e-4) -> list[str]:
    """This reader's maths against the export's `[reference]` (keypoints and palm frames on one box)."""
    ref = ou.data.get("reference")
    if not ref:
        return ["no [reference] section"]
    lo, hi = ref["min"], ref["max"]
    bad = []
    for cid, kps in ref.get("keypoints", {}).items():
        cls = ou.classes[cid]
        for name, want in kps.items():
            got = ou.keypoint(cls, name, lo, hi)
            if np.abs(got - np.asarray(want)).max() > tol:
                bad.append(f"keypoint {cid}.{name}: {got.round(4).tolist()} != {want}")
    for uid, hands in ref.get("palms", {}).items():
        for hand, want in hands.items():
            f = ou.palm(uid, hand, lo, hi)
            if np.abs(f.t - np.asarray(want["t"])).max() > tol or np.abs(f.r - quat_to_mat(want["q"])).max() > tol:
                bad.append(f"palm {uid}.{hand}: t {f.t.round(4).tolist()} != {want['t']} or rotation differs")
    return bad
