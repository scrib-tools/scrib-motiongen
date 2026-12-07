# SPDX-License-Identifier: GPL-3.0-or-later
"""Key poses (`recipes/poses.toml`, MQ10a): one full-body SOMA-77 frame plus its intent, as data.

Scrib spec: motion-quality.md "Key poses (MQ10a)". A pose is always a frame of one of our own takes (a hub, a clip
frame or another pose), then **pushed**, in this order:

1. `place = { x, z, yaw, y }` (all optional): pelvis XZ (m), heading (deg, 0 = +Z, + toward +X) and pelvis height (m)
   in the slot frame, so the poses of one chain share a frame (a bed, a chair, a ledge). With `base = <frame>` (a `clip:`
   source) x, z and yaw place that frame of the take, and this one keeps its own offset and turn from it: the poses of
   one stroke of a Kimodo take keep its weight shift;
2. `joints = [["Chest", [x, y, z]], ...]`: local rotation offsets (deg), M = Rx(x) Ry(y) Rz(z) right-multiplied onto
   the joint's T-pose-convention local rotation;
3. `ik = { hand_r = { height, forward, side }, ... }`: two-bone IK of hands (arm, forearm) and feet (thigh, shin) to a
   target in the character frame; the end joint keeps its world rotation.
4. **Grips (Scrib OU4):** `ik = { hand_r = { grip = "<use>:<grip>", slide = 0..1 } }` puts the wrist where the game's
   grip puts the hand bone on a prop (`objectuse.py`, the game's export from `SCRIB_OBJECT_USE`); the prop is the
   pose's `prop = { furniture = "<furniture.toml id>", params = {}, at = [x, y, z], yaw = 0 }`: its boxes (union) as
   the prop's bounds, its class frame turned `yaw` and moved to `at` in the slot frame; `slide` moves it along the
   use's prop slide. A twisting grip faces the pelvis, as the game's faces the holder. Grip IK runs last (after the fit
   and the stance), so the wrist is on the grip by construction (`motiongen poses` prints the miss).

5. **Tools (work moves, 2026-12-07):** `prop = { tool = "<recipes/tools.toml id>", at = [x, y, z], up = [..], front = [..] }`
   puts a tool in the slot frame by the directions of its +Y and +Z; `grip = "<tool>:<grip>"` always turns the wrist and
   curls the fingers. A hand's own `prop = {..}` puts it on a second object (the plank under the saw).
6. `feet = { l = [x, z, yaw, heel], r = [..] }`: the ball of each foot on the floor at a slot-frame spot, toes turned
   `yaw` (deg, + toward +X), heel raised `heel` deg (default 0), knees over the toes; or `feet = "<hub:|pose: ref>"`:
   where that pose has them. It runs before the grips. `look = [x, y, z]`: neck and head turn toward that point, last.

Then `assert` ranges are measured on the result and printed (a failed assert is a flag, not a verdict).

**Automatic fit (MQ22, `fit.py`):** a pose that names `furniture = "<id>"` (`recipes/furniture.toml`) and `contacts =
{ <body group> = "<solid>" | "floor" }` (groups in `recipes/body.toml`) is fitted after the steps above: its pelvis
starts over the first contact's solid (unless `place` gives x / z) resting on it (unless `place` gives y), then an
optimiser keeps every capsule of flesh out of every solid and the floor, puts each contact group on its surface, and
treats the `assert` ranges as soft targets, while staying close to the source frame. Such a pose needs no `joints` or
`ik` numbers. `at = "<spot>"` places it at one of the furniture's named spots (x, z, yaw: where its user stands, sits
or lies; furniture data, like a game's interaction markers); `place` keys still override.

**Character frame** (IK targets and asserts): origin = the pelvis XZ on the floor (y = 0), +Z = the heading, +X = the
character's left. Heading = the pelvis's forward made horizontal: forward = (left hip - right hip) x up, so it is
defined for standing, seated and lying bodies (supine, it points toward the feet); a body on its side (hips stacked)
falls back to the ankles-to-toes direction. `side` = outward from the midline for a left / right point (Kimodo's hand
constraint convention), toward the character's left for a central one; `forward` along the heading; `height` above the
floor.

Pure numpy (runs in the Kimodo and the MotionBricks venv).
"""

from __future__ import annotations

import math
import tomllib
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import soma
from . import fit as fitmod
from .hubs import HubError, default_hubs

HERE = Path(__file__).resolve().parent
DEFAULT_POSES = HERE / "recipes" / "poses.toml"

POSE_KEYS = {"id", "from", "params", "place", "joints", "ik", "assert", "notes", "furniture", "contacts", "at", "stance",
             "prop", "feet", "look"}
PROP_KEYS = {"furniture", "params", "at", "yaw", "tilt", "tool", "up", "front"}
GRIP_IK_KEYS = {"grip", "slide", "turn", "elbow", "prop"}  # turn: the wrist takes the grip's rotation; elbow: swivel (deg, + out)
# A parameter expression (MQ10a params): "<name>", "<name>+<m>" or "<name>-<m>", e.g. place.y = "surface+0.05".
PARAM_EXPR_RE = re.compile(r"^\s*([a-z_][a-z0-9_]*)\s*(?:([+-])\s*(\d+(?:\.\d*)?|\.\d+))?\s*$")
PLACE_KEYS = {"x", "z", "yaw", "y", "base"}
IK_KEYS = {"height", "forward", "side"}
IK_CHAINS = {  # effector -> (upper, mid, end) SOMA-77 joints
    "hand_l": ("LeftArm", "LeftForeArm", "LeftHand"),
    "hand_r": ("RightArm", "RightForeArm", "RightHand"),
    "foot_l": ("LeftLeg", "LeftShin", "LeftFoot"),
    "foot_r": ("RightLeg", "RightShin", "RightFoot"),
}
POINTS = {  # assert points -> joint
    "pelvis": "Hips", "chest": "Chest", "head": "Head",
    "hand_l": "LeftHand", "hand_r": "RightHand", "elbow_l": "LeftForeArm", "elbow_r": "RightForeArm",
    "knee_l": "LeftShin", "knee_r": "RightShin", "foot_l": "LeftFoot", "foot_r": "RightFoot",
}
AXES = ("height", "forward", "side")
# The 26 body joints (SOMA-30 without the hand End joints): the joints `lowest` looks at (hubcheck.BODY_JOINTS).
BODY = (
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
)
EXTRA_ASSERTS = {"lowest", "trunk_pitch_deg", "heading_deg"}
# Bend hints for a fully straight limb (no bend plane): the direction the end joint should move, character frame.
STRAIGHT_HINT = {"hand": (0.0, 0.0, 1.0), "foot": (0.0, 0.0, -1.0)}  # elbow bends back (hand forward), knee forward
# BG-193 stance clearance search: step and reach (m) of the shared feet's move out of the furniture. Search
# resolution, not a look value: the result is measured (`motiongen poses` prints the IK reach and asserts).
CLEAR_STEP_M = 0.01
CLEAR_MAX_M = 0.30
SIDE_FALLBACK = 0.2  # hips this close to stacked (|horizontal forward| / |hip width|) -> feet heading (maths guard)


class PoseError(ValueError):
    """The poses file is invalid or a pose cannot be built; the message names the file and the pose."""


def assert_names() -> set[str]:
    return {f"{p}_{a}" for p in POINTS for a in AXES} | EXTRA_ASSERTS


@dataclass(frozen=True)
class PoseDef:
    id: str
    src: str  # "hub:<id>" | "clip:<path.bvh>#<frame>" | "pose:<id>"
    place: dict = field(default_factory=dict, hash=False)
    joints: tuple = ()  # ((joint, (x, y, z) deg), ...)
    ik: dict = field(default_factory=dict, hash=False)  # effector -> {height, forward, side}
    asserts: dict = field(default_factory=dict, hash=False)  # name -> (lo, hi)
    file: str = ""
    params: dict = field(default_factory=dict, hash=False)  # name -> default (m); numbers above may be expressions
    furniture: str = ""  # MQ22: fit to this furniture (recipes/furniture.toml)
    contacts: dict = field(default_factory=dict, hash=False)  # body group -> solid name | "floor"
    at: str = ""  # MQ22: the furniture spot the pose starts at; "feet:<pose ref>" = on that pose's feet (BG-193)
    stance: str = ""  # BG-193: "hub:<id>" | "pose:<id>": the feet keep that pose's stance (see PoseBook.build)
    feet: object = field(default=None, hash=False)  # a pose ref, or {l, r: [x, z, yaw, heel]} (module docs, 6.)
    look: tuple = ()  # slot point the head turns to
    prop: dict = field(default_factory=dict, hash=False)  # OU4: the prop grip IK aims at (see the module docs, 4.)

    def pushed(self) -> bool:
        """True when the pose changes the body (joints, IK, a stance or a fit), not only its placement."""
        return bool(self.joints or self.ik or self.furniture or self.stance or self.feet or self.look)


def _turns(d: PoseDef, t: dict) -> bool:
    """Whether a grip turns the wrist too: `turn = true`, or a tool's grip (always)."""
    return bool(t.get("turn")) or "tool" in (t.get("prop") or d.prop)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _numx(v, params) -> bool:
    """A number, or a parameter expression over `params` (names checked)."""
    if _num(v):
        return True
    m = PARAM_EXPR_RE.match(v) if isinstance(v, str) else None
    return bool(m) and m.group(1) in params


PROP_FORM = ("prop = { furniture = \"<id>\", params = {}, at = [x, y, z], yaw = deg, tilt = deg } or "
             "{ tool = \"<id>\", at = [x, y, z], up = [x, y, z], front = [x, y, z] }")


def _prop_ok(prop, params) -> bool:
    vec = lambda v: isinstance(v, list) and len(v) == 3 and all(_numx(x, params) for x in v)
    return (isinstance(prop, dict) and not set(prop) - PROP_KEYS and isinstance(prop.get("params", {}), dict)
            and (not prop or isinstance(prop.get("furniture", prop.get("tool")), str))
            and _num(prop.get("yaw", 0.0)) and _num(prop.get("tilt", 0.0))
            and all(vec(prop.get(k, [0, 0, 0])) for k in ("at", "up", "front")))


def resolve(v, params: dict) -> float:
    """A number or a parameter expression -> float (params = name -> value)."""
    if _num(v):
        return float(v)
    m = PARAM_EXPR_RE.match(v)
    if not m or m.group(1) not in params:
        raise PoseError(f"{v!r}: unknown parameter (have {sorted(params)})")
    off = float(m.group(3)) if m.group(3) else 0.0
    return float(params[m.group(1)]) + (off if m.group(2) != "-" else -off)


def split_ref(ref: str) -> tuple[str, dict]:
    """'chair.sit.b48@surface=0.54,depth=0.5' -> ('chair.sit.b48', {'surface': 0.54, 'depth': 0.5})."""
    pid, _, tail = ref.partition("@")
    over = {}
    for part in filter(None, (p.strip() for p in tail.split(","))):
        k, eq, v = part.partition("=")
        try:
            over[k.strip()] = float(v)
        except ValueError:
            eq = ""
        if not eq or not k.strip():
            raise PoseError(f"pose ref '{ref}': parameters are '@name=<m>[,name=<m>]'")
    return pid.strip(), over


def join_ref(pid: str, params: dict) -> str:
    return pid + ("@" + ",".join(f"{k}={params[k]:g}" for k in sorted(params)) if params else "")


def parse_poses_text(text: str, src: str) -> dict[str, PoseDef]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise PoseError(f"{src}: TOML error: {e}") from e
    if set(data) - {"pose"}:
        raise PoseError(f"{src}: unknown top-level keys {sorted(set(data) - {'pose'})} (expected [[pose]] tables)")
    names = set(soma.rest()["names"])
    out: dict[str, PoseDef] = {}
    for i, t in enumerate(data.get("pose", [])):
        where = f"{src}: pose[{i}]"
        if set(t) - POSE_KEYS:
            raise PoseError(f"{where}: unknown keys {sorted(set(t) - POSE_KEYS)} (allowed: {sorted(POSE_KEYS)})")
        pid = t.get("id")
        if not isinstance(pid, str) or not pid or pid != pid.strip() or " " in pid:
            raise PoseError(f"{where}: id {pid!r} must be a non-empty name without spaces")
        where = f"{src}: pose '{pid}'"
        if pid in out:
            raise PoseError(f"{where}: duplicate pose id")
        s = t.get("from")
        if not isinstance(s, str) or not (s.startswith(("hub:", "pose:")) or (s.startswith("clip:") and "#" in s)):
            raise PoseError(f"{where}: from = {s!r}: expected 'hub:<id>', 'pose:<id>' or 'clip:<path.bvh>#<frame>'")
        if s.startswith("clip:"):
            path, _, at = s[5:].rpartition("#")
            if not path.lower().endswith(".bvh") or not at.isdigit():
                raise PoseError(f"{where}: from = {s!r}: a clip source is 'clip:<path.bvh>#<frame index>'")
        params = t.get("params", {})
        if not isinstance(params, dict) or not all(isinstance(k, str) and re.fullmatch(r"[a-z_][a-z0-9_]*", k) and _num(v)
                                                   for k, v in params.items()):
            raise PoseError(f"{where}: params must be a table of name = default (m), e.g. {{ surface = 0.48 }}")
        place = t.get("place", {})
        if not isinstance(place, dict) or set(place) - PLACE_KEYS or not all(_numx(v, params) for v in place.values()):
            raise PoseError(f"{where}: place must be a table of numbers (or param expressions) with keys {sorted(PLACE_KEYS)}")
        joints = t.get("joints", [])
        if not isinstance(joints, list):
            raise PoseError(f"{where}: joints must be a list of [joint, [x, y, z]]")
        jl = []
        for k, row in enumerate(joints):
            ok = (isinstance(row, list) and len(row) == 2 and isinstance(row[0], str) and isinstance(row[1], list)
                  and len(row[1]) == 3 and all(_num(v) for v in row[1]))
            if not ok:
                raise PoseError(f"{where}: joints[{k}] = {row!r}: expected [\"<SOMA-77 joint>\", [x, y, z]] (degrees)")
            if row[0] not in names:
                raise PoseError(f"{where}: joints[{k}]: no SOMA-77 joint '{row[0]}'")
            jl.append((row[0], tuple(float(v) for v in row[1])))
        ik = t.get("ik", {})
        if not isinstance(ik, dict) or set(ik) - set(IK_CHAINS):
            raise PoseError(f"{where}: ik keys must be among {sorted(IK_CHAINS)}")
        for eff, v in ik.items():
            if isinstance(v, dict) and "grip" in v:
                g, sl = v.get("grip"), v.get("slide", 0.0)
                if (set(v) - GRIP_IK_KEYS or not eff.startswith("hand") or not isinstance(g, str) or g.count(":") != 1
                        or not _num(sl) or not 0.0 <= float(sl) <= 1.0 or not isinstance(v.get("turn", False), bool)
                        or not _num(v.get("elbow", 0.0))):
                    raise PoseError(f"{where}: ik.{eff} = {{ grip = \"<use>:<grip>\", slide = 0..1 }} (hands only)")
                if not _prop_ok(v.get("prop", {}), params):
                    raise PoseError(f"{where}: ik.{eff}.prop: {PROP_FORM}")
                if not isinstance(v.get("prop", t.get("prop")), dict):
                    raise PoseError(f"{where}: ik.{eff}: a grip target needs the pose's prop = {{ furniture, at, yaw }}")
                continue
            if not isinstance(v, dict) or set(v) != IK_KEYS or not all(_numx(x, params) for x in v.values()):
                raise PoseError(f"{where}: ik.{eff} must be {{ height = m, forward = m, side = m }} (all three)")
        prop = t.get("prop", {})
        if not _prop_ok(prop, params):
            raise PoseError(f"{where}: {PROP_FORM}")
        feet = t.get("feet")
        if not (feet is None or (isinstance(feet, str) and feet.startswith(("hub:", "pose:"))) or (
                isinstance(feet, dict) and set(feet) == {"l", "r"} and all(
                    isinstance(v, list) and len(v) in (3, 4) and all(_num(x) for x in v) for v in feet.values()))):
            raise PoseError(f"{where}: feet = {{ l = [x, z, yaw], r = [x, z, yaw, heel] }} or a hub: / pose: ref")
        look = t.get("look", [])
        if not isinstance(look, list) or len(look) not in (0, 3) or not all(_num(x) for x in look):
            raise PoseError(f"{where}: look = [x, y, z] (slot frame, m)")
        asserts = t.get("assert", {})
        if not isinstance(asserts, dict) or set(asserts) - assert_names():
            bad = sorted(set(asserts) - assert_names()) if isinstance(asserts, dict) else asserts
            raise PoseError(f"{where}: unknown asserts {bad} (known: <point>_<height|forward|side> for points "
                            f"{sorted(POINTS)}, and {sorted(EXTRA_ASSERTS)})")
        for k, v in asserts.items():
            if not (isinstance(v, list) and len(v) == 2 and all(_numx(x, params) for x in v)
                    and resolve(v[0], params) <= resolve(v[1], params)):
                raise PoseError(f"{where}: assert.{k} = {v!r}: expected [lo, hi] (numbers or param expressions)")
        furniture = t.get("furniture", "")
        contacts = t.get("contacts", {})
        if not isinstance(furniture, str) or not isinstance(contacts, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in contacts.items()):
            raise PoseError(f"{where}: furniture = \"<id>\" and contacts = {{ <body group> = \"<solid>\" | \"floor\" }}")
        at = t.get("at", "")
        if not isinstance(at, str) or (at and not furniture and not at.startswith("feet:")):
            raise PoseError(f"{where}: at = \"<spot>\" names a spot of the pose's furniture (or \"feet:<pose>\")")
        stance = t.get("stance", "")
        if not isinstance(stance, str) or (stance and not stance.startswith(("hub:", "pose:"))):
            raise PoseError(f"{where}: stance = {stance!r}: expected 'hub:<id>' or 'pose:<id>'")
        if contacts and not furniture:
            raise PoseError(f"{where}: contacts need a furniture (use furniture = \"none\" for the floor alone)")
        out[pid] = PoseDef(pid, s, dict(place), tuple(jl), {e: dict(v) for e, v in ik.items()},
                           {k: (v[0], v[1]) for k, v in asserts.items()}, src, {k: float(v) for k, v in params.items()},
                           furniture, dict(contacts), at, stance, feet, tuple(look), dict(prop))
    for p in out.values():  # pose -> pose references exist and never loop
        seen, cur = [p.id], p
        while cur.src.startswith("pose:"):
            nxt = cur.src[5:]
            if nxt not in out:
                raise PoseError(f"{src}: pose '{cur.id}': from = '{cur.src}': no such pose")
            if nxt in seen:
                raise PoseError(f"{src}: pose '{p.id}': pose sources loop ({' -> '.join(seen + [nxt])})")
            seen.append(nxt)
            cur = out[nxt]
    return out


def load_poses(path: Path = DEFAULT_POSES) -> dict[str, PoseDef]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise PoseError(f"{path}: cannot read poses: {e}") from e
    return parse_poses_text(text, str(path))


_default: dict[str, PoseDef] | None = None


def default_poses() -> dict[str, PoseDef]:
    """`recipes/poses.toml` and `recipes/poses-*.toml` as one table, loaded once (recipes that name no pose never load it)."""
    global _default
    if _default is None:
        files = [DEFAULT_POSES, *sorted(DEFAULT_POSES.parent.glob("poses-*.toml"))]
        _default = parse_poses_text("\n".join(p.read_text(encoding="utf-8") for p in files), " + ".join(p.name for p in files))
    return _default


# ---------------------------------------------------------------- geometry


def _ix(name: str) -> int:
    return soma.rest()["index"][name]


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    x, y, z = a
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rot_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Shortest-arc rotation taking direction `u` onto direction `v`."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    ax = np.cross(u, v)
    s = float(np.linalg.norm(ax))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        perp = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
        return axis_angle(perp, math.pi)
    return axis_angle(ax, math.atan2(s, c))


def euler_xyz_deg(x: float, y: float, z: float) -> np.ndarray:
    """M = Rx(x) Ry(y) Rz(z), degrees."""
    rx = axis_angle([1.0, 0.0, 0.0], math.radians(x))
    ry = axis_angle([0.0, 1.0, 0.0], math.radians(y))
    rz = axis_angle([0.0, 0.0, 1.0], math.radians(z))
    return rx @ ry @ rz


def positions(local: np.ndarray, root: np.ndarray) -> np.ndarray:
    """(77, 3) world joint positions (m) of one pose (T-pose-convention locals)."""
    return soma.world_positions(local[None], root[None])[0]


def heading(local: np.ndarray, root: np.ndarray, pos: np.ndarray | None = None) -> float:
    """Heading (rad, 0 = +Z, + toward +X) of one pose: (left hip - right hip) x up, made horizontal; a body on its
    side (hips stacked) uses the ankles-to-toes direction."""
    p = positions(local, root) if pos is None else pos
    lat = p[_ix("LeftLeg")] - p[_ix("RightLeg")]
    f = np.array([-lat[2], 0.0, lat[0]])  # lat x (0, 1, 0)
    if np.linalg.norm(f) < SIDE_FALLBACK * np.linalg.norm(lat):
        f = p[_ix("LeftToeBase")] + p[_ix("RightToeBase")] - p[_ix("LeftFoot")] - p[_ix("RightFoot")]
    return math.atan2(f[0], f[2])


def ankle_mean(local: np.ndarray, root: np.ndarray) -> np.ndarray:
    """XZ (m) of the midpoint between the two ankles."""
    p = positions(local, root)
    return 0.5 * (p[_ix("LeftFoot")] + p[_ix("RightFoot")])[[0, 2]]


def to_world(local_pt, pelvis_xz, head: float) -> np.ndarray:
    """Character-frame point (x = left, y = height, z = forward) -> world."""
    return soma.rot_y(head) @ np.asarray(local_pt, dtype=np.float64) + np.array([pelvis_xz[0], 0.0, pelvis_xz[1]])


def to_char(world_pts: np.ndarray, pelvis_xz, head: float) -> np.ndarray:
    """World points (..., 3) -> character frame (x = left, y = height, z = forward)."""
    d = np.asarray(world_pts, dtype=np.float64) - np.array([pelvis_xz[0], 0.0, pelvis_xz[1]])
    return d @ soma.rot_y(head)  # rot_y(h)^T applied to row vectors


def place(local: np.ndarray, root: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """`place = { x, z, yaw, y }`: turn about the vertical through the pelvis to heading `yaw` (deg), then put the pelvis
    at XZ (x, z) and height y (m). Keys left out keep the source's value."""
    local, root = local.copy(), root.astype(np.float64).copy()
    if "yaw" in spec:
        turn = math.radians(spec["yaw"]) - heading(local, root)
        local[0] = soma.rot_y(turn) @ local[0]
    if "x" in spec:
        root[0] = spec["x"]
    if "z" in spec:
        root[2] = spec["z"]
    if "y" in spec:
        root[1] = spec["y"]
    return local, root


def apply_joints(local: np.ndarray, joints) -> np.ndarray:
    local = local.copy()
    for name, (x, y, z) in joints:
        j = _ix(name)
        local[j] = local[j] @ euler_xyz_deg(x, y, z)
    return local


def two_bone_ik(local: np.ndarray, root: np.ndarray, chain: tuple[str, str, str], target: np.ndarray,
                hint: np.ndarray) -> tuple[np.ndarray, dict]:
    """Analytic two-bone IK: bend the mid joint so |end - upper| = |target - upper| (clamped to the limb's reach),
    then swing the upper joint so the end lands on the target. The end joint keeps its world rotation; joints above
    the upper joint are untouched. `hint` (world) = where the end should move when the limb is fully straight.
    Returns the new locals and {reach (|target - upper| / limb length), miss_cm}."""
    r = soma.rest()
    ia, ib, ic = (_ix(n) for n in chain)
    pa, pb = r["parents"][ia], r["parents"][ib]
    local = local.copy()
    g = soma.globals_from_locals(local[None])[0]
    p = positions(local, root)
    a, b, c = p[ia], p[ib], p[ic]
    lab, lcb = float(np.linalg.norm(b - a)), float(np.linalg.norm(c - b))
    want = float(np.linalg.norm(target - a))
    eps = 1e-4
    lat = min(max(want, abs(lab - lcb) + eps), lab + lcb - eps)
    u, v = a - b, c - b
    th0 = math.acos(float(np.clip(np.dot(u, v) / (lab * lcb), -1.0, 1.0)))
    th1 = math.acos(float(np.clip((lab * lab + lcb * lcb - lat * lat) / (2 * lab * lcb), -1.0, 1.0)))
    n = np.cross(u, v)
    if np.linalg.norm(n) > 1e-6:
        bend = axis_angle(n, th1 - th0)  # + opens the mid angle (v turns away from u)
    else:
        bend = axis_angle(np.cross(v, hint), th0 - th1)  # straight limb: v turns toward the hint
    g_end = g[ic].copy()
    gb = bend @ g[ib]
    local[ib] = g[pb].T @ gb if pb != ia else g[ia].T @ gb
    local[ic] = gb.T @ g_end
    p1 = positions(local, root)
    swing = rot_between(p1[ic] - a, target - a)
    ga = swing @ g[ia]
    local[ia] = (g[pa].T @ ga) if pa >= 0 else ga
    gb2 = ga @ local[ib]
    local[ic] = gb2.T @ g_end
    p2 = positions(local, root)
    return local, {"reach": round(want / (lab + lcb), 3), "miss_cm": round(float(np.linalg.norm(p2[ic] - target)) * 100, 2)}


def turn_hand(local: np.ndarray, root: np.ndarray, eff: str, palm: np.ndarray, elbow: float) -> tuple[np.ndarray, float]:
    """Swivels the elbow `elbow` deg (+ outward) about the shoulder-wrist line, then turns the hand so its palm frame is
    `palm` (world). The turn about the forearm goes to the forearm (pronation), the rest to the wrist; returned: how far
    the wrist itself bends, deg. T pose: fingers along the arm, palm down, thumb forward."""
    ia, ib, ic = (_ix(n) for n in IK_CHAINS[eff])
    out = 1.0 if eff.endswith("_l") else -1.0  # the arm's direction on X in the T pose (+X is the body's left)
    # Columns: the right hand's +X is its thumb side; the left hand's frame is its mirror, +X the little finger side.
    t = np.array([[0.0, out, 0.0], [0.0, 0.0, -1.0], [-out, 0.0, 0.0]])
    local = local.copy()
    parents = soma.rest()["parents"]
    p, g = positions(local, root), soma.globals_from_locals(local[None])[0]
    if elbow:
        axis = p[ic] - p[ia]
        ga = axis_angle(axis, math.radians(elbow) * out) @ g[ia]
        local[ia] = g[parents[ia]].T @ ga
        g, p = soma.globals_from_locals(local[None])[0], positions(local, root)
    want = palm @ t.T
    arm = np.array([out, 0.0, 0.0])  # the forearm's own axis in its frame
    q = soma.mat_to_quat((g[ib].T @ want)[None])[0]  # x, y, z, w of the hand in the forearm's frame
    ang = 2.0 * math.atan2(float(np.dot(q[:3], arm)), float(q[3]))
    ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
    twist = axis_angle(arm, ang)
    local[ib] = local[ib] @ twist
    local[ic] = (g[ib] @ twist).T @ want
    bend = math.degrees(math.acos(float(np.clip((np.trace(local[ic]) - 1.0) / 2.0, -1.0, 1.0))))
    return local, round(bend, 1)


def flat_foot(side: str, yaw: float, heel: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The foot's global rotation with its toes at `yaw` (deg) and its heel raised `heel` (deg) about the ball, and the
    toe joint's local rotation that keeps the toes flat. SOMA's T pose stands with flat feet, toes along +Z."""
    return soma.rot_y(math.radians(yaw)) @ axis_angle([1.0, 0.0, 0.0], math.radians(heel)), axis_angle([1.0, 0.0, 0.0], -math.radians(heel))


FOOT_JOINTS = {"foot_l": ("LeftFoot", "LeftToeBase"), "foot_r": ("RightFoot", "RightToeBase")}
BALL_HEIGHT = 0.02  # the toe joint over the floor, standing (body.toml: Kimodo's stand.idle hub)


def foot_state(local: np.ndarray, root: np.ndarray, eff: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where a foot is: the ball (toe joint) position, the foot's global rotation, the toe's local rotation."""
    ankle, toe = (_ix(n) for n in FOOT_JOINTS[eff])
    return positions(local, root)[toe], soma.globals_from_locals(local[None])[0][ankle], local[toe].copy()


def put_foot(local: np.ndarray, root: np.ndarray, eff: str, state, knee: bool = False) -> tuple[np.ndarray, dict]:
    """IK the leg so the foot is at `foot_state` `state`; `knee` also swivels the knee over the toes."""
    ball, rot, toe_rot = state
    ankle, toe = (_ix(n) for n in FOOT_JOINTS[eff])
    target = ball - rot @ soma.bone_offsets("tpose")[toe]
    fwd = rot @ np.array([0.0, 0.0, 1.0])
    local, rep = two_bone_ik(local, root, IK_CHAINS[eff], target, -fwd)
    parents = soma.rest()["parents"]
    if knee:
        ia, ib = _ix(IK_CHAINS[eff][0]), _ix(IK_CHAINS[eff][1])
        p, g = positions(local, root), soma.globals_from_locals(local[None])[0]
        ax = p[ankle] - p[ia]
        ax = ax / np.linalg.norm(ax)
        k, w = (v - ax * np.dot(v, ax) for v in (p[ib] - p[ia], fwd))
        if min(np.linalg.norm(k), np.linalg.norm(w)) > 1e-3:
            a = math.atan2(float(np.dot(np.cross(k, w), ax)), float(np.dot(k, w)))
            local[ia] = g[parents[ia]].T @ axis_angle(ax, a) @ g[ia]
    local[ankle] = soma.globals_from_locals(local[None])[0][parents[ankle]].T @ rot
    local[toe] = toe_rot
    return local, rep


FINGER_DEG = (0.0, 60.0, 70.0, 45.0)  # flexion of finger joints 1-4 at curl 1 (joint 1 is the palm bone); thumb below
THUMB_DEG = (15.0, 25.0, 25.0)
LOOK_SHARE, LOOK_MAX_DEG = 0.5, 35.0  # the eyes do the rest of a look (Guess)


def curl_hand(local: np.ndarray, eff: str, curl: float) -> np.ndarray:
    """Close the fingers by `curl` (0 flat, 1 a fist round a handle). T pose: fingers along the arm, palm down."""
    local = local.copy()
    name, out = ("Left", 1.0) if eff.endswith("_l") else ("Right", -1.0)
    for f in ("Index", "Middle", "Ring", "Pinky"):
        for i, deg in enumerate(FINGER_DEG):
            local[_ix(f"{name}Hand{f}{i + 1}")] = axis_angle([0.0, 0.0, -out], math.radians(deg * curl))
    for i, deg in enumerate(THUMB_DEG):
        local[_ix(f"{name}HandThumb{i + 1}")] = axis_angle([0.0, out, 0.0], math.radians(deg * curl))
    return local


def look_at(local: np.ndarray, root: np.ndarray, point) -> np.ndarray:
    """Turn Neck1 and Head, half each, toward `point` (LOOK_SHARE of the way, at most LOOK_MAX_DEG)."""
    head = _ix("Head")
    g, p = soma.globals_from_locals(local[None])[0], positions(local, root)
    v = _rotvec1(rot_between(g[head] @ np.array([0.0, 0.0, 1.0]), np.asarray(point, float) - p[head])) * LOOK_SHARE
    n = float(np.linalg.norm(v))
    if n > 1e-6:
        v = v * min(1.0, math.radians(LOOK_MAX_DEG) / n)
        half = axis_angle(v, float(np.linalg.norm(v)) / 2)
        local = local.copy()
        for j in (_ix("Neck1"), head):
            par = soma.globals_from_locals(local[None])[0][soma.rest()["parents"][j]]
            local[j] = par.T @ half @ par @ local[j]
    return local


def _rotvec1(m: np.ndarray) -> np.ndarray:
    q = soma.mat_to_quat(m[None])[0]
    n = float(np.linalg.norm(q[:3]))
    return np.zeros(3) if n < 1e-9 else q[:3] / n * 2.0 * math.atan2(n, float(q[3]))


@dataclass(frozen=True)
class Hold:
    """A hand on a prop: the grip, the prop's box and its frame (slot) in this pose."""
    prop: str
    use: str
    grip: str
    side: str
    lo: object
    hi: object
    frame: object  # objectuse.Frame


# ---------------------------------------------------------------- measures and asserts


def measure(local: np.ndarray, root: np.ndarray, exact: bool = False) -> dict:
    """Every assert value of one pose (character frame, m and deg) + the lowest joint's name. Rounded for tables;
    `exact` keeps full precision (the fitter differentiates them)."""
    rnd = (lambda v, _n: v) if exact else round
    p = positions(local, root)
    h = heading(local, root, p)
    pxz = (root[0], root[2])
    out: dict = {"heading_deg": rnd(math.degrees(h), 2)}
    for name, joint in POINTS.items():
        x, y, z = to_char(p[_ix(joint)], pxz, h)
        side = x if not name.endswith("_r") else -x
        out[f"{name}_height"], out[f"{name}_forward"], out[f"{name}_side"] = (rnd(float(y), 4), rnd(float(z), 4),
                                                                              rnd(float(side), 4))
    body = [_ix(n) for n in BODY]
    k = int(np.argmin(p[body, 1]))
    out["lowest"], out["lowest_joint"] = rnd(float(p[body[k], 1]), 4), BODY[k]
    trunk = p[_ix("Neck1")] - p[_ix("Hips")]
    out["trunk_pitch_deg"] = rnd(math.degrees(math.acos(float(np.clip(trunk[1] / np.linalg.norm(trunk), -1, 1)))), 2)
    return out


def check_asserts(values: dict, asserts: dict) -> dict[str, dict]:
    """name -> {value, lo, hi, ok}."""
    return {k: {"value": values[k], "lo": lo, "hi": hi, "ok": lo <= values[k] <= hi} for k, (lo, hi) in asserts.items()}


# ---------------------------------------------------------------- resolve


@dataclass
class BuiltPose:
    id: str
    local: np.ndarray  # (77, 3, 3) T-pose-convention locals
    root: np.ndarray  # (3,) pelvis, m
    source: dict  # {"path", "frame"} of the take frame at the bottom of the chain
    hub: str | None  # the hub this pose still is (a hub only placed, never pushed), else None
    ik: dict  # effector -> {reach, miss_cm}
    values: dict  # measure()
    asserts: dict  # check_asserts()
    fit: object = None  # fit.FitReport when the pose was fitted (MQ22)


class PoseBook:
    """Builds poses on demand (cached): `hub:` sources from the hub table, `clip:` paths and hub sources resolve
    against `root` (the run's --hub-root)."""

    def __init__(self, root: Path | None, poses: dict[str, PoseDef] | None = None, hubs=None):
        self.root = root
        self._poses = poses
        self._hubs = hubs
        self._built: dict[str, BuiltPose] = {}

    @property
    def poses(self) -> dict[str, PoseDef]:
        if self._poses is None:
            self._poses = default_poses()
        return self._poses

    @property
    def hubs(self):
        if self._hubs is None:
            self._hubs = default_hubs()
        return self._hubs

    def _path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (Path(self.root) if self.root is not None else Path.cwd()) / q

    def frame(self, src: str) -> tuple[np.ndarray, np.ndarray, dict, str | None]:
        """A pose source -> (locals, root, take frame, hub id it still is)."""
        if src.startswith("pose:"):
            b = self.build(src[5:])
            return b.local, b.root, b.source, b.hub
        if src.startswith("hub:"):
            hid = src[4:]
            try:
                hub = self.hubs[hid]
            except (KeyError, HubError) as e:
                raise PoseError(f"no hub '{hid}'") from e
            path, k = self._path(hub.source), hub.frame
        else:
            path_s, _, at = src[5:].rpartition("#")
            path, k, hid = self._path(path_s), int(at), None
        if not path.exists():
            raise PoseError(f"{src}: {path} not found (relative paths resolve against --hub-root)")
        local, root, _rest, _fps = soma.read_soma_bvh(path)
        if not 0 <= k < len(local):
            raise PoseError(f"{src}: frame {k} outside the take ({len(local)} frames)")
        return local[k].copy(), root[k].astype(np.float64).copy(), {"path": str(path), "frame": k}, hid

    def _from_base(self, src: str, base: int, local: np.ndarray, root: np.ndarray, pl: dict) -> dict:
        """`place.base`: x, z and yaw are those of the take's frame `base`; this frame keeps its own offset and turn from it,
        so the poses of one stroke keep the take's weight shift."""
        if not src.startswith("clip:"):
            raise PoseError("place.base is a frame of the pose's own `clip:` source")
        bl, br, _, _ = self.frame(f"{src.rpartition('#')[0]}#{base}")
        h, yaw = heading(bl, br), math.radians(pl.get("yaw", math.degrees(heading(bl, br))))
        x, _, z = soma.rot_y(yaw - h) @ (root - br)
        return {**pl, "x": pl.get("x", br[0]) + x, "z": pl.get("z", br[2]) + z, "yaw": math.degrees(yaw + heading(local, root) - h)}

    def _solids(self, fid: str, prm: dict, key: str) -> dict:
        """The furniture's boxes with the pose's parameters ('none' = the floor alone)."""
        if fid == "none":
            return {}
        fur = fitmod.default_furniture()
        if fid not in fur:
            raise PoseError(f"pose '{key}': no furniture '{fid}' (have {sorted(fur)})")
        try:
            return fitmod.resolve_solids(fur[fid], prm, resolve)
        except (fitmod.FitError, PoseError) as e:
            raise PoseError(f"pose '{key}': {e}") from e

    def source_path(self, pid: str) -> Path:
        """The take file at the bottom of a pose's chain (for the sample-data refusal), without building it."""
        d = self.poses[split_ref(pid)[0]]
        while d.src.startswith("pose:"):
            d = self.poses[d.src[5:]]
        if d.src.startswith("hub:"):
            return self._path(self.hubs[d.src[4:]].source)
        return self._path(d.src[5:].rpartition("#")[0])

    def _stance(self, local: np.ndarray, root: np.ndarray, src: str, key: str,
                solids: dict) -> tuple[np.ndarray, dict]:
        """BG-193 "feet stay on the hub stance": IK each foot so the two ankles sit as they do in `src` (their offsets
        from their mean, in its heading frame) about this pose's own ankle mean and heading, at this pose's ankle
        heights. A standing pose placed `at = "feet:<this pose>"` then has both feet where this one has them, so a
        piece between the two never slides a foot (the cook's foot lock rejects a piece whose planted foot ends
        elsewhere). When the standing pose would stand in the furniture (`solids`: this pose's, else its chain's), the
        shared feet move along the heading, the smaller way, until it clears (the counter lean's feet are under the
        top's edge)."""
        try:
            sl, sr, _, _ = self.frame(src)
        except PoseError as e:
            raise PoseError(f"pose '{key}': stance = '{src}': {e}") from e
        sp, sh = positions(sl, sr), heading(sl, sr)
        mean = 0.5 * (sp[_ix("LeftFoot")] + sp[_ix("RightFoot")])
        off = {e: to_char(sp[_ix(IK_CHAINS[e][2])], (mean[0], mean[2]), sh) for e in ("foot_l", "foot_r")}
        p, h = positions(local, root), heading(local, root)
        m = ankle_mean(local, root)
        m = self._clear(sl, sr, h, m, solids)
        out = {}
        for eff, o in off.items():
            target = to_world((o[0], 0.0, o[2]), m, h)
            target[1] = p[_ix(IK_CHAINS[eff][2])][1]
            hint = soma.rot_y(h) @ np.array(STRAIGHT_HINT["foot"])
            local, out[eff] = two_bone_ik(local, root, IK_CHAINS[eff], target, hint)
        return local, out

    def _clear(self, sl: np.ndarray, sr: np.ndarray, h: float, m: np.ndarray, solids: dict) -> np.ndarray:
        """The ankle mean nearest `m` along heading `h` (steps of CLEAR_STEP_M, both ways, up to CLEAR_MAX_M) where the
        standing pose (sl, sr) placed on it, facing `h`, has no capsule in `solids`."""
        if not solids:
            return m
        body = fitmod.default_body()
        sl, sr = place(sl, sr, {"yaw": math.degrees(h)})
        base = ankle_mean(sl, sr)
        fwd = np.array([math.sin(h), math.cos(h)])

        def pen(at: np.ndarray) -> float:
            r = sr.copy()
            r[[0, 2]] += at - base
            pts, rad, _ = fitmod.samples(positions(sl, r), soma.globals_from_locals(sl[None])[0], body)
            return max(float(np.max(rad - fitmod.sd_solid(pts, b))) for b in solids.values())

        for k in range(round(CLEAR_MAX_M / CLEAR_STEP_M) + 1):
            for sign in (-1.0, 1.0):
                at = m + sign * k * CLEAR_STEP_M * fwd
                if pen(at) <= 0.0:
                    return at
        return m

    def _chain_solids(self, d: PoseDef, prm: dict, key: str) -> dict:
        """The furniture boxes of this pose, else of the nearest pose up its `from` chain ({} when none)."""
        cur = d
        while not cur.furniture and cur.src.startswith("pose:"):
            cur = self.poses[split_ref(cur.src[5:])[0]]
        return self._solids(cur.furniture, prm, key) if cur.furniture else {}

    def hold(self, d: PoseDef, t: dict, eff: str, prm: dict, key: str) -> Hold:
        """The grip of one hand of a pose as a `Hold`."""
        from . import objectuse
        use, _, grip = t["grip"].partition(":")
        pp = t.get("prop") or d.prop
        at = np.array([resolve(x, prm) for x in pp.get("at", [0.0, 0.0, 0.0])])
        side = "left" if eff.endswith("_l") else "right"
        try:
            if "tool" in pp:
                tools = objectuse.load_tools()
                if pp["tool"] not in tools:
                    raise PoseError(f"pose '{key}': no tool '{pp['tool']}' in tools.toml (have {sorted(tools)})")
                r = objectuse.basis([resolve(x, prm) for x in pp.get("up", [0, 1, 0])], [resolve(x, prm) for x in pp.get("front", [0, 0, 1])])
                lo, hi = (np.array(tools[pp["tool"]][k], float) for k in ("min", "max"))
                return Hold(pp["tool"], use, grip, side, lo, hi, objectuse.Frame(at, r))
            fur = fitmod.default_furniture().get(pp["furniture"])
            if fur is None:
                raise PoseError(f"pose '{key}': prop furniture '{pp['furniture']}' not in furniture.toml")
            solids = fitmod.resolve_solids(fur, {**fur.params, **pp.get("params", {})}, resolve)
            lo, hi = np.min([a for a, _ in solids.values()], axis=0), np.max([b for _, b in solids.values()], axis=0)
            return Hold(pp["furniture"], use, grip, side, lo, hi,
                        objectuse.Frame(at, objectuse.yaw_tilt(float(pp.get("yaw", 0.0)), float(pp.get("tilt", 0.0)))))
        except (objectuse.ObjectUseError, fitmod.FitError) as e:
            raise PoseError(f"pose '{key}': ik.{eff}: {e}") from e

    def holds(self, ref: str) -> dict[str, Hold]:
        """effector -> `Hold` for every hand a pose puts on a prop with its rotation."""
        pid, over = split_ref(ref)
        d = self.poses[pid]
        prm = {**d.params, **over}
        return {e: self.hold(d, t, e, prm, pid) for e, t in d.ik.items() if "grip" in t and _turns(d, t)}

    def grip_target(self, d: PoseDef, t: dict, eff: str, prm: dict, root: np.ndarray, key: str):
        """World (slot frame) wrist target of a grip IK (module docs, 4.) and, with `turn`, the palm's rotation."""
        from . import objectuse
        use, _, grip = t["grip"].partition(":")
        if _turns(d, t):
            h = self.hold(d, t, eff, prm, key)
            try:
                return objectuse.from_env().grip_on(h.use, h.grip, h.side, h.lo, h.hi, h.frame)
            except objectuse.ObjectUseError as e:
                raise PoseError(f"pose '{key}': ik.{eff}: {e}") from e
        pp = t.get("prop") or d.prop
        fur = fitmod.default_furniture().get(pp["furniture"])
        if fur is None:
            raise PoseError(f"pose '{key}': prop furniture '{pp['furniture']}' not in furniture.toml")
        try:
            solids = fitmod.resolve_solids(fur, {**fur.params, **pp.get("params", {})}, resolve)
            lo = np.min([a for a, _ in solids.values()], axis=0)
            hi = np.max([b for _, b in solids.values()], axis=0)
            at = [resolve(x, prm) for x in pp.get("at", [0.0, 0.0, 0.0])]
            return objectuse.from_env().wrist_in_slot(
                use, grip, "left" if eff.endswith("_l") else "right", lo, hi, at, float(pp.get("yaw", 0.0)),
                float(t.get("slide", 0.0)), holder=np.array([root[0], 0.0, root[2]])), None
        except (objectuse.ObjectUseError, fitmod.FitError) as e:
            raise PoseError(f"pose '{key}': ik.{eff}: {e}") from e

    def build(self, ref: str) -> BuiltPose:
        """Build `<pose id>[@name=<m>,...]`: parameters override the pose's defaults (and pass down a pose chain)."""
        pid, over = split_ref(ref)
        if pid not in self.poses:
            raise PoseError(f"no pose '{pid}' (poses: {sorted(self.poses)})")
        d = self.poses[pid]
        if set(over) - set(d.params):
            raise PoseError(f"pose '{pid}': unknown parameters {sorted(set(over) - set(d.params))} (has {sorted(d.params)})")
        prm = {**d.params, **over}
        key = join_ref(pid, over)
        if key in self._built:
            return self._built[key]
        src = d.src
        if src.startswith("pose:"):  # the chain gets the same values for the parameters it shares
            parent = self.poses.get(split_ref(src[5:])[0])
            src = "pose:" + join_ref(src[5:], {k: v for k, v in prm.items() if parent and k in parent.params})
        try:
            local, root, source, hub = self.frame(src)
            pl = {k: resolve(v, prm) for k, v in d.place.items()}
            if "base" in pl:
                pl = self._from_base(src, int(pl.pop("base")), local, root, pl)
            iks = {e: {k: resolve(x, prm) for k, x in t.items()} for e, t in d.ik.items() if "grip" not in t}
            grips = {e: t for e, t in d.ik.items() if "grip" in t}
            asserts = {k: (resolve(a, prm), resolve(b, prm)) for k, (a, b) in d.asserts.items()}
        except PoseError as e:
            raise PoseError(f"pose '{key}': {e}") from e
        solids = {}
        on_feet = d.at.startswith("feet:")
        if d.furniture:
            solids = self._solids(d.furniture, prm, key)
            first = next(iter(d.contacts.values()), None)
            if on_feet:
                pass  # placed below, on the other pose's feet
            elif d.at:
                fur = fitmod.default_furniture().get(d.furniture)
                if fur is None or d.at not in fur.spots:
                    raise PoseError(f"pose '{key}': furniture '{d.furniture}' has no spot '{d.at}' "
                                    f"(spots: {sorted(fur.spots) if fur else []})")
                fprm = {**fur.params, **{k: v for k, v in prm.items() if k in fur.params}}
                for k, v in fur.spots[d.at].items():
                    pl.setdefault(k, resolve(v, fprm))
            elif first in solids:  # start with the pelvis over the first contact's solid
                lo, hi = solids[first]
                pl.setdefault("x", float(lo[0] + hi[0]) / 2)
                pl.setdefault("z", float(lo[2] + hi[2]) / 2)
        if on_feet:  # BG-193: stand where that pose's feet are, facing its way (its feet never slide between the two)
            try:
                other = self.build(d.at[5:])
            except PoseError as e:
                raise PoseError(f"pose '{key}': at = '{d.at}': {e}") from e
            pl.setdefault("yaw", math.degrees(heading(other.local, other.root)))
            local, root = place(local, root, {"yaw": pl["yaw"]})
            shift = ankle_mean(other.local, other.root) - ankle_mean(local, root)
            pl.setdefault("x", float(root[0] + shift[0]))
            pl.setdefault("z", float(root[2] + shift[1]))
        local, root = place(local, root, pl)
        local = apply_joints(local, d.joints)
        ik = {}
        if iks:
            h = heading(local, root)
            for eff, t in iks.items():
                side = t["side"] if eff.endswith("_l") else -t["side"]
                target = to_world((side, t["height"], t["forward"]), (root[0], root[2]), h)
                hint = soma.rot_y(h) @ np.array(STRAIGHT_HINT[eff.split("_")[0]])
                local, ik[eff] = two_bone_ik(local, root, IK_CHAINS[eff], target, hint)
        report = None
        if d.furniture:
            try:
                if "y" not in pl:
                    root = fitmod.settle(local, root, solids, d.contacts)
                local, root, report = fitmod.fit(local, root, solids, d.contacts, asserts, measure)
            except fitmod.FitError as e:
                raise PoseError(f"pose '{key}': {e}") from e
        if d.stance:
            local, stance_ik = self._stance(local, root, d.stance, key, solids or self._chain_solids(d, prm, key))
            ik.update(stance_ik)
        if d.feet:
            src = self.frame(d.feet) if isinstance(d.feet, str) else None
            for eff in FOOT_JOINTS:
                if src:
                    state = foot_state(src[0], src[1], eff)
                else:
                    x, z, yaw, *heel = d.feet[eff[-1]]
                    rot, toe = flat_foot(eff[-1], yaw, *heel)
                    state = (np.array([x, BALL_HEIGHT, z]), rot, toe)
                local, ik[eff] = put_foot(local, root, eff, state, knee=not src)
        if grips:
            h = heading(local, root)
            for eff, t in grips.items():
                target, palm = self.grip_target(d, t, eff, prm, root, key)
                hint = soma.rot_y(h) @ np.array(STRAIGHT_HINT["hand"])
                local, ik[eff] = two_bone_ik(local, root, IK_CHAINS[eff], target, hint)
                if palm is not None:
                    local, ik[eff]["wrist_deg"] = turn_hand(local, root, eff, palm, float(t.get("elbow", 0.0)))
                if "tool" in (t.get("prop") or d.prop):
                    from . import objectuse
                    use, _, grip = t["grip"].partition(":")
                    local = curl_hand(local, eff, float(objectuse.from_env().grip(use, grip).get("curl", 0.9)))
        if d.look:
            local = look_at(local, root, d.look)
        values = measure(local, root)
        kept = not (d.joints or d.ik or d.stance or d.feet or d.look) and (report is None or report.unchanged)  # placed and a no-op fit: still the hub
        b = BuiltPose(key, local, root, source, hub if kept else None, ik, values, check_asserts(values, asserts),
                      report)
        self._built[key] = b
        return b


# ---------------------------------------------------------------- command


STILL_FRAMES = 30  # a still BVH holds the pose 1 s at 30 Hz, so clip-preview can show it (format, not a tunable)


def fit_cell(r) -> str:
    """One table cell for a fit report: penetration before -> after, contact gaps, how far it moved."""
    if r is None:
        return "-"
    gaps = " ".join(f"{g} {c:+.1f}" for g, c in r.contacts_cm.items())
    turns = ", ".join(f"{j} {t:.0f}" for j, t in sorted(r.turns_deg.items(), key=lambda kv: -kv[1])[:4])
    return (f"pen {r.pen0_cm:.1f}->{r.pen_cm:.1f} cm ({r.pen_where}); contact cm {gaps}; root {r.root_cm:.0f} cm; "
            f"turns deg {turns or '-'}; {r.iters} it")


def table(built: list[BuiltPose]) -> list[str]:
    rows = ["| pose | hub | pelvis h | heading | lowest (joint) | trunk pitch | ik reach / miss cm | fit | asserts |",
            "|---|---|---|---|---|---|---|---|---|"]
    for b in built:
        v = b.values
        ik = ", ".join(f"{e} {r['reach']:.2f}/{r['miss_cm']:.1f}" for e, r in b.ik.items()) or "-"
        bad = [f"{k} {a['value']:.3f} not in [{a['lo']:g}, {a['hi']:g}]" for k, a in b.asserts.items() if not a["ok"]]
        ok = f"{len(b.asserts) - len(bad)}/{len(b.asserts)} ok" + ("; FLAG " + "; ".join(bad) if bad else "")
        rows.append(f"| {b.id} | {b.hub or '-'} | {v['pelvis_height']:.3f} | {v['heading_deg']:.0f} | "
                    f"{v['lowest']:.3f} ({v['lowest_joint']}) | {v['trunk_pitch_deg']:.0f} | {ik} | {fit_cell(b.fit)} | {ok} |")
    return rows


def cmd_poses(args) -> int:
    root = Path(args.hub_root) if args.hub_root else None
    defs = load_poses(Path(args.poses)) if args.poses else default_poses()
    book = PoseBook(root, defs)
    ids = args.ids or sorted(defs)
    built = [book.build(i) for i in ids]
    print("\n".join(table(built)))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for b in built:
            soma.write_bvh(out / f"{b.id}.bvh", np.repeat(b.local[None], STILL_FRAMES, 0),
                           np.repeat(b.root[None], STILL_FRAMES, 0), 30.0)
        print(f"[motiongen poses] {len(built)} still BVHs ({STILL_FRAMES} frames each) in {out}")
    return 1 if args.strict and any(not a["ok"] for b in built for a in b.asserts.values()) else 0


def assert_score(values: dict, asserts: dict) -> float:
    """How far a pose's measures fall outside assert ranges: sum of the misses, each over its range width (a range
    of width w missed by w scores 1; inside = 0). Lengths and degrees mix through the widths."""
    sc = 0.0
    for k, (lo, hi) in asserts.items():
        v = values[k]
        sc += max(lo - v, v - hi, 0.0) / max(hi - lo, 1e-6)
    return sc


def mine(paths: list[Path], asserts: dict, top: int, stride: int = 1) -> list[dict]:
    """Every `stride`-th frame of the given SOMA-77 takes, scored against `asserts` (`assert_score`); the `top` best
    frames, at most one per take and the best first. A rejected take often holds one good frame (motion-quality.md
    "Pose mining")."""
    best: dict[str, dict] = {}
    for path in paths:
        try:
            local, root, _rest, _fps = soma.read_soma_bvh(path)
        except Exception as e:  # not a SOMA-77 take: skip, say so
            print(f"[motiongen mine] skip {path}: {e}")
            continue
        for k in range(0, len(local), stride):
            v = measure(local[k], root[k])
            sc = assert_score(v, asserts)
            if str(path) not in best or sc < best[str(path)]["score"]:
                best[str(path)] = {"path": str(path), "frame": k, "score": round(sc, 4), "values": v}
    return sorted(best.values(), key=lambda r: r["score"])[:top]


def _parse_assert_arg(text: str) -> tuple[str, tuple[float, float]]:
    name, _, rng = text.partition("=")
    lo, _, hi = rng.partition(",")
    if name not in assert_names() or not lo or not hi:
        raise PoseError(f"--assert {text!r}: expected <name>=<lo>,<hi> with a name among {sorted(assert_names())}")
    return name, (float(lo), float(hi))


def cmd_mine(args) -> int:
    asserts: dict = {}
    if args.pose:
        defs = load_poses(Path(args.poses)) if args.poses else default_poses()
        if args.pose not in defs:
            raise PoseError(f"no pose '{args.pose}'")
        asserts.update(defs[args.pose].asserts)
    for a in args.assert_ or []:
        k, v = _parse_assert_arg(a)
        asserts[k] = v
    if not asserts:
        raise PoseError("give --pose <id> (its asserts) and/or --assert <name>=<lo>,<hi>")
    paths = sorted(p for d in args.dirs for p in Path(d).rglob("*.bvh") if not p.parent.name.startswith("_"))
    rows = mine(paths, asserts, args.top, args.stride)
    names = list(asserts)
    print(f"[motiongen mine] {len(paths)} takes, asserts {', '.join(f'{k} [{lo:g}, {hi:g}]' for k, (lo, hi) in asserts.items())}")
    print("| score | take#frame | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * len(names))
    for r in rows:
        print(f"| {r['score']:.3f} | {Path(r['path']).name}#{r['frame']} | "
              + " | ".join(f"{r['values'][k]:.3f}" for k in names) + " |")
    if rows:
        print(f"best as a pose source: from = \"clip:{rows[0]['path']}#{rows[0]['frame']}\"")
    return 0


def add_parser(sub) -> None:
    m = sub.add_parser("mine", help="find the frames of existing takes that best fit a pose's asserts (MQ10a)")
    m.add_argument("dirs", nargs="+", help="folders searched for SOMA-77 takes (*.bvh; folders starting with _ skipped)")
    m.add_argument("--pose", help="use this pose's asserts (poses.toml)")
    m.add_argument("--assert", dest="assert_", action="append", help="<name>=<lo>,<hi> (repeatable; adds to --pose)")
    m.add_argument("--poses", help="poses TOML (default motiongen/recipes/poses.toml)")
    m.add_argument("--top", type=int, default=10, help="frames printed (one per take, best first)")
    m.add_argument("--stride", type=int, default=2, help="look at every n-th frame (speed)")
    m.set_defaults(fn=cmd_mine)
    p = sub.add_parser("poses", help="build key poses (poses.toml), print their measures and asserts (MQ10a)")
    p.add_argument("ids", nargs="*", help="pose ids (default: all)")
    p.add_argument("--poses", help="poses TOML (default motiongen/recipes/poses.toml)")
    p.add_argument("--hub-root", help="root that relative take paths resolve against (default: cwd)")
    p.add_argument("--out", help="write each pose as a still SOMA-77 BVH here (for clip-preview)")
    p.add_argument("--strict", action="store_true", help="exit 1 when an assert fails")
    p.set_defaults(fn=cmd_poses)
