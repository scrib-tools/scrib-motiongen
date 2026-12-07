# SPDX-License-Identifier: GPL-3.0-or-later
"""Link recipes (MG8): `[[link]]` and `[[loop_seam]]` tables -> MotionBricks link jobs. Pure Python (no GPU).

A link is one MotionBricks in-betweening from a context pose (the last 4 frames up to `from`) to a target pose (the
first `target_poses` frames from `to`); a loop seam links a clip's end back to its own start; a hub loop (AN26a) is a
loop take made exact on a hub: link hub -> clip start, the clip, link clip end -> the same hub, joined in one take; a
pose piece (MQ10b) chains one segment per key through 2+ key poses (`pose:` from `recipes/poses.toml`, hubs or clip
frames), with holds. Format: README "link".
Pose sources are hubs (`recipes/hubs.toml`) or kept SOMA-77 takes; poses from MotionBricks' bundled BONES samples are
refused (NVIDIA Sample Data Evaluation License: evaluation only, no distributed derivatives).
"""

from __future__ import annotations

import fnmatch
import importlib.util
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hubs import Hub, HubError, default_hubs
from .poses import PoseBook, PoseError, default_poses, join_ref, resolve, split_ref
from .recipe import ID_RE, RecipeError

MB_FPS = 30  # MotionBricks SOMA model space (30 Hz)
POSES_PER_TOKEN = 4  # model contract: a token holds 4 poses
MIN_TOKENS, MAX_TOKENS = 6, 16  # model contract (`MODEL_MIN/MAX_TOKEN_COUNT`)
TRIM_FRAMES = 6  # engine drops 3 boundary frames at each end: valid frames = 4 * tokens - 6
DEFAULT_TOKENS = (8, 14)  # MotionBricksInferenceConfig default `allowed_token_counts`
SEAM_TOKENS = 6  # loop seams: shortest link (18 frames), the AN13 spike setting
LINK_KEYS = {"id", "from", "to", "tokens", "seconds", "placement", "target_poses", "variants", "notes"}
SEAM_KEYS = {"id", "clip", "tokens", "seconds", "target_poses", "variants", "notes"}
HUB_LOOP_KEYS = {"id", "hub", "clip", "tokens", "seconds", "target_poses", "variants", "notes"}
HUB_LOOP_TOKENS = (6, 10)  # hub loops: two short links (hub -> clip start, clip end -> hub), the model picks
VARIANT_KEYS = {"tokens", "seconds", "placement", "target_poses"}
PIECE_KEYS = {"id", "keys", "params", "variants", "solids", "furniture", "target_poses", "notes"}
PIECE_KEY_KEYS = {"pose", "name", "tokens", "seconds", "hold_s", "placement"}
PIECE_VARIANT_KEYS = {"tokens", "seconds"}
PIECE_PLACEMENTS = ("pose", "feet", "root")  # pose = the key where its source puts it (a placed pose: the slot frame)
MOVE_KEYS = {"id", "enter", "loop", "exit", "act", "params", "variants", "solids", "furniture", "in_place", "notes"}
MOVE_KEY_KEYS = PIECE_KEY_KEYS - {"placement"} | {"play_s", "hit", "event", "arc", "step", "flow", "shake"}
MOVE_VARIANT_KEYS = {"pace", "poses", "play_s", "shake", "notes"}
NAME_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 _.-]*$")
PLACEMENTS = ("feet", "root")
CLIP_RE = re.compile(r"^clip:(?P<path>.+?)#(?P<at>start|end|\d+)$")
BONES_NAME_RE = re.compile(r"__A\d+(_M)?\.bvh$", re.IGNORECASE)  # BONES-SEED take naming (`..._001__A549.bvh`)
DEFAULT_MB_ROOT = Path(r"C:\mbtest\motionbricks")


def link_frames(tokens: int) -> int:
    return POSES_PER_TOKEN * tokens - TRIM_FRAMES


def motionbricks_roots() -> list[Path]:
    """MotionBricks checkouts whose sample folders are refused: $MOTIONGEN_MOTIONBRICKS, the importable package's
    repo, and the default clone."""
    roots = [Path(os.environ["MOTIONGEN_MOTIONBRICKS"])] if os.environ.get("MOTIONGEN_MOTIONBRICKS") else []
    try:
        spec = importlib.util.find_spec("motionbricks")
        if spec and spec.origin:
            roots.append(Path(spec.origin).resolve().parents[1])
    except (ImportError, ValueError):
        pass
    roots.append(DEFAULT_MB_ROOT)
    return roots


def refuse_sample(path: Path, where: str) -> None:
    """Raise if `path` is a MotionBricks sample motion (evaluation-only BONES data, AN13 §5)."""
    p = Path(os.path.abspath(path))
    for root in motionbricks_roots():
        for sub in ("assets/motions", "motionbricks/assets/motions"):
            base = Path(os.path.abspath(root / sub))
            if p == base or base in p.parents:
                raise RecipeError(f"{where}: {path} is a MotionBricks sample motion ({base}): NVIDIA Sample Data "
                                  "Evaluation License, evaluation only; take poses from our own takes (hubs.toml, Kimodo output)")
    if BONES_NAME_RE.search(p.name):
        raise RecipeError(f"{where}: {path} is named like a BONES-SEED take (evaluation-only sample data); "
                          "take poses from our own takes (hubs.toml, Kimodo output)")


@dataclass(frozen=True)
class PoseRef:
    """One end of a link: a hub (frame from hubs.toml), a clip frame (`start` = 0, `end` = last, or an index) or a key
    pose (poses.toml: one built frame, `path` empty)."""
    kind: str  # "hub" | "clip" | "pose"
    path: str  # BVH as written (hub source or clip path); "" for a pose
    at: str  # "start" | "end" | frame index as text
    hub: str | None = None
    pose: str | None = None

    def resolve(self, root: Path | None) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else (Path(root) if root is not None else Path.cwd()) / p

    def label(self) -> str:
        if self.pose:
            return f"pose:{self.pose}"
        return f"hub:{self.hub}" if self.hub else f"clip:{Path(self.path).name}#{self.at}"


def _err(src: str, where: str, msg: str) -> RecipeError:
    return RecipeError(f"{src}: {where}: {msg}")


def _pose_ref(src: str, where: str, v: Any, end: str, hubs, poses=None) -> PoseRef:
    if isinstance(v, str) and v.startswith("pose:"):
        try:
            table = default_poses() if poses is None else poses
            pid, over = split_ref(v[5:])
        except PoseError as e:
            raise _err(src, where, f"cannot load the pose table: {e}" if "ref" not in str(e) else str(e)) from e
        if pid not in table:
            raise _err(src, where, f"no pose '{pid}' (poses: {sorted(table)})")
        if set(over) - set(table[pid].params):
            raise _err(src, where, f"pose '{pid}' has no parameters {sorted(set(over) - set(table[pid].params))} "
                                   f"(has {sorted(table[pid].params)})")
        return PoseRef("pose", "", "0", None, join_ref(pid, over))
    if isinstance(v, str) and v.startswith("hub:"):
        hid = v[4:].strip()
        try:
            table = default_hubs() if hubs is None else hubs
        except HubError as e:
            raise _err(src, where, f"cannot load the hub table: {e}") from e
        if hid not in table:
            raise _err(src, where, f"no hub '{hid}' (hubs: {sorted(table)})")
        h: Hub = table[hid]
        return PoseRef("hub", h.source, str(h.frame), hid)
    m = CLIP_RE.match(v) if isinstance(v, str) else None
    if not m or not m["path"].lower().endswith(".bvh"):
        raise _err(src, where, f"{v!r}: expected 'pose:<id>', 'hub:<id>' or 'clip:<path.bvh>#{end}' (or '#<frame>')")
    return PoseRef("clip", m["path"], m["at"])


def _tokens(src: str, where: str, t: dict) -> tuple[int, ...] | None:
    if "tokens" in t and "seconds" in t:
        raise _err(src, where, "give tokens or seconds, not both")
    if "seconds" in t:
        s = t["seconds"]
        if not isinstance(s, (int, float)) or isinstance(s, bool):
            raise _err(src, where, "seconds must be a number")
        n = round((s * MB_FPS + TRIM_FRAMES) / POSES_PER_TOKEN)
        if not MIN_TOKENS <= n <= MAX_TOKENS:
            raise _err(src, where, f"seconds = {s}: outside {link_frames(MIN_TOKENS) / MB_FPS:.2f}.."
                                   f"{link_frames(MAX_TOKENS) / MB_FPS:.2f} s (one MotionBricks segment)")
        return (n,)
    if "tokens" not in t:
        return None
    v = t["tokens"]
    ok = lambda x: isinstance(x, int) and not isinstance(x, bool) and MIN_TOKENS <= x <= MAX_TOKENS
    if ok(v):
        return (v,)
    if isinstance(v, list) and len(v) == 2 and all(ok(x) for x in v) and v[0] <= v[1]:
        return tuple(range(v[0], v[1] + 1))
    raise _err(src, where, f"tokens = {v!r}: an integer {MIN_TOKENS}..{MAX_TOKENS} (exact) or [lo, hi] (model picks)")


def _placement(src: str, where: str, v: Any) -> str | dict:
    if v in PLACEMENTS:
        return v
    if isinstance(v, dict) and v and not set(v) - {"dx", "dz", "dyaw"} and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values()):
        return {k: float(v.get(k, 0.0)) for k in ("dx", "dz", "dyaw")}
    raise _err(src, where, f"placement = {v!r}: 'feet', 'root' or {{ dx = m, dz = m, dyaw = deg }}")


def _target_poses(src: str, where: str, v: Any) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= POSES_PER_TOKEN:
        raise _err(src, where, f"target_poses = {v!r}: 1..{POSES_PER_TOKEN} (4 keeps the target's velocity)")
    return v


@dataclass
class LinkJob:
    id: str
    take: int
    kind: str  # "link" | "loop_seam" | "hub_loop"
    src: PoseRef  # context: the 4 frames up to it
    dst: PoseRef  # target: the frames from it
    tokens: tuple[int, ...]
    placement: str | dict  # "feet" | "root" | "seam" | {dx, dz, dyaw}
    target_poses: int
    source: str  # recipe file

    def stem(self) -> str:
        return f"{self.id}.{self.take:02d}"

    def outputs(self, root: Path) -> tuple[Path, Path]:
        d = Path(root) / self.id
        return d / f"{self.stem()}.bvh", d / f"{self.stem()}.prov.json"

    def done(self, root: Path) -> bool:
        return all(p.exists() for p in self.outputs(root))

    def frames_label(self) -> str:
        a, b = link_frames(self.tokens[0]), link_frames(self.tokens[-1])
        return f"{a}f" if a == b else f"{a}-{b}f"


@dataclass
class LinkRecipe:
    id: str
    kind: str
    src: PoseRef
    dst: PoseRef
    tokens: tuple[int, ...]
    placement: str | dict
    target_poses: int
    variants: list[dict] = field(default_factory=list)
    source: str = ""
    more_dst: list[PoseRef] = field(default_factory=list)  # hub_loop: further clips (one take each per variant)


@dataclass(frozen=True)
class PieceKey:
    """One key of a pose piece: its pose, name (written to the provenance), the segment that arrives at it (tokens,
    placement; none for the first key) and the frames it is held."""
    ref: PoseRef
    name: str
    tokens: tuple[int, ...] | None
    hold: int  # frames the key pose is held after the piece reaches it (before the next segment)
    placement: str | dict
    extra: dict = field(default_factory=dict, hash=False)  # a move's key: play_s, hit, event, arc, step, flow, shake (moves.py)


@dataclass
class PieceRecipe:
    id: str
    keys: list[PieceKey]
    variants: list[dict]
    solids: list[tuple[tuple[float, ...], tuple[float, ...]]]
    target_poses: int
    source: str = ""
    kind: str = "pose_piece"
    move: dict = field(default_factory=dict)


@dataclass
class PieceJob:
    id: str
    take: int
    keys: list[PieceKey]  # tokens resolved for this variant
    solids: list[tuple[tuple[float, ...], tuple[float, ...]]]
    target_poses: int
    source: str
    kind: str = "pose_piece"
    move: dict = field(default_factory=dict)  # a move's cut: enter and loop key counts, pace, in_place (moves.py)

    @property
    def src(self) -> PoseRef:
        return self.keys[0].ref

    @property
    def dst(self) -> PoseRef:
        return self.keys[-1].ref

    def stem(self) -> str:
        return f"{self.id}.{self.take:02d}"

    def outputs(self, root: Path) -> tuple[Path, Path]:
        d = Path(root) / self.id
        return d / f"{self.stem()}.bvh", d / f"{self.stem()}.prov.json"

    def done(self, root: Path) -> bool:
        return all(p.exists() for p in self.outputs(root))


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _parse_piece(src: str, t: dict, hubs, poses) -> PieceRecipe:
    lid = t.get("id")
    where = f"pose_piece '{lid}'"
    params = t.get("params", {})
    if not isinstance(params, dict) or not all(isinstance(k, str) and _num(v) for k, v in params.items()):
        raise _err(src, f"{where}.params", "a table of name = value (m), e.g. { surface = 0.54 }: passed to every key "
                                           "pose that has the parameter and to the solids' expressions")
    keys_t = t.get("keys")
    if not isinstance(keys_t, list) or len(keys_t) < 2 or not all(isinstance(k, dict) for k in keys_t):
        raise _err(src, where, "keys must be a list of 2+ tables { pose = ..., name = ..., tokens = ..., hold_s = ... }")
    keys: list[PieceKey] = []
    for i, k in enumerate(keys_t):
        w = f"{where}.keys[{i}]"
        if set(k) - PIECE_KEY_KEYS:
            raise _err(src, w, f"unknown keys {sorted(set(k) - PIECE_KEY_KEYS)} (allowed: {sorted(PIECE_KEY_KEYS)})")
        if "pose" not in k:
            raise _err(src, w, "missing 'pose'")
        ref = _pose_ref(src, f"{w}.pose", k["pose"], "start", hubs, poses)
        if ref.pose and params:  # piece params fill the ones the key's own ref leaves at their default
            pid, over = split_ref(ref.pose)
            table = default_poses() if poses is None else poses
            ref = PoseRef("pose", "", "0", None, join_ref(pid, {**{n: v for n, v in params.items() if n in table[pid].params}, **over}))
        name = k.get("name", f"key{i}")
        if not isinstance(name, str) or not NAME_KEY_RE.match(name):
            raise _err(src, f"{w}.name", f"{name!r}: a short name (letters, digits, space, _ . -)")
        hold_s = k.get("hold_s", 0.0)
        if not _num(hold_s) or hold_s < 0:
            raise _err(src, f"{w}.hold_s", f"{hold_s!r}: seconds >= 0")
        if i == 0:
            if {"tokens", "seconds", "placement"} & set(k):
                raise _err(src, w, "the first key starts the piece: no tokens, seconds or placement")
            tokens, placement = None, "pose"
        else:
            tokens = _tokens(src, w, k) or tuple(range(DEFAULT_TOKENS[0], DEFAULT_TOKENS[-1] + 1))
            pl = k.get("placement", "pose")
            if pl in PIECE_PLACEMENTS:
                placement = pl
            else:
                placement = _placement(src, f"{w}.placement", pl)
        keys.append(PieceKey(ref, name, tokens, round(float(hold_s) * MB_FPS), placement))
    names = [k.name for k in keys]
    if len(set(names)) != len(names):
        raise _err(src, where, f"key names must be unique: {names}")
    nseg = len(keys) - 1
    variants = t.get("variants", [{}])
    if not isinstance(variants, list) or not variants or not all(isinstance(v, dict) for v in variants):
        raise _err(src, f"{where}.variants", "must be a non-empty list of tables")
    for j, v in enumerate(variants):
        w = f"{where}.variants[{j}]"
        if set(v) - PIECE_VARIANT_KEYS or len(v) > 1:
            raise _err(src, w, f"one of {sorted(PIECE_VARIANT_KEYS)}: a list with one entry per segment ({nseg})")
        for kk, lst in v.items():
            if not isinstance(lst, list) or len(lst) != nseg:
                raise _err(src, f"{w}.{kk}", f"a list with one entry per segment ({nseg})")
            for e in lst:
                _tokens(src, f"{w}.{kk}", {kk: e})
    solids = []
    for j, b in enumerate(t.get("solids", [])):
        ok = (isinstance(b, dict) and set(b) == {"min", "max"} and all(
            isinstance(b[x], list) and len(b[x]) == 3 for x in ("min", "max")))
        try:
            lo_hi = [tuple(resolve(c, params) for c in b[x]) for x in ("min", "max")] if ok else None
        except (PoseError, TypeError):
            lo_hi = None
        if not lo_hi or not all(lo < hi for lo, hi in zip(*lo_hi)):
            raise _err(src, f"{where}.solids[{j}]", "{ min = [x, y, z], max = [x, y, z] } (m, piece frame, min < max; "
                                                    "numbers or expressions over the piece's params, e.g. \"surface+0.5\")")
        solids.append(lo_hi)
    fid = t.get("furniture")
    if fid is not None:  # MQ22: the furniture's boxes (recipes/furniture.toml) join the piece's solids
        from . import fit as fitmod
        fur = fitmod.default_furniture()
        if not isinstance(fid, str) or fid not in fur:
            raise _err(src, f"{where}.furniture", f"a furniture id of recipes/furniture.toml ({sorted(fur)})")
        try:
            boxes = fitmod.resolve_solids(fur[fid], params, resolve)
        except (fitmod.FitError, PoseError) as e:
            raise _err(src, f"{where}.furniture", str(e)) from e
        solids += [(tuple(float(c) for c in lo), tuple(float(c) for c in hi)) for lo, hi in boxes.values()]
    tp = _target_poses(src, f"{where}.target_poses", t.get("target_poses", POSES_PER_TOKEN))
    return PieceRecipe(lid, keys, variants, solids, tp, src)


def _parse_move(src: str, t: dict, hubs, poses) -> PieceRecipe:
    """`[[move]]`: `enter`, `loop` and `exit` (or one `act`) lists of keys. The loop's last segment goes back to its first
    key, whose tokens and timing also serve the arrival from `enter`. Unrolled: enter, the loop twice, its first key, exit."""
    where = f"move '{t.get('id')}'"
    lists = {k: t.get(k, []) for k in ("enter", "loop", "exit", "act")}
    for name, ks in lists.items():
        if not isinstance(ks, list) or not all(isinstance(k, dict) for k in ks):
            raise _err(src, f"{where}.{name}", "a list of keys { pose = .., name = .., tokens = .. }")
        for i, k in enumerate(ks):
            if set(k) - MOVE_KEY_KEYS:
                raise _err(src, f"{where}.{name}[{i}]", f"unknown keys {sorted(set(k) - MOVE_KEY_KEYS)} (allowed: {sorted(MOVE_KEY_KEYS)})")
            if k.get("step", "lr") not in ("lr", "rl", "both"):
                raise _err(src, f"{where}.{name}[{i}].step", "which foot goes first: \"lr\", \"rl\" or \"both\"")
    if bool(lists["act"]) == bool(lists["loop"]) or (lists["loop"] and not (lists["enter"] and lists["exit"] and len(lists["loop"]) > 1)):
        raise _err(src, where, "either act = [..], or enter, loop (2+ keys) and exit")
    if lists["act"]:
        chain = [(k, "") for k in lists["act"]]
    else:
        lap = lists["loop"]
        chain = ([(k, "") for k in lists["enter"]] + [(k, "") for k in lap] + [(k, "b") for k in lap] + [(lap[0], "c")]
                 + [(k, "") for k in lists["exit"]])
    names = [f"{k.get('name', f'key{i}')}{'.' + s if s else ''}" for i, (k, s) in enumerate(chain)]
    plain = [{**{n: v for n, v in k.items() if n in PIECE_KEY_KEYS}, "name": n} for (k, _), n in zip(chain, names)]
    piece = _parse_piece(src, {"id": t["id"], "keys": plain, **{k: t[k] for k in ("params", "solids", "furniture") if k in t}}, hubs, poses)
    if not all(k.ref.pose for k in piece.keys):
        raise _err(src, where, "a move's keys are key poses (pose = \"pose:<id>\")")
    keys = [PieceKey(p.ref, p.name, p.tokens, p.hold, p.placement, {n: v for n, v in k.items() if n not in PIECE_KEY_KEYS})
            for p, (k, _) in zip(piece.keys, chain)]
    variants = t.get("variants", [{}])
    table = default_poses() if poses is None else poses
    for j, v in enumerate(variants):
        if set(v) - MOVE_VARIANT_KEYS or not all(b in table for b in v.get("poses", {}).values()):
            raise _err(src, f"{where}.variants[{j}]", f"keys among {sorted(MOVE_VARIANT_KEYS)}; poses = {{ \"<key pose>\" = \"<other pose>\" }}")
    move = {"enter": len(lists["enter"]), "loop": len(lists["loop"]), "pace": 1.0, "in_place": t.get("in_place", True)}
    return PieceRecipe(t["id"], keys, variants, piece.solids, piece.target_poses, src, "move", move)


def move_variant(r: PieceRecipe, v: dict) -> tuple[list[PieceKey], dict]:
    """A move's keys and cut with one variant: other poses for some keys, a pace (1.2 = 20 % faster), key times by name."""
    keys = []
    for k in r.keys:
        ref = PoseRef("pose", "", "0", None, v["poses"][k.ref.pose]) if k.ref.pose in v.get("poses", {}) else k.ref
        own = {n: v[n][k.name.split(".")[0]] for n in ("play_s", "shake") if k.name.split(".")[0] in v.get(n, {})}
        keys.append(PieceKey(ref, k.name, k.tokens, k.hold, k.placement, {**k.extra, **own}))
    return keys, {**r.move, "pace": float(v.get("pace", 1.0))}


def piece_variant_keys(r: PieceRecipe, v: dict) -> list[PieceKey]:
    """The recipe's keys with one variant's per-segment tokens / seconds applied."""
    if not v:
        return list(r.keys)
    (kk, lst), = v.items()
    out = [r.keys[0]]
    for k, e in zip(r.keys[1:], lst):
        out.append(PieceKey(k.ref, k.name, _tokens(r.source, r.id, {kk: e}), k.hold, k.placement))
    return out


def parse_links_text(text: str, src: str, hubs=None, poses=None) -> list[LinkRecipe | PieceRecipe]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise RecipeError(f"{src}: TOML error: {e}") from e
    top = {"link", "loop_seam", "hub_loop", "pose_piece", "move"}
    if set(data) - top:
        raise RecipeError(f"{src}: unknown top-level keys {sorted(set(data) - top)} "
                          "(a link recipe has [[link]], [[loop_seam]], [[hub_loop]] and [[pose_piece]] tables)")
    out: list[LinkRecipe | PieceRecipe] = []
    for kind, keys in (("link", LINK_KEYS), ("loop_seam", SEAM_KEYS), ("hub_loop", HUB_LOOP_KEYS)):
        for i, t in enumerate(data.get(kind, [])):
            where = f"{kind}[{i}]"
            if set(t) - keys:
                raise _err(src, where, f"unknown keys {sorted(set(t) - keys)} (allowed: {sorted(keys)})")
            lid = t.get("id")
            if not isinstance(lid, str) or not ID_RE.match(lid):
                raise _err(src, where, f"id {lid!r} must be dotted lowercase")
            where = f"{kind} '{lid}'"
            if kind == "link":
                for req in ("from", "to"):
                    if req not in t:
                        raise _err(src, where, f"missing '{req}'")
                a = _pose_ref(src, f"{where}.from", t["from"], "end", hubs, poses)
                b = _pose_ref(src, f"{where}.to", t["to"], "start", hubs, poses)
                placement = _placement(src, f"{where}.placement", t.get("placement", "feet"))
                default_tokens = DEFAULT_TOKENS
            else:
                clip = t.get("clip")
                clips = clip if kind == "hub_loop" and isinstance(clip, list) and clip else [clip]
                if not all(isinstance(c, str) and c.lower().endswith(".bvh") for c in clips):
                    raise _err(src, f"{where}.clip", f"{clip!r}: expected a .bvh path (a loop take)"
                               + (" or a list of them (one take each, in order)" if kind == "hub_loop" else ""))
                clip = clips[0]
                if kind == "loop_seam":
                    a, b = PoseRef("clip", clip, "end"), PoseRef("clip", clip, "start")
                    placement, default_tokens = "seam", (SEAM_TOKENS,)
                else:  # hub_loop: src = the hub, dst = the clip (its start; its end links back to the hub)
                    hub = t.get("hub")
                    if not isinstance(hub, str) or hub.startswith(("hub:", "clip:")):
                        raise _err(src, f"{where}.hub", f"{hub!r}: expected a hub id (recipes/hubs.toml), e.g. 'sit.chair'")
                    a, b = _pose_ref(src, f"{where}.hub", f"hub:{hub}", "end", hubs), PoseRef("clip", clip, "start")
                    placement, default_tokens = "hub_loop", HUB_LOOP_TOKENS
            tokens = _tokens(src, where, t)
            tokens = tuple(range(default_tokens[0], default_tokens[-1] + 1)) if tokens is None else tokens
            tp = _target_poses(src, f"{where}.target_poses", t.get("target_poses", POSES_PER_TOKEN))
            variants = t.get("variants", [{}])
            if not isinstance(variants, list) or not variants or not all(isinstance(v, dict) for v in variants):
                raise _err(src, f"{where}.variants", "must be a non-empty list of tables (overrides per take)")
            for k, v in enumerate(variants):
                w = f"{where}.variants[{k}]"
                if set(v) - VARIANT_KEYS:
                    raise _err(src, w, f"unknown keys {sorted(set(v) - VARIANT_KEYS)} (allowed: {sorted(VARIANT_KEYS)})")
                if "placement" in v and kind != "link":
                    raise _err(src, w, f"a {kind}'s placement is fixed (the clip at the hub's pelvis, the hub back at the start)"
                               if kind == "hub_loop" else "a loop seam's placement is fixed (target = the clip start at the end root)")
                _tokens(src, w, v)
                if "placement" in v:
                    _placement(src, w, v["placement"])
                if "target_poses" in v:
                    _target_poses(src, w, v["target_poses"])
            extra = [PoseRef("clip", c, "start") for c in clips[1:]] if kind == "hub_loop" else []
            out.append(LinkRecipe(lid, kind, a, b, tokens, placement, tp, variants, src, extra))
    for i, t in enumerate(data.get("pose_piece", [])):
        if set(t) - PIECE_KEYS:
            raise _err(src, f"pose_piece[{i}]", f"unknown keys {sorted(set(t) - PIECE_KEYS)} (allowed: {sorted(PIECE_KEYS)})")
        if not isinstance(t.get("id"), str) or not ID_RE.match(t["id"]):
            raise _err(src, f"pose_piece[{i}]", f"id {t.get('id')!r} must be dotted lowercase")
        out.append(_parse_piece(src, t, hubs, poses))
    for i, t in enumerate(data.get("move", [])):
        if set(t) - MOVE_KEYS or not isinstance(t.get("id"), str) or not ID_RE.match(t["id"]):
            raise _err(src, f"move[{i}]", f"id {t.get('id')!r} (dotted lowercase), keys among {sorted(MOVE_KEYS)}, not {sorted(set(t) - MOVE_KEYS)}")
        out.append(_parse_move(src, t, hubs, poses))
    if not out:
        raise RecipeError(f"{src}: no [[link]], [[loop_seam]], [[hub_loop]] or [[pose_piece]] tables")
    ids = [r.id for r in out]
    dups = sorted({x for x in ids if ids.count(x) > 1})
    if dups:
        raise RecipeError(f"{src}: duplicate link ids {dups}")
    return out


def load_links(paths: list[Path], hubs=None, poses=None) -> list[LinkRecipe | PieceRecipe]:
    out: list[LinkRecipe | PieceRecipe] = []
    seen: dict[str, str] = {}
    for p in paths:
        try:
            text = Path(p).read_text(encoding="utf-8")
        except OSError as e:
            raise RecipeError(f"{p}: {e}") from e
        for r in parse_links_text(text, str(p), hubs, poses):
            if r.id in seen:
                raise RecipeError(f"{p}: link '{r.id}' already defined in {seen[r.id]}")
            seen[r.id] = str(p)
            out.append(r)
    return out


def _refuse_ref(ref: PoseRef, hub_root: Path | None, book: PoseBook, where: str) -> None:
    path = book.source_path(ref.pose) if ref.pose else ref.resolve(hub_root)
    refuse_sample(path, where)


def plan_links(recipes: list[LinkRecipe | PieceRecipe], hub_root: Path | None, only: list[str] | None = None,
               poses=None, hubs=None) -> list[LinkJob | PieceJob]:
    """One job per take (variant). Every pose source is resolved against `hub_root` and checked for sample data."""
    jobs = []
    book = PoseBook(hub_root, poses, hubs)
    for r in recipes:
        if only and not any(fnmatch.fnmatchcase(r.id, pat) for pat in only):
            continue
        if isinstance(r, PieceRecipe):
            for k in r.keys:
                _refuse_ref(k.ref, hub_root, book, f"{r.source}: pose_piece '{r.id}' key '{k.name}'")
            for n, v in enumerate(r.variants):
                if r.kind == "move":
                    keys, move = move_variant(r, v)
                    jobs.append(PieceJob(r.id, n, keys, r.solids, r.target_poses, r.source, "move", move))
                    continue
                jobs.append(PieceJob(r.id, n, piece_variant_keys(r, v), r.solids, r.target_poses, r.source))
            continue
        for ref, end in ((r.src, "from"), *((d, "to") for d in [r.dst, *r.more_dst])):
            _refuse_ref(ref, hub_root, book, f"{r.source}: {r.kind} '{r.id}'.{end}")
        n = 0
        for dst in [r.dst, *r.more_dst]:
            for k, v in enumerate(r.variants):
                w = f"{r.kind} '{r.id}'.variants[{k}]"
                tokens = _tokens(r.source, w, v) or r.tokens
                placement = _placement(r.source, w, v["placement"]) if "placement" in v else r.placement
                tp = v.get("target_poses", r.target_poses)
                jobs.append(LinkJob(r.id, n, r.kind, r.src, dst, tokens, placement, tp, r.source))
                n += 1
    return jobs


def _tok_label(tokens: tuple[int, ...]) -> str:
    a, b = link_frames(tokens[0]), link_frames(tokens[-1])
    t = str(tokens[0]) if len(tokens) == 1 else f"{tokens[0]}-{tokens[-1]}"
    return f"{t} ({a}f)" if a == b else f"{t} ({a}-{b}f)"


def link_plan_line(j: LinkJob | PieceJob, state: str = "todo") -> str:
    if isinstance(j, PieceJob):
        parts = [f"{j.keys[0].ref.label()} [{j.keys[0].name}]" + (f" hold {j.keys[0].hold}f" if j.keys[0].hold else "")]
        for k in j.keys[1:]:
            pl = k.placement if isinstance(k.placement, str) else "dx{dx:+.2f} dz{dz:+.2f} dyaw{dyaw:+.0f}".format(**k.placement)
            parts.append(f"-{_tok_label(k.tokens)} {pl}-> {k.ref.label()} [{k.name}]" + (f" hold {k.hold}f" if k.hold else ""))
        return (f"{state:4}  {j.stem():40} pose_piece {' '.join(parts)}  target_poses {j.target_poses}"
                + (f" solids {len(j.solids)}" if j.solids else ""))
    pl = j.placement if isinstance(j.placement, str) else "dx{dx:+.2f} dz{dz:+.2f} dyaw{dyaw:+.0f}".format(**j.placement)
    tok = str(j.tokens[0]) if len(j.tokens) == 1 else f"{j.tokens[0]}-{j.tokens[-1]}"
    return (f"{state:4}  {j.stem():40} {j.kind:9} {j.src.label()} -> {j.dst.label()}  tokens {tok} ({j.frames_label()}) "
            f"placement {pl} target_poses {j.target_poses}")
