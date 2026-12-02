# SPDX-License-Identifier: GPL-3.0-or-later
"""Automatic key poses (MQ22): fit a pose to its furniture, so no pose needs hand-typed IK targets or joint offsets.

Scrib spec: motion-quality.md, slice MQ22. The canonical technique is scene-constrained pose fitting (PROX, Hassan et
al., ICCV 2019, arXiv 1908.06963): optimise the body's pose under a **penetration** term (no body point inside the
scene) and a **contact** term (the parts meant to touch a surface touch it), next to a prior that keeps the pose close
to its source. PROX fits a mesh to images; here the source pose is a frame of a generated take (Kimodo), the body is
capsules (`recipes/body.toml`) and the scene is the furniture's boxes (`recipes/furniture.toml`), so the whole fit is a
small Levenberg-Marquardt over a root offset and local rotation offsets of ~13 joints. The pose's `assert` ranges,
written once per family (seated trunk upright, lying head toward +Z), join as soft terms: outside its range an assert
costs, inside it is free.

Pure numpy (runs in the Kimodo and the MotionBricks venv).
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import soma

HERE = Path(__file__).resolve().parent
DEFAULT_BODY = HERE / "recipes" / "body.toml"
DEFAULT_FURNITURE = HERE / "recipes" / "furniture.toml"
FLOOR = "floor"
FD_STEP = 1e-4  # finite-difference step (rad / m) for the Jacobian (numerics, not a tunable)
MAX_ITERS = 60  # Levenberg-Marquardt iterations (a cap; fits converge in ~10-30)
UNCHANGED = 1e-3  # m / rad: a fit whose every variable moved less is no change (the source frame is kept exactly)


class FitError(ValueError):
    pass


# ---------------------------------------------------------------- data


@dataclass(frozen=True)
class Body:
    caps: tuple  # ((a index, b index, radius, group, a offset, b offset), ...); offsets in the joint's frame (m)
    groups: frozenset
    joints: tuple  # ((joint index, cost per rad), ...)
    root_cost: np.ndarray  # per metre on x, y, z (the slot frame)
    w_pen: float
    w_contact: float
    w_assert_m: float
    w_assert_deg: float
    samples: int


def load_body(path: Path = DEFAULT_BODY) -> Body:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    ix = soma.rest()["index"]
    caps = []
    for i, c in enumerate(data.get("capsule", [])):
        if c.get("a") not in ix or c.get("b", c.get("a")) not in ix:
            raise FitError(f"{path}: capsule[{i}]: unknown joint {c.get('a')!r} or {c.get('b')!r}")
        b = c.get("b", c["a"])  # no b: a sphere at a (+ a_off)
        offs = [np.array(c.get(k, [0.0, 0.0, 0.0]), dtype=np.float64) for k in ("a_off", "b_off")]
        if any(o.shape != (3,) for o in offs):
            raise FitError(f"{path}: capsule[{i}]: a_off / b_off are [x, y, z] (m, the joint's T-pose frame)")
        caps.append((ix[c["a"]], ix[b], float(c["r"]), str(c["group"]), offs[0], offs[1]))
    f = data["fit"]
    for name in f["joints"]:
        if name not in ix:
            raise FitError(f"{path}: fit.joints: unknown joint {name!r}")
    return Body(tuple(caps), frozenset(c[3] for c in caps), tuple((ix[n], float(w)) for n, w in f["joints"].items()),
                _root_cost(f["root"], path), float(f["penetration"]), float(f["contact"]), float(f["assert_m"]),
                float(f["assert_deg"]), int(f["samples"]))


@dataclass(frozen=True)
class Furniture:
    id: str
    params: dict  # name -> default (m)
    solids: tuple  # ((name, min (x, y, z) exprs, max exprs), ...)
    spots: dict  # name -> {x, z, yaw} (exprs): where a user stands, sits or lies (a pose's `at`)


def load_furniture(path: Path = DEFAULT_FURNITURE) -> dict[str, Furniture]:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for i, t in enumerate(data.get("furniture", [])):
        fid = t.get("id")
        if not isinstance(fid, str) or not fid or fid in out:
            raise FitError(f"{path}: furniture[{i}]: id {fid!r} missing or duplicate")
        solids = []
        for s in t.get("solids", []):
            if s.get("name") in (None, FLOOR) or len(s.get("min", [])) != 3 or len(s.get("max", [])) != 3:
                raise FitError(f"{path}: furniture '{fid}': a solid is {{ name, min = [x, y, z], max = [x, y, z] }} "
                               f"(name not '{FLOOR}')")
            solids.append((s["name"], tuple(s["min"]), tuple(s["max"])))
        spots = t.get("spots", {})
        if not isinstance(spots, dict) or not all(isinstance(v, dict) and set(v) <= {"x", "z", "yaw"} for v in spots.values()):
            raise FitError(f"{path}: furniture '{fid}': spots = {{ <name> = {{ x, z, yaw }} }}")
        out[fid] = Furniture(fid, {k: float(v) for k, v in t.get("params", {}).items()}, tuple(solids), dict(spots))
    return out


_cache: dict = {}


def default_body() -> Body:
    if "body" not in _cache:
        _cache["body"] = load_body()
    return _cache["body"]


def default_furniture() -> dict[str, Furniture]:
    if "furniture" not in _cache:
        _cache["furniture"] = load_furniture()
    return _cache["furniture"]


def resolve_solids(f: Furniture, params: dict, resolve) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (lo, hi) boxes with the parameters applied (`resolve` = poses.resolve)."""
    prm = {**f.params, **{k: v for k, v in params.items() if k in f.params}}
    out = {}
    for name, lo, hi in f.solids:
        a = np.array([resolve(v, prm) for v in lo])
        b = np.array([resolve(v, prm) for v in hi])
        if not np.all(a < b):
            raise FitError(f"furniture '{f.id}': solid '{name}' has min >= max at {prm}")
        out[name] = (a, b)
    return out


# ---------------------------------------------------------------- geometry


def sd_box(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Signed distance (m) of points (..., 3) to a box: > 0 outside, < 0 inside."""
    c, h = (lo + hi) / 2, (hi - lo) / 2
    q = np.abs(p - c) - h
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def sd_solid(p: np.ndarray, solid) -> np.ndarray:
    return p[..., 1] if solid is None else sd_box(p, *solid)


def rotvec(v: np.ndarray) -> np.ndarray:
    """Rotation vector (rad) -> 3x3 matrix (Rodrigues)."""
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * kx + (1 - math.cos(th)) * kx @ kx


def samples(pos: np.ndarray, glob: np.ndarray, body: Body) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Capsule sample points (N, 3), their radii (N,) and capsule index (N,). `glob` = the joints' global rotations
    (an end's offset is turned by its joint's)."""
    t = np.linspace(0.0, 1.0, body.samples)
    ea = np.array([pos[c[0]] + glob[c[0]] @ c[4] for c in body.caps])
    eb = np.array([pos[c[1]] + glob[c[1]] @ c[5] for c in body.caps])
    pts = ea[:, None, :] * (1 - t)[None, :, None] + eb[:, None, :] * t[None, :, None]
    r = np.repeat(np.array([c[2] for c in body.caps]), body.samples)
    ci = np.repeat(np.arange(len(body.caps)), body.samples)
    return pts.reshape(-1, 3), r, ci


# ---------------------------------------------------------------- fit


@dataclass
class FitReport:
    iters: int
    cost0: float
    cost: float
    pen0_cm: float  # deepest penetration before / after (cm, flesh included)
    pen_cm: float
    pen_where: str  # "<capsule group> in <solid>" of the deepest after
    contacts_cm: dict  # group -> gap after (cm; < 0 = into the surface)
    root_cm: float  # how far the fit moved the pelvis
    turns_deg: dict  # joint -> degrees turned (> 1 deg only)
    asserts_off: dict  # assert -> distance outside its range after (m or deg), only the broken ones
    unchanged: bool = False  # the fit moved nothing (the pose is still its source frame: a hub stays a hub)


def _root_cost(v, path) -> np.ndarray:
    """`root` = one cost for all three axes, or [x, y, z]."""
    a = np.array([v] * 3 if isinstance(v, (int, float)) else v, dtype=float)
    if a.shape != (3,):
        raise FitError(f"{path}: fit.root: a number or [x, y, z]")
    return a


def apply(local: np.ndarray, root: np.ndarray, x: np.ndarray, body: Body) -> tuple[np.ndarray, np.ndarray]:
    local = local.copy()
    for k, (j, _w) in enumerate(body.joints):
        local[j] = local[j] @ rotvec(x[3 + 3 * k: 6 + 3 * k])
    return local, root + x[:3]


def check_contacts(contacts: dict, solids: dict, body: Body) -> None:
    for g, s in contacts.items():
        if g not in body.groups:
            raise FitError(f"contacts: no body group '{g}' (groups: {sorted(body.groups)})")
        if s != FLOOR and s not in solids:
            raise FitError(f"contacts.{g} = '{s}': no such solid (have {sorted(solids)} and '{FLOOR}')")


def _pose(local: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World positions and global rotations of one pose."""
    return soma.world_positions(local[None], root[None])[0], soma.globals_from_locals(local[None])[0]


def fit(local: np.ndarray, root: np.ndarray, solids: dict, contacts: dict, asserts: dict, measure,
        body: Body | None = None) -> tuple[np.ndarray, np.ndarray, FitReport]:
    """Fit one pose. `solids` = name -> (lo, hi); `contacts` = body group -> solid name or 'floor'; `asserts` = name ->
    (lo, hi) resolved; `measure` = poses.measure. Returns the new locals, root and a report."""
    body = body or default_body()
    check_contacts(contacts, solids, body)
    scene = [(FLOOR, None)] + [(n, b) for n, b in solids.items()]
    groups = [c[3] for c in body.caps]

    def residuals(x: np.ndarray) -> np.ndarray:
        lo, ro = apply(local, root, x, body)
        pos, glob = _pose(lo, ro)
        pts, rad, ci = samples(pos, glob, body)
        res = []
        for _name, s in scene:  # penetration: every sample's flesh out of every solid
            res.append(body.w_pen * np.maximum(rad - sd_solid(pts, s), 0.0))
        for g, sname in contacts.items():  # contact: the group's closest flesh touches its surface
            s = None if sname == FLOOR else solids[sname]
            m = np.array([groups[i] == g for i in ci])
            res.append([body.w_contact * float(np.min(sd_solid(pts[m], s) - rad[m]))])
        if asserts:
            v = measure(lo, ro, True)
            for k, (a, b) in asserts.items():
                w = body.w_assert_deg if k.endswith("_deg") else body.w_assert_m
                res.append([w * (max(a - v[k], 0.0) + max(v[k] - b, 0.0))])
        res.append(body.root_cost * x[:3])  # prior: stay near the source pose (spot) on x and z; y free-er
        res.append(np.repeat([w for _j, w in body.joints], 3) * x[3:])
        return np.concatenate([np.atleast_1d(np.asarray(r, dtype=np.float64)) for r in res])

    def deepest(x):
        lo, ro = apply(local, root, x, body)
        pos, glob = _pose(lo, ro)
        pts, rad, ci = samples(pos, glob, body)
        best, where = 0.0, "-"
        for name, s in scene:
            d = rad - sd_solid(pts, s)
            k = int(np.argmax(d))
            if d[k] > best:
                best, where = float(d[k]), f"{groups[ci[k]]} in {name}"
        gaps = {}
        for g, sname in contacts.items():
            s = None if sname == FLOOR else solids[sname]
            m = np.array([groups[i] == g for i in ci])
            gaps[g] = round(float(np.min(sd_solid(pts[m], s) - rad[m])) * 100, 1)
        return best * 100, where, gaps, lo, ro

    n = 3 + 3 * len(body.joints)
    x = np.zeros(n)
    r = residuals(x)
    cost0 = cost = float(r @ r)
    lam, it = 1e-2, 0
    for it in range(1, MAX_ITERS + 1):
        jac = np.empty((len(r), n))
        for i in range(n):
            xp = x.copy()
            xp[i] += FD_STEP
            jac[:, i] = (residuals(xp) - r) / FD_STEP
        a, g = jac.T @ jac, jac.T @ r
        improved = False
        while lam < 1e10:
            dx = -np.linalg.solve(a + lam * (np.diag(np.diag(a)) + 1e-9 * np.eye(n)), g)
            rn = residuals(x + dx)
            cn = float(rn @ rn)
            if cn < cost:
                x, r, improved = x + dx, rn, cost - cn > 1e-9 * max(cost, 1e-6)
                cost, lam = cn, max(lam / 3, 1e-9)
                break
            lam *= 4
        if not improved:
            break
    pen0 = deepest(np.zeros(n))[0]
    pen, where, gaps, lo, ro = deepest(x)
    v = measure(lo, ro, True)
    off = {}
    for k, (a_, b_) in asserts.items():
        d = max(a_ - v[k], 0.0) + max(v[k] - b_, 0.0)
        if d > 0:
            off[k] = round(d, 3)
    names = soma.rest()["names"]
    turns = {names[j]: round(math.degrees(float(np.linalg.norm(x[3 + 3 * k: 6 + 3 * k]))), 1)
             for k, (j, _w) in enumerate(body.joints)}
    still = float(np.abs(x).max()) < UNCHANGED
    rep = FitReport(it, round(cost0, 4), round(cost, 4), round(pen0, 1), round(pen, 1), where, gaps,
                    round(float(np.linalg.norm(x[:3])) * 100, 1), {k: t for k, t in turns.items() if t > 1.0}, off,
                    still)
    return (local.copy(), root.copy(), rep) if still else (lo, ro, rep)


def settle(local: np.ndarray, root: np.ndarray, solids: dict, contacts: dict, body: Body | None = None) -> np.ndarray:
    """A start for the fit: move the root vertically so the first contact group's lowest flesh touches its surface
    (a pose placed on a seat or a bed starts resting on it, not inside or above). Returns the new root."""
    body = body or default_body()
    check_contacts(contacts, solids, body)
    if not contacts:
        return root
    g, sname = next(iter(contacts.items()))
    pos, glob = _pose(local, root)
    pts, rad, ci = samples(pos, glob, body)
    m = np.array([body.caps[i][3] == g for i in ci])
    top = 0.0 if sname == FLOOR else float(solids[sname][1][1])
    low = float(np.min(pts[m][:, 1] - rad[m]))
    out = root.copy()
    out[1] += top - low
    return out
