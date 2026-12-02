# SPDX-License-Identifier: GPL-3.0-or-later
"""MQ25: UniMate creature clips cooked onto Scrib's game skeletons (pure numpy part).

Pipeline (`python -m motiongen creature <step> motiongen/recipes/creatures.toml`; README "Creatures"):
  export   Blender (UniMate venv): dump the Morrowind keyframes of each creature (metrics + reference poses) and write a
           reference GLB whose actions hold the poses UniMate in-betweening keeps (loop ends, idle stance).
  rig      UniMate rig_preprocess on that GLB (review stop; labels are then fixed by hand in annotation.json; --build).
  generate UniMate in-betweening on CUDA (frames 0,1,-2,-1 kept), every case of a creature in one run.
  build    decode (UniMate venv) -> transfer onto the game skeleton -> heading / root warp -> low-pass -> loop closure
           -> GLB per take -> read the GLB back and verify; metrics for every take and for Morrowind's own clips.
  pick     gates + lowest jitter per creature and action -> picks.json + picks.md.

Everything here is numpy (Kimodo venv, Python 3.11); the UniMate- and Blender-bound parts are creatures_unimate.py and
creatures_bpy.py, run as subprocesses. Quaternions are xyzw (glTF order) unless a name says otherwise.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

FPS = 30.0

# --------------------------------------------------------------------------------------------- rotations


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """rotation matrices -> unit quaternions xyzw (w >= 0), via the eigenvector of Bar-Itzhack's symmetric matrix
    (robust for any angle and for slightly non-orthogonal input)."""
    R = np.asarray(R, np.float64)
    m = R.reshape(-1, 3, 3)
    K = np.zeros((len(m), 4, 4))
    K[:, 0, 0] = m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]; K[:, 1, 1] = m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2]
    K[:, 2, 2] = m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]; K[:, 3, 3] = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    K[:, 0, 1] = K[:, 1, 0] = m[:, 1, 0] + m[:, 0, 1]; K[:, 0, 2] = K[:, 2, 0] = m[:, 2, 0] + m[:, 0, 2]
    K[:, 1, 2] = K[:, 2, 1] = m[:, 2, 1] + m[:, 1, 2]; K[:, 0, 3] = K[:, 3, 0] = m[:, 2, 1] - m[:, 1, 2]
    K[:, 1, 3] = K[:, 3, 1] = m[:, 0, 2] - m[:, 2, 0]; K[:, 2, 3] = K[:, 3, 2] = m[:, 1, 0] - m[:, 0, 1]
    _, v = np.linalg.eigh(K / 3.0)
    q = v[:, :, -1]
    q = q * np.where(q[:, 3:4] < 0, -1.0, 1.0)
    return q.reshape(R.shape[:-2] + (4,))


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(np.asarray(a, np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, np.float64), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def qconj(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, np.float64) * np.array([-1.0, -1.0, -1.0, 1.0])


def qlog(q: np.ndarray) -> np.ndarray:
    """unit quaternion -> rotation vector (angle * axis), the shorter way round"""
    q = np.asarray(q, np.float64)
    q = q * np.where(q[..., 3:4] < 0, -1.0, 1.0)
    v = q[..., :3]; s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., 3:4])
    return np.where(s > 1e-12, v / np.maximum(s, 1e-12) * ang, 2 * v)


def qexp(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, np.float64)
    a = np.linalg.norm(r, axis=-1, keepdims=True)
    k = np.where(a > 1e-12, np.sin(a / 2) / np.maximum(a, 1e-12), 0.5)
    return np.concatenate([r * k, np.cos(a / 2)], -1)


def qangle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """angle between rotations, radians"""
    d = np.abs(np.sum(np.asarray(a) * np.asarray(b), -1))
    return 2 * np.arccos(np.clip(d, 0.0, 1.0))


def hemisphere(q: np.ndarray, axis: int = 0) -> np.ndarray:
    """flip signs along `axis` (time) so consecutive quaternions stay on one hemisphere (sign-continuous)"""
    q = np.array(q, np.float64)
    qm = np.moveaxis(q, axis, 0)
    for t in range(1, len(qm)):
        flip = np.sum(qm[t] * qm[t - 1], -1) < 0
        qm[t][flip] *= -1
    return q


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(M, np.float64)[..., :3, :3])
    d = np.sign(np.linalg.det(U @ Vt))
    U[..., :, -1] *= d[..., None]
    return U @ Vt


def yaw_mat(theta) -> np.ndarray:
    """rotation(s) about +Y by theta (radians)"""
    th = np.asarray(theta, np.float64)
    c, s = np.cos(th), np.sin(th)
    R = np.zeros(th.shape + (3, 3))
    R[..., 0, 0] = c; R[..., 0, 2] = s; R[..., 1, 1] = 1; R[..., 2, 0] = -s; R[..., 2, 2] = c
    return R


def yaw_of(v: np.ndarray) -> np.ndarray:
    """heading angle of horizontal direction(s) v (Y up), so that yaw_mat(yaw_of(v)) @ +Z points along v"""
    v = np.asarray(v, np.float64)
    return np.arctan2(v[..., 0], v[..., 2])


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------------------------------- game skeleton


@dataclasses.dataclass
class Skeleton:
    id: str
    names: list
    parents: np.ndarray      # -1 = none
    t: np.ndarray            # [J,3] local translation, metres
    r: np.ndarray            # [J,4] local rotation xyzw
    s: np.ndarray            # [J,3]
    model: np.ndarray        # [J,3] rest model-space positions
    root_motion: str
    limbs: list

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def order(self) -> list:
        """parents before children"""
        out, seen = [], set()
        def visit(j):
            if j in seen:
                return
            p = int(self.parents[j])
            if p >= 0:
                visit(p)
            seen.add(j); out.append(j)
        for j in range(len(self.names)):
            visit(j)
        return out

    def feet(self) -> list:
        """the last joint of every leg limb (the bake's limb list); none for a flyer"""
        return [self.index(l["joints"][-1]) for l in self.limbs if str(l.get("kind", "")).startswith("Leg")]

    def height(self) -> float:
        return float(self.model[:, 1].max() - self.model[:, 1].min())


def load_skeleton(path) -> Skeleton:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    js = d["joints"]
    return Skeleton(id=d["id"], names=[j["name"] for j in js],
                    parents=np.array([-1 if j["parent"] is None else int(j["parent"]) for j in js]),
                    t=np.array([j["t"] for j in js], np.float64), r=np.array([j["r"] for j in js], np.float64),
                    s=np.array([j.get("s", [1, 1, 1]) for j in js], np.float64),
                    model=np.array([j["model"] for j in js], np.float64), root_motion=d["root_motion"],
                    limbs=d.get("limbs", []))


def fk(sk: Skeleton, local_q: np.ndarray, local_t: np.ndarray):
    """local rotations [T,J,4] + translations [T,J,3] -> world rotations [T,J,3,3], positions [T,J,3] (scale 1 assumed;
    load_skeleton callers check it)"""
    T, J = local_q.shape[:2]
    L = quat_to_mat(local_q)
    W = np.zeros((T, J, 3, 3)); P = np.zeros((T, J, 3))
    for j in sk.order:
        p = int(sk.parents[j])
        if p < 0:
            W[:, j] = L[:, j]; P[:, j] = local_t[:, j]
        else:
            W[:, j] = W[:, p] @ L[:, j]; P[:, j] = P[:, p] + np.einsum("tij,tj->ti", W[:, p], local_t[:, j])
    return W, P


def rest_world(sk: Skeleton):
    W, P = fk(sk, sk.r[None], sk.t[None])
    return W[0], P[0]


# --------------------------------------------------------------------------------------------- names, fits


def nif_name(name: str) -> str:
    """the NIF name of a Blender bone: .L/.R suffixes become Bip01 sides (inverse of io_scene_mw's importer.bone_name;
    the plugin's own exporter.py bone_name, read at ad56d1a)"""
    if name.startswith("Bip01"):
        if name.endswith(".L"):
            return f"Bip01 L {name[6:-2]}"
        if name.endswith(".R"):
            return f"Bip01 R {name[6:-2]}"
    return name


def umeyama(src: np.ndarray, dst: np.ndarray):
    """similarity dst ~ s R src + b (least squares, Umeyama 1991). Returns s, R, b, rms residual."""
    src = np.asarray(src, np.float64); dst = np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean())
    t = md - s * R @ ms
    res = float(np.sqrt(((s * (R @ src.T).T + t - dst) ** 2).sum(1).mean()))
    return s, R, t, res


# --------------------------------------------------------------------------------------------- transfer


@dataclasses.dataclass
class Moved:
    """a motion in game model space: world rotations of driven game joints, target positions of mapped joints"""
    W: np.ndarray          # [T,G,3,3] (valid where driven)
    P: np.ndarray          # [T,G,3]   (valid where mapped)
    driven: np.ndarray     # [G] bool
    mapped: np.ndarray     # [G] bool
    anchor: int            # mapped game joint whose position places the root-motion joint
    fit: dict


def unimate_moved(sk: Skeleton, names: list, Wu: np.ndarray, Pu: np.ndarray, tpos: np.ndarray, drives: np.ndarray,
                  bind_names: list, bind: np.ndarray, fwd: np.ndarray, scale: float = 1 / 0.7) -> Moved:
    """UniMate motion -> game model space.

    UniMate's rest ("T-pose", cond `tpos_first_frame`) is the reference GLB's skin bind pose, stood up
    (rig_preprocess --rest_rotation), turned to face +Z, centred, grounded and scaled; its rotations are world deltas
    D_u(t) from that rest (unimate/utils/motion_utils.py compute_rots_from_tpos). The bind pose is not the game
    skeleton's node rest on these rigs (guar, nix-hound, cliff racer: up to 3.6 m / 140 degrees apart), so a Kabsch fit
    onto the game rest would be wrong; instead:
      A_u: Umeyama fit Blender bind positions -> UniMate rest positions (exact: same pose; reported);
      Q:   UniMate canonical frame -> game model space: up stays up, canonical +Z (the facing) -> the game forward;
      W_nif(t) = D_u(t) A_u W_nif_bind  (NIF node orientation in the canonical frame),
      W_game(t) = Q W_nif(t) C^T        (C = NIF_TO_GAME, the game skeleton's axes),
      p_game(t) = Q p_u(t) / (s_u 0.7)  (metres; canonical ground y = 0 is the game's).
    Joints UniMate lacks (pruned) are not driven and keep their rest local rotation; so do UniMate's leaves (their
    rotation is the identity by construction, hml_rotations_to_bvh_quaternions)."""
    bW, bP = nif_worlds(bind_names, bind[None])
    bidx = {n: i for i, n in enumerate(bind_names)}
    gidx = {n: i for i, n in enumerate(sk.names)}
    common = [(j, bidx[n]) for j, n in enumerate(names) if n in bidx]
    s_u, A_u, b_u, res = umeyama(bP[0, [c[1] for c in common]], tpos[[c[0] for c in common]])
    Q = yaw_mat(yaw_of(fwd))
    G = len(sk.names); T = len(Wu)
    W = np.tile(np.eye(3), (T, G, 1, 1)); P = np.zeros((T, G, 3))
    driven = np.zeros(G, bool); mapped = np.zeros(G, bool)
    k = 1.0 / (s_u * 0.7) * (0.7 * scale)
    for j, n in enumerate(names):
        g = gidx.get(n)
        if g is None or g == 0:
            continue
        mapped[g] = True
        P[:, g] = np.einsum("ij,tj->ti", Q, Pu[:, j]) * k
        if drives[j] and n in bidx:
            driven[g] = True
            W[:, g] = Q @ Wu[:, j] @ A_u @ bW[0, bidx[n]] @ NIF_TO_GAME.T
    rm = sk.index(sk.root_motion)
    fit = dict(bind_fit_scale=s_u, bind_fit_rms_cm=res * k * 100, joints=len(common),
               unmapped=[n for n in names if n not in gidx], metres_per_unit=k)
    return Moved(W=W, P=P, driven=driven, mapped=mapped, anchor=shallowest_mapped(sk, mapped, rm), fit=fit)


def shallowest_mapped(sk: Skeleton, mapped: np.ndarray, rm: int) -> int:
    """the mapped joint closest to the root at or below the root-motion joint"""
    def depth(j):
        d = 0
        while sk.parents[j] >= 0:
            j = int(sk.parents[j]); d += 1
        return d
    def under(j):
        while j >= 0:
            if j == rm:
                return True
            j = int(sk.parents[j])
        return False
    cands = [j for j in range(len(sk.names)) if mapped[j] and under(j)]
    if not cands:
        raise ValueError("no mapped joint at or below the root-motion joint")
    return min(cands, key=depth)


def solve_locals(sk: Skeleton, mv: Moved):
    """game local rotations [T,G,4] (driven joints follow their world rotation, others keep their rest local) and
    translations [T,G,3] (rest, except the root-motion joint: placed so the anchor joint lands on its target)"""
    T, G = mv.W.shape[:2]
    rest_L = np.broadcast_to(quat_to_mat(sk.r), (T, G, 3, 3))
    W = np.zeros((T, G, 3, 3)); Lq = np.zeros((T, G, 4))
    for j in sk.order:
        p = int(sk.parents[j])
        Wp = np.tile(np.eye(3), (T, 1, 1)) if p < 0 else W[:, p]
        if mv.driven[j] and p >= 0:
            W[:, j] = mv.W[:, j]
            Lm = np.swapaxes(Wp, -1, -2) @ W[:, j]
        else:
            Lm = rest_L[:, j]; W[:, j] = Wp @ Lm
        Lq[:, j] = mat_to_quat(Lm)
    Lq = hemisphere(Lq)
    Lt = np.broadcast_to(sk.t, (T, G, 3)).copy()
    rm = sk.index(sk.root_motion)
    _, Pfk = fk(sk, Lq, Lt)
    delta = mv.P[:, mv.anchor] - Pfk[:, mv.anchor]
    p = int(sk.parents[rm])
    Wp = np.tile(np.eye(3), (T, 1, 1)) if p < 0 else W[:, p]
    Lt[:, rm] += np.einsum("tji,tj->ti", Wp, delta)
    return Lq, Lt


# --------------------------------------------------------------------------------------------- Morrowind keyframes

# io_scene_mw (read at ad56d1a) conversion/bone_axes.py: a Blender bone's matrix is the NIF node's world matrix times
# IMPORT_BIPED (names containing "Bip01") or IMPORT_OTHER, rotation parts here
AXIS_BIPED = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
AXIS_OTHER = np.array([[-1.0, 0, 0], [0, 0, -1], [0, -1, 0]])
# NIF (Z up) -> game skeleton (Y up) axes and units: found by search over the 24 axis permutations against the
# skeleton JSONs' local translations (exact on guar, nix-hound, mudcrab, cliff racer); 1.4288 = 1 / 0.7 (Blender
# unit = 0.01 NIF unit, game metre = 70 NIF units)
NIF_TO_GAME = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def nif_worlds(names: list, mats: np.ndarray, bones_from: int = 1):
    """Blender world matrices [...,J,4,4] -> NIF node world rotations [...,J,3,3] (axis correction undone; joint 0 is
    the armature object, a plain node) and positions [...,J,3]"""
    W = nearest_rotation(mats).copy()
    for j in range(bones_from, len(names)):
        ax = AXIS_BIPED if "Bip01" in names[j] else AXIS_OTHER
        W[..., j, :, :] = W[..., j, :, :] @ ax.T
    return W, np.asarray(mats)[..., :3, 3]


def mw_locals(sk: Skeleton, names: list, parents, mats: np.ndarray, scale: float = 1 / 0.7, skip: tuple = (0,)):
    """the Morrowind clip as game-skeleton locals: every dumped node's NIF local transform in game axes and metres;
    other joints at rest. Exact (the game skeleton is the NIF's own node tree)."""
    W, P = nif_worlds(names, mats)
    T, G = len(mats), len(sk.names)
    q = np.broadcast_to(sk.r, (T, G, 4)).copy(); t = np.broadcast_to(sk.t, (T, G, 3)).copy()
    gidx = {n: i for i, n in enumerate(sk.names)}
    Cm = NIF_TO_GAME
    for j, n in enumerate(names):
        g = gidx.get(n)
        if g is None or g in skip:
            continue
        p = int(parents[j])
        if p < 0:
            Lr, Lt = W[:, j], P[:, j]
        else:
            Lr = np.swapaxes(W[:, p], -1, -2) @ W[:, j]
            Lt = np.einsum("tji,tj->ti", W[:, p], P[:, j] - P[:, p])
        q[:, g] = mat_to_quat(Cm @ Lr @ Cm.T); t[:, g] = scale * Lt @ Cm.T
    return hemisphere(q), t


def mw_bind_pose(sk: Skeleton, names: list, bind: np.ndarray, scale: float = 1 / 0.7):
    """the Blender rest (skin bind) pose, which is UniMate's rest, in game model space: world rotations and positions
    per game joint (joints the dump lacks: their skeleton rest)"""
    W, P = nif_worlds(names, bind[None])
    Wg, Pg = rest_world(sk)
    R0 = Wg[0]
    Wg = Wg.copy(); Pg = Pg.copy()
    gidx = {n: i for i, n in enumerate(sk.names)}
    for j, n in enumerate(names):
        g = gidx.get(n)
        if g is None or g == 0:
            continue
        Wg[g] = R0 @ NIF_TO_GAME @ W[0, j] @ NIF_TO_GAME.T
        Pg[g] = R0 @ (scale * NIF_TO_GAME @ P[0, j]) + Pg[0]
    return Wg, Pg


# --------------------------------------------------------------------------------------------- placement, root warp


def transform_frames(mv: Moved, R: np.ndarray, pivot: np.ndarray, shift: np.ndarray | None = None) -> None:
    """per frame: rotate the whole pose by R[t] about pivot[t], then add shift[t] (in place)"""
    mv.W[:] = np.where(mv.driven[None, :, None, None], R[:, None] @ mv.W, mv.W)
    P = np.einsum("tij,tgj->tgi", R, mv.P - pivot[:, None]) + pivot[:, None]
    if shift is not None:
        P = P + shift[:, None]
    mv.P[:] = P


def body_forward(mv: Moved, sk: Skeleton, fwd_rest: np.ndarray) -> np.ndarray:
    """per-frame horizontal heading of the body: the anchor's world rotation delta applied to the rest forward"""
    Wg_rest, _ = rest_world(sk)
    a = mv.anchor
    D = mv.W[:, a] @ Wg_rest[a].T if mv.driven[a] else np.tile(np.eye(3), (len(mv.W), 1, 1))
    f = D @ fwd_rest
    return yaw_of(f)


def root_warp(path: np.ndarray, target_end: np.ndarray, ease: bool = False) -> np.ndarray:
    """per-frame shift [T,3] that moves the path's last point onto target_end, spread over the clip (linear, or
    smoothstep with `ease`); the first point stays"""
    T = len(path)
    w = np.linspace(0.0, 1.0, T)
    if ease:
        w = w * w * (3 - 2 * w)
    return w[:, None] * (np.asarray(target_end) - path[-1])[None]


def fix_heading_and_root(mv: Moved, sk: Skeleton, fwd: np.ndarray, travel: bool, start_xz: np.ndarray,
                         target_along: float | None = None) -> dict:
    """1. heading drift (last vs first frame) spread linearly over the clip, each pose turned about its own anchor and
    the anchor path re-integrated with the same turn (so the path straightens with the heading);
    2. root warp: a travelling clip lands `target_along` metres along its own heading (default: its own travel; the
    sideways and vertical end error spread linearly), a clip in place returns the anchor to its start point;
    3. the whole clip turned so its heading at frame 0 is `fwd`, and moved so the anchor starts over `start_xz`."""
    T = len(mv.P); a = mv.anchor
    yaw = np.unwrap(body_forward(mv, sk, fwd))
    drift = float(yaw[-1] - yaw[0])
    Ry = yaw_mat(-drift * np.linspace(0, 1, T))
    path = mv.P[:, a].copy()
    vel = np.einsum("tij,tj->ti", Ry[:-1], np.diff(path, axis=0))
    new_path = np.concatenate([path[:1], path[0] + np.cumsum(vel, 0)])
    transform_frames(mv, Ry, path, new_path - path)
    path = mv.P[:, a].copy()
    disp = path[-1] - path[0]
    y0 = float(body_forward(mv, sk, fwd)[0])
    head = yaw_mat(y0) @ np.array([0.0, 0.0, 1.0])
    along = float(disp @ head) if travel else 0.0
    target = path[0] + (along if target_along is None else target_along) * head
    out = dict(heading_drift_deg=round(math.degrees(drift), 3), travel_along_m=round(along, 4),
               end_error_cm=round(float(np.linalg.norm(path[-1] - target) * 100), 3))
    mv.P[:] = mv.P + root_warp(path, target)[:, None]
    theta = float(wrap(yaw_of(fwd) - y0))
    out["turned_deg"] = round(math.degrees(theta), 3)
    transform_frames(mv, yaw_mat(np.full(T, theta)), np.repeat(mv.P[:1, a], T, 0))
    sh = np.zeros(3); sh[[0, 2]] = np.asarray(start_xz) - mv.P[0, a, [0, 2]]
    mv.P[:] = mv.P + sh
    return out


# --------------------------------------------------------------------------------------------- filter, loops, timing


def butter_lowpass(x: np.ndarray, cutoff_hz: float, fps: float = FPS, periodic: bool = False, order: int = 2):
    """zero-phase Butterworth low-pass along axis 0 (scipy.signal.butter + filtfilt). periodic: x[0] == x[-1] is one
    period plus its closing frame; the period is tiled three times and the middle kept, so the seam stays periodic."""
    from scipy.signal import butter, filtfilt
    if cutoff_hz is None or cutoff_hz <= 0 or cutoff_hz >= fps / 2:
        return np.array(x, np.float64)
    b, a = butter(order, cutoff_hz / (fps / 2))
    x = np.asarray(x, np.float64)
    if periodic:
        per = x[:-1]
        n = len(per)
        y = filtfilt(b, a, np.concatenate([per, per, per]), axis=0)[n:2 * n]
        return np.concatenate([y, y[:1]])
    return filtfilt(b, a, x, axis=0, padtype="odd", padlen=min(len(x) - 1, 3 * max(len(a), len(b))))


def smooth_rotations(q: np.ndarray, cutoff_hz: float, periodic: bool) -> np.ndarray:
    """low-pass of quaternion tracks [T,J,4] in the log map about each joint's mean rotation (sign-continuous)"""
    q = hemisphere(q)
    m = q.mean(0); m /= np.linalg.norm(m, axis=-1, keepdims=True)
    v = qlog(qmul(qconj(m)[None], q))
    v = butter_lowpass(v, cutoff_hz, periodic=periodic)
    return hemisphere(qmul(m[None], qexp(v)))


def smooth_translation(x: np.ndarray, cutoff_hz: float, periodic: bool, travel: bool) -> np.ndarray:
    """low-pass of a position track [T,3]; a travelling loop is filtered about its straight line (start -> end)"""
    T = len(x)
    line = x[0] + np.linspace(0, 1, T)[:, None] * (x[-1] - x[0]) if travel else np.zeros_like(x)
    return butter_lowpass(x - line, cutoff_hz, periodic=periodic) + line


def close_loop(q: np.ndarray, t: np.ndarray | None, rm: int, travel: bool):
    """make the last frame repeat the first: per joint, the rotation error last vs first is spread over the clip
    (slerp weights 0..1); the root-motion translation keeps its travel (a travelling loop) and closes the vertical,
    or returns to the start. Returns new q, t and the seam before closing (max degrees, root cm)."""
    T = len(q)
    w = np.linspace(0, 1, T)[:, None, None]
    err = qmul(q[0], qconj(q[-1]))                      # q0 = err * q_last
    seam_deg = float(np.degrees(qangle(q[0], q[-1]).max()))
    q2 = hemisphere(qmul(qexp(w * qlog(err)[None]), q))
    q2[-1] = q2[0]
    root_cm = 0.0
    if t is not None:
        t = t.copy()
        e = t[0, rm] - t[-1, rm]
        if travel:
            e = np.array([0.0, e[1], 0.0])
        root_cm = float(np.linalg.norm(e) * 100)
        t[:, rm] += w[:, :, 0] * e
    return q2, t, dict(seam_rot_deg=seam_deg, seam_root_cm=root_cm)


def resample(q: np.ndarray, t: np.ndarray, factor: float):
    """time-stretch by `factor` (> 1 = slower): slerp rotations, lerp translations; first and last frames kept"""
    T = len(q)
    n = max(2, int(round((T - 1) * factor)) + 1)
    x = np.linspace(0, T - 1, n)
    i0 = np.clip(np.floor(x).astype(int), 0, T - 2); f = (x - i0)[:, None, None]
    a, b = q[i0], q[i0 + 1]
    b = b * np.where(np.sum(a * b, -1, keepdims=True) < 0, -1.0, 1.0)
    rel = qlog(qmul(qconj(a), b))
    qo = hemisphere(qmul(a, qexp(f * rel)))
    to = t[i0] * (1 - f) + t[i0 + 1] * f
    return qo, to


# --------------------------------------------------------------------------------------------- GLB


def write_glb(path, sk: Skeleton, name: str, q: np.ndarray, t: np.ndarray, fps: float = FPS,
              rot_eps: float = 1e-6) -> dict:
    """glTF 2.0 binary: every skeleton joint as a node (rest TRS = the JSON's), one scene rooted at joint 0, one
    animation named `name`: a LINEAR rotation channel for every joint whose rotation leaves its rest, a translation
    channel on the root-motion joint. No mesh, no skin."""
    T, J = q.shape[:2]
    rm = sk.index(sk.root_motion)
    children = [[] for _ in range(J)]
    for j in range(J):
        if sk.parents[j] >= 0:
            children[int(sk.parents[j])].append(j)
    roots = [j for j in range(J) if sk.parents[j] < 0]
    if roots != [0]:
        raise ValueError(f"skeleton must have joint 0 as its only root, has {roots}")
    nodes = []
    for j in range(J):
        n = {"name": sk.names[j], "rotation": [float(x) for x in sk.r[j]], "translation": [float(x) for x in sk.t[j]],
             "scale": [float(x) for x in sk.s[j]]}
        if children[j]:
            n["children"] = children[j]
        nodes.append(n)
    blob = bytearray(); views = []; accs = []

    def add(arr: np.ndarray, typ: str, minmax: bool = False) -> int:
        a = np.ascontiguousarray(arr, np.float32)
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
        blob.extend(a.tobytes())
        acc = {"bufferView": len(views) - 1, "componentType": 5126, "count": int(a.shape[0]), "type": typ}
        if minmax:
            acc["min"] = [float(a.min())]; acc["max"] = [float(a.max())]
        accs.append(acc)
        return len(accs) - 1

    times = add(np.arange(T) / fps, "SCALAR", True)
    samplers, channels = [], []
    rest = np.broadcast_to(sk.r, q.shape)
    moved = [j for j in range(J) if float(qangle(q[:, j], rest[:, j]).max()) > rot_eps]
    for j in moved:
        samplers.append({"input": times, "output": add(q[:, j], "VEC4"), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": j, "path": "rotation"}})
    samplers.append({"input": times, "output": add(t[:, rm], "VEC3"), "interpolation": "LINEAR"})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": rm, "path": "translation"}})
    while len(blob) % 4:
        blob.append(0)
    doc = {"asset": {"version": "2.0", "generator": "scrib-motiongen creature (MQ25)"}, "scene": 0,
           "scenes": [{"name": sk.id, "nodes": [0]}], "nodes": nodes,
           "animations": [{"name": name, "samplers": samplers, "channels": channels}],
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accs}
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(out)
    return dict(rotation_channels=len(moved), frames=T)


def read_glb(path):
    """-> (doc, nodes TRS, animation) as written by write_glb (also reads any simple glTF of that shape):
    returns names, parents, rest t/r/s, times, {node: {path: values [T,k]}}"""
    data = Path(path).read_bytes()
    magic, ver, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or ver != 2 or length != len(data):
        raise ValueError(f"{path}: not a glTF 2.0 binary")
    jl, jt = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + jl])
    bl, bt = struct.unpack_from("<II", data, 20 + jl)
    if jt != 0x4E4F534A or bt != 0x004E4942:
        raise ValueError("bad chunk types")
    blob = data[28 + jl:28 + jl + bl]
    ncomp = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = doc["accessors"][i]; v = doc["bufferViews"][a["bufferView"]]
        if a["componentType"] != 5126:
            raise ValueError("only float accessors")
        arr = np.frombuffer(blob, np.float32, a["count"] * ncomp[a["type"]], v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return arr.reshape(a["count"], ncomp[a["type"]]).astype(np.float64)

    nodes = doc["nodes"]
    parents = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parents[c] = i
    an = doc["animations"][0]
    tracks, times = {}, None
    for ch in an["channels"]:
        s = an["samplers"][ch["sampler"]]
        if s.get("interpolation", "LINEAR") != "LINEAR":
            raise ValueError("only LINEAR")
        ti = acc(s["input"])[:, 0]
        times = ti if times is None else times
        if not np.allclose(ti, times):
            raise ValueError("channels with different key times")
        tracks.setdefault(ch["target"]["node"], {})[ch["target"]["path"]] = acc(s["output"])
    return dict(doc=doc, names=[n["name"] for n in nodes], parents=parents, anim_name=an["name"], times=times,
                r=np.array([n.get("rotation", [0, 0, 0, 1]) for n in nodes], np.float64),
                t=np.array([n.get("translation", [0, 0, 0]) for n in nodes], np.float64),
                s=np.array([n.get("scale", [1, 1, 1]) for n in nodes], np.float64), tracks=tracks,
                scene_roots=doc["scenes"][doc.get("scene", 0)]["nodes"])


def glb_pose(sk: Skeleton, g: dict):
    """the per-frame locals of a read GLB, checked against the skeleton (names, parents, rest TRS exactly)"""
    if g["names"] != sk.names:
        raise ValueError("node names differ from the skeleton")
    if [int(p) for p in sk.parents] != g["parents"]:
        raise ValueError("node hierarchy differs from the skeleton")
    if g["scene_roots"] != [0]:
        raise ValueError("scene root is not joint 0")
    for k in ("r", "t", "s"):
        if not np.allclose(g[k], getattr(sk, k), atol=1e-6):
            raise ValueError(f"rest {k} differs from the skeleton")
    T = len(g["times"])
    q = np.broadcast_to(sk.r, (T, len(sk.names), 4)).copy()
    t = np.broadcast_to(sk.t, (T, len(sk.names), 3)).copy()
    for j, tr in g["tracks"].items():
        if "rotation" in tr:
            q[:, j] = tr["rotation"]
        if "translation" in tr:
            t[:, j] = tr["translation"]
    return q, t


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------- metrics


def measures(P: np.ndarray, feet: list, H: float, rm_path: np.ndarray, fps: float = FPS) -> dict:
    """the evals/creatures/motion_metrics.py checks, in game model space (metres, Y up, ground y = 0):
    skate_ratio (of foot-frames within 0.03 BH of the clip's own floor, the share moving faster than 0.42 BH/s),
    jitter (mean joint acceleration, BH/s^2), travel (root-motion joint, horizontal, first -> last), foot height range."""
    p = P / H
    T = len(p); dur = (T - 1) / fps
    acc = np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=-1) * fps * fps
    disp = rm_path[-1] - rm_path[0]
    trav = float(np.hypot(disp[0], disp[2]))
    out = dict(frames=T, duration_s=round(dur, 4), jitter_bhps2=round(float(acc.mean()), 4),
               travel_m=round(trav, 4), speed_mps=round(trav / dur, 4), speed_bhps=round(trav / dur / H, 4))
    if feet:
        f = p[:, feet]
        floor = float(np.percentile(f[..., 1].min(1), 5))
        h = f[..., 1] - floor
        v = np.linalg.norm(f[1:, :, [0, 2]] - f[:-1, :, [0, 2]], axis=-1) * fps
        low = (h[1:] < 0.03) & (h[:-1] < 0.03)
        out.update(skate_ratio=round(float((v[low] > 0.42).mean()), 4) if low.any() else 0.0,
                   foot_height_min_m=round(float(P[:, feet, 1].min()), 4),
                   foot_height_range_m=round(float(P[:, feet, 1].max() - P[:, feet, 1].min()), 4))
    else:
        out.update(skate_ratio=None, foot_height_min_m=None, foot_height_range_m=None)
    return out


def seam(q: np.ndarray, P: np.ndarray, rm: int) -> dict:
    """first vs last frame: max local rotation difference (degrees), max joint position difference relative to the
    root-motion joint's ground point (cm)"""
    rel0 = P[0] - P[0, rm] * np.array([1, 0, 1]); rel1 = P[-1] - P[-1, rm] * np.array([1, 0, 1])
    below = [j for j in range(P.shape[1]) if j >= rm]     # the root-motion joint and the body under it (parents first:
    #                                                       the NIF root above it never travels)
    return dict(seam_deg=round(float(np.degrees(qangle(q[0][below], q[-1][below]).max())), 4),
                seam_cm=round(float(np.linalg.norm(rel0[below] - rel1[below], axis=-1).max() * 100), 4))


# --------------------------------------------------------------------------------------------- reference poses


def loop_range(g: dict) -> tuple[float, float]:
    return g.get("loop start", g["start"]), g.get("loop stop", g["stop"])


def plan_refs(groups: dict, actions: dict, frames: int = 60, fps: float = FPS) -> dict:
    """reference clips for in-betweening (60 frames; UniMate keeps frames 0,1,-2,-1):
    loops (idle, walk, run): the Morrowind loop's n whole cycles squeezed or stretched into the window (n chosen so the
      speed factor is nearest 1), so the kept ends are the same phase; `factor` = how much slower the result must be
      played to get Morrowind's tempo back (the build resamples by it).
    one-shots (attack): the Morrowind attack spread over the window; only its start and end poses are kept, so the
      model fills the 2 s at its own tempo (`factor` 1: a take is never sped up to Morrowind's 0.8 s, which made it
      6x jerkier on the guar).
    Returns {ref name: {times, cycles, loop, factor}}; cycles = how many loop lengths to add to the root (continuity)."""
    out = {}
    n1 = frames - 1
    for act, spec in actions.items():
        g = groups[spec["group"]]
        if spec.get("kind", "loop") == "loop":
            ls, le = loop_range(g); L = le - ls
            n = max(1, int(round(n1 / (L * fps))))
            ph = np.arange(frames) * n / n1
            cyc = np.minimum(np.floor(ph), n - 1)
            times = np.maximum(ls + (ph - cyc) * L, 0.0)     # a loop start before the timeline (-1 frame) would
                                                                 # sample no keyframe: a jump the feature filter drops
            out[act] = dict(times=times.tolist(), cycles=cyc.astype(int).tolist(), loop=[ls, le],
                            factor=n * L * fps / n1, n_cycles=n)
        else:
            # the attack's own poses at both ends (Morrowind's attack groups start and end in the stance): a stance ->
            # attack seam inside the reference is a jump UniMate's feature filter drops the clip for
            s, e = max(g["start"], 0.0), g["stop"]
            times = np.linspace(s, e, frames)
            out[act] = dict(times=times.tolist(), cycles=[0] * frames, loop=[s, e], factor=1.0, n_cycles=0)
    return out


# --------------------------------------------------------------------------------------------- pick


def pick(takes: list, mw: dict, gates: dict) -> dict:
    """gates, then the lowest jitter. takes: [{file, action, metrics...}]; mw: {action: metrics}."""
    out = {}
    for act in sorted({t["action"] for t in takes}):
        ref = mw.get(act, {})
        rows = []
        for t in [t for t in takes if t["action"] == act]:
            why = []
            m = t["metrics"]
            if act in gates.get("travel_actions", []) and ref.get("speed_mps"):
                need = gates["min_speed_share"] * ref["speed_mps"]
                if m["speed_mps"] < need:
                    why.append(f"speed {m['speed_mps']:.3f} m/s < {gates['min_speed_share']:.0%} of Morrowind's "
                               f"{ref['speed_mps']:.3f}")
            if gates.get("own_travel_min") and t.get("own_travel_share") is not None                     and t["own_travel_share"] < gates["own_travel_min"]:
                why.append(f"own travel {t['own_travel_share']:.2f} of Morrowind's < {gates['own_travel_min']}")
            if gates.get("max_seam_raw_bh") and t.get("seam_raw_cm") is not None                     and t["seam_raw_cm"] > gates["max_seam_raw_bh"] * t["bh"] * 100:
                why.append(f"raw seam {t['seam_raw_cm']:.1f} cm > {gates['max_seam_raw_bh']} BH")
            if m.get("skate_ratio") is not None and ref.get("skate_ratio") is not None:
                lim = ref["skate_ratio"] + gates["skate_margin"]
                if m["skate_ratio"] > lim:
                    why.append(f"skate {m['skate_ratio']:.3f} > Morrowind {ref['skate_ratio']:.3f} + {gates['skate_margin']}")
            if t.get("verify_max_cm", 0) > gates["max_verify_cm"]:
                why.append(f"GLB FK error {t['verify_max_cm']:.2f} cm > {gates['max_verify_cm']}")
            rows.append(dict(t, dropped=why))
        ok = [r for r in rows if not r["dropped"]]
        best = min(ok, key=lambda r: r["metrics"]["jitter_bhps2"]) if ok else None
        # nothing passes: the least bad (fewest failed gates, then skate, then jitter), marked, so the lab still shows
        # the creature and the numbers say how far it is
        fallback = None if ok or not rows else min(rows, key=lambda r: (len(r["dropped"]), r["metrics"].get("skate_ratio") or 0,
                                                                         r["metrics"]["jitter_bhps2"]))
        out[act] = dict(pick=best or fallback, below_gates=best is None and fallback is not None, takes=rows, morrowind=ref)
    return out
