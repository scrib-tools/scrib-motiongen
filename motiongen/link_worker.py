# SPDX-License-Identifier: GPL-3.0-or-later
"""`python -m motiongen link <recipes...> --out <dir>` (MG8): MotionBricks link pieces between given poses.

One process, one resident MotionBricks SOMA engine (TensorRT plan cached in `--trt-cache`). Runs in the MotionBricks
venv (Python 3.12, no torch): pose sources are read and the output written by `motiongen.soma` (numpy port of
Kimodo's rest conversion and BVH export). Per take: `<out>/<id>/<id>.<nn>.bvh` (SOMA-77, standard T-pose rest, like
every motiongen take) + `.prov.json` + `.contacts.json` (MotionBricks foot contacts), one `jobs.jsonl` line.
Resumable: a take whose BVH and provenance exist is skipped.

Per job: context = the 4 source frames ending on `from`, target = `target_poses` frames starting at `to`, placed
next to the context (README "link"); then one raw generation (endpoint correction off: its endpoint misses are the
correction size), and two corrected ones (the take, and a repeat that measures determinism). Then the hands (MG8b,
`hand_mode`): `slerp` (default) replaces the wrists' and fingers' local rotations with a slerp from the `from` pose to
the `to` pose over the piece, because the model ignores the target wrists (raw miss 29-53 deg) and the endpoint
correction would spread that miss over the piece; the rest of the body keeps the corrected model output. `model` keeps
the model's corrected hands (MG8 behaviour, the A/B arm). Hand contacts stay runtime IK.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from . import TOOL_VERSION, soma
from .hubcheck import BODY_JOINTS
from .links import (DEFAULT_MB_ROOT, MB_FPS, POSES_PER_TOKEN, TRIM_FRAMES, LinkJob, PieceJob, PoseRef,
                    link_frames, link_plan_line, load_links, plan_links)
from .poses import BODY, PoseBook, load_poses

MODEL_NAME = "MotionBricks-SOMA-RP-v1"
HAND_MODES = ("slerp", "model")
WRISTS = ("LeftHand", "RightHand")  # the slerped joints are these and every joint below them (fingers, End joints)


# ---------------------------------------------------------------- poses (numpy, no GPU)


class Sources:
    """Pose source BVHs, read once: T-pose locals + root (m); key poses (`pose:`) built by a `PoseBook` as one frame."""

    def __init__(self, root: Path | None, book: PoseBook | None = None):
        self.root = root
        self.book = book if book is not None else PoseBook(root)

    def clip(self, ref: PoseRef) -> tuple[np.ndarray, np.ndarray, Path]:
        if ref.pose:
            b = self.book.build(ref.pose)
            return b.local[None].copy(), b.root[None].copy(), Path(f"pose:{ref.pose}")
        path = ref.resolve(self.root)
        if not path.exists():
            raise FileNotFoundError(f"{ref.label()}: {path} not found (relative paths resolve against --hub-root)")
        local, root, _rest, fps = soma.read_soma_bvh(path)
        if abs(fps - MB_FPS) > 1e-3:
            raise ValueError(f"{path}: {fps:g} fps; MotionBricks runs at {MB_FPS} Hz")
        return local, root, path

    @staticmethod
    def frame_of(ref: PoseRef, n: int) -> int:
        k = 0 if ref.at == "start" else n - 1 if ref.at == "end" else int(ref.at)
        if not 0 <= k < n:
            raise ValueError(f"{ref.label()}: frame {k} outside the take ({n} frames)")
        return k


def _feet(local: np.ndarray, root: np.ndarray) -> tuple[float, np.ndarray]:
    """(heading rad, mean ankle XZ) of one pose; heading from the ankles-to-toes vector, 0 = +Z, + toward +X."""
    w = soma.world_positions(local[None], root[None])[0]
    ix = soma.rest()["index"]
    f = w[ix["LeftToeBase"]] + w[ix["RightToeBase"]] - w[ix["LeftFoot"]] - w[ix["RightFoot"]]
    return math.atan2(f[0], f[2]), 0.5 * (w[ix["LeftFoot"]] + w[ix["RightFoot"]])[[0, 2]]


def _place(local: np.ndarray, root: np.ndarray, yaw: float, pivot_xz, t_xz) -> tuple[np.ndarray, np.ndarray]:
    """Turn the poses by `yaw` about the vertical through `pivot_xz`, then move them by `t_xz`."""
    r = soma.rot_y(yaw)
    pv = np.array([pivot_xz[0], 0.0, pivot_xz[1]])
    local = local.copy()
    local[:, 0] = r @ local[:, 0]
    root = (root - pv) @ r.T + pv + np.array([t_xz[0], 0.0, t_xz[1]])
    return local, root


def place_target(ctx: tuple[np.ndarray, np.ndarray], tgt: tuple[np.ndarray, np.ndarray], placement) -> tuple:
    """Target frames placed against the context's last pose: turned to its heading, then `feet` puts the mean ankle
    XZ on the context's (feet stay planted), `root` / `seam` the pelvis XZ; {dx, dz, dyaw} = `feet`, then turned by
    dyaw (deg) and moved dx (to the character's left) / dz (forward) in the context's heading frame."""
    (cl, cr), (tl, tr) = ctx, tgt
    hc, ac = _feet(cl[-1], cr[-1])
    ht, at = _feet(tl[0], tr[0])
    tl, tr = _place(tl, tr, hc - ht, tr[0, [0, 2]], (0.0, 0.0))
    if placement in ("root", "seam"):
        return _place(tl, tr, 0.0, (0, 0), cr[-1, [0, 2]] - tr[0, [0, 2]])
    _, at = _feet(tl[0], tr[0])
    tl, tr = _place(tl, tr, 0.0, (0, 0), ac - at)
    if isinstance(placement, dict):
        off = soma.rot_y(hc) @ np.array([placement["dx"], 0.0, placement["dz"]])
        tl, tr = _place(tl, tr, math.radians(placement["dyaw"]), ac, off[[0, 2]])
    return tl, tr


def body_error(a_local: np.ndarray, a_root: np.ndarray, b_local: np.ndarray, b_root: np.ndarray,
               joints: tuple[str, ...] = BODY_JOINTS) -> dict:
    """One pose vs another (T-pose locals, same world frame): max local rotation over `joints` (default the 26 body
    joints; deg, with its joint) and pelvis distance (cm)."""
    ix = soma.rest()["index"]
    j = [ix[n] for n in joints]
    ang = soma.angle_deg(a_local[j], b_local[j])
    w = int(np.argmax(ang))
    return {"rot_max_deg": round(float(ang[w]), 3), "joint": joints[w],
            "root_cm": round(float(np.linalg.norm(a_root - b_root)) * 100, 3)}


def joint_errors(a_local: np.ndarray, b_local: np.ndarray) -> dict[str, float]:
    """Local rotation angle (deg) per body joint, one pose vs another."""
    j = [soma.rest()["index"][n] for n in BODY_JOINTS]
    ang = soma.angle_deg(a_local[j], b_local[j])
    return {n: round(float(a), 2) for n, a in zip(BODY_JOINTS, ang)}


# ---------------------------------------------------------------- hands (MG8b)


def hand_joints() -> list[int]:
    """SOMA-77 indices of the wrists (`WRISTS`) and every joint below them (fingers and their End joints)."""
    r = soma.rest()
    keep: set[int] = set()
    for i, (n, p) in enumerate(zip(r["names"], r["parents"])):
        if n in WRISTS or p in keep:
            keep.add(i)
    return sorted(keep)


def smoothstep(t: np.ndarray) -> np.ndarray:
    """3t^2 - 2t^3: 0 -> 1 with zero slope at both ends."""
    return t * t * (3.0 - 2.0 * t)


def slerp_hands(local: np.ndarray, a: np.ndarray, b: np.ndarray, joints: list[int] | None = None) -> np.ndarray:
    """`local` (n, 77, 3, 3) T-pose locals with the `joints` (default `hand_joints()`) replaced by
    a @ (a^T b)^w(i), w = smoothstep(i / (n - 1)): the shortest-arc slerp from pose `a` (77, 3, 3; the `from` end) to
    pose `b` (the `to` end), exact at both ends.

    Ease: smoothstep, not the endpoint correction's linear weight. The slerp replaces the whole wrist motion (the
    correction only adds a delta to a moving pose), so a linear weight would start and stop the hand at constant speed
    out of the held hub poses: a velocity step at both ends. Smoothstep starts and ends at rest; its peak speed is 1.5x
    the mean. A right-multiplied slerp is the same rotation path in the T-pose and the BONES-SEED rest conventions
    (the rest offsets conjugate a^T b), so slerping T-pose locals is exact for either."""
    j = hand_joints() if joints is None else joints
    n = len(local)
    out = local.copy()
    if n < 2:
        return out
    A, B = a[j], b[j]
    q = soma.mat_to_quat(np.swapaxes(A, -1, -2) @ B)  # (J, 4) x y z w, w >= 0: shortest arc
    s = np.linalg.norm(q[:, :3], axis=-1)
    theta = 2.0 * np.arctan2(s, q[:, 3])  # (J,)
    axis = q[:, :3] / np.maximum(s, 1e-12)[:, None]  # zero for an identity relative rotation
    w = smoothstep(np.arange(n) / (n - 1))  # (n,)
    half = 0.5 * w[:, None] * theta[None]  # (n, J)
    qt = np.concatenate([axis[None] * np.sin(half)[..., None], np.cos(half)[..., None]], -1)
    out[:, j] = A[None] @ soma.quat_to_mat(qt)
    out[-1, j] = B  # exact end (the quaternion round trip is ~1e-16 off)
    return out


def apply_hand_mode(local: np.ndarray, a: np.ndarray, b: np.ndarray, hand_mode: str) -> np.ndarray:
    """MG8b hand step: `slerp` = `slerp_hands`, `model` = the model's corrected hands unchanged (MG8)."""
    if hand_mode == "model":
        return local
    if hand_mode == "slerp":
        return slerp_hands(local, a, b)
    raise ValueError(f"hand_mode '{hand_mode}': expected one of {HAND_MODES}")


def wrist_speed_max(local: np.ndarray, fps: float) -> dict[str, float]:
    """Per wrist: the largest frame-to-frame local rotation over the piece, as deg/s."""
    ix = soma.rest()["index"]
    return {n: round(float(soma.angle_deg(local[:-1, ix[n]], local[1:, ix[n]]).max() * fps), 1) for n in WRISTS}


# ---------------------------------------------------------------- MotionBricks


def _git_head(repo: Path) -> str | None:
    try:
        head = (repo / ".git" / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        f = repo / ".git" / ref
        if f.exists():
            return f.read_text().strip()
        for line in (repo / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref) or line.endswith(" refs/remotes/origin/" + ref.rsplit("/", 1)[-1]):
                return line.split()[0]
    except OSError:
        pass
    return None


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


class MotionBricksWorker:
    def __init__(self, precision: str, cache_dir: Path):
        import warp as wp

        import motionbricks
        from motionbricks.inference.builder import TensorRTBuildOptions
        from motionbricks.io import utils as io_utils
        from motionbricks.model.soma.contract import SOMA_N1_FP16_ONNX_PATH, SOMA_N1_FP32_ONNX_PATH
        from motionbricks.model.soma.engine import MotionBricksSOMAEngine

        if getattr(motionbricks, "__file__", None) is None:  # `python -m` from the clone's parent folder
            raise RuntimeError(f"motionbricks imported as a namespace package from {list(motionbricks.__path__)}: "
                               "run motiongen link from another folder (the clone's folder shadows the package)")
        repo = Path(motionbricks.__file__).resolve().parents[1]
        self.wp = wp
        self.dev = wp.get_device("cuda:0")
        self.skel = io_utils.get_soma_human_model().skeleton
        names = [self.skel.joint_name(i) for i in range(self.skel.num_joints)]
        r = soma.rest()
        if sorted(names) != sorted(r["names"]):
            raise RuntimeError(f"MotionBricks skeleton is not SOMA-77 without Root ({len(names)} joints)")
        self.mb_from_k = np.array([r["index"][n] for n in names])  # MB joint i = Kimodo joint mb_from_k[i]
        self.k_from_mb = np.argsort(self.mb_from_k)
        self.seed_off = soma.bone_offsets("seed")
        onnx = SOMA_N1_FP16_ONNX_PATH if precision == "fp16" else SOMA_N1_FP32_ONNX_PATH
        t0 = time.perf_counter()
        self.eng = MotionBricksSOMAEngine(onnx, build_options=TensorRTBuildOptions(enable_fp16=precision == "fp16"),
                                          cache_dir=cache_dir, logger_severity="WARNING")
        self.load_s = time.perf_counter() - t0
        self.ctx, self.tgt = self.eng.create_input(self.skel), self.eng.create_input(self.skel)
        self.out = self.eng.create_output(self.skel)
        self.provenance = {
            "worker": "motionbricks", "model": MODEL_NAME, "precision": precision, "onnx": Path(str(onnx)).name,
            "motionbricks_version": getattr(motionbricks, "__version__", None) or _version("motionbricks"),
            "motionbricks_git": _git_head(repo), "tensorrt": _version("tensorrt-cu12") or _version("tensorrt"),
            "warp": _version("warp-lang"), "fps": MB_FPS,
        }

    def to_mb(self, local: np.ndarray, root: np.ndarray) -> np.ndarray:
        """T-pose locals + root -> MotionBricks local transforms (n, J, 7): BONES-SEED rest, p xyz (m), q xyzw."""
        q = soma.mat_to_quat(soma.from_standard_tpose(local))
        p = np.broadcast_to(self.seed_off, local.shape[:2] + (3,)).copy()
        p[:, 0] = root
        return np.concatenate([p, q], -1)[:, self.mb_from_k].astype(np.float32)

    def from_mb(self, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = poses[:, self.k_from_mb].astype(np.float64)
        return soma.to_standard_tpose(soma.quat_to_mat(k[..., 3:])), k[:, 0, :3]

    def generate(self, ctx_mb: np.ndarray, tgt_mb: np.ndarray, tokens: tuple[int, ...], correct: bool) -> tuple:
        from motionbricks.model.config import MotionBricksInferenceConfig

        wp = self.wp
        # The input arrays are uploaded on the device's default stream and read on the engine's stream: wait for the
        # upload, and keep the arrays alive until the engine is done. Without both, a generation could read a stale or
        # freed input and return the context pose as the motion (2026-12-02: keys missed by exactly the stand-to-sit
        # distance, 86 deg / 62 cm, on the first call and now and then after; MQ20 spike).
        ctx_wp = wp.array(ctx_mb, dtype=wp.transform, device=self.dev)
        tgt_wp = wp.array(tgt_mb, dtype=wp.transform, device=self.dev)
        wp.synchronize_device(self.dev)
        self.ctx.update_from_poses(ctx_wp, stream=self.eng.stream)
        self.tgt.update_from_poses(tgt_wp, stream=self.eng.stream)
        cfg = MotionBricksInferenceConfig(allowed_token_counts=tokens, correct_generated_diff=correct)
        t = time.perf_counter()
        self.eng.generate_animation(self.ctx, self.tgt, self.out, config=cfg)
        self.eng.synchronize()
        wp.synchronize_device(self.dev)
        del ctx_wp, tgt_wp
        ms = (time.perf_counter() - t) * 1e3
        n = self.out.num_frames
        return self.out.poses.numpy()[:n].copy(), self.out.foot_contacts.numpy()[:n].copy(), ms

    def close(self) -> None:
        self.eng.close()


# ---------------------------------------------------------------- jobs


def _ref_prov(ref: PoseRef, path: Path, frame: int, end: str, sources: Sources | None = None) -> dict:
    if ref.pose:
        b = sources.book.build(ref.pose) if sources is not None else None
        hub = {f"{end}_hub": b.hub} if b is not None and b.hub else {}
        return {f"{end}_pose": ref.pose, **hub}
    if ref.hub:
        return {f"{end}_hub": ref.hub}
    return {f"{end}_clip": {"path": str(path), "frame": frame}}


def run_job(job: LinkJob, worker, sources: Sources, out: Path, hand_mode: str = "slerp") -> dict:
    """One take. `worker` = a `MotionBricksWorker` (or any object with its to_mb / from_mb / generate / provenance)."""
    t0 = time.perf_counter()
    sl, sr, spath = sources.clip(job.src)
    dl, dr, dpath = sources.clip(job.dst)
    k = Sources.frame_of(job.src, len(sl))
    h = Sources.frame_of(job.dst, len(dl))
    ci = [max(0, k - POSES_PER_TOKEN + 1 + i) for i in range(POSES_PER_TOKEN)]
    ti = [min(len(dl) - 1, h + i) for i in range(job.target_poses)]
    ctx = (sl[ci], sr[ci])
    tgt = place_target(ctx, (dl[ti], dr[ti]), job.placement)
    ctx_mb, tgt_mb = worker.to_mb(*ctx), worker.to_mb(*tgt)
    raw, _, raw_ms = worker.generate(ctx_mb, tgt_mb, job.tokens, correct=False)
    poses, contacts, ms = worker.generate(ctx_mb, tgt_mb, job.tokens, correct=True)
    again, _, _ = worker.generate(ctx_mb, tgt_mb, job.tokens, correct=True)
    local, root = worker.from_mb(poses)
    local = apply_hand_mode(local, ctx[0][-1], tgt[0][0], hand_mode)
    rl, rr = worker.from_mb(raw)
    bvh, prov_path = job.outputs(out)
    bvh.parent.mkdir(parents=True, exist_ok=True)
    soma.write_bvh(bvh, local, root, MB_FPS)
    n = len(local)
    names = soma.rest()["names"]
    hands = {names[i] for i in hand_joints()} if hand_mode == "slerp" else set()
    corrected = tuple(j for j in BODY_JOINTS if j not in hands)  # joints whose model output the correction moves
    stats = {
        "frames": n, "tokens": (n + TRIM_FRAMES) // POSES_PER_TOKEN, "seconds": round(n / MB_FPS, 3),
        "start_error": body_error(local[0], root[0], ctx[0][-1], ctx[1][-1]),
        "end_error": body_error(local[-1], root[-1], tgt[0][0], tgt[1][0]),
        "correction": {"start": body_error(rl[0], rr[0], ctx[0][-1], ctx[1][-1], corrected),
                       "end": body_error(rl[-1], rr[-1], tgt[0][0], tgt[1][0], corrected),
                       "joints": "body without the slerped wrists" if hands else "body",
                       "per_joint": {"start": joint_errors(rl[0], ctx[0][-1]), "end": joint_errors(rl[-1], tgt[0][0])},
                       "raw_frames": len(rl)},
        "wrist_speed_max_deg_s": wrist_speed_max(local, MB_FPS),
        "deterministic": bool(again.shape == poses.shape and np.abs(again - poses).max() < 1e-5),
        "generate_ms": round(ms, 2), "raw_generate_ms": round(raw_ms, 2),
    }
    prov = {
        "tool": "motiongen", "tool_version": TOOL_VERSION, **worker.provenance,
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "id": job.stem(), "link": job.id, "kind": job.kind, "take": job.take,
        **_ref_prov(job.src, spath, k, "from", sources), **_ref_prov(job.dst, dpath, h, "to", sources),
        "context_frames": ci, "target_frames": ti, "target_poses": job.target_poses,
        "allowed_tokens": list(job.tokens), "placement": job.placement, "endpoint_correction": True,
        "hand_mode": hand_mode,
        **({"hand_slerp": {"joints": len(hands), "roots": list(WRISTS), "ease": "smoothstep",
                           "from": "last context pose", "to": "first target pose"}} if hands else {}),
        **stats,
        "recipe": job.source,
        "bvh": {"skeleton": "somaskel77", "units": "cm", "up": "+Y", "rest_pose": "standard T-pose",
                "hips_translation": "absolute (cm); the Hips OFFSET is a dummy (0,100,0)"},
        "contacts": bvh.with_suffix(".contacts.json").name,
        "reproduce": "same sources, frames, placement, allowed_tokens, model precision (deterministic: see field)",
    }
    bvh.with_suffix(".contacts.json").write_text(json.dumps({
        "columns": ["heel_l", "toe_l", "heel_r", "toe_r"], "fps": MB_FPS,
        "contacts": np.round(contacts, 3).tolist()}), encoding="utf-8")
    tmp = prov_path.with_name(prov_path.name + ".tmp")
    tmp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    os.replace(tmp, prov_path)
    stats["wall_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    return stats


def toward(a_local, a_root, b_local, b_root, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The poses a share `w` (n,) of the way from pose a to pose b (slerp per joint)."""
    q = soma.mat_to_quat(np.swapaxes(a_local, -1, -2) @ b_local)
    s = np.linalg.norm(q[:, :3], axis=-1, keepdims=True)
    half = np.arctan2(s, q[:, 3:]) * w[:, None, None]
    rel = np.concatenate([q[:, :3] / np.maximum(s, 1e-12) * np.sin(half), np.cos(half)], -1)
    return a_local[None] @ soma.quat_to_mat(rel), a_root + (b_root - a_root) * w[:, None]


def _segment(worker, ctx: tuple, tgt: tuple, tokens: tuple[int, ...], hand_mode: str, corrected: tuple[str, ...]) -> dict:
    """One MotionBricks segment ctx -> tgt (corrected take, raw miss, determinism repeat, hand step), as run_job."""
    ctx_mb, tgt_mb = worker.to_mb(*ctx), worker.to_mb(*tgt)
    raw, _, raw_ms = worker.generate(ctx_mb, tgt_mb, tokens, correct=False)
    poses, contacts, ms = worker.generate(ctx_mb, tgt_mb, tokens, correct=True)
    again, _, _ = worker.generate(ctx_mb, tgt_mb, tokens, correct=True)
    local, root = worker.from_mb(poses)
    local = apply_hand_mode(local, ctx[0][-1], tgt[0][0], hand_mode)
    rl, rr = worker.from_mb(raw)
    return {"local": local, "root": root, "contacts": contacts, "ms": ms, "raw_ms": raw_ms,
            "deterministic": bool(again.shape == poses.shape and np.abs(again - poses).max() < 1e-5),
            "corr_start": body_error(rl[0], rr[0], ctx[0][-1], ctx[1][-1], corrected),
            "corr_end": body_error(rl[-1], rr[-1], tgt[0][0], tgt[1][0], corrected),
            "pj_start": joint_errors(rl[0], ctx[0][-1]), "pj_end": joint_errors(rl[-1], tgt[0][0]), "raw_frames": len(rl)}


def run_hub_loop(job: LinkJob, worker, sources: Sources, out: Path, hand_mode: str = "slerp") -> dict:
    """AN26a hub loop: a loop take made exact on its hub, one joined take = link in + the clip + link out.

    Link in: context = the hub (its source's 4 frames up to the hub frame), target = the clip's first frames, the whole
    clip turned to the hub's heading with its pelvis XZ on the hub's (`root` placement). Link out: context = the placed
    clip's last 4 frames, target = the hub frames exactly where the take started (no placement: the link absorbs the
    clip's drift, so the loop closes in place). Joined = in + clip[1:] + out[1:] (the shared end frames once); first and
    last frame = the hub pose, the hub's pelvis XZ and heading at both ends."""
    t0 = time.perf_counter()
    hl, hr, hpath = sources.clip(job.src)
    cl, cr, cpath = sources.clip(job.dst)
    h = Sources.frame_of(job.src, len(hl))
    ci = [max(0, h - POSES_PER_TOKEN + 1 + i) for i in range(POSES_PER_TOKEN)]
    hi = [min(len(hl) - 1, h + i) for i in range(job.target_poses)]
    hub_ctx, hub_tgt = (hl[ci], hr[ci]), (hl[hi], hr[hi])
    pl, pr = place_target(hub_ctx, (cl, cr), "root")  # the whole clip, placed against the hub
    names = soma.rest()["names"]
    hands = {names[i] for i in hand_joints()} if hand_mode == "slerp" else set()
    corrected = tuple(j for j in BODY_JOINTS if j not in hands)
    a = _segment(worker, hub_ctx, (pl[: job.target_poses], pr[: job.target_poses]), job.tokens, hand_mode, corrected)
    tail = [len(pl) - POSES_PER_TOKEN + i for i in range(POSES_PER_TOKEN)]
    b = _segment(worker, (pl[tail], pr[tail]), hub_tgt, job.tokens, hand_mode, corrected)
    local = np.concatenate([a["local"], pl[1:], b["local"][1:]])
    root = np.concatenate([a["root"], pr[1:], b["root"][1:]])
    bvh, prov_path = job.outputs(out)
    bvh.parent.mkdir(parents=True, exist_ok=True)
    soma.write_bvh(bvh, local, root, MB_FPS)
    na, nb = len(a["local"]), len(b["local"])
    stats = {
        "frames": len(local), "seconds": round(len(local) / MB_FPS, 3),
        "tokens": [(na + TRIM_FRAMES) // POSES_PER_TOKEN, (nb + TRIM_FRAMES) // POSES_PER_TOKEN],
        "parts": {"link_in": [0, na - 1], "clip": [na - 1, na + len(pl) - 2], "link_out": [na + len(pl) - 2, len(local) - 1]},
        "start_error": body_error(local[0], root[0], hl[h], hr[h]),
        "end_error": body_error(local[-1], root[-1], hl[h], hr[h]),
        "correction": {"start": a["corr_start"], "end": b["corr_end"],
                       "inner": {"in_end": a["corr_end"], "out_start": b["corr_start"]},
                       "joints": "body without the slerped wrists" if hands else "body",
                       "per_joint": {"start": a["pj_start"], "end": b["pj_end"]},
                       "raw_frames": [a["raw_frames"], b["raw_frames"]]},
        "wrist_speed_max_deg_s": wrist_speed_max(local, MB_FPS),
        "deterministic": a["deterministic"] and b["deterministic"],
        "generate_ms": round(a["ms"] + b["ms"], 2), "raw_generate_ms": round(a["raw_ms"] + b["raw_ms"], 2),
    }
    prov = {
        "tool": "motiongen", "tool_version": TOOL_VERSION, **worker.provenance,
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "id": job.stem(), "link": job.id, "kind": job.kind, "take": job.take,
        "from_hub": job.src.hub, "to_hub": job.src.hub, "hub_source": {"path": str(hpath), "frame": h},
        "clip": {"path": str(cpath), "frames": len(cl)},
        "context_frames": ci, "target_frames": hi, "target_poses": job.target_poses,
        "allowed_tokens": list(job.tokens), "placement": "hub_loop (clip: root on the hub; hub: at the start)",
        "endpoint_correction": True, "hand_mode": hand_mode,
        **({"hand_slerp": {"joints": len(hands), "roots": list(WRISTS), "ease": "smoothstep",
                           "from": "last context pose", "to": "first target pose", "per": "link"}} if hands else {}),
        **stats,
        "recipe": job.source,
        "bvh": {"skeleton": "somaskel77", "units": "cm", "up": "+Y", "rest_pose": "standard T-pose",
                "hips_translation": "absolute (cm); the Hips OFFSET is a dummy (0,100,0)"},
        "contacts": bvh.with_suffix(".contacts.json").name,
        "reproduce": "same hub, clip, allowed_tokens, model precision (deterministic: see field)",
    }
    nc = len(pl) - 1
    contacts = np.concatenate([a["contacts"], np.full((nc, a["contacts"].shape[1]), np.nan), b["contacts"][1:]])
    bvh.with_suffix(".contacts.json").write_text(json.dumps({
        "columns": ["heel_l", "toe_l", "heel_r", "toe_r"], "fps": MB_FPS, "clip_frames": "null (no MotionBricks contacts)",
        "contacts": [[None if np.isnan(x) else round(float(x), 3) for x in r] for r in contacts]}), encoding="utf-8")
    tmp = prov_path.with_name(prov_path.name + ".tmp")
    tmp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    os.replace(tmp, prov_path)
    stats["wall_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    return stats


PEN_REPORT_CM = 2.0  # penetration deeper than this counts a frame in `frames_over` (report threshold, a measure only)


def penetration(world: np.ndarray, solids) -> list[dict]:
    """Body joints (`poses.BODY`) inside the floor (y < 0) or inside a solid box, over a piece's frames (T, 77, 3):
    per solid, the deepest point (cm: its distance to the nearest face), its joint and frame, and the frames deeper
    than `PEN_REPORT_CM`."""
    ix = soma.rest()["index"]
    j = [ix[n] for n in BODY]
    p = world[:, j]
    out = []
    boxes = [("floor", None)] + [(f"solid{i}", b) for i, b in enumerate(solids)]
    for name, b in boxes:
        if b is None:
            depth = np.maximum(0.0, -p[..., 1])
        else:
            lo, hi = np.array(b[0]), np.array(b[1])
            inside = np.all((p > lo) & (p < hi), -1)
            depth = np.where(inside, np.minimum(p - lo, hi - p).min(-1), 0.0)
        f, k = np.unravel_index(int(np.argmax(depth)), depth.shape)
        out.append({"solid": name, **({"box": [list(b[0]), list(b[1])]} if b is not None else {}),
                    "max_cm": round(float(depth[f, k]) * 100, 2), "joint": BODY[k], "frame": int(f),
                    "frames_over": int((depth.max(-1) * 100 > PEN_REPORT_CM).sum())})
    return out


def run_pose_piece(job: PieceJob, worker, sources: Sources, out: Path, hand_mode: str = "slerp") -> dict:
    """MQ10b pose piece: one MotionBricks segment per key after the first, each from the last 4 output frames
    (context) to the key (target), endpoint correction on, so every key is reached exactly. Joined = segment 1 +
    every later segment without its first frame (it repeats the previous key). `hold_s` repeats a key frame after the
    piece reaches it (the first key's hold comes before segment 1). Placement `pose` keeps each key where its pose puts
    it (placed poses share the slot frame); `feet` / `root` / {dx, dz, dyaw} place it against the context as a link."""
    t0 = time.perf_counter()
    names = soma.rest()["names"]
    hands = {names[i] for i in hand_joints()} if hand_mode == "slerp" else set()
    corrected = tuple(j for j in BODY_JOINTS if j not in hands)
    k0 = job.keys[0]
    l0, r0, p0 = sources.clip(k0.ref)
    f0 = Sources.frame_of(k0.ref, len(l0))
    ci = [max(0, f0 - POSES_PER_TOKEN + 1 + i) for i in range(POSES_PER_TOKEN)]
    loc = [l0[f0][None]] * (1 + k0.hold)
    rt = [r0[f0][None]] * (1 + k0.hold)
    con = [np.full((1 + k0.hold, 4), np.nan)]
    ctx = (np.concatenate([l0[ci], np.repeat(l0[f0][None], k0.hold, 0)])[-POSES_PER_TOKEN:],
           np.concatenate([r0[ci], np.repeat(r0[f0][None], k0.hold, 0)])[-POSES_PER_TOKEN:])
    keys = [{"name": k0.name, "pose": k0.ref.label(), "frame": k0.hold, "hold": k0.hold,
             "error": body_error(l0[f0], r0[f0], l0[f0], r0[f0])}]
    segs = []
    n = 1 + k0.hold
    for i, k in enumerate(job.keys[1:], 1):
        kl, kr, _ = sources.clip(k.ref)
        h = Sources.frame_of(k.ref, len(kl))
        ti = [min(len(kl) - 1, h + j) for j in range(job.target_poses)]
        if k.extra.get("flow") and i + 1 < len(job.keys):  # passed, not reached: the target's frames already move on
            nl, nr, _ = sources.clip(job.keys[i + 1].ref)
            m = link_frames(job.keys[i + 1].tokens[0])
            kl, kr = toward(kl[h], kr[h], nl[0], nr[0], np.arange(job.target_poses) / m)
            ti = list(range(job.target_poses))
        tgt = (kl[ti], kr[ti]) if k.placement == "pose" else place_target(ctx, (kl[ti], kr[ti]), k.placement)
        s = _segment(worker, ctx, tgt, k.tokens, hand_mode, corrected)
        sl, sr, sc = s["local"][1:], s["root"][1:], s["contacts"][1:]
        loc += [sl, np.repeat(sl[-1:], k.hold, 0)]
        rt += [sr, np.repeat(sr[-1:], k.hold, 0)]
        con += [sc, np.full((k.hold, sc.shape[1]), np.nan)]
        n += len(sl)
        keys.append({"name": k.name, "pose": k.ref.label(), "frame": n - 1, "hold": k.hold,
                     "error": body_error(sl[-1], sr[-1], tgt[0][0], tgt[1][0])})
        n += k.hold
        segs.append({"to": k.name, "frames": len(s["local"]), "tokens": (len(s["local"]) + TRIM_FRAMES) // POSES_PER_TOKEN,
                     "allowed_tokens": list(k.tokens), "placement": k.placement,
                     "correction": {"start": s["corr_start"], "end": s["corr_end"]},
                     "generate_ms": round(s["ms"], 2), "deterministic": s["deterministic"]})
        L, R = np.concatenate(loc), np.concatenate(rt)
        ctx = (L[-POSES_PER_TOKEN:], R[-POSES_PER_TOKEN:])
    local, root = np.concatenate(loc), np.concatenate(rt)
    contacts = np.concatenate(con)
    bvh, prov_path = job.outputs(out)
    bvh.parent.mkdir(parents=True, exist_ok=True)
    soma.write_bvh(bvh, local, root, MB_FPS)
    world = soma.world_positions(local, root)
    stats = {
        "frames": len(local), "seconds": round(len(local) / MB_FPS, 3), "tokens": [s["tokens"] for s in segs],
        "keys": keys, "segments": segs,
        "start_error": keys[0]["error"], "end_error": keys[-1]["error"],
        "key_error_max_deg": max(k["error"]["rot_max_deg"] for k in keys),
        "correction": {"start": segs[0]["correction"]["start"], "end": segs[-1]["correction"]["end"],
                       "max_deg": max(max(s["correction"]["start"]["rot_max_deg"], s["correction"]["end"]["rot_max_deg"])
                                      for s in segs),
                       "joints": "body without the slerped wrists" if hands else "body"},
        "penetration": penetration(world, job.solids),
        "wrist_speed_max_deg_s": wrist_speed_max(local, MB_FPS),
        "deterministic": all(s["deterministic"] for s in segs),
        "generate_ms": round(sum(s["generate_ms"] for s in segs), 2),
    }
    first = _ref_prov(job.src, p0, f0, "from", sources)
    last = _ref_prov(job.dst, Path(""), 0, "to", sources)
    prov = {
        "tool": "motiongen", "tool_version": TOOL_VERSION, **worker.provenance,
        "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "id": job.stem(), "link": job.id, "kind": job.kind, "take": job.take, **first, **last,
        "target_poses": job.target_poses, "endpoint_correction": True, "hand_mode": hand_mode,
        **({"hand_slerp": {"joints": len(hands), "roots": list(WRISTS), "ease": "smoothstep", "per": "segment",
                           "from": "last context pose", "to": "key pose"}} if hands else {}),
        **stats, "recipe": job.source,
        "bvh": {"skeleton": "somaskel77", "units": "cm", "up": "+Y", "rest_pose": "standard T-pose",
                "hips_translation": "absolute (cm); the Hips OFFSET is a dummy (0,100,0)"},
        "contacts": bvh.with_suffix(".contacts.json").name,
        "reproduce": "same poses, keys, tokens, placement, model precision (deterministic: see field)",
    }
    bvh.with_suffix(".contacts.json").write_text(json.dumps({
        "columns": ["heel_l", "toe_l", "heel_r", "toe_r"], "fps": MB_FPS, "hold_frames": "null (held key pose)",
        "contacts": [[None if np.isnan(x) else round(float(x), 3) for x in r] for r in contacts]}), encoding="utf-8")
    tmp = prov_path.with_name(prov_path.name + ".tmp")
    tmp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    os.replace(tmp, prov_path)
    stats["wall_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    return stats


def _piece_row(job: PieceJob, s: dict) -> str:
    pen = "; ".join(f"{p['solid']} {p['max_cm']:.1f} {p['joint']}@{p['frame']} ({p['frames_over']}f)"
                    for p in s["penetration"])
    seg = "+".join(f"{g['frames']}" for g in s["segments"])
    return (f"| {job.stem()} | {' -> '.join(k['name'] for k in s['keys'])} | {s['frames']} ({seg}) | "
            f"{s['key_error_max_deg']:.2f} | {s['correction']['max_deg']:.1f} | {pen} | {s['generate_ms']:.1f} | "
            f"{'yes' if s['deterministic'] else 'NO'} |")


def _row(job: LinkJob, s: dict) -> str:
    c = s["correction"]
    e = lambda d: f"{d['rot_max_deg']:.2f}/{d['root_cm']:.2f}"
    tok = "+".join(map(str, s["tokens"])) if isinstance(s["tokens"], list) else s["tokens"]
    return (f"| {job.stem()} | {job.src.label()} -> {job.dst.label()} | {s['frames']} ({tok}t) | "
            f"{e(s['start_error'])} | {e(s['end_error'])} | {c['start']['rot_max_deg']:.1f} {c['start']['joint']} / "
            f"{c['start']['root_cm']:.1f} | {c['end']['rot_max_deg']:.1f} {c['end']['joint']} / {c['end']['root_cm']:.1f} | "
            f"{s['generate_ms']:.1f} | {'yes' if s['deterministic'] else 'NO'} |")


def cmd_link(args) -> int:
    out = Path(args.out)
    hub_root = Path(args.hub_root) if args.hub_root else out
    poses = load_poses(Path(args.poses)) if args.poses else None
    jobs = plan_links(load_links([Path(p) for p in args.recipes], poses=poses), hub_root, args.only, poses=poses)
    todo = [j for j in jobs if args.force or not j.done(out)]
    if args.plan:
        for j in jobs:
            print(link_plan_line(j, "done" if j.done(out) else "todo"))
        return 0
    print(f"[motiongen link] {len(jobs)} takes planned, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if not todo:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    worker = MotionBricksWorker(args.precision, Path(args.trt_cache))
    print(f"[motiongen link] engine {MODEL_NAME} {args.precision} loaded in {worker.load_s:.2f} s; "
          f"hand_mode {args.hand_mode}")
    sources = Sources(hub_root, PoseBook(hub_root, poses))
    rows = ["| take | from -> to | frames | start err deg/cm | end err deg/cm | correction start deg joint / cm | "
            "correction end deg joint / cm | ms | deterministic |", "|---|---|---|---|---|---|---|---|---|"]
    prow = ["| piece | keys | frames (segments) | key err max deg | correction max deg | penetration cm joint@frame "
            "(frames > 2 cm) | ms | deterministic |", "|---|---|---|---|---|---|---|---|"]
    runners = {"hub_loop": run_hub_loop, "pose_piece": run_pose_piece, "move": run_pose_piece}
    try:
        for i, job in enumerate(todo):
            s = runners.get(job.kind, run_job)(job, worker, sources, out, args.hand_mode)
            rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "job": job.stem(), "kind": job.kind,
                   "from": job.src.label(), "to": job.dst.label(), **s}
            with (out / "jobs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            (prow if job.kind == "pose_piece" else rows).append(_piece_row(job, s) if job.kind == "pose_piece" else _row(job, s))
            print(f"[{i + 1}/{len(todo)}] {job.stem()}: {s['frames']} frames, {s['generate_ms']:.1f} ms", flush=True)
    finally:
        worker.close()
    if len(rows) > 2:
        print("\n".join(rows))
    if len(prow) > 2:
        print("\n".join(prow))
    print(f"[motiongen link] {len(todo)} takes in {time.perf_counter() - t_start:.1f} s wall "
          f"(engine load {worker.load_s:.2f} s); first generation includes the CUDA graph capture")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("link", help="MotionBricks link pieces (approach, loop seams, exit) between given poses (MG8)")
    p.add_argument("recipes", nargs="+", help="link recipe TOML files ([[link]] / [[loop_seam]] / [[hub_loop]] tables)")
    p.add_argument("--out", required=True, help="output root; takes go to <out>/<id>/<id>.<nn>.bvh")
    p.add_argument("--hub-root", help="root that relative hub sources and clip paths resolve against (default --out)")
    p.add_argument("--poses", help="key pose TOML for `pose:` refs (default motiongen/recipes/poses.toml)")
    p.add_argument("--only", action="append", help="link id glob (repeatable)")
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16", help="TensorRT plan (fp16 = the cached one)")
    p.add_argument("--trt-cache", default=str(Path(os.environ.get("MOTIONGEN_MOTIONBRICKS") or DEFAULT_MB_ROOT) / ".trt-cache"),
                   help="TensorRT plan cache (a missing plan builds once: ~7 min, ~7 GB host RAM)")
    p.add_argument("--hand-mode", choices=HAND_MODES, default="slerp",
                   help="slerp (default): wrists + fingers slerped from the from pose to the to pose (MG8b); "
                        "model: the model's corrected hands (MG8, the A/B arm)")
    p.add_argument("--plan", action="store_true", help="dry run: list the takes, no GPU")
    p.add_argument("--force", action="store_true", help="regenerate takes whose outputs exist")
    p.set_defaults(fn=cmd_link)
