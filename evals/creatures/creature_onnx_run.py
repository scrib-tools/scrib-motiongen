# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a motionbricks-anything creature model (ONNX + dog_brain.json) outside Godot, from Python, on the CPU.

Follows creatures/models/*/MODEL_CONTRACT.md (laughtt/motionbricks-anything @ 947d8bc) sections 2-6, plain plan steps
(no seam block). Checks the JSON test vectors first, then plays a keyboard-style command script and writes
world joint positions (npz), a stick-figure mp4 for the owner, and numbers (plan ms, foot slide while planted).

Usage: python -I creature_onnx_run.py <model_dir> <out_dir> [--script walk|tour] [--seconds 20]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort


class Model:
    def __init__(self, d):
        d = Path(d)
        self.s = json.load(open(d / "dog_brain.json"))
        o = ort.SessionOptions(); o.intra_op_num_threads = 2
        mk = lambda f: ort.InferenceSession(str(d / f), o, providers=["CPUExecutionProvider"])
        self.pose_step, self.tok_dec = mk(self.s["pose_step"]), mk(self.s["tok_dec"])
        self.root_net = mk(self.s["root_net"]["file"]) if self.s.get("root_net", {}).get("enabled") else None
        s = self.s
        self.L, self.H, self.NC, self.D, self.T = s["tokens"], s["heads"], s["codes"], s["pose_dim"], s["frames"]
        self.CTX, self.J = s["context_frames"], s["joints_n"]
        self.pm, self.ps = np.array(s["pose_mean"]), np.array(s["pose_std"])
        self.rm, self.rs = np.array(s["root_mean"]), np.array(s["root_std"])

    def tokens(self, ctx, root_n):
        L, H, NC = self.L, self.H, self.NC
        tok = np.full((1, L, H), self.s["mask_id"], np.int64); known = np.zeros(L * H, bool)
        for k in self.s["keep_schedule"]:
            lg = self.pose_step.run(None, {"tokens": tok, "ctx": ctx[None].astype(np.float32), "root": root_n[None].astype(np.float32)})[0]
            lg = lg.reshape(L * H, NC).astype(np.float64)
            e = np.exp(lg - lg.max(-1, keepdims=True)); pr = e / e.sum(-1, keepdims=True)
            conf = pr.max(-1); pred = pr.argmax(-1); conf[known] = 2.0
            new = (conf >= np.sort(conf)[::-1][k - 1]) & ~known
            tok.reshape(-1)[new] = pred[new]; known |= new
        return tok

    def check(self):
        t = self.s["test"]
        ctx = np.array(self.s["ctx_start"]).reshape(self.CTX, self.D)
        root = np.array(t["root"]).reshape(self.T, 4)
        tok = self.tokens(ctx, root)
        pose = self.tok_dec.run(None, {"tokens": tok})[0]
        same = tok.ravel().tolist() == t["tokens"]
        diff = float(np.abs(pose.ravel() - np.array(t["pose"])).max()) if same else float("nan")
        return same, diff

    def plan(self, hist, hist_root, cmd):
        """hist [CTX,D] normalized, hist_root [CTX,4] raw, cmd (forward, side, yaw) -> plan [T,D] normalized, root [T,4] raw."""
        root = np.zeros((self.T, 4)); root[:self.CTX] = hist_root
        c = np.array([(cmd[1] - self.rm[0]) / self.rs[0], (cmd[0] - self.rm[1]) / self.rs[1], (cmd[2] - self.rm[2]) / self.rs[2]])
        out = self.root_net.run(None, {"cmd": c[None].astype(np.float32), "root_hist": ((hist_root - self.rm) / self.rs)[None].astype(np.float32),
                                       "ctx": hist[None].astype(np.float32)})[0][0]
        root[self.CTX:] = out * self.rs + self.rm
        tok = self.tokens(hist, (root - self.rm) / self.rs)
        return self.tok_dec.run(None, {"tokens": tok})[0][0].astype(np.float64), root


def script(name, seconds):
    if name == "walk":
        segs = [(2, 0, 0), (seconds - 4, 1.5, 0), (2, 0, 0)]
    else:  # tour: stand, walk, faster, turn while walking, turn on the spot, stop
        segs = [(2, 0, 0), (4, 1.5, 0), (4, 4.0, 0), (4, 1.5, 0.6), (3, 0, 0.6), (3, 0, 0)]
    cmds = []
    for dur, fwd, yaw in segs:
        cmds += [(fwd, 0.0, yaw)] * int(round(dur * 30))
    return np.array(cmds)


def run(m, cmds, rt=dict(replan=12, xfade=4, idle_replan=28, min_gap=4, dspeed=0.25, dyaw=0.35)):
    CTX, T, J = m.CTX, m.T, m.J
    hist = np.array(m.s["ctx_start"]).reshape(CTX, m.D)
    hist_root = np.array(m.s["root_net"]["root_start"]).reshape(CTX, 4)
    plan = old = proot = None; cursor = old_cursor = xi = since = 0; plan_cmd = cmds[0]
    x = z = yaw = 0.0; world = np.zeros((len(cmds), J, 3)); contact = np.zeros((len(cmds), m.s["contact"]["count"])); ms = []
    for f, cmd in enumerate(cmds):
        lr = hist_root[-1]
        idle = (not np.any(cmd)) and abs(lr[0]) + abs(lr[1]) + abs(lr[2]) < m.s["root_net"]["idle_eps"]
        every = rt["idle_replan"] if idle else rt["replan"]
        changed = abs(cmd[0] - plan_cmd[0]) > rt["dspeed"] or abs(cmd[1] - plan_cmd[1]) > rt["dspeed"] or abs(cmd[2] - plan_cmd[2]) > rt["dyaw"]
        if plan is None or cursor >= T or since >= every or (changed and since >= rt["min_gap"]):
            t0 = time.perf_counter(); fresh, root = m.plan(hist, hist_root, cmd); ms.append((time.perf_counter() - t0) * 1000)
            if plan is not None:
                old, old_cursor, xi = plan, cursor, 0
            plan, proot, cursor, since, plan_cmd = fresh, root, CTX, 0, cmd
        ft = plan[cursor].copy()
        if old is not None and xi < rt["xfade"] and old_cursor + xi < T:
            o = old[old_cursor + xi]; ft = o + (ft - o) * (xi + 1) / (rt["xfade"] + 1)
        xi += 1
        r = proot[cursor]
        hist = np.concatenate([hist[1:], ft[None]]); hist_root = np.concatenate([hist_root[1:], r[None]])
        raw = ft * m.ps + m.pm
        loc = raw[:J * 3].reshape(J, 3)
        c, s = np.cos(yaw), np.sin(yaw)
        world[f] = np.stack([c * loc[:, 0] + s * loc[:, 2] + x, loc[:, 1], -s * loc[:, 0] + c * loc[:, 2] + z], 1)
        co = m.s["contact"]; contact[f] = raw[co["offset"]:co["offset"] + co["count"]]
        x += (c * r[0] + s * r[1]) / 30; z += (-s * r[0] + c * r[1]) / 30; yaw += r[2] / 30
        cursor += 1; since += 1
    return world, contact, np.array(ms)


def foot_slide(world, feet, contact, thr=0.5):
    """Mean horizontal speed (m/s) of feet the model marks planted, and the share of foot-frames planted."""
    p = world[:, feet][:, :, [0, 2]]
    v = np.linalg.norm(p[1:] - p[:-1], axis=-1) * 30
    planted = contact[1:] > thr
    return float(v[planted].mean()) if planted.any() else float("nan"), float(planted.mean())


def mp4(world, parents, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, PillowWriter
    fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(projection="3d")
    span = max(np.ptp(world[..., 0]), np.ptp(world[..., 2]), 1.0) / 2 + 1

    def draw(f):
        ax.cla(); p = world[f]; cx, cz = p[0, 0], p[0, 2]
        for j, q in enumerate(parents):
            if q >= 0:
                ax.plot([p[j, 0], p[q, 0]], [p[j, 2], p[q, 2]], [p[j, 1], p[q, 1]], "k-", lw=1.5)
        ax.set_xlim(cx - 2.5, cx + 2.5); ax.set_ylim(cz - 2.5, cz + 2.5); ax.set_zlim(0, 2)
        ax.set_title(f"{title}  frame {f}")
    try:
        w = FFMpegWriter(fps=30)
        ext = path.with_suffix(".mp4")
        with w.saving(fig, str(ext), 100):
            for f in range(len(world)):
                draw(f); w.grab_frame()
    except Exception:
        ext = path.with_suffix(".gif"); w = PillowWriter(fps=15)
        with w.saving(fig, str(ext), 80):
            for f in range(0, len(world), 2):
                draw(f); w.grab_frame()
    plt.close(fig)
    return ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out"); ap.add_argument("--script", default="tour"); ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--no_video", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m = Model(a.model)
    same, diff = m.check()
    cmds = script(a.script, a.seconds)
    t0 = time.perf_counter(); world, contact, ms = run(m, cmds); wall = time.perf_counter() - t0
    feet = m.s.get("feet") or [m.s["joints"].index(n) for n in m.s["contact"]["joints"]]
    slide, planted = foot_slide(world, feet, contact)
    res = dict(model=str(a.model), script=a.script, frames=len(cmds), test_tokens_equal=same, test_pose_max_abs_diff=diff,
               plans=len(ms), plan_ms_median=float(np.median(ms)), plan_ms_p99=float(np.percentile(ms, 99)), wall_s=wall,
               planted_share=planted, planted_foot_slide_mps=slide, rest_span_m=float(np.ptp(np.array(m.s["rest_metres"])[:, 0])))
    np.savez(out / f"{a.script}.npz", world=world, contact=contact, cmds=cmds, parents=np.array(m.s["parents"]), joints=np.array(m.s["joints"]))
    if not a.no_video:
        res["video"] = str(mp4(world, m.s["parents"], out / a.script, f"{m.s['creature']} {a.script}"))
    json.dump(res, open(out / f"{a.script}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
