# SPDX-License-Identifier: GPL-3.0-or-later
"""Join two SOMA key-pose BVHs (first frame of each) into one clip for UniMate in-betweening: frame 0 is pose A,
frame n-1 pose B, the frames between a smoothstep blend of the channels (Euler deltas wrapped to +-180 deg). UniMate
pins the kept frames (e.g. 0,1,-2,-1) and generates the rest, so only the ends matter; the blend only keeps
rig_preprocess's static-end trim from cutting a held clip down to nothing.

Usage: python keyclip_bvh.py <a.bvh> <b.bvh> <out.bvh> [--frames 60]
"""
import argparse


def split(path):
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "MOTION")
    return lines[:i], lines[i + 3:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out"); ap.add_argument("--frames", type=int, default=60)
    a = ap.parse_args()
    ha, fa = split(a.a)
    hb, fb = split(a.b)
    if ha != hb:
        raise SystemExit("the two BVHs have different hierarchies")
    n = a.frames
    va = [float(x) for x in fa[0].split()]; vb = [float(x) for x in fb[0].split()]
    # channels 0-2 and 6-8 are positions (Root, Hips), the rest Euler degrees
    d = [(b - a_) if i in (0, 1, 2, 6, 7, 8) else ((b - a_ + 180.0) % 360.0 - 180.0) for i, (a_, b) in enumerate(zip(va, vb))]
    rows = []
    for k in range(n):
        t = k / (n - 1); w = t * t * (3 - 2 * t)
        rows.append(" ".join(f"{a_ + w * dd:.6f}" for a_, dd in zip(va, d)))
    with open(a.out, "w") as f:
        f.write("\n".join(ha + ["MOTION", f"Frames: {n}", "Frame Time: 0.03333333333333333"] + rows) + "\n")


if __name__ == "__main__":
    main()
