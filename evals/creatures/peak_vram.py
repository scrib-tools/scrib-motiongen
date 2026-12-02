# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a Python module and print its peak CUDA memory and wall time at exit.
Usage: python peak_vram.py <module> [args...]"""
import atexit, runpy, sys, time
import os
import torch
sys.path.insert(0, os.getcwd())

t0 = time.perf_counter()
atexit.register(lambda: print(f"PEAK_VRAM_MB reserved={torch.cuda.max_memory_reserved() / 2**20:.0f} "
                              f"allocated={torch.cuda.max_memory_allocated() / 2**20:.0f} wall_s={time.perf_counter() - t0:.1f}", flush=True))
mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)
