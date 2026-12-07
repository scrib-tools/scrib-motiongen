# SPDX-License-Identifier: GPL-3.0-or-later
"""A generation run never ends silently (2026-12-07: a Kimodo run died while it loaded its text encoder; the log just
stopped, nothing was written, and the next step went on without it).

`run`, `link` and `moves` work in a child process. A native death (out of memory, a driver fault, a kill) prints no
traceback and cannot be caught inside it, so the parent waits for it, names its exit code and what is missing, and fails.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

COMMANDS = ("run", "link", "moves")
ENV = "MOTIONGEN_WORKER"  # set in the child
NO_OUTPUT = 3  # exit code: the worker ended well but takes are missing
CODES = {  # NTSTATUS values a dead worker leaves (format)
    0xC0000005: "access violation: native code failed, often an allocation that was not checked",
    0xC0000006: "in-page error: a mapped weights file could not be read into memory",
    0xC0000017: "out of memory",
    0xC000012D: "out of memory (the commit limit: RAM + page file)",
    0xC0000409: "native abort",
    0xC000013A: "interrupted (Ctrl+C or a closed console)",
    0xFFFFFFFF: "killed by another process",
}


def describe(code: int) -> str:
    """An exit code in words."""
    c = code & 0xFFFFFFFF
    if code < 0 and os.name != "nt":
        return f"signal {-code}"
    return f"exit code {code if 0 <= code < 256 else hex(c)}" + (f", {CODES[c]}" if c in CODES else "")


def memory_gb() -> dict[str, float] | None:
    """Free RAM and free commit (what can still be allocated: RAM + page file), GB. None off Windows."""
    if os.name != "nt":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (n, ctypes.c_uint64) for n in ("ram", "ram_free", "commit", "commit_free", "virtual", "virtual_free", "ext")]

    s = Status()
    s.length = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        return None
    return {k: getattr(s, k) / 2**30 for k in ("ram", "ram_free", "commit", "commit_free")}


def failure(cmd: str, code: int, missing: list[str], total: int) -> list[str]:
    """What to print when a worker failed or left takes out ([] = all well)."""
    if code == 0 and not missing:
        return []
    out = [f"[motiongen] FAILED: the {cmd} worker " + (f"died ({describe(code)})" if code else "ended normally but left takes out")]
    if total:
        out.append(f"[motiongen] FAILED: {total - len(missing)} of {total} takes written"
                   + (f"; missing: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}" if missing else ""))
    m = memory_gb()
    if code and m:
        out.append(f"[motiongen] memory now: {m['ram_free']:.1f} GB RAM free, {m['commit_free']:.1f} of {m['commit']:.1f} GB commit free")
    return out


def supervise(argv: list[str], cmd: str, expected, program: tuple[str, ...] = ("-m", "motiongen")) -> int:
    """Run `python -m motiongen <argv>` in a child and report. `expected()` -> the bvh + sidecar files the command must leave."""
    env = {**os.environ, ENV: "1", "PYTHONFAULTHANDLER": "1"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH")) if p)
    sys.stdout.flush()
    code = subprocess.run([sys.executable, *program, *argv], env=env).returncode
    if code == 2:  # a recipe error: the child has said it
        return code
    files = [Path(p) for p in expected()]
    missing = [p.name for p in files if not p.exists()]
    for line in failure(cmd, code, missing, len(files)):
        print(line, file=sys.stderr, flush=True)
    return (code & 0xFF or 1) if code else NO_OUTPUT if missing else 0
