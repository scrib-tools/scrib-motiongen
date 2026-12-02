# SPDX-License-Identifier: GPL-3.0-or-later
"""Posture checks over generated clips (MQ1; Scrib spec motion-quality.md "Judges", item 2): the key-pose assert
vocabulary (`poses.measure`: `<point>_<height|forward|side>`, `lowest`, `trunk_pitch_deg`, `heading_deg`) evaluated on
a window of a take's frames, per family, as data (`recipes/postures.toml`):

```toml
[[posture]]
id = "lying.above_floor"         # flag name: posture.<id>
match = ["bed.lie.*"]            # globs on the take's file stem: <activity>.<phase>.<band>.<nn> (fnmatch)
frames = "all"                   # all | start | end | [s0, s1] (seconds)
assert = { lowest = [-0.02, 9.0] }
notes = "AN30a: elbows under the floor in 14 of 16 lying takes, every gate passed"
```

A failed check is an advisory **flag** in grades.json (`flags`, with the worst value and its frame), never a gate:
only a judge measured at the agreement bar against the owner's verdicts may hide a take (spec "Judges").
Pure numpy.
"""

from __future__ import annotations

import fnmatch
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import soma
from .poses import assert_names, measure

HERE = Path(__file__).resolve().parent
DEFAULT_POSTURES = HERE / "recipes" / "postures.toml"
POSTURE_KEYS = {"id", "match", "frames", "assert", "notes"}
STRIDE = 2  # frames between measured frames (speed; 15 Hz is enough for held postures)


class PostureError(ValueError):
    """The postures file is invalid; the message names the file and the rule."""


@dataclass(frozen=True)
class Posture:
    id: str
    match: tuple[str, ...]
    frames: str | tuple[float, float]
    asserts: dict = field(hash=False)


def parse_postures_text(text: str, src: str) -> list[Posture]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise PostureError(f"{src}: TOML error: {e}") from e
    if set(data) - {"posture"}:
        raise PostureError(f"{src}: unknown top-level keys {sorted(set(data) - {'posture'})} (expected [[posture]])")
    out, seen = [], set()
    for i, t in enumerate(data.get("posture", [])):
        where = f"{src}: posture[{i}]"
        if set(t) - POSTURE_KEYS:
            raise PostureError(f"{where}: unknown keys {sorted(set(t) - POSTURE_KEYS)} (allowed: {sorted(POSTURE_KEYS)})")
        pid = t.get("id")
        if not isinstance(pid, str) or not pid or " " in pid or pid in seen:
            raise PostureError(f"{where}: id {pid!r} must be a unique name without spaces")
        seen.add(pid)
        m = t.get("match")
        m = [m] if isinstance(m, str) else m
        if not isinstance(m, list) or not m or not all(isinstance(x, str) and x for x in m):
            raise PostureError(f"{where}: match must be a glob or a list of globs on the take id")
        fr = t.get("frames", "all")
        if not (fr in ("all", "start", "end") or (isinstance(fr, list) and len(fr) == 2
                                                    and all(isinstance(x, (int, float)) for x in fr) and fr[0] <= fr[1])):
            raise PostureError(f"{where}: frames = {fr!r}: 'all', 'start', 'end' or [s0, s1] seconds")
        a = t.get("assert", {})
        if not isinstance(a, dict) or not a or set(a) - assert_names():
            raise PostureError(f"{where}: assert must name checks among {sorted(assert_names())}")
        for k, v in a.items():
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v) and v[0] <= v[1]):
                raise PostureError(f"{where}: assert.{k} = {v!r}: expected [lo, hi]")
        out.append(Posture(pid, tuple(m), fr if isinstance(fr, str) else (float(fr[0]), float(fr[1])),
                           {k: (float(v[0]), float(v[1])) for k, v in a.items()}))
    return out


def load_postures(path: Path = DEFAULT_POSTURES) -> list[Posture]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise PostureError(f"{path}: cannot read postures: {e}") from e
    return parse_postures_text(text, str(path))


def rules_for(take_id: str, rules: list[Posture]) -> list[Posture]:
    return [r for r in rules if any(fnmatch.fnmatchcase(take_id, g) for g in r.match)]


def _window(rule: Posture, n: int, fps: float) -> list[int]:
    if rule.frames == "start":
        return [0]
    if rule.frames == "end":
        return [n - 1]
    if rule.frames == "all":
        idx = list(range(0, n, STRIDE))
        return idx if idx[-1] == n - 1 else idx + [n - 1]
    a, b = (min(n - 1, max(0, round(s * fps))) for s in rule.frames)
    return list(range(a, b + 1, STRIDE)) or [a]


def check_take(path: Path, take_id: str, rules: list[Posture]) -> list[dict]:
    """Every matching rule's checks on one take: [{flag, check, worst, frame, lo, hi, ok}]; worst = the value furthest
    outside the range (or nearest its edge when inside)."""
    mine = rules_for(take_id, rules)
    if not mine:
        return []
    local, root, _rest, fps = soma.read_soma_bvh(path)
    cache: dict[int, dict] = {}
    out = []
    for r in mine:
        frames = _window(r, len(local), fps)
        for f in frames:
            if f not in cache:
                cache[f] = measure(local[f], root[f])
        for k, (lo, hi) in r.asserts.items():
            vals = np.array([cache[f][k] for f in frames])
            miss = np.maximum(lo - vals, vals - hi)  # > 0 outside
            w = int(np.argmax(miss))
            out.append({"flag": f"posture.{r.id}", "check": k, "worst": round(float(vals[w]), 4), "frame": frames[w],
                        "lo": lo, "hi": hi, "ok": bool(miss[w] <= 0)})
    return out
