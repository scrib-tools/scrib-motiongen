<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# scrib-motiongen: offline clip factory (Kimodo batch worker, MotionBricks link worker)

Part of [Scrib tools](https://github.com/scrib-tools). Turns activity recipes (`motiongen/recipes/*.toml`) into
SOMA-77 BVH clips with NVIDIA Kimodo, in one persistent process. Offline tool only: never part of a game or its bake.
GPL-3.0-or-later (`LICENSE`). Moved out of the [Scrib](https://github.com/scrib-tools/Scrib) repo on 2026-11-23 with its history.

Spec and the game-side contract (import onto a rig, census `bands.json`, clip preview, `.prov.json` sidecar):
Scrib's [motion-generation.md](https://github.com/scrib-tools/Scrib/blob/main/bevyrrowind/docs/specs/motion-generation.md) (MG1-MG10).

## Setup (once)

- Kimodo clone + venv outside the repo (Apache-2.0, imported as a library, never edited):
  `git clone https://github.com/nv-tlabs/kimodo C:\mbtest\kimodo`, then `uv venv` + `uv pip install -e .` in it
  (torch with CUDA, e.g. cu128). Python: `C:\mbtest\kimodo\.venv\Scripts\python.exe` (3.11).
- Hugging Face: `huggingface-cli login`, and accept the Meta Llama 3 licence for
  `meta-llama/Meta-Llama-3-8B-Instruct` (the LLM2Vec text encoder's base, ~15 GB). Weights land in the HF cache
  (`%USERPROFILE%\.cache\huggingface\hub`): `nvidia/Kimodo-SOMA-RP-v1.2` (1.1 GB) and the two McGill-NLP LLM2Vec repos.
- Memory: the text encoder (15 GB, bf16 on the CPU) is loaded only for prompts not in the cache and freed before generation. Its
  weights live in mapped files (`weights.py`), so it needs ~1 GB of commit and whatever RAM is free, plus ~14 GB of scratch in
  `%TEMP%` while it runs. Before 2026-12-07 it reserved 15 GB of commit and died without a message when other programs held it.

## Commands

Install it into the Kimodo venv once (`uv pip install -e <this repo>` with that venv active), or run from the repo
root (the folder holding `motiongen/`). Paths below are from the repo root; `--out` is any folder, e.g. Scrib's
`animation packs/generated`:

```sh
PY=/c/mbtest/kimodo/.venv/Scripts/python.exe
$PY -m motiongen selftest                                    # parse recipes/, plan, format checks (no GPU)
$PY -m motiongen plan motiongen/recipes/seed.toml --out "<scrib>/animation packs/generated"   # dry run
$PY -m motiongen run  motiongen/recipes/seed.toml --out "<scrib>/animation packs/generated" [--only 'sit.*'] [--steps 50]
$PY -m motiongen run  <recipes> --out <dir> --round 1          # MQ9: 4 takes per prompt group,
$PY -m motiongen triage <dir>                               #   grade them, mark failing groups,
$PY -m motiongen run  <recipes> --out <dir> --round 2          #   then the rest of the healthy groups
$PY -m motiongen bench motiongen/recipes/seed.toml --out <dir>   # speed matrix: steps, batch, precision, postprocess
$PY -m motiongen joints                                      # rewrite soma77_joints.txt
# whole moves, enter + loop + exit (MotionBricks venv, see "moves" below):
/c/mbtest/motionbricks/.venv/Scripts/python.exe -m motiongen moves motiongen/recipes/work-moves.toml --out "<scrib>/animation packs/generated/work1" --hub-root "<scrib>/animation packs/generated"
# the strokes in Kimodo takes of a job, as key poses to paste (no GPU, see "moves" below):
$PY -m motiongen strokes "<dir>/**/*.bvh" [--brief] [--base N] [--frames a,b,c] [--toml <name> --hub-root <packs/generated>]
# link pieces (MotionBricks venv, see "link" below):
/c/mbtest/motionbricks/.venv/Scripts/python.exe -m motiongen link motiongen/recipes/links-spike.toml --out <dir> --hub-root "<scrib>/animation packs/generated"
```

`grade <dir> [--out grades.json] [--verdicts [verdicts.toml]]` (AG1, numpy only): physical reject gates per clip on the
source BVH (`skate` >= 60 cm/s, `jerk` p99 >= 5000 m/s^3, turn-in-place `turn_mag` > 9 deg off the prompt and `no_step`;
a wrong-way turn is only `mirror_candidate`; `facing`: a forward cycle whose pelvis or chest is turned >= 5 deg from its
travel on average, sideways and backward moves exempt) and prompt-group triage (>= 2/3 of a group's takes gated = failing).
Writes `<dir>/grades.json` atomically (stem -> type, gates, mirror_candidate, metrics; `_groups`), prints a table per group;
`--verdicts` prints gated vs the owner's reject / maybe / keep. Design: Scrib's [17-autograde](https://github.com/scrib-tools/Scrib/blob/main/superfargoth/docs/research/animation/17-autograde-2026-11-12.md).

Posture checks (MQ1, `posture.py`, rules as data in `recipes/postures.toml`): `grade` also measures every take whose
file stem matches a rule's globs with the key-pose vocabulary (`pelvis_height`, `foot_l_height`, `lowest`,
`trunk_pitch_deg`, ...) over its frames, and writes failed rules as advisory `flags` (worst value + frame under
`posture`), never gates. Rules: nothing through the floor; lying takes clear of the surface; seated loops on the seat
(pelvis height per band: the sit1 takes that slid to the floor bottom out at 0.12-0.38 m) with feet down. `--no-posture`
skips them; `--postures <toml>` swaps the rules.

`critic <dir> [--verdicts [toml]] [--mode rot|pos] [--root full|inplace] [--device cuda]` (MQ3 trial, needs torch):
MotionCritic (ICLR 2025) score per take, SOMA-77 mapped to SMPL-24 axis-angle at 24 fps in 60-frame windows, written to
`grades.json` as an advisory `critic` field (never a gate); `--verdicts` prints AUC vs the owner's verdicts. The model is
not in this repo (its code has no licence file): clone it outside, `--critic-home` / `MOTIONCRITIC_HOME`, and run with a
venv that has torch. Measured 2026-12-02 on loco1 + loco2: within-group AUC 0.52 (chance), so it is not a pre-filter.

`triage <dir> [--verdicts <toml>]` (MQ9): judge recipes before takes. Grades the run (gates + posture flags), writes
`<dir>/recipes.status.toml` and prints a keep-rate table per prompt group, worst first. A group is `failing` when >= 2/3
of its takes are gated or the owner rated >= 4 and kept none; `suspect` when >= 2/3 carry posture flags (listed, never
skipped). Two rounds: `run --round 1` makes the first `--round1-seeds` (default 4) takes per group, `triage`, then
`run --round 2` the rest; `run` skips every `failing` group whose recipe hash (prompt, constraints, length, band, cfg) is
unchanged (`--ignore-status` overrides; set `status = "ok"` + `forced = true` by hand to force one). Measured on sit1
(2026-12-02, 152 loop takes, no gate fired): `seat.stool.rest.seat64` 8/8 on the floor and `seat.chair.old.fidget` 7/8
flagged, the two groups to re-prompt.

`hubcheck <dir> [--hub-root <dir>] [--out hubcheck.json]` (AN44b, numpy only): for takes whose `.prov.json` names
`from_hub` / `to_hub`, the first / last frame vs that hub pose (`recipes/hubs.toml`; relative sources resolve against
`--hub-root`, default `<dir>`'s parent): local rotation error over the 26 body joints (max / mean deg; take and hub must
share a rest pose), hand / foot / pelvis error in the character frame (cm; pelvis XZ at 0, heading aligned, height kept)
and pelvis height error, plus foot slide (in-contact foot speed mean / p95 cm/s). Prints a row per take and per prompt
group; writes `<dir>/hubcheck.json` atomically. Takes without hub keys are skipped. MG8 link takes may end on clip
frames instead (`from_clip` / `to_clip` = {path, frame}, e.g. loop seams) and add a correction-size + ms table.

`run` options: `--bands <bands.json>` (default `<out>/bands.json` from the MG4 census if present, else
`default_bands.json`, placeholders), `--batch N` (max samples per GPU batch, default 8), `--steps N` (default 50),
`--precision fp32|fp16|bf16`, `--no-postprocess`, `--bvh-rest tpose|seed`, `--encoder-device cpu|cuda`,
`--cache <dir>`, `--hub-root <dir>` (where relative hub sources resolve, default `--out`), `--force`. Resumable: a job whose `.bvh` + `.prov.json` all exist is skipped.

**A run never ends silently.** `run`, `link` and `moves` work in a child process (`supervise.py`). When it dies without a
traceback (memory, driver, a kill), or ends without the takes the recipe asks for, the command prints `[motiongen] FAILED: ...`
(exit code in words, takes written of takes asked, memory left) and returns an error; so does a recipe or `--only` that matches
nothing.

Output: `<out>/<activity>/<phase>/<activity>.<phase>.<band>.<nn>.bvh` + `.prov.json` (model, revision, prompt, seed,
constraints, steps, guidance, metrics, date, tool version) and `<out>/jobs.jsonl` (one line per GPU batch: stage timings,
VRAM, per-sample metrics). Prompt embeddings: `<out>/_cache/text-embeddings/<sha256>.npy`.

## Environment

| Variable | Use |
|---|---|
| `PYTHONIOENCODING=utf-8` | Windows console output |
| `TEXT_ENCODER_MODE=local` | Kimodo: no remote text encoder service |
| `TEXT_ENCODER_DEVICE` | set by motiongen from `--encoder-device` (default `cpu`) |
| `LOCAL_CACHE=true` | set by motiongen: weights from the HF cache, no network check |
| `HF_HUB_DISABLE_SYMLINKS_WARNING=1` | quiet HF cache warning on Windows |
| `MOTIONGEN_CACHE` | embedding cache dir (overrides `<out>/_cache/text-embeddings`) |

## Recipes

Format and constraint vocabulary: spec, "Recipes (MG1)". Implemented: `pelvis_height` (meters or
`band.<kind>[+offset]`, optional `{ height, at = "all"|"start"|"end"|[seconds] }`), `root = "fixed"` (XZ + facing),
`"fixed_xz"`, `"path:x,z;x,z"` (sparse keys; `x,z@seconds` to time them), `hand_l`/`hand_r = { height, forward = 0.35,
side = 0.2, at }` (wrist position; pins the root XZ at its keyframes), `keys` (keyframe spacing, s), `start_pose` /
`end_pose` (hub poses, below). Unknown keys are errors.

Dense root path from a speed profile (one key per output frame, NVIDIA's own root-path pattern; dense root paths are
exempt from Kimodo's < 20 keyframe limit): `root = "profile:hold=0.5,ramp=1.5,speed=1.6,decel=0.9,rest=0.8,turn=90"`.
Segments run in that order, in seconds, each defaulting to 0: `hold` (still), `ramp` (smoothstep from 0 to `speed`),
steady (not a field: fills whatever the phase duration leaves), `decel` (smoothstep from `speed` to 0), `rest` (still).
`speed` (m/s, required) is along +Z; distance is the exact integral of the speed. `turn` (degrees, + = left, default 0,
needs `ramp`) swings the travel direction over the ramp and keys the root heading at the last frame. `face` (seconds, default 0 =
off) keys the facing on the travel direction that often along the whole path. Examples: cycle
`"profile:speed=1.4"`, start `"profile:hold=0.5,ramp=1.5,speed=1.6"`, stop `"profile:speed=1.6,decel=0.9,rest=0.8"`.
Segments longer than the phase are an error.

Per activity, `cfg_weight = [text, constraint]` sets Kimodo's classifier-free guidance weights (separated CFG,
`Kimodo.__call__` `cfg_weight`); absent = Kimodo's default (2.0, 2.0). `plan` shows it as `cfg [t,c]` only when set;
the `.prov.json` records `cfg_type`, `cfg_weight` and `cfg_weight_source` (`recipe` or `kimodo default`).
Canonical space: meters, Y up, the actor starts at XZ (0, 0) facing +Z, left hand on +X.

### Hub poses (AN43)

Interaction pieces start and end on listed hub poses (Scrib spec, "Interaction pieces and hub poses"). The hubs live in
`motiongen/recipes/hubs.toml` (`motiongen/hubs.py`): `[[hub]] id, family, body, hands = { L = "empty", R = "cup" },
source = "<take>.bvh", frame = N`; the id is the body plus the hand state (`sit.chair+R:cup`), the source one frame of
a kept SOMA-77 take (relative to `--hub-root`, default `--out`, or absolute; T-pose or BONES-SEED rest, detected).
A phase names them with `start_pose = "hub:<id>"` / `end_pose = "hub:<id>"` and optional `pose_frames = N` (hold the
pose N frames, default 1). Each becomes a Kimodo `FullBodyConstraintSet` (every model joint's global position, the root
XZ, height and heading) on the phase's first / last N frames: the hub frame is cut to the model's SOMA-30 joints
(`from_SOMASkeleton77`) and posed by its FK, its pelvis put at the hub's own height and turned about the vertical.
Placement: `start_pose` at the canonical start (XZ origin, facing +Z); `end_pose` at the root path's end when the phase
has a `root` path or profile, else at the origin (Kimodo needs the root XZ keyed under joint positions, so XZ is never
free), facing +Z or the profile's final `turn` heading. A pose frame also keyed by `pelvis_height` or a hand is an
error; poses and hand keys share Kimodo's < 20 joint-position keyframes. `plan` prints `hubs a->b` (`none` for an unset
end); `.prov.json` gets `from_hub` / `to_hub`, and its `constraints` hold each pose's hub, source, source frame and
frames.

## Key poses and pose pieces (MQ10a, MQ10b)

Scrib spec [motion-quality.md](https://github.com/scrib-tools/Scrib/blob/main/bevyrrowind/docs/specs/motion-quality.md)
"Pose-first generation" and "As built". A **key pose** (`motiongen/recipes/poses.toml`, `motiongen/poses.py`, numpy
only) is a frame of one of our own takes, then pushed:

```toml
[[pose]]
id = "bed.lie"
from = "hub:lie.bed"                              # or "clip:<take.bvh>#<frame>" | "pose:<id>"
place = { x = 0.0, z = 0.0, yaw = 180, y = 0.62 } # slot frame: pelvis XZ (m), heading (deg, 0 = +Z), pelvis height (m)
joints = [["Chest", [0, -20, 0]]]                 # local offsets (deg), M = Rx Ry Rz, right-multiplied
ik = { hand_l = { height = 0.59, forward = 0.08, side = 0.24 } }   # two-bone IK, character frame (m)
assert = { lowest = [0.545, 0.62], trunk_pitch_deg = [80, 100] }  # printed; a failed assert is a flag
```

**Parameters (furniture height):** a pose may declare `params = { surface = 0.48 }` (defaults, m); its `place`, `ik` and
`assert` numbers can then be `"surface"`, `"surface+0.05"` or `"surface-0.02"`. `pose:chair.sit@surface=0.54` builds it
for another height; a `[[pose_piece]]` takes `params = { surface = 0.54 }` for every key that has the parameter and for
its `solids` (`max = [0.25, "surface", 0.25]`). A new band is a copy of a piece with new `params` and id, no pose edit
(chair-chain-links.toml b54). Provenance names the built ref (`chair.sit@surface=0.54`).

Character frame: origin = pelvis XZ on the floor, +Z = heading = (left hip - right hip) x up (defined lying down), `side`
outward per limb (as the Kimodo hand keys). Asserts: `<point>_<height|forward|side>` for pelvis, chest, head, hand,
elbow, knee and foot (`_l` / `_r`), `lowest` (lowest of the 26 body joints), `trunk_pitch_deg`, `heading_deg`.

- `motiongen poses [ids] [--hub-root <dir>] [--out <dir>] [--strict]`: build, print measures, IK reach / miss and
  asserts; `--out` writes each pose as a 1 s still BVH (for `clip-preview`).
- `motiongen mine <dirs...> (--pose <id> | --assert <name>=<lo>,<hi> ...) [--top N] [--stride n]`: the frame of each
  take that best fits the asserts (sum of misses over range widths), best first, with a ready `from = "clip:..."`.
- **Pose pieces** (in link recipes, run by `motiongen link`): one MotionBricks segment per key from the last 4 output
  frames, endpoint correction on, so every key is exact; `hold_s` repeats a key; placement `pose` (default) keeps each key
  where its pose is placed, so placed poses chain in one slot frame. Provenance: key names and frames, per-segment
  tokens and raw miss, penetration into the floor and each `solids` box.

```toml
[[pose_piece]]
id = "bed.lie.enter.left.k4"
keys = [
  { pose = "pose:bed.stand.left", name = "Start" },
  { pose = "pose:bed.sit.edge", name = "Sit", tokens = [8, 12] },
  { pose = "pose:bed.sit.legsup", name = "LegsUp", tokens = [8, 12], hold_s = 0.0 },
  { pose = "pose:bed.lie", name = "Lie", tokens = [8, 12] },   # placement = "pose" | "feet" | "root" | {dx,dz,dyaw}
]
solids = [{ min = [-0.45, 0.0, -1.0], max = [0.45, 0.52, 1.0] }]   # piece frame (m): the bed
variants = [{}, { tokens = [10, 10, 10] }]                           # one entry per segment (int or [lo, hi])
```

### Automatic key poses (MQ22)

A pose may say what it rests on instead of carrying IK and joint numbers: `furniture = "<id>"` (`recipes/furniture.toml`:
named boxes with parameters and `spots`), `at = "<spot>"` (where its user stands, sits or lies) and `contacts = { <body
group> = "<solid>" | "floor" }` (groups in `recipes/body.toml`). `motiongen/fit.py` then fits the source frame: every
capsule of flesh out of every box and the floor, each contact group on its surface, the pose's `assert` ranges as soft
targets, as close to the source as that allows (PROX-style terms, Levenberg-Marquardt). `motiongen poses` prints the fit
(penetration before -> after, contact gaps, how far it moved). A pose piece may name `furniture` instead of `solids`.
Example: `recipes/auto-chain-links.toml` (the chair and bed chains, poses `*.auto` in `poses.toml`). Furniture so far: chair, stool, bench,
bed, wall (lean back), counter (lean on the top). `trunk_pitch_deg` is unsigned (from the vertical): a lean back on a
wall gets its direction from `foot_l_forward` / `foot_r_forward` asserts. First ambient batch (Scrib MQ23):
`recipes/life-batch1.toml` (22 free-standing actions from and to the stand hub, two MQ9 rounds) and
`recipes/life-furniture-links.toml` (wall, counter, bench, bed-edge chains).

## moves: a whole move from one recipe (enter, loop, exit)

`motiongen moves <recipe> --out <dir> --hub-root <packs/generated> [--only <glob>] [--force] [--finish-only]` generates each
`[[move]]` as one chain (enter, two laps, exit) with MotionBricks and finishes it (`moves.py`). What it does that a
`pose_piece` + `clean` does not:

- **Hands stay on the tool.** The tool gets its own path through the keys; in every frame each hand is put on its grip of it,
  so two hands on one tool keep their distance. Where an arm would not reach between two keys, the body goes along (`lean_cm`).
- **A real loop.** The loop is the second lap, filtered and timed as a cycle: its last frame is its first, at the same speed.
  The enter and the exit flow into and out of it.
- **Feet step.** A foot that is in another place at the next key (1 cm, or 4 deg of turn) lifts and steps there, one foot after
  the other (`step = "lr" | "rl" | "both"`); every other foot stays on its ball.
- **The game's rows.** `<take>.sources.ron` beside each take: file, sha256, slot, marks (`attach`, `release`, `hit`), ready to
  paste into Scrib's `sources.ron`.

One more move takes three files: the tool in `recipes/tools.toml` (a box and where each palm goes; skip it if the game's
object-use export has the class), its key poses in `recipes/poses-work.toml`, the order and timing in a `[[move]]`
(`recipes/work-moves.toml`, whose header explains every key). Key poses for work say four things: `place` (pelvis) and
`joints` (how far the trunk bends), `feet = { l = [x, z, yaw, heel], r = [..] }` (the ball of the foot; `heel` deg raised),
`prop = { tool, at, up, front }` with `ik = { hand_r = { grip = "<tool>:right" } }`, and `look = [x, y, z]`. A hand may hold
its own second object (`ik.hand_l.prop`). `motiongen poses <ids>` prints each arm's reach (over 0.98 the hand will not get
there) and wrist bend.

```toml
[[move]]
id = "work.stir"
enter = [{ pose = "pose:work.stand", name = "Stand" }, { pose = "pose:stir.near", name = "Grasp", tokens = 11, hold_s = 0.15, event = "attach" }]
loop = [{ pose = "pose:stir.right", name = "Right", tokens = 7, play_s = 0.6, flow = true }, ...]   # 2+ keys
exit = [{ pose = "pose:stir.near", name = "Place", tokens = 8, event = "release" }, { pose = "pose:work.stand", name = "StandEnd", tokens = 11 }]
variants = [{}, { pace = 0.7 }]          # the takes; also poses = { "a" = "b" }, play_s = { Right = 0.8 }
# act = [..] instead of enter / loop / exit: a move that plays once (the chair scoot)
```

**Postures from Kimodo** (`work-postures.toml` -> `poses-work-kimodo.toml` -> `work-moves-kimodo.toml`): `run` makes takes of the
job itself (no pins: a held root takes the weight out), `strokes` lists where the hands turn and how the trunk, hips and knees
work there, and the key poses take those frames. `place = { base = N, .. }` makes frame N of the take the origin, so the poses of a
stroke keep its weight shift. Feet, tool and look are still written by hand. Two strokes of one take in the loop make the laps
differ; give their feet other spots and they step. Match the tool's upper hand to the take's. Kimodo has no table or tool: its
kneading hardly leans, so the push prompt was used and the weight on the dough was added by hand.

Output: `<out>/<id>/<id>.NN.bvh` (enter + 3 laps, 2 when the loop is over 4 s, + exit, to watch; the clip browser opens `<out>`), the parts the rows name in
`<out>/_parts/`, the raw chains in `<out>/_raw/`, the checks in `<out>/moves.json`. `BROKEN` = a hand off its tool, a sliding
foot, a joint that jumps, a limb through the body or the furniture, a seam that jumps (`LIMITS` in `moves.py`, guesses). The
checks only say what is broken; they say nothing about how a move looks. Usual causes: the tool's path passes too close to the
shoulder (the elbow flips) or out of reach: bow it with `arc`, or move a key. Strike frames (`hit`) are left out of the
joint-jump check. After a change to a pose or `tokens`: `--force`; after timing, `arc` or `step` only: `--finish-only`.

## link: MotionBricks link pieces (MG8)

`motiongen link <recipes...> --out <dir> [--hub-root <dir>] [--only <glob>] [--hand-mode slerp|model] [--plan] [--force]`
generates link pieces
(approach, enter/exit between hubs, loop seams) with NVIDIA MotionBricks v0.2.0 in-betweening: one process, one
resident `MotionBricks-SOMA-RP-v1` engine (TensorRT FP16 plan, cached in `--trt-cache`, default
`C:\mbtest\motionbricks\.trt-cache`; a missing plan builds once, ~7 min and ~7 GB host RAM). Per take:
`<out>/<id>/<id>.<nn>.bvh` (SOMA-77, standard T-pose rest, like every motiongen take), `.prov.json` (model, precision,
MotionBricks version + git commit, TensorRT, `from_hub` / `to_hub` or `from_clip` / `to_clip` = {path, frame},
context/target frames, allowed and chosen tokens, placement, start/end error, `correction` = the raw model's endpoint
miss per end that the endpoint correction spreads over the piece, `deterministic`, ms), `.contacts.json` (MotionBricks
foot contacts, heel/toe L/R 0-1) and a `jobs.jsonl` line. Resumable: takes with BVH + provenance are skipped. Then
`motiongen hubcheck <out> --hub-root <same>` measures both ends (hubs or clip frames), foot slide and the correction
table.

**Hands (MG8b, `--hand-mode`).** The model ignores the target wrists (raw miss 29-53 deg), and the endpoint correction
would spread that miss over the piece. `slerp` (default) therefore replaces the local rotations of the wrists and fingers
(the SOMA-77 subtrees under `LeftHand` / `RightHand`, 50 joints) with a slerp from the `from` pose to the `to` pose over
the piece, eased by smoothstep (zero speed at both ends: the hub ends are held poses, and the correction's linear weight
would start the hand at full speed). The rest of the body keeps the model output and its endpoint correction. `model`
keeps the model's corrected hands (MG8, the A/B arm). `.prov.json` records `hand_mode` (+ `hand_slerp`), the
correction size over the corrected joints only, the raw miss per body joint (`correction.per_joint`) and the wrist peak
speed. hubcheck's link table prints the hand mode, the forearm and wrist raw miss, and each wrist's peak frame-to-frame
speed (deg/s, from the BVH). Hand contacts stay runtime IK. Resume skips existing takes: switching modes needs `--force`
or a new `--out`.

**Venv.** It runs in the MotionBricks venv (Python 3.12, TensorRT, Warp; no torch), with this repo installed there:
`uv pip install -e <this repo> --python C:\mbtest\motionbricks\.venv\Scripts\python.exe`. Run it from any folder but
the clone's parent (`C:\mbtest`: the clone folder `motionbricks` would shadow the package). The two Kimodo steps the
link worker needs (rest-pose conversion `to_standard_tpose` / `from_standard_tpose`, and the Kimodo BVH format) are
ported to numpy in `motiongen/soma.py` (~110 lines for the Kimodo steps: rest change, BVH reader and writer; the
rest of its 250 lines are rotation helpers the worker needs anyway) with the rest data in `soma77_rest.json`
(extracted once from Kimodo's `somaskel77` assets, Apache-2.0), instead of a subprocess into the Kimodo venv: one venv,
no torch, no per-job process start, and the port is checked against Kimodo's own exports (`selftest`; byte-equal motion
on a T-pose take, 0.004 deg on a BONES-SEED-rest one) and against MotionBricks' `load_bvh` (1e-7).

**Recipe.** A link recipe (`motiongen/recipes/links-*.toml`) holds only these tables (`plan` / `run` refuse it):

```toml
[[link]]
id = "link.seat.chair.enter"          # dotted lowercase; takes are <id>.<nn>
from = "hub:stand.idle"               # or "clip:<path.bvh>#end" | "#start" | "#<frame>": context = the 4 frames ending there
to = "hub:sit.chair"                  # same forms: target = target_poses frames starting there
tokens = [8, 14]                      # exact (one int) or [lo, hi] (the model picks); 6..16 tokens = 18..58 frames
# seconds = 1.2                       # instead of tokens: nearest exact count (frames = 4 * tokens - 6, 30 Hz)
placement = "feet"                    # feet (default) | root | { dx = m, dz = m, dyaw = deg }
target_poses = 4                      # 1..4 target frames (4 keeps the target's velocity)
variants = [{}, { tokens = [6, 16] }] # one take per table, each overriding tokens / seconds / placement / target_poses

[[loop_seam]]
id = "seam.sit.chair.rest"
clip = "tier1/sit.chair.rest/loop/sit.chair.rest.loop.seat48.00.bvh"   # its last 4 frames -> its first frames
tokens = 6                            # default 6 (18 frames, the shortest)
```

**Hub loops (AN26a, `[[hub_loop]] id, hub = "<hub id>", clip = "<take.bvh>"` or a list of takes, tokens default [6, 10]):**
a loop take made exact on a hub, one joined take per clip (x variants, numbered in order, so a list is one prompt group):
link hub -> clip start (the clip turned to the hub's heading, its pelvis XZ on the hub's), the clip, link clip end -> the
hub where the take started (no placement: the link absorbs the clip's drift, so the loop closes in place). First and last
frame = the hub pose; `.prov.json` has `from_hub` = `to_hub`, `parts` (frame ranges of link_in / clip / link_out) and
both links' corrections; `.contacts.json` is null over the clip frames.

Hub sources and relative clip paths resolve against `--hub-root` (default `--out`). Placement turns the target to the
context's heading (ankles-to-toes vector) and then puts the target's mean ankle XZ (`feet`: planted feet, e.g.
stand <-> sit) or pelvis XZ (`root`, and loop seams) on the context's; `{dx, dz, dyaw}` is `feet`, then moved dx to the
character's left / dz forward and turned dyaw. The model has no seed: one input gives one take (`deterministic` in the
provenance checks a repeat; before 2026-12-02 a stream race could break that, Scrib BG-177), so variants sweep settings, not seeds. One segment is at most 1.93 s; longer pieces
(chained segments) are not built yet.

**Sample poses are refused.** MotionBricks' bundled motions (`<clone>/assets/motions`, BONES samples under the NVIDIA
Sample Data Evaluation License: evaluation only, no distributed derivatives) never serve as a pose source: a `from` /
`to` / `clip` or a hub source under that folder (clone found from `$MOTIONGEN_MOTIONBRICKS`, the importable package
and `C:\mbtest\motionbricks`), or any file named like a BONES-SEED take (`..._001__A549.bvh`), is a recipe error.
Licences: MotionBricks code Apache-2.0, the SOMA model under the NVIDIA Open Model Agreement (claims no ownership of
outputs; ship the agreement if the weights are ever redistributed, which this repo never does), TensorRT under NVIDIA's
SLA, all inside this offline tool; Scrib ships only the clips.

## creature: UniMate clips on the game's creature skeletons (MQ25)

`python -m motiongen creature <step> motiongen/recipes/creatures.toml [--only guar,...]`, one step at a time:

| Step | What | Where it runs |
|---|---|---|
| `export` | dump each creature's Morrowind keyframes (`creatures_bpy.py dump`), plan the reference clips (`creatures.plan_refs`: loops squeezed to whole cycles in UniMate's 60-frame window, the attack spread over it), write a reference GLB whose rest is the NIF node rest (the skin bind pose is scattered on some rigs) | UniMate venv (pip `bpy` + io_scene_mw), CPU, seconds |
| `rig` | UniMate `rig_preprocess` (rule labels), stops for review; fix `rig/annotation.json` by hand (sides are the creature's own: +X is left for a body facing +Z; quadruped front legs `Left Front Thigh`...), then `rig --build` (keeps it as `annotation.reviewed.json`). `creatures_rig.py` turns off stage 4's dataset-cleaning clip filters (a calm idle is "low activity", a fast strike "discontinuous") | UniMate venv, CPU, seconds |
| `generate` | in-betweening with frames 0,1,-2,-1 kept (the reference's loop ends / the attack's start and end), `reps` takes per action; waits for `vram_mb` free first (the GPU is shared) | UniMate venv, CUDA |
| `build` | decode (`creatures_unimate.py`, FK from `tpos_offsets`), transfer onto the game skeleton (`creatures.unimate_moved`), heading drift fix + root warp (a walk lands on Morrowind's own travel for those cycles; UniMate's own share is kept as a gate), back to Morrowind's tempo, loop closure, zero-phase low-pass, GLB per take on the skeleton's exact joints, read back and verified; metrics for every take and for Morrowind's own clips (`takes.json`) | Kimodo venv, CPU, seconds |
| `pick` | gates (own travel >= 50 % of Morrowind's, skate <= Morrowind's + 0.10, GLB FK error) then the lowest jitter, per creature and action (none passing: the least bad, marked); copies the picks to `out`, writes `picks.json`, `picks.md`, `picks.ron.txt` (the Scrib `animation/sources.ron` lines) | Kimodo venv |

Inputs: the user's own Morrowind meshes extracted to `paths.meshes`, the game skeletons dumped by Scrib
(`MQ25_SKELETON_DIR=... cargo test -p mw_bake --test it creature_lab_real_install::dump_creature_skeletons -- --ignored`).
Everything under `work` and `meshes` stays local (Bethesda data). UniMate: code MIT, weights CC BY-NC 4.0 used locally
only; its clips may ship (Scrib DECISIONS 2026-12-02/03).
