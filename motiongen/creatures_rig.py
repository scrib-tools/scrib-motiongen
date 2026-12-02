# SPDX-License-Identifier: GPL-3.0-or-later
"""UniMate's rig_preprocess for `motiongen creature rig` (MQ25), run in the UniMate venv from the clone's root: the same
CLI, with stage 4's dataset-cleaning clip filters off (low activity, discontinuity; unimate
data_process/utils/motion_features.py, read at b78c780). Our reference clips are Morrowind's own keyframes: a calm idle
is "low activity" and a fast attack strike "discontinuous" to those heuristics, and in-betweening only reads the kept
frames anyway. Nothing in the clone is changed.

Usage (cwd = the UniMate clone): python creatures_rig.py run <rig_preprocess run arguments>
"""
import os
import sys

sys.path.insert(0, os.getcwd())
from data_process.feature_extraction import extract_features as ef  # noqa: E402

_parse = ef.parse_args
ef.parse_args = lambda argv=None: _parse(list(argv or []) + ["--activity_threshold", "0", "--jump_step_threshold", "1e9",
                                                            "--jump_ratio_threshold", "1e9"])
from data_process.rig_preprocess.cli import main  # noqa: E402

sys.exit(main())
