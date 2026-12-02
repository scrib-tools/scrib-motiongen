# Life batch 1 (MQ23, 2026-12-03)

Scripts that made the `life-actions` test level's clips, kept as run:

- `gen_life.py` writes `motiongen/recipes/life-batch1.toml` (prompts, seconds, root mode per action).
- `pick.py <scrib>/animation packs/generated` picks one take per action **by rule**, never by eye: Kimodo takes = not
  gated, then fewest posture flags, then least foot skate, then jerk p99; link pieces = fewest frames over 2 cm inside
  a solid, then the shallowest. Writes `life1/picks.json` (with runner-ups) and prints the table.
- `ron_lines.py` turns `picks.json` into the Scrib `sources.ron` file entries and slot rows.

Next batches should fold the pick rule into a `motiongen pick` command instead of copying these.
