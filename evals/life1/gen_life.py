# SPDX-License-Identifier: GPL-3.0-or-later
# MQ23 life batch 1 (2026-12-03), kept as written by the batch so the picks can be re-run and audited.
# writes life-batch1.toml (free-standing ambient actions, MQ23)
acts = [
 # id, seconds, root, prompt
 ("life.stretch", 6.0, "fixed_xz", "A person standing still raises both arms high above their head and stretches their whole body with a big yawn, then lowers their arms and stands relaxed."),
 ("life.yawn", 5.0, "fixed_xz", "A sleepy person standing still yawns widely, covering their mouth with one hand, rubs their eyes, then lowers the hand and stands relaxed."),
 ("life.look_around", 6.0, "fixed_xz", "A person standing still turns their head and shoulders to look slowly to the left, then slowly to the right, then faces forward again."),
 ("life.look_sky", 5.0, "fixed_xz", "A person standing still tilts their head back and looks up at the sky, shading their eyes with one hand, then lowers the hand and looks ahead."),
 ("life.wipe_brow", 4.0, "fixed_xz", "A tired person standing still wipes the sweat from their forehead with the back of one hand, breathes out, then lowers the hand."),
 ("life.scratch_head", 4.0, "fixed_xz", "A puzzled person standing still scratches the back of their head with one hand, then lowers the hand to their side."),
 ("life.rub_neck", 5.0, "fixed_xz", "A person standing still rubs the back of their stiff neck with one hand and rolls their head, then lowers the hand to their side."),
 ("life.cross_arms", 6.0, "fixed_xz", "A person standing still crosses their arms over their chest and waits impatiently, shifting their weight, then uncrosses their arms."),
 ("life.hands_hips", 5.0, "fixed_xz", "A person standing still puts both hands on their hips and looks around, then drops their hands to their sides."),
 ("life.shiver", 5.0, "fixed_xz", "A cold person standing still hugs themselves and rubs their upper arms with their hands, shivering, then lowers their arms to their sides."),
 ("life.warm_hands", 6.0, "fixed_xz", "A person standing in front of a fire holds both hands out in front of them at waist height to warm them, rubs their hands together, then lowers them to their sides."),
 ("life.talk.explain", 6.0, "fixed_xz", "A person standing still talks to someone in front of them, explaining something with lively hand gestures, then lowers their hands to their sides."),
 ("life.talk.listen", 6.0, "fixed_xz", "A person standing still listens to someone in front of them, nods their head a few times, then shrugs and answers with an open hand gesture."),
 ("life.wave", 4.0, "fixed_xz", "A person standing still raises their right hand and waves hello to someone far away, then lowers the arm to their side."),
 ("life.beckon", 4.0, "fixed_xz", "A person standing still beckons someone to come closer, waving them in with one hand, then lowers the hand to their side."),
 ("life.point", 4.0, "fixed_xz", "A person standing still points into the distance with their right arm outstretched, then lowers the arm to their side."),
 ("life.bow", 4.0, "fixed_xz", "A person standing still bows politely, bending forward at the waist, then straightens up and stands relaxed."),
 ("life.startle", 5.0, None, "A person standing still is suddenly startled by a loud noise behind them, flinches and jumps half a step back, looks around, then calms down and stands still."),
 ("life.flinch", 4.0, "fixed_xz", "A person standing still flinches and quickly raises both forearms in front of their face to protect themselves, then slowly lowers them."),
 ("life.kneel_inspect", 7.0, None, "A person standing still kneels down on one knee, touches the ground with one hand to inspect something, then stands back up."),
 ("life.nod_off", 6.0, "fixed_xz", "A very tired person standing still slowly lets their head drop forward as they doze off, then jerks awake and straightens up."),
 ("life.drunk_sway", 6.0, None, "A drunk person standing on the spot sways unsteadily from side to side, stumbles a little, then catches their balance and stands still."),
]
out = ["# SPDX-License-Identifier: GPL-3.0-or-later",
"# MQ23 first ambient batch (Scrib owner request 2026-12-03: \"the world is alive\" actions in one test level, Scrib",
"# levels/life-actions.ron). Free-standing actions, no props: each take starts and ends on the stand.idle hub (AN43), so",
"# an NPC plays it from its idle and returns to it, with pauses between. Run with --hub-root \"<scrib>/animation packs/",
"# generated\". Two rounds (MQ9): --round 1 (4 takes), triage, --round 2 (the rest). Takes picked by rule in Scrib",
"# (gates, then fewest posture flags, then least skate), never by eye.",
""]
for id_, dur, root, prompt in acts:
    c = 'start_pose = "hub:stand.idle", end_pose = "hub:stand.idle"' + (f', root = "{root}"' if root else '')
    out += ["[[activity]]", f'id = "{id_}"', 'point = "ground"', 'props = []', 'phases = ["act"]', 'variants = 8',
            f'duration = {dur}', f'prompt = "{prompt}"', f'constraints.act = {{ {c} }}', ""]
open("D:/Gamedev/scrib-motiongen/motiongen/recipes/life-batch1.toml", "w", newline="\n").write("\n".join(out))
print(len(acts))
