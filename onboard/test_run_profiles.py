#!/usr/bin/env python3
"""runs/<profile>.yaml IS the flag list gate_hover.sh built for that run.

The `./run` rewrite (docs/PLAN_RUN_LAUNCHER.md; the launcher itself was removed on 2026-12-08) was a PURE MECHANISM CHANGE for the
five runs that already existed: the same start_sequence.py options, reached through
a yaml whose keys are the argparse `dest` names instead of through a per-mode flag
block in a shell script. So the gate is equality, and this file is that gate.

This repository (AIGP-PQ2, 2026-09-24) carried ONE profile, runs/course.yaml -- the run
Gollum 0185 flew; since 2026-11-11 that run is runs/course_0185.yaml (course.yaml is se3 in RATE now),
and aigp.registry.PROFILE_NAMES declares both. The five other
records (hover, gate_hold, level, circle, sysid) went with their yamls
(docs/history/provenance.md); the course's record stays, with every deliberate move since the
capture listed in SINCE below, the flown 0185 configuration included.

SHELL below is not transcribed by eye. Each list was captured by running
gate_hover.sh's own `load_config` and its own command assembly (lines 93-189 and
392-425 at commit 5a54dbc) against the three yamls, with the ssh removed -- so it is
what the shell PRODUCED on 2026-09-20, not what someone thought it produced. The
capture is a one-shot harness and is not kept: gate_hover.sh is deleted by increment
5, and after that these lists are the record of what it used to build.

    py -3.14 onboard/test_run_profiles.py     (or any interpreter with PyYAML and
                                               numpy that can import start_sequence)

Companions: onboard/test_run_config.py (the four-layer resolution and its refusals),
onboard/test_gate_detector_modes.py (whose COURSE and GATE lists this file also
checks itself against).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]

from aigp.registry import PROFILE_NAMES, SIM_PROFILE_NAMES, WALK_PROFILE_NAMES         # noqa: E402
from seqlib.args import RUNS_DIR, build_parser, profile_path, run_layer   # noqa: E402

# ---------------------------------------------------------------- the oracle
# What `./gate_hover.sh DRONE ...` put on the board's command line, minus the
# `python3 -u ~/target/start_sequence.py` stem and minus --dry-run (which is the
# launcher's, never a yaml's). Captured 2026-09-20 from gate_hover.sh itself.
SHELL = {
    # ./gate_hover.sh DRONE --config gate_hover.yaml --mode 4
    "course_0185": [
        "--law", "course", "--fc-mode", "angle", "--override-mask", "15",
        "--gate-source", "camera", "--gate-map", "--gate-map-tau-c", "0",
        "--hover-alt", "1.35", "--course-stop-after-gate", "gate_1",
        "--course-cruise", "1.8", "--course-tilt-max-deg", "10",
        "--course-corridor-m", "2.5", "--course-yaw", "plan",
        "--max-flight-s", "120", "--course-stop-past-m", "3",
        "--control", "pid", "--rc-hz", "100",
        "--poll-hz", "imu=200,attitude=50,altitude=2,rc=5,battery=1",
        "--gate-tap-width", "960", "--max-session-s", "300",
        "--hover-s", "1", "--gate-detector", "classical",
    ],
}
# The `env NAME=VALUE ...` prefix the shell put in front of python3 for each config,
# from the same capture. Only hover_box.yaml (the `hover` profile) carried no `env:`.
# Since 2026-09-21 the profiles carry the same names under `params:` (typed: 30, true);
# `as_shell` below spells a params: value the way the shell prefix did, for the comparison.
SHELL_ENV = {
    "course_0185": {"DET_V2_BUDGET_MS": "30", "DET_V2_PIPELINE": "1"},
}

# ------------------------------------------ deliberate changes since then ---
# The lists above are the RECORD of what gate_hover.sh built on 2026-09-20 and are
# never edited -- that is the whole point of them. A profile that has deliberately
# moved since the conversion records the move here instead, appended to the shell's
# own flag list, so the equality test keeps running and the difference between the
# old launcher and today's run is a list somebody wrote on purpose.
#
# course, 2026-09-20 (the V1pV2 merge): the course flies `V1pV2` -- the classical
# cascade first with its fits kept WHOLE, then v2 published only on the blobs no
# classical fit covers. It is the one mode whose FLOOR against `classical` is 0 by
# construction (docs/FLIGHTPATH_V2_SAFETY.md), which is why it is the course's
# default while every other profile still pins `classical`. LOC_MAX_RANGE_M 80 is
# the localize window that goes with it (= gate_detector.RELIABLE_RANGE_M, so v2
# refuses nothing v1 publishes).
#
# course, 2026-09-21 (the course law's tune, from Frodo's sysid 0170-0176 and course runs
# 0160-0167): the tilt limit 10 -> 15 deg (0160 ended ON the 10 deg clamp), the attitude
# slew 15 -> 30 deg/s, kx/kv 1.2/2.0 -> 2.5/3.0 -- literals in GeoGains until that day, so
# the shell could not have passed them -- and the integral term 0160-0168 flew from the
# command line. Simulated (tools/course_sim.py), not flown.
#
# course, 2026-09-21 (the straight-run-in spline, --course-knots): the yaw law back to
# `handoff`. It reads no per-spline plan file, so `course_knots` alone swaps the spline.
#
# course, 2026-09-21 (the competition defaults): the WHOLE course by default -- course_gates
# 23 (both laps, gate 1 three times) in place of the stop knot gate_1, which is DROPPED from
# the profile (a knot next to a written course_gates is refused now); 10 min to fly it
# (max_flight_s 600, max_session_s 780, course_timeout_s 600; 120 s would have landed a
# two-lap run mid-lap); and native both, which every course flight passed by hand. Not flown.
#
# course, 2026-09-21 pm (the owner's decisions after the gate strikes, docs/PLAN_NEXT_SESSION_
# 2026-09-21.md): ONE set of position gains for a course run -- the hover law's pos_kp/kd/ki
# pinned EQUAL to the course law's kx/kv/ki, at what has actually flown both phases, 1.2 / 2.0 /
# 0.15 (the simulated 2.5 / 3.0 never flew; 0177-0180 typed only the course pair and took off on
# the argparse 0.6 / 0.9 / 0.05, hover error 1.04-1.09 m rms); the hover before the course 1 -> 4 s
# (no more box slots: it is where the hold gains and the FC's attitude get looked at); the far-gate
# cutoff LOC_MAX_RANGE_M 80 -> 18 ("never above 18 m"); and ESKF15_LEVEL_FC_SIGMA_DEG 10 (the
# FC's attitude drifts 2-4 deg in flight and at 2 deg the filter followed it); the tilt limit and
# the attitude slew BACK to the pair that flew through 0168, 10 deg / 15 deg/s (15 / 30 stood for a
# day, simulated, and flew only on 0178 and 0180, which both struck a gate); and the cruise
# 1.8 -> 1.0 m/s, the owner's target after five strikes in nine flights. None of it flown together.
# every profile, 2026-09-21 pm (the tree Frodo 0192 flew, made the default for everything): the
# detector is V1pV2 on the box and the single gate too, not only the course, and the board's own
# argparse defaults now equal the course profile's flown set (native both, V1pV2, 1.2 / 2.0 / 0.15
# in both laws, tilt 10 / slew 15, cruise 1.5, hover 4 s, gate_acquire 40, tap 960, tau_c 0), so a
# bare command flies what 0192 flew.
#
# course, 2026-09-24 (this repository: the configuration Gollum 0185 flew on 2026-09-22 made the
# default at every layer, docs/history/provenance.md): kx 4 / kv 2.5 in both laws and the attitude slew 25
# deg/s (typed after `--` on 0185, never in a file until now), the corridor 4 m, max_session_s 1500,
# and the attempt file's guards folded into the profile -- hover_throttle 0.215, v_cap_factor 3,
# v_cap_s 0.5, fence_margin_m 3, min_cell_v 3.4, cells 6, course_lost fly_on, course_lost_land_s 10,
# course_a_lat_max 0.8, native_cuda require. The board's own argparse defaults say the same.
SINCE = {
    "course_0185": ["--gate-detector", "V1pV2", "--course-yaw", "handoff",
               "--course-tilt-max-deg", "10", "--course-att-slew-dps", "25",
               "--course-cruise", "1.5",
               "--course-kx-xy", "4.0", "--course-kv-xy", "2.5",
               "--pos-kp", "4.0", "--pos-kd", "2.5", "--pos-ki", "0.15", "--hover-s", "4",
               "--course-ki-xy", "0.15", "--course-ki-z", "0.25",
               "--course-gates", "23", "--max-flight-s", "600", "--max-session-s", "1500",
               "--course-timeout-s", "600", "--native", "both",
               "--gate-acquire-s", "40",      # 2026-09-21: 0160 and 0180 typed 40; the default 10 never flew
               "--course-stop-past-m", "2",   # 2026-09-21 pm: the rest point 1.4 m inside the fence at 1.5 m/s
               "--course-corridor-m", "4",    # 2026-09-24: 0185's, and below the attempt file's keys, folded in
               "--hover-throttle", "0.215", "--v-cap-factor", "3", "--v-cap-s", "0.5",
               "--fence-margin-m", "3", "--min-cell-v", "3.4", "--cells", "6",
               "--course-lost", "fly_on", "--course-lost-land-s", "0", "--course-a-lat-max", "0.8",
               "--native-cuda", "require"],
}
# dests the shell passed that a profile has deliberately DROPPED since (the flag stays in the
# record above; the yaml must not carry it)
DROPPED = {
    "course_0185": ["course_stop_after_gate",      # 2026-09-21: course_gates 23 is the stop
                    "hover_throttle"],             # 2026-12-07: the drone's own (autonomy.yaml); here it replaced every drone's measurement
}
SINCE_ENV = {
    "course_0185": {"LOC_MAX_RANGE_M": "18", "ESKF15_LEVEL_FC_SIGMA_DEG": "10"},
}

fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


def flags_to_dests(ap, flags):
    """{dest: value} for the options this command line actually names -- the same
    'was it typed?' test parse_args uses for config_provenance, so the comparison
    is of what the run ASKED for, not of every default underneath it."""
    ns = ap.parse_args(flags)
    typed = set()
    for act in ap._actions:
        for opt in act.option_strings:
            if any(t == opt or t.startswith(opt + "=") for t in flags):
                typed.add(act.dest)
    return {d: getattr(ns, d) for d in typed}


print("--- every profile named in the registry has a file, and the reverse")
on_disk = sorted(f[:-5] for f in os.listdir(RUNS_DIR) if f.endswith(".yaml"))
chk(not set(PROFILE_NAMES) & set(SIM_PROFILE_NAMES),
    "no profile is declared both a drone's and a simulator's",
    f"in both: {sorted(set(PROFILE_NAMES) & set(SIM_PROFILE_NAMES))}")
chk(tuple(on_disk) == tuple(sorted(PROFILE_NAMES + SIM_PROFILE_NAMES + WALK_PROFILE_NAMES)),
    "runs/*.yaml == aigp.registry.PROFILE_NAMES + SIM_PROFILE_NAMES + WALK_PROFILE_NAMES",
    f"files {on_disk} vs declared {sorted(PROFILE_NAMES + SIM_PROFILE_NAMES + WALK_PROFILE_NAMES)}")
# a profile made after gate_hover.sh was deleted has no shell capture to equal; each says why
NO_SHELL = {"course": "se3 in RATE, the default since 2026-11-11 (owner): made after the launcher rewrite"}
chk(tuple(sorted(SHELL)) == tuple(sorted(set(PROFILE_NAMES) - set(NO_SHELL))),
    "this file's oracle covers every profile but those made since (NO_SHELL)",
    f"oracle {sorted(SHELL)} vs declared {sorted(PROFILE_NAMES)} less {sorted(NO_SHELL)}")

print("\n--- each profile resolves to the flag list gate_hover.sh built, key for key")
for name in sorted(SHELL):
    ap = build_parser()
    want = flags_to_dests(ap, SHELL[name] + SINCE.get(name, []))
    got, env, label = run_layer(profile_path(name), ap)
    dropped = set(DROPPED.get(name, []))
    missing = sorted(set(want) - set(got) - dropped)
    extra = sorted(set(got) - set(want))
    chk(not missing, f"{name}: no flag lost in the conversion",
        f"runs/{name}.yaml is missing {missing}" if missing else "")
    chk(not (dropped & set(got)), f"{name}: what DROPPED names is really gone from the yaml",
        f"runs/{name}.yaml still sets {sorted(dropped & set(got))}" if dropped & set(got) else "")
    chk(not extra, f"{name}: nothing invented",
        f"runs/{name}.yaml sets {extra}, which the shell never passed" if extra else "")
    differ = {k: (want[k], got[k]) for k in sorted(set(want) & set(got)) if want[k] != got[k]}
    chk(not differ, f"{name}: every value equals the shell's",
        "; ".join(f"{k}: shell {w!r} -> yaml {g!r}" for k, (w, g) in differ.items()))
    want_env = dict(SHELL_ENV[name], **SINCE_ENV.get(name, {}))
    as_shell = {k: ("1" if v is True else "0" if v is False else str(v)) for k, v in env.items()}
    chk(as_shell == want_env, f"{name}: the params: block is the shell's env prefix (plus SINCE)",
        f"want {want_env} -> yaml {as_shell}")
    chk(label == f"runs/{name}.yaml", f"{name}: names itself as runs/{name}.yaml", label)

print("\n--- the flag list is complete: nothing was dropped between shell and oracle")
# 21 options in the course's record: if a flag is added to a profile without being added
# here, `nothing invented` above fires; this pins the count so a silent edit to BOTH
# sides at once still reads as a change.
WANT_N = {"course_0185": 21}
for name in sorted(SHELL):
    ap = build_parser()
    n = len(flags_to_dests(ap, SHELL[name]))
    chk(n == WANT_N[name], f"{name}: {WANT_N[name]} options", f"got {n}")

# ------------------------------------------------- against the older oracle
# onboard/test_gate_detector_modes.py carries a hand-transcribed list. It is kept where
# it is (that file's own test needs it), and checked here because a second copy of the
# same fact is only safe while something compares them. (Its GATE list, hover_box.yaml's
# mode 2, went with runs/hover.yaml on 2026-09-24.)
print("\n--- against onboard/test_gate_detector_modes.py's COURSE")


def lists_from(path, *names):
    """The named module-level list literals, read with ast. That file is a SCRIPT:
    importing it runs its own 60 checks and overrides DET_* parameters."""
    import ast
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name) and t.id in names:
                out[t.id] = ast.literal_eval(node.value)
    missing = [n for n in names if n not in out]
    if missing:
        raise SystemExit(f"{path}: no top-level list(s) {missing} any more")
    return [out[n] for n in names]


ORACLE = os.path.join(HERE, "test_gate_detector_modes.py")
(O_COURSE,) = lists_from(ORACLE, "COURSE")

# COURSE is gate_hover.yaml mode 4 with --gates 6, plus the position gains of the 0160-0192
# era. It is STALE in eleven places: the stop is the whole course now (course_gates 23 ->
# gate_22, 2026-09-21), the two timers are the 10 min a course attempt may take (600, and the
# session 1500 s since 2026-09-24; the --gates 6 arithmetic gave 130 / 310), the hover before
# the course is 4 s, the cruise 1.5 m/s, the rest point 2 m, and -- what Gollum 0185 flew on
# 2026-09-22, the default at every layer since 2026-09-24 -- kx 4 / kv 2.5 in both laws and a
# 4 m corridor. Pinned here with both numbers so that fixing the oracle is a deliberate act
# that shows up as this test going red, not a silent divergence.
ap = build_parser()
course_oracle = flags_to_dests(ap, O_COURSE)
STALE = {"course_stop_after_gate": ("gate_5", "gate_22"),
         "hover_s": (1.0, 4.0),                      # 2026-09-21 pm, the owner's 4 s hover
         "course_stop_past_m": (3.0, 2.0),           # 2026-09-21 pm: the gate-1 rest point 1.4 m inside the fence at 1.5 m/s
         "course_cruise": (1.8, 1.5),                # 2026-09-21 pm, the owner's 1.5 m/s (1.0 for an hour, never flown)
         "max_flight_s": (120.0, 600.0),
         "max_session_s": (300.0, 1500.0),           # 2026-09-24: 0185's (780 = 600 + 180 through 0192)
         "pos_kp": (1.2, 4.0),                       # 2026-09-24: 0185's, typed after `--` on that run
         "pos_kd": (2.0, 2.5),
         "course_kx_xy": (1.2, 4.0),
         "course_kv_xy": (2.0, 2.5),
         "course_corridor_m": (2.5, 4.0)}            # 2026-09-24: 0185's (2.5 through 0192)
for k, (old, new) in STALE.items():
    chk(course_oracle.get(k) == old,
        f"COURSE still carries the stale {k} {old!r} (live: {new!r}); if it was fixed, "
        f"drop {k} from STALE here", course_oracle.get(k))
ap = build_parser()
course, _, _ = run_layer(profile_path("course_0185"), ap)
course = dict(course)
# what the profile's own `course_gates: 23` derives on the board (the timers it would raise
# are already above the 40 + 15 x 23 = 385 s rule)
course.update(course_stop_after_gate="gate_22")
differ = {k: (course_oracle[k], course.get(k, "<absent>"))
          for k in sorted(course_oracle)
          if k not in STALE and course_oracle[k] != course.get(k)}
chk(not differ, "COURSE agrees with runs/course_0185.yaml + its 23 gates everywhere it is not stale",
    "; ".join(f"{k}: COURSE {a!r} -> profile {b!r}" for k, (a, b) in differ.items()))
for k, (old, new) in STALE.items():
    chk(course.get(k) == new, f"runs/course_0185.yaml + its 23 gates has the LIVE {k}",
        f"want {new!r} (the oracle's stale value is {old!r}), got {course.get(k)!r}")

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("all checks passed")
