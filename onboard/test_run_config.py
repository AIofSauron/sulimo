#!/usr/bin/env python3
"""The run configuration: --course-gates on the board, and the four-layer resolution.

    py -3.14 onboard/test_run_config.py   (or any interpreter with PyYAML and numpy
                                           that can import start_sequence)

Section 1 is increment 2 of docs/PLAN_RUN_LAUNCHER.md: `--gates N` was a SHELL flag
that turned itself into `--course-stop-after-gate gate_(N-1)` and raised two timers
by a heuristic, so the log recorded gate_5 and never that six had been asked for.
It is a board flag now, validated against the path's own gate count, with the
timing rule beside it and both derivations in config_provenance.

Section 2 is increment 3: autonomy.yaml, then the profile, then the attempt, then
the command line, each overriding the one above, every value carrying where it came
from; and the refusals -- fly/dry_run at any layer, an unknown key, a bad choice.

Companion: onboard/test_run_profiles.py, which is the equality gate against the
flag lists gate_hover.sh used to build.
"""
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]

import start_sequence as ss                                          # noqa: E402
from seqlib.args import build_parser                                 # noqa: E402

fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


def parse(argv):
    """(namespace, error text). argparse writes its message to stderr and exits."""
    err = io.StringIO()
    argv = list(argv)
    if "--drone" not in argv:               # there is no default drone (drone_identity): every run here is Gollum's unless it says otherwise
        argv += ["--drone", "gollum"]
    try:
        with contextlib.redirect_stderr(err):
            return ss.parse_args(argv, ap=build_parser()), ""
    except SystemExit:
        return None, err.getvalue()


# A course command line with no --course-gates and no stop knot: what runs/course.yaml
# resolves to, minus the stop, so each test below adds only the thing it is testing.
COURSE = ["--law", "course", "--pos-kp", "1.2", "--pos-kd", "2.0", "--pos-ki", "0.15", "--course-kx-xy", "1.2", "--course-kv-xy", "2.0", "--course-ki-xy", "0.15", "--fc-mode", "angle", "--override-mask", "15",
          "--gate-source", "camera", "--gate-map", "--gate-map-tau-c", "0",
          "--hover-alt", "1.35", "--course-cruise", "1.8", "--course-tilt-max-deg", "10",
          "--course-corridor-m", "2.5", "--course-yaw", "handoff",
          "--max-flight-s", "120", "--course-stop-past-m", "3",
          "--control", "pid", "--rc-hz", "100", "--gate-tap-width", "960",
          "--max-session-s", "300", "--hover-s", "1"]
N_GATES = 23          # gate_0 .. gate_22: both laps, the stacked gate 9 counted twice

print("=== 1. --course-gates, the flag that used to live in the shell ===")

print("\n--- the default is the whole course (2026-09-21): 23 gates, gate 1 three times")
a, err = parse(COURSE)
chk(a is not None and a.course_gates == 23 and a.course_stop_after_gate == "gate_22",
    "no gate count, no knot: 23 gates, stop gate_22",
    err.strip().splitlines()[-1:] if a is None else (a.course_gates, a.course_stop_after_gate))
chk(a is not None and a.max_flight_s == 385.0 and a.config_provenance["course_gates"] == "default",
    "  ... max_flight_s 120 -> 385 (40 + 15 x 23) and the count's provenance is default",
    None if a is None else (a.max_flight_s, a.config_provenance["course_gates"]))
a, err = parse(COURSE + ["--course-stop-after-gate", "gate_1"])
chk(a is not None and a.course_stop_after_gate == "gate_1" and a.course_gates == 0 and a.max_flight_s == 120.0,
    "a knot somebody wrote switches the DEFAULT count off: stop gate_1, max_flight_s 120",
    err.strip().splitlines()[-1:] if a is None else (a.course_stop_after_gate, a.course_gates, a.max_flight_s))
chk(a is not None and a.config_provenance["course_gates"].startswith("derived: 0, --course-stop-after-gate gate_1"),
    "  ... and the record says why the count is 0", None if a is None else a.config_provenance["course_gates"])
a, err = parse(["--law", "hover", "--hover-alt", "1.35", "--fence-up", "1.7"])
chk(a is not None and a.course_gates == 23, "a hover run carries the unused default 23 and is not refused for it",
    err.strip().splitlines()[-1:] if a is None else a.course_gates)

print("\n--- N gates and the knot it names are the same run, but for the two timers")
by_n, _ = parse(COURSE + ["--course-gates", "6"])
by_knot, _ = parse(COURSE + ["--course-stop-after-gate", "gate_5"])
chk(by_n is not None and by_knot is not None, "both parse",
    "" if by_n is not None and by_knot is not None else "one was refused")
if by_n is not None and by_knot is not None:
    # env_snapshot is skipped because it is a test artefact, not a config difference:
    # parse_args snapshots the environment BEFORE it writes DET_*/ESKF15_*, so the
    # second call in one process sees what the first left behind. In a real run (one
    # parse per process) the two are identical.
    skip = {"course_gates", "max_flight_s", "max_session_s", "config_provenance", "params_snapshot",
            "params_provenance"}
    differ = {k: (getattr(by_knot, k), getattr(by_n, k))
              for k in vars(by_knot) if k not in skip and
              repr(getattr(by_knot, k)) != repr(getattr(by_n, k))}
    chk(not differ, "--course-gates 6 == --course-stop-after-gate gate_5 in every other setting",
        "; ".join(f"{k}: knot {a!r} -> N {b!r}" for k, (a, b) in differ.items()))
    chk(by_n.course_stop_after_gate == "gate_5", "--course-gates 6 stops at gate_5 (the off-by-one)",
        by_n.course_stop_after_gate)
    # the bump gate_hover.sh:257-258 applied: max(yaml, 40 + 15N), then that + 180
    chk((by_knot.max_flight_s, by_n.max_flight_s) == (120.0, 130.0),
        "max_flight_s 120 -> 130 with 6 gates (40 + 15 x 6)",
        f"knot {by_knot.max_flight_s} -> N {by_n.max_flight_s}")
    chk((by_knot.max_session_s, by_n.max_session_s) == (300.0, 310.0),
        "max_session_s 300 -> 310 with 6 gates (max_flight_s + 180)",
        f"knot {by_knot.max_session_s} -> N {by_n.max_session_s}")

print("\n--- and every one of the three says in the record that it was derived")
if by_n is not None:
    p = by_n.config_provenance
    for dest, want in (("course_stop_after_gate", "derived: --course-gates 6"),
                       ("max_flight_s", "derived: --course-gates 6 (40 + 15 s a gate)"),
                       ("max_session_s", "derived: --course-gates 6 (max_flight_s + 180 s for the arm)")):
        chk(p.get(dest) == want, f"config_provenance[{dest!r}]", f"{p.get(dest)!r} (want {want!r})")
    chk(p.get("course_gates") == "cli", "config_provenance['course_gates'] is cli", p.get("course_gates"))

print("\n--- the timers are raised, never lowered, and 'no limit' stays no limit")
a, _ = parse(COURSE[:COURSE.index("--max-flight-s")] + COURSE[COURSE.index("--max-flight-s") + 2:]
             + ["--max-flight-s", "400", "--course-gates", "6"])
chk(a is not None and a.max_flight_s == 400.0, "a longer --max-flight-s survives 6 gates",
    None if a is None else a.max_flight_s)
chk(a is not None and a.config_provenance["max_flight_s"] == "cli",
    "  ... and still reads as cli, not derived",
    None if a is None else a.config_provenance["max_flight_s"])
base_nolimit = [x for i, x in enumerate(COURSE)
                if COURSE[i] != "--max-session-s" and (i == 0 or COURSE[i - 1] != "--max-session-s")]
a, _ = parse(base_nolimit + ["--max-session-s", "0", "--course-gates", "6"])
chk(a is not None and a.max_session_s == 0.0,
    "--max-session-s 0 (no limit) is NOT turned into 310 by the rule",
    None if a is None else a.max_session_s)

print("\n--- the path's own gate count is the bound, and it is checked at parse")
a, err = parse(COURSE + ["--course-gates", str(N_GATES)])
chk(a is not None and a.course_stop_after_gate == f"gate_{N_GATES - 1}",
    f"--course-gates {N_GATES} is the last gate pass", None if a is None else a.course_stop_after_gate)
a, err = parse(COURSE + ["--course-gates", "24"])
chk(a is None and "the path has 23 gate passes" in err,
    "--course-gates 24 refused, naming the path's count", err.strip().splitlines()[-1:] or "accepted")
a, err = parse(COURSE + ["--course-gates", "0"])
chk(a is not None and a.course_stop_after_gate == "",
    "--course-gates 0 is off, not gate_-1", None if a is None else repr(a.course_stop_after_gate))
a, err = parse(COURSE + ["--course-gates", "-1"])
chk(a is None and "N is 1 to 23" in err, "--course-gates -1 refused",
    err.strip().splitlines()[-1:] or "accepted")

print("\n--- it belongs to the course law, and not to two stops at once")
a, err = parse(["--law", "hover", "--course-gates", "3"])
chk(a is None and "is for --law course" in err, "--course-gates with --law hover refused",
    err.strip().splitlines()[-1:] or "accepted")
a, err = parse(COURSE + ["--course-gates", "6", "--course-stop-after-gate", "gate_2"])
chk(a is None and "one or the other" in err,
    "--course-gates AND --course-stop-after-gate both typed: refused",
    err.strip().splitlines()[-1:] or "accepted")

print("\n=== 2. the four layers, resolved on the board ===")

import ast                                                          # noqa: E402
import shutil                                                       # noqa: E402
import tempfile                                                     # noqa: E402

from seqlib.args import RUNS_DIR, _label, run_layer                  # noqa: E402

DRONE = "gollum"        # a drone with a `drones.<name>:` section, so layer 1 has two halves
SESSION = os.path.join(RUNS_DIR, "attempts", "_selftest_%d" % os.getpid())
TMP = tempfile.mkdtemp(prefix="run_config_test_")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def attempt(name, text):
    return write(os.path.join(SESSION, name + ".yaml"), text)


def tmp_yaml(name, text):
    return write(os.path.join(TMP, name), text)


try:
    os.makedirs(SESSION, exist_ok=True)

    print("\n--- precedence, key by key, with the file that won named in the record")
    # hover_s: in all four. climb_mps: layer 1 only. tilt_max_deg: nowhere.
    # max_flight_s: layers 1 and 2. course_corridor_m: layers 2 and 3.
    prof = tmp_yaml("prof.yaml", "law: hover\nhover_s: 30\nmax_flight_s: 60\n"
                                 "course_corridor_m: 2.5\nfence_xy: 8\n")
    att = attempt("prec", "hover_s: 7\ncourse_corridor_m: 4.0\n")
    a, err = parse(["--drone", DRONE, "--profile", prof, "--run-config", att, "--hover-s", "9"])
    chk(a is not None, "the four-layer command parses", err.strip().splitlines()[-1:] or "")
    if a is not None:
        p = a.config_provenance
        for dest, value, source in (
                ("hover_s", 9.0, "cli"),
                ("course_corridor_m", 4.0, _label(att)),
                ("max_flight_s", 60, _label(prof)),
                ("climb_mps", 0.2, "yaml:defaults"),
                ("hover_throttle", 0.215, f"yaml:drones.{DRONE}"),     # 0.215: what Gollum 0185 flew (the shorter gear), the yaml's since 2026-09-24; 0.236 (the noodles') before
                ("tilt_max_deg", 8.0, "default")):
            chk(getattr(a, dest) == value and p.get(dest) == source,
                f"{dest} = {value!r} from {source}",
                f"got {getattr(a, dest)!r} from {p.get(dest)!r}")

    print("\n--- a count and a knot from different layers: the higher layer flies, the record says so")
    cprof = tmp_yaml("course_prof.yaml", "law: course\ngate_map: true\ngate_source: camera\ncourse_gates: 23\n"
                                        "hover_alt: 1.35\nmax_flight_s: 600\nmax_session_s: 780\n"
                                        "pos_kp: 1.2\npos_kd: 2.0\npos_ki: 0.15\ncourse_kx_xy: 1.2\n"
                                        "course_kv_xy: 2.0\ncourse_ki_xy: 0.15\n")
    catt = attempt("knot", "course_stop_after_gate: gate_1\n")
    a, err = parse(["--drone", DRONE, "--profile", cprof, "--run-config", catt])
    chk(a is not None and a.course_stop_after_gate == "gate_1" and a.course_gates == 0,
        "attempt knot gate_1 outranks the profile's course_gates 23: stop gate_1",
        err.strip().splitlines()[-1:] if a is None else (a.course_stop_after_gate, a.course_gates))
    chk(a is not None and "outranks course_gates 23" in a.config_provenance["course_gates"]
        and "course_prof.yaml" in a.config_provenance["course_gates"],
        "  ... and the record names the count it beat and its file", None if a is None else a.config_provenance["course_gates"])
    a, err = parse(["--drone", DRONE, "--profile", cprof, "--run-config", catt, "--course-gates", "4"])
    chk(a is not None and a.course_stop_after_gate == "gate_3" and "outranking the knot gate_1" in a.config_provenance["course_stop_after_gate"],
        "a typed --course-gates 4 outranks the attempt's knot: stop gate_3, recorded",
        err.strip().splitlines()[-1:] if a is None else (a.course_stop_after_gate, a.config_provenance["course_stop_after_gate"]))
    catt = attempt("both", "course_gates: 6\ncourse_stop_after_gate: gate_1\n")
    a, err = parse(["--drone", DRONE, "--profile", cprof, "--run-config", catt])
    chk(a is None and "same layer" in err and err.count("both.yaml") == 2,
        "course_gates 6 AND course_stop_after_gate gate_1 in one attempt: refused, the file named twice",
        err.strip().splitlines()[-1:] if a is None else "accepted")
    catt = attempt("short", "course_gates: 2\n")
    a, err = parse(["--drone", DRONE, "--profile", cprof, "--run-config", catt])
    chk(a is not None and a.course_stop_after_gate == "gate_1" and a.max_flight_s == 600.0,
        "course_gates: 2 in the attempt: stop gate_1, the profile's 600 s kept (above 40 + 15 x 2)",
        err.strip().splitlines()[-1:] if a is None else (a.course_stop_after_gate, a.max_flight_s))
    catt = attempt("knot_only", "course_gates: 0\ncourse_stop_after_gate: gate_0\n")
    a, err = parse(["--drone", DRONE, "--profile", cprof, "--run-config", catt])
    chk(a is not None and a.course_stop_after_gate == "gate_0" and a.course_gates == 0,
        "course_gates: 0 with a knot in the attempt: the knot flies",
        err.strip().splitlines()[-1:] if a is None else (a.course_stop_after_gate, a.course_gates))

    print("\n--- an attempt may override a BOUND, and the record says which file did")
    att = attempt("bounds", "fence_xy: 25\nv_cap: 6.0\ncourse_corridor_m: 9.0\n")
    a, err = parse(["--drone", DRONE, "--profile", prof, "--run-config", att])
    ok = a is not None and (a.fence_xy, a.v_cap, a.course_corridor_m) == (25, 6.0, 9.0)
    chk(ok, "fence_xy 8 -> 25, v_cap 3 -> 6, corridor 2.5 -> 9 from the attempt",
        "refused" if a is None else (a.fence_xy, a.v_cap, a.course_corridor_m))
    if a is not None:
        chk(all(a.config_provenance[d] == _label(att) for d in ("fence_xy", "v_cap", "course_corridor_m")),
            "  ... all three name the attempt file",
            {d: a.config_provenance[d] for d in ("fence_xy", "v_cap", "course_corridor_m")})

    print("\n--- fly / dry_run: refused at every layer, naming the file")
    auto = tmp_yaml("autonomy_fly.yaml", "defaults:\n  fc_mode: angle\n  dry_run: true\n")
    a, err = parse(["--config", auto, "--drone", DRONE])
    chk(a is None and "dry_run" in err and os.path.basename(auto) in err,
        "layer 1 (autonomy.yaml): dry_run refused", err.strip().splitlines()[-1:] or "accepted")
    bad = tmp_yaml("prof_fly.yaml", "law: hover\nfly: true\n")
    a, err = parse(["--drone", DRONE, "--profile", bad])
    chk(a is None and "'fly'" in err and os.path.basename(bad) in err,
        "layer 2 (profile): fly refused", err.strip().splitlines()[-1:] or "accepted")
    bad = attempt("flyit", "dry_run: false\n")
    a, err = parse(["--drone", DRONE, "--profile", prof, "--run-config", bad])
    chk(a is None and "dry_run" in err and "flyit.yaml" in err,
        "layer 3 (attempt): dry_run refused even when it says false",
        err.strip().splitlines()[-1:] or "accepted")

    print("\n--- an unknown key, a bad choice and a switch given a number")
    bad = tmp_yaml("prof_typo.yaml", "law: hover\nhover_altitude: 1.35\n")
    a, err = parse(["--drone", DRONE, "--profile", bad])
    chk(a is None and "hover_altitude" in err and os.path.basename(bad) in err,
        "unknown setting refused, naming the key and the file",
        err.strip().splitlines()[-1:] or "accepted")
    bad = tmp_yaml("prof_choice.yaml", "law: hoverr\n")
    a, err = parse(["--drone", DRONE, "--profile", bad])
    chk(a is None and "'hoverr'" in err and "is not one of" in err,
        "a value outside the option's choices refused",
        err.strip().splitlines()[-1:] or "accepted")
    bad = tmp_yaml("prof_switch.yaml", "law: hover\ngate_latch_partial: 1\n")
    a, err = parse(["--drone", DRONE, "--profile", bad])
    chk(a is None and "is a switch" in err,
        "a switch given 1 instead of true refused (1 is truthy and would have flown)",
        err.strip().splitlines()[-1:] or "accepted")
    # the same typo in autonomy.yaml was accepted until 2026-09-20
    auto = tmp_yaml("autonomy_choice.yaml", "defaults:\n  law: hoverr\n")
    a, err = parse(["--config", auto, "--drone", DRONE])
    chk(a is None and "'hoverr'" in err, "layer 1 gets the same choices check",
        err.strip().splitlines()[-1:] or "accepted")

    print("\n--- poll_hz from a yaml is the DICT the poller wants, not the string")
    pf = tmp_yaml("prof_poll.yaml", 'law: hover\npoll_hz: "imu=200,attitude=50,rc=5"\n')
    a, err = parse(["--drone", DRONE, "--profile", pf])
    chk(a is not None and a.poll_hz == {"imu": 200.0, "attitude": 50.0, "rc": 5.0},
        "poll_hz parsed through the option's own type",
        None if a is None else repr(a.poll_hz))
    bad = tmp_yaml("prof_poll_bad.yaml", 'law: hover\npoll_hz: "imu=200,nonsense=1"\n')
    a, err = parse(["--drone", DRONE, "--profile", bad])
    chk(a is None and "nonsense" in err, "a bad poll_hz is refused at load, not at the poller",
        err.strip().splitlines()[-1:] or "accepted")

    print("\n--- a file that is not there says what it looked for")
    a, err = parse(["--drone", DRONE, "--profile", "coarse"])
    chk(a is None and "coarse.yaml" in err and "no profile" in err,
        "a misspelt profile names both paths it tried",
        err.strip().splitlines()[-1:] or "accepted")
    a, err = parse(["--drone", DRONE, "--run-config", "attempts/2026-01-01_am/nope"])
    chk(a is None and "no run config" in err, "a missing attempt is refused",
        err.strip().splitlines()[-1:] or "accepted")

    print("\n--- an attempt names ITSELF in the provenance, session and all")
    att = attempt("label", "hover_s: 3\n")
    _, _, label = run_layer(att, build_parser())
    want = "runs/attempts/%s/label.yaml" % os.path.basename(SESSION)
    chk(label == want, "the label is the repo-relative path", f"{label!r} (want {want!r})")

    print("\n--- THE REGRESSION: the profile resolves to the run gate_hover.sh built (plus SINCE)")
    # the same measured list test_run_profiles.py holds, read without running it (the course's:
    # this repository carries no other profile, 2026-09-24)
    tree = ast.parse(open(os.path.join(HERE, "test_run_profiles.py"), encoding="utf-8").read())
    SHELL = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SHELL")
    # ... and its SINCE overlay: the flags a profile has deliberately moved to since
    # the capture (see that file). Appended, so argparse's last-wins does the override.
    SINCE = next((ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SINCE"), {})
    # ... and DROPPED: the dests a profile no longer carries (course_stop_after_gate since
    # 2026-09-21: course_gates 23 is the stop, and a knot next to it is refused), taken OUT
    # of the shell's list here, flag and value, as the yaml took them out
    DROPPED = next((ast.literal_eval(n.value) for n in tree.body
                    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "DROPPED"), {})

    def without(flags, dests):
        opts = {"--" + d.replace("_", "-") for d in dests}
        out, skip = [], False
        for t in flags:
            if skip:
                skip = False
                continue
            if t in opts:
                skip = True
                continue
            out.append(t)
        return out

    SKIP = {"config_provenance", "params_snapshot", "profile", "run_config", "print_config",
            "profile_used", "run_config_used", "run_params", "params_provenance", "drone"}
    for name in sorted(SHELL):
        by_flags, e1 = parse(without(SHELL[name], DROPPED.get(name, [])) + SINCE.get(name, []) + ["--drone", DRONE])
        by_prof, e2 = parse(["--profile", name, "--drone", DRONE])
        if by_flags is None or by_prof is None:
            # level has never parsed: --fence-up 1.5 is not above --hover-alt 2.
            # Both sides must fail, and for the same reason.
            chk(by_flags is None and by_prof is None and e1.split("error:")[-1] == e2.split("error:")[-1],
                f"{name}: profile and flag list are refused identically",
                (e1.strip().splitlines()[-1:] or ["accepted"])[0])
            continue
        differ = {k: (getattr(by_flags, k), getattr(by_prof, k))
                  for k in vars(by_flags) if k not in SKIP and
                  repr(getattr(by_flags, k)) != repr(getattr(by_prof, k, "<absent>"))}
        chk(not differ, f"{name}: --profile {name} == the shell's flag list, every setting",
            "; ".join(f"{k}: flags {x!r} -> profile {y!r}" for k, (x, y) in differ.items()))

    print("\n--- ... and the course profile plus an attempt is the --gates 6 command")
    att = attempt("gates6", "course_gates: 6\n")
    a, err = parse(["--profile", "course_0185", "--run-config", att, "--drone", DRONE])   # 0185's: course is se3 since 2026-11-11
    # the timers: the profile's 600 / 1500 (600 on 2026-09-21; the session 1500 s since 2026-09-24, what
    # Gollum 0185 flew, 780 before) stay, being above the 130 / 310 that 40 + 15 x 6 (+ 180) would
    # derive; until 2026-09-21 the yaml's 120 / 300 were raised to those
    ok = a is not None and (a.course_stop_after_gate, a.max_flight_s, a.max_session_s) == \
        ("gate_5", 600.0, 1500.0)
    chk(ok, "course + course_gates 6 -> gate_5, 600 s, 1500 s (the profile's, above 130 / 310)",
        "refused" if a is None else (a.course_stop_after_gate, a.max_flight_s, a.max_session_s))
    if a is not None:
        chk(a.config_provenance["course_gates"] == _label(att),
            "  ... and course_gates names the attempt file", a.config_provenance["course_gates"])
        chk(a.run_params == {"DET_V2_BUDGET_MS": 30, "DET_V2_PIPELINE": True,
                             "LOC_MAX_RANGE_M": 18, "ESKF15_LEVEL_FC_SIGMA_DEG": 10},
            "  ... and the profile's params: reaches the process", a.run_params)
        snap = a.params_snapshot
        chk(snap.get("LOC_MAX_RANGE_M") == {"value": 18.0, "source": "runs/course_0185.yaml"}
            and snap.get("ESKF15_LEVEL_FC_SIGMA_DEG") == {"value": 10.0, "source": "runs/course_0185.yaml"},
            "  ... and the snapshot meta.json gets says LOC_MAX_RANGE_M 18.0 and ESKF15_LEVEL_FC_SIGMA_DEG 10.0, "
            "both from runs/course_0185.yaml",
            (snap.get("LOC_MAX_RANGE_M"), snap.get("ESKF15_LEVEL_FC_SIGMA_DEG")))
        chk(len(snap) >= 160 and snap.get("ESKF15_SIGMA_A") == {"value": 0.0624, "source": "flight_client/params.yaml"},
            "  ... and the snapshot holds EVERY parameter (>= 160: params.yaml has 160 keys here, afecd4d had 165), the untouched ones from the file",
            (len(snap), snap.get("ESKF15_SIGMA_A")))
        rows = ss.StartSequence._worker_params(type("S", (), {"a": a})())
        chk(["LOC_MAX_RANGE_M", 18.0, "runs/course_0185.yaml"] in rows
            and ["ESKF15_LEVEL_FC_SIGMA_DEG", 10.0, "runs/course_0185.yaml"] in rows
            and ["DET_CALIB_FRAME_W", 960.0, "derived: --gate-tap-width"] in rows
            and ["ESKF15_NATIVE", True, "derived: --native both"] in rows,
            "  ... and the detector worker's cfg carries them (18.0, 10.0, the 960 px tap, --native both), "
            "each with its source", [r for r in rows if r[0] in ("LOC_MAX_RANGE_M", "DET_CALIB_FRAME_W", "ESKF15_NATIVE")])
finally:
    shutil.rmtree(SESSION, ignore_errors=True)
    shutil.rmtree(TMP, ignore_errors=True)

print("\n--- a simulator's profile flies only with --fake (aigp.registry.SIM_PROFILE_NAMES)")
a, err = parse(["--profile", "gazebo"])
chk(a is None and "flies only in a simulator" in err and "--fake" in err,
    "--profile gazebo without --fake is refused: it is the simulator's pinhole, not a drone's lens",
    err.strip().splitlines()[-1:] or "accepted")
# accepted with --fake: resolved in an interpreter of its own (--print-config), because the profile's DET_CALIB override is refused here once a parse above has made
# camera_model read the key (the late override, the last section of this file)
import json                                                            # noqa: E402
import subprocess as _sp                                               # noqa: E402
r = _sp.run([sys.executable, os.path.join(HERE, "start_sequence.py"), "--fake", "--drone", "gollum", "--profile", "gazebo",
             "--print-config"], capture_output=True, text=True, stdin=_sp.DEVNULL)
try:
    cfg = json.loads(r.stdout)
except ValueError:
    cfg = {}
got = (cfg.get("profile"), cfg.get("args", {}).get("law"), cfg.get("args", {}).get("camera_fps"))
chk(r.returncode == 0 and got == ("runs/gazebo.yaml", "course", 30),
    "--profile gazebo --fake resolves (runs/gazebo.yaml, the course law, 30 fps)",
    got if r.returncode == 0 else r.stderr.strip().splitlines()[-1:])

print("\n=== 4. the course law's gains: options since 2026-09-21, bounded at parse time ===")
# COURSE above carries --course-tilt-max-deg 10 and the one position-gain set a course run must
# state (1.2 / 2.0 / 0.15, both laws); the rest of the law resolves to the board's defaults.
ns, err = parse(COURSE)
chk(ns is not None and (ns.course_kx_xy, ns.course_kv_xy, ns.course_att_slew_dps, ns.course_ki_xy, ns.course_ki_z)
    == (1.2, 2.0, 25.0, 0.15, 0.25),
    "a course run that names only its position gains gets them (kx 1.2 kv 2.0 ki 0.15) and the defaults slew 25 "
    "(what Gollum 0185 flew, the default since 2026-09-24; 15 through 0192, 30 for a day on 2026-09-21), ki_z 0.25", err or
    str((ns.course_kx_xy, ns.course_kv_xy, ns.course_att_slew_dps, ns.course_ki_xy, ns.course_ki_z)))
chk(ns is not None and ns.config_provenance.get("course_att_slew_dps") == "default"
    and ns.config_provenance.get("course_tilt_max_deg") == "cli",
    "and its provenance says which was typed and which was not",
    ns and str({k: ns.config_provenance.get(k) for k in ("course_att_slew_dps", "course_tilt_max_deg")}))
FLOWN = ["--course-kx-xy", "1.2", "--course-kv-xy", "2.0", "--course-att-slew-dps", "15"]
ns, err = parse(COURSE + FLOWN)
chk(ns is not None and (ns.course_kx_xy, ns.course_kv_xy, ns.course_att_slew_dps) == (1.2, 2.0, 15.0),
    "the law 0160 flew is still one command line away: kx 1.2 kv 2.0 slew 15 at tilt 10", err)
ns, err = parse(COURSE + ["--course-kx-xy", "4", "--pos-kp", "4", "--course-att-slew-dps", "15"])
chk(ns is None and "--course-kx-xy 4" in err and "--course-att-slew-dps 15" in err,
    "kx 4 behind a 15 deg/s slew is refused, naming both (4 of 6 simulated runs left the course)", err.strip()[-160:])
ns, err = parse(COURSE + ["--course-kx-xy", "3", "--pos-kp", "3", "--course-att-slew-dps", "15"])
chk(ns is not None, "kx 3 behind a 15 deg/s slew is NOT refused: the rule is kx > 3 with slew < 25", err.strip()[-160:])
ns, err = parse(COURSE + ["--course-kx-xy", "4", "--pos-kp", "4", "--course-att-slew-dps", "30"])
chk(ns is not None, "kx 4 at slew 30 is inside the bounds (0.5 .. 4.0)", err.strip()[-160:])
ns, err = parse(COURSE + ["--course-ex-max", "0.5"])
chk(ns is None and "--course-ex-max 0.5" in err and "0.75" in err,
    "--course-ex-max 0.5 is refused: under 0.75 the frozen integral locks a thrust-map error in", err.strip()[-160:])
ns, err = parse(COURSE + ["--course-tilt-max-deg", "25"])
chk(ns is None and "--course-tilt-max-deg 25" in err, "a 25 deg tilt limit is refused (5 .. 20)", err.strip()[-160:])
ns, err = parse(["--law", "hover", "--course-kx-xy", "9"])
chk(ns is not None, "the bounds belong to --law course: a hover run is not refused for a course gain it never uses",
    err.strip()[-160:])

# One position-gain set per course run, and the far-gate ceiling (owner's rules, 2026-09-21).
# 0177-0180 took off on the argparse hover gains 0.6 / 0.9 / 0.05 under a course law holding
# other numbers; runs/course.yaml carried LOC_MAX_RANGE_M 80 on every flight to 0180.
print("\n--- a course run: one position-gain set, said out loud; LOC_MAX_RANGE_M never above 18")
BARE = [t for t in COURSE if t not in ("--pos-kp", "--pos-kd", "--pos-ki", "--course-kx-xy", "--course-kv-xy",
                                       "--course-ki-xy", "1.2", "2.0", "0.15")]
ns, err = parse(BARE)
chk(ns is not None and (ns.pos_kp, ns.pos_kd, ns.pos_ki) == (ns.course_kx_xy, ns.course_kv_xy, ns.course_ki_xy)
    == (4.0, 2.5, 0.15),
    "a course run on the argparse gains flies 4.0 / 2.5 / 0.15 in both laws (what Gollum 0185 flew on 2026-09-22, the "
    "defaults since 2026-09-24; 1.2 / 2.0 / 0.15 from 2026-09-21 pm through 0192; until then hover 0.6 / course 2.5, "
    "what 0177-0180's takeoff flew, and refused)",
    err.strip()[-220:] or (ns.pos_kp, ns.pos_kd, ns.pos_ki, ns.course_kx_xy, ns.course_kv_xy, ns.course_ki_xy))
ns, err = parse(COURSE + ["--course-kx-xy", "3"])
chk(ns is None and "--pos-kp 1.2" in err and "--course-kx-xy 3" in err and "(cli)" in err,
    "a typed --course-kx-xy 3 over pos_kp 1.2 is refused with both numbers and both sources", err.strip()[-220:])
ns, err = parse(COURSE + ["--pos-kd", "0.9"])
chk(ns is None and "--pos-kd 0.9" in err and "--course-kv-xy 2" in err,
    "the damping pair is held to it as well: pos_kd 0.9 against course_kv_xy 2.0 refused", err.strip()[-220:])
ns, err = parse(["--drone", "gollum", "--profile", "course_0185"])     # 0185's profile (course is se3 since 2026-11-11, simulator only)
chk(ns is not None and (ns.pos_kp, ns.pos_kd, ns.pos_ki) == (ns.course_kx_xy, ns.course_kv_xy, ns.course_ki_xy)
    == (4.0, 2.5, 0.15), "runs/course_0185.yaml itself passes: 4.0 / 2.5 / 0.15 in both laws (0185's, 2026-09-24; 1.2 / 2.0 before)",
    err.strip()[-220:] or (ns and (ns.pos_kp, ns.pos_kd, ns.pos_ki, ns.course_kx_xy, ns.course_kv_xy, ns.course_ki_xy)))
import params                                                        # noqa: E402
chk(ns is not None and ns.params_snapshot["LOC_MAX_RANGE_M"] == {"value": 18.0, "source": "runs/course_0185.yaml"},
    "runs/course_0185.yaml sets LOC_MAX_RANGE_M 18 (it was 80 on every flight to 0180)",
    None if ns is None else ns.params_snapshot["LOC_MAX_RANGE_M"])
print("\n--- the default profile: se3 in RATE with V3 (owner, 2026-11-11), its simulator-only guard lifted (owner, 2026-11-20)")
# each in an interpreter of its own (--print-config): runs/course.yaml's params DET_CAMERA_TILT_DEG 25
# (2026-11-22) is refused here once a parse above has made camera_model read the key (the late override, the last section)
def _cfg(*extra):
    r = _sp.run([sys.executable, os.path.join(HERE, "start_sequence.py"), "--drone", "gollum", "--profile", "course", *extra,
                 "--print-config"], capture_output=True, text=True, stdin=_sp.DEVNULL, cwd=REPO)
    try:
        return r, json.loads(r.stdout).get("args", {})
    except ValueError:
        return r, {}


r, cfa = _cfg()
chk(r.returncode == 0 and cfa.get("course_law") == "se3",
    "runs/course.yaml (se3) resolves on the drone (the guard is gone)", r.stderr.strip()[-160:] or "accepted")
r, cfa = _cfg("--course-lost", "hold")
chk(r.returncode != 0 and "it is not wired for --course-law se3" in r.stderr,
    "... with --course-lost hold it is refused: the hold resumes the pq1 path follower", r.stderr.strip()[-160:] or "accepted")
r, cfa = _cfg("--fake", "--fake-camera-real")
got = tuple(cfa.get(k) for k in ("law", "course_law", "fc_mode", "gate_detector", "gate_upright", "hover_alt"))
chk(r.returncode == 0 and got == ("course", "se3", "acro", "learned", "level", 1.39),
    "... and in the simulator it is the course on se3, in acro (RATE), the main net (+ GSC), upright level, hovering at the table's 1.39 m",
    got if r.returncode == 0 else r.stderr.strip()[-220:])
with tempfile.TemporaryDirectory() as _td:
    for _name, _text, _want, _what in (
            ("far.yaml", "law: hover\nparams:\n  LOC_MAX_RANGE_M: 20\n", ("LOC_MAX_RANGE_M 20", "far.yaml"),
             "LOC_MAX_RANGE_M 20 via params: is refused and the file is named (20 was the code's own default "
             "until 2026-09-21 pm; 18 since, the ceiling)"),
            ("ok18.yaml", "law: hover\nparams:\n  LOC_MAX_RANGE_M: 18\n", (),
             "LOC_MAX_RANGE_M 18 via params: is accepted"),
            ("old.yaml", "law: hover\nenv:\n  LOC_MAX_RANGE_M: 18\n", ("old.yaml", "`env:` is no longer read: use params:"),
             "an env: block is refused naming the file and saying to use params:"),
            ("typo.yaml", "law: hover\nparams:\n  LOC_MAX_RANG_M: 18\n",
             ("typo.yaml", "unknown parameter 'LOC_MAX_RANG_M'", "did you mean LOC_MAX_RANGE_M"),
             "an unknown param name is refused naming the file, with the near miss"),
            ("type.yaml", "law: hover\nparams:\n  DET_V2_PIPELINE: sometimes\n",
             ("type.yaml", "'sometimes' is not a switch"),
             "a value of the wrong type is refused at the override, naming the file")):
        _p = os.path.join(_td, _name)
        with open(_p, "w") as _fh:
            _fh.write(_text)
        ns, err = parse(["--profile", _p])
        chk((ns is not None) if not _want else (ns is None and all(w in err for w in _want)),
            _what, err.strip()[-240:])

print("\n=== what belongs to a drone stays the drone's under the course profile (2026-12-07) ===")
import yaml                                                          # noqa: E402


def _cfg_drone(entry, drop=()):
    """_cfg on an autonomy.yaml whose drone entry is Gollum's with `entry` over it and `drop` taken out."""
    with open(os.path.join(HERE, "autonomy.yaml"), encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    doc["drones"]["gollum"] = {k: v for k, v in {**doc["drones"]["gollum"], **entry}.items() if k not in drop}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "autonomy.yaml")
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(doc, fh)
        return _cfg("--config", path)


HOVER = ("hover_throttle", "hover_v_ref", "hover_v_exp", "pid_profile", "hover_throttle_is_guess")
r, cfa = _cfg_drone(dict(hover_throttle=0.31, hover_v_ref=22.5, pid_profile=0))
got = [cfa.get(k) for k in HOVER]
chk(got == [0.31, 22.5, 1.0, 0, False], "a drone's hover_throttle, hover_v_ref and pid_profile survive runs/course.yaml, the hover as measured",
    got if r.returncode == 0 else r.stderr.strip()[-200:])
r, cfa = _cfg_drone({}, drop=("hover_throttle", "hover_v_ref", "hover_v_exp"))
got = [cfa.get(k) for k in HOVER]
chk(got[1:3] == [23.2, 1.0] and got[4] is True, "a drone nobody measured: the defaults' hover is a guess (PREFLIGHT refuses it) and still follows the battery",
    got if r.returncode == 0 else r.stderr.strip()[-200:])
r, cfa = _cfg("--hover-throttle", "0.25")
chk(cfa.get("hover_throttle_is_guess") is False, "a typed --hover-throttle counts as measured", r.stderr.strip()[-200:])

print("\n=== --pad-max-reproj-px: the simulator's pad bar (diagnostics/2026-11-12_camera_tilt) ===")
# Gazebo's whole gate 1 solves at 1.9-2.2 px, over the classical 1.0 px pad bar, so a camera tilted up 10-20 deg (the gate
# wholly in the picture) never got a start pose in the simulator. Raising the bar is the simulator's alone.
FAKE_HOVER = ["--law", "hover", "--fake", "--gate-source", "fake", "--native", "off", "--native-cuda", "allow"]
ns, err = parse(COURSE + ["--pad-max-reproj-px", "2.5"])
chk(ns is None and "--pad-max-reproj-px 2.5" in err and "--fake" in err,
    "--pad-max-reproj-px 2.5 on a real camera is refused, naming the option and the simulator", err.strip()[-200:])
ns, err = parse(COURSE + ["--pad-max-reproj-px", "0"])
chk(ns is None and "--pad-max-reproj-px 0" in err, "--pad-max-reproj-px 0 is refused", err.strip()[-200:])
ns, err = parse(COURSE + ["--pad-max-reproj-px", "0.8"])
chk(ns is not None and ns.pad_max_reproj_px == 0.8, "a tighter bar (0.8 px) is accepted on a real camera", err.strip()[-200:])
ns, err = parse(FAKE_HOVER + ["--pad-max-reproj-px", "2.5"])
chk(ns is not None and ns.pad_max_reproj_px == 2.5, "--pad-max-reproj-px 2.5 is accepted with --fake", err.strip()[-200:])
ns0, err0 = parse(FAKE_HOVER)
chk(ns0 is not None and ns0.pad_max_reproj_px is None, "not given: None (the estimator's own 1.0 applies)", err0.strip()[-200:])
try:
    from seqlib import native_fusion                                  # needs _eskf15_native (a built tree)
except ImportError as e:
    print(f"SKIP native_fusion.config: {e}")
else:
    chk(native_fusion.config(ns).get("pad_max_reproj_px") == 2.5,
        "  ... the estimator node's host config carries it (est.host.pad_max_reproj_px)", native_fusion.config(ns))
    chk("pad_max_reproj_px" not in native_fusion.config(ns0),
        "  ... and without it the host config has no such key: a bundle made without the option is unchanged")
    far, err = parse(COURSE + ["--pad-max-range-m", "16"])
    chk(far is not None and native_fusion.config(far)["pad_max_range_m"] == 16.0 and native_fusion.config(ns0)["pad_max_range_m"] == 12.0,
        "--pad-max-range-m 16 reaches the host config; 12 when nothing sets it", err.strip()[-200:])
ns, err = parse(COURSE + ["--pad-max-range-m", "0"])
chk(ns is None and "--pad-max-range-m" in err, "--pad-max-range-m 0 is refused", err.strip()[-200:])

print("\n=== accel_scale is the gain that undoes the fit's scale (2026-12-07) ===")
sys.path.insert(0, os.path.join(REPO, "tools"))
import accel_calibrate                                               # noqa: E402
import calibrate_drone                                               # noqa: E402
SCALE, OFF, G1 = (1.02, 0.995, 1.001), (3.0, -5.0, 8.0), accel_calibrate.ACC_1G
sides = {f"{ax}{w}": {"acc_mean_counts": [OFF[j] + (s * G1 * SCALE[i] if j == i else 0.0) for j in range(3)]}
         for i, ax in enumerate("xyz") for w, s in (("up", 1.0), ("down", -1.0))}
fit = accel_calibrate.fit(sides)
gain = calibrate_drone.accel_gain(fit["scale"])
chk(all(abs(gain[i] * (sides[f"{ax}up"]["acc_mean_counts"][i] - fit["offset_counts"][i]) - G1) < 0.01 for i, ax in enumerate("xyz")),
    "what ./cal writes times what an axis measures at 1 g is 1 g", gain)

print("\n=== a late override: a module that already read the key makes a different value an error ===")
# last in the file on purpose: importing eskf15 freezes every ESKF15_* key it reads, and the
# parses above set ESKF15_NATIVE from --native each time -- the last of them to the default,
# `both` (0185's, 2026-09-24), which the Python-only laptop cannot import; one more parse says
# what the laptop has, as a fake flight does
parse(["--law", "hover", "--native", "off", "--native-cuda", "allow"])
import eskf15                                                        # noqa: E402
_now = params.get("ESKF15_LEVEL_FC_SIGMA_DEG", live=True)
try:
    params.override({"ESKF15_LEVEL_FC_SIGMA_DEG": _now + 7.0}, "test: too late")
    _msg = None
except params.ParamError as e:
    _msg = str(e)
chk(_msg is not None and "eskf15" in _msg and "ESKF15_LEVEL_FC_SIGMA_DEG" in _msg and "too late" in _msg,
    f"overriding ESKF15_LEVEL_FC_SIGMA_DEG to {_now + 7.0:g} after eskf15 read it as {_now:g} raises, naming the module "
    "and the key (the import-order bug is an error now, not a silent no-op)",
    _msg or "NO ERROR")
chk(eskf15.LEVEL_FC_SIGMA_DEG == _now and params.get("ESKF15_LEVEL_FC_SIGMA_DEG", live=True) == _now,
    f"  ... and nothing moved: eskf15 still holds {_now:g}", (eskf15.LEVEL_FC_SIGMA_DEG, params.get("ESKF15_LEVEL_FC_SIGMA_DEG", live=True)))
try:
    params.override({"ESKF15_LEVEL_FC_SIGMA_DEG": _now}, "test: same value")
    _msg = None
except params.ParamError as e:
    _msg = str(e)
chk(_msg is None, "  ... the SAME value again is accepted (parse_args runs many times in one test process)", _msg)

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    sys.exit(1)
print("all checks passed")
