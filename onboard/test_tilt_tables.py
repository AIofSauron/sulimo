#!/usr/bin/env python3
"""The se3 heading tables per camera tilt: which table a planned tilt picks, the startup refusals, and the pad's tilt check.

    python3 onboard/test_tilt_tables.py        (an interpreter with numpy and PyYAML that can import start_sequence)

Covers onboard/seqlib/tilt_tables.py (the manifest tools/traj/make_tilt_tables.py writes), --camera-tilt-planned-deg in
seqlib/args.py and the Python pad check in start_sequence.py. The C++ FusionHost's twin is onboard/test_seq_native.py
(`pad_tilt_planned*`); the fake flights of both are onboard/test_start_sequence.py (`pad_tilt_planned*`).
"""
import contextlib
import copy
import csv
import io
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]

import params                                                        # noqa: E402
import start_sequence as ss                                          # noqa: E402
from seqlib import tilt_tables as tt                                 # noqa: E402
from seqlib.args import build_parser                                 # noqa: E402

fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


TMP = tempfile.TemporaryDirectory()


def parse(argv, mount=None):
    """The resolved arguments, or None and the refusal. `mount`: a run file that tells the detectors this mount tilt."""
    err = io.StringIO()
    params._reset_for_tests()
    if mount is not None:
        path = os.path.join(TMP.name, "mount.yaml")
        with open(path, "w") as f:
            f.write(f"params:\n  DET_CAMERA_TILT_DEG: {mount}\n")
        argv = list(argv) + ["--run-config", path]
    try:
        with contextlib.redirect_stderr(err):
            return ss.parse_args(list(argv) + ["--drone", "gollum"], ap=build_parser()), ""
    except SystemExit:
        return None, err.getvalue()


def rel(p):
    return os.path.relpath(p, REPO).replace(os.sep, "/")


print("=== the manifest and the tables ===")
man = tt.load()
have = tt.available(man)
chk(sorted(have) == [float(t) for t in range(0, 50, 5)], "a table for every tilt 0 to 45 deg in 5s, on disk", sorted(have))
chk(all(tt.table_sha256(p) == man["tables"][f"{t:g}"]["sha256"] for t, p in have.items()),
    "every table is the one the manifest hashed (regenerated or edited alone: `python3 tools/traj/make_tilt_tables.py`)")


def cols(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        head = next(r)
        return head, [[float(x) for x in row] for row in r]


h0, r0 = cols(have[0.0])
h20, r20 = cols(have[20.0])
pos = [i for i, k in enumerate(h0) if not k.startswith("psi")]
psi = h0.index("psi")
chk(h0 == h20 and len(r0) == len(r20) and all(a[i] == b[i] for a, b in zip(r0, r20) for i in pos),
    "the 0 and 20 deg tables fly the same positions, speeds, accelerations and timing; only psi, psi_d, psi_dd differ")
chk(max(abs(a[psi] - b[psi]) for a, b in zip(r0, r20)) > 0.5, "... and their headings do differ")
chk(tt.tilt_of_table(os.path.join(REPO, "courses/pq1/traj_loop21_yaw.csv"), man) == 15.0,
    "the table the simulator has flown since 2026-10-27 (traj_loop21_yaw.csv) is the 15 deg plan")
# the paced variants (make_tilt_tables.py --paced): each an alias of its tilt, hashed, the same course at its own pace
for name, ent in (man.get("paced") or {}).items():
    p = os.path.join(REPO, os.path.dirname(man["pattern"]), name)
    chk(os.path.isfile(p) and tt.table_sha256(p) == ent["sha256"], f"paced {name}: on disk, the file the manifest hashed")
    chk(tt.tilt_of_table(p, man) == float(ent["tilt_deg"]) and tt.resolve(ent["tilt_deg"], p, man)[1] == p,
        f"paced {name}: paired with {ent['tilt_deg']} deg (an alias), the startup accepts the pair")
    hp, rp = cols(p)
    gen_args = (ent.get("trajectory") or {}).get("gen_traj_args") or []
    full_att = "--allow-inverted" in gen_args
    if full_att:
        h_att = h0 + ["qw", "qx", "qy", "qz", "wx", "wy", "wz", "c_ref"]
        chk(hp == h_att and rp[-1][0] > 0.0 and rp[-1][1] > 100.0,
            f"paced {name}: full-SO(3) 28-column Split-S table (arc length {rp[-1][1]:.1f} m, duration {rp[-1][0]:.1f} s)")
    else:
        fast_twin = ent.get("twin_of") in {e["file"] for e in man["tables"].values()}      # a per-tilt table's face-gate twin: its timing
        chk(hp == h0 and abs(rp[-1][1] - r0[-1][1]) < 0.5 and (rp[-1][0] == r0[-1][0] if fast_twin else rp[-1][0] > r0[-1][0]),
            f"paced {name}: the same course (arc length {rp[-1][1]:.1f} m against {r0[-1][1]:.1f}), flown "
            f"{'at the same pace' if fast_twin else 'slower'} ({rp[-1][0]:.1f} s against {r0[-1][0]:.1f})")
chk("traj_loop21_yaw_tilt00_lap60.csv" in (man.get("paced") or {}), "day one's first autonomous run's table (tilt 0, ~1 min a lap) is a paced entry")

print("\n=== selection and the startup refusals (tilt_tables.resolve) ===")
chk(tt.resolve(None, "x.csv") == (None, "x.csv"), "no planned tilt: the table is left as the run named it")
chk(tt.resolve(10, None, man) == (10.0, have[10.0]), "tilt 10, no table: the 10 deg table")
chk(tt.resolve(10, have[10.0], man) == (10.0, have[10.0]), "tilt 10 and the 10 deg table: agree")
for bad, why in ((7, "a tilt between steps"), (50, "past the last table"), (-5, "below the first")):
    try:
        tt.resolve(bad, None, man)
        chk(False, f"tilt {bad} ({why}) is refused")
    except tt.TiltTableError as e:
        chk("no heading table for a planned camera tilt" in str(e) and "tables exist for 0, 5, 10" in str(e),
            f"tilt {bad} ({why}) is refused, naming the tilts that have tables", str(e)[:120])
try:
    tt.resolve(10, have[15.0], man)
    chk(False, "tilt 10 with the 15 deg table is refused")
except tt.TiltTableError as e:
    chk("planned for 15 deg" in str(e) and rel(have[10.0]) in str(e), "tilt 10 with the 15 deg table: refused, naming the table that fits", str(e)[:200])
try:
    tt.resolve(15, os.path.join(REPO, "courses/pq1/traj_not_in_the_manifest.csv"), man)
    chk(False, "a planned tilt with a table the manifest does not know is refused")
except tt.TiltTableError as e:
    chk("not one of the tilt tables" in str(e), "a planned tilt with a table the manifest does not know: refused (it cannot be checked)")
gone = copy.deepcopy(man)
gone["tables"]["10"]["file"] = "traj_does_not_exist.csv"
try:
    tt.resolve(10, None, gone)
    chk(False, "a tilt whose table file is missing is refused")
except tt.TiltTableError as e:
    chk("no heading table" in str(e) and "10" not in str(e).split("exist for")[-1].split(";")[0].replace("0, 5, 10", ""),
        "a tilt whose table file is missing from disk: refused", str(e)[:160])

print("\n=== through the command line (args.py) ===")
P15 = rel(have[15.0])
a, err = parse(["--profile", "course", "--course-se3-table", P15, "--camera-tilt-planned-deg", "15"], mount=15)
chk(a is not None and a.camera_tilt_planned_deg == 15.0 and a.pad_tilt_tol_deg == 4.0 and rel(a.course_se3_table) == P15,
    "tilt 15 with its table: accepted; the tolerance is the profile's 4.0 and recorded as an argument", err.strip()[-200:])
a, err = parse(["--profile", "course", "--course-se3-table", P15, "--camera-tilt-planned-deg", "10"])
chk(a is None and "--camera-tilt-planned-deg" in err and "planned for 15 deg" in err,
    "tilt 10 with the 15 deg table: refused at startup", err.strip()[-200:])
a, err = parse(["--profile", "course", "--camera-tilt-planned-deg", "7"])
chk(a is None and "no heading table for a planned camera tilt of 7" in err, "tilt 7: refused at startup (no such table)", err.strip()[-200:])
a, err = parse(["--profile", "course", "--course-se3-table", "", "--camera-tilt-planned-deg", "10"], mount=10)
chk(a is not None and rel(a.course_se3_table) == rel(have[10.0])
    and "camera_tilt_planned_deg 10" in a.config_provenance.get("course_se3_table", ""),
    "tilt 10 and no table: the 10 deg table, its provenance says it was derived from the tilt", err.strip()[-200:] if a is None else a.config_provenance.get("course_se3_table"))
a, err = parse(["--profile", "course", "--course-se3-table", P15, "--camera-tilt-planned-deg", "15", "--pad-tilt-tol-deg", "0"])
chk(a is None and "--pad-tilt-tol-deg" in err, "a tolerance of 0 is refused", err.strip()[-120:])
a, err = parse(["--profile", "course_0185"])
chk(a is not None and a.camera_tilt_planned_deg is None, "the pq1 profile (course_0185) names no tilt: no table is picked, no tilt check is made", err.strip()[-120:])

print("\n=== the default profile names its tilt (runs/course.yaml, 2026-11-21) ===")
a, err = parse(["--profile", "course"])
chk(a is not None and a.camera_tilt_planned_deg == 25.0 and rel(a.course_se3_table) == rel(have[25.0]) and a.pad_tilt_tol_deg == 4.0,
    "runs/course.yaml: planned tilt 25 and the 25 deg table, tolerance 4.0", err.strip()[-200:])
a, err = parse(["--profile", "course", "--camera-tilt-planned-deg", "5"])
chk(a is None and "planned for 25 deg" in err, "... a typed tilt of 5 over the file's 25 table is refused (the table disagrees)", err.strip()[-160:])
a, err = parse(["--profile", "course", "--camera-tilt-planned-deg", "5", "--course-se3-table", rel(have[5.0])], mount=5)
chk(a is not None and a.camera_tilt_planned_deg == 5.0, "... with the 5 deg table typed too: accepted", err.strip()[-160:])

print("\n=== the planned tilt against the one the detectors are told (DET_CAMERA_TILT_DEG) ===")
T0 = ["--profile", "course", "--course-se3-table", rel(have[0.0]), "--camera-tilt-planned-deg", "0"]
a, err = parse(T0)
chk(a is None and "DET_CAMERA_TILT_DEG 25 (" in err and "runs/course.yaml" in err and "camera_tilt_planned_deg 0 (" in err,
    "planned 0 typed over the profile's mount of 25: refused, naming both values and where each came from", err.strip()[-300:])
for mount, ok in ((0, True), (1.3, True), (4, True), (-4.5, False), (25, False)):
    a, err = parse(T0, mount=mount)
    chk((a is not None) == ok and (ok or "DET_CAMERA_TILT_DEG" in err), f"planned 0, the detectors told {mount}: {'accepted' if ok else 'refused'}",
        err.strip()[-160:])
a, err = parse(T0 + ["--pad-tilt-tol-deg", "1"], mount=1.3)
chk(a is None and "DET_CAMERA_TILT_DEG 1.3" in err, "... the tolerance is the pad's: 1.3 is refused at 1", err.strip()[-160:])

print("\n=== the flop check's mount follows the planned tilt (2026-11-22: a camera really 25 up was refused as flopped) ===")
a, err = parse(["--profile", "course"])
chk(a is not None and a.pad_pitch_mount_deg == 25.0
    and "camera_tilt_planned_deg 25" in a.config_provenance.get("pad_pitch_mount_deg", ""),
    "runs/course.yaml (planned 25, no mount named): the flop check is measured about 25, provenance says derived",
    err.strip()[-200:] if a is None else a.pad_pitch_mount_deg)
if a is not None:
    def pad_ok(tilt):    # start_sequence.py's and FusionHost's two pad refusals, with this run's values
        return abs(tilt - a.pad_pitch_mount_deg) <= a.pad_pitch_max_deg and tt.refusal(tilt, a.camera_tilt_planned_deg,
                                                                                         a.pad_tilt_tol_deg, man) is None
    chk(pad_ok(25.0) and pad_ok(21.1) and pad_ok(28.9), "... a camera measured 21.1-28.9 deg up takes off")
    chk(not pad_ok(20.0) and not pad_ok(30.0) and not pad_ok(0.0), "... 20, 30 or 0 deg (a flopped or unchanged mount) is refused")
a, err = parse(["--profile", "course", "--pad-pitch-mount-deg", "20"])
chk(a is not None and a.pad_pitch_mount_deg == 20.0, "a typed mount wins over the planned tilt", err.strip()[-160:])
a, err = parse(["--profile", "course_0185"])
chk(a is not None and a.pad_pitch_mount_deg == 0.0, "no planned tilt (course_0185): the mount stays 0, the check as flown", err.strip()[-160:])

print("\n=== the heading: course_se3_heading table | face_gate (tilt_tables.with_heading, 2026-12-06) ===")
LAP60 = "courses/pq1/traj_loop21_yaw_tilt00_lap60.csv"
FACE = "courses/pq1/traj_loop21_yaw_tilt00_lap60_face.csv"
ent = (man.get("paced") or {}).get(os.path.basename(FACE), {})
chk(ent.get("heading") == "face_gate" and ent.get("twin_of") == os.path.basename(LAP60) and float(ent.get("tilt_deg", -1)) == 0.0
    and tt.table_sha256(os.path.join(REPO, FACE)) == ent.get("sha256") and "--heading face_gate" in ent.get("made_with", ""),
    "day one's table has its face-gate twin in the manifest: heading face_gate, twin_of the lap60 table, tilt 0, hashed, made_with")
hl, rl = cols(os.path.join(REPO, LAP60))
hf, rf = cols(os.path.join(REPO, FACE))
pos = [i for i, k in enumerate(hl) if not k.startswith("psi")]
chk(hl == hf and len(rl) == len(rf) and all(x[i] == y[i] for x, y in zip(rl, rf) for i in pos),
    "the twin flies the table's positions, speeds, accelerations and timing; only psi, psi_d, psi_dd differ")
chk(tt.heading_of(LAP60, man) == "table" and tt.heading_of(FACE, man) == "face_gate", "heading_of: the table is `table`, the twin `face_gate`")
chk(tt.with_heading(LAP60, "table", man) == LAP60 and tt.with_heading(LAP60, None, man) == LAP60, "table (the default): the table itself")
chk(tt.with_heading(LAP60, "face_gate", man) == FACE and tt.with_heading(FACE, "face_gate", man) == FACE,
    "face_gate: the table's twin (a named twin stays itself)")
chk(os.path.normpath(tt.with_heading(os.path.join(REPO, LAP60), "face_gate", man)) == os.path.normpath(os.path.join(REPO, FACE)),
    "... an absolute table, an absolute twin")
# every table of the manifest has its twin since 2026-12-07, so the one without is the manifest less day one's
no_twin = dict(man, paced={k: e for k, e in man["paced"].items() if k != os.path.basename(FACE)})
for bad, m, want in (((LAP60, "face_gate"), no_twin, "has no face-gate twin"), ((LAP60, "nose_first"), man, "one of table, face_gate")):
    try:
        tt.with_heading(*bad, m)
        chk(False, f"with_heading{bad} is refused")
    except tt.TiltTableError as e:
        chk(want in str(e) and ("--heading face_gate" in str(e) or bad[1] != "face_gate"), f"with_heading{bad}: refused ({want})", str(e)[:160])

import math                                                          # noqa: E402
import map_fusion                                                    # noqa: E402


def heading_off_gate(rows, head):
    """|heading - bearing to the gate flown through| (deg) 1 s before each crossing, where the gate is over 1 m away in plan"""
    ix = {k: head.index(k) for k in ("pn", "pe", "pd", "psi")}
    P = [(r[ix["pn"]], r[ix["pe"]], r[ix["pd"]]) for r in rows]
    out = []
    for g in map_fusion.load_map():
        c, ax = [float(x) for x in g["p"]], [float(x) for x in g["axis"]]
        sd = [sum((p[k] - c[k]) * ax[k] for k in range(3)) for p in P]
        for i in range(len(P) - 1):
            if (sd[i] > 0) == (sd[i + 1] > 0) or math.dist(P[i], c) > 1.2:
                continue
            j = max(0, i - 100)                    # the table is 10 ms a row: 1 s before the crossing
            dn, de = c[0] - P[j][0], c[1] - P[j][1]
            if math.hypot(dn, de) < 1.0:
                continue
            e = rows[j][ix["psi"]] - math.atan2(de, dn)
            out.append(abs(math.degrees(math.atan2(math.sin(e), math.cos(e)))))
    return sorted(out)


off_f, off_l = heading_off_gate(rf, hf), heading_off_gate(rl, hl)
med_f, med_l = off_f[len(off_f) // 2], off_l[len(off_l) // 2]
chk(len(off_f) >= 20 and med_f < 10.0 and off_f[int(0.9 * len(off_f))] < 25.0,
    f"face_gate faces the gate it flies through 1 s out: median {med_f:.1f} deg, p90 {off_f[int(0.9 * len(off_f))]:.1f} ({len(off_f)} crossings)")
chk(med_l > med_f + 10.0, f"... the table's own heading does not (median {med_l:.1f} deg): two different headings")
a, err = parse(["--profile", "course", "--camera-tilt-planned-deg", "0", "--course-se3-table", LAP60, "--course-se3-heading", "face_gate"],
               mount=0)
chk(a is not None and rel(a.course_se3_table) == FACE and a.course_se3_heading == "face_gate"
    and "course_se3_heading face_gate" in a.config_provenance.get("course_se3_table", ""),
    "startup: tilt 0, the lap60 table, face_gate -> the twin flies, its provenance says so",
    err.strip()[-200:] if a is None else a.config_provenance.get("course_se3_table"))
a, err = parse(["--profile", "course", "--camera-tilt-planned-deg", "0", "--course-se3-table", LAP60], mount=0)
chk(a is not None and rel(a.course_se3_table) == LAP60 and a.course_se3_heading == "table", "startup: no heading named -> table, the table itself",
    err.strip()[-200:])
a, err = parse(["--profile", "course", "--course-se3-heading", "face_gate"])
chk(a is not None and rel(a.course_se3_table) == rel(have[25.0])[:-len(".csv")] + "_face.csv", "startup: face_gate on the profile's 25 deg table -> its twin",
    err.strip()[-200:])
a, err = parse(["--profile", "course_0185", "--course-se3-heading", "face_gate"])
chk(a is None and "--course-se3-heading" in err, "startup: face_gate without se3 (course_0185, the course law) is refused", err.strip()[-160:])

print("\n=== the pad's tilt check (tilt_tables.refusal, as start_sequence.py and the FusionHost word it) ===")
chk(tt.refusal(2.5, 0.0, 2.5, man) is None and tt.refusal(-2.5, 0.0, 2.5, man) is None, "exactly 2.5 deg off is accepted")
chk(tt.refusal(-2.2, 0.0, 2.5, man) is None, "Gollum's file tilt (-2.2) against a plan of 0 is accepted")
w = tt.refusal(3.47, 0.0, 2.5, man)
chk(w is not None and "+3.5 DEG MEASURED" in w and "PLANNED FOR +0.0" in w and "FLY THE 5 DEG TABLE `courses/pq1/traj_loop21_yaw_tilt05.csv`" in w,
    "Gollum's pad read on 2026-09-22 (+3.47) against a plan of 0: refused, naming both tilts and the 5 deg table", w)
w = tt.refusal(12.6, 5.0, 2.5, man)
chk(w is not None and "FLY THE 15 DEG TABLE" in w, "12.6 measured: the nearest table is 15", w)
w = tt.refusal(47.4, 45.0, 2.5, man)
chk(w is None, "47.4 against a plan of 45: within 2.5, accepted")
w = tt.refusal(30.0, 45.0, 2.5, man)
chk(w is not None and "FLY THE 30 DEG TABLE" in w, "30 measured against 45: the 30 deg table", w)
w = tt.refusal(80.0, 45.0, 2.5, man)
chk(w is not None and "FLY THE" not in w and "NO TABLE IS PLANNED WITHIN +-2.5 DEG OF +80.0" in w and "0 TO 45 DEG" in w,
    "far past the last table: no table fits (the 45 deg one would be refused again), said so", w)

# audit 2026-12-05 finding 7: 0185 (camera +1.3 deg) with the detectors told +25 read -14.86 on the file's +25 -> +10.14 and the banner
# said FLY THE 10 DEG TABLE. Told 0, 10 or 15 the same replay reads +1.18 every time; told 20 it reads -14.20 -> +5.80: the pad's
# bisection searches +-15 deg about the told tilt, so a camera further off leaves only frames at the span's edge. Such a reading names
# no table and says why; the refusal itself is unchanged.
import inspect                                                       # noqa: E402
import math                                                          # noqa: E402
import map_fusion                                                    # noqa: E402
chk(abs(inspect.signature(map_fusion.pad_pitch).parameters["span"].default - math.radians(tt.PAD_PITCH_SPAN_DEG)) < 1e-12,
    "tilt_tables.PAD_PITCH_SPAN_DEG is map_fusion.pad_pitch's span")
hpp = open(os.path.join(REPO, "native", "eskf", "fusion_host.hpp"), encoding="utf-8").read()
chk(f"PAD_PITCH_SPAN_DEG = {tt.PAD_PITCH_SPAN_DEG}" in hpp and f"PAD_PITCH_EDGE_DEG = {tt.PAD_PITCH_EDGE_DEG}" in hpp,
    "the C++ FusionHost holds the same span and edge")
chk(not tt.at_edge(-13.82) and tt.at_edge(-14.20) and tt.at_edge(-14.86) and tt.at_edge(14.5) and not tt.at_edge(1.18),
    "0185's readings: told 15 (-13.82, a measurement) is not at the edge; told 20 (-14.20) and 25 (-14.86) are")
w = tt.refusal(10.14, 25.0, 2.5, man, delta_deg=-14.86)
chk(w is not None and "FLY THE" not in w and "NO TABLE CAN BE NAMED" in w and "+10.1 DEG MEASURED" in w, "told +25, read +10.14 at the edge: no table named", w)
n = tt.edge_note(10.14, -14.86, 25.0)
chk("+10.1 IS NOT THE CAMERA'S TILT" in n and "+-15 DEG OF THE +25.0" in n and "(-14.86)" in n and "`DET_CAMERA_TILT_DEG`" in n,
    "the edge line names the reading, the span, the told tilt and what to set", n)
w = tt.refusal(1.18, 15.0, 2.5, man, delta_deg=-13.82)
chk(w is not None and "FLY THE 0 DEG TABLE" in w, "told 15, read +1.18 (inside the span): the 0 deg table, as before", w)

print("\nFAILED: " + ", ".join(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
