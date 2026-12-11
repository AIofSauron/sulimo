#!/usr/bin/env python3
"""The se3 course table and its heading for every camera tilt, in one command (everything downstream of the plant file).

    python3 tools/traj/make_tilt_tables.py [--plant tools/ros2/plant/gollum_plant.yaml] [--drag DX DY DZ] [--tilts 0:45:5]
                                           [--gen-args "--tilt-deg 45"] [--kf-args ARGS] [--via-edit] [--yaw-args ARGS]
                                           [--jobs N] [--out courses/pq1]

    refit plant (tools/sysid/*, its numbers into the plant file)  ->  this:  keyframes -> gen_traj -> yaw_se3 per tilt

1. the plant file's rotor drag (drag_dx, drag_dy; z 0) is gen_traj's and yaw_se3's `--drag`, unless --drag says otherwise;
2. tools/traj/keyframes.py's keyframes with KF_ARGS (--kf-args), and native/control/traj/gen_traj (built here, g++) time
   them: the POSITION table;
3. tools/traj/yaw_se3.py plans the heading of that one table for each camera tilt (0 to 45 deg in 5s by default), in parallel,
   with YAW_ARGS (--yaw-args). Only psi, psi_d and psi_dd differ between the tables;
4. OUT/traj_loop21_yaw_tiltNN.csv for each tilt and OUT/traj_loop21_yaw_tilts.json, which onboard/seqlib/tilt_tables.py reads:
   the run file's `camera_tilt_planned_deg` picks its table there, and the pad check's refusal names the table to use. Each
   table's entry carries its predicted gaps (tools/traj/vis_gaps.py: the longest stretch of the course, to the last gate pass,
   with no gate the detector can find, by ml_gsc's rule and V3's, and how many stretches pass 0.25 s).

The course since 2026-11-22 (tools/traj/vis_gaps.py; docs/configuration/tuning.md, "The heading table's gaps"):
  - the run-in to 9t straight and level for its last 3.5 m (`--approach-m 9t=3.5`): the old one climbed 2.7 m in a hook in
    its last 4 m, under the gate, where no heading kept any gate in the picture for 1.9 s (camera 25 deg up);
  - the half loop's via knot 4 m past 9t (`--half-loop-m 4.0`, 2026-12-07; it was 3 m, N -19.98, to stay 1 m inside
    PQ1's drawn track boundary, N -20.3): the drone brakes, and so pitches the camera down onto 9b and 10, sooner. The final's wall is
    20 ft (6.10 m) behind the gate, so the apex clears it by 1.83 m after a 0.27 m prop radius. Opening the loop is worth 2.2 s
    a lap at lap60 and 1.7 s at lap45 -- not in the loop, which gets slower, but because a tight loop makes min-snap crawl at
    1.25 m/s and scale_to_limits sets ONE global time factor from the peak, so a spikier profile slows the whole course. The
    sweep's best half-metre is 3.5 -> 4.0 m (1.69 s a lap); 4.0 -> 4.5 m returns 0.31 s and halves the wall margin, so 4.0 it
    is. Coverage at tilt 0 is unchanged (0.13 s worst gap, 0 over 0.25 s); tilt 10 costs 0.33 s; tilt 20 improves;
  - the heading planned for what the detector can FIND (`yaw_se3.py --objective find`, ml_gsc's rule) instead of whole
    rings with wide margins: no gap a heading could close is left open.
  `--kf-args "" --via-edit --yaw-args "--objective view"` makes the 2026-11-21 course's tables again.

A PACED table (--paced NAME, 2026-12-05): the same course flown slower or faster, e.g. `--paced lap60 --tilts 0:0:5 --gen-args
"--v-max 4.5"` (gen_traj times the keyframes under a lower speed ceiling, so every speed is scaled down alike, and yaw_se3 plans
the heading for the slower table, since the pitch at speed moves where the camera points). It writes
OUT/traj_loop21_yaw_tiltNN_NAME.csv and adds each to the EXISTING manifest only: under `aliases` (so onboard/seqlib/tilt_tables.py
pairs it with its tilt, unchanged) and under `paced` (its sha256, how it was made, its coverage and gaps, which
tools/preflight_day_one.py checks). The per-tilt tables and their entries are not touched. A full regeneration keeps the manifest's
paced entries and extra aliases (their files are their own tables; remake one with its own `made_with` line if the course changes).

A COURSE (--course NAME, 2026-12-06; onboard/seqlib/course.py): the keyframes, the heading and the predicted gaps are planned on THAT
course's map and spline (courses/NAME/course.json: its map, its `nominal` knots, its keyframes_args), and the tables and their manifest
go where the course keeps them (its `tables`: courses/NAME/tilt_tables.json, tables courses/NAME/traj_NAME_yaw_tiltNN[_PACE].csv).
Every manifest records the map and the spline its tables were planned on (`trajectory.course`, sha256), which the run's course check
compares. pq1 (default): PQ1's survey and pq1_knots.json, courses/pq1/. tools/course/walked_course.py runs
`--course NAME --tilts 0:0:5 --paced lap60 --gen-args "--v-max 4.5"` for a walked course (its manifest is made by the first --paced).

A FACE-GATE TWIN (--heading face_gate, 2026-12-06; Neel: the two headings "easily flagged"): the same position table with the heading
that faces the gate being flown through (yaw_se3.py --objective face, the course law's heading that flew 0185) instead of the
planned look-ahead. With the same --tilts / --paced / --gen-args / --course as the table it twins, it writes
OUT/<that table's name>_face.csv and adds it to the existing manifest's `paced` entries (`heading: face_gate`, `twin_of`: the table,
its sha256, coverage and predicted gaps) and aliases, after checking that its positions are the twin's to the digit. A run file
flies it with `course_se3_heading: face_gate` (onboard/seqlib/tilt_tables.py with_heading); the day-one twin:
`--tilts 0:0:5 --paced lap60 --gen-args "--v-max 4.5" --heading face_gate`.

Today's committed tables were made with `--drag 0.243 0.243 0` (what gen_traj and yaw_se3 default to, Neel's fit) so that the
position table is the one the simulator flew on 2026-11-11; the plant file now says 0.255.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "onboard"))
from seqlib import course as course_mod                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GEN_SRC = ["minsnap", "flatness", "course_traj", "gen_traj"]
KF_ARGS = "--approach-m 9t=3.5 --half-loop-m 4.0"      # keyframes.py: the course's run-in to 9t and its half loop (2026-12-07)
YAW_ARGS = "--objective find"                           # yaw_se3.py: the heading for what the detector can find (2026-11-22)
FACE_ARGS = "--objective face"                          # --heading face_gate: yaw_se3.py faces the gate flown through (2026-12-06)
FACE_SUFFIX = "_face"                                   # a face-gate twin's file: its table's name + this
VIA_EDIT = ("kf -18.981597999999998 10.022564 -2.744 ", "kf -21.0 10.022564 -2.744 ")   # --via-edit: the 2026-11-21 course's


def plant_drag(path):
    got = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^(drag_d[xy]):\s*([-+0-9.eE]+)", line)
        if m:
            got[m.group(1)] = float(m.group(2))
    if set(got) != {"drag_dx", "drag_dy"}:
        sys.exit(f"make_tilt_tables: {path} has no drag_dx / drag_dy")
    return [got["drag_dx"], got["drag_dy"], 0.0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, **kw)


def build_gen_traj(work):
    exe = os.path.join(work, "gen_traj")
    run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-Inative", "-idirafter", "native/third_party/eigen3",
         *[f"native/control/traj/{s}.cpp" for s in GEN_SRC], "-o", exe])
    return exe


def check():
    """--check: what making a table needs, tried for real, in seconds (./walk-course DRONE prep)"""
    with tempfile.TemporaryDirectory(prefix="tilt_tables_") as work:
        build_gen_traj(work)
    run([sys.executable, "-c", "import sys; sys.path.insert(0, 'flight_client'); "
         "import numpy, params; params.override({'AIGP_DRONE': 'gollum'}, 'make_tilt_tables --check'); "
         "import camera_model, course_progress, map_fusion, yaw_plan"])
    print("make_tilt_tables: g++ builds gen_traj and the planner's Python imports: tables can be made here", flush=True)


def same_positions(a_csv, b_csv):
    """True when two se3 tables hold the same clock and positions (t, pn, pe, pd) row for row, as written (only the heading differs)"""
    def cols(p):
        with open(p, encoding="utf-8") as f:
            head = f.readline().strip().split(",")
            ix = [head.index(k) for k in ("t", "pn", "pe", "pd")]
            return [tuple(r.strip().split(",")[i] for i in ix) for r in f if r.strip()]
    return cols(a_csv) == cols(b_csv)


def one_tilt(args):
    tilt, base, out, drag, yaw_args, map_path = args
    cov = out + ".cov.json"
    gaps = out + ".gaps.json"
    r = subprocess.run([sys.executable, os.path.join(HERE, "yaw_se3.py"), base, out, "--tilt-deg", str(tilt),
                        "--drag", *[str(x) for x in drag], "--coverage-json", cov, "--map", map_path, *yaw_args],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"make_tilt_tables: yaw_se3 at {tilt} deg failed:\n{r.stderr}")
    log = r.stdout
    g = subprocess.run([sys.executable, os.path.join(HERE, "vis_gaps.py"), out, "--tilt-deg", str(tilt), "--drag",
                        *[str(x) for x in drag], "--json", gaps, "--quiet", "--map", map_path], cwd=ROOT, capture_output=True, text=True)
    if g.returncode:
        sys.exit(f"make_tilt_tables: vis_gaps at {tilt} deg failed:\n{g.stderr}")
    log += g.stdout
    c = json.load(open(cov))
    v = json.load(open(gaps))
    c["gaps"] = dict(last_pass_s=round(v["last_pass_s"], 2),
                     **{rule: dict(worst_s=round(v[rule]["worst_s"], 2), over_025_s=v[rule]["n_over"]) for rule in ("gsc", "v3")})
    os.remove(cov)
    os.remove(gaps)
    return tilt, c, log


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plant", default=os.path.join(ROOT, "tools", "ros2", "plant", "gollum_plant.yaml"))
    ap.add_argument("--drag", type=float, nargs=3, default=None, help="override the plant file's drag (gen_traj's --drag)")
    ap.add_argument("--tilts", default="0:45:5", help="first:last:step in deg")
    ap.add_argument("--gen-args", default="", help="more gen_traj options, e.g. '--tilt-deg 55' (the trajectory's own tilt limit)")
    ap.add_argument("--course", default=course_mod.DEFAULT, help="the course (courses/NAME/course.json): its map, spline, keyframes_args "
                    "and table folder (default pq1: PQ1's, courses/pq1)")
    ap.add_argument("--kf-args", default=None, help="keyframes.py's options (the course's shape; default the course's keyframes_args, "
                    f"PQ1's '{KF_ARGS}')")
    ap.add_argument("--via-edit", action="store_true", help="the 2026-11-21 course's via knot at N -21 (with --kf-args '')")
    ap.add_argument("--yaw-args", default=YAW_ARGS, help="yaw_se3.py's options ('--objective view': the tables until 2026-11-22)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", default=None, help="the folder the tables and the manifest go to (default the course's: courses/pq1 for pq1)")
    ap.add_argument("--paced", default=None, metavar="NAME", help="a paced variant: OUT/traj_loop21_yaw_tiltNN_NAME.csv, added to the "
                    "existing manifest's aliases and paced entries only (with --gen-args, e.g. '--v-max 4.5')")
    ap.add_argument("--heading", choices=("table", "face_gate"), default="table",
                    help="table (default): the heading --yaw-args plans; face_gate: the FACE-GATE TWIN of the table these options "
                         f"make (yaw_se3.py {FACE_ARGS}), OUT/<its name>{FACE_SUFFIX}.csv, added to the existing manifest's paced "
                         "entries (heading face_gate, twin_of) beside it")
    ap.add_argument("--kf-only-check", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--check", action="store_true", help="make no table: build gen_traj and import what the planner needs, then stop")
    a = ap.parse_args()
    if a.check:
        return check()
    face = a.heading == "face_gate"
    if face:
        if a.yaw_args != YAW_ARGS:
            sys.exit("make_tilt_tables: --heading face_gate plans the heading itself (yaw_se3.py " + FACE_ARGS + "); drop --yaw-args")
        a.yaw_args = FACE_ARGS
    if a.paced is not None and (not re.fullmatch(r"[a-z0-9]+", a.paced) or not a.gen_args.strip()):
        sys.exit("make_tilt_tables: --paced NAME is lower-case letters and digits, and needs --gen-args (the pace, e.g. '--v-max 4.5')")
    try:
        crs = course_mod.load(a.course)
        map_path, knots_path = course_mod.own_map(crs), course_mod.verify_file(crs, crs["knots"]["nominal"], "knots nominal")
    except course_mod.CourseError as e:
        sys.exit(f"make_tilt_tables: {e}")
    if a.kf_args is None:
        a.kf_args = crs.get("keyframes_args", "")
    pq1 = crs["name"] == course_mod.DEFAULT
    stem = "traj_loop21_yaw_tilt" if pq1 else f"traj_{crs['name']}_yaw_tilt"
    man_rel = crs["tables"]
    a.out = a.out or os.path.dirname(course_mod.repo_path(man_rel))
    mp = os.path.join(a.out, os.path.basename(man_rel))
    on_course = dict(name=crs["name"], map=course_mod.rel(map_path), map_sha256=sha256(map_path), knots=course_mod.rel(knots_path),
                     knots_sha256=sha256(knots_path))
    old = None
    if os.path.isfile(mp):
        with open(mp, encoding="utf-8") as f:
            old = json.load(f)
    if face and old is None:
        sys.exit(f"make_tilt_tables: --heading face_gate twins a table of the manifest {mp}, and there is none (make the tables first)")
    if a.paced is not None and old is None:
        if pq1:
            sys.exit(f"make_tilt_tables: --paced adds to the manifest {mp}, and there is none (make the per-tilt tables first)")
        old = dict(what=f"se3 course table of course {crs['name']}, heading planned per camera tilt (tools/traj/make_tilt_tables.py "
                        f"--course {crs['name']}); PROVISIONAL: the simulator's dynamics are extrapolated at speed",
                   step_deg=5, pattern=f"{os.path.dirname(man_rel)}/{stem}%02d.csv", aliases={}, tables={})
    lo, hi, step = (int(x) for x in a.tilts.split(":"))
    tilts = list(range(lo, hi + 1, step))
    drag = a.drag if a.drag is not None else plant_drag(a.plant)
    os.makedirs(a.out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="tilt_tables_")
    try:
        exe = build_gen_traj(work)
        kf0, kf = os.path.join(work, "kf.txt"), os.path.join(work, "kf_loop-21.0.txt")
        run([sys.executable, "tools/traj/keyframes.py", kf0, "--knots", knots_path, "--map", map_path, *a.kf_args.split()],
            stdout=subprocess.DEVNULL)
        text = open(kf0, encoding="utf-8").read()
        if a.via_edit:
            if text.count(VIA_EDIT[0]) != 2:
                sys.exit("make_tilt_tables: the keyframes no longer hold the 9t/9b via line loop_sweep.sh edits (expected 2)")
            text = text.replace(*VIA_EDIT)
        open(kf, "w", encoding="utf-8").write(text)
        base = os.path.join(work, "base.csv")
        gen = ["--drag", *drag] + a.gen_args.split()
        res = run([exe, kf, base, *gen], capture_output=True, text=True)
        print(res.stdout.strip().splitlines()[-2:], flush=True)
        suffix = (f"_{a.paced}" if a.paced is not None else "") + (FACE_SUFFIX if face else "")
        jobs = [(t, base, os.path.join(a.out, f"{stem}{t:02d}{suffix}.csv"), drag, a.yaw_args.split(), map_path) for t in tilts]
        files, covs = {}, {}
        with cf.ThreadPoolExecutor(a.jobs) as ex:
            for t, c, log in ex.map(one_tilt, jobs):
                covs[t] = c
                files[t] = os.path.basename([j for j in jobs if j[0] == t][0][2])
                print(f"--- tilt {t} deg\n{log.strip()}", flush=True)
        trajectory = dict(keyframes="tools/traj/keyframes.py" + (" " + a.kf_args if a.kf_args else "")
                          + (", 9t/9b via knot at N -21 (courses/pq1/kf_loop-21.0.txt)" if a.via_edit else ""),
                          gen_traj_args=["--drag", *[str(x) for x in drag], *a.gen_args.split()],
                          yaw_se3_args=a.yaw_args.split(),
                          plant=os.path.relpath(a.plant, ROOT).replace(os.sep, "/") if a.drag is None else None,
                          duration_s=covs[tilts[0]]["course_s"], length_m=covs[tilts[0]]["course_m"], course=on_course)
        if a.paced is not None or face:  # a paced variant or a face-gate twin: added to the existing manifest, nothing else changes
            manifest = old
            pdir = os.path.dirname(manifest["pattern"])
            for t in tilts:
                rel = f"{pdir}/{files[t]}"
                extra = {}
                if face:                 # the twin: its table must be the manifest's, and the positions the same to the digit
                    twin = files[t][:-len(FACE_SUFFIX + ".csv")] + ".csv"
                    known = {e["file"] for e in (manifest.get("tables") or {}).values()} | set(manifest.get("paced") or {})
                    if twin not in known:
                        sys.exit(f"make_tilt_tables: --heading face_gate made {files[t]}, but its table {twin} is not in {mp}: make "
                                 "the table first, with the same options")
                    if not same_positions(os.path.join(a.out, twin), os.path.join(a.out, files[t])):
                        sys.exit(f"make_tilt_tables: {files[t]}'s positions are not {twin}'s (the course, the keyframes or the pace "
                                 "differ from the table's): the twin would fly another path. Nothing was added")
                    extra = dict(heading="face_gate", twin_of=twin)
                manifest.setdefault("aliases", {})[rel] = t
                manifest.setdefault("paced", {})[files[t]] = dict(
                    tilt_deg=t, **extra, sha256=sha256(os.path.join(a.out, files[t])), trajectory=trajectory, coverage=covs[t],
                    made_with="python3 tools/traj/make_tilt_tables.py " + " ".join(
                        ([] if pq1 else [f"--course {crs['name']}"])
                        + ([f"--drag {' '.join(str(x) for x in drag)}"] if a.drag is not None else [])
                        + [f"--tilts {t}:{t}:{step}"]
                        + ([f"--paced {a.paced}", f"--gen-args \"{a.gen_args}\""] if a.paced is not None
                           else ([f"--gen-args \"{a.gen_args}\""] if a.gen_args else []))
                        + ([f"--kf-args \"{a.kf_args}\""] if a.kf_args != crs.get("keyframes_args", "") else [])
                        + (["--via-edit"] if a.via_edit else [])
                        + (["--heading face_gate"] if face else ([f"--yaw-args \"{a.yaw_args}\""] if a.yaw_args != YAW_ARGS else []))))
            with open(mp, "w", encoding="utf-8", newline="\n") as f:
                json.dump(manifest, f, indent=1)
                f.write("\n")
            print(f"wrote {len(tilts)} {'face-gate twin' if face else 'paced table'}(s) {', '.join(files[t] for t in tilts)} and added them to {mp}")
            return
        manifest = dict(
            what="se3 course table, heading planned per camera tilt (tools/traj/make_tilt_tables.py); PROVISIONAL: the simulator's "
                 "dynamics are extrapolated at speed and are refitted from real fast flights",
            trajectory=trajectory,
            step_deg=step, pattern=f"{os.path.dirname(man_rel)}/{stem}%02d.csv",
            aliases={"courses/pq1/traj_loop21_yaw.csv": 15} if pq1 else {},
            tables={str(t): dict(file=files[t], sha256=sha256(os.path.join(a.out, files[t])), coverage=covs[t]) for t in tilts})
        if old:                          # the paced variants and their aliases stay (each is its own table, hashed)
            for rel, t in (old.get("aliases") or {}).items():
                manifest["aliases"].setdefault(rel, t)
            if old.get("paced"):
                manifest["paced"] = old["paced"]
            if old.get("legacy"):        # older tables kept for the simulator, hashed (seqlib/course.py)
                manifest["legacy"] = old["legacy"]
        with open(mp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, indent=1)
            f.write("\n")
        print(f"wrote {len(tilts)} tables and {mp}")
        print("tilt  wholly in view: time, distance   centre in frame: time, distance   (next gate, 7 to 1.5 m)   "
              "predicted worst gap, gaps > 0.25 s: ml_gsc, V3")
        for t in tilts:
            c = covs[t]
            g = c["gaps"]
            print(f"{t:3d}   {100 * c['share_time']:5.1f} % {100 * c['share_dist']:5.1f} %    "
                  f"{100 * c['centre_share_time']:5.1f} % {100 * c['centre_share_dist']:5.1f} %       "
                  f"{g['gsc']['worst_s']:.2f} s {g['gsc']['over_025_s']:2d}   {g['v3']['worst_s']:.2f} s {g['v3']['over_025_s']:2d}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
