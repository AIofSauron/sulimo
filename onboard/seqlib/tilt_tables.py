"""The se3 course table that goes with the camera's planned tilt (tools/traj/make_tilt_tables.py writes what this reads).

se3 flies the table's heading (psi, psi_d, psi_dd), and that heading is planned for one camera tilt: the next gate stays in the
picture only if the camera is where the plan thought it was. The run file names the tilt it is planned for
(`camera_tilt_planned_deg`) and this picks the table; the pad then measures the real tilt and refuses the takeoff when it is
further than `--pad-tilt-tol-deg` from the plan (start_sequence.py, native/eskf/fusion_host.cpp). No live tilt estimate flies.

THE HEADING (2026-12-06, Neel: the two headings "easily flagged"): `course_se3_heading` (--course-se3-heading) picks which heading the
chosen table flies, by file, never at run time:
  table      (default) the table's own heading: since 2026-11-22 yaw_se3.py --objective find, planned for what the detector can find
             (on approach the camera points well off the direction of travel: 67-89 deg at 3 m in the lap60 sim runs);
  face_gate  its FACE-GATE TWIN: the same positions and timing, the heading facing the gate being flown through (yaw_se3.py --objective
             face, the course law's heading that flew 0185), made by make_tilt_tables.py --heading face_gate and listed in the
             manifest's paced entries with `heading: face_gate` and `twin_of` (the table), hashed like every table.
with_heading() swaps the table for its twin; the course's sha256 checks (seqlib/course.py) and the preflight's check 10 then judge the
twin like any table.
"""
import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(REPO, "courses", "pq1", "traj_loop21_yaw_tilts.json")
REGEN = "python3 tools/traj/make_tilt_tables.py"


class TiltTableError(ValueError):
    pass


HEADINGS = ("table", "face_gate")         # course_se3_heading's values; `table` is the default (the table as named or picked)


def load(path=None):
    path = path or MANIFEST
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise TiltTableError(f"the tilt tables' manifest {path} is unreadable ({e}); `{REGEN}` writes it")


def available(man=None):
    """{tilt deg: absolute path} of the tables the manifest lists that exist on disk"""
    man = man or load()
    out = {}
    for k, v in man["tables"].items():
        p = os.path.join(REPO, os.path.dirname(man["pattern"]), v["file"])
        if os.path.isfile(p):
            out[float(k)] = p
    return out


def table_for_tilt(tilt_deg, man=None):
    """the table planned for this camera tilt, or TiltTableError saying which tilts there are"""
    have = available(man)
    for t, p in have.items():
        if abs(t - float(tilt_deg)) < 1e-9:
            return p
    raise TiltTableError(f"no heading table for a planned camera tilt of {tilt_deg:g} deg (tables exist for "
                         f"{', '.join(f'{t:g}' for t in sorted(have)) or 'none'}; `{REGEN}` makes them)")


def tilt_of_table(path, man=None):
    """the tilt a table is planned for (by file, through the manifest's tables and aliases), or None if it is not one of them"""
    man = man or load()
    real = os.path.realpath(os.path.join(REPO, os.path.expanduser(path)))      # relative: the repository's
    for k, v in man["tables"].items():
        if real == os.path.realpath(os.path.join(REPO, os.path.dirname(man["pattern"]), v["file"])):
            return float(k)
    for rel, t in (man.get("aliases") or {}).items():
        if real == os.path.realpath(os.path.join(REPO, rel)):
            return float(t)
    return None


def resolve(planned_deg, table, man=None):
    """(planned tilt, table path) for a run's `camera_tilt_planned_deg` and `course_se3_table`.
    No tilt: (None, table) untouched. A tilt and no table: the matching table. Both: they must agree, else TiltTableError."""
    if planned_deg is None:
        return None, table
    planned = float(planned_deg)
    want = table_for_tilt(planned, man)
    if not table:
        return planned, want
    have = tilt_of_table(table, man)
    if have is None:
        raise TiltTableError(f"the run names a planned camera tilt of {planned:g} deg and the table {table}, which is not one "
                             f"of the tilt tables (courses/pq1/traj_loop21_yaw_tilts.json): its tilt cannot be checked; "
                             f"drop course_se3_table to get {os.path.relpath(want, REPO).replace(os.sep, '/')}")
    if abs(have - planned) > 1e-9:
        raise TiltTableError(f"the run names a planned camera tilt of {planned:g} deg and the table {table}, which is planned for "
                             f"{have:g} deg: use {os.path.relpath(want, REPO).replace(os.sep, '/')} or drop one of the two")
    return planned, table


def heading_of(table, man=None):
    """`face_gate` when the table is a face-gate twin of the manifest (its paced entry says so), else `table`"""
    man = man or load()
    e = (man.get("paced") or {}).get(os.path.basename(os.path.expanduser(str(table))))
    return "face_gate" if e and e.get("heading") == "face_gate" else "table"


def with_heading(table, heading, man=None):
    """The table that flies `heading` (course_se3_heading) for the table a run names or its tilt picks: `table` -> the table itself;
    `face_gate` -> its face-gate twin from the manifest (a named twin stays itself). TiltTableError naming the command that makes the
    twin when there is none."""
    heading = heading or "table"
    if heading not in HEADINGS:
        raise TiltTableError(f"course_se3_heading {heading!r}: one of {', '.join(HEADINGS)}")
    if heading == "table" or not table:
        return table
    man = man or load()
    if heading_of(table, man) == "face_gate":
        return table
    base = os.path.basename(os.path.expanduser(str(table)))
    for f, e in (man.get("paced") or {}).items():
        if e.get("heading") == "face_gate" and e.get("twin_of") == base:
            twin = os.path.join(REPO, os.path.dirname(man["pattern"]), f)
            return os.path.relpath(twin, REPO).replace(os.sep, "/") if not os.path.isabs(str(table)) else twin
    raise TiltTableError(f"course_se3_heading face_gate: the table {table} has no face-gate twin in its manifest; make it with the "
                         f"table's own options and --heading face_gate (`{REGEN} ... --heading face_gate`, e.g. for the day-one table "
                         f"`{REGEN} --drag 0.243 0.243 0.0 --tilts 0:0:5 --paced lap60 --gen-args \"--v-max 4.5\" --heading face_gate`)")


def nearest(measured_deg, man=None):
    """(tilt, repo-relative path) of the table to fly for a measured tilt: the nearest step, clamped to the tables there are"""
    man = man or load()
    have = available(man)
    if not have:
        raise TiltTableError("no tilt tables on disk")
    t = min(sorted(have), key=lambda x: abs(x - measured_deg))
    return t, os.path.relpath(have[t], REPO).replace(os.sep, "/")


def table_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# map_fusion.pad_pitch searches +-PAD_PITCH_SPAN_DEG about the file's tilt (the tilt the detectors are told): a frame whose correction
# is further off has no root and is dropped, so with the camera further off than that the frames that pass sit at the span's edge and
# their median is not the camera's tilt. A median within PAD_PITCH_EDGE_DEG of the span names no table (audit 2026-12-05: 0185, camera
# +1.3, told +25, read 25 - 14.86 = +10.14, "FLY THE 10 DEG TABLE"). native/eskf/fusion_host.hpp holds the same two numbers.
PAD_PITCH_SPAN_DEG = 15.0
PAD_PITCH_EDGE_DEG = 1.0


def at_edge(delta_deg):
    """True when the pad's median correction is at the edge of what it can measure (the reading is not the camera's tilt)"""
    return abs(delta_deg) >= PAD_PITCH_SPAN_DEG - PAD_PITCH_EDGE_DEG


def edge_note(measured_deg, delta_deg, file_deg):
    """the refusal's line when at_edge(delta_deg): the reading is not a measurement, and what to do"""
    return (f"BUT {measured_deg:+.1f} IS NOT THE CAMERA'S TILT: THE PAD MEASURES ONLY WITHIN +-{PAD_PITCH_SPAN_DEG:g} DEG OF THE "
            f"{file_deg:+.1f} THE DETECTORS ARE TOLD (`DET_CAMERA_TILT_DEG`) AND THIS READING ({delta_deg:+.2f}) IS AT THAT EDGE: THE "
            f"CAMERA IS FURTHER OFF. SET THE RUN FILE'S TILT TO THE MOUNT AS BUILT (`camera_tilt_planned_deg` AND "
            f"`DET_CAMERA_TILT_DEG`) AND MEASURE AGAIN")


def refusal(measured_deg, planned_deg, tol_deg, man=None, delta_deg=None):
    """the pad check's reason text when |measured - planned| > tol, else None. Names both tilts and the table to use (the
    path in backticks: the console banner upper-cases everything else), or says no table is planned within tol of the measured
    tilt, or (`delta_deg`, the pad's median correction, at the edge of its span) that no table can be named."""
    if abs(measured_deg - planned_deg) <= tol_deg:
        return None
    if delta_deg is not None and at_edge(delta_deg):
        use = " -- NO TABLE CAN BE NAMED: SEE BELOW"
    else:
        try:
            t, rel = nearest(measured_deg, man)
            if abs(t - measured_deg) > tol_deg:      # past the last table (clamped): none is planned for this camera
                have = sorted(available(man))
                use = (f" -- NO TABLE IS PLANNED WITHIN +-{tol_deg:g} DEG OF {measured_deg:+.1f} (THE TABLES ARE {have[0]:g} TO "
                       f"{have[-1]:g} DEG): FIX THE MOUNT")
            else:
                use = f" -- FLY THE {t:g} DEG TABLE `{rel}` (`camera_tilt_planned_deg: {t:g}` IN THE RUN FILE)"
        except TiltTableError:
            use = ""
    return (f"TILT {measured_deg:+.1f} DEG MEASURED ON THE PAD, THE RUN IS PLANNED FOR {planned_deg:+.1f} "
            f"(LIMIT +-{tol_deg:g}): THE HEADING TABLE DOES NOT FIT THIS CAMERA" + use)
