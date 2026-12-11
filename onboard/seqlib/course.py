"""ONE COURSE PER RUN: the run file names a course (`course: NAME`, `--course NAME`, default `pq1`) and everything that describes
where the gates are derives from it and is checked against it by sha256: the fusion's map (`gate_map_file`), the guidance's gates
and spline (`course_knots`), and the se3 table (`course_se3_table`, `camera_tilt_planned_deg`). Neel 2026-12-06: on day one the
course is rebuilt with small discrepancies, "which is why we're going to be using Slam to find the new course, and then we'll use
that as the map". Before this a run file could name a new map alone, and the estimator flew it while guidance and the se3 table flew
PQ1's (diagnostics/2026-12-06_newcourse_timing_readiness, step 7c).

A course is `courses/NAME/course.json` (tools/course/walked_course.py writes one from a walk's map; `courses/pq1/course.json` is PQ1,
whose files stay where they always were):

    name, based_on       the course and the course it was walked from (null for PQ1 itself)
    map                  {file, sha256}: the course map (flight_client/course_map_pq1.json's schema): guidance's gates and the default
                         fusion map
    fusion_maps          {name: {file, sha256}}: every map the fusion may use on this course (PQ1: survey and cam)
    knots                {name: {file, sha256}}: the splines (course_knots) on this course; `nominal` is the default
    tables               the tilt tables' manifest (tools/traj/make_tilt_tables.py), whose every table is hashed there and records the
                         map and knots it was planned on (`trajectory.course`)
    keyframes_args       keyframes.py's shaping options for this course (make_tilt_tables.py's default --kf-args)
    openings, stacks     the openings' labels in race order and the stacked pairs [top, bottom] (GSC's stack hypotheses are keyed on
                         the labels 9t / 9b: a stack must keep them)
    init_gate            the opening the drone is placed facing (the start pose)

What is refused (CourseError, with the fix): a file of the course whose content is not the sha256 the course recorded (edited or
regenerated alone); a fusion map, knots file or table that is not one of the course's; a table planned on another map or spline; a
map whose openings are not the course's. `check_bundle` makes the same judgement from a made bundle's own content (the launch).

stdlib only: the launch (aigp_launch_common.py) and the preflight import it.
"""
import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COURSES = os.path.join(REPO, "courses")
DEFAULT = "pq1"
FLIGHT_CLIENT = os.path.join(REPO, "flight_client")
# map_fusion.MAP_FILES: the fusion's map names (--gate-map-file survey | cam), relative to flight_client/
MAP_NAMES = {"survey": "course_map_pq1.json", "cam": "course_map_pq1_cam.json"}
# course_path.KNOTS: the spline names (--course-knots), relative to flight_client/
KNOT_NAMES = {"nominal": "pq1_knots.json", "straight": "pq1_knots_straight.json", "line50": "pq1_knots_line50.json",
              "line_gollum": "pq1_knots_line_gollum.json"}
TOL = 1e-6                      # m / unit: a bundle's numbers against the files they came from (json round trips are exact)


class CourseError(ValueError):
    pass


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rel(path):
    return os.path.relpath(path, REPO).replace(os.sep, "/")


def repo_path(p):
    """a course file's path (repo-relative in course.json) as an absolute path"""
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(REPO, p))


def def_path(name):
    return os.path.join(COURSES, str(name), "course.json")


def names():
    """the courses there are (courses/*/course.json)"""
    if not os.path.isdir(COURSES):
        return []
    return sorted(d for d in os.listdir(COURSES) if os.path.isfile(def_path(d)))


def load(name=None):
    """the course definition (a dict, with `path` and `sha256` of course.json added), or CourseError naming the courses there are"""
    name = str(name or DEFAULT)
    p = def_path(name)
    if not os.path.isfile(p):
        raise CourseError(f"course {name!r}: no {rel(p)} (courses: {', '.join(names()) or 'none'}; tools/course/walked_course.py "
                          "makes one from a walk)")
    try:
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError) as e:
        raise CourseError(f"course {name!r}: {rel(p)} unreadable ({e})")
    if c.get("name") != name:
        raise CourseError(f"course {name!r}: {rel(p)} says its name is {c.get('name')!r}")
    for k in ("map", "fusion_maps", "knots", "tables", "openings", "init_gate"):
        if k not in c:
            raise CourseError(f"course {name!r}: {rel(p)} has no {k!r}")
    c["path"], c["sha256"] = p, sha256(p)
    return c


def verify_file(c, entry, what):
    """the absolute path of a course file ({file, sha256}) whose content is what the course recorded, else CourseError"""
    p = repo_path(entry["file"])
    if not os.path.isfile(p):
        raise CourseError(f"course {c['name']}: its {what} {entry['file']} is missing (on the board: ./sync-drone.sh DRONE push)")
    h = sha256(p)
    if h != entry["sha256"]:
        raise CourseError(f"course {c['name']}: its {what} {entry['file']} is not the file the course recorded (sha256 {h[:12]}, "
                          f"recorded {entry['sha256'][:12]}): edited or regenerated alone. Make the course again "
                          "(tools/course/walked_course.py) or restore the file")
    return p


def openings(map_path):
    """lap 0 of a course map: [(label, centre, axis)] in race order (map_fusion.load_map's)"""
    with open(map_path, encoding="utf-8") as f:
        m = json.load(f)
    return [(str(g["lap_gate"]), [float(x) for x in g["opening_centre_ned"]], [float(x) for x in g["through_axis_ned"]])
            for g in m["gates"] if g["lap"] == 0]


def check_openings(c, map_path):
    got = [o[0] for o in openings(map_path)]
    if got != [str(x) for x in c["openings"]]:
        raise CourseError(f"{rel(map_path)}: openings {got}, course {c['name']} has {c['openings']} (in race order)")


def fusion_map_path(value):
    """a --gate-map-file value as a path, as map_fusion.map_path resolves it: a name, else relative to flight_client/"""
    v = str(value)
    if v in MAP_NAMES:
        return os.path.join(FLIGHT_CLIENT, MAP_NAMES[v])
    return os.path.normpath(v if os.path.isabs(v) else os.path.join(FLIGHT_CLIENT, v))


def knots_path(value):
    """a --course-knots value as a path, as course_path.race_path resolves it: a name, else the path as given"""
    v = str(value)
    if v in KNOT_NAMES:
        return os.path.join(FLIGHT_CLIENT, KNOT_NAMES[v])
    return os.path.abspath(v)


def own_map(c):
    return verify_file(c, c["map"], "map")


def resolve_map(c, value, named):
    """(path, the value to fly) of the fusion's map: the course's own map unless the run names one (`named`), which must be one of the
    course's fusion maps by content"""
    if not named:
        if c["name"] == DEFAULT:
            return own_map(c), value          # PQ1: 'survey', unchanged
        return own_map(c), own_map(c)
    p = fusion_map_path(value)
    if not os.path.isfile(p):
        raise CourseError(f"gate_map_file {value}: no such file ({p})")
    h = sha256(p)
    for k, e in c["fusion_maps"].items():
        if e["sha256"] == h:
            verify_file(c, e, f"fusion map {k}")
            return p, value
    raise CourseError(f"gate_map_file {value} is not a map of course {c['name']} (its fusion maps: "
                      f"{_listing(c['fusion_maps'])}): the estimator would fly one course and "
                      f"guidance another. Name the course it belongs to (`course:`), or drop gate_map_file")


def resolve_knots(c, value, named):
    """(path, the value to fly) of the spline: the course's `nominal` unless the run names one, which must be the course's by content"""
    if not named:
        e = c["knots"]["nominal"]
        p = verify_file(c, e, "knots nominal")
        return p, (value if c["name"] == DEFAULT else p)
    v = str(value)
    if v in c["knots"] and c["name"] != DEFAULT:
        return verify_file(c, c["knots"][v], f"knots {v}"), verify_file(c, c["knots"][v], f"knots {v}")
    p = knots_path(v)
    if not os.path.isfile(p):
        raise CourseError(f"course_knots {value}: no such file ({p})")
    h = sha256(p)
    for k, e in c["knots"].items():
        if e["sha256"] == h:
            return p, value
    raise CourseError(f"course_knots {value} is not a spline of course {c['name']} (its knots: "
                      f"{_listing(c['knots'])}): guidance would fly another course. "
                      "Name the course it belongs to (`course:`), or drop course_knots")


def manifest_path(c):
    return repo_path(c["tables"])


def manifest(c):
    p = manifest_path(c)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise CourseError(f"course {c['name']}: its tilt tables' manifest {c['tables']} is unreadable ({e})")


def table_entry(man, table):
    """(entry, its trajectory) of a table in a manifest by file, or (None, None)"""
    real = os.path.realpath(os.path.expanduser(table))
    pdir = os.path.dirname(man["pattern"])
    for e in (man.get("tables") or {}).values():
        if real == os.path.realpath(os.path.join(REPO, pdir, e["file"])):
            return e, man.get("trajectory") or {}
    for sec in ("paced", "legacy"):        # make_tilt_tables.py --paced; older tables kept for the simulator, hashed
        for f, e in (man.get(sec) or {}).items():
            if real == os.path.realpath(os.path.join(REPO, pdir, f)):
                return e, e.get("trajectory") or {}
    return None, None


def check_table(c, table, knots_file):
    """an se3 table of this course: in the course's manifest, the content it hashed, and planned on the course's map and on the
    spline flown (`knots_file`). Returns its sha256."""
    man = manifest(c)
    t = os.path.expanduser(table)
    t = t if os.path.isabs(t) else os.path.join(REPO, t)
    e, traj = table_entry(man, t)
    if e is None:
        raise CourseError(f"course_se3_table {table} is not one of course {c['name']}'s tables ({c['tables']}): its gates may be "
                          "another course's. Use a table of this course (tools/traj/make_tilt_tables.py --course NAME)")
    if not os.path.isfile(t):
        raise CourseError(f"course_se3_table {table} is missing (on the board: ./sync-drone.sh DRONE push)")
    h = sha256(t)
    if h != e["sha256"]:
        raise CourseError(f"course_se3_table {table} does not match its manifest's sha256 (edited or regenerated alone)")
    on = traj.get("course") or {}
    if on.get("map_sha256") != c["map"]["sha256"]:
        raise CourseError(f"course_se3_table {table} was planned on another map (sha256 {str(on.get('map_sha256'))[:12]}) than "
                          f"course {c['name']}'s {c['map']['file']} ({c['map']['sha256'][:12]})")
    if knots_file is not None and on.get("knots_sha256") != sha256(knots_file):
        raise CourseError(f"course_se3_table {table} was planned on the spline {on.get('knots')} (sha256 "
                          f"{str(on.get('knots_sha256'))[:12]}) and the run flies {rel(knots_file)} ({sha256(knots_file)[:12]}): "
                          "guidance's spline and the table disagree")
    return h


def resolve_run(name, gate_map_file=None, course_knots=None, se3_table=None, se3=False):
    """The course of a run and every file it flies, checked: {course, map, fusion_map, knots, table, table_sha256} (absolute paths;
    table None without se3). gate_map_file / course_knots None = not named by the run (the course's own)."""
    c = load(name)
    own = own_map(c)
    check_openings(c, own)
    fmap, _ = resolve_map(c, gate_map_file or "survey", gate_map_file is not None)
    check_openings(c, fmap)
    kp, _ = resolve_knots(c, course_knots or "nominal", course_knots is not None)
    out = dict(course=c, map=own, fusion_map=fmap, knots=kp, table=None, table_sha256=None)
    if se3:
        if not se3_table:
            raise CourseError(f"course {c['name']}: an se3 run names no course_se3_table")
        out["table_sha256"] = check_table(c, se3_table, kp)
        out["table"] = se3_table
    return out


def record(r):
    """the bundle's `course` record: the course and the sha256 of every file of it the run flies"""
    c = r["course"]
    return dict(name=c["name"], definition=rel(c["path"]), definition_sha256=c["sha256"], map=rel(r["map"]),
                map_sha256=sha256(r["map"]), fusion_map=rel(r["fusion_map"]), fusion_map_sha256=sha256(r["fusion_map"]),
                knots=rel(r["knots"]), knots_sha256=sha256(r["knots"]),
                **({"table": rel(repo_path(os.path.expanduser(r["table"]))), "table_sha256": r["table_sha256"]}
                   if r["table"] else {}))


def _listing(d):
    return ", ".join(f"{k} {e['file']}" for k, e in d.items())


def _close(a, b):
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= TOL for x, y in zip(a, b))


def check_bundle(b):
    """A made bundle (dict) against its course, from the bundle's own content: the estimator's gates are one of the course's fusion
    maps, guidance's gates are the course map, its spline one of the course's knots, the se3 table one of the course's tables planned
    on that map and spline. Returns the course's name; CourseError on any disagreement. A bundle with no `course` record (made before
    2026-12-06) is PQ1's."""
    rec = b.get("course") or {}
    c = load(rec.get("name") or DEFAULT)
    if rec and rec.get("definition_sha256") not in (None, c["sha256"]):
        raise CourseError(f"the bundle was made with course {c['name']}'s definition sha256 {rec['definition_sha256'][:12]}, this "
                          f"checkout's is {c['sha256'][:12]}: make the bundle again")
    est = b.get("est") or {}
    if est.get("gate_map") and est.get("gates"):
        got = [(str(g["label"]), g["p"], g["axis"]) for g in est["gates"]]
        ok = False
        for k, e in c["fusion_maps"].items():
            p = repo_path(e["file"])
            if not os.path.isfile(p):
                continue
            want = openings(p)
            if len(want) == len(got) and all(w[0] == g[0] and _close(w[1], g[1]) and _close(_unit(w[2]), g[2])
                                             for w, g in zip(want, got)):
                verify_file(c, e, f"fusion map {k}")
                ok = True
                break
        if not ok:
            raise CourseError(f"the bundle's estimator gates are none of course {c['name']}'s fusion maps "
                              f"({', '.join(e['file'] for e in c['fusion_maps'].values())})")
    crs = (b.get("guidance") or {}).get("course")
    if crs:
        with open(own_map(c), encoding="utf-8") as f:
            rows = json.load(f)["gates"]
        gg = crs.get("gates") or []
        if len(gg) != len(rows) or not all(
                int(x["gate_id"]) == int(r["gate_id"]) and str(x["lap_gate"]) == str(r["lap_gate"]) and int(x["lap"]) == int(r["lap"])
                and _close(x["opening_centre_ned"], r["opening_centre_ned"]) and _close(x["through_axis_ned"], r["through_axis_ned"])
                for x, r in zip(gg, rows)):
            raise CourseError(f"the bundle's guidance gates are not course {c['name']}'s map {c['map']['file']}")
        kn = [k for k in (crs.get("race") or {}).get("knots") or []]
        kfile = None
        for k, e in c["knots"].items():
            p = repo_path(e["file"])
            if not os.path.isfile(p):
                continue
            with open(p, encoding="utf-8") as f:
                want = json.load(f)["knots"]
            want = want[next(i for i, x in enumerate(want) if "gate_id" in x):]      # course_path.race_path: from the first gate knot
            if len(want) == len(kn) and all(w["name"] == x["name"] and _close(w["pos_ned"], x["pos_ned"]) for w, x in zip(want, kn)):
                kfile = p
                break
        if kfile is None:
            raise CourseError(f"the bundle's guidance spline is none of course {c['name']}'s knots "
                              f"({', '.join(e['file'] for e in c['knots'].values())})")
        se3 = crs.get("se3")
        if se3:
            h = check_table(c, se3["table"], kfile)
            if se3.get("heading") is not None:       # course_se3_heading (2026-12-06): the table is the heading's (tilt_tables.with_heading)
                from seqlib import tilt_tables
                got = tilt_tables.heading_of(se3["table"], manifest(c))
                if got != se3["heading"]:
                    raise CourseError(f"the bundle's se3 heading is {se3['heading']} and its table {se3['table']} flies the heading "
                                      f"{got}: make the bundle again")
            tilt = b.get("camera_tilt") or {}
            if tilt.get("table_sha256") not in (None, h):
                raise CourseError("the bundle's camera_tilt table is not its se3 table")
    return c["name"]


def _unit(v):
    n = sum(float(x) ** 2 for x in v) ** 0.5
    return [float(x) / n for x in v]
