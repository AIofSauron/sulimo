"""One source of legal mode names, for the CLI, the yaml loader and the board.

stdlib only, and it must stay that way: aigp/names.py runs on whichever
laptop python is found (the launcher ./run ran it, until 2026-12-08), and FIELD_TRAPS section 9 records that Git Bash's MSYS
python3 has no PyYAML and the aigp env exits silently unactivated. A numpy
import here would break the one interpreter this has to run on.

The point is that a name cannot be legal in one place and not another. Before
2026-09-19 gate_hover.sh's loader refused `plan` while start_sequence accepted
it, so the yaml could not ask for the yaw law that had just been merged, and
sixteen flights flew the old one with nothing warning anyone.
"""
from types import MappingProxyType      # stdlib: the alias and term-set tables are read-only (no module state changes at run time)


class Registry:
    """Name -> class, with the name list derived from what actually registered."""

    def __init__(self, kind):
        self.kind = kind
        self._items = {}
        self.aliases = MappingProxyType({})   # old spelling -> a registered name (get() resolves it)

    def __init_declared__(self, declared, aliases=None):
        self.declared = tuple(declared)
        self.aliases = MappingProxyType(dict(aliases or {}))      # read-only once declared
        for old, new in self.aliases.items():
            if new not in self.declared or old in self.declared:
                raise ValueError(f"{self.kind} alias {old!r} -> {new!r}: the target must be declared, the alias not")

    def canonical(self, name):
        """The registered name `name` stands for (an alias resolved); raises on an unknown name."""
        return self.get(name).NAME

    def register(self, name, doc=""):
        def deco(cls):
            if name in self._items:
                raise ValueError(f"{self.kind} {name!r} is registered twice")
            if getattr(self, "declared", None) and name not in self.declared:
                raise ValueError(
                    f"{self.kind} {name!r} is not in the declared list {self.declared}: "
                    f"add it there, so the shell can read the names without numpy")
            cls.NAME = name
            cls.DOC = doc or (cls.__doc__ or "").strip().split("\n")[0]
            self._items[name] = cls
            return cls
        return deco

    def names(self):
        return tuple(sorted(self._items))

    def get(self, name):
        try:
            return self._items[self.aliases.get(name, name)]
        except KeyError:
            raise ValueError(
                f"unknown {self.kind} {name!r}; known: {', '.join(self.names())}"
                + (f" (aliases: {', '.join(f'{k} = {v}' for k, v in sorted(self.aliases.items()))})"
                   if self.aliases else "")) from None

    def build(self, name, **kw):
        """Construct, or raise. Callers build at PREFLIGHT so an unbuildable
        mode stops the run on the pad rather than at the phase that needs it."""
        return self.get(name)(**kw)

    def describe(self):
        return [(n, self._items[n].DOC) for n in self.names()]


# The legal --course-yaw names, DECLARED here so aigp/names.py and argparse can
# read them without importing numpy, and ASSERTED against the classes that
# actually register (test_yaw_sources). One list; the two cannot drift.
YAW_NAMES = ("handoff", "next_gate", "plan", "plan_localize", "plan_occl", "plan_stack", "plan_stack_back9t", "plan_stack_back_all", "tangent")

YAW_SOURCES = Registry("yaw source")
YAW_SOURCES.__init_declared__(YAW_NAMES)

# The legal --course-law names (2026-10-14), declared for the same reason and asserted against the
# classes geo_tracker registers (tools/sim_racing/test_ohio_law.py). "pq1" is the law Gollum flew for 0185
# (PQ1 918bc24's geo_tracker.GeometricTracker, proved bit for bit) and the default everywhere;
# "geometric", its name until 2026-10-14, is an alias of it. "timed_line" is the sim racing line's law of
# 2026-10-14 (geo_tracker.TimedLineTracker, NOT flown), the law every racing result so far flew. "ohio" is
# pq1 with named, separately switchable terms (OHIO_TERM_NAMES; NOT flown), a superset of timed_line: its
# term set `timed_line` with timed_line's numbers IS timed_line, bit for bit (tools/sim_racing/test_ohio_law.py).
COURSE_LAW_NAMES = ("ohio", "pq1", "timed_line")
COURSE_LAW_ALIASES = MappingProxyType({"geometric": "pq1"})      # read-only: no module state changes at run time

COURSE_LAWS = Registry("course law")
COURSE_LAWS.__init_declared__(COURSE_LAW_NAMES, aliases=COURSE_LAW_ALIASES)

# se3: the timed min-snap reference tracked by the geometric controller (native/control/traj/se3_tracker.hpp;
# CONTROL_PLAN.md), NOT flown. The C++ guidance node builds it, so no geo_tracker class registers it here.
NATIVE_COURSE_LAW_NAMES = ("se3",)


def course_law_choices():
    """Every spelling --course-law accepts: the laws, then the aliases."""
    return COURSE_LAW_NAMES + NATIVE_COURSE_LAW_NAMES + tuple(COURSE_LAW_ALIASES)


# --course-law ohio's terms (2026-10-14), each switched on by name in --course-ohio-terms; a term that is
# off is pq1's arithmetic, so with none on ohio IS pq1 bit for bit (tools/sim_racing/test_ohio_law.py):
#   thrust_vector   the attitude along the whole thrust vector (Lee, Leok and McClamroch 2010; Mellinger
#                   and Kumar 2011), the tilt cap on the vector's angle, the collective its projection on
#                   the measured body axis; the attitude in Betaflight ANGLE's own ZYX Euler convention
#   rotor_drag      the rotor drag fed forward, Faessler, Franchi and Scaramuzza 2018 (RA-L 3(2)): from
#                   the reference velocity and attitude, D = diag(dx, dy, 0) in the body, with the
#                   airframe's quadratic -kq |v_bh| v_bh in the same plane
#   throttle_curve  the stick from the FC's own throttle path inverted (Betaflight 4.4.3's curve,
#                   thrust_linear and motor range, read from the dump; aigp.control.fc_throttle) and a
#                   motor thrust law, at the voltage-scaled hover throttle
#   dead_time_lead  the acceleration feed-forward taken the loop's dead time ahead (the vertical's its own)
#   angle_lag_lead  Betaflight ANGLE's first-order lag inverted on the reference's own attitude
#   body_yaw_rate   the heading's demand sent as the body-z rate that turns it at the attitude flown
# timed_line's own pieces, so that ohio is a superset of it (each off by default):
#   command_drag         timed_line's drag: the plant's model (-kq |v_bh| v_bh in the body's plane, -dz v_bz
#                        along body z) at the reference velocity, on the body of the WHOLE command after the
#                        vertical clamp, inside the cone the vertical leaves (needs thrust_vector; not with
#                        rotor_drag, the other drag)
#   vector_collective    timed_line's thrust-vector arithmetic: the cone and the collective from the vector's own
#                        vertical -f_z, the vertical demand recorded as g - (-f_z), the lead attitudes from f
#                        (needs thrust_vector). The same physics as pq1's g - a_z; it differs by rounding
#   no_yaw_damping       timed_line's body-z row, without pq1's -k_damp w_z (needs body_yaw_rate)
#   yaw_reference_first  timed_line's order: the heading reference steps right after the governor, before the
#                        reference station
#                        is made (where `done` is set; on the one tick the course ends it holds a tick later than
#                        pq1's). angle_lag_lead does this anyway; off = pq1's order
# and the choice of what the tilt cap acts on:
#   clamp_feedback_only  the cap scales the feedback only: the feed-forward (the reference's acceleration, with its
#                        rotor drag) passes whole and the feedback gets what the cap leaves; off = pq1's cap on the
#                        sum (not with command_drag, whose drag is on the command, nor with vector_collective)
OHIO_TERM_NAMES = ("thrust_vector", "rotor_drag", "throttle_curve", "dead_time_lead", "angle_lag_lead",
                   "body_yaw_rate", "command_drag", "vector_collective", "no_yaw_damping", "yaw_reference_first",
                   "clamp_feedback_only")

# a term that needs another, and pairs that cannot be on together (OhioTracker, the C++ and the parse all refuse)
OHIO_TERM_NEEDS = MappingProxyType({"command_drag": "thrust_vector", "vector_collective": "thrust_vector",
                                    "no_yaw_damping": "body_yaw_rate"})
OHIO_TERM_EXCLUSIVE = (("command_drag", "rotor_drag"), ("command_drag", "clamp_feedback_only"),
                       ("vector_collective", "clamp_feedback_only"))

# named term sets (--course-ohio-terms full | timed_line): `full` the six physics terms (every "ohio full" row
# since 2026-10-14), `timed_line` the set that with timed_line's numbers (runs/archive/timed_line.yaml) IS
# --course-law timed_line, bit for bit
OHIO_TERM_SETS = MappingProxyType({
    "full": ("thrust_vector", "rotor_drag", "throttle_curve", "dead_time_lead", "angle_lag_lead", "body_yaw_rate"),
    "timed_line": ("thrust_vector", "dead_time_lead", "angle_lag_lead", "body_yaw_rate", "command_drag",
                   "vector_collective", "no_yaw_damping", "yaw_reference_first"),
})


def ohio_term_conflict(terms):
    """Why `terms` cannot fly together (a needed term missing, an exclusive pair on), or None."""
    on = set(terms)
    for t, need in OHIO_TERM_NEEDS.items():
        if t in on and need not in on:
            return f"ohio term {t} needs {need}"
    for a, b in OHIO_TERM_EXCLUSIVE:
        if a in on and b in on:
            return f"ohio terms {a} and {b} cannot be on together"
    return None


def ohio_terms(text):
    """--course-ohio-terms: a comma list of OHIO_TERM_NAMES and OHIO_TERM_SETS names, or `none` / "" -> a
    tuple in the declared order. Raises ValueError on an unknown name or a set that cannot fly."""
    items = [t.strip() for t in str(text or "").split(",") if t.strip()]
    if items in (["none"], []):
        return ()
    bad = [t for t in items if t not in OHIO_TERM_NAMES and t not in OHIO_TERM_SETS]
    if bad:
        raise ValueError(f"unknown ohio term(s) {', '.join(bad)}; known: {', '.join(OHIO_TERM_NAMES)}; "
                         f"sets: {', '.join(OHIO_TERM_SETS)}, none")
    on = set()
    for t in items:
        on.update(OHIO_TERM_SETS.get(t, (t,)))
    out = tuple(t for t in OHIO_TERM_NAMES if t in on)
    why = ohio_term_conflict(out)
    if why:
        raise ValueError(why)
    return out

# The legal profile names (--profile): one runs/<name>.yaml each, and
# nothing else is a profile. Declared here for the same reason as the yaw names
# -- aigp/names.py prints them on any laptop python -- and asserted
# against the files that actually exist (onboard/test_run_profiles.py), so a
# profile cannot be legal in the shell and unknown on the board, or the reverse.
PROFILE_NAMES = ("course",          # THE DEFAULT: se3 in RATE with V3 (owner, 2026-11-11); the ROS 2 graph flies it
                 "course_0185")     # what Gollum 0185 flew (the course law in ANGLE, V1pV2): course.yaml until 2026-11-11
                                     # (2026-09-24: the course alone; the five other profiles of PQ1 -- circle, gate_hold,
                                     # hover, level, sysid -- were not carried)

# Walk profiles (legacy runs/walk.yaml removed; walks now use ./walk-course).
WALK_PROFILE_NAMES = ()

# The profiles that fly only in a simulator (`--fake`): runs/<name>.yaml like the others, but
# never a drone's. `names.py profile` does not print them and the board's parser
# refuses one without --fake (seqlib.args): gazebo.yaml flies the simulator's ideal pinhole
# (DET_CALIB 0), not a drone's lens. Every runs/*.yaml is declared in exactly one of the two.
SIM_PROFILE_NAMES = ("gazebo",       # the ROS 2 graph against Gazebo (stage R3, 2026-10-02)
                     "gazebo_racing_line_50deg",  # Alex's 50 deg racing line, camera 25 deg up (sim rungs, 2026-10-14)
                     "gazebo_pq1_course",  # the course as Gollum flew it for 0185 on the sim rungs' plant (2026-10-14)
                     "gazebo_se3")  # se3 in RATE, Betaflight SITL, Brian's plant, venue look, V3 (2026-11-04)

# The legal --gate-detector names, DECLARED here once (2026-10-13). Every reader takes them from
# here: gate_detector.GATE_DETECTOR_MODES and gate_hold.GATE_DETECTOR_MODES (the two resolvers),
# seqlib.args (--gate-detector's choices and the alias canonicalisation), detector_presets
# (asserts its PRESETS are exactly DETECTOR_PRESET_NAMES) and aigp/names.py `detector`.
# onboard/test_detector_names.py fails if any of them holds a list of its own.
#   DETECTOR_MODE_NAMES    a dispatch of its own in observe_all / GateMeasurement (a new detector
#                          PATH is added here, e.g. `learned`, and dispatched in those two)
#   DETECTOR_MODE_ALIASES  old spellings -> a mode (`hybrid-merge` was V1pV2's name until 2026-09-20)
#   DETECTOR_PRESET_NAMES  a mode plus parameter values (flight_client/detector_presets.py PRESETS)
DETECTOR_MODE_NAMES = ("classical", "v2", "hybrid-v2-first", "hybrid-v1-first", "V1pV2", "learned")
DETECTOR_MODE_ALIASES = {"hybrid-merge": "V1pV2"}
DETECTOR_PRESET_NAMES = ("V3", "V3_LEVEL")


def detector_choices():
    """Every spelling --gate-detector accepts: the modes, the aliases, then the presets."""
    return DETECTOR_MODE_NAMES + tuple(DETECTOR_MODE_ALIASES) + DETECTOR_PRESET_NAMES


# The legal --gate-upright names (2026-10-14, branch racing-attitude-localization-fixes): which
# frame the detector's "the gate stands upright" test reads the PnP normal in
# (flight_client/gate_upright.py). `body` is the test that flew (|normal_body.z|, |normal_cv.y|),
# `level` levels it with the attitude at capture.
GATE_UPRIGHT_NAMES = ("body", "level")

# The legal --course-progress names: how the crossing counter treats a crossing it could not
# corroborate (course_progress.PROGRESS_RULES). `sequential` is the counter that flew.
PROGRESS_RULE_NAMES = ("sequential", "resync")

# The legal --control presets. Was a literal in gate_hover.sh's loader as well as
# in argparse; that is the shape of the 0120-0135 bug, so it lives here now.
CONTROL_NAMES = ("p", "pd", "pid")
