#!/usr/bin/env python3
"""Stale FC telemetry in the air is a level hold, never a land or a kill (owner, 2026-11-18).

    python3 -s onboard/test_telemetry_stall.py            (or pytest)

The replay driver's fake flights (tools/replay/cases.yaml), on the virtual clock, with the Python sequencer and,
where _sequencer_native is built, the C++ one (--native-seq on), which must fly the same records:

  telemetry_stall_1s   (a) the FC stops answering for 1 s in COURSE (past --stall-s 0.5)
  telemetry_gap_6s     (b) the link is down for 6 s in COURSE, then reconnects
  link_loss            (c) the link is down for good in HOVER (never reconnects)
  attitude_gap_6s      (d) the attitude alone missing for 6 s in COURSE, the IMU fresh: the pose is live, so its limits still land

What each must show: a loud ERROR; sticks level and the throttle at the hover throttle (u_hover) while stale; no
LAND for the telemetry, no KILL, ARM never dropped by the sequence; in (a) and (b) a "telemetry back" event and then the
course law again (non-zero sticks in COURSE). The tilt check never fires on a stale attitude (test_tilt_stale).

Linux / WSL with native/build.sh eskf (the fakes' estimator); skips where it is not built.
"""
import csv
import gzip
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RUN = os.path.join(REPO, "tools", "replay", "run.py")
for _p in (os.path.join(REPO, "tools", "replay"), os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import _eskf15_native  # noqa: F401
    SKIP = None
except ImportError as e:
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)

try:
    import _sequencer_native  # noqa: F401
    HAVE_SEQ = True
except ImportError:
    HAVE_SEQ = False

_cache = {}


def fly(case, native):
    """One replay case; its records as {'event': rows, 'cmd': dict rows}."""
    key = (case, native)
    if key in _cache:
        return _cache[key]
    out = tempfile.mkdtemp(prefix=f"telemetry_{case}_")
    cmd = [sys.executable, "-s", RUN, "one", "fake", case, "--out", out, "--extra-args", "--drone gollum"]
    if native:
        cmd += ["--native-seq"]
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, (case, r.stdout[-1500:], r.stderr[-1500:])
    rec = {}
    for name in ("event", "cmd"):
        with gzip.open(os.path.join(out, f"{name}.csv.gz"), "rt", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        head = rows[0]
        rec[name] = [dict(zip(head, x)) for x in rows[1:]]
    rec["out"] = out
    _cache[key] = rec
    return rec


def t_of(row):
    return int(row["t_ns"]) / 1e9


def events(rec, kind=None):
    return [e for e in rec["event"] if kind is None or e[list(e)[2]] == kind]


def ev_rows(rec):
    """(t, kind, detail) from the event file, whatever its column names."""
    out = []
    for e in rec["event"]:
        v = list(e.values())
        out.append((int(v[0]) / 1e9, v[2], v[3]))
    return out


def check_hold(rec, resume):
    ev = ev_rows(rec)
    errs = [e for e in ev if e[1] == "ERROR" and "FC telemetry stale" in e[2]]
    assert errs, "no ERROR for the stale telemetry"
    assert not [e for e in ev if e[1] == "KILL"], [e for e in ev if e[1] == "KILL"]
    assert not [e for e in ev if e[1] == "phase" and "telemetry stalled" in e[2]], "landed for the telemetry"
    cmds = rec["cmd"]
    held = [c for c in cmds if float(c["stick_r"]) == 0.0 and float(c["stick_p"]) == 0.0 and float(c["stick_y"]) == 0.0
            and abs(float(c["throttle"]) - float(c["u_hover"])) < 1e-9 and c["phase"] in ("COURSE", "HOVER")
            and float(c["throttle"]) > 0.2]
    assert len(held) >= 10, f"{len(held)} level-hold ticks at the hover throttle"
    assert all(int(c["armed"]) != 0 for c in cmds if c["phase"] in ("HOVER", "COURSE")), "ARM dropped"
    if resume:
        back = [e for e in ev if e[1] == "info" and e[2].startswith("telemetry back")]
        assert back, "no 'telemetry back' event"
        after = [c for c in cmds if t_of(c) > back[0][0] + 0.2 and c["phase"] == "COURSE"]
        assert after and any(float(c["stick_p"]) != 0.0 or float(c["stick_r"]) != 0.0 for c in after), "the course did not resume"
    return len(held)


def same_records(a, b):
    ka = [(r[1], r[2]) for r in ev_rows(a)]
    kb = [(r[1], r[2]) for r in ev_rows(b)]
    assert ka == kb, (set(ka) ^ set(kb))
    assert len(a["cmd"]) == len(b["cmd"])
    for x, y in zip(a["cmd"], b["cmd"]):
        for k in ("phase", "stick_r", "stick_p", "stick_y", "throttle"):
            assert x[k] == y[k], (k, x, y)


def test_stall_1s():
    """(a) the FC silent 1 s in COURSE: level hold at the hover throttle, then the course again."""
    rec = fly("telemetry_stall_1s", False)
    check_hold(rec, resume=True)
    if HAVE_SEQ:
        same_records(rec, fly("telemetry_stall_1s", True))


def test_gap_6s_reconnect():
    """(b) the link down 6 s in COURSE, then reconnected: the same."""
    rec = fly("telemetry_gap_6s", False)
    check_hold(rec, resume=True)
    if HAVE_SEQ:
        same_records(rec, fly("telemetry_gap_6s", True))


def test_link_down_for_good():
    """(c) the link down for good: held level at the hover throttle to the end of the case, no land, no kill."""
    rec = fly("link_loss", False)
    check_hold(rec, resume=False)
    ev = ev_rows(rec)
    assert not [e for e in ev if e[1] == "phase" and e[2].startswith(("LAND", "WAIT_CLOSE"))]
    if HAVE_SEQ:
        same_records(rec, fly("link_loss", True))


def test_attitude_only_gap():
    """(d) the corridor is judged on the pose, which the IMU keeps live: it lands while the attitude is still missing."""
    rec = fly("attitude_gap_6s", False)
    ev = ev_rows(rec)
    t0 = next(e[0] for e in ev if e[1] == "fault")
    assert [e for e in ev if e[1] == "ERROR" and "FC telemetry stale" in e[2]]
    assert not [e for e in ev if e[1] == "KILL"]
    land = [e for e in ev if e[0] > t0 and e[1] == "phase" and "corridor" in e[2]]
    assert land and land[0][0] < t0 + 6.0, [e for e in ev if e[0] > t0][:8]
    if HAVE_SEQ:
        same_records(rec, fly("attitude_gap_6s", True))


def test_tilt_stale():
    """The tilt kill never fires on a stale attitude, whatever it read; the persistence starts over."""
    if not HAVE_SEQ:
        return
    import start_sequence as ss
    from seqlib import native_seq
    from test_seq_native import common, LEVEL
    for cls in (ss.StartSequence, native_seq.make_class(ss.StartSequence)):
        s = cls(ss.parse_args(common() + LEVEL + ["--fake", "--max-tilt-deg", "70", "--max-tilt-persist-s", "0.1",
                                                  "--sim-lift-bounds", "--drone", "gollum"], ap=ss.build_parser(ss.__doc__)))
        assert s.tilt_exceeded(80.0, 1.0, True) is None            # stale: not judged
        assert s.tilt_exceeded(80.0, 5.0) is None                  # fresh: the clock starts here, not at 1.0
        assert s.tilt_exceeded(80.0, 5.05) is None
        assert s.tilt_exceeded(80.0, 5.2, True) is None            # stale again: the timer starts over
        assert s.tilt_exceeded(80.0, 5.25) is None
        assert s.tilt_exceeded(80.0, 5.4) is not None              # fresh and held 0.15 s over the bar


def main():
    if SKIP:
        print("SKIP", SKIP)
        return 0
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, str(e)[:1500])
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
