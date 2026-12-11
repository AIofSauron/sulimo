#!/usr/bin/env python3
"""Stage 5 of the C++ port: the logging module in C++ (native/logging, _log_native; the face
seqlib.native_log.NativeFlightLog) against the Python that flew 0185: topic_log.AsyncTopicLogger
and iter_records, sysid_logger.PrerollRing, run_dirs.make_run_dir, seqlib.runlog.FlightLog.

    python3 -s onboard/test_log_native.py

The same records go through both, at the same stamps:
  * the .aigplog files are equal byte for byte up to the trailer, and the trailers are equal but
    for the path and the queue's high-water mark (a timing);
  * export_aigplog.py gives the same CSVs from both (stage 5's own criterion);
  * the readers return the same records, from whole files and from files cut at every kind of place;
  * the pre-roll ring drains the same records in the same order;
  * the run directories get the same numbers and leave the same counter;
  * a scripted session through FlightLog and NativeFlightLog leaves the same flight.aigplog,
    events.txt, meta.json and console;
  * every schema in the recorded logs at hand (the regression baseline's runs, and 0185's when
    local.yaml names the flight logs) is the one native/logging/topics.hpp declares;
  * native/common/pyfmt.hpp writes numbers and strings as Python does.

Linux / WSL with native/build.sh logging; skips where it is not built.
"""
import contextlib
import glob
import io
import json
import math
import os
import random
import shutil
import struct
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client"), os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_dirs  # noqa: E402
import topic_log  # noqa: E402
from topic_log import AsyncTopicLogger, iter_records  # noqa: E402

try:
    import _log_native as n  # noqa: E402
    from seqlib import native_log, runlog  # noqa: E402
    import sysid_logger as slog  # noqa: E402
    SKIP = None
except ImportError as e:
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)


class Odd:
    """A value of no logged type: the Python's int(), float(), str() of it are what is written."""

    def __init__(self, v):
        self.v = v

    def __int__(self):
        return int(self.v)

    def __float__(self):
        return float(self.v)

    def __str__(self):
        return f"odd<{self.v}>"


class NoNumber:
    def __str__(self):
        return "nn"


FLOATS = [0.0, -0.0, 1.0, -1.5, 1e-5, 1e-4, 0.0001234, 123456789.123, 1e15, 1e16, 1.5e16, 1e17, 1e22, 1e23, 5e-324,
          1.7976931348623157e308, 2.5, 0.1, 1 / 3, 100.0, 1e-7, 123456.7, float("nan"), float("inf"), float("-inf"),
          9007199254740993.0, 0.30000000000000004, 2 ** 63, -2 ** 63, 9.2e18, -9.3e18]
TEXTS = ["", "x", "12", " 42 ", "-7", "1_000", "_1", "1__0", "+5", "abc", "1.5", "nan", "inf", "-Infinity", "1e3", "0x10",
         "1_0.5", ".5", "5.", "e5", "1e", "café", "日本", "a'b", 'a"b', "line\nbreak", "tab\there",
         "99999999999999999999", "-9223372036854775808", "9223372036854775807", "9223372036854775808", b"raw\xff", b"17",
         b""]


def rnd_value(rng):
    k = rng.randrange(12)
    if k == 0:
        return None
    if k == 1:
        return rng.random() < 0.5
    if k == 2:
        return rng.randrange(-10 ** 6, 10 ** 6)
    if k == 3:
        return rng.choice([2 ** 63 - 1, -2 ** 63, 2 ** 63, 10 ** 30, -10 ** 25, 0, 1])
    if k in (4, 5):
        return rng.choice(FLOATS)
    if k == 6:
        return rng.uniform(-1e3, 1e3)
    if k in (7, 8):
        return rng.choice(TEXTS)
    if k == 9:
        return Odd(rng.choice([3, -2.75, 10 ** 40, float("nan"), float("inf"), "x", "12"]))
    if k == 10:
        return NoNumber()
    return rng.choice([1.0, 2, "t", True])


def first_value(rng):
    """A value a topic may open with (a first value of no logged type is a TypeError: its own test)."""
    while True:
        v = rnd_value(rng)
        if v is None or isinstance(v, (bool, int, float, str, bytes)):
            return v


def stream(seed, n_topics=6, n_records=400):
    """[(topic, fields, values, t_ns)]: every kind of value in every kind of field."""
    rng = random.Random(seed)
    topics = {}
    for k in range(n_topics):
        nf = rng.randrange(1, 7)
        topics[f"topic{k}" if k else "tøpic"] = tuple(f"f{j}" for j in range(nf))
    out, opened = [], set()
    t = 1_000_000_000
    for _ in range(n_records):
        name = rng.choice(list(topics))
        fields = topics[name]
        if name not in opened:
            vals = tuple(first_value(rng) for _ in fields)
            opened.add(name)
        else:
            vals = tuple(rnd_value(rng) for _ in fields)
        t += rng.randrange(0, 5_000_000)
        out.append((name, fields, vals, t))
    return out


def split_trailer(data):
    """(everything before the stats record, the stats dict or None)."""
    off = 24
    while off < len(data):
        tag, size = struct.unpack_from("<cI", data, off)
        if tag == b"T":
            return data[:off], json.loads(data[off + 5:off + 5 + size].decode())
        off += 5 + size
    return data, None


TIMING = ("path", "queue_high_water_records")


def strip_stats(d):
    return {k: v for k, v in d.items() if k not in TIMING}


def records_equal(a, b):
    """Two record lists equal, NaN equal to NaN, the stats' path and high-water aside."""
    def norm(r):
        r = dict(r)
        if r.get("type") == "data":
            r["values"] = [("nan" if isinstance(v, float) and v != v else (type(v).__name__, v)) for v in r["values"]]
        if r.get("type") == "stats":
            r["stats"] = strip_stats(r["stats"])
        return r
    return [norm(r) for r in a] == [norm(r) for r in b]


@contextlib.contextmanager
def fixed_clock(ns):
    """time.monotonic_ns pinned: the Python logger stamps its header and its close with it."""
    real = time.monotonic_ns
    time.monotonic_ns = lambda: ns
    try:
        yield
    finally:
        time.monotonic_ns = real


def both(tmp, tag, recs):
    """The same records through both loggers: (python path, C++ path, python returns, C++ returns)."""
    pp, pc = os.path.join(tmp, f"{tag}_py.aigplog"), os.path.join(tmp, f"{tag}_cc.aigplog")
    with fixed_clock(777):
        lp = AsyncTopicLogger(pp, queue_records=1 << 20, flush_every_s=0.0, fsync_every_s=60.0)
        rp = [lp.publish(t, f, v, timestamp_ns=ts) for t, f, v, ts in recs]
        sp = lp.close()
    lc = n.TopicLogger(pc, queue_records=1 << 20, flush_every_s=0.0, fsync_every_s=60.0, created_ns=777)
    rc = [lc.publish(t, f, v, timestamp_ns=ts) for t, f, v, ts in recs]
    sc = lc.close(777)
    return pp, pc, rp, rc, sp, sc


def test_pyfmt():
    rng = random.Random(1)
    xs = list(FLOATS) + [rng.uniform(-1, 1) * 10 ** rng.randrange(-30, 30) for _ in range(20000)]
    xs += [struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0] for _ in range(20000)]
    for x in xs:
        assert n.fmt_repr(x) == repr(float(x)), (x, n.fmt_repr(x))
        for k in (0, 1, 2, 3, 6):
            if math.isfinite(x) and abs(x) < 1e30:
                assert n.fmt_fixed(x, k) == f"{x:.{k}f}", (x, k)
        assert n.fmt_g(x) == f"{x:g}", (x, n.fmt_g(x))
        assert n.fmt_g(x, 3) == f"{x:.3g}", x
    for s in ["", "a", "it's", 'say "hi"', "both ' and \"", "back\\slash", "nl\n", "tab\t", "\x01\x7f", "café",
              "日本語", "\U0001f600 x"]:
        assert n.fmt_json_str(s) == json.dumps(s), s
        if s.isascii() or all(c.isprintable() for c in s):
            assert n.fmt_repr_str(s) == repr(s), s


def test_logger_files():
    tmp = tempfile.mkdtemp(prefix="log_native_")
    try:
        n_rec = 0
        for seed in range(30):
            recs = stream(seed)
            pp, pc, rp, rc, sp, sc = both(tmp, f"s{seed}", recs)
            assert rp == rc, f"seed {seed}: publish returns differ"
            dp, dc = open(pp, "rb").read(), open(pc, "rb").read()
            bp, tp = split_trailer(dp)
            bc, tc = split_trailer(dc)
            if bp != bc:
                k = next(i for i, (x, y) in enumerate(zip(bp, bc)) if x != y)
                raise AssertionError(f"seed {seed}: the files differ at byte {k} of {len(bp)} / {len(bc)}")
            assert strip_stats(tp) == strip_stats(tc), (seed, strip_stats(tp), strip_stats(tc))
            assert strip_stats(sp) == strip_stats(sc), (seed, sp, sc)
            assert list(sp) == list(sc), "the stats' key order (meta.json is written in it)"
            assert list(sp["topics"]) == list(sc["topics"])
            # the trailer's own bytes: json.dumps(stats, sort_keys=True, separators=(",", ":"))
            _, raw = dc[:len(bc)], dc[len(bc) + 5:]
            assert raw.decode() == json.dumps(tc, sort_keys=True, separators=(",", ":")), seed
            # both readers, each on both files
            assert records_equal(list(iter_records(pp)), n.read_records(pc)), seed
            assert records_equal(list(iter_records(pc)), n.read_records(pp)), seed
            n_rec += len(recs)
            # the exporter (the offline CSVs): the same files from both logs
            import export_aigplog
            op, oc = os.path.join(tmp, f"csv_py{seed}"), os.path.join(tmp, f"csv_cc{seed}")
            with contextlib.redirect_stdout(io.StringIO()):
                export_aigplog.main([pp, "--out", op])
                export_aigplog.main([pc, "--out", oc])
            assert sorted(os.listdir(op)) == sorted(os.listdir(oc)) and os.listdir(op), seed
            for f in os.listdir(op):
                assert open(os.path.join(op, f), "rb").read() == open(os.path.join(oc, f), "rb").read(), (seed, f)
        assert n_rec > 10000
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def raised(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, str(e)
    return None


def test_logger_errors():
    tmp = tempfile.mkdtemp(prefix="log_native_")
    try:
        lp = AsyncTopicLogger(os.path.join(tmp, "p.aigplog"))
        lc = n.TopicLogger(os.path.join(tmp, "c.aigplog"))
        cases = [
            lambda l: l.publish("", ["a"], [1]),
            lambda l: l.publish("t", [], []),
            lambda l: l.publish("t", ["a", "b"], [1]),
            lambda l: l.publish("t", ["a"], [object()]),
            lambda l: l.publish("t", ["a"], [[1, 2]]),
            lambda l: l.publish("ok", ["a", "b"], [1, 2.0]),
            lambda l: l.publish("ok", ["a"], [1]),
            lambda l: l.publish("ok", ["a", "c"], [1, 2.0]),
            lambda l: l.publish("it's", ["a"], [1]) and l.publish("it's", ["b"], [1]),
            lambda l: l.publish("t", ["a"], [NoNumber()]),
            lambda l: l.publish("t", ["a"], [10 ** 30]),           # an int past 64 bits is still an int
        ]
        for i, c in enumerate(cases):
            a, b = raised(lambda: c(lp)), raised(lambda: c(lc))
            assert a == b, (i, a, b)
        sp, sc = lp.close(), lc.close()
        assert sp["written_records"] == sc["written_records"] and sp["write_errors"] == sc["write_errors"] == 1, (sp, sc)
        assert sp["writer_error"] == sc["writer_error"], (sp["writer_error"], sc["writer_error"])
        assert lp.publish("ok", ["a", "b"], [1, 2.0]) is False and lc.publish("ok", ["a", "b"], [1, 2.0]) is False
        again = [{k: v for k, v in strip_stats(l.close()).items() if not k.endswith("_monotonic_ns")} for l in (lp, lc)]
        assert again[0] == again[1], again                                  # closing twice
        # a float infinity in an int field: the writer's error text
        for bad, want in ((float("inf"), "OverflowError: cannot convert float infinity to integer"),
                          (1e30, "error: argument out of range")):
            lp = AsyncTopicLogger(os.path.join(tmp, "p2.aigplog"))
            lc = n.TopicLogger(os.path.join(tmp, "c2.aigplog"))
            for l in (lp, lc):
                l.publish("t", ["a"], [1])
                l.publish("t", ["a"], [bad])
                l.publish("t", ["a"], [3])
            sp, sc = lp.close(), lc.close()
            assert sp["writer_error"] == sc["writer_error"] == want, (sp["writer_error"], sc["writer_error"])
            assert sp["written_records"] == sc["written_records"] == 2
        # a file that cannot be opened: the error is recorded, nothing raises, the queue fills and drops
        lp = AsyncTopicLogger(os.path.join(tmp, "no", "such", "p.aigplog"), queue_records=4)
        lc = n.TopicLogger(os.path.join(tmp, "no", "such", "p.aigplog"), queue_records=4)
        time.sleep(0.3)
        rp = [lp.publish("t", ["a"], [i]) for i in range(8)]
        rc = [lc.publish("t", ["a"], [i]) for i in range(8)]
        assert rp == rc == [True] * 4 + [False] * 4, (rp, rc)
        sp, sc = lp.close(), lc.close()
        assert sp["writer_error"] == sc["writer_error"], (sp["writer_error"], sc["writer_error"])
        assert sp["dropped_records"] == sc["dropped_records"] == {"t": 4}
        # a small queue under load: nothing is lost unseen (accepted + dropped = offered; the gaps show)
        path = os.path.join(tmp, "drop.aigplog")
        lc = n.TopicLogger(path, queue_records=8)
        ok = sum(lc.publish("t", ["i"], [i]) for i in range(20000))
        sc = lc.close()
        assert ok == sc["accepted_records"] == sc["written_records"], sc
        assert ok + sc["dropped_records"].get("t", 0) == 20000
        seqs = [r["sequence"] for r in iter_records(path) if r["type"] == "data"]
        assert len(seqs) == ok and seqs == sorted(seqs) and seqs[-1] <= 20000
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_reader_truncated():
    tmp = tempfile.mkdtemp(prefix="log_native_")
    try:
        pp, pc, *_ = both(tmp, "trunc", stream(99, n_records=60))
        data = open(pc, "rb").read()
        rng = random.Random(5)
        cuts = sorted(set([0, 1, 7, 23, 24, 25, 28, 29, 30, len(data) - 1, len(data) - 6] +
                          [rng.randrange(len(data)) for _ in range(300)]))
        path = os.path.join(tmp, "cut.aigplog")
        for cut in cuts:
            with open(path, "wb") as f:
                f.write(data[:cut])
            for mode in ("raise", "stop"):
                a = raised(lambda: list(iter_records(path, on_truncated=mode)))
                b = raised(lambda: n.read_records(path, on_truncated=mode))
                if a is not None or b is not None:
                    # the magic's repr is Python's own text for bytes; the rest of the message is the same
                    assert (a is not None and b is not None and a[0] == b[0]
                            and (a[1] == b[1] or a[1].startswith("unsupported AIGP topic log"))), (cut, mode, a, b)
                else:
                    assert records_equal(list(iter_records(path, on_truncated=mode)),
                                         n.read_records(path, on_truncated=mode)), (cut, mode)
        # damage in the middle: a wrong tag, a wrong kind
        for off, val in ((24, b"X"), (24 + 5 + 2 + 2 + 6 + 2 + 2 + 2, b"\x09")):
            bad = bytearray(data)
            bad[off:off + 1] = val
            with open(path, "wb") as f:
                f.write(bytes(bad))
            for mode in ("raise", "stop"):
                a = raised(lambda: list(iter_records(path, on_truncated=mode)))
                b = raised(lambda: n.read_records(path, on_truncated=mode))
                assert (a is None) == (b is None) and (a is None or a[0] == b[0]), (off, mode, a, b)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_ring():
    tmp = tempfile.mkdtemp(prefix="log_native_")
    try:
        for seed in range(20):
            rng = random.Random(1000 + seed)
            recs = stream(2000 + seed, n_records=300)
            # stamps out of order, as the camera's and the poller's interleave
            recs = [(t, f, v, ts + rng.randrange(-40_000_000, 40_000_000)) for t, f, v, ts in recs]
            horizon = rng.choice([0.05, 0.2, 1.0, 5.0])
            rp, rc = slog.PrerollRing(horizon), n.PrerollRing(horizon)
            for t, f, v, ts in recs:
                assert rp.publish(t, f, v, timestamp_ns=ts) is True and rc.publish(t, f, v, ts) is True
            assert len(rp.items) == len(rc), seed
            t_from = recs[len(recs) // 2][3] + rng.randrange(-10 ** 9, 10 ** 8)
            pp, pc = os.path.join(tmp, f"r{seed}_py.aigplog"), os.path.join(tmp, f"r{seed}_cc.aigplog")
            with fixed_clock(5):
                lp = AsyncTopicLogger(pp, queue_records=1 << 16)
                # a topic the run already fixed differently: its ring records are skipped
                lp.publish("topic1", ["other"], [1.0], timestamp_ns=1)
                a = raised(lambda: rp.drain(lp, t_from))
                lp.close()
            lc = n.TopicLogger(pc, queue_records=1 << 16, created_ns=5)
            lc.publish("topic1", ["other"], [1.0], timestamp_ns=1)
            b = raised(lambda: rc.drain(lc, t_from))
            lc.close(5)
            assert a == b, (seed, a, b)
            bp, _ = split_trailer(open(pp, "rb").read())
            bc, _ = split_trailer(open(pc, "rb").read())
            assert bp == bc, seed
        # the returned (count, span)
        rp, rc = slog.PrerollRing(10.0), n.PrerollRing(10.0)
        for i in range(50):
            for r in (rp, rc):
                r.publish("a", ["x"], [float(i)], 10 ** 9 + i * 7_000_000)
                r.publish("b", ["x"], [i], 10 ** 9 + i * 7_000_000 + 1)
        lp = AsyncTopicLogger(os.path.join(tmp, "p.aigplog"))
        lc = n.TopicLogger(os.path.join(tmp, "c.aigplog"))
        for l in (lp, lc):
            l.publish("b", ["y"], [1])
        ra, rb = rp.drain(lp, 10 ** 9 + 100_000_000), rc.drain(lc, 10 ** 9 + 100_000_000)
        assert tuple(ra) == tuple(rb) and ra[0] > 0, (ra, rb)
        assert tuple(rp.drain(lp, 10 ** 12)) == tuple(rc.drain(lc, 10 ** 12)) == (0, 0.0)
        lp.close(), lc.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_run_dirs():
    tmp = tempfile.mkdtemp(prefix="log_native_")
    try:
        rng = random.Random(3)
        for trial in range(12):
            bases = [os.path.join(tmp, f"{who}{trial}", "flight logs") for who in ("py", "cc")]
            made = [[], []]
            for step in range(25):
                k = rng.randrange(8)
                name = rng.choice(["auto", "manual", "bench", "", "watch"])
                if k == 0 and step:
                    # the logs cleared off the board: the counter keeps the numbering
                    for b in bases:
                        for d in os.listdir(b):
                            shutil.rmtree(os.path.join(b, d), ignore_errors=True)
                    continue
                if k == 1:
                    stray = rng.choice(["0042_x", "0100.json", "notarun", "12345_long", "0007", "007_short"])
                    for b in bases:
                        os.makedirs(os.path.join(b, stray), exist_ok=True)
                    continue
                if k == 2 and step:
                    junk = rng.choice(["", "abc", "17\n", " 250 ", "-3"])
                    for b in bases:
                        with open(run_dirs.counter_path(b), "w") as f:
                            f.write(junk)
                    continue
                made[0].append(os.path.basename(run_dirs.make_run_dir(bases[0], name)))
                made[1].append(os.path.basename(n.make_run_dir(bases[1], name)))
                assert made[0] == made[1], (trial, step, made[0][-3:], made[1][-3:])
                assert open(run_dirs.counter_path(bases[0])).read() == open(n.counter_path(bases[1])).read()
            assert sorted(os.listdir(bases[0])) == sorted(os.listdir(bases[1]))
        for b in ("~/flightlogs", "rel/dir/", "/abs/x", "/", "a/../b"):
            assert run_dirs.counter_path(b) == n.counter_path(b), b
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Clock:
    def __init__(self, t):
        self.t = t


def session(cls, base, clock, seed, console):
    """One scripted session through a FlightLog class: (what it returned, its console)."""
    rng = random.Random(seed)
    out = []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        log = cls(base, 2.0)
        log.console = console
        out.append(("free", log.disk_free_gb() > 0, log.is_open(), log.last_pub_t, log.run_dir, log.base_dir == base))
        for flight in range(3):
            for _ in range(rng.randrange(40, 120)):
                clock.t += rng.uniform(0.0, 0.08)
                k = rng.randrange(6)
                if k == 0:
                    log.event(rng.choice(["info", "check", "verdict_at_arm", "phase", "warn", "frame_decision"]),
                              rng.choice(["PASS battery: 16.1 V", "FAIL MSP link", "WAIT_ARM  (ready)", "", "café", 3]))
                elif k == 1:
                    log.pub("est", ("px", "py", "armed"), (rng.random(), rng.random(), rng.randrange(2)), clock.t)
                elif k == 2:
                    log.pub("cmd", ("phase", "thr"), (rng.choice(["HOVER", "LAND"]), rng.random()))
                elif k == 3:
                    out.append(("pub", log.publish("camera_frame", ["frame", "pts_ns"], [rng.randrange(999), rng.randrange(10 ** 12)],
                                                   timestamp_ns=int(clock.t * 1e9) - rng.randrange(10 ** 8))))
                elif k == 4:
                    log.add("camera_started", "clock=monotonic")
                else:
                    # a topic whose fields change: counted once a run is open, kept in the ring before
                    log.pub("est", ("px", "py"), (1.0, 2.0), clock.t)
                out.append((log.last_pub_t, log.schema_errors, log.console_wants("check", "PASS x"),
                            log.console_wants("check", "FAIL x"), log.console_wants("info", "PASS x"),
                            log.console_wants("frame_decision", "{}")))
            if flight == 2:
                break
            r = log.open(rng.choice(["auto", "manual"]), clock.t - rng.uniform(0.0, 3.5))
            out.append(("open", os.path.basename(r[0]), r[1], r[2], log.is_open(), os.path.basename(log.run_dir)))
            for _ in range(rng.randrange(40, 120)):
                clock.t += rng.uniform(0.0, 0.05)
                if rng.random() < 0.3:
                    log.event("phase", f"HOVER  ({clock.t:.2f})")
                elif rng.random() < 0.1:
                    log.pub("est", ("px", "py"), (1.0, 2.0), clock.t)
                else:
                    log.pub("est", ("px", "py", "armed"), (rng.random(), float("nan"), 1), clock.t)
                out.append((log.last_pub_t, log.schema_errors))
            res = log.close({"engaged": True, "p": (1.0, 2.0), "odd": Odd(3)})
            out.append(("close", os.path.basename(res[0]), strip_stats(res[1]), list(res[1]), log.is_open(), log.run_dir))
            out.append(("close again", log.close({})))
    return out, buf.getvalue()


def test_flight_log():
    tmp = tempfile.mkdtemp(prefix="log_native_")
    real_ns = time.monotonic_ns
    real_mono = (runlog.mono, native_log.mono)
    try:
        for seed in range(8):
            for console in ("all", "problems"):
                res = []
                for cls, who in ((runlog.FlightLog, "py"), (native_log.NativeFlightLog, "cc")):
                    clock = Clock(500.0)
                    time.monotonic_ns = lambda c=clock: int(round(c.t * 1e9))
                    runlog.mono = native_log.mono = lambda c=clock: c.t
                    base = os.path.join(tmp, f"{who}{seed}{console}", "runs")
                    res.append((session(cls, base, clock, seed, console), base))
                    time.monotonic_ns = real_ns
                (ra, ca), ba = res[0]
                (rb, cb), bb = res[1]
                assert ca == cb, (seed, console, "the console differs")
                assert "frame_decision" not in ca, (seed, console, "a frame_decision reached the console (never, 2026-12-08)")
                for i, (x, y) in enumerate(zip(ra, rb)):
                    assert x == y, (seed, console, i, x, y)
                assert len(ra) == len(rb)
                runs = sorted(os.listdir(ba))
                assert runs == sorted(os.listdir(bb)) and len(runs) == 2, (runs, os.listdir(bb))
                for r in runs:
                    assert sorted(os.listdir(os.path.join(ba, r))) == sorted(os.listdir(os.path.join(bb, r))) == \
                        ["events.txt", "flight.aigplog", "meta.json"], r
                    ea = open(os.path.join(ba, r, "events.txt"), "rb").read()
                    assert ea == open(os.path.join(bb, r, "events.txt"), "rb").read() and ea, (seed, r)
                    da, ta = split_trailer(open(os.path.join(ba, r, "flight.aigplog"), "rb").read())
                    db, tb = split_trailer(open(os.path.join(bb, r, "flight.aigplog"), "rb").read())
                    assert da == db and strip_stats(ta) == strip_stats(tb), (seed, r)
                    ma = json.load(open(os.path.join(ba, r, "meta.json")))
                    mb = json.load(open(os.path.join(bb, r, "meta.json")))
                    assert list(ma) == list(mb) and list(ma["log"]) == list(mb["log"])
                    ma["log"], mb["log"] = strip_stats(ma["log"]), strip_stats(mb["log"])
                    assert ma == mb, (seed, r)
    finally:
        time.monotonic_ns = real_ns
        runlog.mono, native_log.mono = real_mono
        shutil.rmtree(tmp, ignore_errors=True)


def recorded_logs():
    logs = sorted(glob.glob(os.path.join(REPO, "regression", "baseline", "*", "runs", "*", "flight.aigplog")))
    try:
        import localcfg
        root = localcfg.flightlogs(None)
        logs += sorted(glob.glob(os.path.join(os.path.expanduser(root), "gollum", "0185_auto", "flight.aigplog")))
    except (ImportError, SystemExit, OSError):
        pass
    return logs


def test_declared_topics():
    """native/logging/topics.hpp is what the flown stack wrote: every schema in the logs at hand."""
    decl = native_log.declared_topics()
    assert set(decl) >= {"event", "est", "cmd", "course", "mapgate", "assoc", "fc_imu"}
    seen = set()
    for path in recorded_logs():
        for r in iter_records(path, on_truncated="stop"):
            if r["type"] != "schema":
                continue
            want = n.declared(r["topic"], len(r["fields"]))
            assert want is not None, f"{path}: topic {r['topic']!r} is not declared in topics.hpp"
            assert (tuple(r["fields"]), tuple(r["field_types"])) == want, (path, r["topic"], r["fields"], want)
            seen.add(r["topic"])
    if not seen and "pytest" in sys.modules:
        import pytest
        pytest.skip("no recorded log at hand (regression/baseline/*/runs is made by tools/replay/run.py baseline)")
    return sorted(seen)


TESTS = (test_pyfmt, test_logger_files, test_logger_errors, test_reader_truncated, test_ring, test_run_dirs,
         test_flight_log, test_declared_topics)


def main():
    if SKIP:
        print("SKIP", SKIP)
        return 0
    fails = 0
    for t in TESTS:
        try:
            r = t()
            print("PASS", t.__name__, f"({len(r)} topics: {', '.join(r)})" if isinstance(r, list) else "")
        except AssertionError as e:
            import traceback
            fails += 1
            where = traceback.extract_tb(e.__traceback__)[-1]
            print("FAIL", t.__name__, f"line {where.lineno}: {where.line}:", str(e)[:3000])
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
