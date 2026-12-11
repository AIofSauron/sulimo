"""seqlib.runlog.FlightLog in C++ (native/logging, _log_native.FlightLogCore): stage 5 of the C++
port (docs/architecture/cpp-port-and-ros2.md). start_sequence --native-log on flies it in place
of FlightLog.

What moved: the pre-roll ring (sysid_logger.PrerollRing), the .aigplog sink and its writer thread
(topic_log.AsyncTopicLogger; the file format is unchanged, byte for byte), the run directory's
numbering (run_dirs.make_run_dir), events.txt and the lines kept for the next run's pre-roll.
What stays here: the session clock (every stamp is read with mono() or time.monotonic_ns() in
this module, so the replay's virtual clock reaches it as it reaches FlightLog), the console echo
(Python's print, in order with everything else the session prints) and meta.json, which is
json.dump of the caller's dict with the sink's statistics in it.

Every topic's schema is declared once in native/logging/topics.hpp (hard spot 6 of the design);
`declared_topics()` returns that table.

Held to FlightLog by onboard/test_log_native.py (the same records through both: the files equal
byte for byte, the exporter's CSVs equal) and, with everything else, to the regression baseline
by tools/replay/run.py check --native-log.
"""
import json
import os
import time

import _log_native as _n

from seqlib.clock import mono


def declared_topics():
    """{topic: (fields, types)}: native/logging/topics.hpp, the one declaration of the log's schemas."""
    return _n.declared_topics()


class NativeFlightLog:
    """FlightLog's interface over the C++ core."""

    CHECK_KINDS = ("check", "verdict_at_arm")
    QUEUE_RECORDS = 16384              # topic_log.AsyncTopicLogger's default; the replay raises it

    def __init__(self, base_dir, preroll_s, echo=True):
        self.core = _n.FlightLogCore(os.path.expanduser(base_dir), float(preroll_s), self.QUEUE_RECORDS)
        self.echo = echo
        self.t0 = mono()

    # -- what the sequence reads ---------------------------------------------------------
    @property
    def base_dir(self):
        return self.core.base_dir

    @property
    def preroll_s(self):
        return self.core.preroll_s

    @property
    def console(self):
        return self.core.console

    @console.setter
    def console(self, v):
        self.core.console = v

    @property
    def last_pub_t(self):
        return self.core.last_pub_t

    @property
    def run_dir(self):
        return self.core.run_dir

    @property
    def schema_errors(self):
        return self.core.schema_errors

    # -- records ---------------------------------------------------------------------------
    def publish(self, topic, fields, values, timestamp_ns=None):
        ts = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        return self.core.publish(topic, fields, values, ts)

    def pub(self, topic, fields, values, t=None):
        self.publish(topic, fields, values, timestamp_ns=None if t is None else int(t * 1e9))

    def console_wants(self, kind, detail):
        return self.core.console_wants(kind, detail)

    def event(self, kind, detail=""):
        t = mono()
        if self.echo and self.console_wants(kind, detail):
            print(f"{t:10.3f} {kind:<14} {detail}", flush=True)
        self.core.event_line(t, kind, detail)
        self.pub("event", ("kind", "detail"), (str(kind), str(detail)), t)

    # the camera's Events interface
    def add(self, event, detail="", t=None):
        self.event(event, detail)

    # -- the run -----------------------------------------------------------------------------
    def is_open(self):
        return self.core.is_open()

    def open(self, name, t_from):
        return self.core.open(name, float(t_from), time.monotonic_ns())

    def close(self, meta):
        res = self.core.close(time.monotonic_ns())
        if res is None:
            return None
        run_dir, stats = res
        meta = dict(meta, log=stats)
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1, default=str)
        return run_dir, stats

    def disk_free_gb(self):
        return self.core.disk_free_gb()
