"""The session's records, the console key poller, and the run's code provenance.

Pure move out of start_sequence.py (2026-09-20). FlightLog writes the run's
topics -- into a pre-arm ring until a run directory exists, then to disk -- and
KeyPoller reads single keys without blocking the loop. `provenance` came the same
way, from the v2 branch: it is the record of WHICH CODE a session flew, and it
belongs with the records rather than in the sequence.
"""
import collections
import json
import os
import select
import shutil
import sys
import threading
import time

from topic_log import AsyncTopicLogger

from seqlib.clock import mono

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def provenance(repo=None):
    """WHICH CODE IS THIS RUN FLYING -- the git TREE hash, whether the tree is dirty, and
    the sha256 and mtime of every compiled module in flight_client.

    Nothing recorded this before. `meta.json` and `events.txt` carry the arguments and the
    calibration and never a revision, so when the 2026-09-19 night's logs turned out to be
    impossible at every commit in the repository -- the publish gate absent AND the 3.0 px
    trust bar present, a pair that exists at no revision -- there was no way to say what
    the board had been carrying. It was a MIXED TREE: gate_detector.py from one line of
    commits and gate_corners_v2.py / _gate_v2_native.so from another, which is what two
    half-landed pushes leave behind (FIELD_TRAPS 1 and 5). Seven flights were invalidated
    by it: board_vs_checkout.md H0, "proven, and it caps the confidence of everything
    below", and item 3 of its list of what to do.

    The TREE hash and not just HEAD, because the tree is what the files are; the DIRTY
    flag, because a tree hash means nothing with uncommitted edits under it; and the .so
    hashes because a stale binary is exactly the failure that happened and no git object
    covers it (the .so are built, not committed).

    Cheap (one git call, one sha256 per .so, ~1 MB each) and run once per session. Every
    failure is caught and recorded as a reason string: a board with no git checkout still
    flies, it just says so.
    """
    repo = repo or REPO
    out = {"repo": repo, "head": None, "tree": None, "dirty": None, "branch": None,
           "modules": {}, "error": None}
    try:
        import subprocess
        def git(*args):
            r = subprocess.run(("git", "-C", repo) + args, capture_output=True,
                               text=True, timeout=10)
            if r.returncode != 0 and out["error"] is None:
                # git refusing (no checkout, "dubious ownership", no git at all) must be
                # LOUD: an empty revision that looks like a missing feature is how this
                # whole class of problem hides.
                out["error"] = "git %s: %s" % (" ".join(args),
                                               (r.stderr or "rc=%d" % r.returncode).strip()[:200])
            return r.stdout.strip()
        out["head"] = git("rev-parse", "HEAD") or None
        out["tree"] = git("rev-parse", "HEAD^{tree}") or None
        out["branch"] = git("rev-parse", "--abbrev-ref", "HEAD") or None
        if out["head"]:
            out["dirty"] = bool(git("status", "--porcelain", "--untracked-files=no"))
    except Exception as e:                                # noqa: BLE001
        out["error"] = repr(e)
    try:
        import glob as _glob
        import hashlib
        for path in sorted(_glob.glob(os.path.join(repo, "flight_client", "_*.so"))):
            try:
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                st = os.stat(path)
                out["modules"][os.path.basename(path)] = {
                    "sha256": h.hexdigest(), "bytes": st.st_size,
                    "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))}
            except OSError as e:
                out["modules"][os.path.basename(path)] = {"error": repr(e)}
    except Exception as e:                                # noqa: BLE001
        out["error"] = (out["error"] or "") + repr(e)
    return out


def provenance_line(prov):
    """`provenance()` as one console line -- short enough to read off a terminal and
    specific enough to compare against a board:
        ssh gollum 'cd ~/flight_client && git rev-parse HEAD^{tree} && md5sum _*.so'
    """
    if prov.get("tree"):
        head = "tree %s (%s %s%s)" % (prov["tree"][:12], prov.get("branch") or "?",
                                      (prov.get("head") or "")[:9],
                                      ", DIRTY" if prov.get("dirty") else "")
    else:
        head = "tree UNKNOWN (%s)" % (prov.get("error") or "no git checkout")
    mods = ", ".join("%s %s %s" % (k.split(".")[0], (v.get("sha256") or "?")[:12],
                                   v.get("mtime") or v.get("error"))
                     for k, v in sorted(prov.get("modules", {}).items())) or "none built"
    return "code: " + head + "; native " + mods

class FlightLog:
    """The session's records, written only while a flight's run is open.

    Between flights every record goes into a --preroll-s ring (sysid_logger's
    PrerollRing); at the arm a run directory is made with the logger's numbering and the
    ring is written first, so the still seconds before the arm and the preflight verdict
    are in the run. `publish` has AsyncTopicLogger's signature so the camera feeds it too.
    """

    def __init__(self, base_dir, preroll_s, echo=True):
        import sysid_logger as slog
        self.slog = slog
        self.base_dir = os.path.expanduser(base_dir)
        self.preroll_s = preroll_s
        self.echo = echo
        # --console problems (the default since 2026-09-22): a `check` or `verdict_at_arm` line
        # reaches the console only when it FAILs or WARNs. A course run echoed 22 PASS lines at
        # PREFLIGHT and 22 more at the arm, and the one FAIL sat among them. events.txt and
        # the event topic keep every line whatever this says.
        self.console = "all"
        self.ring = slog.PrerollRing(preroll_s + 1.0)
        self.lines = collections.deque()           # (t, line) for events.txt
        # re-entrant: a SIGINT handler's kill() logs from the main thread, which may be inside a
        # publish already (more often since --native-est drains the estimator's records there)
        self.lock = threading.RLock()
        self.topic = None
        self.events_f = None
        self.run_dir = None
        self.t0 = mono()
        self.last_pub_t = None
        self.schema_errors = 0

    def publish(self, topic, fields, values, timestamp_ns=None):
        ts = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        with self.lock:
            self.last_pub_t = ts / 1e9
            if self.topic is not None:
                try:
                    return self.topic.publish(topic, fields, values, timestamp_ns=ts)
                except ValueError:
                    self.schema_errors += 1
                    return False
            return self.ring.publish(topic, fields, values, timestamp_ns=ts)

    def pub(self, topic, fields, values, t=None):
        self.publish(topic, fields, values, timestamp_ns=None if t is None else int(t * 1e9))

    CHECK_KINDS = ("check", "verdict_at_arm")
    NEVER_ON_CONSOLE = ("frame_decision",)   # one per camera frame: 30 lines a second buried the phases (2026-12-08)

    def console_wants(self, kind, detail):
        """Whether a line reaches the console: never a frame_decision (events.txt and the event
        topic keep every one); under `problems`, a check only when it is not a PASS; everything
        else (phases, verdicts, info, warnings) always. topic_log.cpp FlightLog::console_wants's twin."""
        if kind in self.NEVER_ON_CONSOLE:
            return False
        if self.console != "problems" or kind not in self.CHECK_KINDS:
            return True
        return not str(detail).startswith("PASS")

    def event(self, kind, detail=""):
        t = mono()
        line = f"{t:10.3f} {kind:<14} {detail}"
        if self.echo and self.console_wants(kind, detail):
            print(line, flush=True)
        with self.lock:
            self.lines.append((t, line))
            while self.lines and t - self.lines[0][0] > self.preroll_s + 1.0:
                self.lines.popleft()
            if self.events_f is not None:
                self.events_f.write(line + "\n")
                self.events_f.flush()
        self.pub("event", ("kind", "detail"), (str(kind), str(detail)), t)

    # the camera's Events interface
    def add(self, event, detail="", t=None):
        self.event(event, detail)

    def is_open(self):
        return self.topic is not None

    def open(self, name, t_from):
        run_dir = self.slog.make_run_dir({"output": {"dir": self.base_dir, "name": name}})
        topic = AsyncTopicLogger(os.path.join(run_dir, "flight.aigplog"))
        events_f = open(os.path.join(run_dir, "events.txt"), "a", encoding="utf-8")
        with self.lock:
            n, span = self.ring.drain(topic, int(t_from * 1e9))
            for t, line in self.lines:
                if t >= t_from:
                    events_f.write(line + "\n")
            events_f.flush()
            self.topic, self.events_f, self.run_dir = topic, events_f, run_dir
        return run_dir, n, span

    def close(self, meta):
        with self.lock:
            topic, events_f, run_dir = self.topic, self.events_f, self.run_dir
            self.topic = self.events_f = self.run_dir = None
        if topic is None:
            return None
        stats = topic.close()
        meta = dict(meta, log=stats)
        with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1, default=str)
        events_f.close()
        return run_dir, stats

    def disk_free_gb(self):
        os.makedirs(self.base_dir, exist_ok=True)
        return shutil.disk_usage(self.base_dir).free / 1e9


class KeyPoller:
    """Non-blocking single keys from the console (POSIX raw mode; Windows msvcrt)."""

    def __enter__(self):
        self._win = os.name == "nt"
        self._tty = (not self._win) and sys.stdin.isatty()
        if self._tty:
            import termios
            import tty
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc):
        if self._tty:
            import termios
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def poll(self):
        if self._win:
            import msvcrt
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                return "\n" if ch == "\r" else ch
            return None
        if not self._tty:
            return None
        r, _, _ = select.select([sys.stdin], [], [], 0)
        return sys.stdin.read(1) if r else None


# ============================================================ control law ===
