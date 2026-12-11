"""Run numbering for everything written under ~/flightlogs.

The Jetsons have no RTC: the wall clock restarts at the same fake time on every boot, so a
timestamp in a name repeats across boots and sorts wrongly. Names are `NNNN_<what>` instead,
and NNNN never restarts: the last number used is kept beside the log directory (for
~/flightlogs, in ~/.flightlogs_counter), so clearing the logs off the board does not reuse
numbers already on the laptop. The next number is 1 + the larger of that counter and the
highest NNNN_ entry still in the directory.

    run_dir = run_dirs.make_run_dir("~/flightlogs", "auto")      # ~/flightlogs/0023_auto/
    path = run_dirs.next_run_path("~/flightlogs", "override_check", ".json")
"""
import os
import re

NUM_RE = re.compile(r"^(\d{4})(?:_|\.|$)")


def counter_path(base):
    base = os.path.abspath(os.path.expanduser(base)).rstrip(os.sep)
    return os.path.join(os.path.dirname(base), "." + os.path.basename(base) + "_counter")


def _read_counter(base):
    try:
        with open(counter_path(base), encoding="utf-8") as f:
            return int(f.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def _write_counter(base, n):
    path = counter_path(base)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(f"{n}\n")
        os.replace(tmp, path)
    except OSError:
        pass              # numbering still follows the directory contents


def highest_in(base):
    highest = 0
    for d in os.listdir(base):
        m = NUM_RE.match(d)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest


def _claim(base, name, ext, make_dir):
    base = os.path.expanduser(base)
    os.makedirs(base, exist_ok=True)
    n = max(_read_counter(base), highest_in(base)) + 1
    while True:
        stem = f"{n:04d}" + (f"_{name}" if name else "")
        path = os.path.join(base, stem + ext)
        taken = any(NUM_RE.match(d) and int(NUM_RE.match(d).group(1)) == n for d in os.listdir(base))
        if not taken:
            try:
                if make_dir:
                    os.makedirs(path)
                else:
                    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                break
            except FileExistsError:
                pass
        n += 1
    _write_counter(base, n)
    return path


def make_run_dir(base, name=""):
    """Create and return base/NNNN[_name]/."""
    return _claim(base, name, "", True)


def next_run_path(base, name, ext):
    """Create (empty) and return base/NNNN_name<ext>, a numbered single file."""
    return _claim(base, name, ext, False)
