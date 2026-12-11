"""Where a simulator run's files are, for the scorers in this folder (gates.py, track.py, seq_check.py, ...).

Each scorer reads run RUN's files under ROOT: ROOT/runs/RUN/ (the stack's --runs-dir), and beside it
ROOT/truth_RUN.csv, ROOT/truth_RUN.motors.csv (rec_truth.py) and ROOT/stage_RUN.csv. ROOT is `--root DIR` anywhere on
the scorer's command line, taken off it before the scorer reads its own arguments; without it, the home folder (where
the old runner, full.sh, put them). No environment variable is read. tools/scenario.py passes --root for the runs it flies.

    seq_check.py 0106_auto                          # ~/runs/0106_auto, ~/truth_0106_auto.csv
    seq_check.py 0003_auto --root ~/aigp_results/course_gazebo/20261111_1050/attempt_01
"""
import os
import sys


def root(argv=None):
    """ROOT, and `--root DIR` removed from argv (sys.argv by default)."""
    argv = sys.argv if argv is None else argv
    if "--root" not in argv:
        return os.path.expanduser("~")
    i = argv.index("--root")
    if i + 1 >= len(argv):
        sys.exit("--root needs a directory")
    d = argv[i + 1]
    del argv[i:i + 2]
    return os.path.abspath(os.path.expanduser(d))


def course_map(root_dir):
    """The course map the run's WORLD was built from, the truth the scorers judge against: ROOT/world_map.json when the run had one
    (tools/scenario.py copies a scenario's `sim: world_map:` there, the moved course a walked map is tested on), else PQ1's survey."""
    p = os.path.join(root_dir, "world_map.json")
    if os.path.isfile(p):
        return p
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "flight_client", "course_map_pq1.json")
