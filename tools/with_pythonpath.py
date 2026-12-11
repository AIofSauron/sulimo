"""Run a Python script (or a module, -m) as __main__ with extra directories first on sys.path: what PYTHONPATH=... did, without
an environment variable (no code in this repository reads or sets one: tools/test_no_environment.py).

    python3 -s tools/with_pythonpath.py /opt/ort116:/opt/trt103 SCRIPT.py [ARGS...]
    python tools/with_pythonpath.py "flight_client;onboard;onboard/msp" -m pytest -q flight_client/test_eskf15.py

PATHS is `:`- or `;`-separated (a drive letter's colon, C:/..., is kept).
"""
import os
import re
import runpy
import sys

if len(sys.argv) < 3 or (sys.argv[2] == "-m" and len(sys.argv) < 4):
    raise SystemExit(__doc__)
paths = [os.path.abspath(p) for p in re.split(r";|:(?![/\\])", sys.argv[1]) if p]
if sys.argv[2] == "-m":
    module = sys.argv[3]
    sys.argv = [module] + sys.argv[4:]
    sys.path[0:1] = [os.getcwd()] + paths
    runpy.run_module(module, run_name="__main__", alter_sys=True)
else:
    script = sys.argv[2]
    sys.argv = sys.argv[2:]
    sys.path[0:1] = [os.path.dirname(os.path.abspath(script))] + paths
    runpy.run_path(script, run_name="__main__")
