#!/usr/bin/env python3
"""The fast checks to run before a commit. It prints each check before running it and stops at the first that fails.

    python3 tools/check_fast.py        (the `aigp` env or WSL: gen_docs.py needs pyserial, the tests pytest; no options)

1. courses/: every file a course.json records (map, fusion maps, knots, walk) and every se3 table of its table manifest holds
   the recorded sha256 (onboard/seqlib/course.py, what a launch checks for the one table it flies). The tests do it for PQ1
   only: with a hash edited in the venue course's course.json, test_course.py, test_tilt_tables.py and test_run_file.py passed
   (2026-12-09).
2. tools/fetch_models.sh --verify-only: every installed model and support file against the newest manifest (models/ is made by
   tools/fetch_models.sh; a video that is on Drive only may be absent).
3. tools/test_models_readme.py, tools/test_model_manifest.py: the recommended models are named the same everywhere.
4. tools/test_no_environment.py: nothing in the tree reads or sets an environment variable.
5. tools/gen_docs.py --check: the generated wiki pages are current.

Not here: `mkdocs build` (docs/contributing.md). It needs the wiki's packages, which the Python that runs the tests may not have.
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "onboard"))
from seqlib import course      # noqa: E402


def recorded(x):
    """every {file, sha256} in a course definition"""
    if isinstance(x, dict):
        if "file" in x and "sha256" in x:
            yield x
        for v in x.values():
            yield from recorded(v)


def course_hashes():
    n = 0
    for name in course.names():
        c = course.load(name)
        files = list(recorded(c))
        for e in files:
            course.verify_file(c, e, "file")
        man = course.manifest(c)
        folder = os.path.dirname(man["pattern"])
        tables = [e["file"] for e in man["tables"].values()] + [f for sec in ("paced", "legacy") for f in man.get(sec) or {}]
        for f in tables:
            course.check_table(c, os.path.join(folder, f), None)
        n += len(files) + len(tables)
    return n


print("courses/: every file against its course.json and its table manifest", flush=True)
try:
    print(f"{course_hashes()} files hold their recorded sha256", flush=True)
except course.CourseError as e:
    sys.exit(f"check_fast FAILED: {e}")
PYTEST = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
for cmd in (["bash", "tools/fetch_models.sh", "--verify-only"],
            PYTEST + ["tools/test_models_readme.py", "tools/test_model_manifest.py"],
            PYTEST + ["tools/test_no_environment.py"],
            ["python", "tools/gen_docs.py", "--check"]):
    print(" ".join(cmd), flush=True)
    if subprocess.call([sys.executable if cmd[0] == "python" else cmd[0]] + cmd[1:], cwd=REPO):
        sys.exit("check_fast FAILED: " + " ".join(cmd))
print("check_fast: all passed")
