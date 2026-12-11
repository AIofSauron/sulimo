"""The wiki's generated pages match the source they are generated from (tools/gen_docs.py --check).

Why this file exists. The wiki (mkdocs.yml, docs/) carries pages written by tools/gen_docs.py
from flight_client/params.yaml, onboard/autonomy.yaml and the test files. There is no CI, so this suite is the only thing that notices a params.yaml
edit that nobody regenerated: the page would go on showing the old default. The fix is always
the same -- `python tools/gen_docs.py` and commit the pages with the change.

A subprocess, not an import: the generator imports params and seqlib.args, and must not share
this process's overrides (conftest sets AIGP_DRONE) or leave its own behind.
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(REPO, "tools", "gen_docs.py")


def test_generated_pages_match_the_source():
    r = subprocess.run([sys.executable, GEN, "--check"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, (
        "the wiki's generated pages are stale -- run `python tools/gen_docs.py` and commit:\n"
        + r.stdout + r.stderr)


if __name__ == "__main__":
    test_generated_pages_match_the_source()
    print("PASS: generated pages match the source")
