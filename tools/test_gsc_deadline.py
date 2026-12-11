"""test_gsc_deadline.py: native/gsc/test_gsc_deadline.cpp -- frame_deadline_ms in GSC's chain (gsc_deadline.hpp's GroupCut, the loop
gsc::Chain::publish runs its groups through) on simulated late frames: it publishes by the deadline (one item in flight), only whole
groups, every near (< 6 m) group and the one with the most cells always, the far ones dropped and counted; a frame of near groups overruns rather than
drop one; the order is protected, longest-dropped, most cells; the far groups rotate (none starves over busy frames); the
next frames admit only what fits; no deadline runs every group in the group order. Also native/common/frame_deadline.hpp (the budget cap, the reserve, the camera-frame gaps). Needs a C++17 compiler
(g++); skipped without one."""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "native", "gsc", "test_gsc_deadline.cpp")
CXX = shutil.which("g++")

pytestmark = pytest.mark.skipif(CXX is None or sys.platform.startswith("win"), reason="needs g++ (POSIX)")


def test_a_late_gsc_frame_publishes_whole_groups_by_the_deadline_never_a_near_one():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "t")
        subprocess.run([CXX, "-std=c++17", "-O1", "-pthread", "-I", os.path.join(REPO, "native", "gsc"), SRC, "-o", exe],
                       check=True, capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        for name in ("late_frame_partial", "order", "protected_overrun", "admission", "aging", "minimum_one", "off_every_group", "common"):
            assert "ok " + name in r.stdout, r.stdout
