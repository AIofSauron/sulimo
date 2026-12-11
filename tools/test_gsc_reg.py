"""test_gsc_reg.py: native/gsc/test_gsc_reg.cpp -- the amodal registration term of GSC's published centre covariance
(native/gsc/gsc_reg.hpp, 2026-11-20): nothing for a full view; for a gate cut by the picture's edge REG_K f_out r^2 / f in the gate's
own plane and nothing along its normal; a gate behind the camera or past the field of view counts as out of the picture. Needs g++
and Eigen (eigen3); skipped without them."""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "native", "gsc", "test_gsc_reg.cpp")
CXX = shutil.which("g++")
EIGEN = next((d for d in ("/usr/include/eigen3", "/usr/local/include/eigen3") if os.path.isdir(d)), None)

pytestmark = pytest.mark.skipif(CXX is None or EIGEN is None or sys.platform.startswith("win"), reason="needs g++ and Eigen (POSIX)")


def test_registration_term_only_on_cut_gates_in_the_gate_plane():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "t")
        subprocess.run([CXX, "-std=c++17", "-O1", "-I", os.path.join(REPO, "native", "gsc"), "-I", EIGEN, SRC, "-o", exe],
                       check=True, capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        for name in ("full_view", "cut_view", "monotone", "out_of_view"):
            assert "ok " + name in r.stdout, r.stdout
