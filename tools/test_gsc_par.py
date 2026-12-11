"""test_gsc_par.py: native/gsc/test_gsc_par.cpp -- gsc_par.hpp's par_for_n and Pool (gsc::Chain::publish's parallel loop) never let an item's
exception reach a joinable std::thread, run every item, rethrow the first exception; and the copy gsc_chain.cpp had before
2026-11-12 (-DOLD_CHAIN_PAR_FOR) aborts on an exception thrown on the calling thread (std::terminate, "terminate called without an
active exception": the ml_gsc_node crash of the drone smoke tests). Needs a C++17 compiler (g++); skipped without one."""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "native", "gsc", "test_gsc_par.cpp")
CXX = shutil.which("g++")

pytestmark = pytest.mark.skipif(CXX is None or sys.platform.startswith("win"), reason="needs g++ (POSIX)")


def _build(out, *defs):
    subprocess.run([CXX, "-std=c++17", "-O1", "-pthread", "-I", os.path.join(REPO, "native", "gsc"), *defs, SRC, "-o", out],
                   check=True, capture_output=True, text=True)


def test_par_for_n_rethrows_after_joining_and_runs_every_item():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "t")
        _build(exe)
        r = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout + r.stderr
        for name in ("caller_throws", "helper_throws", "all_throw", "every_item", "after_error"):
            assert "ok " + name in r.stdout and "ok pool_" + name in r.stdout, r.stdout
        assert "ok pool_reuse" in r.stdout, r.stdout


def test_the_old_chain_loop_terminated_on_a_calling_thread_exception():
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "t_old")
        _build(exe, "-DOLD_CHAIN_PAR_FOR")
        r = subprocess.run([exe], capture_output=True, text=True, timeout=60)
        assert r.returncode != 0 and "ok caller_throws" not in r.stdout, r.stdout + r.stderr
        assert "terminate called without an active exception" in r.stderr, r.stderr
