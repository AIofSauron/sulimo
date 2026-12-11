"""test_stale_engine_warning.py: aigp_nodes/sha256.hpp's stale_engine_warning, the launch check of gsc_node and the main net
(ml_setup.hpp). Warn only, never rebuild (Neel 2026-12-08): silent when the engine's sidecar (ENGINE.json) records the ONNX's
sha256; a warning naming both sha256s when it records another, null, nothing or there is no sidecar. Needs g++; skipped without."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INC = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "include")
CXX = shutil.which("g++")

pytestmark = pytest.mark.skipif(CXX is None or sys.platform.startswith("win"), reason="needs g++ (POSIX)")

MAIN = r"""
#include <iostream>
#include "aigp_nodes/sha256.hpp"
int main(int, char** argv) { std::cout << aigp::stale_engine_warning(argv[1], argv[2]); return 0; }
"""


@pytest.fixture(scope="module")
def check():
    with tempfile.TemporaryDirectory() as d:
        src, exe = os.path.join(d, "main.cpp"), os.path.join(d, "t")
        with open(src, "w") as f:
            f.write(MAIN)
        subprocess.run([CXX, "-std=c++17", "-O1", "-I", INC, src, "-o", exe], check=True, capture_output=True, text=True)
        onnx, engine = os.path.join(d, "m.onnx"), os.path.join(d, "m.engine")
        with open(onnx, "wb") as f:
            f.write(b"graph bytes")
        with open(engine, "wb") as f:
            f.write(b"engine bytes")
        sha = hashlib.sha256(b"graph bytes").hexdigest()

        def run(sidecar):
            if os.path.exists(engine + ".json"):
                os.remove(engine + ".json")
            if sidecar is not None:
                with open(engine + ".json", "w") as f:
                    f.write(sidecar)
            return subprocess.run([exe, engine, onnx], capture_output=True, text=True, timeout=30, check=True).stdout
        yield run, sha


def test_silent_when_the_sidecar_records_this_onnx(check):
    run, sha = check
    assert run(json.dumps({"sha256": "e" * 64, "onnx": "m.onnx", "onnx_sha256": sha}, indent=1)) == ""   # net_engine.py's format
    assert run('{\n "sha256": "%s",\n "onnx": "m.onnx",\n "onnx_sha256": "%s"\n}' % ("e" * 64, sha)) == ""   # gsc_node's


def test_warns_with_both_shas_on_another_onnx(check):
    run, sha = check
    out = run(json.dumps({"onnx_sha256": "a" * 64}))
    assert "STALE ENGINE" in out and "a" * 64 in out and sha in out and "get-the-models.md" in out, out


@pytest.mark.parametrize("sidecar", [None, "{}", '{"onnx_sha256": null}'])
def test_warns_when_nothing_is_recorded(check, sidecar):
    run, sha = check
    out = run(sidecar)
    assert "STALE ENGINE" in out and "sha256 none" in out and sha in out, out
