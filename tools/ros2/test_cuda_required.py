"""The flight build refuses to configure without CUDA (Neel 2026-11-17: "Can it instead fail if it can't find the cuda? That sounds
like it's going to silently pass over a core feature"). aigp_core with AIGP_CORE_CUDA ON (the default) and no nvcc is a configure
ERROR naming the switch; the CPU stub is built only on an explicit -DAIGP_CORE_CUDA=OFF, with a loud warning. Configure-only (no
compile), in a scratch build directory, with ROS's own setup script sourced for ament_cmake (the only way ROS finds its packages).

    python3 -m pytest -q tools/ros2/test_cuda_required.py
"""
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CORE = os.path.join(REPO, "ros2_ws", "src", "aigp_core")
ROS = "/opt/ros/humble/setup.bash"

pytestmark = pytest.mark.skipif(not (os.path.exists(ROS) and shutil.which("cmake") and shutil.which("bash")),
                                reason=f"needs ROS 2 Humble ({ROS}) and cmake: the configure step of the ROS workspace")


def configure(build, *defs):
    cmd = f"source {ROS} && cmake -S '{CORE}' -B '{build}' " + " ".join(defs)
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def test_no_nvcc_is_a_configure_error(tmp_path):
    rc, out = configure(tmp_path / "b", "-DAIGP_CORE_NVCC=/nonexistent/cuda/bin/nvcc")
    assert rc != 0, out[-2000:]
    flat = " ".join(out.split())
    assert "AIGP_CORE_CUDA is ON (the default) but nvcc was not found" in flat and "-DAIGP_CORE_CUDA=OFF" in flat, out[-2000:]


def test_the_stub_only_on_purpose_and_loudly(tmp_path):
    rc, out = configure(tmp_path / "b", "-DAIGP_CORE_CUDA=OFF")
    assert rc == 0, out[-2000:]
    flat = " ".join(out.split())                         # CMake wraps a warning's lines
    assert "V3's GPU stages are NOT built (the CPU stub)" in flat and "CMake Warning" in out, out[-2000:]


def test_the_architectures_are_the_orin_and_the_laptop(tmp_path):
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    if not nvcc:
        pytest.skip("no nvcc on this machine (the configure error above is the build's answer)")
    rc, out = configure(tmp_path / "b")
    assert rc == 0, out[-2000:]
    assert "arch=compute_87,code=sm_87" in out and "arch=compute_89,code=sm_89" in out, out[-2000:]
    rc, out = configure(tmp_path / "c", "-DAIGP_CORE_CUDA_ARCH=native")      # an older cache's value is replaced, not used
    assert rc == 0 and "replaced by '87 89'" in out, out[-2000:]
