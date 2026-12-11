"""Start `gz sim` for the offline Gazebo tools (render_poses, validate_sim_camera, gz_show, gz_slam_show): the ONE place in tools/
where a child is given an environment (tools/test_no_environment.py's child-process rule), and only the values of the committed file
tools/ros2/gz_child.yaml, which its third-party reader takes from a variable alone:

  gpu        MESA_D3D12_DEFAULT_ADAPTER_NAME: Mesa's D3D12 driver (Gazebo's renderer under WSL) picks its Windows adapter from this
             variable only. The value is the file's; a caller that names another GPU is refused (edit the file, and the change is a commit).

  partition  GZ_PARTITION: gz sim 8 has no option for gz-transport's partition and builds its transport nodes with the default options,
             which read it from this variable only. The value is a COMMITTED slot's of tools/ros2/sim_isolation.yaml (`gz_partitions`:
             render0 .. render31): a tool names the slot with `--slot` (it selects among committed values; default: no partition), and
             this process's own gz-transport node is put in the same partition as an option (node(slot)), not by a variable.

The child's environment is EXACTLY these variables and nothing else -- not this process's environment plus them -- and it is printed
when the child starts.
"""
import os
import subprocess
import sys

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gz_child.yaml")


def config():
    """the committed child environment settings: {gpu}"""
    import yaml
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def popen(cmd, gpu=None, partition=None, **kw):
    """subprocess.Popen(cmd, **kw) for a gz sim command line. `gpu`: accepted only when it is the committed file's. `partition`: the
    NAME of a committed slot (render0..render31), None for gz's default partition"""
    cfg = config()
    if gpu and gpu != cfg["gpu"]:
        raise SystemExit(f"gz_child: --gpu {gpu}: the GPU is the committed {os.path.relpath(CONFIG)}'s ({cfg['gpu']}); edit that file")
    env = {"MESA_D3D12_DEFAULT_ADAPTER_NAME": cfg["gpu"]}
    if partition:
        env["GZ_PARTITION"] = _partition(partition)
    print(f"[gz_child] gz child environment (from {os.path.relpath(CONFIG)} and tools/ros2/sim_isolation.yaml): {env}", file=sys.stderr, flush=True)
    return subprocess.Popen(cmd, env=env, **kw)


def _partition(slot):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sim_isolation
    return sim_isolation.gz_partition(slot)


def node(partition=None):
    """a gz-transport node of this process, in the committed slot's partition when given (NodeOptions: no variable)"""
    from gz.transport13 import Node, NodeOptions
    if not partition:
        return Node()
    o = NodeOptions()
    o.partition = _partition(partition)
    return Node(o)
