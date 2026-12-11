"""The committed isolation slots of simulator runs (tools/ros2/sim_isolation.yaml): `--slot NAME` selects one."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "sim_isolation.yaml")


def _load():
    import yaml
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _expand(entries, with_domain):
    out = {}
    for e in entries or []:
        for n in range(int(e["first"]), int(e["last"]) + 1):
            d = dict(gz_partition=f"{e['prefix']}_{n}", fastdds_profiles_file=e.get("fastdds_profiles_file", ""))
            if with_domain:
                d["domain_id"] = n
            out[f"{e['prefix']}{n}"] = d
    return out


def slot(name):
    """{domain_id, gz_partition, fastdds_profiles_file (repo-relative or ""), source} of a ROS-and-gz slot; SystemExit when it is not committed"""
    s = _expand(_load().get("slots"), True)
    if name not in s:
        raise SystemExit(f"--slot {name}: not a slot of {os.path.relpath(CONFIG)} (sim40..sim89, slot250..slot259)")
    return dict(s[name], source=f"{os.path.relpath(CONFIG, os.path.dirname(os.path.dirname(HERE)))} slot {name}")


def gz_partition(name):
    """the gz-transport partition of an offline tool's slot (render0..render31); SystemExit when it is not committed"""
    s = _expand(_load().get("gz_partitions"), False)
    if name not in s:
        raise SystemExit(f"--slot {name}: not a slot of {os.path.relpath(CONFIG)} (render0..render31)")
    return s[name]["gz_partition"]
