#!/usr/bin/env python3
"""A run's rosbag2 bag as one CSV per log topic: the files onboard/export_aigplog.py writes from a
flight.aigplog, so every analysis tool reads a ROS run unchanged (stage R4 of
docs/architecture/cpp-port-and-ros2.md).

    python3 -s tools/ros2/bag_to_csv.py RUN_DIR/bag [--out RUN_DIR/csv]

The logger node writes the bag with `sink:=rosbag2`. Every message that the logger turns into a
log record is turned into the same record here, in the bag's order:

    /log/records      the record itself (est, cmd, alt, hover, course, mapgate, assoc, ...)
    /seq/events       event
    /fc/imu ...       fc_imu, fc_attitude, fc_altitude, fc_status, fc_battery, fc_rc
    /camera/frames    camera_frame

A row is `timestamp_ns, t_mono_s, sequence` and the topic's fields; the time is the message's
header stamp (the session clock), the sequence counts the records in the bag's order. The other
topics of the bag (/est/state, /seq/status, /cmd/sticks, ...) are the graph's own traffic and have
no log topic; `--all` writes each of them too, flattened, as ros_<topic>.csv.

Needs the workspace sourced (rosbag2_py and aigp_msgs).
"""
import argparse
import csv
import os
import re
import sys


def safe_name(topic):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", topic).strip("._") or "topic"


def _stamp_ns(msg):
    s = msg.header.stamp
    return int(s.sec) * 1_000_000_000 + int(s.nanosec)


def _log_record(m):
    """aigp_msgs/LogRecord -> (topic, fields, values): the kinds index the three value lists."""
    K = type(m)
    fi = ii = ti = 0
    values = []
    for k in m.kinds:
        if k == K.KIND_FLOAT:
            values.append(m.floats[fi]); fi += 1
        elif k == K.KIND_TEXT:
            values.append(m.texts[ti]); ti += 1
        elif k == K.KIND_BOOL:
            values.append(bool(m.ints[ii])); ii += 1
        else:
            values.append(int(m.ints[ii])); ii += 1
    return m.topic, list(m.fields), values


# the typed streams the logger writes as log records (logger_node.cpp)
TYPED = {
    "/seq/events": lambda m: ("event", ["kind", "detail"], [m.kind, m.detail]),
    "/fc/imu": lambda m: ("fc_imu", ["t_sent", "ax", "ay", "az", "gx", "gy", "gz"],
                          [m.t_sent, *[int(x) for x in m.acc_counts], *[int(x) for x in m.gyro_counts]]),
    "/fc/attitude": lambda m: ("fc_attitude", ["roll_deg", "pitch_deg", "yaw_deg"], [m.roll_deg, m.pitch_deg, m.yaw_deg]),
    "/fc/altitude": lambda m: ("fc_altitude", ["alt_m", "vario_mps"], [m.alt_m, m.vario_mps]),
    "/fc/status": lambda m: ("fc_status", ["armed", "mode_flags", "arming_disable_flags"],
                             [int(m.armed), int(m.mode_flags), int(m.arming_disable_flags)]),
    "/fc/battery": lambda m: ("fc_battery", ["voltage_v", "amps", "mah"], [m.voltage_v, m.amps, int(m.mah)]),
    "/fc/rc": lambda m: ("fc_rc", [f"fn{i}" for i in range(len(m.channels))], [int(c) for c in m.channels]),
    "/camera/frames": lambda m: ("camera_frame", ["frame", "pts_ns", "t_handoff_s", "dt_ms", "latency_ms"],
                                 [int(m.frame), int(m.pts_ns), m.t_handoff_s, m.dt_ms, m.latency_ms]),
}


def _flatten(msg, prefix=""):
    """Any message as (fields, values), nested messages and arrays spelled out."""
    fields, values = [], []
    for name in msg.get_fields_and_field_types():
        v = getattr(msg, name)
        if hasattr(v, "get_fields_and_field_types"):
            f, x = _flatten(v, prefix + name + ".")
            fields += f; values += x
        elif isinstance(v, (bytes, str)) or not hasattr(v, "__len__"):
            fields.append(prefix + name); values.append(v)
        else:
            fields.append(prefix + name); values.append(" ".join(str(e) for e in v))
    return fields, values


def records(bag_dir, all_topics=False):
    """(topic, fields, values, timestamp_ns) for every record of the bag, in its order."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id="sqlite3"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    while reader.has_next():
        name, data, t_bag = reader.read_next()
        msg = deserialize_message(data, types[name])
        if name == "/log/records":
            topic, fields, values = _log_record(msg)
        elif name in TYPED:
            topic, fields, values = TYPED[name](msg)
        elif all_topics:
            fields, values = _flatten(msg)
            topic = "ros_" + safe_name(name)
        else:
            continue
        yield topic, fields, values, (_stamp_ns(msg) if hasattr(msg, "header") else t_bag)


def export(bag_dir, outdir, all_topics=False):
    os.makedirs(outdir, exist_ok=True)
    writers, counts = {}, {}
    try:
        for seq, (topic, fields, values, t_ns) in enumerate(records(bag_dir, all_topics), 1):
            if topic not in writers:
                fh = open(os.path.join(outdir, safe_name(topic) + ".csv"), "w", newline="", encoding="utf-8")
                w = csv.writer(fh)
                w.writerow(["timestamp_ns", "t_mono_s", "sequence"] + fields)
                writers[topic] = (fh, w)
                counts[topic] = 0
            writers[topic][1].writerow([t_ns, f"{t_ns / 1e9:.9f}", seq] + values)
            counts[topic] += 1
    finally:
        for fh, _ in writers.values():
            fh.close()
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", help="the bag directory (RUN_DIR/bag)")
    ap.add_argument("--out", help="output directory (default: <bag>/../csv)")
    ap.add_argument("--all", action="store_true", help="also every other topic of the bag, as ros_<topic>.csv")
    a = ap.parse_args(argv)
    bag = os.path.abspath(a.bag)
    outdir = a.out or os.path.join(os.path.dirname(bag), "csv")
    counts = export(bag, outdir, a.all)
    print(f"exported {sum(counts.values())} records across {len(counts)} topic(s) to {outdir}")
    for topic in sorted(counts):
        print(f"  {topic}: {counts[topic]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
