"""A session's output as canonical files: what the baseline stores and what a check compares.

Every record the sequence publishes through FlightLog (the pre-arm ring included, and sessions
that never open a run) is captured in memory by run.py, then written one gzip'd CSV per topic:

    <topic>.csv.gz     t_ns, sequence, then the topic's fields; floats as repr (17 digits,
                       exact), so equal files mean bit-identical numbers
    flights.json       per closed run: engaged, handback, killed, land and end reasons, armed
                       time, the verdict, the poller's counters
    MANIFEST.json      per file: rows and the sha256 of the UNCOMPRESSED text, and the case

Text that names the machine rather than the flight is normalised: the output and repository
paths, the flight-log root, the free disk space, the detector worker's pid, and the code-provenance line (its tree hash changes every commit).
gzip is written with mtime 0, so the same content gives the same bytes.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re


def _cell(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return repr(v) if math.isfinite(v) else ("nan" if v != v else ("inf" if v > 0 else "-inf"))
    return v


class Normaliser:
    def __init__(self, replacements):
        # longest first, so a path inside another is replaced by its own name
        self.rep = sorted(((os.path.normpath(k), v) for k, v in replacements.items() if k),
                          key=lambda kv: -len(kv[0]))

    def text(self, s):
        if not isinstance(s, str):
            return s
        if s.startswith("code: "):
            return "code: <provenance>"
        for k, v in self.rep:
            s = s.replace(k, v)
            s = s.replace(k.replace(os.sep, "/"), v)
        s = re.sub(r"\b\d+(\.\d+)? GB free\b", "<n> GB free", s)
        s = re.sub(r"\bpid \d+", "pid <n>", s)            # the detector worker's process id
        return s


def write(out, records, flights, norm, skip_topics=(), case=None):
    """records: [(topic, fields, values, t_ns)] in publish order."""
    os.makedirs(out, exist_ok=True)
    by_topic, fields_of = {}, {}
    for topic, fields, values, ts in records:
        if topic in skip_topics:
            continue
        rows = by_topic.setdefault(topic, [])
        fields_of.setdefault(topic, tuple(fields))
        rows.append([ts, len(rows) + 1] + [_cell(norm.text(v)) for v in values])
    manifest = {"case": case, "files": {}}
    for topic in sorted(by_topic):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["t_ns", "sequence"] + list(fields_of[topic]))
        w.writerows(by_topic[topic])
        text = buf.getvalue().encode("utf-8")
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", topic) + ".csv.gz"
        with open(os.path.join(out, name), "wb") as fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
                gz.write(text)
        manifest["files"][name] = {"rows": len(by_topic[topic]), "sha256": hashlib.sha256(text).hexdigest()}
    keep = ("engaged", "handback", "killed", "land_reason", "end_reason", "armed_s", "verdict", "poller",
            "estimator_predict_max_ms", "boxes", "have_baro", "override_config", "camera_pitch")
    fl = [{k: f.get(k) for k in keep} for f in flights]
    text = json.dumps(fl, indent=1, sort_keys=True, default=repr)
    text = norm.text(text) if isinstance(text, str) else text
    with open(os.path.join(out, "flights.json"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
    manifest["files"]["flights.json"] = {"rows": len(fl), "sha256": hashlib.sha256((text + "\n").encode()).hexdigest()}
    with open(os.path.join(out, "MANIFEST.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return manifest


def _rows(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
            return list(csv.reader(fh))
    with open(path, encoding="utf-8") as fh:
        return [[line.rstrip("\n")] for line in fh]


def compare(base, new):
    """[(file, what)] for every file whose content differs; empty when identical."""
    mb = json.load(open(os.path.join(base, "MANIFEST.json"), encoding="utf-8"))["files"]
    mn = json.load(open(os.path.join(new, "MANIFEST.json"), encoding="utf-8"))["files"]
    diffs = []
    for name in sorted(set(mb) | set(mn)):
        if name not in mn:
            diffs.append((name, "missing from the new run"))
            continue
        if name not in mb:
            diffs.append((name, "not in the baseline"))
            continue
        if mb[name]["sha256"] == mn[name]["sha256"]:
            continue
        a, b = _rows(os.path.join(base, name)), _rows(os.path.join(new, name))
        where = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        if where < min(len(a), len(b)):
            hdr = a[0]
            cols = [hdr[j] if j < len(hdr) else str(j) for j, (x, y) in enumerate(zip(a[where], b[where])) if x != y]
            diffs.append((name, f"rows {len(a) - 1} vs {len(b) - 1}; first difference at row {where}, "
                                f"columns {cols[:6]}: {a[where][:4]} vs {b[where][:4]}"))
        else:
            diffs.append((name, f"rows {len(a) - 1} vs {len(b) - 1}, equal up to the shorter"))
    return diffs
