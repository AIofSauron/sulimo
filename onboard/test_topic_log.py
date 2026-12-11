#!/usr/bin/env python3
"""Unit checks for topic_log.py, the binary flight log. No hardware, any OS.

    python3 test_topic_log.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import topic_log
from topic_log import AsyncTopicLogger, iter_records

fails = []


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(label)


tmp = tempfile.mkdtemp(prefix="topic_log_test_")

# 1. round trip of every field type ----------------------------------------------------------
path = os.path.join(tmp, "roundtrip.aigplog")
log = AsyncTopicLogger(path, queue_records=64, flush_every_s=0.05, fsync_every_s=0.1)
fields = ["b", "i", "f", "s", "n"]
chk(log.publish("mixed", fields, [True, 7, 1.5, "x", None], timestamp_ns=1000), "publish accepted")
chk(log.publish("mixed", fields, [False, -3, float("nan"), "yz", "later"]), "second record accepted")
chk(log.publish("event", ["event", "detail"], ["armed", ""]), "second topic accepted")
try:
    log.publish("mixed", ["b", "i"], [True, 1])
    chk(False, "changed fields raise ValueError")
except ValueError:
    chk(True, "changed fields raise ValueError")
stats = log.close()
chk(stats["written_records"] == stats["accepted_records"] == 3 and not stats["dropped_records"],
    "trailer: written == accepted == 3, nothing dropped", stats)
chk(stats["writer_error"] is None and stats["write_errors"] == 0, "no writer errors")

records = list(iter_records(path))
schemas = [r for r in records if r["type"] == "schema"]
data = [r for r in records if r["type"] == "data"]
trailer = [r for r in records if r["type"] == "stats"]
mixed = next(s for s in schemas if s["topic"] == "mixed")
chk(mixed["field_types"] == ["bool", "int64", "float64", "text", "text"], "schema types inferred from the first record", mixed["field_types"])
m = [r for r in data if r["topic"] == "mixed"]
chk(m[0]["values"] == [True, 7, 1.5, "x", ""] and m[0]["timestamp_ns"] == 1000, "first record: values and explicit timestamp", m[0])
chk(m[1]["values"][0] is False and m[1]["values"][1] == -3 and m[1]["values"][2] != m[1]["values"][2]
    and m[1]["values"][3:] == ["yz", "later"], "second record: bool, negative int, NaN float, text", m[1]["values"])
chk([r["sequence"] for r in m] == [1, 2], "sequences start at 1 per topic")
chk(m[1]["timestamp_ns"] > 0 and m[1]["timestamp_ns"] != 1000, "default timestamp is monotonic_ns")
chk(len(trailer) == 1 and trailer[0]["stats"]["written_records"] == 3, "trailer parses from the file")
chk(iter_records is topic_log.iter_records and log.stats()["format"] == "aigplog", "public reader and stats format")

# 2. a full queue drops, counts, and leaves a sequence gap ----------------------------------------
path2 = os.path.join(tmp, "drops.aigplog")
log2 = AsyncTopicLogger(path2, queue_records=2)
# Stall the writer by making the queue's get wait on something we control: simplest is to
# fill the queue faster than the writer thread can wake, so publish in a tight loop.
accepted = sum(1 for _ in range(500) if log2.publish("burst", ["k"], [1]))
stats2 = log2.close()
dropped = sum(stats2["dropped_records"].values())
chk(dropped > 0, "tight publish loop into a 2-deep queue drops records", f"{accepted} accepted, {dropped} dropped")
chk(accepted + dropped == 500 and stats2["written_records"] == accepted, "accepted + dropped == published; written == accepted", stats2)
seqs = [r["sequence"] for r in iter_records(path2) if r["type"] == "data"]
chk(len(seqs) == accepted and len(set(range(1, 501)) - set(seqs)) == dropped, "sequence gaps equal the drop count")
chk(all(b > a for a, b in zip(seqs, seqs[1:])), "sequences strictly increasing in the file")

# 3. publish after close is refused, not an error ------------------------------------------------
chk(log2.publish("burst", ["k"], [1]) is False, "publish after close returns False")

# 4. a truncated file raises instead of inventing records ----------------------------------------
cut = os.path.join(tmp, "cut.aigplog")
with open(path, "rb") as src, open(cut, "wb") as dst:
    dst.write(src.read()[:-7])
try:
    list(iter_records(cut))
    chk(False, "truncated file raises ValueError")
except ValueError:
    chk(True, "truncated file raises ValueError")
recs = list(iter_records(cut, on_truncated="stop"))
chk(recs[-1]["type"] == "truncated" and recs[-1]["records"] == len(recs) - 1 and not any(r["type"] == "stats" for r in recs),
    "on_truncated='stop': earlier records kept, one truncated record at the end, no trailer", recs[-1])
chk([r for r in recs if r["type"] == "data"][0] == [r for r in records if r["type"] == "data"][0],
    "on_truncated='stop': the surviving data records are intact")
import export_aigplog
out_dir = os.path.join(tmp, "cut_csv")
rc = export_aigplog.main([cut, "--out", out_dir])
chk(rc == 0 and os.path.exists(os.path.join(out_dir, "mixed.csv")), "export of a cut log exits 0 and writes what it has")

print()
if fails:
    print("FAILURES:", ", ".join(fails))
    sys.exit(1)
print("ALL PASS")
