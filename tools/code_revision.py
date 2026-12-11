#!/usr/bin/env python3
"""The code revision stamp `sync-drone.sh push` sends to the board as ~/code_revision.json.

The board is not a git checkout (a push copies files), so a flight there cannot ask git which code it flew. The push computes the
answer on the laptop, where the checkout is, and sends it with the files: the commit, the tree, the branch, the sha256 of the
uncommitted edits (`diff_sha256`: a push from a dirty tree is dirty, and says which files), the checkout the push came from and
when. onboard/seqlib/launch_record.py code_record() reads it when the repository it is asked about has no git.

    python3 -s tools/code_revision.py --out FILE
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "onboard"))
from seqlib import launch_record as lr  # noqa: E402


def stamp(repo=REPO):
    rec = lr.code_record(repo)
    rec.pop("modules", None)                     # the board's modules are built there: code_record hashes them where they are
    rec.update(stamp="code_revision.json", written_by="sync-drone.sh push (tools/code_revision.py)", pushed_from=os.path.abspath(repo),
               pushed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec = stamp()
    if rec.get("error") or not rec.get("head"):
        print(f"code_revision: git could not say which code this is: {rec.get('error')}", file=sys.stderr)
        return 1
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    print(f"code_revision: {rec['head'][:10]} tree {rec['tree'][:10]} {'DIRTY (' + str(len(rec['changed_files'])) + ' changed, ' + str(len(rec['untracked'])) + ' untracked)' if rec['dirty'] else 'clean'} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
