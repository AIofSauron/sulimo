#!/usr/bin/env python3
"""Show a solved course map (gate_slam.py --out map.json) as a web page.

    python tools/slam/show_map.py map.json             writes map.html beside it and opens it
    python tools/slam/show_map.py map.json --no-open   only writes it

The page is one file with nothing to fetch, so it opens at the course with no internet and can be sent to someone as it is. Standard library only.
"""
import argparse
import json
import math
import sys
import webbrowser
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent / "map_view.html"
MARK = "__MAP_DATA__"


def _finite(v):
    """A singular solve can leave a NaN sigma, which Python writes and a browser's JSON.parse refuses."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_finite(x) for x in v]
    return v


def page(m):
    """The whole page for a map, the dict gate_slam.to_map writes."""
    if not isinstance(m, dict) or not isinstance(m.get("gates"), list):
        raise ValueError("not a solved map: it has no list of gates")
    # `<` escaped so nothing in the data, a run's path for one, can close the script block it sits in
    data = json.dumps(_finite(m), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace(MARK, data, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("map", help="the JSON gate_slam.py --out wrote")
    ap.add_argument("--out", default=None, help="the page to write; default the map's name with .html")
    ap.add_argument("--no-open", action="store_true", help="write the page and leave the browser alone")
    a = ap.parse_args()
    src = Path(a.map)
    try:
        html = page(json.loads(src.read_text(encoding="utf-8")))
    except (OSError, ValueError) as e:
        sys.exit(f"{src}: {e}")
    out = Path(a.out) if a.out else src.with_suffix(".html")
    out.write_text(html, encoding="utf-8")
    print(f"map page: {out}")
    if not a.no_open and not webbrowser.open(out.resolve().as_uri()):
        print("no browser opened here: open that file by hand")


if __name__ == "__main__":
    main()
