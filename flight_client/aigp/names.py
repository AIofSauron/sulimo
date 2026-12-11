#!/usr/bin/env python3
"""Print the legal names for a mode, one per line. stdlib only -- the launcher ./run ran
this on whichever laptop python it found (FIELD_TRAPS section 9), until it was removed on 2026-12-08.

    python3 flight_client/aigp/names.py yaw
    python3 flight_client/aigp/names.py profile
    python3 flight_client/aigp/names.py control
    python3 flight_client/aigp/names.py course_law        (every --course-law spelling: the laws, then the aliases)
    python3 flight_client/aigp/names.py ohio_term         (--course-ohio-terms)
    python3 flight_client/aigp/names.py detector          (every --gate-detector spelling)
    python3 flight_client/aigp/names.py detector_preset   (the ones that are a mode plus parameters)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# run as a script, this directory is sys.path[0], and its types.py hides the standard library's from every later import
# (a Python 3.14 laptop fails on `import re`)
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]
sys.path.insert(0, os.path.dirname(HERE))

KINDS = ("yaw", "profile", "control", "detector", "detector_preset", "course_law", "ohio_term")


def main(argv):
    if len(argv) != 2 or argv[1] not in KINDS:
        sys.stderr.write("usage: names.py {%s}\n" % "|".join(KINDS))
        return 2
    # the DECLARED lists, not the registered classes: importing those pulls in
    # numpy, and this has to run on any laptop python.
    # test_yaw_sources and test_run_profiles assert the declarations agree with
    # what is registered and with the files in runs/.
    from aigp.registry import (CONTROL_NAMES, DETECTOR_PRESET_NAMES, OHIO_TERM_NAMES, PROFILE_NAMES, WALK_PROFILE_NAMES, YAW_NAMES,
                               course_law_choices, detector_choices)
    for n in {"yaw": YAW_NAMES, "profile": PROFILE_NAMES + WALK_PROFILE_NAMES, "control": CONTROL_NAMES,
              "detector": detector_choices(), "detector_preset": DETECTOR_PRESET_NAMES, "course_law": course_law_choices(),
              "ohio_term": OHIO_TERM_NAMES}[argv[1]]:
        print(n)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
