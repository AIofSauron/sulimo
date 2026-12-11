"""Unit tests for onboard/seqlib/args.py Split-S table/flag pairing and tilt-persist guards."""
import io
import os
import sys
import unittest
from contextlib import redirect_stderr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")]

from seqlib import args as seq_args  # noqa: E402

TABLE_20COL = "courses/pq1_walked_frodo_0212/traj_pq1_walked_frodo_0212_yaw_tilt25_race16.csv"
TABLE_28COL = "courses/pq1_walked_frodo_0212/traj_pq1_walked_frodo_0212_yaw_tilt25_splits12.csv"


def _parse_expect_error(argv):
    buf = io.StringIO()
    with redirect_stderr(buf):
        try:
            seq_args.parse_args(argv)
        except SystemExit as e:
            return e.code, buf.getvalue()
    raise AssertionError(f"Expected SystemExit for argv={argv!r}")


class TestArgsSplitSValidation(unittest.TestCase):
    def _base(self, table, extra=()):
        return [
            "--drone", "gimli",
            "--profile", "course",
            "--course", "pq1_walked_frodo_0212",
            "--camera-tilt-planned-deg", "25",
            "--course-se3-table", table,
            *extra,
        ]

    def test_refuses_28col_table_without_allow_inverted(self):
        code, err = _parse_expect_error(self._base(TABLE_28COL))
        self.assertNotEqual(code, 0)
        self.assertIn("--course-se3-allow-inverted", err)

    def test_refuses_allow_inverted_with_20col_table(self):
        code, err = _parse_expect_error(self._base(TABLE_20COL, ["--course-se3-allow-inverted"]))
        self.assertNotEqual(code, 0)
        self.assertIn("28-column", err)

    def test_refuses_allow_inverted_with_att_source_fc(self):
        code, err = _parse_expect_error(self._base(TABLE_28COL, ["--course-se3-allow-inverted", "--att-source", "fc"]))
        self.assertNotEqual(code, 0)
        self.assertIn("--att-source fc", err)

    def test_refuses_allow_inverted_with_non_table_heading(self):
        code, err = _parse_expect_error(
            self._base(TABLE_28COL, ["--course-se3-allow-inverted", "--course-se3-heading", "face_gate"])
        )
        self.assertNotEqual(code, 0)
        self.assertIn("--course-se3-heading table", err)

    def test_refuses_max_tilt_persist_with_tilt_pri_alone(self):
        code, err = _parse_expect_error(
            self._base(TABLE_20COL, ["--course-se3-tilt-pri", "--max-tilt-persist-s", "0.2"])
        )
        self.assertNotEqual(code, 0)
        self.assertIn("--max-tilt-persist-s", err)

    def test_accepts_valid_28col_splits_configuration(self):
        a = seq_args.parse_args(self._base(TABLE_28COL, ["--course-se3-allow-inverted", "--course-se3-tilt-pri"]))
        self.assertTrue(a.course_se3_allow_inverted)
        self.assertEqual(a.course_se3_heading, "table")


if __name__ == "__main__":
    unittest.main()
