"""Unit tests for onboard/msp/fc_race_setup.py (offline dump parser & canonical race checks)."""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import fc_race_setup as frs  # noqa: E402


GOOD_DUMP = """# dump all
aux 0 0 0 1700 2100 0 0
aux 1 50 3 1700 2100 0 0
set acc_lpf_hz = 25
set msp_override_channels_mask = 15
set runaway_takeoff_prevention = OFF
set rc_smoothing = ON
set rc_smoothing_throttle_cutoff = 10
set rc_smoothing_setpoint_cutoff = 15
set rc_smoothing_feedforward_cutoff = 15

rateprofile 0
set rates_type = BETAFLIGHT
set roll_rc_rate = 55
set pitch_rc_rate = 55
set yaw_rc_rate = 55
set roll_expo = 0
set pitch_expo = 0
set yaw_expo = 0
set roll_srate = 89
set pitch_srate = 89
set yaw_srate = 89

rateprofile 1
set roll_srate = 75
"""


class TestFcRaceSetup(unittest.TestCase):
    def test_good_dump_passes(self):
        res = frs.check_dump_text(GOOD_DUMP)
        self.assertTrue(res["ok"], res["failures"])
        self.assertEqual(res["info_vals"]["rc_smoothing_throttle_cutoff"], "10")

    def test_catches_runaway_on(self):
        bad = GOOD_DUMP.replace("runaway_takeoff_prevention = OFF", "runaway_takeoff_prevention = ON")
        res = frs.check_dump_text(bad)
        self.assertFalse(res["ok"])
        self.assertTrue(any("runaway_takeoff_prevention" in f for f in res["failures"]))

    def test_catches_slow_rates(self):
        bad = GOOD_DUMP.replace("set roll_srate = 89", "set roll_srate = 75")
        res = frs.check_dump_text(bad)
        self.assertFalse(res["ok"])
        self.assertTrue(any("roll_srate" in f for f in res["failures"]))

    def test_catches_wrong_acc_lpf(self):
        bad = GOOD_DUMP.replace("set acc_lpf_hz = 25", "set acc_lpf_hz = 100")
        res = frs.check_dump_text(bad)
        self.assertFalse(res["ok"])
        self.assertTrue(any("acc_lpf_hz" in f for f in res["failures"]))

    def test_catches_always_on_angle(self):
        bad = GOOD_DUMP + "\naux 5 1 4 900 2100 0 0\n"
        res = frs.check_dump_text(bad)
        self.assertFalse(res["ok"])
        self.assertTrue(any("ANGLE" in f for f in res["failures"]))

    def test_cli_check_dump_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "dump_all.txt")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(GOOD_DUMP)
            lines = []
            self.assertEqual(frs.main(["--check-dump", p], echo=lines.append), 0)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(GOOD_DUMP.replace("= 25", "= 10"))
            self.assertEqual(frs.main(["--check-dump", p], echo=lines.append), 1)


if __name__ == "__main__":
    unittest.main()
