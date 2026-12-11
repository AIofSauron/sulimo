"""The board's constants and the MSP names every part of the app shares.

Pure move out of start_sequence.py (2026-09-20), so the modules broken out of it
-- the fakes, the link, the preflight geometry -- do not have to import the file
they came from. start_sequence re-exports every name, where its own call sites
expect them.
"""
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # onboard/

import msp as mspmod                                   # noqa: E402
from msp import (MSPLink, MSPError, MSPTimeout, MSP_STATUS, MSP_RAW_IMU,   # noqa: E402
                 MSP_ATTITUDE, MSP_ALTITUDE, MSP_ANALOG, MSP_RC,
                 MSP_RC_TUNING, SENSOR_BARO, decode_arming_flags)
from msp_rc import (RCTransmitter, RC_MIN, RC_MID, AUX_LOW, AUX_HIGH,   # noqa: E402
                    IDX_ROLL, IDX_PITCH, IDX_THROTTLE, IDX_YAW, IDX_AUX1)
from topic_log import AsyncTopicLogger                 # noqa: E402

G = 9.80665
ACC_1G = 512.0            # MSP_RAW_IMU accelerometer counts per g
GYRO_PER_DPS = 16.4       # MSP_RAW_IMU gyro counts per deg/s (METHOD 3.4)
PAD_UPDATE_MIN_DT = 0.02  # s between the ESKF's at-rest / pad-ZUPT updates (Estimator.on_imu)

# The FC's serial port when --port (or a run yaml's `port:`) is not given: the board's udev symlink when it is there, else the Jetson's
# UART. Chosen once, at import; DEFAULT_PORT_WHY says which, and the run records both (bundle launch_settings serial_port, the
# sequencer's log line "serial port ...", meta.json args.port). An explicit --port always wins and is recorded as such.
if os.path.exists("/dev/betaflight"):
    DEFAULT_PORT, DEFAULT_PORT_WHY = "/dev/betaflight", "default: /dev/betaflight exists (the board's udev link to the FC)"
else:
    DEFAULT_PORT, DEFAULT_PORT_WHY = "/dev/ttyTHS1", "default: /dev/betaflight is absent, so the Jetson's UART"
DEFAULT_CONFIG = os.path.join(HERE, "autonomy.yaml")
STATE_FILE = os.path.expanduser("~/.aigp_autonomy/state")
ENGAGED = ("RAMP", "TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE", "LAND", "SETTLE")
AIRBORNE = ("TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE", "LAND")
STREAMING = ("WAIT_ARM", "WATCH", "ARMED_IDLE", "RAMP", "TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE", "LAND", "SETTLE",
             "WAIT_DISARM", "HANDBACK")

# MSP_RC reads back rcData in Betaflight's function order; MSP_SET_RAW_RC is in
# receiver channel order (rcmap AETR1234). Function index -> raw channel index:
FN_ROLL, FN_PITCH, FN_YAW, FN_THROTTLE, FN_AUX1 = range(5)
FN_TO_RAW = {FN_ROLL: IDX_ROLL, FN_PITCH: IDX_PITCH, FN_YAW: IDX_YAW, FN_THROTTLE: IDX_THROTTLE}

# Betaflight permanent mode ids, as the CLI `aux` lines print them.
MODE_ARM = 0
MODE_ANGLE = 1
MODE_MSP_OVERRIDE = 50
# msp_override_channels_mask counts RECEIVER channels (AETR with map AETR1234: bit 0 roll,
# 1 pitch, 2 throttle, 3 yaw, 4+ AUX), not rcData's function order. Measured on Bilbo
# 2026-09-16 (runs 0020, 0022): with mask 8 and override on the FC kept the pilot's throttle.
MASK_THROTTLE = 1 << IDX_THROTTLE     # 4
MASK_WANTED = 15              # all four sticks: what Gollum 0185 flew (2026-09-22), the default since 2026-09-24. It was MASK_THROTTLE (4, the
                              # pilot keeps roll, pitch, yaw) from 2026-09-16 for the first hovers.
STICKS_RAW = (("roll", IDX_ROLL), ("pitch", IDX_PITCH), ("throttle", IDX_THROTTLE), ("yaw", IDX_YAW))
# The gate as the circle's field-of-view check sees it (circle_gate_view): the ring's and
# the opening's half sides (gate_detector.GATE_HALF_SIZE_M / GATE_INNER_HALF_M: 106.25 in
# and 59 in) and the opening centre's height off the floor (course_map_pq1.json: 1.394 m).
GATE_RING_HALF_M, GATE_OPENING_HALF_M, GATE_CENTRE_ABOVE_FLOOR_M = 1.349, 0.749, 1.394
# The nearest pad from which the level camera, a few cm off the floor, sees a WHOLE
# square: the opening's top edge (2.1 m up) inside the 21.7 deg upper field is 5.15 m
# from the camera, 5.3 m from the CG (Frodo's intrinsics; the ring's top, 2.7 m, needs
# 6.9 m). Closer than this only the partial fit exists on the pad -- the members and
# the bottom edge -- and the landmark can latch only with --gate-latch-partial
# (METHOD 6.6 item 4).
PAD_SQUARE_MIN_M = 5.3
