# The FC link's own state, for PREFLIGHT ("MSP link") and the watchdogs.
std_msgs/Header header
bool open                           # the port is open and the RC stream runs (read_only: the port alone)
string error                        # empty: none; else the poller's fatal error
int64 ticks                         # replies decoded
int64 timeouts
float64 imu_hz
uint16[] rc_sent                    # the frame the transmitter is streaming (receiver channel order)
int64 frames_sent
uint8[] rc_tuning                   # MSP_RC_TUNING (the rate profile); empty until the FC answers
uint8[] rx_map                      # MSP_RX_MAP (the receiver channel of roll, pitch, yaw, throttle, aux); empty until the FC answers
string[] boxes                      # mode names in flight_mode_flags bit order
