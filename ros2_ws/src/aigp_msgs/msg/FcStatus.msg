# MSP_STATUS. Log topic: fc_status (armed, mode_flags, arming_disable_flags).
std_msgs/Header header
bool armed
uint32 mode_flags                   # flight_mode_flags: bit i is boxes[i]
uint32 arming_disable_flags
# what PREFLIGHT reads besides
uint16 sensor_flags
uint8 pid_profile
string[] modes_active               # the names of the set mode bits (MSP_BOXIDS order)
string[] arming_disable_reasons
