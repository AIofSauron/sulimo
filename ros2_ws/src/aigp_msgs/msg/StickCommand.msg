# The RC setpoint: guidance -> fc_link. fc_link clamps the throttle (max_throttle) and
# neutralises a stale command (command_timeout_s).
std_msgs/Header header
float64 roll        # [-1, 1]
float64 pitch       # [-1, 1]
float64 yaw         # [-1, 1]
float64 throttle    # fraction of full
uint16[] aux
