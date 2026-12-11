# The estimator's state. NED world (map_ned), FRD body (base_link_frd). Log topic: est.
std_msgs/Header header
float64[3] p                # m
float64[3] v                # m/s
float64[4] q                # FRD to NED, w first
float64[3] rpy              # rad
float64[3] w_body           # rad/s, bias-corrected
float64[3] acc_bias
float64[3] gyro_bias
float64 sigma_p
float64 sigma_v
float64 sigma_h             # the horizontal 1-sigma (the fusion's lost test)
bool at_rest
bool armed
bool predict_enabled
int64 n_pad_zupt
# the last half second's motion on the pad (WAIT_ARM's "moved before the arm")
bool has_motion
float64 motion_w_dps
float64 motion_a_mps2
