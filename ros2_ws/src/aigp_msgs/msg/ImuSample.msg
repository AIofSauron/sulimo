# The FC's raw IMU sample (MSP_RAW_IMU), as fc_link decodes it: counts, FC board axes.
# The axis map (--imu-axes) and the scales (512 counts per g, 16.4 counts per deg/s) are the
# estimator's. header.stamp: when the reply arrived, the session clock. Log topic: fc_imu.
std_msgs/Header header
float64 t_sent              # s: when the request was sent
int16[3] acc_counts
int16[3] gyro_counts
