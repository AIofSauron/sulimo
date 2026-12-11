# One detector frame's sightings. header.stamp = the capture time.
std_msgs/Header header
int32 frame
float64 det_ms
bool has_level_rp
float64[2] level_rp         # the FC's roll, pitch at the capture (rad, FRD)
aigp_msgs/Sighting[] sightings
