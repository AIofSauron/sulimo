# One encoded access unit of the camera, for the run's camera.mkv (the logger records it).
std_msgs/Header header              # the capture time
int64 frame
int64 pts_ns
bool has_duration
int64 duration_ns
bool keyframe
string caps                         # the stream's caps as text
uint8[] data
