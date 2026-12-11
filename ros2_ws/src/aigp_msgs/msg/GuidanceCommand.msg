# A one-shot order from the sequencer to guidance (the entries of seq::Host).
std_msgs/Header header
uint8 ENTER_TAKEOFF=1
uint8 HOVER_HERE=2
uint8 FF_ZERO=3
uint8 ENTER_COURSE=4
uint8 ENTER_HOLD=5
uint8 LEAVE_HOLD=6
uint8 ENTER_CIRCLE=7
uint8 ENTER_SYSID=8
uint8 BEGIN_FLIGHT=9
uint8 kind
float64 now
float64 thr
float64 z_up
float64 lost                    # ENTER_HOLD
int32 n_fixes                   # LEAVE_HOLD
