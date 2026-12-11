# Guidance's state after each control tick, as the sequencer reads it.
std_msgs/Header header
int64 loop_n                    # the sequencer tick this answers
bool controlled                 # a law flew that tick
float64 thr                     # the law's throttle (HANDBACK: the level law's descent frame)
bool has_hover
bool has_tracker
# the course (seq::CourseState)
bool has_course
bool course_done
float64 course_s
float64 course_cross_track
float64 course_ref_z_up
string course_crossing
string course_confidence
float64 course_att_err_deg
bool course_inverted
# --course-lost hold
bool holding
float64 hold_t0
float64 hold_s
float64[] hold_fix_t
# CIRCLE / SYSID
bool step_valid
bool step_done
float64 step_duration
int32 sysid_segment
int32 sysid_n_segments
bool sysid_out
float64[2] sysid_p_ref
string refused                  # an entry guidance refused; empty: none
string error                    # a law raised: its text; empty: none
