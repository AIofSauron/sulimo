# The sequencer's state each control tick: what guidance, the estimator, the FC link and the
# logger act on. header.stamp = the tick's time (`now`).
std_msgs/Header header
int64 loop_n
float64 dt                      # this tick's dt
string phase
float64 t_phase
bool engaged
bool killed
bool handback
bool flying                     # t_flying is set: the takeoff has begun
bool dry_run
int8 override                   # -1 unknown, 0 off, 1 on
int8 armed                      # -1 unknown, 0, 1
bool verdict_ready
bool controlled                 # a law flies this tick
bool streaming                  # the phase streams a frame
bool airborne                   # the stall guard's phases
bool on_pad                     # the pad ZUPT runs (armed at idle on the pad)
float64 thr                     # the sequencer's throttle where no law flies (RAMP, SETTLE, idle)
float64 z_ref_up
float64 vz_ref
float64 z_up
float64 vz_up
float64 u_hover                 # the hover throttle at the battery's voltage
float64 v_bat                   # NaN until read under load
float64 roll_deg                # the FC's attitude as the tick read it (0 without one)
float64 pitch_deg
float64 tilt_deg                # -1 without an attitude
bool has_alt0
float64 alt0
