# The vision fusion on the pad and in flight, as the sequencer reads it (seq::FusionState).
std_msgs/Header header
int64 loop_n                    # the sequencer tick this answers
bool has_map
bool pitch_pending              # --camera-pitch pad: not measured yet
float64 pitch_t0
int32 n_pitch_frames
string pitch_gate
string start_refused            # empty: none
bool map_init_set
float64 map_t0
float64 map_lost_s
int64 map_n_accepted
int64 map_n_offered
string land                     # the landing the lost-fix rule asks for this tick; empty: none
string pad_pitch_json           # meta.json's camera_pitch, once measured; empty: none
