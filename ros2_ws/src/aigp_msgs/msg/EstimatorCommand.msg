# A one-shot order from the sequencer to the estimator.
std_msgs/Header header
uint8 START_MAP=1               # engage on the pad: the fusion starts (FusionHost.start)
uint8 START_LOST=2              # liftoff without a start pose: the relocaliser places it
uint8 PITCH_FROM_FILE=3         # give up the pad's pitch measurement: the file's tilt
uint8 SET_ARMED=4               # liftoff: levelling closed
uint8 kind
float64 now
