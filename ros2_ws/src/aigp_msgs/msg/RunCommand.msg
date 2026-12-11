# The sequencer opens and closes the run; the logger owns the files.
std_msgs/Header header
uint8 OPEN=1
uint8 CLOSE=2
uint8 kind
string name                     # OPEN: auto | manual | bench | watch
float64 t_from                  # OPEN: the pre-roll starts here
string meta_json                # CLOSE: the run's meta.json, less the log's own statistics
