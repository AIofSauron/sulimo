# The logger's state, for PREFLIGHT's `logging` check and the console.
std_msgs/Header header
bool open
string run_dir
string base_dir
float64 free_gb
int64 records
int64 dropped
float64 last_record_age_s       # s since the last record it took; -1: none yet
