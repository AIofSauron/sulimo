# One record of the flight log in its declared schema (native/logging/topics.hpp): the laws'
# diagnostics (alt, hover, course, gatehold, gate, anchor) and any topic without a message of
# its own. One float64 / int64 / string per field, in the declared order, so the bag-to-CSV
# exporter writes the same csv/<topic>.csv that export_aigplog.py writes.
std_msgs/Header header
string topic
uint8 KIND_INT=2
uint8 KIND_FLOAT=3
uint8 KIND_TEXT=4
uint8 KIND_BOOL=1
uint8[] kinds                   # per field
string[] fields                 # the field names (the schema travels with the record)
float64[] floats                # the float fields, in order
int64[] ints                    # the int (and bool) fields, in order
string[] texts                  # the text fields, in order
