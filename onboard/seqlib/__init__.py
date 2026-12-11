"""seqlib -- the board's flight application, broken out of start_sequence.py.

start_sequence.py was 4083 lines holding the phase machine, the FC link, the
fakes, the argument parser, the logging and the preflight checks in one file.
These are pure moves out of it: same code, same names, re-exported from
start_sequence so every call site and every test still reaches them where it
did.

Like `aigp` under flight_client/, `seqlib` is a GLOBAL top-level name on the
board -- onboard/ goes to ~/target, which is a sys.path entry -- so nothing
anywhere else may be called that. The __init__.py is deliberate: two
__init__-less directories of the same name merge as a namespace package.
"""
