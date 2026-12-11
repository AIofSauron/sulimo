"""Run a Python script or `-c` code with a conda env's Library/bin on Windows' DLL search path, with no environment variable.

    python tools/dll_launch.py DLL_DIR [-u] [-s] [-I] [-B] (SCRIPT | -c CODE) [args...]

A conda env on Windows finds its own DLLs (numpy's MKL among them) only once activated; run as it is, a conda-forge numpy dies in a
large matrix product with 0xc06d007f (procedure not found) and no message. `conda activate` fixes that by putting Library/bin on PATH.
SetDllDirectoryW adds the same folder to the process's DLL search order, which LoadLibrary -- and so a DLL's delay-loaded
dependencies -- follows, so nothing needs PATH. DLL_DIR "" adds nothing (not a conda env, or not Windows).
walk-course runs the laptop's Python through this (tools/test_dll_launch.py).
"""
import runpy
import sys


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    dll_dir, rest = argv[0], argv[1:]
    if dll_dir:
        import ctypes
        if not ctypes.windll.kernel32.SetDllDirectoryW(dll_dir):
            sys.exit(f"dll_launch: SetDllDirectoryW({dll_dir!r}) failed")
    while rest and rest[0] in ("-u", "-s", "-I", "-B"):
        rest = rest[1:]
    if not rest:
        sys.exit("dll_launch: a script or -c CODE")
    if rest[0] == "-c":
        sys.argv = ["-c"] + rest[2:]
        exec(compile(rest[1], "<string>", "exec"), {"__name__": "__main__"})
    else:
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
