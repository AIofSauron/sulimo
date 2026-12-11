"""This machine's own settings: `local.yaml` at the repository root (gitignored).

The stack reads no environment variable (2026-10-02). What used to come from one and belongs to
the machine rather than to a run -- where the recorded flights are, which Python the shell scripts use --
is a key of this file instead; everything else is a command-line option. `local.example.yaml`
documents the keys.

    flightlogs: /mnt/c/Users/me/flightlogs        # the recorded runs' root (DRONE/NNNN_auto under it)
    flightlogs_windows: C:/Users/me/flightlogs    # the same place as Windows spells it
    python: python3.10                            # sync-drone.sh's, ./cal's and ./walk-course's interpreter

One checkout is used from both Linux (WSL) and Windows (Git Bash, the conda env), which spell
the same directory differently: on Windows `<key>_windows` is read first, then `<key>`.
`sync-drone.sh`, `./cal` and `./walk-course` read the same file with sed (flat `key: value` lines only).

    import localcfg
    root = localcfg.flightlogs(args.flightlogs)   # the option, else local.yaml, else SystemExit
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(REPO, "local.yaml")


def _parse(text):
    """Flat `key: value` lines: all this file holds (and all sync-drone.sh's sed reads)."""
    out = {}
    for line in text.splitlines():
        line = line.rstrip()
        if not line or line.lstrip().startswith("#") or ":" not in line or line[0] in " \t":
            continue
        key, _, val = line.partition(":")
        val = val.strip()
        if val[:1] in "\"'" and val[-1:] == val[:1] and len(val) >= 2:
            val = val[1:-1]
        else:
            i = val.find(" #")
            if i >= 0:
                val = val[:i].rstrip()
        out[key.strip()] = val
    return out


def load(path=None):
    """The file's keys; {} when there is no file."""
    try:
        with open(path or PATH, encoding="utf-8") as fh:
            return _parse(fh.read())
    except OSError:
        return {}


def get(key, default=None, path=None):
    """local.yaml's value for `key` (`key_windows` first on Windows), else `default`."""
    cfg = load(path)
    names = ([key + "_windows"] if os.name == "nt" else []) + [key]
    for n in names:
        if cfg.get(n):
            return cfg[n]
    return default


def flightlogs(arg=None, required=True):
    """The recorded runs' root: the explicit argument, else local.yaml's `flightlogs:`.
    Neither: SystemExit naming both (None when not `required`)."""
    d = arg or get("flightlogs")
    if not d:
        if not required:
            return None
        raise SystemExit("the recorded runs: --flightlogs DIR, or `flightlogs: DIR` in local.yaml at the "
                         "repository root (local.example.yaml)")
    return os.path.expanduser(d)


def home():
    """This user's home directory, from the operating system's account record, never from an environment variable
    (HOME / USERPROFILE). POSIX: the password database (pwd); Windows: the profile folder (SHGetFolderPathW)."""
    if os.name == "nt":
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 40, None, 0, buf) != 0:   # 40: CSIDL_PROFILE
            raise OSError("localcfg.home: no profile folder for this user")
        return buf.value
    import pwd
    return pwd.getpwuid(os.getuid()).pw_dir


def expand(path):
    """`path` with a leading `~` (this user) made absolute through home(); any other path unchanged."""
    if path is None:
        return None
    p = str(path)
    if p == "~" or p.startswith("~/") or p.startswith("~" + os.sep):
        return home() + p[1:]
    return p
