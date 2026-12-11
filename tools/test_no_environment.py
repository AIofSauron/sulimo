"""No code anywhere in this repository reads or sets an environment variable.

The rule (Neel, 2026-11-11): environment variables are never used, anywhere in the tree -- the stack, the simulator, the tests,
the offline tools, the diagnostics, the native code. A setting is a ROS node parameter or launch argument, a command-line flag,
a key of a yaml (a run profile, a scenario, flight_client/params.yaml), or, for what belongs to the machine (where a build or
the flight logs live), a key of local.yaml (tools/localcfg.py). A variable in the shell beats every yaml and is recorded
nowhere: that is how `LOC_MAX_RANGE_M: 80` flew unseen until 2026-09-21.

    python -m pytest -q tools/test_no_environment.py        (or: python tools/test_no_environment.py)

It reads EVERY file of the tree (git's list: tracked files and new ones not ignored; no directory is exempt, vendored code
included) and fails on any read or write of the environment that is not one of the fixed rules below -- and on an exception no file
needs any more, so that list stays the truth. What counts, by kind of file:

  Python   os.environ, os.environb, os.getenv, os.putenv, os.unsetenv, os.path.expandvars; a child's environment (env=,
           additional_env=; os.execve / execvpe / execle / execlpe, os.spawn*e, os.posix_spawn take one as an argument);
           launch's SetEnvironmentVariable / AppendEnvironmentVariable / PrependEnvironmentVariable / UnsetEnvironmentVariable;
           Windows' SetEnvironmentVariable
  C, C++, CUDA   getenv, secure_getenv, setenv, putenv, unsetenv, clearenv, SetEnvironmentVariable, execve, execvpe, fexecve,
           posix_spawn (an environment passed as an argument)
  shell    `export`; `NAME=value command`; an assignment to PATH; sourcing ROS's setup script; `$HOME`, `$PATH`; and
           `$NAME` / `${NAME...}` of an upper-case NAME the file (or a file it sources) never assigns: a knob read from the
           caller's shell
  CMake    $ENV{NAME}, set(ENV{NAME} ...)
  PowerShell  $env:NAME
  Dockerfile*  ENV and ARG lines (an ARG is a variable the build's caller sets: write the value in the line that uses it)
  yaml, yml, xml, in  launch substitutions $(env NAME), $(optenv NAME), $ENV{NAME}; the launch tags / keys set_env, unset_env,
           append_env, <env name=...>
  Markdown under docs/  `NAME=value command` usage lines, `export`, $(env ...)
  everywhere  `export -f` / `export -n`; Python `from os import environ`, ctypes `.getenv(` and the like; and, inside Python
           strings and docstrings, a `NAME=value command` line (a usage line that advertises an environment variable)

The home directory: the shell's tilde (`~`, `home_dir=~`) and Python's os.path.expanduser / tools/localcfg.py's home() are the
notation for it; `$HOME` is not (C++ asks the account database: aigp_nodes/common.hpp home_dir()). Python's tempfile and the
interpreter's own start-up are the standard library's business, not a read of ours.

There is no allow list. Two fixed rules (RULES below) and nothing else:
  * ROS 2's own setup scripts may be sourced: that is ROS's install-path plumbing, not a setting of a run.
  * a third-party child process that can only read a value from a variable (Mesa's GPU choice for `gz sim`; the ROS domain, gz-transport
    partition and Fast DDS port mapping of a simulator run that shares its machine) may be handed it by the code of the files in
    CHILD_ENV, which read the value from a committed config file (tools/ros2/gz_child.yaml, tools/ros2/sim_isolation.yaml, or the bundle
    written from a slot of it), pass exactly that to that child and print it. Never a value from the caller's shell, never a knob a
    person sets with export.
A run setting (flight or simulation) is never read from the environment: every read is a hit, whatever file it is in.
"""
import io
import os
import re
import subprocess
import sys
import tokenize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------------------------------------------------------- RULES
# 1. "(sourced)": ROS 2's setup scripts (/opt/ros/humble/setup.bash, <ws>/install/setup.bash) are sourced by shell scripts.
# 2. a child process given an environment ("(child env)", "~additional_env="): only in CHILD_ENV_FILES, and each of them must read its
#    values from CHILD_ENV_CONFIG (the committed file) -- test_child_env_comes_from_the_committed_file checks that.
CHILD_ENV = {"ros2_ws/src/aigp_nodes/launch/gazebo.launch.py": ("gz_child.yaml", "sim_isolation.yaml"),
             "ros2_ws/src/aigp_nodes/launch/aigp_launch_common.py": ("sim_isolation.yaml",),
             "tools/ros2/gz_child.py": ("gz_child.yaml", "sim_isolation.yaml")}
CHILD_ENV_FILES = tuple(CHILD_ENV)
# shell variables bash sets itself (not the caller's environment)
SH_SHELL_VARS = {"BASH_SOURCE", "LINENO", "SECONDS", "RANDOM", "PIPESTATUS", "FUNCNAME", "BASH_REMATCH", "OPTARG", "OPTIND",
                 "REPLY", "OSTYPE", "HOSTTYPE", "MACHTYPE", "BASH_VERSION", "BASH_VERSINFO", "BASHPID", "EUID", "UID", "PPID",
                 "IFS", "PWD", "OLDPWD", "EPOCHSECONDS", "EPOCHREALTIME", "BASH_LINENO", "BASH_ARGV", "BASH_ARGC",
                 "BASH_COMMAND", "BASH_SUBSHELL", "SHLVL", "HISTCMD", "COMP_WORDS", "COMP_CWORD", "GROUPS", "DIRSTACK"}

C_RE = re.compile(r"\b(?:std::)?(getenv|secure_getenv|setenv|putenv|unsetenv|clearenv|SetEnvironmentVariable[AW]?|execve|execvpe|fexecve|posix_spawnp?)\s*\(\s*\"?([A-Za-z_][A-Za-z0-9_]*)?")
CMAKE_RE = re.compile(r"\$ENV\{([A-Za-z_][A-Za-z0-9_]*)\}|\bENV\{([A-Za-z_][A-Za-z0-9_]*)\}")
PS_RE = re.compile(r"\$env:([A-Za-z_][A-Za-z0-9_]*)", re.I)
SH_EXPORT = re.compile(r"(?:^|[;&|]\s*|\bthen\s+|\bdo\s+)\s*export\s+(?:-[fnp]\s+)?([A-Za-z_][A-Za-z0-9_]*)")
LAUNCH_ENV_ACTION_RE = re.compile(r"<\s*(?:set_env|unset_env|append_env|env)\b|^\s*-?\s*(?:set_env|unset_env|append_env)\s*:")
ENV_CALLS = {"SetEnvironmentVariable", "AppendEnvironmentVariable", "PrependEnvironmentVariable", "UnsetEnvironmentVariable"}
OS_ENV_ARG_CALLS = {"execve", "execvpe", "execle", "execlpe", "spawnve", "spawnvpe", "spawnle", "spawnlpe", "posix_spawn", "posix_spawnp"}
LAUNCH_ENV_RE = re.compile(r"\$\(\s*(?:optenv|env)\s+([A-Za-z_][A-Za-z0-9_]*)|\$ENV\{([A-Za-z_][A-Za-z0-9_]*)\}")
# a usage line that advertises a variable: `NAME=value [...] [nice] python3 ...` inside a Python string or a docs page.
# The command may sit past an elision (`A=1 ... bash x`) and may be named by a bare repository path (`tools/x/y.sh`);
# both slipped through until 2026-12-07, in ML_POSE_ESTIMATION.md and runs/archive/fast5ms_*.yaml
USAGE_RE = re.compile(r"(?:^|[\s\"'`$>(])((?:[A-Z_][A-Z0-9_]*=\S*\s+)+)(?:(?:\.\.\.|…)\s+)*(?:(?:nice|time|sudo)\s+)*"
                      r"(?:python3?|pytest|bash|sh|ros2|colcon|cmake|make|gz|ssh|\./\S+|/\S+"
                      r"|[a-z][\w.-]*(?:/[\w.-]+)+)(?=\s|$)")
DOCKER_RE = re.compile(r"^\s*(ENV|ARG)\s+([A-Za-z_][A-Za-z0-9_]*)", re.I)
# NAME=value directly before a command word: `PYTHONNOUSERSITE=1 python3 ...`. A plain value (no quote, paren, `;`, `&`, `|`,
# and no `$(`), then a command that starts lower-case or with ./ or /
_SH_VAL = r"(?:\$\{[^}]*\}|[^\s\"'`();&|${}]|\$(?![({]))*"
SH_PREFIX = re.compile(r"(?:^\s*|[;&|]\s*|\bthen\s+|\bdo\s+|\belse\s+|\(\s*)((?:[A-Z_][A-Z0-9_]*=" + _SH_VAL + r"\s+)+)"
                       r"(?!then\b|do\b|else\b|fi\b|done\b)(?=[a-z./])")
SH_PATH = re.compile(r"(?:^\s*|[;&|]\s*|\bthen\s+|\\n|['\"])PATH=")
SH_SOURCE = re.compile(r"(?:^\s*|[;&|]\s*|\bthen\s+)(?:source|\.)\s+\S*(?:setup\.bash|ROS_SETUP|ROS_WS)")
SH_SOURCED_FILE = re.compile(r"(?:^\s*|[;&|]\s*|\bthen\s+)(?:source|\.)\s+[^;&|]*?([A-Za-z0-9_.-]+\.(?:sh|bash))\b", re.M)
SH_READVAR = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)")
SH_ASSIGN = re.compile(r"(?:^|[\s;(&|])(?:local\s+|declare\s+(?:-\S+\s+)*|readonly\s+|typeset\s+(?:-\S+\s+)*)?"
                       r"([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\+?=", re.M)
SH_DECL = re.compile(r"\b(?:local|declare|readonly|typeset)\s+(?:-\S+\s+)*((?:[A-Za-z_][A-Za-z0-9_]*\s*)+)")
SH_LOOPVAR = re.compile(r"\bfor\s+\(?\(?\s*([A-Za-z_][A-Za-z0-9_]*)")
SKIP_DIRS = {".git", "__pycache__", "build", "install", "log", "site", "models", "node_modules", ".pytest_cache"}
SH_READ = re.compile(r"\b(?:read|mapfile|readarray)\s+(?:-[a-zA-Z]*[adnNptuC]\s+\S+\s+|-[a-zA-Z]+\s+)*"
                     r"([A-Za-z_][A-Za-z0-9_]*(?:[ \t]+[A-Za-z_][A-Za-z0-9_]*)*)")
SH_GETOPTS = re.compile(r"\bgetopts\s+\S+\s+([A-Za-z_][A-Za-z0-9_]*)")
SH_PRINTF_V = re.compile(r"\bprintf\s+-v\s+([A-Za-z_][A-Za-z0-9_]*)")

CODE_EXT = {".py": "py", ".cpp": "c", ".hpp": "c", ".h": "c", ".cc": "c", ".c": "c", ".cu": "c", ".cuh": "c", ".sh": "sh",
            ".bash": "sh", ".cmake": "cmake", ".ps1": "ps", ".yaml": "launch", ".yml": "launch", ".xml": "launch",
            ".in": "launch"}

_files = None


def files():
    """Every code file of the tree: git's list (tracked, and new files not ignored), else a walk of the directory."""
    global _files
    if _files is None:
        try:
            out = subprocess.run(["git", "-C", REPO, "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                 capture_output=True, check=True).stdout.decode("utf-8", "replace")
            rels = [r for r in out.split("\0") if r]
        except (OSError, subprocess.CalledProcessError):
            rels = []
            for d, ds, fs in os.walk(REPO):
                ds[:] = [x for x in ds if x not in SKIP_DIRS]      # git unusable here (a worktree seen from WSL)
                rels += [os.path.relpath(os.path.join(d, f), REPO).replace(os.sep, "/") for f in fs]
        _files = [r for r in sorted(set(rels)) if os.path.isfile(os.path.join(REPO, r)) and kind(r)]
    return _files


def kind(rel):
    base = os.path.basename(rel)
    if base == "CMakeLists.txt":
        return "cmake"
    if base.startswith("Dockerfile"):
        return "docker"
    if base.endswith(".md"):                              # every Markdown file of the tree, not only docs/
        return "md"
    k = CODE_EXT.get(os.path.splitext(base)[1])
    if k:
        return k
    if "." not in base:                                  # a script without an extension (run, walk-course, sync-drone ...)
        try:
            with open(os.path.join(REPO, rel), "rb") as fh:
                head = fh.readline(200)
        except OSError:
            return None
        if head.startswith(b"#!") and b"python" in head:
            return "py"
        if head.startswith(b"#!") and b"sh" in head:
            return "sh"
    return None


def _strip_single_quoted(line):
    """the line with its '...' strings blanked (no expansion inside them), outside double quotes"""
    out, inq, ind = [], False, False
    for ch in line:
        if ch == "'" and not ind:
            inq = not inq
            out.append(ch)
            continue
        if ch == '"' and not inq:
            ind = not ind
        out.append(" " if inq else ch)
    return "".join(out)


def _sh_code(text):
    """the script without its comments: a usage line `#   NAME=... bash x.sh` assigns nothing, so it cannot hide a read of NAME"""
    return "\n".join("" if raw.lstrip().startswith("#") else re.sub(r"(^|\s)#\s.*$", "", raw) for raw in text.splitlines())


def _sh_assigned(text):
    text = _sh_code(text)
    names = set(SH_ASSIGN.findall(text)) | set(SH_LOOPVAR.findall(text)) | set(SH_GETOPTS.findall(text)) | \
        set(SH_PRINTF_V.findall(text))
    for grp in SH_READ.findall(text) + SH_DECL.findall(text):
        names |= set(grp.split())
    return names


_assigned_cache, _by_base = {}, None


def _sourced_assigned(text):
    """the names assigned in the repository's shell files that this script sources (matched by file name)"""
    global _by_base
    if _by_base is None:
        _by_base = {}
        for rel in files():
            if kind(rel) == "sh":
                _by_base.setdefault(os.path.basename(rel), []).append(rel)
    out = set()
    for m in SH_SOURCED_FILE.finditer(text):
        for cand in _by_base.get(os.path.basename(m.group(1)), ()):
            if cand not in _assigned_cache:
                with open(os.path.join(REPO, cand), encoding="utf-8", errors="replace") as fh:
                    _assigned_cache[cand] = _sh_assigned(fh.read())
            out |= _assigned_cache[cand]
    return out


def _env_read(n, assigned):
    """$n read from the environment: HOME and PATH always; any other ALL-CAPS name the script never assigns"""
    if n in ("HOME", "PATH"):
        return True
    return n.isupper() and n not in assigned and n not in SH_SHELL_VARS


def sh_hits(text, lines):
    assigned = _sh_assigned(text) | _sourced_assigned(text)
    out, in_heredoc, quoted_heredoc = [], None, False
    for i, raw in enumerate(lines, 1):
        if in_heredoc:
            if raw.strip() == in_heredoc:
                in_heredoc = None
                continue
            if quoted_heredoc:                           # <<'EOF': no expansion inside (a Python or awk body)
                continue
            for m in SH_READVAR.finditer(raw):           # an unquoted heredoc body expands $NAME, nothing else
                n = m.group(1)
                if _env_read(n, assigned):
                    out.append((i, n, raw.strip()))
            continue
        heredoc = re.search(r"<<-?\s*(['\"]?)([A-Za-z_]+)\1", raw)
        line = "" if raw.lstrip().startswith("#") else re.sub(r"(^|\s)#\s.*$", "", raw)
        code = _strip_single_quoted(line)
        for m in SH_EXPORT.finditer(code):
            out.append((i, m.group(1), raw.strip()))
        for m in SH_PREFIX.finditer(code):
            for name in re.findall(r"([A-Z_][A-Z0-9_]*)=", m.group(1)):
                if name not in SH_SHELL_VARS:                # IFS=: read ...: the shell's own, for that builtin
                    out.append((i, name, raw.strip()))
        if SH_PATH.search(code):
            out.append((i, "PATH", raw.strip()))
        if SH_SOURCE.search(code):
            out.append((i, "(sourced)", raw.strip()))
        for m in SH_READVAR.finditer(code):
            n = m.group(1)
            if _env_read(n, assigned):
                out.append((i, n, raw.strip()))
        if heredoc and "<<<" not in raw:
            in_heredoc, quoted_heredoc = heredoc.group(2), bool(heredoc.group(1))
    return out


def py_hits(text, lines, scan_strings=True):
    """os.environ / os.environb / os.getenv / os.putenv / os.unsetenv / os.path.expandvars in the code itself (comments and
    strings are not code), the variable being the first string after it or a keyword (dict(os.environ, NAME=...)), else '*';
    and every `env=` or `additional_env=` keyword given a value (a child process's environment), as '(child env)'."""
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(text).readline)
                if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return [(1, "(unparsed)", "the file does not tokenize: fix it")]
    out, stack, inside = [], [], []                     # inside[j]: token j sits directly in a call's parentheses
    for t in toks:
        inside.append(bool(stack) and stack[-1] == "(")
        if t.string in ("(", "[", "{"):
            stack.append(t.string)
        elif t.string in (")", "]", "}") and stack:
            stack.pop()
    for t in toks:                                      # `NAME=value command` usage lines inside strings and docstrings
        if scan_strings and t.type == tokenize.STRING:
            for k, ln in enumerate(t.string.splitlines()):
                m = USAGE_RE.search(ln)
                if m:
                    for name in re.findall(r"([A-Z_][A-Z0-9_]*)=", m.group(1)):
                        out.append((t.start[0] + k, name, ln.strip()))
    for j in range(1, len(toks) - 3):
        a, dot, b = toks[j], toks[j + 1], toks[j + 2]
        if a.type == tokenize.NAME and a.string in ("getenv", "putenv", "unsetenv", "setenv", "secure_getenv") and                 toks[j - 1].string == "." and not (j >= 2 and toks[j - 2].string == "os") and dot.string == "(":
            out.append((a.start[0], "(ctypes)", lines[a.start[0] - 1].strip()))     # libc.getenv(...) through ctypes
            continue
        if a.type == tokenize.NAME and (a.string in ENV_CALLS or (a.string[-1:] in ("A", "W") and a.string[:-1] in ENV_CALLS)):
            out.append((a.start[0], "(env action)", lines[a.start[0] - 1].strip()))     # launch's env actions, kernel32's SetEnvironmentVariableW
            continue
        if a.type == tokenize.NAME and a.string in OS_ENV_ARG_CALLS and toks[j - 1].string == "." and dot.string == "(":
            out.append((a.start[0], "(child env)", lines[a.start[0] - 1].strip()))      # os.execve(path, argv, env), os.spawnve(...)
            continue
        if a.type == tokenize.NAME and a.string in ("env", "additional_env") and dot.string == "=" and inside[j] \
                and toks[j - 1].string in ("(", ",") and b.string != "None" \
                and not (b.string == "{" and toks[j + 3].string == "}"):
            out.append((a.start[0], "(child env)", lines[a.start[0] - 1].strip()))
            continue
        hit = a.type == tokenize.NAME and a.string == "os" and dot.string == "." and b.type == tokenize.NAME and \
            b.string in ("environ", "environb", "getenv", "putenv", "unsetenv")
        if not hit and a.string == "path" and dot.string == "." and b.string == "expandvars" and j >= 2 and \
                toks[j - 1].string == "." and toks[j - 2].string == "os":
            hit = True
        if not hit and a.string == "os" and dot.string == "import" and b.string in ("environ", "environb", "getenv", "putenv", "unsetenv") and \
                toks[j - 1].string == "from":
            hit = True
        if not hit:
            continue
        name = "*"
        for t, nxt in zip(toks[j + 3:j + 9], toks[j + 4:j + 10]):
            if t.type == tokenize.STRING:
                name = t.string.strip("'\"rbuf")
                break
            if t.type == tokenize.NAME and nxt.string == "=":
                name = t.string
                break
            if t.string in (")", "]"):
                break
        out.append((a.start[0], name, lines[a.start[0] - 1].strip()))
    return out


COMMENT_EXPORT = re.compile(r"\bexport\s+(?:-[fnp]\s+)?([A-Z_][A-Z0-9_]*)=")
COMMENT_START = {"sh": "#", "py": "#", "launch": "#", "cmake": "#", "docker": "#", "c": "//", "md": None}


def comment_hits(k, i, raw):
    """A usage note in a COMMENT (`# VAR=1 python3 x.py`, `# export VAR`, `// VAR=1 ./bin`): what advertises a variable to a reader"""
    mark = COMMENT_START.get(k)
    if not mark or mark not in raw:
        return []
    note = raw.split(mark, 1)[1]
    out = []
    for m in USAGE_RE.finditer(" " + note):
        for name in re.findall(r"([A-Z_][A-Z0-9_]*)=", m.group(1)):
            out.append((i, name, raw.strip()))
    for m in COMMENT_EXPORT.finditer(note):
        out.append((i, m.group(1), raw.strip()))
    return out


def hits(rel):
    """(line number, what, the line) for each read or write of the environment in the file."""
    k = kind(rel)
    with open(os.path.join(REPO, rel), encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    lines = text.splitlines()
    if k == "sh":
        return sh_hits(text, lines) + [h for i, raw in enumerate(lines, 1) for h in comment_hits(k, i, raw)]
    if k == "py":
        own = rel == "tools/test_no_environment.py"          # whose self-test strings are samples
        return py_hits(text, lines, not own) + ([] if own else [h for i, raw in enumerate(lines, 1) for h in comment_hits(k, i, raw)])
    out = []
    for i, raw in enumerate(lines, 1):
        out += comment_hits(k, i, raw)
        if k == "launch":
            for m in LAUNCH_ENV_RE.finditer(raw):
                out.append((i, m.group(1) or m.group(2), raw.strip()))
            if LAUNCH_ENV_ACTION_RE.search(raw):
                out.append((i, "(env action)", raw.strip()))
        elif k == "docker":
            m = DOCKER_RE.match(raw)
            if m:
                out.append((i, m.group(2), raw.strip()))
            elif not raw.lstrip().startswith("#"):          # RUN ... && NAME=value command: a variable given to a build step
                for m2 in SH_PREFIX.finditer(raw):
                    for name in re.findall(r"([A-Z_][A-Z0-9_]*)=", m2.group(1)):
                        out.append((i, name, raw.strip()))
        elif k == "md":
            code = raw.strip()
            for m in USAGE_RE.finditer(code):
                for name in re.findall(r"([A-Z_][A-Z0-9_]*)=", m.group(1)):
                    out.append((i, name, raw.strip()))
            for m in COMMENT_EXPORT.finditer(code):                  # `export NAME` with an upper-case name (prose says "export the model")
                out.append((i, m.group(1), raw.strip()))
            if re.match(r"\s*(?:[$>]\s*)?[A-Z_][A-Z0-9_]*=[^\s]+\s+[a-z./]", code):      # a code line `NAME=value command`
                for name in re.findall(r"([A-Z_][A-Z0-9_]*)=", code.split()[0] + "="):
                    out.append((i, name, raw.strip()))
            for m in LAUNCH_ENV_RE.finditer(raw):
                out.append((i, m.group(1) or m.group(2), raw.strip()))
        if k == "c":
            for m in C_RE.finditer(raw.split("//", 1)[0]):
                out.append((i, m.group(2) or "?", raw.strip()))
        elif k == "cmake":
            for m in CMAKE_RE.finditer(raw.split("#", 1)[0]):
                out.append((i, m.group(1) or m.group(2), raw.strip()))
        elif k == "ps":
            for m in PS_RE.finditer(raw.split("#", 1)[0]):
                out.append((i, m.group(1), raw.strip()))
    return out


def _allowed(rel, name, line):
    """the two fixed rules"""
    return name == "(sourced)" or (rel in CHILD_ENV_FILES and (name == "(child env)" or "additional_env=" in line))


_all_hits = None


def all_hits():
    global _all_hits
    if _all_hits is None:
        _all_hits = {rel: hits(rel) for rel in files()}
    return _all_hits


def offenders():
    return [f"{rel}:{i}: {name}: {line[:140]}" for rel, hs in all_hits().items() for i, name, line in hs
            if not _allowed(rel, name, line)]


def stale():
    """a CHILD_ENV_FILES file that gives no child an environment"""
    hs = all_hits()
    out = [f for f in CHILD_ENV_FILES if not any(name == "(child env)" or "additional_env=" in ln for _, name, ln in hs.get(f, []))]
    return out


def test_nothing_reads_or_sets_the_environment():
    bad = offenders()
    assert not bad, ("the environment read or set (a setting is a node parameter, a launch argument, a flag, a yaml key or a "
                     "local.yaml key; there is no allow list, only the two fixed rules in this file's docstring):\n  " + "\n  ".join(bad))


def test_the_exceptions_are_still_needed():
    """An exception no file needs any more is removed, so the rules stay the truth."""
    s = stale()
    assert not s, "exceptions no file needs any more: " + ", ".join(s)


def test_child_env_comes_from_the_committed_files():
    """each file allowed to give a child an environment names the committed config file(s) its values come from, and they exist"""
    for rel, cfgs in CHILD_ENV.items():
        with open(os.path.join(REPO, rel), encoding="utf-8") as f:
            text = f.read()
        for c in cfgs:
            assert os.path.isfile(os.path.join(REPO, "tools", "ros2", c)), c
            assert c in text, (rel, c)


def test_the_scan_sees_each_kind_of_use():
    """The scanner itself: one sample of each form it must catch, and the forms it must not."""
    py = 'import os\na = os.environ.get("A")\nb = os.getenv("B")\nc = os.path.expandvars("$C")\nsubprocess.run(x, env=e)\n'
    assert [n for _, n, _ in py_hits(py, py.splitlines())] == ["A", "B", "$C", "(child env)"]
    py2 = ('"""usage:\n    PYTHONNOUSERSITE=1 python3 x.py\n"""\nfrom os import environb\nlibc.getenv(b"A")\n'
           'k = "KEY=VAL, a detector parameter"\n')
    assert [n for _, n, _ in py_hits(py2, py2.splitlines())] == ["PYTHONNOUSERSITE", "A", "(ctypes)"]
    assert [m.group(1) or m.group(2) for m in LAUNCH_ENV_RE.finditer("$(env A) $(optenv B 1) $ENV{C}")] == ["A", "B", "C"]
    assert DOCKER_RE.match("ENV PATH=/x") and DOCKER_RE.match("ARG X=1") and not DOCKER_RE.match("RUN x")
    assert SH_EXPORT.search("export -f plan") and SH_EXPORT.search("export -n plan")
    sh = ('#!/bin/bash\nx=1\necho "$x ${Y:-2} $HOME"\nexport Z=3\nW=4 python3 a.py\nawk \'{print $NF}\' f\n'
          'cat <<\'EOF\'\n$Q\nEOF\nhome_dir=~\n')
    got = [n for _, n, _ in sh_hits(sh, sh.splitlines())]
    assert got == ["Y", "HOME", "Z", "W"], got
    py3 = ("from launch.actions import SetEnvironmentVariable"+chr(10)+'x = [SetEnvironmentVariable("A", "1"), AppendEnvironmentVariable("B", "2")]'+chr(10)
           +"os.execve(p, a, e)"+chr(10)+"os.spawnvpe(os.P_WAIT, p, a, e)"+chr(10)+"os.posix_spawn(p, a, e)"+chr(10)+"subprocess.run(x, env=e)"+chr(10)+"subprocess.run(x, env={})"+chr(10)
           +'k32.SetEnvironmentVariableW("A", "1")'+chr(10))
    got3 = [n for _, n, _ in py_hits(py3, py3.splitlines())]
    assert got3 == ["(env action)", "(env action)", "(env action)", "(child env)", "(child env)", "(child env)", "(child env)", "(env action)"], got3
    assert LAUNCH_ENV_ACTION_RE.search('<set_env name="A" value="1"/>') and LAUNCH_ENV_ACTION_RE.search("  - set_env: {name: A}")
    assert not LAUNCH_ENV_ACTION_RE.search("<node pkg='x'/>")
    assert [m.group(2) for m in C_RE.finditer('execve("/bin/x", argv, envp);')] == [None]
    sh = '#!/bin/bash\n#   PQ1=<checkout> bash x.sh\n: "${PQ1:?set PQ1}"\n'      # a usage comment assigns nothing
    assert [n for _, n, _ in sh_hits(sh, sh.splitlines())] == ["PQ1"]
    c = 'const char* v = std::getenv("GSC_X");  // getenv("NOT")\n'
    assert [m.group(2) for m in C_RE.finditer(c.split("//", 1)[0])] == ["GSC_X"]
    for s in ("`DET_NET_ENGINE=<engine> … bash tools/eval/bar.sh TAG`",              # the command past an elision
              'RUN_CONFIG=runs/archive/x.yaml LAUNCH_EXTRA="a:=1" tools/sim_racing/fly_milestone.sh NAME V3'):
        assert USAGE_RE.search(" " + s), s
    for s in ("run something as `NAME=value command`", "a KEY=VAL pair", "`--param DET_NET_ENGINE=/x/y.engine`"):
        assert not USAGE_RE.search(" " + s), s                   # naming the shape, or a value passed as an argument


if __name__ == "__main__":
    b, s = offenders(), stale()
    print("\n".join(b) if b else "nothing in the tree reads or sets the environment beyond the fixed rules")
    if s:
        print("exceptions no file needs any more: " + ", ".join(s))
    sys.exit(1 if b or s else 0)
