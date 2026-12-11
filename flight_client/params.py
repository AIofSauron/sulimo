"""Every tunable of the flight stack, from ONE file: flight_client/params.yaml.

Until 2026-09-21 these were ~165 environment variables read at ~190 sites, nearly all at
import (`X = _envf('ESKF15_X', 2.0)`). What that cost: `LOC_MAX_RANGE_M: 80` sat in a run
yaml's `env:` block and silently beat the code's 20 on every flight; meta.json's env_snapshot
filtered by prefix and never recorded LOC_*; whether a value took effect depended on import
order against one `os.environ.update`; an `export` typed on the board overrode everything,
unrecorded. This module is the replacement, and it is deliberately small:

    import params
    LEVEL_FC_SIGMA_DEG = params.get('ESKF15_LEVEL_FC_SIGMA_DEG')     # at import, as before

    params.override({'LOC_MAX_RANGE_M': 18}, 'runs/course.yaml')      # a layer, BEFORE the read
    params.snapshot()      # {name: {'value': ..., 'source': ...}} for EVERY key -> meta.json
    params.provenance()    # {name: source} for the keys some layer changed

The rules (each one is a bug that happened):
  * an unknown name raises, in get() and in override(): a typo is never a silent default;
  * override() of a key some module has ALREADY READ, to a different value, raises and names
    the module: a late override can never silently do nothing. (The same value again is
    accepted -- parse_args runs many times in one test process -- and only relabels the source);
  * a value that does not parse as the key's type raises AT THE OVERRIDE. The old readers
    disagreed here (eskf15._envf fell back to the default without a word, gate_detector's
    float(...) crashed at import); refusing is the one deliberate tightening in this move;
  * the environment is not a source, and is not read at all (2026-11-11: no code in the repository reads or sets an
    environment variable, tools/test_no_environment.py). A variable named like a parameter in the shell does nothing.

Types come from the yaml default: true/false -> bool, 3 -> int, 3.0 -> float, 'x' -> str,
[a, b, c] -> a 3-vector. A key whose default is null ("not set": the C++ default, a value
derived in the module, the calibration file's own number) names its type under `_nullable:`.
Overrides may be typed (a run yaml's `params:`) or strings (`--param NAME=VALUE`); a string is
parsed the way the environment's was: float('..'), int('..'), and for a bool 1/0, true/false,
on/off (case-blind) -- nothing else, because the old readers did not agree on anything else.

stdlib + yaml only: importable on the board, in the spawned vision worker and in a `python -c`.
A spawned process does not inherit overrides (it re-imports everything), so the parent ships
them: `cfg['params'] = params.export()` and the child's FIRST act is `params.apply_export(...)`.
"""
import os
import sys

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.yaml")
FILE_SOURCE = "flight_client/params.yaml"

_TRUE, _FALSE = ("1", "true", "on"), ("0", "false", "off")


class ParamError(ValueError):
    """An unknown name, an unparseable value, or a late override."""


_defaults = {}      # name -> typed default (None = not set)
_types = {}         # name -> 'bool' | 'int' | 'float' | 'str' | 'vec3'
_values = {}        # name -> current typed value
_sources = {}       # name -> FILE_SOURCE, or the label of the override that set it
_read = {}          # name -> (module, value): the first import-time read, which freezes it
_loaded = False


def _type_of(name, default, nullable):
    if default is None:
        t = nullable.get(name)
        if t not in ("bool", "int", "float", "str", "vec3"):
            raise ParamError("%s: %s defaults to null and `_nullable:` does not name its type"
                             % (FILE_SOURCE, name))
        return t
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    if isinstance(default, str):
        try:                      # PyYAML reads 1e-3 (no dot) as a STRING: catch the slip here
            float(default)
        except ValueError:
            return "str"
        raise ParamError("%s: %s: %r is a string that looks like a number (write 1.0e-3, not 1e-3)"
                         % (FILE_SOURCE, name, default))
    if isinstance(default, list) and len(default) == 3:
        return "vec3"
    raise ParamError("%s: %s: unsupported default %r" % (FILE_SOURCE, name, default))


def _load():
    global _loaded
    if _loaded:
        return
    import yaml
    with open(FILE, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    nullable = doc.pop("_nullable", None) or {}
    for name, default in doc.items():
        t = _type_of(name, default, nullable)
        _types[name] = t
        _defaults[name] = None if default is None else _coerce(name, t, default, FILE_SOURCE)
    stray = sorted(set(nullable) - set(doc))
    if stray:
        raise ParamError("%s: `_nullable:` names keys that do not exist: %s" % (FILE_SOURCE, stray))
    _values.update(_defaults)
    _sources.update({k: FILE_SOURCE for k in _defaults})
    _loaded = True


def _coerce(name, t, v, source):
    """`v` (typed, or the string the environment used to carry) as the key's type."""
    def bad(why):
        return ParamError("%s: %r is not %s (%s)" % (name, v, why, source))
    if v is None:
        if _loaded and _defaults.get(name) is None:
            return None
        raise bad("a value: null is only legal for a key whose default is null")
    if t == "bool":
        if isinstance(v, bool):
            return v
        if isinstance(v, int) and v in (0, 1):
            return bool(v)
        s = str(v).strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        raise bad("a switch: 1/0, true/false or on/off")
    if t == "int":
        if isinstance(v, bool):
            raise bad("an integer")
        if isinstance(v, float):
            if v != int(v):
                raise bad("an integer")
            return int(v)
        try:
            return int(v)
        except (TypeError, ValueError):
            raise bad("an integer") from None
    if t == "float":
        if isinstance(v, bool):
            raise bad("a number")
        try:
            return float(v)
        except (TypeError, ValueError):
            raise bad("a number") from None
    if t == "vec3":
        # eskf15._env3: 'a,b,c' (';' too) per axis, or a bare 'a' broadcast to all three
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return [float(v)] * 3
        try:
            parts = ([float(x) for x in v.replace(";", ",").split(",") if x.strip() != ""]
                     if isinstance(v, str) else [float(x) for x in v])
        except (TypeError, ValueError):
            raise bad("three numbers") from None
        if len(parts) == 1:
            return parts * 3
        if len(parts) != 3:
            raise bad("one number or three")
        return parts
    return v if isinstance(v, str) else str(v)


def _known(name, what=None):
    _load()
    if name not in _defaults:
        import difflib
        near = difflib.get_close_matches(str(name), list(_defaults), n=3)
        raise ParamError("%sunknown parameter %r%s (every parameter is a key of %s)"
                         % ("" if what is None else "%s: " % what, name,
                            (" -- did you mean %s?" % ", ".join(near)) if near else "", FILE_SOURCE))


def get(name, live=False, derived=None):
    """The parameter's value, typed. An import-time read (the default) FREEZES the key: a later
    override to anything else raises. `live=True` is for the few readers that ask at call time
    (gate_detector.detector_mode, the v2 speed knobs) and so do see a later override. `derived`
    is what a null-default key means when no layer set it (DET_C2BLOOM: off with a calibration)."""
    _known(name)
    v = _values[name]
    if not live and name not in _read:
        _read[name] = (sys._getframe(1).f_globals.get("__name__", "?"), v)
    if v is None:
        return derived
    return list(v) if isinstance(v, list) else v


def default(name):
    """The file's default, whatever the layers say (a reader that wants 'was this set?')."""
    _known(name)
    v = _defaults[name]
    return list(v) if isinstance(v, list) else v


def _apply(mapping, source, weak):
    _load()
    todo = {}
    for name, v in dict(mapping).items():
        _known(name, str(source))
        if weak and _sources[name] != FILE_SOURCE:
            continue
        new = _coerce(name, _types[name], v, source)
        if name in _read and _read[name][1] != new:
            raise ParamError(
                "%s: override to %r (%s) comes AFTER module %s already read it as %r -- it would "
                "silently do nothing there. Apply overrides before importing the module"
                % (name, new, source, _read[name][0], _read[name][1]))
        todo[name] = new
    for name, new in todo.items():            # all or nothing: nothing applied if one raised
        _values[name] = new
        _sources[name] = str(source)
    return sorted(todo)


def override(mapping, source):
    """Layer `mapping` ({NAME: value}) over what is there; `source` is the label snapshot()
    and meta.json will show ('runs/course.yaml', 'derived: --native both', 'cli --param')."""
    return _apply(mapping, source, weak=False)


def setdefault(mapping, source):
    """override() for the keys NO layer has set yet: an entry point's own default
    (start_sequence's VIS_OBSERVE_BUDGET_MS), which anything explicit beats."""
    return _apply(mapping, source, weak=True)


def snapshot():
    """{name: {'value': v, 'source': s}} for EVERY parameter -- what meta.json stores."""
    _load()
    return {k: {"value": _values[k], "source": _sources[k]} for k in sorted(_values)}


def provenance():
    """{name: source} for the parameters a layer changed (the rest are the file's)."""
    _load()
    return {k: s for k, s in sorted(_sources.items()) if s != FILE_SOURCE}


def export():
    """The overrides in force as [[name, value, source], ...] (plain data: it pickles and it
    reprs), for a process that will re-import everything -- see apply_export."""
    _load()
    return [[k, _values[k], _sources[k]] for k in sorted(_sources) if _sources[k] != FILE_SOURCE]


def apply_export(rows, extra_source=None):
    """A child's first act, before it imports any flight module: install the parent's layers
    under their own source labels."""
    for name, value, source in rows:
        override({name: value}, source if extra_source is None else "%s (%s)" % (source, extra_source))


def parse_assignments(items, what="--param"):
    """['NAME=VALUE', ...] -> {NAME: 'VALUE'} for a tool's repeatable --param option."""
    out = {}
    for item in items or ():
        name, sep, value = str(item).partition("=")
        if not sep or not name.strip():
            raise ParamError("%s %r: write NAME=VALUE" % (what, item))
        out[name.strip()] = value
    return out


def add_cli(ap):
    """The `--param NAME=VALUE` option every laptop tool carries (repeatable)."""
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                    help="override one parameter of flight_client/params.yaml for this run "
                         "(repeatable); replaces the environment variables of the same names")


def apply_cli(a, source="cli --param"):
    """Apply a parsed `--param` list; call it BEFORE importing eskf15 / gate_detector / ..."""
    return override(parse_assignments(getattr(a, "param", None)), source)


def _reset_for_tests():
    """Forget every override and every read (a test that re-imports a module under a second
    configuration; never called on the flight path)."""
    global _loaded
    for d in (_defaults, _types, _values, _sources, _read):
        d.clear()
    _loaded = False


def apply_argv(argv, source="cli --param"):
    """Apply the `--param NAME=VALUE` (or `--param=NAME=VALUE`) tokens of a command line BEFORE
    the tool's own parser runs -- for a tool whose flight imports sit at module level
    (tools/native/*.py). Returns the names applied; the tool's parser still lists the option
    (add_cli) so --help shows it and argparse accepts it."""
    items, i = [], 0
    while i < len(argv):
        t = argv[i]
        if t == "--param" and i + 1 < len(argv):
            items.append(argv[i + 1])
            i += 1
        elif t.startswith("--param="):
            items.append(t[len("--param="):])
        i += 1
    return override(parse_assignments(items), source)
