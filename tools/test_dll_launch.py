"""tools/dll_launch.py: a script and `-c` code run with the folder on the DLL search path, with no environment variable.
On Windows it calls SetDllDirectoryW with a real folder; elsewhere only the argument handling is checked (an empty folder adds nothing)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAUNCH = os.path.join(HERE, "dll_launch.py")


def run(*args):
    return subprocess.run([sys.executable, LAUNCH, *args], capture_output=True, text=True)


def test_a_script_and_code_get_their_own_argv(tmp_path):
    s = tmp_path / "s.py"
    s.write_text("import sys; print(sys.argv, __name__)")
    r = run("", "-u", str(s), "a", "b")
    assert r.returncode == 0 and r.stdout.strip() == f"[{str(str(s))!r}, 'a', 'b'] __main__"
    r = run("", "-c", "import sys; print(sys.argv)", "x")
    assert r.returncode == 0 and r.stdout.strip() == "['-c', 'x']"
    assert run("").returncode != 0 and run("", "-u").returncode != 0


def test_a_real_folder_is_accepted_on_windows(tmp_path):
    if os.name != "nt":
        return
    r = run(str(tmp_path), "-c", "print('ok')")
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr
