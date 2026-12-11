#!/usr/bin/env bash
# sync-drone.sh -- keep this laptop and one drone's Jetson in step, both directions.
#
# Every command names the drone first. The drones are the folders in jetson-mirror/target/
# (gollum, gimli); each is also an ssh alias in ~/.ssh/config.
#
#   ./sync-drone.sh DRONE            same as pull
#   ./sync-drone.sh DRONE pull       board -> laptop. ~/target is mirrored to the repo's
#                                    jetson-mirror/target/DRONE/ -- tracked in git, so what is
#                                    actually on each board has a history. It is a SEPARATE tree
#                                    from onboard/, so a pull never clobbers a newer repo copy.
#                                    ~/flightlogs goes to ~/Documents/AI Grand Prix/flightlogs/DRONE/
#                                    (local.yaml's `flightlogs:`/DRONE/ if that key is set, or
#                                    --flightlogs DIR; no environment variable), plus the logger's
#                                    console log. Every pulled run with a flight.aigplog and no
#                                    csv/ folder is exported to CSV here (one file per topic).
#                                    Then every file that differs between that drone's mirror
#                                    and the repo's onboard/ is listed.
#   ./sync-drone.sh DRONE quick RUN  ONE run, WITHOUT its camera.mkv, in seconds instead of the
#                                    minutes a pull takes over Wi-Fi (RUN = 0185_auto, or the
#                                    newest run on the board when omitted). It lands in
#                                    flightlogs/quick/DRONE/RUN, not beside the pulled runs, so
#                                    a later pull still brings the whole run with its video.
#   ./sync-drone.sh DRONE export     only the CSV export step, for runs already on the laptop
#   ./sync-drone.sh DRONE push       laptop -> board: onboard/ into ~/target, flight_client/ into
#                                    ~/flight_client and calibration/DRONE/ into ~/calibration/DRONE/
#                                    (what every launch runs first, tools/ros2/bundle.py, imports the option parser
#                                    from ~/target and the estimator from ../flight_client, and the detector reads the
#                                    drone's camera calibration from ../calibration), then restore exec bits;
#                                    runs/ (the profiles and the run files a launch names) into ~/runs;
#                                    native/ into ~/native and build the C++ modules there;
#                                    the ROS 2 graph's sources: ros2_ws/ (no build/install/log) into ~/ros2_ws, tools/ros2 and
#                                    tools/models_manifests, the few tools the graph and the day-one preflight run (see push()),
#                                    se3's heading tables (courses/pq1/traj_loop21_yaw*.csv and their manifest),
#                                    and models/ (weights and the probe files; never an engine: each board builds its own);
#                                    ~/onboard -> ~/target (the graph's repo root is ~). Offline: nothing is downloaded on the board.
#                                    Build recipe on the board: docs/runbooks/deploy-and-fly.md section 1b
#   ./sync-drone.sh DRONE both       pull, then push
#   ./sync-drone.sh DRONE diff FILE  full diff of one file, repo vs that drone's mirror
#   ./sync-drone.sh DRONE take FILE  copy one file from that drone's mirror into onboard/ (a
#                                    board-side edit you want to keep); commit it afterwards
#   ./sync-drone.sh DRONE name       write DRONE into ~/.drone_name on the board plugged in now.
#                                    Once per board, after checking by eye which drone is on the cable.
#
#   Add --wifi to any of them (./sync-drone.sh bilbo pull --wifi) to go over Wi-Fi instead of
#   the USB cable: the ssh alias used is DRONE-wifi instead of DRONE (via DRONE.local;
#   docs/runbooks/deploy-and-fly.md (section 1, Push)). The laptop must be on the same network.
#   --host ALIAS uses that ssh alias instead (e.g. --host frodo-aigp, Frodo by address on the
#   venue Wi-Fi, for when DRONE.local does not resolve); the ~/.drone_name check still applies.
#   --flightlogs DIR puts the pulled runs under DIR/DRONE/ for this call (else local.yaml's
#   `flightlogs:`, else the default above). local.example.yaml documents the file.
#
# Both Jetsons answer on 192.168.55.1 over their USB cable, so the address cannot tell them
# apart. Before any pull or push the board's ~/.drone_name must match DRONE, or nothing is
# copied: Frodo's files never land in Bilbo's mirror and the other way round.
#
# Never --delete in either direction: a file removed on one side is never silently removed
# on the other. Repo files carry no exec bit, so the push restores it on the board. The board
# has no RTC, so file times there mean nothing: transfers never compare times.
#
# Runs on Linux and on Windows (Git Bash). rsync is used when present and tar over ssh when
# not -- see the portability block below and docs/runbooks/deploy-and-fly.md (section 1, Push).

set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
home_dir=~                                     # this user's home by tilde expansion: the shell's own notation, never $HOME (tools/test_no_environment.py)
BOARD_IP=192.168.55.1

red=$'\033[31m'; grn=$'\033[32m'; yel=$'\033[33m'; off=$'\033[0m'

# local.yaml at the repository root (gitignored; local.example.yaml): this machine's settings.
# No environment variable is read for them (2026-10-02). KEY's value, `KEY_windows` first under
# Git Bash; nothing when the file or the key is not there. tools/localcfg.py reads the same file.
local_cfg() {
	local f="$HERE/local.yaml" k v
	[ -f "$f" ] || return 0
	for k in $(command -v cygpath >/dev/null 2>&1 && echo "$1_windows") "$1"; do
		v=$(sed -n "s/^$k:[[:space:]]*//p" "$f" | head -1 | tr -d '\r' \
			| sed -e 's/[[:space:]]\{1,\}#.*$//' -e 's/[[:space:]]*$//' -e "s/^[\"']//" -e "s/[\"']$//")
		if [ -n "$v" ]; then echo "$v"; return 0; fi
	done
}

# The laptop's Python for the transfer meter, the CSV export and the push's code stamp (stdlib only): local.yaml's `python:`
# (`python_windows:` under Git Bash), else python3 or python if it actually runs, else Anaconda's own.
# On Windows `python3` is often the Microsoft Store stub, which prints an error and runs nothing: the
# meter sits inside the log pull's pipe, so with the stub a pull extracted no run at all, and a push sent no code stamp
# (gimli, 2026-12-07; brought over from AIGP-PQ2).
laptop_python() {
	local c
	for c in "$(local_cfg python)" python3 python "$home_dir/AppData/Local/anaconda3/python.exe" "$home_dir/anaconda3/python.exe" \
		"$home_dir/anaconda3/bin/python"; do
		[ -n "$c" ] || continue
		if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then
			"$c" -c 'import json' >/dev/null 2>&1 && { echo "$c"; return 0; }
		fi
	done
	return 1
}

# -- portability ------------------------------------------------------------
# Linux has rsync; Git Bash on Windows does not, and its ping takes -n/-w (ms)
# rather than -c/-W (s). Everything else this script needs -- ssh, scp, tar,
# python3, diff -- is on both. With rsync the transfers are incremental and
# checksum-compared; without it they go through tar over ssh, which copies the
# whole tree every time. onboard/ is small, so that costs nothing. Flight logs
# are not, so the log pull skips run directories that already exist locally --
# see the caveat in pull_logs().
have_rsync() { command -v rsync >/dev/null 2>&1; }

# A path the way the rest of the machine spells it. Git Bash prints /c/Users/..., which
# Explorer, PowerShell and a file dialog all reject, so a pull that says where it put the
# logs has to say it in a form that can be pasted. A no-op on Linux.
winpath() {
	if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1" 2>/dev/null || echo "$1"
	else echo "$1"; fi
}

# The last thing a pull prints: the two parent directories it wrote to, and how many runs are
# in the log one. Both are easy to lose in the scroll of a transfer, and the log root moves
# with local.yaml's `flightlogs:` and --flightlogs, so it is never safe to assume where it went.
where_it_went() {
	local n
	n=$(find "$LOGS_LOCAL" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
	echo "${grn}== where it went${off}"
	echo "   flight logs  ($n runs): $(winpath "$LOGS_LOCAL")"
	echo "   board mirror (tracked): $(winpath "$MIRROR")"
	echo "   the log root is $LOGS_FROM"
}

ping1() {
	case "${OSTYPE:-}" in
		msys*|cygwin*|win32) ping -n 1 -w 2000 "$1" >/dev/null 2>&1 ;;
		*)                   ping -c 1 -W 2 "$1"    >/dev/null 2>&1 ;;
	esac
}

# laptop dir -> board dir. Adds and overwrites, never deletes, either way.
#   send_tree SRC DST [EXCLUDE ...]: each EXCLUDE is a name or glob left out, at any depth (a bare name such as 'build' is safe
#   where no folder in the tree has that name, which the callers know).
send_tree() {
	local src=$1 dst=$2 x rx=() tx=()
	shift 2
	for x in "$@"; do rx+=(--exclude "$x"); tx+=(--exclude "$x"); done
	if have_rsync; then
		ssh "$HOST" "mkdir -p $dst"     # rsync makes only the last folder of a path, so ~/calibration/DRONE would fail on a board with no ~/calibration
		rsync -rlvc --no-perms --no-times --exclude __pycache__ --exclude '*.pyc' \
			--exclude '*.so' --exclude '*.build-hash' "${rx[@]+"${rx[@]}"}" \
			"$src/" "$HOST:$dst/" | grep -v '/$' | sed '/^sent \|^total size\|^sending/d'
	else
		tar -C "$src" --exclude __pycache__ --exclude '*.pyc' --exclude '*.so' --exclude '*.build-hash' "${tx[@]+"${tx[@]}"}" -cf - . \
			| ssh "$HOST" "mkdir -p $dst && tar -C $dst -xmf - && ls -1 $dst | wc -l | xargs -I{} echo '{} entries on the board'"
	fi
}

# repo files (paths relative to the repo root) -> a board dir, keeping their relative paths (tar over ssh: a few small files)
send_files() {
	local dst=$1 f
	shift
	for f in "$@"; do [ -e "$HERE/$f" ] || { echo "${red}send_files: $f is not in this checkout${off}"; return 1; }; done
	tar -C "$HERE" -cf - "$@" | ssh "$HOST" "mkdir -p $dst && tar -C $dst -xmf -"
}

# board dir -> laptop dir.
fetch_tree() {
	local src=$1 dst=$2
	mkdir -p "$dst"
	if have_rsync; then
		rsync -rlc --exclude __pycache__ --exclude '*.pyc' -v "$HOST:$src/" "$dst/" \
			| grep -v '/$' | sed '/^sent \|^total size\|^receiving/d'
	else
		ssh "$HOST" "tar -C $src --exclude __pycache__ --exclude '*.pyc' -cf - ." \
			| tar -C "$dst" -xmf -
	fi
}

# laptop dir -> laptop dir (the board mirror).
copy_tree() {
	local src=$1 dst=$2
	mkdir -p "$dst"
	if have_rsync; then
		rsync -rlc --exclude __pycache__ --exclude '*.pyc' "$src/" "$dst/"
	else
		tar -C "$src" --exclude __pycache__ --exclude '*.pyc' -cf - . | tar -C "$dst" -xmf -
	fi
}

# Flight logs, one directory per run.
#
# CAVEAT without rsync: a run directory that already exists locally is skipped
# whole. That is right for finished runs -- they never change -- but a run still
# being written when it was first pulled stays truncated on the laptop. Delete
# the local copy to force a re-fetch.
pull_logs() {
	mkdir -p "$LOGS_LOCAL"
	if have_rsync; then
		rsync -rlt --info=progress2 "$HOST:~/flightlogs/" "$LOGS_LOCAL/"
		return
	fi
	local runs run want=()
	runs=$(ssh "$HOST" 'ls -1 ~/flightlogs 2>/dev/null' || true)
	[ -n "$runs" ] || { echo "no runs on the board"; return; }
	while read -r run; do
		[ -n "$run" ] || continue
		[ -d "$LOGS_LOCAL/$run" ] && continue
		want+=("$run")
	done <<< "$runs"
	if [ ${#want[@]} -eq 0 ]; then
		echo "every run on the board is already here ($(echo "$runs" | wc -l) total)"
		return
	fi
	echo "fetching ${#want[@]} new run(s): ${want[*]}"
	local total
	total=$(ssh "$HOST" "cd ~/flightlogs && du -scb ${want[*]} | tail -1 | cut -f1")
	ssh "$HOST" "tar -C ~/flightlogs -cf - ${want[*]}" | meter "$total" | tar -C "$LOGS_LOCAL" -xf -
}

# One run, without its video: the few MB a report needs, in seconds over Wi-Fi.
#
# It lands in $LOGS_ROOT/quick/DRONE/RUN, NOT beside the pulled runs, because a
# run folder that exists in flightlogs/DRONE/ makes the next pull skip that run
# whole (the CAVEAT above) -- the quick copy would cost you the video for good.
# The run stays on the board; pull it properly when there is time.
quick_log() {
	local run=${1:-}
	[ -n "$run" ] || run=$(ssh -o ConnectTimeout=8 "$HOST" 'ls -1 ~/flightlogs 2>/dev/null | grep -E "_(auto|manual|bench|walk)$" | tail -1')
	[ -n "$run" ] || { echo "${yel}no run on the board${off}"; return 1; }
	run=$(basename "$run")
	ssh -o ConnectTimeout=8 "$HOST" "test -d ~/flightlogs/$run" || { echo "${red}no run '$run' on the board${off}"; return 1; }
	local dst="$QUICK_LOCAL/$run"
	mkdir -p "$dst"
	local total
	total=$(ssh -o ConnectTimeout=8 "$HOST" "cd ~/flightlogs/$run && du -scb --exclude='*.mkv' . | tail -1 | cut -f1")
	echo "${grn}== quick: $BOARD:~/flightlogs/$run (no video) -> $dst${off}"
	ssh -o ConnectTimeout=8 "$HOST" "tar -C ~/flightlogs --exclude='*.mkv' -cf - $run" | meter "$total" | tar -C "$QUICK_LOCAL" -xf -
	# the CSVs too, as a pull would: a report or a plot wants them and they cost nothing
	if [ -f "$dst/flight.aigplog" ] && [ ! -d "$dst/csv" ]; then
		"$py" "$HERE/onboard/export_aigplog.py" "$dst/flight.aigplog" >/dev/null 2>"$dst/csv-export.err" 			&& rm -f "$dst/csv-export.err" 			|| echo "${yel}csv export failed: see $dst/csv-export.err${off}"
	fi
	echo "${grn}== $dst${off}  (the video and the run itself are still on the board)"
}

# stdin to stdout unchanged, with an ASCII bar on stderr against $1 bytes ($py: stdlib only, no tqdm).
meter() {
	"$py" -c '
import sys
total, done = max(int(sys.argv[1]) if sys.argv[1].isdigit() else 0, 1), 0
while True:
    b = sys.stdin.buffer.read(1 << 20)
    if not b:
        break
    sys.stdout.buffer.write(b)
    done += len(b)
    n = min(30, 30 * done // total)
    sys.stderr.write("\r[%-30s] %3d%%  %d / %d MB" % ("#" * n, min(100, 100 * done // total), done >> 20, total >> 20))
    sys.stderr.flush()
sys.stderr.write("\n")
' "$1"
}

drones() { (cd "$HERE/jetson-mirror/target" && ls -d */ 2>/dev/null | tr -d / | tr '\n' ' '); }
usage() {
	echo "usage: $0 DRONE [pull|quick [RUN]|push|both|export|diff FILE|take FILE|name] [--wifi|--host ALIAS] [--flightlogs DIR]   drones: $(drones)"
	exit 2
}

LINK=usb
HOST_ALIAS=""
LOGS_ARG=""
args=()
want_host=0
want_logs=0
for a in "$@"; do
	if [ "$want_host" = 1 ]; then HOST_ALIAS="$a"; want_host=0
	elif [ "$want_logs" = 1 ]; then LOGS_ARG="$a"; want_logs=0
	elif [ "$a" = "--flightlogs" ]; then want_logs=1
	elif [ "$a" = "--wifi" ]; then LINK=wifi
	elif [ "$a" = "--host" ]; then LINK=wifi; want_host=1        # --host ALIAS: this ssh alias for the board
	else args+=("$a"); fi
done
[ "$want_host" = 0 ] || { echo "--host takes an ssh alias (e.g. frodo-aigp, docs/runbooks/deploy-and-fly.md (section 1, Push))"; exit 2; }
[ "$want_logs" = 0 ] || { echo "--flightlogs takes a directory"; exit 2; }
set -- "${args[@]+"${args[@]}"}"

BOARD=${1:-}
case "$BOARD" in
	-h|--help|help|'') sed -n '2,54p' "$0"; exit 0 ;;
esac
[ -d "$HERE/jetson-mirror/target/$BOARD" ] || { echo "${yel}unknown drone '$BOARD'${off}"; usage; }
shift
# The drone name picks the mirror, the logs and the ~/.drone_name check; HOST is the ssh alias
# for the link in use (DRONE over USB, DRONE-wifi over Wi-Fi by mDNS name, or --host ALIAS: a
# by-address alias such as frodo-aigp when DRONE.local does not resolve, docs/runbooks/deploy-and-fly.md (section 1, Push)). The
# ~/.drone_name check below is what makes any alias safe to use.
if [ "$LINK" = wifi ]; then
	HOST="${HOST_ALIAS:-$BOARD-wifi}"
	BOARD_IP=$(ssh -G "$HOST" 2>/dev/null | awk '$1 == "hostname" {print $2}')
else
	HOST="$BOARD"
fi
MIRROR="$HERE/jetson-mirror/target/$BOARD"
# The laptop's log folder: --flightlogs DIR, else local.yaml's `flightlogs:` (a Windows path
# works too), else the default. Not an environment variable (AIGP_FLIGHTLOGS until 2026-10-02).
LOGS_ROOT=$(local_cfg flightlogs)
if [ -n "$LOGS_ARG" ]; then LOGS_ROOT="$LOGS_ARG"; LOGS_FROM="--flightlogs $LOGS_ARG"
elif [ -n "$LOGS_ROOT" ]; then LOGS_FROM="local.yaml's flightlogs: $LOGS_ROOT (remove the key for the default ~/Documents/AI Grand Prix/flightlogs)"
else LOGS_ROOT="$home_dir/Documents/AI Grand Prix/flightlogs"; LOGS_FROM="the default ~/Documents/AI Grand Prix/flightlogs (no flightlogs: in local.yaml, no --flightlogs)"
fi
case "$LOGS_ROOT" in "~/"*) LOGS_ROOT="$home_dir/${LOGS_ROOT#\~/}" ;; esac
if command -v cygpath >/dev/null; then LOGS_ROOT=$(cygpath -u "$LOGS_ROOT"); fi
LOGS_LOCAL="$LOGS_ROOT/$BOARD"
py=$(laptop_python) || { echo "${red}no Python that runs on this laptop: set python: (python_windows: under Git Bash) in local.yaml (local.example.yaml)${off}"; exit 1; }
# Where `quick` puts a run fetched without its video: deliberately NOT in LOGS_LOCAL (a run
# folder that exists there makes the next pull skip that run whole, video and all).
QUICK_LOCAL="$LOGS_ROOT/quick/$BOARD"

reach_board() {
	# ssh is the real test; ping over the USB link is flaky right after a reconnect.
	local i
	for i in 1 2 3; do
		ssh -o ConnectTimeout=8 -o BatchMode=yes "$HOST" true 2>/dev/null && return 0
		sleep 2
	done
	if ping1 "$BOARD_IP"; then
		echo "${red}$BOARD_IP answers ping but ssh $HOST does not.${off}"
		echo "Either the other drone is on the cable (its host key does not match $BOARD's), this is"
		echo "the first contact with $BOARD (run 'ssh $HOST' once and accept the key), or the"
		echo "'$HOST' entry in ~/.ssh/config or the key is wrong."
	elif [ "$LINK" = wifi ]; then
		echo "${red}no answer from $BOARD_IP ($HOST): is the laptop on the same Wi-Fi network as the drone?${off}"
		echo "Check with the cable: ssh $BOARD nmcli -t con show --active   (docs/runbooks/deploy-and-fly.md (section 1, Push)), then retry."
	else
		echo "${red}no answer from $BOARD_IP: the Jetson is not on the USB link.${off}"
		echo "Reseat the USB cable to the board and wait ~10 s for the enx... interface, then retry."
	fi
	exit 1
}

need_board() {
	# Reachable AND the board says it is this drone.
	reach_board
	local name
	name=$(ssh "$HOST" 'cat ~/.drone_name 2>/dev/null' | tr -d '[:space:]')
	[ "$name" = "$BOARD" ] && return 0
	if [ -z "$name" ]; then
		echo "${red}the board on the cable has no ~/.drone_name, so it cannot be told apart from the other drone.${off}"
		echo "Check by eye which drone is plugged in; if it is $BOARD, run: $0 $BOARD name"
	else
		echo "${red}the board on the cable is '$name', not '$BOARD'. Nothing copied.${off}"
		echo "Use: $0 $name ${cmd:-pull}"
	fi
	exit 1
}

set_name() {
	reach_board
	local name
	name=$(ssh "$HOST" 'cat ~/.drone_name 2>/dev/null' | tr -d '[:space:]')
	if [ -n "$name" ] && [ "$name" != "$BOARD" ]; then
		echo "${red}this board already calls itself '$name'. Not renamed; if that is wrong, edit ~/.drone_name on the board by hand.${off}"
		exit 1
	fi
	ssh "$HOST" "echo $BOARD > ~/.drone_name" && echo "${grn}board named $BOARD (~/.drone_name)${off}"
}

drift() {
	# Files that differ between the repo's onboard/ and the board mirror, either way.
	local out
	out=$(diff -rq --exclude __pycache__ --exclude '*.pyc' --exclude .gitkeep "$HERE/onboard" "$MIRROR" 2>/dev/null \
		| sed -e "s|$HERE/onboard/||" -e "s|$MIRROR/||" \
		      -e 's/^Files \(.*\) and \(.*\) differ$/  differs:      \1/' \
		      -e 's/^Only in \(.*\): \(.*\)$/  only in \1: \2/' \
		| sed -e "s|only in $HERE/onboard:|only in repo :|" -e "s|only in $HERE/onboard|only in repo |" \
		      -e "s|only in $MIRROR:|only in board:|" -e "s|only in $MIRROR|only in board|")
	if [ -z "$out" ]; then
		echo "${grn}$BOARD and repo onboard/ are identical${off}"
	else
		echo "${yel}$BOARD vs repo onboard/ (repo files you changed and have not pushed show as 'differs' too):${off}"
		echo "$out"
		echo "  ./sync-drone.sh $BOARD diff FILE   to see one;   ./sync-drone.sh $BOARD take FILE   to adopt the board's copy"
	fi
}

pull() {
	mkdir -p "$MIRROR" "$LOGS_LOCAL"
	echo "${grn}== pull: $BOARD:~/target -> $(winpath "$MIRROR")${off}"
	fetch_tree "~/target" "$MIRROR"
	echo "${grn}== pull: $BOARD:~/flightlogs -> $(winpath "$LOGS_LOCAL")${off}"
	pull_logs
	if ssh "$HOST" test -f '~/.sysid_logger/console.log'; then
		scp -q "$HOST:~/.sysid_logger/console.log" "$LOGS_LOCAL/console.log" && echo "logger console -> $LOGS_LOCAL/console.log"
	fi
	export_logs
	echo "${grn}== drift${off}"
	drift
	where_it_went
}

export_logs() {
	# Every pulled run that has a binary log but no csv/ yet gets one CSV per topic,
	# written here on the laptop (export_aigplog.py needs only the standard library: $py).
	local n=0 log run
	for log in "$LOGS_LOCAL"/*/flight.aigplog; do
		[ -f "$log" ] || continue
		run=$(dirname "$log")
		[ -d "$run/csv" ] && continue
		if "$py" "$HERE/onboard/export_aigplog.py" "$log" >/dev/null 2>"$run/csv-export.err"; then
			rm -f "$run/csv-export.err"; n=$((n + 1))
		else
			echo "${yel}export failed for $(basename "$run"): see $run/csv-export.err${off}"
		fi
	done
	echo "${grn}== csv: $n run(s) exported; every run with flight.aigplog now has a csv/ folder${off}"
}

push() {
	# The board is not a git checkout: say which code this push is, from the checkout it comes from (tools/code_revision.py): the commit,
	# whether the tree is dirty and the hash of the edits. The launch records it (launch_record.code_record) in every run's resolved_run.json.
	echo "${grn}== push: ~/code_revision.json (which commit this is, and whether the tree was dirty)${off}"
	stamp=$(mktemp) || return 1
	if "$py" -s "$HERE/tools/code_revision.py" --out "$stamp"; then
		scp -q "$stamp" "$HOST:~/code_revision.json" || { rm -f "$stamp"; echo "${red}push FAILED: code_revision.json transfer failed${off}"; return 1; }
	else
		echo "${red}no code_revision.json (git could not say): the board's runs will not say which commit they flew${off}"
	fi
	rm -f "$stamp"
	echo "${grn}== push: onboard/ -> $BOARD:~/target${off}"
	send_tree "$HERE/onboard" "~/target" || { echo "${red}push FAILED: onboard/ transfer failed${off}"; return 1; }
	ssh "$HOST" 'cd ~/target && chmod +x *.sh *.py msp/*.sh msp/*.py' && echo "exec bits restored on the board" || { echo "${red}push FAILED: chmod on ~/target failed${off}"; return 1; }
	# Every interactive terminal on the board sources ROS 2 and the workspace (onboard/ros_in_every_shell.sh: one marked
	# block in ~/.bashrc, refreshed on each push; scripts and `ssh board command` are unchanged).
	ssh "$HOST" 'bash ~/target/ros_in_every_shell.sh' || echo "${yel}could not set up ROS 2 in the board's terminals (onboard/ros_in_every_shell.sh); the push goes on${off}"
	# seqlib/args.py resolves REPO = dirname(~/target) = ~, so the estimator, the gate
	# detector and this drone's camera calibration go beside ~/target under the same names.
	echo "${grn}== push: flight_client/ -> $BOARD:~/flight_client, calibration/$BOARD/ -> ~/calibration/$BOARD${off}"
	send_tree "$HERE/flight_client" "~/flight_client" || { echo "${red}push FAILED: flight_client/ transfer failed${off}"; return 1; }
	send_tree "$HERE/calibration/$BOARD" "~/calibration/$BOARD" || { echo "${red}push FAILED: calibration/$BOARD/ transfer failed${off}"; return 1; }
	# The profiles and the run files a launch names: seqlib/args.py resolves --profile and --run-config against
	# ~/runs on the board (REPO is dirname(~/target) = ~ there), and a run file is runs/planned/NAME.yaml.
	echo "${grn}== push: runs/ -> $BOARD:~/runs${off}"
	send_tree "$HERE/runs" "~/runs" || { echo "${red}push FAILED: runs/ transfer failed${off}"; return 1; }
	# The C++ estimator and detector (native/README.md): sources to ~/native, built on the board
	# into ~/flight_client for its own Python (the laptop's .so files are never sent). Rebuilt only
	# when a source, header or flag changed. A failed build leaves no module: the Python path
	# still runs, and --native both / --native-est on then refuse to start rather than fall back.
	# The v2 detector gets its CUDA dense stage whenever the board has nvcc (build.sh's default
	# since 2026-09-20; before that this rebuilt a CUDA board CPU-only on every push).
	echo "${grn}== push: native/ -> $BOARD:~/native, built there${off}"
	# Sources only: build/ (the CUDA stages' objects, native/build/) and any object or archive are the laptop's x86-64 output; sent, they
	# overwrote the board's aarch64 objects while its build stamps still matched, and the next relink failed (audit 2026-12-05)
	send_tree "$HERE/native" "~/native" build '*.o' '*.a' '*.obj' || { echo "${red}push FAILED: native/ transfer failed${off}"; return 1; }
	if ssh "$HOST" 'bash ~/native/build.sh --if-changed'; then
		echo "native modules ready on the board"
	else
		echo "${red}push FAILED: native build FAILED on the board${off}"
		return 1
	fi
	# The ROS 2 graph (docs/runbooks/deploy-and-fly.md section 1b): its sources and what its launch reads, all from this checkout,
	# over the same link. The graph's repo root is the board's ~ (aigp_nodes records it at build time), where start_sequence.py's
	# tree is called ~/target, so ~/onboard is a link to it. Nothing is built here (ros2_ws/build.sh takes minutes): section 1b does
	# that on the board, so TensorRT and CUDA are the board's own. No engine is sent (a laptop's is the wrong TensorRT and GPU).
	echo "${grn}== push: ros2_ws/ (sources) -> $BOARD:~/ros2_ws, tools/ros2, tools/models_manifests and the preflight's tools -> ~/tools${off}"
	send_tree "$HERE/ros2_ws" "~/ros2_ws" build install log || { echo "${red}push FAILED: ros2_ws/ transfer failed${off}"; return 1; }
	send_tree "$HERE/tools/ros2" "~/tools/ros2" || { echo "${red}push FAILED: tools/ros2/ transfer failed${off}"; return 1; }
	send_tree "$HERE/tools/models_manifests" "~/tools/models_manifests" || { echo "${red}push FAILED: tools/models_manifests/ transfer failed${off}"; return 1; }
	# tools/replay/preflight_standins.yaml: the preflight's replay reads its stand-ins there (not sent before 2026-11-23: on the
	# board its replay rows failed, 'the check itself failed'); tools/look_eval.py: the look through every mode (its sheet: the laptop);
	# tools/time_detector.py + tools/replay/timing_clips.yaml: every mode timed on real clips with a margin verdict (the clips go with models/)
	send_files "~" tools/fetch_models.sh tools/preflight_day_one.py tools/localcfg.py tools/replay/make_excerpt.py tools/replay/cases.yaml \
		tools/replay/preflight_standins.yaml tools/look_eval.py tools/time_detector.py tools/replay/timing_clips.yaml \
		local.example.yaml || { echo "${red}push FAILED: ROS 2 tools transfer failed${off}"; return 1; }
	# Every course (onboard/seqlib/course.py, 2026-12-06): courses/NAME/course.json, its se3 heading tables and their manifest (PQ1's
	# too since 2026-12-08: courses/pq1/, read by onboard/seqlib/args.py and seqlib/tilt_tables.py when the bundle is made), and a walked
	# course's own map and knots (tools/course/walked_course.py). Every table goes, the paced variants too (tools/test_push_ships.py:
	# every table a run file names is sent). A run's `course:` is read from ~/courses; without it every run is refused
	echo "${grn}== push: courses/ -> $BOARD:~/courses${off}"
	send_tree "$HERE/courses" "~/courses" || { echo "${red}push FAILED: courses/ transfer failed${off}"; return 1; }
	echo "${grn}== push: models/ -> $BOARD:~/models (weights and probe files; engines are built on the board; models/learned/obsolete/ stays here)${off}"
	if [ -d "$HERE/models" ]; then
		send_tree "$HERE/models" "~/models" '*.engine' '*.engine.json' '*.engine.log' '*.engine.dcc' 'timing.cache' 'obsolete' || { echo "${red}push FAILED: models/ transfer failed${off}"; return 1; }
	else
		echo "${yel}no models/ here: tools/fetch_models.sh --from DIR first (docs/runbooks/get-the-models.md); nothing sent${off}"
	fi
	ssh "$HOST" 'ln -sfn ~/target ~/onboard; chmod +x ~/ros2_ws/build.sh ~/ros2_ws/install_deps.sh ~/tools/fetch_models.sh ~/tools/preflight_day_one.py 2>/dev/null; true' \
		&& echo "~/onboard -> ~/target, exec bits restored on the board's scripts" || { echo "${red}push FAILED: board symlink/chmod step failed${off}"; return 1; }
	# The mirror now equals what was just pushed, for those files.
	mkdir -p "$MIRROR"
	copy_tree "$HERE/onboard" "$MIRROR"
}

cmd=${1:-pull}
case "$cmd" in
	pull) need_board; pull ;;
	quick) need_board; quick_log "${2:-}" ;;
	push) need_board; push ;;
	both) need_board; pull; push ;;
	export) export_logs ;;
	name) set_name ;;
	diff) [ -n "${2:-}" ] || usage; diff -u "$MIRROR/$2" "$HERE/onboard/$2" && echo "identical" ;;
	take) [ -n "${2:-}" ] || usage; mkdir -p "$(dirname "$HERE/onboard/$2")"; cp -v "$MIRROR/$2" "$HERE/onboard/$2" ;;
	*) echo "${yel}unknown command '$cmd'${off}"; usage ;;
esac
