#!/usr/bin/env bash
# autolog.sh -- install and manage the boot-time flight logger (sysid-logger.service).
#
#   sudo ./autolog.sh install     render sysid-logger.service for this directory and user,
#                                 enable it, start it now
#   sudo ./autolog.sh remove      stop, disable and delete the service
#   sudo ./autolog.sh start|stop|restart
#        ./autolog.sh status      service state, current run directory, disk, last events
#        ./autolog.sh log         follow the service console (journalctl -f)
#        ./autolog.sh runs        the run directories, newest first, with sizes
#
# What it runs:  sysid_logger.py --armed-only --no-status-line --name flight
# from boot, as the owner of this folder: nothing is written while the FC is disarmed,
# each flight becomes ~/flightlogs/NNNN_flight/ with 10 s of pre-roll (IMU, status
# and video) in front of it. See the header of sysid-logger.service.
#
# The service holds the FC's UART and the camera: stop it (sudo ./autolog.sh stop) before any
# launch, manual_flight.py or calibration. No flight needs it; they record themselves.

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
UNIT=sysid-logger
TEMPLATE="$HERE/$UNIT.service"
TARGET="/etc/systemd/system/$UNIT.service"
OWNER=$(stat -c %U "$HERE")            # not `id -un`: that is root under sudo
home_dir=$(getent passwd "$OWNER" | cut -d: -f6)

bold=$'\e[1m'; red=$'\e[31m'; grn=$'\e[32m'; yel=$'\e[33m'; off=$'\e[0m'
ok()   { printf '  %sOK%s    %s\n' "$grn" "$off" "$*"; }
warn() { printf '  %sWARN%s  %s\n' "$yel" "$off" "$*"; }
bad()  { printf '  %sFAIL%s  %s\n' "$red" "$off" "$*"; }
need_root() { [ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }; }

outdir() {
	python3 - "$HERE/sysid_logger.yaml" "$home_dir" <<-'EOF' 2>/dev/null || echo "$home_dir/flightlogs"
	import sys, yaml
	d = (yaml.safe_load(open(sys.argv[1])) or {}).get("output", {}).get("dir", "~/flightlogs")
	print(sys.argv[2] + d[1:] if d.startswith("~/") else d)      # the owner's ~, also under sudo
	EOF
}

cmd_install() {
	need_root
	[ -f "$TEMPLATE" ] || { bad "$TEMPLATE not found"; exit 1; }
	[ "$OWNER" != root ] || { bad "$HERE belongs to root; the logger runs as this folder's owner"; exit 1; }
	echo "${bold}== checks for user $OWNER${off}"
	id -nG "$OWNER" | tr ' ' '\n' | grep -qx dialout && ok "$OWNER is in dialout (UART)" \
		|| warn "$OWNER is not in dialout: sudo ./msp/setup_jetson_uart.sh --apply (or provision.sh)"
	id -nG "$OWNER" | tr ' ' '\n' | grep -qx video && ok "$OWNER is in video (camera)" || warn "$OWNER is not in video"
	local port; port=$(grep -E '^\s*port:' "$HERE/sysid_logger.yaml" | awk '{print $2}'); port=${port:-/dev/ttyTHS1}
	systemctl is-active --quiet "serial-getty@$(basename "$port").service" \
		&& warn "a serial console is still on $port: sudo ./msp/setup_jetson_uart.sh --apply" || ok "no serial console on $port"
	python3 -c 'import yaml, serial' 2>/dev/null && ok "python3 with PyYAML and pyserial" \
		|| bad "python3 -c 'import yaml, serial' fails: sudo apt install python3-yaml python3-serial"
	if pgrep -f "sysid_logger.py" >/dev/null && ! systemctl is-active --quiet "$UNIT"; then
		warn "a sysid_logger.py is already running outside the service (manual_flight.py?); stop it first"
	fi
	if python3 - "$HERE/sysid_logger.yaml" <<-'EOF' 2>/dev/null
	import sys, yaml
	cfg = yaml.safe_load(open(sys.argv[1])) or {}
	sys.exit(0 if (cfg.get("poll", {}).get("streams", {}).get("status", True)) else 1)
	EOF
	then ok "status stream enabled (arm/disarm detection)"; else bad "poll.streams.status is false in sysid_logger.yaml; --armed-only needs it"; fi
	local users; users=$(pgrep -af "gst-launch|show-camera|live-view|frame-timestamps|accel_calibrate" | grep -v pgrep || true)
	[ -z "$users" ] && ok "no other camera or MSP client running" || warn "another camera/MSP client is running; the service will not get the camera:
$(echo "$users" | sed 's/^/          /')"

	echo "${bold}== installing $TARGET${off}"
	sed -e "s|@HERE@|$HERE|g" -e "s|@USER@|$OWNER|g" "$TEMPLATE" > "$TARGET"
	chmod 644 "$TARGET"
	systemctl daemon-reload
	systemctl enable "$UNIT" >/dev/null 2>&1 && ok "enabled at boot"
	systemctl restart "$UNIT" && ok "started"
	sleep 6
	cmd_status
	echo
	echo "The logger now starts on every boot and writes to $(outdir)."
	echo "Watch it:  ./autolog.sh log      Stop for manual use:  sudo ./autolog.sh stop"
}

cmd_remove() {
	need_root
	systemctl disable --now "$UNIT" 2>/dev/null && ok "stopped and disabled"
	rm -f "$TARGET" && systemctl daemon-reload && ok "removed $TARGET"
}

current_run() {
	# The newest run directory that was modified in the last two minutes, if any.
	local d; d=$(outdir)
	find "$d" -maxdepth 1 -mindepth 1 -type d -mmin -2 -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-
}

cmd_status() {
	echo "${bold}== $UNIT${off}"
	if ! systemctl cat "$UNIT" >/dev/null 2>&1; then echo "not installed (sudo ./autolog.sh install)"; return 1; fi
	local state; state=$(systemctl is-active "$UNIT")
	local enabled; enabled=$(systemctl is-enabled "$UNIT" 2>/dev/null)
	case "$state" in
		active) echo "${grn}running${off} ($enabled at boot), since $(systemctl show -p ActiveEnterTimestamp --value "$UNIT")";;
		*)      echo "${red}$state${off} ($enabled at boot)";;
	esac
	local restarts; restarts=$(systemctl show -p NRestarts --value "$UNIT")
	[ "${restarts:-0}" -gt 0 ] && echo "restarts since boot: $restarts (FC not answering yet is the usual reason; see ./autolog.sh log)"
	local st; st=$(cat "$home_dir/.sysid_logger/state" 2>/dev/null || echo unknown)
	case "$st" in
		idle) echo "logger state: ${grn}idle${off}, waiting for the FC to arm";;
		run\ *) echo "logger state: ${yel}recording${off} ${st#run }";;
		*) echo "logger state: unknown (no state file yet)";;
	esac
	local r; r=$(ls -d "$(outdir)"/[0-9][0-9][0-9][0-9]_*flight 2>/dev/null | sort | tail -1)
	if [ -n "$r" ]; then
		echo "last flight: $r ($(du -sh "$r" 2>/dev/null | cut -f1))"
		if [ -f "$r/summary.md" ]; then
			echo "--- its last events:"; sed -n '/^## Events/,/^## Files/p' "$r/summary.md" | grep '^| [0-9]' | tail -n 4 | sed 's/^/    /'
		else
			echo "    (no summary.md yet: recording, or cut by power loss)"
		fi
	fi
	df -h "$(outdir)" 2>/dev/null | tail -1 | awk '{print "--- disk: " $4 " free on " $6}'
	if [ "$(date +%Y)" -lt 2025 ]; then
		echo "${yel}--- wall clock reads $(date '+%Y-%m-%d %H:%M') (no RTC): only meta times carry it, run names do not. To set it from a PC: ssh DRONE sudo date -s \"\$(date -u '+%F %T')\"${off}"
	fi
	echo "--- journal (last 5):"; journalctl -u "$UNIT" -n 5 --no-pager -o cat 2>/dev/null | sed 's/^/    /'
}

cmd_runs() {
	local d; d=$(outdir)
	[ -d "$d" ] || { echo "no $d yet"; return 1; }
	echo "runs in $d, newest first:"
	for r in $(ls -1r "$d" | grep -E '^[0-9]{4}_'); do
		[ -d "$d/$r" ] || continue
		local armed="" done=""
		[ -f "$d/$r/summary.md" ] && { done="complete"; armed=$(grep -m1 -oE 'Armed: [0-9]+ interval\(s\), [0-9.]+ s' "$d/$r/summary.md"); } || done="${yel}no summary.md (still recording, or cut)${off}"
		printf '  %-40s %6s  %s  %s\n' "$r" "$(du -sh "$d/$r" 2>/dev/null | cut -f1)" "$done" "$armed"
	done
}

case "${1:-}" in
	install) cmd_install ;;
	remove)  cmd_remove ;;
	start|stop|restart) need_root; systemctl "$1" "$UNIT" && cmd_status ;;
	status)  cmd_status ;;
	log)     journalctl -u "$UNIT" -f -o cat ;;
	runs)    cmd_runs ;;
	*)       sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
