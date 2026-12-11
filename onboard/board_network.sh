#!/usr/bin/env bash
# board_network.sh -- a board's name on the network and its Wi-Fi, once per board (or after a reflash). On the board, as root:
#
#     ssh -t DRONE "sudo bash ~/target/board_network.sh --ssid YOUR_WIFI"
#     ssh -t DRONE "sudo bash ~/target/board_network.sh --ssid OTHER --priority 5"
#
# Name the board first, from the laptop with the cable in: ./sync-drone.sh DRONE name (docs/getting-started/setup.md,
# "Reaching a board"). This script reads that name from ~/.drone_name and refuses a board that has none. It then
#   1. sets the hostname to the drone's name and restarts avahi, so DRONE.local answers on the Wi-Fi (the laptop's
#      DRONE-wifi ssh alias is HostName DRONE.local);
#   2. adds (or updates) a NetworkManager profile named after the SSID: WPA2/WPA3-Personal, connected at every boot,
#      retried forever, power save off (the Jetson's radio's power save adds tens of ms to every ssh round trip);
#   3. brings it up and prints the board's address on it.
# Run again at any time: it changes only what differs. Pushed with onboard/ by ./sync-drone.sh DRONE push.
#
# Options (no environment variable is read):
#   --ssid NAME       the Wi-Fi network SSID (required)
#   --priority N      NetworkManager's autoconnect priority (default 10; the higher wins when two are in range)
#   --iface DEV       the Wi-Fi device (default wlP1p1s0, the Orin's)
#   --psk-file FILE   read the password from FILE and delete it afterwards; without it the password is asked for here,
#                     unechoed. A profile that already exists keeps its password when none is given (press Enter).
# The password is never in this repository, on the command line or in the log.
set -u
trap '' HUP PIPE                       # a dropped ssh link must not stop it half way; a rerun finishes the job anyway

ssid=""
priority=10
iface=wlP1p1s0
psk_file=""
while [ $# -gt 0 ]; do
	case "$1" in
		--ssid) ssid=${2:?--ssid takes a network name}; shift 2 ;;
		--priority) priority=${2:?--priority takes a number}; shift 2 ;;
		--iface) iface=${2:?--iface takes a device}; shift 2 ;;
		--psk-file) psk_file=${2:?--psk-file takes a file}; shift 2 ;;
		-h|--help) sed -n '2,25p' "$0"; exit 0 ;;
		*) echo "unknown option: $1 (--help)"; exit 2 ;;
	esac
done

[ -n "$ssid" ] || { echo "missing required --ssid NAME (see --help)"; exit 2; }
[ "$(id -u)" = 0 ] || { echo "run it as root: ssh -t DRONE \"sudo bash ~/target/board_network.sh --ssid NAME\""; exit 1; }
# The board's user is the owner of ~/target, where the push put this script; its home holds ~/.drone_name.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
board_home=$(dirname "$here")
log="$board_home/board_network.log"
exec > >(tee --output-error=warn "$log") 2>&1
name=$(tr -d '[:space:]' < "$board_home/.drone_name" 2>/dev/null)
if [ -z "$name" ]; then
	echo "no $board_home/.drone_name: name the board first, from the laptop: ./sync-drone.sh DRONE name"
	exit 1
fi
echo "== board_network.sh on the drone '$name' ($board_home), $(date)"

echo "== hostname: $(hostname) -> $name"
[ "$(hostname)" = "$name" ] || hostnamectl set-hostname "$name"
if grep -q '^127\.0\.1\.1' /etc/hosts; then
	sed -i "s/^127\.0\.1\.1.*/127.0.1.1\t$name/" /etc/hosts
else
	printf '127.0.1.1\t%s\n' "$name" >> /etc/hosts
fi
systemctl restart avahi-daemon && echo "avahi restarted: $name.local"

echo "== Wi-Fi profile: $ssid ($iface, priority $priority)"
psk=""
if [ -n "$psk_file" ]; then
	psk=$(cat "$psk_file") || { echo "cannot read $psk_file"; exit 1; }
else
	read -r -s -p "Wi-Fi password for '$ssid' (Enter keeps the saved one): " psk < /dev/tty; echo
fi
if nmcli -t -f NAME con show | grep -qxF "$ssid"; then
	nmcli con modify "$ssid" connection.interface-name "$iface" 802-11-wireless.ssid "$ssid" \
		connection.autoconnect yes connection.autoconnect-priority "$priority" connection.autoconnect-retries 0 \
		802-11-wireless.powersave 2 && echo "profile updated"
	if [ -n "$psk" ]; then
		nmcli con modify "$ssid" wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$psk" && echo "password updated"
	fi
else
	[ -n "$psk" ] || { echo "no password given for a new profile"; exit 1; }
	nmcli con add type wifi ifname "$iface" con-name "$ssid" ssid "$ssid" \
		wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$psk" \
		connection.autoconnect yes connection.autoconnect-priority "$priority" connection.autoconnect-retries 0 \
		802-11-wireless.powersave 2 >/dev/null && echo "profile added"
fi
psk=""
if [ -n "$psk_file" ]; then rm -f "$psk_file" && echo "password file removed"; fi

echo "== connecting"
nmcli con up "$ssid" || echo "could not connect now (out of range?): the profile retries at every boot"
sleep 3
nmcli -t -f NAME,DEVICE,AUTOCONNECT con show --active
ip -4 -o addr show "$iface" | awk '{print "address on the Wi-Fi: " $4}'
echo "== done: from the laptop, ssh $name-wifi (HostName $name.local); log: $log"
