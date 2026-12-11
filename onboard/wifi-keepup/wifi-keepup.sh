#!/bin/bash
# wifi-keepup: keep the board on Wi-Fi without a human.
# Usage: wifi-keepup.sh PROFILE [DEV]
# While DEV (default wlP1p1s0) has no IPv4 address, `nmcli con up PROFILE` every 20 s and log NetworkManager's
# own reason when it fails (a wrong password reads "Secrets were required, but not provided"
# once a cycle instead of the profile going quiet after one `no-secrets` at boot). Idles at 30 s
# once up. Runs as root under wifi-keepup.service; the profile name is the unit's first argument.
PROFILE=${1:?usage: wifi-keepup.sh PROFILE [DEV]}
DEV=${2:-wlP1p1s0}
while true; do
    addr=$(ip -4 -o addr show "$DEV" 2>/dev/null | awk '{print $4}')
    if [ -n "$addr" ]; then
        sleep 30
        continue
    fi
    if out=$(nmcli -w 15 con up "$PROFILE" 2>&1); then
        echo "up: $PROFILE on $DEV $(ip -4 -o addr show "$DEV" | awk '{print $4}')"
    else
        echo "retry in 20 s: $PROFILE -- ${out//$'\n'/ }"
    fi
    sleep 20
done
