#!/usr/bin/env bash
# stop every simulator process (a script, so pkill's patterns are not in this shell's own command line)
pkill -f "ros2 launch"
pkill -f "gz sim"
pkill -f betaflight_SITL
pkill -f "aigp_nodes/lib"
sleep 3
echo "left: $(ps aux | grep -cE '[g]z sim|[b]etaflight_SITL|[a]igp_nodes/lib')"
