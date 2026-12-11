#!/usr/bin/env bash
# Build the ROS 2 workspace (Humble, colcon).
#   ros2_ws/build.sh [--base DIR] [colcon build arguments...]
# --base DIR: where build/, install/ and log/ go (default: this directory). On WSL a base on the
# Linux filesystem (~/aigp_ros2) builds several times faster than one under /mnt/c.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=$HERE
if [ "${1:-}" = --base ]; then BASE=$2; shift 2; fi
mkdir -p "$BASE"
set +u; source /opt/ros/humble/setup.bash; set -u
cd "$HERE"
colcon --log-base "$BASE/log" build --base-paths "$HERE/src" --build-base "$BASE/build" --install-base "$BASE/install" \
	--cmake-args -DCMAKE_BUILD_TYPE=Release "$@"
echo "built: source $BASE/install/setup.bash"
