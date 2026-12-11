#!/bin/bash
#
# Run ON THE JETSON (Orin NX, JetPack 6.2), once per board, with internet: the camera, OpenCV and flight
# controller packages, the 25 W power mode and the user's groups. Safe to run again.
# ROS 2 and the workspace's packages are ros2_ws/install_deps.sh --jetson, after this.
#
# Usage: sudo bash provision.sh [-u USER] [-m POWERMODE]
#        USER: who gets the groups (default: the owner of the folder this file is in). POWERMODE: 25W
#
set -euo pipefail

user=$(stat -c %U "$(dirname "$0")")      # not `id -un`: that is root under sudo
MODE="25W"

while [ $# -gt 0 ]; do
	case "$1" in
		-u) user="$2"; shift 2 ;;
		-m) MODE="$2"; shift 2 ;;
		*) sed -n '3,9p' "$0"; exit 1 ;;
	esac
done
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
id "$user" >/dev/null && [ "$user" != root ] || { echo "name the board's user: -u USER (got '$user')" >&2; exit 1; }

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

say "NVIDIA apt source"
# Shipped with a literal <SOC> placeholder that makes `apt update` fail on that
# line until it is substituted. t234 = Orin.
SRC=/etc/apt/sources.list.d/nvidia-l4t-apt-source.list
if [ -f "$SRC" ] && grep -q '<SOC>' "$SRC"; then
	sed -i 's|<SOC>|t234|' "$SRC"; echo "   substituted <SOC> -> t234"
else
	echo "   already correct"
fi
apt-get update

say "camera + debug tooling"
apt-get install -y --no-install-recommends \
	v4l-utils i2c-tools gpiod psmisc gstreamer1.0-tools \
	gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
	python3-gi gir1.2-gstreamer-1.0

say "nvarguscamerasrc (Bayer sensors: imx219/imx477)"
# Not in the BSP tarball; only from NVIDIA's apt repo.
apt-get install -y --no-install-recommends nvidia-l4t-gstreamer || \
	echo "   !! unavailable -- the camera will have no ISP path (v4l2 raw still works)"

say "build tools and Python packages"
apt-get install -y --no-install-recommends build-essential pkg-config python3-dev \
	python3-numpy python3-scipy python3-yaml python3-serial

say "OpenCV (NVIDIA's 4.8.0)"
# nvidia-opencv-dev pins NVIDIA's own headers and cv2 by exact version. Never ask apt for Ubuntu's libopencv-dev or
# python3-opencv (4.5.4, they collide with it), and never pip's opencv-python: it has no GStreamer, so every
# cv2.CAP_GSTREAMER pipeline fails at runtime.
apt-get install -y --no-install-recommends nvidia-opencv-dev || \
	echo "   !! nvidia-opencv-dev unavailable: apt-cache policy nvidia-opencv-dev"
# NVIDIA's libopencv-dev 4.8.0 installs under /usr, but its /usr/lib/pkgconfig/opencv4.pc says prefix=/usr/local: pkg-config
# then names /usr/local/include/opencv4, which does not exist, and native/build.sh fails on opencv2/core.hpp (Legolas,
# 2026-12-08). A corrected copy goes in /usr/local/lib/pkgconfig, which pkg-config reads first; the package's own file is left
# alone. CMake's OpenCVConfig.cmake (what the ROS 2 build reads) finds its paths from its own place and needs nothing.
pc=/usr/lib/pkgconfig/opencv4.pc
if [ -f "$pc" ] && grep -qx 'prefix=/usr/local' "$pc" && [ ! -d /usr/local/include/opencv4 ] && [ -d /usr/include/opencv4 ]; then
	mkdir -p /usr/local/lib/pkgconfig
	sed 's|^prefix=/usr/local$|prefix=/usr|' "$pc" > /usr/local/lib/pkgconfig/opencv4.pc
	echo "   wrote /usr/local/lib/pkgconfig/opencv4.pc: NVIDIA's $pc with prefix=/usr"
fi
echo "   pkg-config opencv4: $(pkg-config --modversion opencv4 2>/dev/null || echo MISSING) $(pkg-config --cflags opencv4 2>/dev/null)"

say "power mode -> $MODE"
if command -v nvpmodel >/dev/null; then
	conf=$(readlink -f /etc/nvpmodel.conf)
	if [[ "$MODE" =~ ^[0-9]+$ ]]; then id="$MODE"; else
		id=$(grep -oE "^< POWER_MODEL ID=[0-9]+ NAME=${MODE} >" "$conf" |
		     grep -oE 'ID=[0-9]+' | cut -d= -f2 | head -1) || true
	fi
	if [ -n "$id" ]; then
		nvpmodel -m "$id" || true
		echo "   $(nvpmodel -q | tr '\n' ' ')"
	else
		echo "   !! '$MODE' not offered by $(basename "$conf"); available:"
		grep -oE 'NAME=[A-Za-z0-9_]+' "$conf" | cut -d= -f2 | sed 's/^/     /'
	fi
fi

say "groups for '$user'"
for g in dialout video i2c gpio plugdev; do
	getent group "$g" >/dev/null && usermod -aG "$g" "$user" && echo "   + $g"
done
echo "   (takes effect at next login)"

say "ROS 2 in every terminal for '$user'"
# a marked block in the user's ~/.bashrc; it sources ROS 2 once install_deps.sh and the workspace build have put it there
sudo -H -u "$user" bash "$(dirname "$0")/ros_in_every_shell.sh"

say "summary"
for c in v4l2-ctl media-ctl i2cdetect gpioinfo gst-launch-1.0 g++ /usr/local/cuda/bin/nvcc /usr/src/tensorrt/bin/trtexec; do
	printf '   %-34s %s\n' "$c" "$(command -v "$c" || echo MISSING)"
done
printf '   %-34s %s\n' "OpenCV headers (4.8.0 expected)" "$(pkg-config --modversion opencv4 2>/dev/null || echo MISSING)"
# as the user: a pip opencv-python in their ~/.local shadows the packaged cv2
sudo -H -u "$user" python3 - <<'PY'
import re
try:
    import cv2
    g = re.search(r"^\s*GStreamer:\s*(\S+)", cv2.getBuildInformation(), re.M)      # the column alignment varies between builds
    g = g.group(1) if g else "?"
    print(f"   {'cv2':34s} {cv2.__version__}  GStreamer={g}  {cv2.__file__}")
    if g != "YES":
        print("   !! cv2 has no GStreamer; a pip one shadows NVIDIA's: pip3 uninstall opencv-python opencv-python-headless")
except Exception as e:
    print(f"   {'cv2':34s} MISSING: {e}")
for mod in ("numpy", "scipy", "yaml", "serial", "gi"):
    try:
        print(f"   {mod:34s} {getattr(__import__(mod), '__version__', 'ok')}")
    except Exception as e:
        print(f"   {mod:34s} MISSING: {e}")
PY

cat <<'EOF'

nvcc or trtexec MISSING: sudo apt install nvidia-jetpack   (CUDA and TensorRT, several GB)
Next: sudo bash install_deps.sh --jetson                   (ros2_ws/install_deps.sh: ROS 2)
      ./sync-drone.sh DRONE push                           (from the laptop: the code, built on the board)
      sudo ~/target/msp/setup_jetson_uart.sh --apply       (the FC's UART)
EOF
