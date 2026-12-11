#!/usr/bin/env bash
# ROS 2 Humble and what the workspace needs, on Ubuntu 22.04. Run once, as root, with internet:
#     sudo bash ros2_ws/install_deps.sh            the laptop or WSL2, with the simulator's packages (Gazebo Harmonic itself is
#                                                  expected to be there already: gz-harmonic, packages.osrfoundation.org)
#     sudo bash install_deps.sh --jetson           a drone's Jetson (JetPack 6.2): no Gazebo, and NVIDIA's OpenCV left alone.
#                                                  After onboard/provision.sh, before the first ./sync-drone.sh push
set -euo pipefail
JETSON=0
case "${1:-}" in
	"") ;;
	--jetson) JETSON=1 ;;
	*) sed -n '2,6p' "$0"; exit 2 ;;
esac
# Ubuntu's OpenCV over NVIDIA's breaks the camera and the detectors, so a Jetson without the option is refused
[ "$JETSON" = 1 ] || [ ! -e /etc/nv_tegra_release ] || { echo "this is a Jetson: sudo bash $0 --jetson"; exit 1; }
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
codename=$(sed -n 's/^VERSION_CODENAME=//p' /etc/os-release)
[ "$codename" = jammy ] || { echo "Ubuntu 22.04 (jammy) expected, this is $codename"; exit 1; }

# an earlier interrupted install leaves dpkg half-configured, and apt then refuses everything
dpkg --configure -a
apt-get -f install -y

apt-get update
apt-get install -y curl gnupg lsb-release software-properties-common
add-apt-repository -y universe

key=/usr/share/keyrings/ros-archive-keyring.gpg
[ -f "$key" ] || curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o "$key"
echo "deb [arch=$(dpkg --print-architecture) signed-by=$key] http://packages.ros.org/ros2/ubuntu jammy main" \
	> /etc/apt/sources.list.d/ros2.list

if [ "$JETSON" = 0 ]; then
	gzkey=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
	[ -f "$gzkey" ] || curl -sSL https://packages.osrfoundation.org/gazebo.gpg -o "$gzkey"
	[ -f /etc/apt/sources.list.d/gazebo-stable.list ] || \
		echo "deb [arch=$(dpkg --print-architecture) signed-by=$gzkey] http://packages.osrfoundation.org/gazebo/ubuntu-stable jammy main" \
		> /etc/apt/sources.list.d/gazebo-stable.list
fi

apt-get update
# what the build and a flight need: a failure here ends the script
apt-get install -y \
	ros-humble-ros-base \
	ros-humble-rclcpp-components \
	ros-humble-tf2-ros \
	ros-humble-rosbag2 ros-humble-rosbag2-storage-default-plugins \
	ros-humble-launch-testing ros-humble-launch-testing-ament-cmake \
	python3-colcon-common-extensions python3-rosdep \
	libyaml-cpp-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev liblapack3
if [ "$JETSON" = 1 ]; then
	# not ros-humble-cv-bridge: it depends on Ubuntu's libopencv (4.5) and python3-opencv, and nothing here uses it
	apt-get install -y ffmpeg
else
	apt-get install -y ros-humble-cv-bridge libopencv-dev \
		ros-humble-ros-gzharmonic python3-gz-transport13 python3-gz-msgs10
fi
# only for watching a graph live
apt-get install -y ros-humble-foxglove-bridge || echo "!! no ros-humble-foxglove-bridge: a graph runs without it"

echo
[ "$JETSON" = 0 ] || echo "OpenCV headers: $(pkg-config --modversion opencv4 2>/dev/null || echo MISSING) (NVIDIA's 4.8.0 expected: onboard/provision.sh)"
echo "done: ROS 2 Humble in /opt/ros/humble. Build the workspace with ros2_ws/build.sh"
