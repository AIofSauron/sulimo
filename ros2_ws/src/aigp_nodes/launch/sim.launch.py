"""The stack against the topic-level simulator: sim_node in place of the FC link and the camera.

    ros2 launch aigp_nodes sim.launch.py args:="--fake --law level --gate-source fake --fake-pilot normal --camera off --runs-dir /tmp/runs"
    ros2 launch aigp_nodes sim.launch.py bundle:=bundle.json sink:=rosbag2

The simulator's plant, pilot script and fake sightings come from the command line's --fake-*
options (the bundle's `sim` section). `fault:=kind:phase:after_s[:seconds|key]` injects one of the
regression cases' faults (link_loss, link_silent, stall, key).

`fc:=betaflight`: a real Betaflight flies the plant instead of sim_node's hand-written FC. The
launch starts its SITL build in `sitl_dir` (configured by tools/betaflight/sitl_setup.py: the
drone's own FC settings in eeprom.bin), the real fc_link_node on the SITL's MSP port
(tcp:127.0.0.1:5760+sitl_uart), and sim_node as the plant and the pilot's radio
(native/sim/bf_sitl.hpp). It needs the quadcopter plant (--drone) and takes no fault.

    tools/betaflight/build_sitl.sh                 # once: ~/betaflight-4.4.3/obj/main/betaflight_SITL.elf
    python3 -s tools/betaflight/sitl_setup.py --drone gollum --sitl ~/betaflight-4.4.3/obj/main/betaflight_SITL.elf --work ~/bf_sitl/gollum
    ros2 launch aigp_nodes sim.launch.py fc:=betaflight sitl_dir:=~/bf_sitl/gollum \\
        args:="--drone gollum --fake --profile course --gate-source fake --camera off --runs-dir /tmp/runs"
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aigp_launch_common as common  # noqa: E402


def _setup(context):
    bundle = common.bundle_path(context)
    fault = LaunchConfiguration("fault").perform(context)
    fc = LaunchConfiguration("fc").perform(context)
    if fc == "model":
        return [common.node("sim_node", bundle, fault=fault)] + common.stack(bundle, context, test_hooks=bool(fault))
    if fc != "betaflight":
        raise RuntimeError("sim.launch.py: fc:=model|betaflight")
    if fault:
        raise RuntimeError("sim.launch.py: fault:= acts on the simulated FC link; fc:=betaflight's link is real")
    return common.betaflight_sitl(context) + [
        common.node("fc_link_node", bundle, port=common.sitl_msp_port(context)),
        common.node("sim_node", bundle, fc="betaflight", plant_file=os.path.expanduser(LaunchConfiguration("plant_file").perform(context))),
    ] + common.stack(bundle, context)


def generate_launch_description():
    return LaunchDescription(common.arguments() + common.betaflight_arguments() + [
        DeclareLaunchArgument("fault", default_value="", description="kind:phase:after_s[:seconds|key] (the regression cases' faults)"),
        OpaqueFunction(function=_setup)])
