#!/usr/bin/env python3
"""gz_pose -- the simulator's pose into Gazebo (stage R3): every /sim/truth it puts the world's
`drone` model where sim_node says the drone is, through Gazebo's set_pose service. Gazebo then
only renders: its camera sees the gates from the plant's true pose, and the picture goes back
through ros_gz_image to image_source_node (source:=topic) and the real detector.

Frames: Gazebo's world is x north, y west, z up -- NED turned half a turn about north -- and the
model's link is x forward, y left, z up, FRD turned the same way (tools/ros2/gazebo_world.py).
So a position (n, e, d) is (n, -e, -d), and an attitude quaternion (w, x, y, z) is (w, x, -y, -z).

Python, on Gazebo Harmonic's own bindings (python3-gz-transport13, python3-gz-msgs10): it is a
viewer's bridge at 50 Hz, not part of what flies.
"""
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from aigp_msgs.msg import EstimatorState
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node as GzNode


class GzPose(Node):
    def __init__(self):
        super().__init__("gz_pose")
        world = self.declare_parameter("world", "aigp_course").value
        self.model = self.declare_parameter("model", "drone").value
        self.service = f"/world/{world}/set_pose"
        self.gz = GzNode()
        self.n = self.n_ok = 0
        self.create_subscription(EstimatorState, "/sim/truth", self.on_truth, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.get_logger().info(f"gz pose: /sim/truth -> {self.service}, model {self.model}")

    def on_truth(self, m):
        req = Pose()
        req.name = self.model
        req.position.x, req.position.y, req.position.z = m.p[0], -m.p[1], -m.p[2]
        req.orientation.w, req.orientation.x, req.orientation.y, req.orientation.z = m.q[0], m.q[1], -m.q[2], -m.q[3]
        try:
            ok, rep = self.gz.request(self.service, req, Pose, Boolean, 50)
            self.n_ok += bool(ok and rep.data)
        except Exception as e:      # noqa: BLE001  Gazebo not up yet, or gone: the flight goes on
            if self.n % 250 == 0:
                self.get_logger().warn(f"gz pose: {e!r}")
        self.n += 1
        if self.n % 500 == 0:
            self.get_logger().info(f"gz pose: {self.n} poses sent, {self.n_ok} acknowledged")


def main():
    rclpy.init(args=sys.argv)
    node = GzPose()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
