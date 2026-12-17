#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Lightweight Priority /cmd_vel Multiplexer for TurtleBot 4 Adaptive Guiding.

Eliminates /cmd_vel fighting between Nav2's velocity_smoother (20 Hz) and
Block 3's ALIGN_CAMERA rear-camera alignment rotation:
  - Priority 1 (HIGH): /cmd_vel_align   (active while receiving msgs within 0.35s)
  - Priority 2 (BASE): /cmd_vel_nav_out (Nav2 velocity_smoother output)
  - Output           : /cmd_vel         (single exclusive publisher to Create 3)

When Block 3 is not running or not aligning, Nav2 commands pass straight through
with zero latency so standalone Nav2 works identically.
"""

import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class CmdVelMux(Node):
    def __init__(self):
        super().__init__('cmd_vel_mux')
        self.align_timeout_sec = 0.35
        self.last_align_mono = 0.0

        self.pub_out = self.create_publisher(Twist, '/cmd_vel', 10)
        self.sub_align = self.create_subscription(Twist, '/cmd_vel_align', self._on_align, 10)
        self.sub_nav = self.create_subscription(Twist, '/cmd_vel_nav_out', self._on_nav, 10)
        self.get_logger().info('cmd_vel_mux active: /cmd_vel_align (HIGH) > /cmd_vel_nav_out (NAV2) -> /cmd_vel')

    def _on_align(self, msg: Twist):
        self.last_align_mono = time.monotonic()
        self.pub_out.publish(msg)

    def _on_nav(self, msg: Twist):
        if (time.monotonic() - self.last_align_mono) <= self.align_timeout_sec:
            return  # Yield exclusively to ALIGN_CAMERA rotation
        self.pub_out.publish(msg)


def main():
    rclpy.init()
    node = CmdVelMux()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
