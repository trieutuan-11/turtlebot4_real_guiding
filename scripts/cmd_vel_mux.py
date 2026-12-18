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
from std_msgs.msg import Bool


class CmdVelMux(Node):
    def __init__(self):
        super().__init__('cmd_vel_mux')
        self.align_timeout_sec = 0.35
        self.hold_timeout_sec = 1.0
        self.last_align_mono = 0.0
        self.hold_nav = False
        self.last_hold_mono = 0.0

        self.pub_out = self.create_publisher(Twist, '/cmd_vel', 10)
        self.sub_align = self.create_subscription(Twist, '/cmd_vel_align', self._on_align, 10)
        self.sub_nav = self.create_subscription(Twist, '/cmd_vel_nav_out', self._on_nav, 10)
        self.sub_hold = self.create_subscription(Bool, '/cmd_vel_mux/hold_nav', self._on_hold_nav, 10)
        self.get_logger().info('cmd_vel_mux active: /cmd_vel_align (HIGH) > /cmd_vel_nav_out (NAV2, hold-aware) -> /cmd_vel')

    def _on_hold_nav(self, msg: Bool):
        now = time.monotonic()
        new_hold = bool(msg.data)
        if new_hold and (not self.hold_nav):
            # Single stop pulse on rising edge (never spams /cmd_vel so manual teleop stays free!)
            self.pub_out.publish(Twist())
        self.hold_nav = new_hold
        self.last_hold_mono = now

    def _on_align(self, msg: Twist):
        self.last_align_mono = time.monotonic()
        self.pub_out.publish(msg)

    def _on_nav(self, msg: Twist):
        now = time.monotonic()
        if (now - self.last_align_mono) <= self.align_timeout_sec:
            return  # Yield exclusively to ALIGN_CAMERA rotation
        if self.hold_nav and (now - self.last_hold_mono) <= self.hold_timeout_sec:
            return  # Drop Nav2 in-place rotation while supervisor is holding at WAIT_*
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
