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
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool

try:
    from nav2_msgs.srv import ClearEntireCostmap
    HAS_CLEAR_COSTMAP = True
except Exception:
    HAS_CLEAR_COSTMAP = False

CREATE3_WHEEL_BASE_M = 0.233
CREATE3_MAX_WHEEL_MPS = 0.30


class CmdVelMux(Node):
    def __init__(self):
        super().__init__('cmd_vel_mux')
        self.align_timeout_sec = 0.35
        self.hold_timeout_sec = 1.0
        self.last_align_mono = 0.0
        self.hold_nav = False
        self.last_hold_mono = 0.0

        # Track robot motion to auto-clear stale ghost footprints from local_costmap when stationary
        self.last_motion_mono = time.monotonic()
        self.last_clear_mono = 0.0
        self._clear_future = None
        self.stationary_clear_delay_sec = 1.0
        self.stationary_clear_period_sec = 2.0

        # Depth 1: never queue stale commands for the Create 3 (a backlog replays them ~1 s late)
        self.pub_out = self.create_publisher(Twist, '/cmd_vel', 1)
        self.sub_align = self.create_subscription(Twist, '/cmd_vel_align', self._on_align, 10)
        self.sub_nav = self.create_subscription(Twist, '/cmd_vel_nav_out', self._on_nav, 10)
        self.sub_hold = self.create_subscription(Bool, '/cmd_vel_mux/hold_nav', self._on_hold_nav, 10)

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.sub_odom = self.create_subscription(Odometry, '/odom', self._on_odom, qos_sensor)

        self.clear_local_cli = (
            self.create_client(ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap')
            if HAS_CLEAR_COSTMAP else None
        )
        if self.clear_local_cli is not None:
            self.clear_timer = self.create_timer(0.5, self._on_stationary_clear_tick)

        self.get_logger().info(
            'cmd_vel_mux active: /cmd_vel_align (HIGH) > /cmd_vel_nav_out (NAV2, hold-aware) -> /cmd_vel '
            '+ auto-clear stationary local_costmap (2.0s)'
        )

    def _on_odom(self, msg: Odometry):
        if abs(msg.twist.twist.linear.x) > 0.03 or abs(msg.twist.twist.angular.z) > 0.05:
            self.last_motion_mono = time.monotonic()

    def _on_stationary_clear_tick(self):
        if self.clear_local_cli is None:
            return
        now = time.monotonic()
        if (now - self.last_motion_mono) < self.stationary_clear_delay_sec:
            return
        if (now - self.last_clear_mono) < self.stationary_clear_period_sec:
            return
        if self._clear_future is not None and (not self._clear_future.done()):
            return
        if not self.clear_local_cli.service_is_ready():
            return
        try:
            self._clear_future = self.clear_local_cli.call_async(ClearEntireCostmap.Request())
            self.last_clear_mono = now
        except Exception:
            pass

    def _mark_cmd_motion(self, msg: Twist, now: float):
        if abs(msg.linear.x) > 0.01 or abs(msg.angular.z) > 0.02:
            self.last_motion_mono = now

    def _on_hold_nav(self, msg: Bool):
        now = time.monotonic()
        new_hold = bool(msg.data)
        if new_hold and (not self.hold_nav):
            # Single stop pulse on rising edge (never spams /cmd_vel so manual teleop stays free!)
            self.pub_out.publish(Twist())
        self.hold_nav = new_hold
        self.last_hold_mono = now

    def _on_align(self, msg: Twist):
        now = time.monotonic()
        self.last_align_mono = now
        self._mark_cmd_motion(msg, now)
        self.pub_out.publish(msg)

    def _on_nav(self, msg: Twist):
        now = time.monotonic()
        if (now - self.last_align_mono) <= self.align_timeout_sec:
            return  # Yield exclusively to ALIGN_CAMERA rotation
        if self.hold_nav and (now - self.last_hold_mono) <= self.hold_timeout_sec:
            return  # Drop Nav2 in-place rotation while supervisor is holding at WAIT_*
        # Create 3 caps each wheel at 0.306 m/s: scale v and w together so the base drives the
        # curvature Nav2 asked for instead of clipping the outer wheel and running wide in turns.
        peak_wheel = abs(msg.linear.x) + abs(msg.angular.z) * 0.5 * CREATE3_WHEEL_BASE_M
        if peak_wheel > CREATE3_MAX_WHEEL_MPS:
            k = CREATE3_MAX_WHEEL_MPS / peak_wheel
            msg.linear.x *= k
            msg.angular.z *= k
        self._mark_cmd_motion(msg, now)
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
