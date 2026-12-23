#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Block 3 — Real-Robot Adaptive-Speed Human-Guiding Supervisor for Nav2 (TurtleBot 4).

Connects Block 2B (fused_human_tracker.py -> /human/relative_state) with the 4
interchangeable adaptive controllers in adaptive_controllers.py (FF-P, Fuzzy, SFM, MPC)
and modulates Nav2's speed in real time via /speed_limit (nav2_msgs/msg/SpeedLimit).

Key Real-Robot Safety Details:
  1. In Nav2 DWB, SpeedLimit(speed_limit=0.0, percentage=False) means NO SPEED LIMIT
     (full speed!). Therefore, to STOP & WAIT safely, this node sends speed_limit=0.001
     (below min_x_velocity_threshold so the robot stands still smoothly without cancelling
     the Nav2 goal).
  2. Proxemics FSM with hysteresis:
       - GUIDING           : tracks target distance d* (default 1.6 m) & matches human pace
       - OCCLUDED_YIELD    : passerby crossing -> smoothly caps speed at 0.10 m/s
       - WAIT_HUMAN_STOPPED: human stopped -> brakes smoothly to 0.001 m/s
       - WAIT_HUMAN_LOST   : human > d_lost (3.0 m) or lost -> holds until d < d_resume (2.2 m)
       - IDLE_WAIT_LOCK    : waiting for target lock before moving (unless --free-when-unlocked)
  3. Automatically logs real-world trial metrics to CSV in robot_navigation/logs/ for
     plotting & comparing FF-P vs Fuzzy vs SFM vs MPC in the thesis report.
"""

import argparse
import csv
import datetime
import json
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('GOMP_SPINCOUNT', '0')

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time

from builtin_interfaces.msg import Duration as RosDuration
from geometry_msgs.msg import Twist
from nav2_msgs.msg import SpeedLimit
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32MultiArray, String
from tf2_ros import Buffer, TransformListener

try:
    from irobot_create_msgs.msg import AudioNote, AudioNoteVector
    HAS_CREATE_AUDIO = True
except ImportError:
    HAS_CREATE_AUDIO = False

SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_DIR = os.path.dirname(SCRIPTS_DIR)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from adaptive_controllers import create_controller  # noqa: E402


DEFAULT_LOG_DIR = os.path.join(REPO_DIR, 'logs')
# Nav2 DWB treats 0.0 as "unlimited"; 0.001 m/s cleanly holds the robot at standstill.
NAV2_HOLD_EPSILON = 0.001


def euler_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class AdaptiveSpeedSupervisor(Node):
    def __init__(self, args):
        super().__init__('adaptive_speed_supervisor')
        self.args = args

        self.controller_type = args.controller.strip().lower()
        self.target_dist = float(args.target_dist)
        self.close_pull_dist = float(args.close_pull_dist)
        self.lost_dist = float(args.lost_dist)
        self.resume_dist = float(args.resume_dist)
        self.max_speed = float(args.max_speed)
        self.max_accel = float(args.max_accel)
        self.max_decel = float(args.max_decel)
        self.kp_dist = float(args.kp_dist)
        self.occluded_cap = float(args.occluded_cap)
        self.front_stop_dist = float(args.front_stop_dist)
        self.enable_camera_align = not bool(args.no_camera_align)
        self.align_start_deg = float(args.align_start_deg)
        self.align_stop_deg = float(args.align_stop_deg)
        self.align_max_yaw = float(args.align_max_yaw)
        self.enable_lost_search = not bool(args.no_lost_search)
        self.search_yaw_speed = float(args.search_yaw_speed)
        self.search_max_sec = float(args.search_max_sec)
        self.search_nearby_dist = float(args.search_nearby_dist)
        self.enable_audio_alert = (not bool(args.no_audio_alert)) and HAS_CREATE_AUDIO
        self.far_alert_dist = float(args.far_alert_dist)
        self.far_alert_sec = float(args.far_alert_sec)
        self.alert_repeat_sec = float(args.alert_repeat_sec)
        self.free_when_unlocked = bool(args.free_when_unlocked)
        self.rate_hz = float(args.rate_hz)

        self.controller = self._build_controller(self.controller_type)

        # Latest sensor & tracker state
        self.dist = 0.0
        self.rel_angle = math.pi
        self.human_v = 0.0
        self.robot_v = 0.0
        self.robot_wz = 0.0
        self.has_odom = False
        self.is_visible = False
        self.last_human_rx_mono = 0.0

        self.tracker_mode = 'WAITING_LOCK'
        self.match_type = 'NONE'
        self.active_distractors = 0
        self.nearby_leg_found = False
        self.nearby_leg_dist = 0.0
        self.nearby_leg_angle = math.pi
        self.nearby_leg_type = 'NONE'
        self.last_tracker_status_mono = 0.0
        self._last_offline_warn_mono = 0.0
        self.front_obs_dist = 10.0
        self.min_surround_dist = 10.0

        # LiDAR TF (fallback TurtleBot 4 Standard: yaw=+90 deg)
        self.lidar_tyaw = math.pi / 2.0
        self.tf_resolved = False
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # FSM state
        self.fsm_state = 'IDLE_WAIT_LOCK'
        self.waiting_for_resume = False
        self.require_cam_resume = False
        self.goal_active = False
        self.lost_since_mono = None
        self.aligning_camera = False
        self.last_align_done_mono = 0.0
        self.align_cooldown_sec = 2.5
        self.last_known_rear_err = 0.0
        self.search_start_mono = None
        self.search_aimed_since_mono = None
        self.search_exhausted = False
        self.search_exhausted_angle = None
        self.search_exhausted_mono = 0.0
        self.audio_armed = True
        self.far_wait_since_mono = None
        self.far_wait_ref_dist = None
        self.last_alert_mono = 0.0
        self.alert_active = False
        self.alert_count = 0
        self.last_cmd_v = 0.0
        self.last_step_mono = time.monotonic()
        self.start_mono = self.last_step_mono
        self._last_log_mono = 0.0

        # CSV Logger for thesis evaluation
        self.csv_file = None
        self.csv_writer = None
        self.csv_path = ''
        if not args.no_log:
            os.makedirs(args.log_dir, exist_ok=True)
            ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            self.csv_path = os.path.join(args.log_dir, f'real_guiding_{self.controller_type}_{ts}.csv')
            self.csv_file = open(self.csv_path, 'w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                'time_sec', 'controller', 'fsm_state', 'tracker_mode',
                'dist_m', 'target_dist_m', 'dist_error_m',
                'human_v_mps', 'robot_v_mps', 'v_cmd_mps',
                'front_obs_m', 'is_visible',
            ])

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Subscribers
        self.sub_human = self.create_subscription(
            Float32MultiArray, '/human/relative_state', self._on_human_state, 10
        )
        self.sub_tracker_status = self.create_subscription(
            String, '/fused_tracker/status', self._on_tracker_status, 10
        )
        self.sub_scan = self.create_subscription(
            LaserScan, '/scan', self._on_scan, qos_sensor
        )
        self.sub_odom = self.create_subscription(
            Odometry, '/odom', self._on_odom, qos_sensor
        )
        self.sub_switch = self.create_subscription(
            String, '/adaptive_guiding/set_controller', self._on_switch_controller, 10
        )
        self.sub_goto_zone = self.create_subscription(
            String, '/goto_zone', self._on_goto_zone, 10
        )
        self.sub_zone_event = self.create_subscription(
            String, '/zone_navigator/event', self._on_zone_event, 10
        )

        # Publishers (ALIGN_CAMERA rotates cleanly via high-priority /cmd_vel_align -> cmd_vel_mux)
        self.pub_speed_limit = self.create_publisher(SpeedLimit, '/speed_limit', 10)
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel_align', 10)
        self.pub_hold_nav = self.create_publisher(Bool, '/cmd_vel_mux/hold_nav', 10)
        self.pub_status = self.create_publisher(String, '/adaptive_guiding/status', 10)
        self.pub_audio = self.create_publisher(AudioNoteVector, '/cmd_audio', 10) if HAS_CREATE_AUDIO else None

        self.timer = self.create_timer(1.0 / self.rate_hz, self._control_step)

        print('\n====== BLOCK 3: ADAPTIVE SPEED SUPERVISOR (NAV2) ======', flush=True)
        print(f'  Bo dieu khien : {self.controller.name} ({self.controller_type})', flush=True)
        print(f'  Khoang cach d*: {self.target_dist:.2f} m | d_lost={self.lost_dist:.2f} m | d_resume={self.resume_dist:.2f} m', flush=True)
        print(f'  Toc do toi da : {self.max_speed:.2f} m/s | accel={self.max_accel:.2f} | decel={self.max_decel:.2f} m/s^2', flush=True)
        print(
            f'  Coi canh bao  : {"BAT" if self.enable_audio_alert else "TAT"} '
            f'(d >= {self.far_alert_dist:.1f}m & doi > {self.far_alert_sec:.1f}s -> /cmd_audio)',
            flush=True,
        )
        print(f'  Che do khoa   : {"Tu do khi chua khoa" if self.free_when_unlocked else "Doi khoa nguoi moi di (an toan)"}', flush=True)
        if self.csv_path:
            print(f'  Log danh gia  : {self.csv_path}', flush=True)
        print('  Doi thuat toan truc tiep:', flush=True)
        print("    ros2 topic pub --once /adaptive_guiding/set_controller std_msgs/msg/String \"{data: 'fuzzy'}\"", flush=True)
        print('=======================================================\n', flush=True)

    def _build_controller(self, ctype: str):
        kwargs = dict(
            target_dist=self.target_dist,
            lost_dist=self.lost_dist,
            max_speed=self.max_speed,
            min_speed=0.0,
            max_accel=self.max_accel,
            max_decel=self.max_decel,
        )
        if ctype == 'ffp':
            kwargs['kp_dist'] = self.kp_dist
        return create_controller(ctype, **kwargs)

    def _on_switch_controller(self, msg: String):
        new_type = msg.data.strip().lower()
        if new_type not in ('ffp', 'fuzzy', 'sfm', 'mpc'):
            self.get_logger().warn(f"Bo dieu khien khong hop le '{new_type}' (chon: ffp, fuzzy, sfm, mpc)")
            return
        self.controller_type = new_type
        self.controller = self._build_controller(new_type)
        self.controller.reset(self.last_cmd_v)
        self.get_logger().info(f'>>> Da chuyen bo dieu khien sang: {self.controller.name} ({new_type})')

    def _on_goto_zone(self, msg: String):
        cmd = msg.data.strip().lower()
        if cmd == 'cancel':
            self.goal_active = False
            self.audio_armed = False
            self._reset_far_alert()
            self._reset_search_state(clear_exhausted=True)
            self._stop_align_rotation()
            self.get_logger().info('[ALERT] Da nhan lenh cancel -> tam tat coi canh bao & dung xoay camera cho den chuyen di moi.')
        elif cmd:
            self.goal_active = True
            self.audio_armed = True
            self._reset_search_state(clear_exhausted=True)

    def _on_zone_event(self, msg: String):
        ev = msg.data.strip().lower()
        if ev.startswith(('goal_arrived:', 'goal_canceled:', 'goal_failed:')):
            # Arrived/canceled/failed -> disarm far-away horn, release nav hold & search spin until next zone!
            self.goal_active = False
            self.audio_armed = False
            self._reset_far_alert()
            self._reset_search_state(clear_exhausted=True)
            self._stop_align_rotation()
            self.get_logger().info(f'[ZONE] Ket thuc chuyen di ({ev}) -> tam nghi coi & quet tim nguoi cho toi lenh moi.')
        elif ev.startswith('goal_accepted:'):
            self.goal_active = True
            self.audio_armed = True
            self._reset_search_state(clear_exhausted=True)

    def _on_human_state(self, msg: Float32MultiArray):
        if len(msg.data) < 5:
            return
        self.dist = float(msg.data[0])
        self.rel_angle = float(msg.data[1])
        self.human_v = max(0.0, float(msg.data[2]))
        if (not self.has_odom) and abs(float(msg.data[3])) > 1e-4:
            self.robot_v = abs(float(msg.data[3]))
        self.is_visible = float(msg.data[4]) > 0.5
        self.last_human_rx_mono = time.monotonic()

    def _on_tracker_status(self, msg: String):
        try:
            d = json.loads(msg.data)
            self.tracker_mode = str(d.get('mode', self.tracker_mode))
            self.match_type = str(d.get('match_type', 'NONE'))
            self.active_distractors = int(d.get('active_distractors', 0))
            self.nearby_leg_found = bool(d.get('nearby_leg_found', False))
            self.nearby_leg_dist = float(d.get('nearby_leg_dist_m', 0.0))
            self.nearby_leg_angle = float(d.get('nearby_leg_angle_rad', math.pi))
            self.nearby_leg_type = str(d.get('nearby_leg_type', 'NONE'))
            self.last_tracker_status_mono = time.monotonic()
        except Exception:
            pass

    def _on_odom(self, msg: Odometry):
        self.has_odom = True
        self.robot_v = abs(float(msg.twist.twist.linear.x))
        self.robot_wz = abs(float(msg.twist.twist.angular.z))

    def _on_scan(self, msg: LaserScan):
        if not self.tf_resolved and msg.header.frame_id:
            try:
                tf = self.tf_buffer.lookup_transform('base_link', msg.header.frame_id, Time())
                self.lidar_tyaw = euler_from_quaternion(tf.transform.rotation)
                self.tf_resolved = True
                # Static sensor mount TF is resolved -> release /tf & /tf_static subscriptions to save CPU
                if self.tf_listener is not None:
                    self.tf_listener.unregister()
                    self.tf_listener.unregister = lambda: None
                    self.tf_listener = None
            except Exception:
                pass

        # Compute minimum obstacle distance in narrow forward +/- 18 deg cone (base_link)
        # AND 360-deg minimum clearance for safe in-place rear-camera alignment rotation.
        min_front = 10.0
        min_all = 10.0
        angle = msg.angle_min
        half_cone = math.radians(18.0)
        for r in msg.ranges:
            if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                if r < min_all:
                    min_all = r
                theta_b = normalize_angle(angle + self.lidar_tyaw)
                if abs(theta_b) <= half_cone and r < min_front:
                    min_front = r
            angle += msg.angle_increment
        self.front_obs_dist = min_front
        self.min_surround_dist = min_all

    def _publish_nav2_speed(self, v_cmd: float, unlimited: bool = False):
        msg = SpeedLimit()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.percentage = False
        if unlimited:
            msg.speed_limit = 0.0  # Nav2 convention: 0.0 removes limit
        else:
            # Never send 0.0 when trying to stop! Use tiny positive epsilon.
            msg.speed_limit = float(max(NAV2_HOLD_EPSILON, min(self.max_speed, v_cmd)))
        self.pub_speed_limit.publish(msg)

    def _publish_align_rotation(self, rear_err_rad: float):
        """
        Gently rotate robot in place so the REAR camera (-X) aims directly at the person.
        Right-hand rule verification:
          - Person at rear-left (+135 deg): rear_err = 135 - 180 = -45 deg < 0 -> wz < 0 (CW) swings rear left!
          - Person at rear-right (-135 deg): rear_err = -135 - 180 = +45 deg > 0 -> wz > 0 (CCW) swings rear right!
        """
        tw = Twist()
        if self.min_surround_dist >= 0.28:
            wz = max(-self.align_max_yaw, min(self.align_max_yaw, 0.9 * rear_err_rad))
            if abs(wz) < 0.12:
                wz = math.copysign(0.12, rear_err_rad)
            tw.angular.z = float(wz)
        self.pub_cmd_vel.publish(tw)

    def _stop_align_rotation(self):
        if self.aligning_camera:
            self.aligning_camera = False
            self.last_align_done_mono = time.monotonic()
            self.pub_cmd_vel.publish(Twist())

    def _reset_search_state(self, clear_exhausted: bool = False):
        self.search_start_mono = None
        self.search_aimed_since_mono = None
        if clear_exhausted:
            self.search_exhausted = False
            self.search_exhausted_angle = None
            self.search_exhausted_mono = 0.0

    def _publish_footstep_search_rotation(self, now: float) -> bool:
        """
        Footstep-guided rear-camera search when the camera loses sight of the locked person:
          - ONLY activates when LiDAR detects nearby footsteps (nearby_leg_found == True
            and distance <= search_nearby_dist). If no footsteps are nearby, NEVER spin!
          - Rotates directly by the shortest arc toward the detected footsteps' bearing.
          - Once aimed (<= 14 deg), pauses rotation for up to 1.8s so Camera Re-ID gets a
            crisp frame. If the locked person is still not confirmed (e.g. chair/stranger),
            marks search_exhausted=True and stops calmly instead of spinning in circles!
        Returns True while actively turning/holding toward footsteps, False otherwise.
        """
        nearby_fresh = (
            self.nearby_leg_found
            and self.last_tracker_status_mono > 0.0
            and (now - self.last_tracker_status_mono) <= 1.0
            and self.nearby_leg_dist <= self.search_nearby_dist
        )
        if not nearby_fresh:
            self._stop_align_rotation()
            self._reset_search_state(clear_exhausted=False)
            return False

        # If we already aimed at these footsteps and camera confirmed nobody matched, stay still
        # unless footsteps clearly shifted to a new direction (> 30 deg) after >= 4.0s!
        if self.search_exhausted:
            moved_enough = (
                self.search_exhausted_angle is not None
                and (now - self.search_exhausted_mono) >= 4.0
                and abs(normalize_angle(self.nearby_leg_angle - self.search_exhausted_angle)) >= math.radians(30.0)
            )
            if not moved_enough:
                self._stop_align_rotation()
                return False
            self.search_exhausted = False

        foot_rear_err = normalize_angle(self.nearby_leg_angle - math.pi)
        foot_err_deg = abs(math.degrees(foot_rear_err))

        if self.search_start_mono is None:
            self.search_start_mono = now
            self.search_aimed_since_mono = None
            self.get_logger().info(
                f'[SEARCH] Mat cam nhung phat hien dau chan {self.nearby_leg_type} gan '
                f'({self.nearby_leg_dist:.2f}m, lech {foot_err_deg:.0f} deg) -> xoay cam huong ve dau chan!'
            )

        elapsed = now - self.search_start_mono
        if elapsed > self.search_max_sec:
            self.search_exhausted = True
            self.search_exhausted_angle = self.nearby_leg_angle
            self.search_exhausted_mono = now
            self._stop_align_rotation()
            self._reset_search_state(clear_exhausted=False)
            self.get_logger().info('[SEARCH] Het thoi gian tim theo dau chan -> dung yen doi nguoi.')
            return False

        aim_tol_deg = max(self.align_stop_deg, 14.0)
        if foot_err_deg <= aim_tol_deg:
            # Camera is pointed straight at the footsteps -> hold still for crisp Re-ID
            if self.search_aimed_since_mono is None:
                self.search_aimed_since_mono = now
            elif (now - self.search_aimed_since_mono) >= 1.8:
                self.search_exhausted = True
                self.search_exhausted_angle = self.nearby_leg_angle
                self.search_exhausted_mono = now
                self._stop_align_rotation()
                self._reset_search_state(clear_exhausted=False)
                self.get_logger().info(
                    '[SEARCH] Da huong cam vao dau chan 1.8s nhung khong thay dung nguoi -> dung yen doi!'
                )
                return False
            self.aligning_camera = True
            self.pub_cmd_vel.publish(Twist())
            return True

        self.search_aimed_since_mono = None
        tw = Twist()
        if self.min_surround_dist >= 0.28:
            wz = max(-self.search_yaw_speed, min(self.search_yaw_speed, 0.9 * foot_rear_err))
            if abs(wz) < 0.14:
                wz = math.copysign(0.14, foot_rear_err)
            tw.angular.z = float(wz)
        self.aligning_camera = True
        self.pub_cmd_vel.publish(tw)
        return True

    def _reset_far_alert(self):
        self.far_wait_since_mono = None
        self.far_wait_ref_dist = None
        self.alert_active = False

    def _play_far_warning_beep(self, wait_sec: float, visible: bool):
        self.alert_count += 1
        self.alert_active = True
        if self.enable_audio_alert and self.pub_audio is not None:
            msg = AudioNoteVector()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.append = False
            # Crisp two-tone attention chime ("bip-BIP!") on Create 3 speaker
            msg.notes = [
                AudioNote(frequency=880, max_runtime=RosDuration(sec=0, nanosec=180_000_000)),
                AudioNote(frequency=1175, max_runtime=RosDuration(sec=0, nanosec=220_000_000)),
            ]
            self.pub_audio.publish(msg)
        dist_str = f'{self.dist:.2f}m' if visible else 'MAT TAM NHIN'
        self.get_logger().warn(
            f'[ALERT #{self.alert_count}] Nguoi o qua xa ({dist_str}) va khong tien lai gan '
            f'qua {wait_sec:.1f}s -> Phat coi canh bao (/cmd_audio)!'
        )

    def _update_far_wait_alert(self, now: float, visible: bool):
        # Re-arm automatically whenever unlocked so next lock has audio alert ready
        if self.fsm_state in ('IDLE_WAIT_LOCK', 'FREE_NAV2'):
            self.audio_armed = True
            self._reset_far_alert()
            return

        waiting_because_far = (
            self.audio_armed
            and (self.fsm_state not in ('FRONT_YIELD', 'CLOSE_PULL_AWAY'))
            and (self.last_cmd_v <= 0.03)
            and (self.waiting_for_resume or (not visible) or (self.dist >= self.far_alert_dist))
        )
        if not waiting_because_far:
            self._reset_far_alert()
            return

        if self.far_wait_since_mono is None:
            self.far_wait_since_mono = now
            self.far_wait_ref_dist = self.dist if visible else 99.0
            self.alert_active = False
            return

        # If the person actively approaches by >= 18 cm, reset the 3s countdown so we don't beep at them
        if visible:
            if self.far_wait_ref_dist is None or self.dist > self.far_wait_ref_dist + 0.10:
                # Person moved even farther away: update reference WITHOUT resetting countdown
                self.far_wait_ref_dist = self.dist
            elif self.dist <= self.far_wait_ref_dist - 0.18:
                # Person clearly stepped closer -> reset countdown and stay quiet
                self.far_wait_ref_dist = self.dist
                self.far_wait_since_mono = now
                self.alert_active = False
                return

        wait_elapsed = now - self.far_wait_since_mono
        eff_alert_sec = max(self.far_alert_sec, 8.0) if self.fsm_state == 'WAIT_RECONFIRM' else self.far_alert_sec
        if wait_elapsed >= eff_alert_sec:
            if (now - self.last_alert_mono) >= self.alert_repeat_sec:
                self.last_alert_mono = now
                self._play_far_warning_beep(wait_elapsed, visible)

    def _control_step(self):
        now = time.monotonic()
        dt = max(0.02, min(0.3, now - self.last_step_mono))
        self.last_step_mono = now

        human_fresh = (self.last_human_rx_mono > 0.0) and ((now - self.last_human_rx_mono) <= 1.2)
        status_fresh = (self.last_tracker_status_mono > 0.0) and ((now - self.last_tracker_status_mono) <= 1.2)
        tracker_fresh = human_fresh and status_fresh
        visible = tracker_fresh and self.is_visible
        rear_err = normalize_angle(self.rel_angle - math.pi)
        rear_err_deg = abs(math.degrees(rear_err))
        if visible:
            self.last_known_rear_err = rear_err

        # 1. Handle unlocked / no tracker state
        if (not tracker_fresh) or self.tracker_mode == 'WAITING_LOCK':
            if not tracker_fresh:
                had_tracker = (self.last_human_rx_mono > 0.0) or (self.last_tracker_status_mono > 0.0)
                if had_tracker:
                    self.tracker_mode = 'TRACKER_OFFLINE'
                    if (now - getattr(self, '_last_offline_warn_mono', 0.0)) >= 5.0:
                        self._last_offline_warn_mono = now
                        self.get_logger().warn(
                            '[TRACKER] Mat tin hieu tu Module 6 (fused_human_tracker) > 1.2s -> '
                            'Khoa an toan IDLE_WAIT_LOCK (TRACKER_OFFLINE)!'
                        )
                else:
                    self.tracker_mode = 'WAITING_TRACKER'
            self.waiting_for_resume = False
            self.require_cam_resume = False
            self.lost_since_mono = None
            self._stop_align_rotation()
            self._reset_search_state(clear_exhausted=True)
            if self.free_when_unlocked:
                self.fsm_state = 'FREE_NAV2'
                self.last_cmd_v = self.max_speed
                self._publish_nav2_speed(self.max_speed, unlimited=True)
            else:
                self.fsm_state = 'IDLE_WAIT_LOCK'
                self.last_cmd_v = self.controller.brake_to_zero(dt)
                self._publish_nav2_speed(self.last_cmd_v, unlimited=False)
            self._emit_telemetry(now, visible=False)
            return

        # 2. Front pedestrian / sudden obstacle safety yield (UNTOUCHED HIGHEST SAFETY PRIORITY)
        if self.front_obs_dist < self.front_stop_dist:
            self._stop_align_rotation()
            self._reset_search_state()
            self.fsm_state = 'FRONT_YIELD'
            self.last_cmd_v = self.controller.brake_to_zero(dt)
            self._publish_nav2_speed(self.last_cmd_v, unlimited=False)
            self._emit_telemetry(now, visible=visible)
            return

        # 3. Occlusion / Stranger Blocking Guard (checked BEFORE waiting_for_resume so OCCLUDED_COAST
        #    can NEVER exit waiting_for_resume or trigger ALIGN_CAMERA!)
        if self.tracker_mode in ('OCCLUDED_COAST', 'OCCLUDED_WAIT_RECONFIRM'):
            self._stop_align_rotation()
            self._reset_search_state()
            if self.tracker_mode == 'OCCLUDED_WAIT_RECONFIRM':
                self.waiting_for_resume = True
                self.require_cam_resume = True
            self.fsm_state = 'WAIT_RECONFIRM'
            self.last_cmd_v = self.controller.brake_to_zero(dt)
            self._publish_nav2_speed(self.last_cmd_v, unlimited=False)
            self._emit_telemetry(now, visible=False)
            return

        # 4. Hysteresis LOST / RESUME protection with 0.6s debounce
        if (not visible) or (self.dist <= 0.05) or (self.dist > self.lost_dist):
            if self.lost_since_mono is None:
                self.lost_since_mono = now
            if (now - self.lost_since_mono) >= 0.6:
                self.waiting_for_resume = True
        else:
            self.lost_since_mono = None

        if self.waiting_for_resume:
            # Require real (non-COAST) measurement within resume_dist & centered in frame.
            # If waiting after OCCLUDED_WAIT_RECONFIRM, also require Camera Re-ID confirmation (CAMERA_GUIDED).
            centered_in_frame = (
                (not self.enable_camera_align)
                or (not self.audio_armed)
                or (rear_err_deg <= self.align_stop_deg)
            )
            source_ok = (self.match_type != 'COAST') and (
                (not self.require_cam_resume) or (self.tracker_mode == 'CAMERA_GUIDED')
            )
            if visible and source_ok and 0.15 < self.dist <= self.resume_dist and centered_in_frame:
                self.waiting_for_resume = False
                self.require_cam_resume = False
                if self.aligning_camera:
                    self.last_align_done_mono = now
                self._stop_align_rotation()
                self._reset_search_state(clear_exhausted=True)
                self.get_logger().info(
                    f'[FSM] Da tim thay & can giua nguoi trong khung hinh ({self.dist:.2f}m, {rear_err_deg:.0f} deg) -> Tiep tuc dan duong!'
                )
            else:
                self.last_cmd_v = self.controller.brake_to_zero(dt)
                self._publish_nav2_speed(self.last_cmd_v, unlimited=False)
                can_rotate_now = self.aligning_camera or (
                    self.robot_v < 0.06 and (now - self.last_align_done_mono) >= self.align_cooldown_sec
                )
                # Case A: Tracker sees the person -> smoothly center them inside the rear camera frame!
                if (
                    self.enable_camera_align
                    and self.audio_armed
                    and can_rotate_now
                    and visible
                    and self.match_type != 'COAST'
                    and (
                        rear_err_deg > self.align_start_deg
                        or (self.aligning_camera and rear_err_deg > self.align_stop_deg)
                        or (self.dist <= self.resume_dist and rear_err_deg > self.align_stop_deg)
                    )
                ):
                    self._reset_search_state(clear_exhausted=True)
                    self.aligning_camera = True
                    self.fsm_state = 'ALIGN_CAMERA'
                    self._publish_align_rotation(rear_err)
                # Case B: Lost person with nearby LiDAR footsteps -> rotate camera toward footsteps
                elif (
                    self.enable_camera_align
                    and self.enable_lost_search
                    and self.audio_armed
                    and can_rotate_now
                    and (not visible)
                    and self.tracker_mode not in ('OCCLUDED_WAIT_RECONFIRM', 'OCCLUDED_COAST', 'CAMERA_GUIDED')
                    and self._publish_footstep_search_rotation(now)
                ):
                    self.fsm_state = 'SEARCH_HUMAN'
                else:
                    if visible:
                        self._reset_search_state(clear_exhausted=True)
                    self._stop_align_rotation()
                    self.fsm_state = 'WAIT_RECONFIRM' if self.require_cam_resume else 'WAIT_HUMAN_LOST'
                self._emit_telemetry(now, visible=visible)
                return

        # 4B. Hard Safety Guard during the 0.6s LOST debounce window:
        #     NEVER fall through into CLOSE_PULL_AWAY or GUIDING with visible=False or dist=0.0!
        if (not visible) or (self.dist <= 0.05) or (self.dist > self.lost_dist):
            self._stop_align_rotation()
            self.last_cmd_v = self.controller.brake_to_zero(dt)
            self._publish_nav2_speed(self.last_cmd_v, unlimited=False)
            self.fsm_state = 'WAIT_HUMAN_LOST'
            self._emit_telemetry(now, visible=False)
            return

        # 5. CLOSE-RANGE PULL-AWAY:
        #    When the REAL follower walks TOO CLOSE (< close_pull_dist, e.g. 1.15m),
        #    SPEED UP crisply toward max_speed — ONLY on real (non-COAST) measurements
        #    with no active distractors nearby (preserves solo LIDAR_CLOSE_FOLLOW!).
        if visible and self.dist < self.close_pull_dist and self.match_type != 'COAST' and self.active_distractors == 0:
            self._stop_align_rotation()
            self.fsm_state = 'CLOSE_PULL_AWAY'
            closeness = max(0.0, self.target_dist - self.dist)
            v_desired = min(self.max_speed, max(self.human_v + 0.10, 0.25) + 0.40 * closeness)
            self.last_cmd_v = self.controller.apply_slew_limit(v_desired, dt)
            self._publish_nav2_speed(self.last_cmd_v, unlimited=False)
            self._emit_telemetry(now, visible=visible)
            return

        # 6. Human paused/stopped behind robot: hold linearly in place WITHOUT hijacking /cmd_vel
        #    (so robot stays aligned with Nav2's path instead of twisting sideways).
        if self.human_v < 0.06 and self.dist >= self.target_dist - 0.05:
            self._stop_align_rotation()
            self.last_cmd_v = self.controller.brake_to_zero(dt)
            self._publish_nav2_speed(self.last_cmd_v, unlimited=False)
            self.fsm_state = 'WAIT_HUMAN_STOPPED'
            self._emit_telemetry(now, visible=visible)
            return

        # 7. Normal Adaptive Guiding (FF-P / Fuzzy / SFM / MPC)
        #    Nav2 retains 100% uninterrupted steering authority during guiding & corner turns
        #    (360-deg LiDAR bridges corners seamlessly without fighting Nav2 via /cmd_vel_align).
        self._stop_align_rotation()
        self.fsm_state = 'GUIDING'
        startup_nudge = (self.dist < self.target_dist - 0.10) and (self.robot_v < 0.05)
        v_cmd = self.controller.compute(
            dist=self.dist,
            human_v=self.human_v,
            robot_v=self.robot_v,
            front_obs_dist=self.front_obs_dist,
            dt=dt,
            startup_nudge=startup_nudge,
        )
        if v_cmd < 0.03:
            v_cmd = 0.0
        self.last_cmd_v = v_cmd
        self._publish_nav2_speed(v_cmd, unlimited=False)
        self._emit_telemetry(now, visible=visible)

    def _emit_telemetry(self, now: float, visible: bool):
        self._update_far_wait_alert(now, visible)
        # Safely suppress Nav2 in-place rotation via cmd_vel_mux while holding at WAIT_* with an active goal
        # (does NOT spam /cmd_vel so manual teleop/E-stop always retain full priority!)
        hold_nav = (
            self.goal_active
            and (not self.aligning_camera)
            and (self.last_cmd_v <= 0.01)
            and (self.fsm_state in ('WAIT_RECONFIRM', 'WAIT_HUMAN_LOST', 'WAIT_HUMAN_STOPPED', 'FRONT_YIELD', 'IDLE_WAIT_LOCK', 'GUIDING'))
        )
        self.pub_hold_nav.publish(Bool(data=bool(hold_nav)))
        t_rel = now - self.start_mono
        dist_err = self.dist - self.target_dist if visible else 0.0

        status = {
            'controller': self.controller_type,
            'fsm_state': self.fsm_state,
            'tracker_mode': self.tracker_mode,
            'dist_m': round(self.dist, 3),
            'target_dist_m': self.target_dist,
            'dist_error_m': round(dist_err, 3),
            'human_v_mps': round(self.human_v, 3),
            'robot_v_mps': round(self.robot_v, 3),
            'v_cmd_mps': round(self.last_cmd_v, 3),
            'front_obs_m': round(self.front_obs_dist, 3),
            'is_visible': visible,
            'audio_alert': self.alert_active,
            'alert_count': self.alert_count,
        }
        smsg = String()
        smsg.data = json.dumps(status)
        self.pub_status.publish(smsg)

        if self.csv_writer is not None:
            self.csv_writer.writerow([
                f'{t_rel:.3f}', self.controller_type, self.fsm_state, self.tracker_mode,
                f'{self.dist:.3f}', f'{self.target_dist:.2f}', f'{dist_err:.3f}',
                f'{self.human_v:.3f}', f'{self.robot_v:.3f}', f'{self.last_cmd_v:.3f}',
                f'{self.front_obs_dist:.3f}', 1 if visible else 0,
            ])

        if now - self._last_log_mono >= 1.0:
            self._last_log_mono = now
            self.get_logger().info(
                f'[{self.controller.name:5s} | {self.fsm_state:18s}] '
                f'd={self.dist:.2f}m (d*={self.target_dist:.1f}) | '
                f'v_h={self.human_v:.2f} | v_r={self.robot_v:.2f} -> speed_limit={self.last_cmd_v:.2f} m/s | '
                f'obs={self.front_obs_dist:.2f}m'
            )

    def restore_nav2_default_speed(self):
        try:
            self._publish_nav2_speed(0.0, unlimited=True)
        except Exception:
            pass

    def destroy_node(self):
        self._stop_align_rotation()
        try:
            if getattr(self, 'tf_listener', None) is not None:
                self.tf_listener.unregister()
                self.tf_listener.unregister = lambda: None
                self.tf_listener = None
        except Exception:
            pass
        try:
            self.pub_hold_nav.publish(Bool(data=False))
        except Exception:
            pass
        self.restore_nav2_default_speed()
        if self.csv_file is not None:
            self.csv_file.flush()
            self.csv_file.close()
            print(f'\n[LOG] Da luu du lieu thuc nghiem tai: {self.csv_path}', flush=True)
        super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description='Block 3: Real-Robot Adaptive-Speed Nav2 Supervisor.')
    parser.add_argument('--controller', default='ffp', choices=['ffp', 'fuzzy', 'sfm', 'mpc'],
                        help='Adaptive controller algorithm (default: ffp)')
    parser.add_argument('--target-dist', type=float, default=1.5,
                        help='Desired following distance d* in meters where camera frames person well (default: 1.5)')
    parser.add_argument('--close-pull-dist', type=float, default=1.15,
                        help='Distance (m) below which robot speeds up to pull back into camera range (default: 1.15)')
    parser.add_argument('--lost-dist', type=float, default=3.2,
                        help='Distance threshold d_lost to halt and wait (default: 3.2)')
    parser.add_argument('--resume-dist', type=float, default=2.4,
                        help='Hysteresis distance d_resume to resume guiding (default: 2.4)')
    parser.add_argument('--max-speed', type=float, default=0.29,
                        help='Max safe TurtleBot 4 guiding speed in m/s (default: 0.29 to keep steering headroom below Create 3 0.306 m/s cap)')
    parser.add_argument('--max-accel', type=float, default=0.55,
                        help='Max acceleration m/s^2 (default: 0.55)')
    parser.add_argument('--max-decel', type=float, default=0.70,
                        help='Max braking deceleration m/s^2 (default: 0.70)')
    parser.add_argument('--kp-dist', type=float, default=0.28,
                        help='Proportional distance gain for FF-P (default: 0.28)')
    parser.add_argument('--occluded-cap', type=float, default=0.14,
                        help='Speed cap (m/s) when passerby occludes target (default: 0.14)')
    parser.add_argument('--front-stop-dist', type=float, default=0.32,
                        help='Emergency front collision yield distance in meters (default: 0.32)')
    parser.add_argument('--no-camera-align', action='store_true',
                        help='Disable automatic in-place rear-camera alignment toward person')
    parser.add_argument('--align-start-deg', type=float, default=22.0,
                        help='Rear bearing angle (deg) to trigger active rear-camera alignment (default: 22 deg)')
    parser.add_argument('--align-stop-deg', type=float, default=10.0,
                        help='Rear bearing angle (deg) to finish alignment with hysteresis (default: 10 deg)')
    parser.add_argument('--align-max-yaw', type=float, default=0.40,
                        help='Max angular speed (rad/s) for rear-camera alignment (default: 0.40)')
    parser.add_argument('--no-lost-search', action='store_true',
                        help='Disable footstep-guided rear-camera search rotation when person is lost')
    parser.add_argument('--search-yaw-speed', type=float, default=0.35,
                        help='Gentle angular speed (rad/s) when turning camera toward nearby footsteps (default: 0.35)')
    parser.add_argument('--search-max-sec', type=float, default=9.0,
                        help='Max seconds for footstep-guided camera search before resting (default: 9.0)')
    parser.add_argument('--search-nearby-dist', type=float, default=2.5,
                        help='Max LiDAR footstep distance (m) to allow camera search when lost (default: 2.5)')
    parser.add_argument('--far-alert-dist', type=float, default=2.2,
                        help='Distance (m) beyond which waiting robot sounds horn if person does not approach (default: 2.2)')
    parser.add_argument('--far-alert-sec', type=float, default=3.0,
                        help='Seconds waiting for far/lost person to move closer before sounding horn (default: 3.0)')
    parser.add_argument('--alert-repeat-sec', type=float, default=3.0,
                        help='Seconds between repeated warning beeps while person still does not approach (default: 3.0)')
    parser.add_argument('--no-audio-alert', action='store_true',
                        help='Disable Create 3 /cmd_audio warning horn when person lags far behind')
    parser.add_argument('--free-when-unlocked', action='store_true',
                        help='Allow full Nav2 speed when no person is locked yet (default: wait for lock)')
    parser.add_argument('--rate-hz', type=float, default=10.0,
                        help='Control loop frequency Hz (default: 10.0)')
    parser.add_argument('--log-dir', default=DEFAULT_LOG_DIR,
                        help='Directory to save CSV experiment logs')
    parser.add_argument('--no-log', action='store_true',
                        help='Disable CSV logging')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = AdaptiveSpeedSupervisor(args)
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
