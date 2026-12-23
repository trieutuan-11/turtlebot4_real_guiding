#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Block 2B — Camera-Guided 360-deg LiDAR Human Tracker + 2D Kalman Filter (TurtleBot 4).

Fuses:
  - /camera_reid/target (JSON from Block 2A camera_person_reid.py)
  - /scan               (RPLiDAR A1 360-deg 2D LiDAR)
  - /odom               (Create 3 wheel odometry for ego-motion compensation)
  - TF2                 (base_link <- rplidar_link)

4-Mode Fusion State Machine:
  1. CAMERA_GUIDED       : Camera sees locked target -> LiDAR ONLY accepts leg clusters
                           inside camera bearing cone (theta_cam +/- 14 deg), preventing
                           ID switches to passersby or chair legs.
  2. OCCLUDED_COAST      : Camera sees a passerby blocking the target -> freezes updates
                           against crossing legs and coasts KF smoothly up to 1.5s.
  3. LIDAR_CORNER_BRIDGE : Target exits camera's 69-deg FoV during a 90-deg turn ->
                           360-deg LiDAR + tight KF gating bridges tracking smoothly
                           until camera re-acquires target.
  4. LIDAR_ONLY          : Optional fallback (--allow-lidar-only) when Block 2A is off,
                           useful for thesis ablation comparing LiDAR-only vs Fusion.

Publishes:
  - /human/relative_state (Float32MultiArray): [dist, rel_angle, human_v, robot_v, is_visible]
  - /fused_tracker/status (std_msgs/String, JSON)
  - /fused_tracker/marker (visualization_msgs/Marker) for RViz2
"""

import argparse
import json
import math
import os
import sys
import time
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('GOMP_SPINCOUNT', '0')

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time

from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker


def euler_from_quaternion(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class ConstantVelocityKalmanFilter2D:
    """Linear 2D Constant-Velocity Kalman Filter for human state [x, y, vx, vy]^T in odom frame."""

    def __init__(self, process_noise_accel: float = 1.4, meas_noise_std: float = 0.045):
        self.x = np.zeros((4, 1), dtype=float)
        self.P = np.eye(4, dtype=float)
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ], dtype=float)
        self.R = np.eye(2, dtype=float) * (meas_noise_std ** 2)
        self.q_var = process_noise_accel ** 2
        self.initialized = False

    def reset(self, x0: float, y0: float):
        self.x = np.array([[x0], [y0], [0.0], [0.0]], dtype=float)
        self.P = np.diag([0.05, 0.05, 0.25, 0.25])
        self.initialized = True

    def clear(self):
        self.initialized = False

    def predict(self, dt: float, damp_vel: float = 1.0, max_vel: float = 0.85):
        if not self.initialized or dt <= 0.0:
            return
        F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, damp_vel, 0.0],
            [0.0, 0.0, 0.0, damp_vel],
        ], dtype=float)
        dt2 = dt * dt
        dt3 = dt2 * dt * 0.5
        dt4 = dt2 * dt2 * 0.25
        Q = np.array([
            [dt4, 0.0, dt3, 0.0],
            [0.0, dt4, 0.0, dt3],
            [dt3, 0.0, dt2, 0.0],
            [0.0, dt3, 0.0, dt2],
        ], dtype=float) * self.q_var
        self.x = F @ self.x
        # Cap internal KF velocity so a brief dropout never launches predicted position to 4.8m
        vx, vy = float(self.x[2, 0]), float(self.x[3, 0])
        spd = math.hypot(vx, vy)
        if spd > max_vel:
            scale = max_vel / spd
            self.x[2, 0] = vx * scale
            self.x[3, 0] = vy * scale
        self.P = F @ self.P @ F.T + Q

    def update(self, zx: float, zy: float, max_innov: float = 0.50, max_vel: float = 0.85):
        if not self.initialized:
            self.reset(zx, zy)
            return
        z = np.array([[zx], [zy]], dtype=float)
        y = z - self.H @ self.x
        # Huber-style innovation clamp prevents single noisy leg-edge ray from spiking v_h > 1.2 m/s
        inorm = float(math.hypot(float(y[0, 0]), float(y[1, 0])))
        if inorm > max_innov:
            y = y * (max_innov / inorm)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        vx, vy = float(self.x[2, 0]), float(self.x[3, 0])
        spd = math.hypot(vx, vy)
        if spd > max_vel:
            scale = max_vel / spd
            self.x[2, 0] = vx * scale
            self.x[3, 0] = vy * scale
        I = np.eye(4, dtype=float)
        self.P = (I - K @ self.H) @ self.P

    @property
    def pos(self):
        return float(self.x[0, 0]), float(self.x[1, 0])

    @property
    def vel(self):
        return float(self.x[2, 0]), float(self.x[3, 0])


class FusedHumanTracker(Node):
    def __init__(self, args):
        super().__init__('fused_human_tracker')
        self.args = args

        # LiDAR clustering parameters (tuned for real RPLiDAR A1 close 0.25m & far 3.8m)
        self.cluster_jump_dist = 0.20
        self.min_leg_points = 2
        self.min_leg_width = 0.03
        self.max_leg_width = 0.42
        self.min_leg_pair_dist = 0.08
        self.max_leg_pair_dist = 0.65
        self.min_single_body_width = 0.12
        self.max_single_body_width = 0.78
        self.leg_radius_offset = 0.065
        self.body_radius_offset = 0.12
        self.min_detect_range = 0.22
        self.max_detect_range = float(args.max_range)
        self.close_follow_dist = float(args.close_follow_dist)

        # Fusion gates
        self.cam_angle_gate_rad = math.radians(float(args.cam_angle_gate_deg))
        self.crowd_cam_angle_gate_rad = math.radians(float(args.crowd_cam_angle_gate_deg))
        self.kf_assoc_gate = float(args.assoc_gate)
        self.occluded_coast_sec = float(args.occluded_coast_sec)
        self.corner_timeout_sec = float(args.corner_timeout_sec)
        self.nearby_leg_max_dist = float(args.nearby_leg_dist)
        self.allow_lidar_only = bool(args.allow_lidar_only)
        self.distractor_timeout_sec = float(args.distractor_timeout_sec)
        self.max_distractor_tracks = 3

        # Robot odom state
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.robot_vx = 0.0
        self.has_odom = False

        # Fallback TurtleBot 4 Standard URDF TF (rplidar_link -> base_link)
        self.lidar_tx = -0.04
        self.lidar_ty = 0.0
        self.lidar_tyaw = math.pi / 2.0
        self.tf_resolved = False
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Latest Camera Re-ID message
        self.cam_data = None
        self.cam_rx_mono = 0.0
        self.cam_rx_robot_yaw = 0.0
        self.last_cam_visible_mono = 0.0
        self.last_occluded_mono = 0.0
        self.last_lock_seq = 0
        self.max_coast_visible_sec = 1.0
        self.max_blind_bridge_crowd_sec = 5.0
        self.max_blind_bridge_solo_sec = 10.0

        # Kalman Filter & tracking state (primary TARGET + lightweight DISTRACTOR tracks)
        self.kf = ConstantVelocityKalmanFilter2D(process_noise_accel=1.4, meas_noise_std=0.045)
        self.distractor_kfs = []
        self._next_distractor_id = 1
        self.last_scan_mono = None
        self.last_meas_mono = None
        self.smoothed_human_speed = 0.0
        self.mode = 'WAITING'
        self.last_match_type = 'NONE'
        self._last_log_mono = 0.0
        # Outlier-resistant re-lock, foreground-override & nearby-footstep buffers
        self._relock_cand = None
        self._relock_count = 0
        self._fg_override_count = 0
        self.last_known_human_odom = None
        self.last_known_human_mono = 0.0
        self._nearby_leg_streak = 0
        self._last_nearby_leg = None
        self._last_nearby_leg_mono = 0.0
        self.nearby_leg_found = False
        self.nearby_leg_dist = 0.0
        self.nearby_leg_angle = math.pi
        self.nearby_leg_type = 'NONE'
        # Cached rear LiDAR leg clusters for bidirectional LiDAR -> Camera fusion feedback
        self._last_rear_cands = []
        self._last_now = 0.0
        self._last_err_log_mono = 0.0

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.sub_scan = self.create_subscription(LaserScan, '/scan', self._on_scan, qos_sensor)
        self.sub_odom = self.create_subscription(Odometry, '/odom', self._on_odom, qos_sensor)
        self.sub_cam = self.create_subscription(String, '/camera_reid/target', self._on_camera_target, 10)

        self.pub_rel = self.create_publisher(Float32MultiArray, '/human/relative_state', 10)
        self.pub_status = self.create_publisher(String, '/fused_tracker/status', 10)
        self.pub_marker = self.create_publisher(Marker, '/fused_tracker/marker', 10)

        self.get_logger().info(
            f'FusedHumanTracker ready (cam_angle_gate=+/-{args.cam_angle_gate_deg:.1f} deg, '
            f'allow_lidar_only={self.allow_lidar_only})'
        )

    def _on_odom(self, msg: Odometry):
        try:
            x = float(msg.pose.pose.position.x)
            y = float(msg.pose.pose.position.y)
            yaw = float(euler_from_quaternion(msg.pose.pose.orientation))
            vx = float(msg.twist.twist.linear.x)
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw) and math.isfinite(vx)):
                return
            self.has_odom = True
            self.robot_x = x
            self.robot_y = y
            self.robot_yaw = yaw
            self.robot_vx = vx
        except Exception:
            now = time.monotonic()
            if (now - getattr(self, '_last_err_log_mono', 0.0)) >= 2.0:
                self._last_err_log_mono = now
                self.get_logger().error(f'[ODOM-ERR]\n{traceback.format_exc()}')

    def _on_camera_target(self, msg: String):
        try:
            data = json.loads(msg.data)
            self.cam_data = data
            self.cam_rx_mono = time.monotonic()
            self.cam_rx_robot_yaw = self.robot_yaw
            # If user explicitly unlocked camera target, clear KF unless lidar-only is allowed
            if not data.get('locked', False) and not self.allow_lidar_only:
                self.kf.clear()
                self.distractor_kfs = []
                self.last_cam_visible_mono = 0.0
                self.last_occluded_mono = 0.0
                self.smoothed_human_speed = 0.0
                self._fg_override_count = 0
                self._relock_count = 0
                self.last_known_human_odom = None
                self._reset_nearby_leg()
                self.mode = 'WAITING_LOCK'
            elif data.get('locked', False):
                lseq = int(data.get('lock_seq', 0))
                if lseq > 0 and lseq != self.last_lock_seq:
                    self.last_lock_seq = lseq
                    self.kf.clear()
                    self.distractor_kfs = []
                    self.last_cam_visible_mono = 0.0
                    self.last_occluded_mono = 0.0
                    self.smoothed_human_speed = 0.0
                    self._fg_override_count = 0
                    self._relock_cand = None
                    self._relock_count = 0
                    self.last_known_human_odom = None
                    self._reset_nearby_leg()
                    self.get_logger().info(f'[LOCK #{lseq}] Chot khoa moi -> reset KF de bat lai chan gan nhat!')
        except Exception:
            pass

    def _resolve_lidar_tf(self, scan_frame: str):
        if self.tf_resolved or not scan_frame:
            return
        try:
            tf = self.tf_buffer.lookup_transform('base_link', scan_frame, Time())
            self.lidar_tx = tf.transform.translation.x
            self.lidar_ty = tf.transform.translation.y
            self.lidar_tyaw = euler_from_quaternion(tf.transform.rotation)
            self.tf_resolved = True
            self.get_logger().info(
                f'Resolved TF base_link <- {scan_frame}: '
                f'tx={self.lidar_tx:.3f}, ty={self.lidar_ty:.3f}, yaw={math.degrees(self.lidar_tyaw):.1f} deg'
            )
            # Static sensor mount TF is resolved -> release /tf & /tf_static subscriptions to save ~50% CPU
            try:
                if self.tf_listener is not None:
                    self.tf_listener.unregister()
                    self.tf_listener.unregister = lambda: None
                    self.tf_listener = None
            except Exception:
                pass
        except Exception:
            pass

    def _base_to_odom(self, xb: float, yb: float):
        c = math.cos(self.robot_yaw)
        s = math.sin(self.robot_yaw)
        return self.robot_x + xb * c - yb * s, self.robot_y + xb * s + yb * c

    def _odom_to_base(self, xo: float, yo: float):
        dx = xo - self.robot_x
        dy = yo - self.robot_y
        c = math.cos(self.robot_yaw)
        s = math.sin(self.robot_yaw)
        return dx * c + dy * s, -dx * s + dy * c

    def _reset_nearby_leg(self):
        self._nearby_leg_streak = 0
        self._last_nearby_leg = None
        self._last_nearby_leg_mono = 0.0
        self.nearby_leg_found = False
        self.nearby_leg_dist = 0.0
        self.nearby_leg_angle = math.pi
        self.nearby_leg_type = 'NONE'

    def _predict_and_prune_distractors(self, dt: float, now: float):
        """Predict active distractor LiDAR Kalman filters forward and prune stale tracks."""
        kept = []
        max_no_cam = max(6.0, self.distractor_timeout_sec * 1.8)
        for dk in self.distractor_kfs:
            age = now - dk['last_meas_mono']
            cam_age = now - dk['last_cam_mono']
            if age > self.distractor_timeout_sec or cam_age > max_no_cam:
                continue
            damp = 0.55 if age >= 0.30 else 0.90
            dk['kf'].predict(dt, damp_vel=damp, max_vel=0.95)
            # Prune if a distractor somehow collapsed directly onto the active target position
            if self.kf.initialized:
                tx, ty = self.kf.pos
                dx, dy = dk['kf'].pos
                if math.hypot(dx - tx, dy - ty) < 0.22 and (now - dk['last_cam_mono']) > 0.6:
                    continue
            kept.append(dk)
        self.distractor_kfs = kept

    def _update_distractors_from_camera(self, cam_distractors, cands, target_matched, now: float, dyaw: float = 0.0):
        """Seed and update lightweight LiDAR KFs for camera-detected strangers/passersby."""
        if not cam_distractors or not cands:
            return
        # Protect BOTH active TARGET KF and recent last_known_human_odom so we NEVER seed a
        # brand-new distractor KF right on top of the locked target's own legs after brief occlusion!
        tx, ty = (None, None)
        if self.kf.initialized:
            tx, ty = self.kf.pos
        elif self.last_known_human_odom is not None and (now - self.last_known_human_mono) <= 6.0:
            tx, ty = self.last_known_human_odom
        used_cand_ids = set()
        used_dk_ids = set()
        if target_matched is not None:
            used_cand_ids.add(id(target_matched))

        # Match each camera distractor bearing to its best remaining LiDAR leg cluster
        distractor_gate = math.radians(15.0)
        for dr in cam_distractors:
            try:
                d_bear = normalize_angle(float(dr['bearing_base_rad']) - dyaw)
                d_dist = float(dr.get('coarse_dist_m', 0.0))
            except Exception:
                continue
            pool = []
            for c in cands:
                if id(c) in used_cand_ids:
                    continue
                if abs(normalize_angle(c['angle'] - d_bear)) > distractor_gate:
                    continue
                # Never steal a cluster sitting right on top of the locked target
                if tx is not None and math.hypot(c['xo'] - tx, c['yo'] - ty) < 0.42:
                    continue
                pool.append(c)
            if not pool:
                continue

            # Prefer matching an existing distractor KF first; otherwise pick closest cluster to camera dist
            best_dk = None
            best_cand = None
            best_score = 1e9
            for dk in self.distractor_kfs:
                if dk['id'] in used_dk_ids:
                    continue
                px, py = dk['kf'].pos
                for c in pool:
                    d_kf = math.hypot(c['xo'] - px, c['yo'] - py)
                    if d_kf <= 0.85:
                        sc = d_kf + 0.6 * abs(normalize_angle(c['angle'] - d_bear))
                        if sc < best_score:
                            best_score = sc
                            best_dk = dk
                            best_cand = c

            if best_dk is not None and best_cand is not None:
                best_dk['kf'].update(best_cand['xo'], best_cand['yo'])
                best_dk['last_meas_mono'] = now
                best_dk['last_cam_mono'] = now
                used_cand_ids.add(id(best_cand))
                used_dk_ids.add(best_dk['id'])
            else:
                cand = min(
                    pool,
                    key=lambda c: (abs(c['range'] - d_dist) if d_dist > 0.3 else 0.5 * c['range'])
                    + 1.2 * abs(normalize_angle(c['angle'] - d_bear))
                    - (0.20 if c['type'] == 'TWO_LEG' else 0.0),
                )
                # Only spawn a BRAND-NEW distractor KF when target is currently visible (2-person scene)
                # OR the new cluster is clearly separated (>= 0.55m) from target's recent position!
                far_from_target = (tx is None) or (math.hypot(cand['xo'] - tx, cand['yo'] - ty) >= 0.55)
                if cand['range'] <= self.max_detect_range and (target_matched is not None or far_from_target):
                    nkf = ConstantVelocityKalmanFilter2D(process_noise_accel=1.5, meas_noise_std=0.06)
                    nkf.reset(cand['xo'], cand['yo'])
                    new_id = self._next_distractor_id
                    self.distractor_kfs.append({
                        'id': new_id,
                        'kf': nkf,
                        'last_meas_mono': now,
                        'last_cam_mono': now,
                    })
                    self._next_distractor_id += 1
                    used_cand_ids.add(id(cand))
                    used_dk_ids.add(new_id)

        if len(self.distractor_kfs) > self.max_distractor_tracks:
            self.distractor_kfs.sort(key=lambda d: d['last_meas_mono'], reverse=True)
            self.distractor_kfs = self.distractor_kfs[:self.max_distractor_tracks]

    def _update_distractors_from_lidar(self, cands, now: float, exclude_cand=None):
        """Maintain active distractor KFs with pure LiDAR leg clusters ONLY during occlusion (max 6s without camera)."""
        if not self.distractor_kfs or not cands:
            return
        tx, ty = (None, None)
        if self.kf.initialized:
            tx, ty = self.kf.pos
        elif self.last_known_human_odom is not None and (now - self.last_known_human_mono) <= 6.0:
            tx, ty = self.last_known_human_odom

        used_ids = {id(exclude_cand)} if exclude_cand is not None else set()
        for dk in self.distractor_kfs:
            # Skip tracks already updated on this scan OR not confirmed by camera recently
            if (now - dk['last_meas_mono']) < 0.05 or (now - dk['last_cam_mono']) > 5.5:
                continue
            px, py = dk['kf'].pos
            best_c = None
            best_d = 0.48
            for c in cands:
                if id(c) in used_ids:
                    continue
                if tx is not None and math.hypot(c['xo'] - tx, c['yo'] - ty) < 0.45:
                    continue
                d = math.hypot(c['xo'] - px, c['yo'] - py)
                if d < best_d:
                    best_d = d
                    best_c = c
            if best_c is not None:
                dk['kf'].update(best_c['xo'], best_c['yo'])
                dk['last_meas_mono'] = now
                used_ids.add(id(best_c))

    def _is_on_active_distractor(self, xo: float, yo: float, now: float, radius: float = 0.48, target_margin: float = 0.22) -> bool:
        """Return True if (xo, yo) sits on a recently camera-confirmed LiDAR distractor track rather than TARGET."""
        if not self.distractor_kfs:
            return False
        ref_target = None
        if self.kf.initialized:
            ref_target = self.kf.pos
        elif self.last_known_human_odom is not None and (now - self.last_known_human_mono) <= 8.0:
            ref_target = self.last_known_human_odom
        d_target = math.hypot(xo - ref_target[0], yo - ref_target[1]) if ref_target is not None else 99.0

        for dk in self.distractor_kfs:
            if (now - dk['last_meas_mono']) > self.distractor_timeout_sec:
                continue
            if (now - dk['last_cam_mono']) > 4.5:
                continue
            d_dk = math.hypot(xo - dk['kf'].pos[0], yo - dk['kf'].pos[1])
            if d_dk <= radius and d_dk < (d_target - target_margin):
                return True
        return False

    @staticmethod
    def _solve_assignment(cost_matrix: np.ndarray):
        """1-to-1 optimal assignment with Hungarian solver (and greedy fallback if SciPy unavailable)."""
        if linear_sum_assignment is not None:
            r_ind, c_ind = linear_sum_assignment(cost_matrix)
            return list(zip(r_ind.tolist(), c_ind.tolist()))
        # Simple deterministic greedy fallback for small M x (N+M) matrices
        n_rows, n_cols = cost_matrix.shape
        used_r, used_c = set(), set()
        pairs = []
        entries = []
        for r in range(n_rows):
            for c in range(n_cols):
                entries.append((float(cost_matrix[r, c]), r, c))
        entries.sort(key=lambda x: x[0])
        for _val, r, c in entries:
            if r in used_r or c in used_c:
                continue
            used_r.add(r)
            used_c.add(c)
            pairs.append((r, c))
            if len(used_r) == n_rows:
                break
        return pairs

    def _assign_target_and_distractors(self, cands, target_gate: float, now: float):
        """
        Joint 1-to-1 assignment between [TARGET KF, distractor KFs...] and LiDAR leg candidates.
        Prevents TARGET KF from stealing a following stranger's legs during 90-deg turns or close-follow!
        """
        if not self.kf.initialized or not cands:
            return None

        tx, ty = self.kf.pos
        active_dks = [dk for dk in self.distractor_kfs if (now - dk['last_meas_mono']) <= self.distractor_timeout_sec]

        # Dynamically tighten BOTH target and close distractor gates symmetrically + normalize cost
        # with uniform dummy cost (1.05) so a distractor can NEVER steal the target's real legs!
        eff_target_gate = target_gate
        if active_dks:
            min_sep = min(math.hypot(dk['kf'].pos[0] - tx, dk['kf'].pos[1] - ty) for dk in active_dks)
            if min_sep < 1.30:
                eff_target_gate = min(eff_target_gate, max(0.32, 0.48 * min_sep))

        tracks = [('target', self.kf, eff_target_gate)]
        for dk in active_dks:
            sep_t = math.hypot(dk['kf'].pos[0] - tx, dk['kf'].pos[1] - ty)
            dk_gate = min(self.kf_assoc_gate, max(0.32, 0.48 * sep_t)) if sep_t < 1.30 else self.kf_assoc_gate
            tracks.append(('distractor', dk, dk_gate))

        m = len(tracks)
        n = len(cands)
        big_cost = 1e5
        cost = np.full((m, n + m), big_cost, dtype=float)

        for ti, (kind, obj, gate) in enumerate(tracks):
            px, py = obj.pos if kind == 'target' else obj['kf'].pos
            inv_gate = 1.0 / max(gate, 0.1)
            for ci, c in enumerate(cands):
                d_pred = math.hypot(c['xo'] - px, c['yo'] - py)
                if d_pred <= gate:
                    adj = max(0.0, d_pred - (0.08 if c['type'] == 'TWO_LEG' else 0.0))
                    cost[ti, ci] = adj * inv_gate
            # Uniform normalized dummy cost (1.05) for every track -> strictly symmetric assignment!
            cost[ti, n + ti] = 1.05

        assignments = self._solve_assignment(cost)
        matched_target = None
        for ti, ci in assignments:
            if ci >= n or cost[ti, ci] >= big_cost * 0.5:
                continue
            cand = cands[ci]
            kind, obj, _gate = tracks[ti]
            if kind == 'target':
                matched_target = cand
            else:
                obj['kf'].update(cand['xo'], cand['yo'])
                obj['last_meas_mono'] = now
        return matched_target

    def _is_candidate_near_distractor(self, xo: float, yo: float, now: float) -> bool:
        """Return True if a 360-deg LiDAR footstep belongs to a tracked stranger rather than the lost target."""
        if not self.distractor_kfs:
            return False
        d_target = (
            math.hypot(xo - self.last_known_human_odom[0], yo - self.last_known_human_odom[1])
            if self.last_known_human_odom is not None
            else 99.0
        )
        for dk in self.distractor_kfs:
            if (now - dk['last_meas_mono']) > self.distractor_timeout_sec:
                continue
            d_dist = math.hypot(xo - dk['kf'].pos[0], yo - dk['kf'].pos[1])
            if d_dist <= 0.55 and d_dist < (d_target - 0.15):
                return True
        return False

    def _update_nearby_footstep(self, msg: LaserScan, now: float, active_search_allowed: bool):
        """
        Detect whether a human footstep/leg cluster (360-deg LiDAR) is still nearby around the
        robot when the camera loses sight of the locked person.
        Used by Block 3 so the robot ONLY rotates the rear camera to search when footsteps are
        actually detected nearby (instead of blindly spinning in an empty corridor).
        """
        if not active_search_allowed:
            self._reset_nearby_leg()
            return

        cands_360 = self._extract_candidates(msg, sector='all', max_range_override=self.nearby_leg_max_dist)
        has_recent_pos = (
            self.last_known_human_odom is not None
            and (now - self.last_known_human_mono) <= 20.0
        )

        best = None
        best_score = 1e9
        for c in cands_360:
            xo, yo = self._base_to_odom(c['xb'], c['yb'])
            c['xo'], c['yo'] = xo, yo
            # Never rotate camera search toward a known following stranger's footsteps!
            if self._is_candidate_near_distractor(xo, yo, now):
                continue
            r = c['range']
            if has_recent_pos:
                d_last = math.hypot(xo - self.last_known_human_odom[0], yo - self.last_known_human_odom[1])
                ok = (
                    (c['type'] == 'TWO_LEG' and r <= self.nearby_leg_max_dist and d_last <= 2.5)
                    or (c['type'] == 'TWO_LEG' and r <= 1.8)
                    or (c['type'] == 'SINGLE_BODY' and r <= 1.5 and d_last <= 1.2)
                )
                if not ok:
                    continue
                score = 0.6 * d_last + 0.4 * r - (0.35 if c['type'] == 'TWO_LEG' else 0.0)
            else:
                if c['type'] != 'TWO_LEG' or r > min(1.8, self.nearby_leg_max_dist):
                    continue
                score = r
            if score < best_score:
                best_score = score
                best = c

        if best is not None:
            self._nearby_leg_streak = min(10, self._nearby_leg_streak + 1)
            self._last_nearby_leg = best
            self._last_nearby_leg_mono = now
            if self._nearby_leg_streak >= 2:
                self.nearby_leg_found = True
                self.nearby_leg_dist = best['range']
                self.nearby_leg_angle = best['angle']
                self.nearby_leg_type = best['type']
        else:
            # Brief 0.6s hold against single-scan ray dropout while turning, then clear cleanly
            if self._last_nearby_leg is not None and (now - self._last_nearby_leg_mono) <= 0.6 and self.nearby_leg_found:
                xb, yb = self._odom_to_base(self._last_nearby_leg['xo'], self._last_nearby_leg['yo'])
                self.nearby_leg_dist = math.hypot(xb, yb)
                self.nearby_leg_angle = math.atan2(yb, xb)
            else:
                self._reset_nearby_leg()

    def _extract_candidates(self, msg: LaserScan, allow_side_sector: bool = False,
                            sector: str = None, max_range_override: float = None):
        """Extract TWO_LEG and SINGLE_BODY human candidates in base_link frame."""
        if sector is None:
            sector = 'side' if allow_side_sector else 'rear'
        max_r = self.max_detect_range if max_range_override is None else float(max_range_override)
        points = []
        angle = msg.angle_min
        max_cluster_range = max(max_r + 1.5, 6.0)

        for r in msg.ranges:
            if math.isfinite(r) and msg.range_min <= r <= min(msg.range_max, max_cluster_range):
                theta_b = angle + self.lidar_tyaw
                xb = self.lidar_tx + r * math.cos(theta_b)
                yb = self.lidar_ty + r * math.sin(theta_b)
                points.append((xb, yb))
            else:
                points.append(None)
            angle += msg.angle_increment

        # 1. Sequential Jump-Distance Clustering (keeps walls as long clusters -> rejected)
        raw_clusters = []
        current = []
        jump_sq = self.cluster_jump_dist ** 2
        for pt in points:
            if pt is None:
                if current:
                    raw_clusters.append(current)
                    current = []
                continue
            if not current:
                current.append(pt)
            else:
                dx = pt[0] - current[-1][0]
                dy = pt[1] - current[-1][1]
                if (dx * dx + dy * dy) <= jump_sq:
                    current.append(pt)
                else:
                    raw_clusters.append(current)
                    current = [pt]
        if current:
            raw_clusters.append(current)

        # Merge wrap-around cluster across -pi/+pi seam
        if len(raw_clusters) >= 2 and points[0] is not None and points[-1] is not None:
            dx = raw_clusters[0][0][0] - raw_clusters[-1][-1][0]
            dy = raw_clusters[0][0][1] - raw_clusters[-1][-1][1]
            if (dx * dx + dy * dy) <= jump_sq:
                raw_clusters[0] = raw_clusters[-1] + raw_clusters[0]
                raw_clusters.pop()

        # 2. Filter sector & size (reject walls > 0.78m and tiny noise < 2 rays)
        if sector == 'all':
            max_x_base = max_r
            max_abs_y = max_r
        elif sector == 'side':
            max_x_base = 0.85
            max_abs_y = 2.60
        else:
            max_x_base = -0.15
            max_abs_y = 2.20
        sector_clusters = []

        for cl in raw_clusters:
            n = len(cl)
            if n < self.min_leg_points:
                continue
            xs = [p[0] for p in cl]
            ys = [p[1] for p in cl]
            cx = sum(xs) / n
            cy = sum(ys) / n
            r_center = math.hypot(cx, cy)
            if r_center < self.min_detect_range or r_center > max_r:
                continue
            if cx > max_x_base or abs(cy) > max_abs_y:
                continue
            width = math.hypot(cl[-1][0] - cl[0][0], cl[-1][1] - cl[0][1])
            if width > self.max_single_body_width or width < self.min_leg_width:
                continue
            sector_clusters.append((cx, cy, width, n))

        # 3. Group nearby leg-sized clusters into TWO_LEG pairs
        leg_indices = [i for i, c in enumerate(sector_clusters) if self.min_leg_width <= c[2] <= self.max_leg_width]
        used = set()
        candidates = []

        for ii in range(len(leg_indices)):
            i = leg_indices[ii]
            if i in used:
                continue
            best_j = None
            best_d = 1e9
            for jj in range(ii + 1, len(leg_indices)):
                j = leg_indices[jj]
                if j in used:
                    continue
                d = math.hypot(sector_clusters[i][0] - sector_clusters[j][0],
                               sector_clusters[i][1] - sector_clusters[j][1])
                if self.min_leg_pair_dist <= d <= self.max_leg_pair_dist and d < best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                used.add(i)
                used.add(best_j)
                mx = 0.5 * (sector_clusters[i][0] + sector_clusters[best_j][0])
                my = 0.5 * (sector_clusters[i][1] + sector_clusters[best_j][1])
                rm = max(math.hypot(mx, my), 1e-3)
                # Shift centroid slightly away from sensor to leg center
                mx += (mx / rm) * self.leg_radius_offset
                my += (my / rm) * self.leg_radius_offset
                candidates.append({
                    'xb': mx, 'yb': my,
                    'range': math.hypot(mx, my),
                    'angle': math.atan2(my, mx),
                    'type': 'TWO_LEG',
                })

        # 4. Unpaired body-sized fallback clusters
        for i, (cx, cy, width, n) in enumerate(sector_clusters):
            if i in used:
                continue
            if self.min_single_body_width <= width <= self.max_single_body_width:
                rm = max(math.hypot(cx, cy), 1e-3)
                mx = cx + (cx / rm) * self.body_radius_offset
                my = cy + (cy / rm) * self.body_radius_offset
                candidates.append({
                    'xb': mx, 'yb': my,
                    'range': math.hypot(mx, my),
                    'angle': math.atan2(my, mx),
                    'type': 'SINGLE_BODY',
                })

        return candidates

    def _on_scan(self, msg: LaserScan):
        try:
            self._on_scan_impl(msg)
        except Exception:
            now = time.monotonic()
            if (now - getattr(self, '_last_err_log_mono', 0.0)) >= 2.0:
                self._last_err_log_mono = now
                self.get_logger().error(f'[SCAN-ERR] Ngoai le trong _on_scan (bo qua scan loi):\n{traceback.format_exc()}')

    def _on_scan_impl(self, msg: LaserScan):
        self._resolve_lidar_tf(msg.header.frame_id)
        now = time.monotonic()
        self._last_now = now
        dt = 0.11 if self.last_scan_mono is None else max(0.02, min(0.5, now - self.last_scan_mono))
        self.last_scan_mono = now

        # Separate active camera freshness (<= 2.0s) from weak-Wi-Fi lock retention (<= 6.0s):
        # Far down a corridor, raw OAK-D frames can dip to 0.7-1.5 Hz (2-4s gaps) while LiDAR
        # stays solid at 7.3 Hz -> bridge seamlessly with LiDAR instead of dropping to WAITING_LOCK!
        cam_age = 999.0 if self.cam_data is None else (now - self.cam_rx_mono)
        cam_fresh = (cam_age <= 2.0)
        cam_alive = (cam_age <= 6.0)
        last_cam_locked = (self.cam_data is not None) and bool(self.cam_data.get('locked', False))
        last_cam_occluded = (self.cam_data is not None) and bool(self.cam_data.get('occluded', False))
        cam_locked = cam_fresh and last_cam_locked
        cam_visible = cam_locked and bool(self.cam_data.get('visible', False))
        cam_occluded = cam_locked and last_cam_occluded
        cam_num_people = int(self.cam_data.get('num_people', 0)) if cam_fresh else 0
        cam_distractors = self.cam_data.get('distractors', []) if cam_fresh else []
        if not isinstance(cam_distractors, list):
            cam_distractors = []
        crowd_present = (cam_num_people >= 2) or (len(cam_distractors) > 0) or bool(
            self.cam_data.get('crowd_guard', False) if cam_fresh else False
        )

        # Ego-motion yaw delta since last /camera_reid/target arrival -> compensates stale camera bearing
        cam_dyaw = normalize_angle(self.robot_yaw - self.cam_rx_robot_yaw) if cam_fresh else 0.0

        # Always refresh rear-sector LiDAR leg clusters for bidirectional LiDAR -> Camera fusion
        rear_cands = self._extract_candidates(msg, sector='rear')
        for c in rear_cands:
            c['xo'], c['yo'] = self._base_to_odom(c['xb'], c['yb'])
        self._last_rear_cands = rear_cands

        # Keep distractor KFs predicted & pruned even if target KF is temporarily cleared (LOST/OCCLUDED)
        self._predict_and_prune_distractors(dt, now)

        # Estimate current distance from KF to detect close-range (< 1.25m) camera-blind zone
        est_dist = 99.0
        if self.kf.initialized:
            hx_b0, hy_b0 = self._odom_to_base(*self.kf.pos)
            est_dist = math.hypot(hx_b0, hy_b0)

        # Determine active fusion mode
        if cam_visible:
            self.mode = 'CAMERA_GUIDED'
            self.last_cam_visible_mono = now
        elif cam_occluded or ((not cam_fresh) and cam_alive and last_cam_locked and last_cam_occluded):
            # Stranger/passerby is blocking the rear camera (whether 1 person hiding the
            # follower OR >=2 people in frame, including brief Wi-Fi stall while occluded) ->
            # NEVER track the blocker's legs with LiDAR! Require camera re-confirmation!
            self.mode = 'OCCLUDED_COAST'
            self.last_occluded_mono = now
        elif (not cam_fresh) and cam_alive and last_cam_locked and self.kf.initialized:
            # Weak Wi-Fi camera lag (2.0..6.0s) while previously cleanly tracking ->
            # hold smoothly with 360-deg LiDAR instead of braking into IDLE_WAIT_LOCK!
            self.mode = 'LIDAR_CLOSE_FOLLOW' if est_dist < self.close_follow_dist else 'LIDAR_CORNER_BRIDGE'
        elif cam_locked and self.kf.initialized and est_dist < self.close_follow_dist and cam_num_people == 0:
            # Real follower walked SO close that YOLO has 0 boxes -> keep LiDAR close-follow
            self.mode = 'LIDAR_CLOSE_FOLLOW'
        elif cam_locked and self.kf.initialized and cam_num_people == 0:
            # Target exited camera's 69-deg FoV (0 people in frame, e.g. 90-deg turn) ->
            # seamlessly bridge with 360-deg LiDAR!
            self.mode = 'LIDAR_CORNER_BRIDGE'
        elif cam_locked and self.kf.initialized:
            # 1-2 frames with an unmatched person before occluded_streak hits 3 -> coast safely,
            # never update KF with an unverified person's legs!
            self.mode = 'OCCLUDED_COAST'
            self.last_occluded_mono = now
        elif (not cam_fresh) and self.allow_lidar_only:
            self.mode = 'LIDAR_ONLY'
        elif (cam_locked or ((not cam_fresh) and cam_alive and last_cam_locked)) and (not self.kf.initialized):
            # Target is locked and KF was cleared after timeout ->
            # never drop to WAITING_LOCK; if a stranger is in frame wait for re-confirm
            # AND keep updating distractor_kfs so LiDAR never forgets the blocker's legs!
            if cam_num_people > 0:
                self.mode = 'OCCLUDED_WAIT_RECONFIRM'
                self.last_occluded_mono = now
                self._reset_nearby_leg()
                if cam_distractors:
                    self._update_distractors_from_camera(cam_distractors, rear_cands, None, now, dyaw=cam_dyaw)
                self._update_distractors_from_lidar(rear_cands, now)
            else:
                self.mode = 'LOST'
                self._update_distractors_from_lidar(rear_cands, now)
                self._update_nearby_footstep(msg, now, active_search_allowed=True)
            self.smoothed_human_speed = 0.0
            self._publish_output(0.0, math.pi, 0.0, False, msg.header.stamp)
            return
        else:
            self.mode = 'WAITING_LOCK'
            self._reset_nearby_leg()
            self._publish_output(0.0, math.pi, 0.0, False, msg.header.stamp)
            return

        # Context-aware total blind-bridge timeout (prevents infinite LiDAR lock on strangers/objects
        # when crowded/post-occlusion [5.0s], while preserving clean solo 90-deg turns [10.0s]!)
        if self.mode in ('LIDAR_CORNER_BRIDGE', 'LIDAR_CLOSE_FOLLOW') and self.last_cam_visible_mono > 0.0:
            blind_dur = now - self.last_cam_visible_mono
            recently_crowded = bool(self.distractor_kfs) or crowd_present or ((now - self.last_occluded_mono) <= 6.0)
            max_blind = self.max_blind_bridge_crowd_sec if recently_crowded else self.max_blind_bridge_solo_sec
            if blind_dur > max_blind:
                self.kf.clear()
                self.mode = 'LOST'
                self._update_nearby_footstep(msg, now, active_search_allowed=True)
                self.smoothed_human_speed = 0.0
                self._publish_output(0.0, math.pi, 0.0, False, msg.header.stamp)
                return

        # Extract LiDAR candidates (use full 360-deg when bridging with tight KF gate so legs
        # stepping past the robot's side/front during a turn are never silently dropped!)
        if self.mode in ('LIDAR_CORNER_BRIDGE', 'LIDAR_CLOSE_FOLLOW') and self.kf.initialized:
            cands = self._extract_candidates(msg, sector='all')
            for c in cands:
                c['xo'], c['yo'] = self._base_to_odom(c['xb'], c['yb'])
        else:
            cands = rear_cands

        # Predict target KF forward: damp velocity strongly when coasting so KF never drifts away to 4.8m!
        if self.kf.initialized:
            since_meas = 99.0 if self.last_meas_mono is None else (now - self.last_meas_mono)
            if self.mode == 'OCCLUDED_COAST' or since_meas >= 0.25:
                damp = 0.55
            else:
                damp = 0.94
            self.kf.predict(dt, damp_vel=damp, max_vel=0.85)

        matched = None
        kf_was_reset = False

        # ---------------- Mode 1: CAMERA_GUIDED ----------------
        if self.mode == 'CAMERA_GUIDED':
            cam_bearing = normalize_angle(float(self.cam_data['bearing_base_rad']) - cam_dyaw)
            cam_dist = float(self.cam_data.get('coarse_dist_m', 0.0))

            # Tighten camera cone when another person is in frame to stop adjacent legs from entering cone
            eff_cone = min(self.cam_angle_gate_rad, self.crowd_cam_angle_gate_rad) if crowd_present else self.cam_angle_gate_rad

            # Keep ONLY LiDAR leg clusters inside the camera's target bearing cone
            in_cone = [
                c for c in cands
                if abs(normalize_angle(c['angle'] - cam_bearing)) <= eff_cone
            ]

            # Exclude clusters that clearly align better with a camera-detected stranger than with TARGET
            if in_cone and cam_distractors:
                clean_cone = []
                for c in in_cone:
                    ang_target = abs(normalize_angle(c['angle'] - cam_bearing))
                    claimed_by_stranger = False
                    for dr in cam_distractors:
                        try:
                            d_bear = normalize_angle(float(dr['bearing_base_rad']) - cam_dyaw)
                        except Exception:
                            continue
                        if abs(normalize_angle(d_bear - cam_bearing)) >= math.radians(7.0):
                            ang_dr = abs(normalize_angle(c['angle'] - d_bear))
                            if ang_dr + math.radians(1.5) < ang_target:
                                claimed_by_stranger = True
                                break
                    if not claimed_by_stranger:
                        clean_cone.append(c)
                in_cone = clean_cone

            if in_cone:
                if self.kf.initialized:
                    px, py = self.kf.pos
                    # First: prefer candidates within a physical continuity gate (<= 0.90m of KF prediction)
                    # This completely prevents 1-frame teleports to 4.5m background furniture!
                    near_cands = [c for c in in_cone if math.hypot(c['xo'] - px, c['yo'] - py) <= 0.90]
                    if near_cands:
                        # Escape static background-object trap ONLY when alone (NEVER jump to a closer
                        # foreground cluster when another person is present in the frame!)
                        override_done = False
                        if not crowd_present:
                            kf_r = math.hypot(*self._odom_to_base(px, py))
                            fg_pool = [c for c in in_cone if c['type'] == 'TWO_LEG']
                            if not fg_pool and cam_num_people <= 1:
                                fg_pool = in_cone
                            fg_best = min(fg_pool, key=lambda c: c['range']) if fg_pool else None
                            if fg_best is not None and (kf_r - fg_best['range']) >= 0.65:
                                cam_confirms = (cam_dist > 0.3) and (
                                    abs(fg_best['range'] - cam_dist) <= abs(kf_r - cam_dist) - 0.45
                                )
                                static_far_trap = (
                                    (cam_num_people <= 1)
                                    and (kf_r >= 2.2)
                                    and (self.smoothed_human_speed < 0.08)
                                    and (fg_best['type'] == 'TWO_LEG')
                                )
                                if cam_confirms or static_far_trap:
                                    self._fg_override_count += 1
                                    if self._fg_override_count >= 3:
                                        matched = fg_best
                                        self.kf.reset(fg_best['xo'], fg_best['yo'])
                                        kf_was_reset = True
                                        self._fg_override_count = 0
                                        self._relock_cand = None
                                        self._relock_count = 0
                                        override_done = True
                                        self.get_logger().info(
                                            f'[FG-OVERRIDE] Thoat bay vat nen {kf_r:.2f}m -> '
                                            f'{fg_best["type"]} o {fg_best["range"]:.2f}m (cam={cam_dist:.2f}m)'
                                        )
                                else:
                                    self._fg_override_count = 0
                            else:
                                self._fg_override_count = 0
                        else:
                            self._fg_override_count = 0

                        if not override_done:
                            matched = min(
                                near_cands,
                                key=lambda c: math.hypot(c['xo'] - px, c['yo'] - py)
                                              + 0.8 * abs(normalize_angle(c['angle'] - cam_bearing))
                                              - (0.15 if c['type'] == 'TWO_LEG' else 0.0)
                            )
                            self._relock_cand = None
                            self._relock_count = 0
                    else:
                        # No near candidate: only re-lock onto a new position if the closest foreground
                        # cluster in the camera cone persists for >= 3 consecutive scans AND old track
                        # has been missing >= 0.7s!
                        # Distractor Guard: refuse resetting onto a known LiDAR distractor's feet unless
                        # camera appearance similarity is overwhelmingly high (>= 0.78 for 5 scans)!
                        age_old = 99.0 if self.last_meas_mono is None else (now - self.last_meas_mono)
                        fg = min(in_cone, key=lambda c: c['range'] - (0.25 if c['type'] == 'TWO_LEG' else 0.0))
                        cam_sim_val = float(self.cam_data.get('appearance_sim', 0.0))
                        on_distractor = self._is_on_active_distractor(fg['xo'], fg['yo'], now)
                        distractor_ok = (not on_distractor) or (cam_sim_val >= 0.78)
                        req_relock = 5 if on_distractor else 3
                        # Cross-check against camera coarse distance so background furniture at 3.5m is never re-locked
                        cam_dist_ok = (cam_dist <= 0.3) or (abs(fg['range'] - cam_dist) <= 1.35)
                        if age_old >= 0.7 and fg['range'] <= 3.6 and cam_dist_ok and distractor_ok:
                            if self._relock_cand is not None and math.hypot(fg['xo'] - self._relock_cand[0], fg['yo'] - self._relock_cand[1]) <= 0.45:
                                self._relock_count += 1
                            else:
                                self._relock_cand = (fg['xo'], fg['yo'])
                                self._relock_count = 1
                            if self._relock_count >= req_relock:
                                matched = fg
                                self.kf.reset(fg['xo'], fg['yo'])
                                kf_was_reset = True
                                self._relock_cand = None
                                self._relock_count = 0
                        else:
                            self._relock_count = 0
                else:
                    # Initial lock-on: prefer closest foreground human cluster (<= 3.5m) inside camera cone,
                    # rejecting legs that sit directly on a recently-occluding LiDAR distractor track!
                    cam_sim_val = float(self.cam_data.get('appearance_sim', 0.0))
                    init_cone = [c for c in in_cone if c['range'] <= 3.5] or in_cone
                    recently_occ = (now - self.last_occluded_mono) <= 6.0
                    if recently_occ and cam_sim_val < 0.74 and self.distractor_kfs:
                        init_cone = [
                            c for c in init_cone
                            if not self._is_on_active_distractor(c['xo'], c['yo'], now)
                        ]
                    if init_cone:
                        matched = min(
                            init_cone,
                            key=lambda c: 0.7 * c['range']
                                          + (0.3 * abs(c['range'] - cam_dist) if cam_dist > 0.3 else 0.0)
                                          + 1.5 * abs(normalize_angle(c['angle'] - cam_bearing))
                                          - (0.25 if c['type'] == 'TWO_LEG' else 0.0)
                        )

            # Update lightweight distractor KFs from remaining LiDAR legs matching camera distractors
            if cam_distractors:
                self._update_distractors_from_camera(cam_distractors, cands, matched, now, dyaw=cam_dyaw)

        # ---------------- Mode 2: OCCLUDED_COAST ----------------
        elif self.mode == 'OCCLUDED_COAST':
            # Do NOT update TARGET KF with crossing passerby legs! Coast cleanly up to occluded_coast_sec,
            # while still tracking the blocking stranger's legs into distractor_kfs!
            matched = None
            if cam_distractors:
                self._update_distractors_from_camera(cam_distractors, cands, None, now, dyaw=cam_dyaw)
            self._update_distractors_from_lidar(cands, now)

        # ---------------- Mode 3: LIDAR_CORNER_BRIDGE / LIDAR_CLOSE_FOLLOW ----------------
        elif self.mode in ('LIDAR_CORNER_BRIDGE', 'LIDAR_CLOSE_FOLLOW'):
            if self.kf.initialized and cands:
                base_gate = 0.70 if self.mode == 'LIDAR_CLOSE_FOLLOW' else self.kf_assoc_gate
                if self.distractor_kfs:
                    matched = self._assign_target_and_distractors(cands, base_gate, now)
                else:
                    px, py = self.kf.pos
                    best_cost = 1e9
                    for c in cands:
                        d_pred = math.hypot(c['xo'] - px, c['yo'] - py)
                        if d_pred <= base_gate:
                            cost = d_pred - (0.12 if c['type'] == 'TWO_LEG' else 0.0)
                            if cost < best_cost:
                                best_cost = cost
                                matched = c

        # ---------------- Mode 4: LIDAR_ONLY (optional fallback) ----------------
        elif self.mode == 'LIDAR_ONLY':
            if self.kf.initialized and cands:
                px, py = self.kf.pos
                best_cost = 1e9
                for c in cands:
                    d_pred = math.hypot(c['xo'] - px, c['yo'] - py)
                    if d_pred <= self.kf_assoc_gate:
                        cost = d_pred - (0.15 if c['type'] == 'TWO_LEG' else 0.0)
                        if cost < best_cost:
                            best_cost = cost
                            matched = c
            elif not self.kf.initialized and cands:
                # Init on closest centered rear candidate within 3.2m
                init_cands = [c for c in cands if c['range'] <= 3.2 and abs(c['yb']) <= 1.1]
                if init_cands:
                    matched = min(init_cands, key=lambda c: c['range'] - (0.3 if c['type'] == 'TWO_LEG' else 0.0))

        # Update KF if we have a valid measurement (skip redundant update if just reset!)
        if matched is not None:
            if not self.kf.initialized:
                self.kf.reset(matched['xo'], matched['yo'])
            elif not kf_was_reset:
                self.kf.update(matched['xo'], matched['yo'])
            self.last_meas_mono = now
            self.last_match_type = matched['type']
            self.last_known_human_odom = self.kf.pos
            self.last_known_human_mono = now
        else:
            self.last_match_type = 'COAST'

        # Check visibility / timeout
        if not self.kf.initialized or self.last_meas_mono is None:
            if self.mode == 'OCCLUDED_COAST':
                self.mode = 'OCCLUDED_WAIT_RECONFIRM'
            self._update_nearby_footstep(
                msg, now,
                active_search_allowed=(self.mode not in ('OCCLUDED_WAIT_RECONFIRM', 'OCCLUDED_COAST', 'WAITING_LOCK', 'CAMERA_GUIDED')),
            )
            self.smoothed_human_speed = 0.0
            self._publish_output(0.0, math.pi, 0.0, False, msg.header.stamp)
            return

        age = now - self.last_meas_mono
        max_age = self.occluded_coast_sec if self.mode == 'OCCLUDED_COAST' else self.corner_timeout_sec
        if age > max_age:
            if self.mode == 'OCCLUDED_COAST':
                # Passerby stayed blocking -> clear stale KF & require fresh Camera Re-ID confirmation!
                self.kf.clear()
                self.mode = 'OCCLUDED_WAIT_RECONFIRM'
            elif self.mode != 'CAMERA_GUIDED':
                # Clear stale KF so camera re-acquisition re-locks immediately on scan #1,
                # while last_known_human_odom stays preserved for nearby-footstep search!
                self.kf.clear()
                self.mode = 'LOST'
            self._update_nearby_footstep(
                msg, now,
                active_search_allowed=(self.mode not in ('OCCLUDED_WAIT_RECONFIRM', 'OCCLUDED_COAST', 'WAITING_LOCK', 'CAMERA_GUIDED')),
            )
            self.smoothed_human_speed = 0.0
            self._publish_output(0.0, math.pi, 0.0, False, msg.header.stamp)
            return

        # Active track -> compute relative distance, angle, and smooth human walking speed in odom frame
        self._reset_nearby_leg()

        hx_o, hy_o = self.kf.pos
        hvx_o, hvy_o = self.kf.vel
        hx_b, hy_b = self._odom_to_base(hx_o, hy_o)

        dist = math.hypot(hx_b, hy_b)
        rel_angle = math.atan2(hy_b, hx_b)

        raw_speed = math.hypot(hvx_o, hvy_o)
        if raw_speed < 0.05:
            raw_speed = 0.0
        raw_speed = min(raw_speed, 0.95)
        # Responsive yet smooth low-pass filter so adaptive speed follows human pace changes quickly
        self.smoothed_human_speed = 0.60 * self.smoothed_human_speed + 0.40 * raw_speed

        # Clean visibility contract:
        #   - OCCLUDED_COAST immediately reports visible=False (stops supervisor from resuming/aligning!)
        #   - Non-occluded COAST reports visible=True for at most max_coast_visible_sec (1.0s),
        #     while keeping the KF alive up to corner_timeout_sec (3.0s) for smooth re-attachment!
        pub_visible = True
        if self.mode == 'OCCLUDED_COAST':
            pub_visible = False
        elif self.last_match_type == 'COAST' and age > self.max_coast_visible_sec:
            pub_visible = False

        self._publish_output(dist, rel_angle, self.smoothed_human_speed, pub_visible, msg.header.stamp, meas_age_s=age)
        self._publish_marker(hx_o, hy_o, hvx_o, hvy_o, msg.header.stamp)

        if now - self._last_log_mono >= 1.0:
            self._last_log_mono = now
            cam_sim = self.cam_data.get('appearance_sim', 0.0) if cam_fresh else 0.0
            self.get_logger().info(
                f'[{self.mode:19s}] d={dist:.2f}m | v_h={self.smoothed_human_speed:.2f}m/s | '
                f'v_r={self.robot_vx:.2f}m/s | match={self.last_match_type} | sim={cam_sim:.2f}'
            )

    def _publish_output(self, dist: float, rel_angle: float, human_v: float, visible: bool, stamp, meas_age_s: float = 0.0):
        arr = Float32MultiArray()
        arr.data = [
            float(dist),
            float(rel_angle),
            float(human_v),
            float(self.robot_vx),
            1.0 if visible else 0.0,
        ]
        self.pub_rel.publish(arr)

        now_ref = getattr(self, '_last_now', 0.0) or time.monotonic()

        # Project LiDAR TARGET prior (active KF or recent last_known_human_odom <= 6s) into CURRENT base_link
        has_target_prior = False
        target_kf_active = False
        target_bearing_rad = math.pi
        target_dist_m = 0.0
        target_prior_age_s = 99.0
        if self.kf.initialized and self.last_meas_mono is not None:
            t_age = max(0.0, now_ref - self.last_meas_mono)
            if t_age <= 4.5:
                tx_b, ty_b = self._odom_to_base(*self.kf.pos)
                has_target_prior = True
                target_kf_active = (t_age <= 2.5)
                target_bearing_rad = math.atan2(ty_b, tx_b)
                target_dist_m = math.hypot(tx_b, ty_b)
                target_prior_age_s = t_age
        elif self.last_known_human_odom is not None:
            t_age = max(0.0, now_ref - self.last_known_human_mono)
            if t_age <= 6.0:
                tx_b, ty_b = self._odom_to_base(*self.last_known_human_odom)
                has_target_prior = True
                target_kf_active = False
                target_bearing_rad = math.atan2(ty_b, tx_b)
                target_dist_m = math.hypot(tx_b, ty_b)
                target_prior_age_s = t_age

        # Project active LiDAR DISTRACTOR tracks into CURRENT base_link for Camera Re-ID rejection
        distractor_tracks = []
        for dk in self.distractor_kfs:
            d_age = max(0.0, now_ref - dk['last_meas_mono'])
            if d_age <= self.distractor_timeout_sec:
                dx_b, dy_b = self._odom_to_base(*dk['kf'].pos)
                distractor_tracks.append({
                    'bearing_rad': round(math.atan2(dy_b, dx_b), 4),
                    'dist_m': round(math.hypot(dx_b, dy_b), 3),
                    'age_s': round(d_age, 2),
                })

        # Compact list of closest rear-sector LiDAR leg clusters (<= 6) for Camera distance/leg fusion
        rear_leg_clusters = []
        for c in sorted(getattr(self, '_last_rear_cands', []), key=lambda x: x['range'])[:6]:
            rear_leg_clusters.append({
                'bearing_rad': round(float(c['angle']), 4),
                'dist_m': round(float(c['range']), 3),
                'type': c['type'],
            })

        st = {
            'mode': self.mode,
            'visible': visible,
            'dist_m': round(dist, 3),
            'rel_angle_deg': round(math.degrees(rel_angle), 1),
            'human_v_mps': round(human_v, 3),
            'robot_v_mps': round(self.robot_vx, 3),
            'match_type': self.last_match_type,
            'meas_age_s': round(meas_age_s, 3),
            'active_distractors': len(self.distractor_kfs),
            'nearby_leg_found': bool(self.nearby_leg_found),
            'nearby_leg_dist_m': round(self.nearby_leg_dist, 3) if self.nearby_leg_found else 0.0,
            'nearby_leg_angle_rad': round(self.nearby_leg_angle, 4) if self.nearby_leg_found else round(math.pi, 4),
            'nearby_leg_type': self.nearby_leg_type if self.nearby_leg_found else 'NONE',
            'lock_seq': int(self.last_lock_seq),
            'has_target_prior': has_target_prior,
            'target_kf_active': target_kf_active,
            'target_bearing_rad': round(target_bearing_rad, 4),
            'target_dist_m': round(target_dist_m, 3),
            'target_prior_age_s': round(target_prior_age_s, 2),
            'distractor_tracks': distractor_tracks,
            'rear_leg_clusters': rear_leg_clusters,
        }
        smsg = String()
        smsg.data = json.dumps(st)
        self.pub_status.publish(smsg)

    def _publish_marker(self, hx: float, hy: float, hvx: float, hvy: float, stamp):
        m = Marker()
        m.header.frame_id = 'odom'
        m.header.stamp = stamp
        m.ns = 'fused_human'
        m.id = 0
        m.type = Marker.ARROW
        m.action = Marker.ADD

        p0 = Point(x=hx, y=hy, z=0.25)
        speed = math.hypot(hvx, hvy)
        scale_v = 0.8 if speed > 0.08 else 0.0
        p1 = Point(x=hx + hvx * scale_v, y=hy + hvy * scale_v, z=0.25)
        if speed <= 0.08:
            p1 = Point(x=hx + 0.25 * math.cos(self.robot_yaw), y=hy + 0.25 * math.sin(self.robot_yaw), z=0.25)
        m.points = [p0, p1]
        m.scale.x = 0.12
        m.scale.y = 0.22
        m.scale.z = 0.20

        # Color by fusion mode: Green=CAMERA_GUIDED, Magenta=CLOSE_FOLLOW, Yellow=CORNER_BRIDGE, Orange=OCCLUDED
        if self.mode == 'CAMERA_GUIDED':
            m.color.r, m.color.g, m.color.b = 0.1, 0.95, 0.2
        elif self.mode == 'LIDAR_CLOSE_FOLLOW':
            m.color.r, m.color.g, m.color.b = 0.95, 0.2, 0.95
        elif self.mode == 'LIDAR_CORNER_BRIDGE':
            m.color.r, m.color.g, m.color.b = 1.0, 0.85, 0.0
        elif self.mode == 'OCCLUDED_COAST':
            m.color.r, m.color.g, m.color.b = 1.0, 0.45, 0.0
        else:
            m.color.r, m.color.g, m.color.b = 0.1, 0.8, 1.0
        m.color.a = 0.95
        self.pub_marker.publish(m)

        # Also visualize tracked distractors (orange cylinders) in RViz2
        for slot in range(self.max_distractor_tracks):
            dm = Marker()
            dm.header.frame_id = 'odom'
            dm.header.stamp = stamp
            dm.ns = 'fused_distractors'
            dm.id = slot
            if slot < len(self.distractor_kfs):
                dx, dy = self.distractor_kfs[slot]['kf'].pos
                dm.type = Marker.CYLINDER
                dm.action = Marker.ADD
                dm.pose.position.x = dx
                dm.pose.position.y = dy
                dm.pose.position.z = 0.45
                dm.pose.orientation.w = 1.0
                dm.scale.x = 0.34
                dm.scale.y = 0.34
                dm.scale.z = 0.90
                dm.color.r, dm.color.g, dm.color.b, dm.color.a = 1.0, 0.35, 0.05, 0.70
            else:
                dm.action = Marker.DELETE
            self.pub_marker.publish(dm)


def main():
    parser = argparse.ArgumentParser(description='Block 2B: Camera-Guided 360-deg LiDAR Human Tracker.')
    parser.add_argument('--cam-angle-gate-deg', type=float, default=18.0,
                        help='Half-width of camera angular cone for LiDAR leg gating when alone (default: 18 deg)')
    parser.add_argument('--crowd-cam-angle-gate-deg', type=float, default=12.0,
                        help='Tighter camera cone half-width when >=2 people are present (default: 12 deg)')
    parser.add_argument('--distractor-timeout-sec', type=float, default=3.5,
                        help='Max seconds to maintain a LiDAR distractor KF without measurement (default: 3.5)')
    parser.add_argument('--assoc-gate', type=float, default=0.75,
                        help='Nearest-neighbor gate radius (m) during corner bridging / lidar-only')
    parser.add_argument('--max-range', type=float, default=3.8,
                        help='Max LiDAR tracking distance (m) to reject far background furniture')
    parser.add_argument('--close-follow-dist', type=float, default=1.25,
                        help='Distance (m) below which LiDAR seamlessly keeps tracking even if camera is too close')
    parser.add_argument('--occluded-coast-sec', type=float, default=1.2,
                        help='Max seconds to coast during passerby occlusion before requiring re-confirmation (default: 1.2)')
    parser.add_argument('--corner-timeout-sec', type=float, default=3.0,
                        help='Max seconds to bridge tracking with 360-deg LiDAR when out of camera FoV')
    parser.add_argument('--nearby-leg-dist', type=float, default=2.5,
                        help='Max LiDAR radius (m) to report nearby footsteps for camera search when lost (default: 2.5)')
    parser.add_argument('--allow-lidar-only', action='store_true',
                        help='Allow pure LiDAR tracking when Block 2A camera_person_reid is not running')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = FusedHumanTracker(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        tb = traceback.format_exc()
        try:
            node.get_logger().fatal(f'[FATAL] fused_human_tracker bi thoat dot ngot:\n{tb}')
        except Exception:
            pass
        print(f'[FATAL] fused_human_tracker bi thoat dot ngot:\n{tb}', file=sys.stderr, flush=True)
        raise
    finally:
        try:
            if getattr(node, 'tf_listener', None) is not None:
                node.tf_listener.unregister()
                node.tf_listener.unregister = lambda: None
                node.tf_listener = None
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
