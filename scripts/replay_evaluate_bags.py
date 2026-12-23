#!/usr/bin/env python3
"""
Offline Deterministic Rosbag Replay & Evaluation Harness for Block 2B + Block 3.

Reads ROS 2 SQLite bags (.db3) directly, injects bag timestamps into time.monotonic(),
feeds recorded /odom, /scan, /camera_reid/target, /goto_zone, /zone_navigator/event into
the current FusedHumanTracker and AdaptiveSpeedSupervisor, and compares BEFORE (recorded)
vs AFTER (current code) metrics side-by-side without requiring the physical robot.
"""

import argparse
import glob
import json
import math
import os
import sqlite3
import sys
import time

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import String, Float32MultiArray

SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import fused_human_tracker as fht
import adaptive_speed_supervisor as ass
from adaptive_controllers import create_controller


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class _DummyLogger:
    def info(self, *a, **k):
        pass

    def warn(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass


class _DummyClock:
    def __init__(self, clock_fn):
        self._fn = clock_fn

    def now(self):
        t = self._fn()
        sec = int(t)
        nsec = int((t - sec) * 1e9)

        class _T:
            def to_msg(self_inner):
                from builtin_interfaces.msg import Time as RosTime
                return RosTime(sec=sec, nanosec=nsec)

        return _T()


class _CapturePub:
    def __init__(self, callback=None):
        self.msgs = []
        self._cb = callback

    def publish(self, msg):
        self.msgs.append(msg)
        if self._cb is not None:
            self._cb(msg)


def _build_tracker(clock_fn, on_rel, on_status):
    trk = object.__new__(fht.FusedHumanTracker)
    trk.cluster_jump_dist = 0.20
    trk.min_leg_points = 2
    trk.min_leg_width = 0.03
    trk.max_leg_width = 0.42
    trk.min_leg_pair_dist = 0.08
    trk.max_leg_pair_dist = 0.65
    trk.min_single_body_width = 0.12
    trk.max_single_body_width = 0.78
    trk.leg_radius_offset = 0.065
    trk.body_radius_offset = 0.12
    trk.min_detect_range = 0.22
    trk.max_detect_range = 3.8
    trk.close_follow_dist = 1.25
    trk.cam_angle_gate_rad = math.radians(18.0)
    trk.crowd_cam_angle_gate_rad = math.radians(12.0)
    trk.kf_assoc_gate = 0.75
    trk.occluded_coast_sec = 1.2
    trk.corner_timeout_sec = 3.0
    trk.nearby_leg_max_dist = 2.5
    trk.allow_lidar_only = False
    trk.distractor_timeout_sec = 3.5
    trk.max_distractor_tracks = 3
    trk.robot_x = 0.0
    trk.robot_y = 0.0
    trk.robot_yaw = 0.0
    trk.robot_vx = 0.0
    trk.has_odom = False
    # TurtleBot 4 Standard URDF static TF (rplidar_link -> base_link)
    trk.lidar_tx = -0.04
    trk.lidar_ty = 0.0
    trk.lidar_tyaw = math.pi / 2.0
    trk.tf_resolved = True
    trk.cam_data = None
    trk.cam_rx_mono = 0.0
    trk.cam_rx_robot_yaw = 0.0
    trk.last_cam_visible_mono = 0.0
    trk.last_occluded_mono = 0.0
    trk.last_lock_seq = 0
    trk.max_coast_visible_sec = 1.0
    trk.max_blind_bridge_crowd_sec = 5.0
    trk.max_blind_bridge_solo_sec = 10.0
    trk.kf = fht.ConstantVelocityKalmanFilter2D(process_noise_accel=1.4, meas_noise_std=0.045)
    trk.distractor_kfs = []
    trk._next_distractor_id = 1
    trk.last_scan_mono = None
    trk.last_meas_mono = None
    trk.smoothed_human_speed = 0.0
    trk.mode = 'WAITING'
    trk.last_match_type = 'NONE'
    trk._last_log_mono = 1e18
    trk._relock_cand = None
    trk._relock_count = 0
    trk._fg_override_count = 0
    trk.last_known_human_odom = None
    trk.last_known_human_mono = 0.0
    trk._nearby_leg_streak = 0
    trk._last_nearby_leg = None
    trk._last_nearby_leg_mono = 0.0
    trk.nearby_leg_found = False
    trk.nearby_leg_dist = 0.0
    trk.nearby_leg_angle = math.pi
    trk.nearby_leg_type = 'NONE'
    trk._last_rear_cands = []
    trk._last_now = 0.0
    trk.pub_rel = _CapturePub(on_rel)
    trk.pub_status = _CapturePub(on_status)
    trk.pub_marker = _CapturePub()
    trk.get_logger = lambda: _DummyLogger()
    return trk


def _build_supervisor(clock_fn, on_status, controller_type='ffp'):
    sup = object.__new__(ass.AdaptiveSpeedSupervisor)
    sup.controller_type = controller_type
    sup.target_dist = 1.5
    sup.close_pull_dist = 1.15
    sup.lost_dist = 3.2
    sup.resume_dist = 2.4
    sup.max_speed = 0.29
    sup.max_accel = 0.55
    sup.max_decel = 0.70
    sup.kp_dist = 0.28
    sup.occluded_cap = 0.14
    sup.front_stop_dist = 0.32
    sup.enable_camera_align = True
    sup.align_start_deg = 22.0
    sup.align_stop_deg = 10.0
    sup.align_max_yaw = 0.40
    sup.enable_lost_search = True
    sup.search_yaw_speed = 0.35
    sup.search_max_sec = 9.0
    sup.search_nearby_dist = 2.5
    sup.enable_audio_alert = False
    sup.far_alert_dist = 2.2
    sup.far_alert_sec = 3.0
    sup.alert_repeat_sec = 3.0
    sup.free_when_unlocked = False
    sup.rate_hz = 10.0
    sup.controller = create_controller(
        controller_type, target_dist=1.5, lost_dist=3.2, max_speed=0.29,
        min_speed=0.0, max_accel=0.55, max_decel=0.70,
        **({'kp_dist': 0.28} if controller_type == 'ffp' else {}),
    )
    sup.dist = 0.0
    sup.rel_angle = math.pi
    sup.human_v = 0.0
    sup.robot_v = 0.0
    sup.robot_wz = 0.0
    sup.has_odom = False
    sup.is_visible = False
    sup.last_human_rx_mono = 0.0
    sup.tracker_mode = 'WAITING_LOCK'
    sup.match_type = 'NONE'
    sup.active_distractors = 0
    sup.nearby_leg_found = False
    sup.nearby_leg_dist = 0.0
    sup.nearby_leg_angle = math.pi
    sup.nearby_leg_type = 'NONE'
    sup.last_tracker_status_mono = 0.0
    sup.front_obs_dist = 10.0
    sup.min_surround_dist = 10.0
    sup.lidar_tyaw = math.pi / 2.0
    sup.tf_resolved = True
    sup.fsm_state = 'IDLE_WAIT_LOCK'
    sup.waiting_for_resume = False
    sup.require_cam_resume = False
    sup.goal_active = True
    sup.lost_since_mono = None
    sup.aligning_camera = False
    sup.last_align_done_mono = 0.0
    sup.align_cooldown_sec = 2.5
    sup.last_known_rear_err = 0.0
    sup.search_start_mono = None
    sup.search_aimed_since_mono = None
    sup.search_exhausted = False
    sup.search_exhausted_angle = None
    sup.search_exhausted_mono = 0.0
    sup.audio_armed = True
    sup.far_wait_since_mono = None
    sup.far_wait_ref_dist = None
    sup.last_alert_mono = 0.0
    sup.alert_active = False
    sup.alert_count = 0
    sup.last_cmd_v = 0.0
    sup.last_step_mono = clock_fn()
    sup.start_mono = clock_fn()
    sup._last_log_mono = 1e18
    sup.csv_file = None
    sup.csv_writer = None
    sup.pub_speed_limit = _CapturePub()
    sup.pub_cmd_vel = _CapturePub()
    sup.pub_hold_nav = _CapturePub()
    sup.pub_status = _CapturePub(on_status)
    sup.pub_audio = None
    sup.get_logger = lambda: _DummyLogger()
    sup.get_clock = lambda: _DummyClock(clock_fn)
    return sup


def evaluate_bag(bag_dir: str):
    dbs = sorted(glob.glob(os.path.join(bag_dir, '*.db3')))
    if not dbs:
        return None
    con = sqlite3.connect(dbs[0])
    cur = con.cursor()
    topics = {tid: (name, typ) for tid, name, typ in cur.execute("SELECT id, name, type FROM topics")}
    wanted = {'/scan', '/odom', '/camera_reid/target', '/fused_tracker/status', '/adaptive_guiding/status', '/goto_zone'}
    tid_map = {tid: (name, get_message(typ)) for tid, (name, typ) in topics.items() if name in wanted}
    if not any(name == '/scan' for name, _ in tid_map.values()):
        return None
    if not any(name == '/camera_reid/target' for name, _ in tid_map.values()):
        return None

    placeholders = ','.join('?' for _ in tid_map)
    rows = cur.execute(
        f"SELECT timestamp, topic_id, data FROM messages WHERE topic_id IN ({placeholders}) ORDER BY timestamp",
        tuple(tid_map.keys()),
    ).fetchall()
    con.close()
    if not rows:
        return None

    t0 = rows[0][0] / 1e9
    sim_now = [t0]
    orig_mono = time.monotonic
    fht.time.monotonic = lambda: sim_now[0]
    ass.time.monotonic = lambda: sim_now[0]

    # Collect BEFORE (recorded) and AFTER (replayed) telemetry
    rec_trk, rec_fsm = [], []
    new_trk, new_fsm = [], []
    last_cam = [None, 0.0]

    def on_new_rel(msg):
        sup._on_human_state(msg)

    def on_new_trk_status(msg):
        d = json.loads(msg.data)
        new_trk.append((sim_now[0], d, last_cam[0], sim_now[0] - last_cam[1]))
        sup._on_tracker_status(msg)

    def on_new_fsm_status(msg):
        new_fsm.append((sim_now[0], json.loads(msg.data)))

    trk = _build_tracker(lambda: sim_now[0], on_new_rel, on_new_trk_status)
    sup = _build_supervisor(lambda: sim_now[0], on_new_fsm_status, controller_type='ffp')

    next_fsm_t = t0 + 0.1
    try:
        for ts_ns, tid, blob in rows:
            t = ts_ns / 1e9
            while next_fsm_t <= t:
                sim_now[0] = next_fsm_t
                sup._control_step()
                next_fsm_t += 0.1
            sim_now[0] = t
            name, cls = tid_map[tid]
            msg = deserialize_message(blob, cls)
            if name == '/odom':
                trk._on_odom(msg)
                sup._on_odom(msg)
            elif name == '/camera_reid/target':
                try:
                    last_cam[0] = json.loads(msg.data)
                    last_cam[1] = t
                except Exception:
                    pass
                trk._on_camera_target(msg)
            elif name == '/scan':
                trk._on_scan(msg)
                sup._on_scan(msg)
            elif name == '/goto_zone':
                sup._on_goto_zone(msg)
            elif name == '/fused_tracker/status':
                rec_trk.append((t, json.loads(msg.data), last_cam[0], t - last_cam[1]))
            elif name == '/adaptive_guiding/status':
                rec_fsm.append((t, json.loads(msg.data)))
    finally:
        fht.time.monotonic = orig_mono
        ass.time.monotonic = orig_mono

    def summarize(trk_list, fsm_list):
        cwm_s = 0.0
        diffs = []
        two_leg = 0
        non_idle = 0
        for i, (t, d, cam, cam_age) in enumerate(trk_list):
            dt = (t - trk_list[i - 1][0]) if i > 0 else 0.13
            dt = min(dt, 0.5)
            if d.get('mode') != 'WAITING_LOCK':
                non_idle += 1
            if d.get('match_type') == 'TWO_LEG':
                two_leg += 1
            if d.get('match_type') == 'COAST' and d.get('visible') and abs(float(d.get('robot_v_mps', 0.0))) > 0.05:
                cwm_s += dt
            if d.get('visible') and cam and cam.get('visible') and cam_age <= 0.8:
                ang_trk = float(d.get('rel_angle_deg', 180.0))
                ang_cam = math.degrees(float(cam.get('bearing_base_rad', math.pi)))
                diffs.append(abs(wrap_deg(ang_trk - ang_cam)))
        diff_gt25 = 100.0 * sum(1 for x in diffs if x > 25.0) / len(diffs) if diffs else 0.0
        bad_guid = sum(
            1 for _t, s in fsm_list
            if s.get('fsm_state') in ('GUIDING', 'CLOSE_PULL_AWAY')
            and (not s.get('is_visible') or float(s.get('dist_m', 0.0)) <= 0.05)
        )
        cpa_coast = 0
        return {
            'cwm_s': cwm_s,
            'diff_gt25': diff_gt25,
            'two_leg_pct': 100.0 * two_leg / max(non_idle, 1),
            'bad_guid': bad_guid,
            'n_trk': len(trk_list),
        }

    return {
        'bag': os.path.basename(bag_dir),
        'before': summarize(rec_trk, rec_fsm),
        'after': summarize(new_trk, new_fsm),
    }


def main():
    parser = argparse.ArgumentParser(description='Offline replay benchmark for TurtleBot 4 tracker + FSM.')
    parser.add_argument('bags', nargs='*', help='Bag directories (default: key Dec-18 bags)')
    args = parser.parse_args()

    bags_root = '/home/soohee/Turtlebot4/robot_navigation/bags'
    bag_dirs = args.bags or [
        os.path.join(bags_root, b) for b in [
            'test_hri_ffp_v1_20261218_172915',
            'test_hri_ff-p_2chan_20261218_160956',
            'test_hri_fuzy_v1_172_20261218_155913',
            'test_hri_ffp_v2_172_20261218_153022',
            'test_hri_ffp_v1_172_20261218_152242',
            'test_hri_mpc_v3_20261218_144431',
        ] if os.path.isdir(os.path.join(bags_root, b))
    ]

    print(f"{'Bag':36s} | {'CWM(s) B->A':14s} | {'Diff>25% B->A':15s} | {'2LEG% B->A':14s} | {'BadGuid B->A':12s}")
    print('-' * 105)
    for bd in bag_dirs:
        res = evaluate_bag(bd)
        if not res:
            continue
        b, a = res['before'], res['after']
        print(
            f"{res['bag']:36s} | {b['cwm_s']:5.1f} -> {a['cwm_s']:5.1f} | "
            f"{b['diff_gt25']:5.1f}% -> {a['diff_gt25']:5.1f}% | "
            f"{b['two_leg_pct']:5.1f} -> {a['two_leg_pct']:5.1f} | "
            f"{b['bad_guid']:4d} -> {a['bad_guid']:4d}"
        )


if __name__ == '__main__':
    main()
