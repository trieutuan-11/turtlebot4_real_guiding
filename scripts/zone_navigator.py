#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Interactive Named-Zone Navigator for TurtleBot 4 (Nav2).

- Loads named zones from robot_navigation/config/lab_zones.yaml.
- Publishes RViz2 MarkerArray on /lab_zones/markers so zone names appear on the map.
- Sends goals to Nav2 (/navigate_to_pose) when selecting a zone via:
    1) Interactive terminal menu (enter zone number or name)
    2) ROS 2 topic /goto_zone (std_msgs/msg/String)
- Supports saving the robot's current live pose (map -> base_link) as a new zone
  and renaming zones directly into lab_zones.yaml.
"""

import argparse
import math
import os
import sys
import threading
import yaml

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time

from builtin_interfaces.msg import Duration as RosDuration
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

try:
    from irobot_create_msgs.msg import AudioNote, AudioNoteVector
    HAS_CREATE_AUDIO = True
except ImportError:
    HAS_CREATE_AUDIO = False


REPO_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DEFAULT_ZONES_FILE = os.path.join(REPO_DIR, 'config', 'lab_zones.yaml')


def yaw_to_quaternion(yaw: float):
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


def quaternion_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class ZoneNavigator(Node):
    def __init__(self, zones_file: str):
        super().__init__('zone_navigator')
        self.zones_file = zones_file
        self.frame_id = 'map'
        self.zones = {}
        self.raw_data = {}
        self._lock = threading.Lock()
        self._goal_handle = None
        self._active_zone = None
        self._last_fb_print = 0.0

        self.load_zones()

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.marker_pub = self.create_publisher(MarkerArray, '/lab_zones/markers', 10)
        self.event_pub = self.create_publisher(String, '/zone_navigator/event', 10)
        self.audio_pub = self.create_publisher(AudioNoteVector, '/cmd_audio', 10) if HAS_CREATE_AUDIO else None
        self.cmd_sub = self.create_subscription(String, '/goto_zone', self._on_topic_cmd, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.marker_timer = self.create_timer(2.0, self.publish_markers)

    def load_zones(self):
        with self._lock:
            with open(self.zones_file, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
            self.raw_data = data
            self.frame_id = data.get('frame_id', 'map')
            self.zones = data.get('zones', {})

    def save_zones(self):
        with self._lock:
            self.raw_data['frame_id'] = self.frame_id
            self.raw_data['zones'] = self.zones
            with open(self.zones_file, 'w', encoding='utf-8') as f:
                yaml.safe_dump(self.raw_data, f, sort_keys=False, allow_unicode=True)

    def find_zone(self, query: str):
        q = query.strip().lower()
        with self._lock:
            for key, info in self.zones.items():
                if str(info.get('id', '')) == q:
                    return key, dict(info)
            for key, info in self.zones.items():
                if key.lower() == q or str(info.get('name', '')).lower() == q:
                    return key, dict(info)
            for key, info in self.zones.items():
                if q in key.lower() or q in str(info.get('name', '')).lower():
                    return key, dict(info)
        return None, None

    def publish_markers(self):
        arr = MarkerArray()
        now = self.get_clock().now().to_msg()
        with self._lock:
            items = list(self.zones.items())
        for idx, (key, info) in enumerate(items):
            is_active = (key == self._active_zone)
            x = float(info['x'])
            y = float(info['y'])
            zid = info.get('id', idx + 1)
            label = f"{zid}: {info.get('name', key)}"

            sphere = Marker()
            sphere.header.frame_id = self.frame_id
            sphere.header.stamp = now
            sphere.ns = 'zone_points'
            sphere.id = idx * 2
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = x
            sphere.pose.position.y = y
            sphere.pose.position.z = 0.15
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = 0.35 if is_active else 0.25
            sphere.scale.y = 0.35 if is_active else 0.25
            sphere.scale.z = 0.35 if is_active else 0.25
            sphere.color.r = 0.1 if not is_active else 1.0
            sphere.color.g = 0.85 if not is_active else 0.45
            sphere.color.b = 0.3 if not is_active else 0.0
            sphere.color.a = 0.9
            arr.markers.append(sphere)

            text = Marker()
            text.header.frame_id = self.frame_id
            text.header.stamp = now
            text.ns = 'zone_labels'
            text.id = idx * 2 + 1
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = x
            text.pose.position.y = y
            text.pose.position.z = 0.55
            text.pose.orientation.w = 1.0
            text.scale.z = 0.35
            text.color.r = 1.0
            text.color.g = 1.0
            text.color.b = 1.0
            text.color.a = 1.0
            text.text = label
            arr.markers.append(text)

        self.marker_pub.publish(arr)

    def _on_topic_cmd(self, msg: String):
        text = msg.data.strip()
        if not text:
            return
        if text.lower() in ('cancel', 'stop', 'dung', 'dừng'):
            self.cancel_goal()
            return
        self.go_to_zone(text)

    def go_to_zone(self, query: str):
        key, info = self.find_zone(query)
        if key is None:
            print(f"[WARN] Khong tim thay khu vuc: '{query}'. Go 'list' de xem danh sach.", flush=True)
            return

        if not self.nav_client.wait_for_server(timeout_sec=3.0):
            print("[ERROR] Chua thay Nav2 action server (/navigate_to_pose). Kiem tra Terminal 3 (nav2) da active chua!", flush=True)
            return

        goal_msg = NavigateToPose.Goal()
        pose = PoseStamped()
        pose.header.frame_id = self.frame_id
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(info['x'])
        pose.pose.position.y = float(info['y'])
        pose.pose.position.z = 0.0
        qx, qy, qz, qw = yaw_to_quaternion(float(info.get('yaw', 0.0)))
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        goal_msg.pose = pose

        self._active_zone = key
        self._last_fb_print = 0.0
        print(f"\n>>> Dang gui muc tieu: [{info.get('id')}] {info.get('name')} ({key}) "
              f"-> x={info['x']:.2f}, y={info['y']:.2f}, yaw={info.get('yaw', 0.0):.2f}", flush=True)

        send_future = self.nav_client.send_goal_async(goal_msg, feedback_callback=self._on_feedback)
        send_future.add_done_callback(lambda fut: self._on_goal_response(fut, key, info))

    def _play_audio_notes(self, note_specs):
        """Play a sequence of (frequency_hz, duration_sec) notes on Create 3 /cmd_audio."""
        if not HAS_CREATE_AUDIO or self.audio_pub is None:
            return
        msg = AudioNoteVector()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.append = False
        notes = []
        for freq, dur_s in note_specs:
            sec = int(dur_s)
            nsec = int(round((dur_s - sec) * 1e9))
            notes.append(AudioNote(frequency=int(freq), max_runtime=RosDuration(sec=sec, nanosec=nsec)))
        msg.notes = notes
        self.audio_pub.publish(msg)

    def _emit_zone_event(self, event_text: str):
        m = String()
        m.data = event_text
        self.event_pub.publish(m)

    def _on_goal_response(self, future, key, info):
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            print(f"[ERROR] Nav2 tu choi muc tieu '{key}'!", flush=True)
            self._active_zone = None
            return
        self._goal_handle = goal_handle
        print(f"[OK] Nav2 da nhan muc tieu '{info.get('name')}'. Robot dang di chuyen...", flush=True)
        # Crisp 2-note rising confirmation chime (C6 -> E6)
        self._play_audio_notes([(1047, 0.12), (1319, 0.16)])
        self._emit_zone_event(f'goal_accepted:{key}')
        res_future = goal_handle.get_result_async()
        res_future.add_done_callback(lambda fut: self._on_result(fut, key, info))

    def _on_feedback(self, feedback_msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_fb_print >= 2.0:
            self._last_fb_print = now
            dist = feedback_msg.feedback.distance_remaining
            print(f"    [Nav2] Cach dich '{self._active_zone}': {dist:.2f} m", flush=True)

    def _on_result(self, future, key, info):
        status = future.result().status
        # GoalStatus: 4=SUCCEEDED, 5=CANCELED, 6=ABORTED
        if status == 4:
            print(f"[DONE] Robot da den khu vuc: {info.get('name')} ({key})!", flush=True)
            # Clear 3-note arrival fanfare (C6 -> E6 -> G6)
            self._play_audio_notes([(1047, 0.15), (1319, 0.15), (1568, 0.34)])
            self._emit_zone_event(f'goal_arrived:{key}')
        elif status == 5:
            print(f"[CANCEL] Da huy hanh trinh den '{key}'.", flush=True)
            self._emit_zone_event(f'goal_canceled:{key}')
        else:
            print(f"[FAIL] Khong the den '{key}' (status={status}).", flush=True)
            self._emit_zone_event(f'goal_failed:{key}')
        if self._active_zone == key:
            self._active_zone = None
            self._goal_handle = None

    def cancel_goal(self):
        if self._goal_handle is None:
            print("[INFO] Khong co muc tieu nao dang chay.", flush=True)
            return
        print(">>> Dang huy muc tieu hien tai...", flush=True)
        self._goal_handle.cancel_goal_async()

    def save_current_pose(self, key: str, display_name: str):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.frame_id, 'base_link', Time(), timeout=Duration(seconds=1.0)
            )
        except Exception as exc:
            print(f"[ERROR] Khong doc duoc vi tri robot (map -> base_link): {exc}", flush=True)
            return

        x = round(float(tf.transform.translation.x), 3)
        y = round(float(tf.transform.translation.y), 3)
        yaw = round(quaternion_to_yaw(tf.transform.rotation), 3)

        with self._lock:
            existing_ids = [int(v.get('id', 0)) for v in self.zones.values()]
            zid = self.zones[key]['id'] if key in self.zones else (max(existing_ids, default=0) + 1)
            self.zones[key] = {
                'id': zid,
                'name': display_name,
                'x': x,
                'y': y,
                'yaw': yaw,
            }
        self.save_zones()
        self.publish_markers()
        print(f"[SAVED] Da luu khu vuc [{zid}] {display_name} ({key}) tai x={x}, y={y}, yaw={yaw}", flush=True)

    def rename_zone(self, query: str, new_name: str):
        key, info = self.find_zone(query)
        if key is None:
            print(f"[WARN] Khong tim thay khu vuc '{query}'.", flush=True)
            return
        with self._lock:
            self.zones[key]['name'] = new_name
        self.save_zones()
        self.publish_markers()
        print(f"[OK] Da doi ten [{info['id']}] {key} -> '{new_name}'", flush=True)

    def print_menu(self):
        print("\n================ DANH SACH KHU VUC ================")
        with self._lock:
            items = sorted(self.zones.items(), key=lambda kv: int(kv[1].get('id', 999)))
        for key, info in items:
            print(f"  [{info.get('id')}] {key:<18s} | {info.get('name'):<28s} (x={info['x']:.2f}, y={info['y']:.2f})")
        print("---------------------------------------------------")
        print("Lenh nhanh:")
        print("  <so hoac ten>            : Di den khu vuc do (vd: 1 hoac phong_lab)")
        print("  c                        : Huy hanh trinh dang chay")
        print("  save <ma> <ten hien thi> : Luu vi tri hien tai cua robot thanh khu vuc moi")
        print("  rename <so/ma> <ten moi> : Doi ten khu vuc")
        print("  list                     : Xem lai danh sach")
        print("  q                        : Thoat")
        print("===================================================\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description='Named-zone Nav2 navigator for TurtleBot 4.')
    parser.add_argument('--config', default=DEFAULT_ZONES_FILE, help='Path to lab_zones.yaml')
    parser.add_argument('--no-interactive', action='store_true',
                        help='Run headless without stdin prompt (for GUI launcher)')
    args, ros_args = parser.parse_known_args()

    if not os.path.exists(args.config):
        print(f"[ERROR] Khong tim thay file cau hinh: {args.config}", file=sys.stderr)
        sys.exit(1)

    rclpy.init(args=ros_args)
    node = ZoneNavigator(args.config)
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    node.print_menu()
    if args.no_interactive or (not sys.stdin.isatty()):
        print("[INFO] ZoneNavigator dang chay che do nen (nghe topic /goto_zone)...", flush=True)
        try:
            executor.spin()
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
        return

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        while rclpy.ok():
            try:
                raw = input("Chon khu vuc > ").strip()
            except EOFError:
                break
            if not raw:
                continue
            low = raw.lower()
            if low in ('q', 'quit', 'exit'):
                break
            elif low in ('list', 'ls', 'l'):
                node.print_menu()
            elif low in ('c', 'cancel', 'stop'):
                node.cancel_goal()
            elif low.startswith('save '):
                parts = raw.split(maxsplit=2)
                if len(parts) < 2:
                    print("Cu phap: save <ma_khu_vuc> <Ten Hien Thi>")
                else:
                    key = parts[1]
                    name = parts[2] if len(parts) >= 3 else key
                    node.save_current_pose(key, name)
            elif low.startswith('rename '):
                parts = raw.split(maxsplit=2)
                if len(parts) < 3:
                    print("Cu phap: rename <so_hoac_ma> <Ten Moi>")
                else:
                    node.rename_zone(parts[1], parts[2])
            else:
                node.go_to_zone(raw)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
