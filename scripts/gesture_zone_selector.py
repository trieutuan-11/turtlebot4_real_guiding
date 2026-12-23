#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Block 1 — Rear Camera Hand Gesture Recognition for Zone Selection (TurtleBot 4).

Reads RGB frames from TurtleBot 4's rear-facing OAK-D camera
(/oakd/rgb/preview/image_raw) OR a local laptop webcam (--webcam 0 for quick
offline testing), detects 1-hand or 2-hand finger counts using MediaPipe Hands:
  - 0 fingers (Fist held 0.8s) -> Cancel / Stop current Nav2 goal
  - 1..9 fingers (held 1.5s)   -> Select zone ID 1..9 from lab_zones.yaml

Publishes:
  - /goto_zone              (std_msgs/String) : zone key (e.g. 'sanh_giua') or 'cancel'
  - /gesture_zone/event     (std_msgs/String) : JSON event with hand position (used by Block 2 Re-ID)
  - /gesture_zone/debug_image (sensor_msgs/Image) : annotated BGR preview frame
"""

import argparse
import array
import json
import math
import os
import sys
import time
import yaml

import cv2
import mediapipe as mp
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


REPO_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DEFAULT_ZONES_FILE = os.path.join(REPO_DIR, 'config', 'lab_zones.yaml')
DEFAULT_CAMERA_TOPIC = '/oakd/rgb/preview/image_raw'


def image_msg_to_bgr(msg: Image):
    """Convert ROS 2 sensor_msgs/Image to OpenCV BGR ndarray without cv_bridge."""
    enc = msg.encoding.lower()
    h, w = msg.height, msg.width
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == 'bgr8':
        return buf.reshape((h, w, 3)).copy()
    if enc == 'rgb8':
        return cv2.cvtColor(buf.reshape((h, w, 3)), cv2.COLOR_RGB2BGR)
    if enc == 'bgra8':
        return cv2.cvtColor(buf.reshape((h, w, 4)), cv2.COLOR_BGRA2BGR)
    if enc == 'rgba8':
        return cv2.cvtColor(buf.reshape((h, w, 4)), cv2.COLOR_RGBA2BGR)
    if enc == 'mono8':
        return cv2.cvtColor(buf.reshape((h, w)), cv2.COLOR_GRAY2BGR)
    raise ValueError(f'Unsupported image encoding: {msg.encoding}')


def bgr_to_image_msg(frame: np.ndarray, header_stamp, frame_id: str = 'oakd_rgb_camera_optical_frame') -> Image:
    msg = Image()
    msg.header.stamp = header_stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = frame.shape[1] * 3
    # Bypass rclpy's pure-Python per-byte setter loop (~60ms -> 0.15ms per 360x360 frame!)
    buf = array.array('B')
    buf.frombytes(np.ascontiguousarray(frame).tobytes())
    msg._data = buf
    return msg


def _dist2d(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _angle_deg(a, b, c) -> float:
    """Angle ABC in degrees (180 deg = fully straight finger)."""
    v1x, v1y = a.x - b.x, a.y - b.y
    v2x, v2y = c.x - b.x, c.y - b.y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def count_fingers_single_hand(hand_landmarks) -> int:
    """
    Orientation-robust finger counter for a single MediaPipe hand (0..5).
    Works regardless of left/right hand, palm/back view, or moderate hand tilt.
    """
    lm = hand_landmarks.landmark
    wrist = lm[0]
    count = 0

    # Thumb: check straightness at IP joint (2-3-4) AND tip farther from pinky MCP (17) than thumb IP (3)
    thumb_angle = _angle_deg(lm[2], lm[3], lm[4])
    thumb_ext = _dist2d(lm[4], lm[17]) > _dist2d(lm[3], lm[17]) * 1.12
    thumb_away_from_index = _dist2d(lm[4], lm[5]) > _dist2d(lm[2], lm[5]) * 0.75
    if thumb_angle > 145.0 and thumb_ext and thumb_away_from_index:
        count += 1

    # Index(8), Middle(12), Ring(16), Pinky(20):
    # Extended if tip is farther from wrist than PIP joint AND finger joints are reasonably straight.
    finger_specs = [
        (5, 6, 7, 8),     # Index
        (9, 10, 11, 12),  # Middle
        (13, 14, 15, 16), # Ring
        (17, 18, 19, 20), # Pinky
    ]
    for mcp, pip, dip, tip in finger_specs:
        d_tip = _dist2d(lm[tip], wrist)
        d_pip = _dist2d(lm[pip], wrist)
        pip_angle = _angle_deg(lm[mcp], lm[pip], lm[dip])
        if d_tip > d_pip * 1.12 and pip_angle > 135.0:
            count += 1

    return count


class GestureZoneSelector(Node):
    def __init__(self, args):
        super().__init__('gesture_zone_selector')
        self.args = args
        self.zones_by_id = {}
        self.load_zones(args.zones_file)

        self.hold_sec = float(args.hold_sec)
        self.cancel_hold_sec = float(args.cancel_hold_sec)
        self.cooldown_sec = float(args.cooldown_sec)
        self.mirror = bool(args.mirror)
        self.show_window = not bool(args.no_gui)

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=float(args.min_det_conf),
            min_tracking_confidence=float(args.min_track_conf),
        )

        # Publishers
        self.pub_goto = self.create_publisher(String, '/goto_zone', 10)
        self.pub_event = self.create_publisher(String, '/gesture_zone/event', 10)
        self.pub_debug = self.create_publisher(Image, '/gesture_zone/debug_image', 5)

        # Hold / Debounce state
        self.candidate_count = None
        self.candidate_since = 0.0
        self.last_trigger_time = 0.0
        self.last_status_text = 'Cho cu chi tay (1..9 ngon = chon khu, nam tay = dung)'
        self.last_status_until = 0.0

        self.latest_frame = None
        self.latest_stamp = None
        self.last_frame_rx_mono = 0.0
        self.frame_count = 0
        self.fps = 0.0
        self._fps_t0 = time.monotonic()
        self._fps_n = 0

        self.cap = None
        if args.webcam >= 0:
            self.cap = cv2.VideoCapture(args.webcam)
            if not self.cap.isOpened():
                raise RuntimeError(f'Khong mo duoc webcam index {args.webcam}')
            self.get_logger().info(f'Dang dung WEBCAM index {args.webcam} de test cu chi.')
            self.timer = self.create_timer(1.0 / 25.0, self._on_webcam_timer)
        else:
            cam_qos = QoSProfile(
                depth=5,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            )
            self.sub_img = self.create_subscription(
                Image, args.camera_topic, self._on_ros_image, cam_qos
            )
            self.get_logger().info(
                f'Dang nghe camera TurtleBot 4 tai topic: {args.camera_topic}'
            )
            self.timer = self.create_timer(1.0 / 25.0, self._on_ros_timer)

        self._print_mapping()

    def load_zones(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        zones = data.get('zones', {})
        self.zones_by_id = {}
        for key, info in zones.items():
            zid = int(info.get('id', 0))
            if zid > 0:
                self.zones_by_id[zid] = {
                    'id': zid,
                    'key': key,
                    'name': str(info.get('name', key)),
                    'x': float(info.get('x', 0.0)),
                    'y': float(info.get('y', 0.0)),
                    'yaw': float(info.get('yaw', 0.0)),
                }

    def _print_mapping(self):
        print('\n========== CU CHI BAN TAY -> KHU VUC ==========', flush=True)
        print('  [0 ngon - Nam tay] -> DUNG / HUY HANH TRINH (cancel)', flush=True)
        for zid in sorted(self.zones_by_id):
            z = self.zones_by_id[zid]
            print(f"  [{zid} ngon]           -> {z['key']:<18s} ({z['name']})", flush=True)
        print('-----------------------------------------------', flush=True)
        print(f'  Giu yen cu chi {self.hold_sec:.1f}s de chot khu vuc (nam tay {self.cancel_hold_sec:.1f}s de dung).', flush=True)
        print('  Phim tren cua so anh: [q] Thoat | [c] Huy ngay | [m] Lat guong', flush=True)
        print('===============================================\n', flush=True)

    def _on_ros_image(self, msg: Image):
        try:
            frame = image_msg_to_bgr(msg)
            self.latest_frame = frame
            self.latest_stamp = msg.header.stamp
            self.last_frame_rx_mono = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f'Loi decode anh camera: {exc}', throttle_duration_sec=5.0)

    def _on_webcam_timer(self):
        ok, frame = self.cap.read()
        if not ok:
            return
        self.process_frame(frame)

    def _on_ros_timer(self):
        if self.latest_frame is None:
            if self.show_window:
                if self.last_frame_rx_mono == 0.0 or (time.monotonic() - self.last_frame_rx_mono) > 2.5:
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        blank, f'Dang cho anh tu {self.args.camera_topic} ...',
                        (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2
                    )
                    cv2.imshow('TurtleBot4 Gesture Zone Selector', blank)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    rclpy.shutdown()
            return
        frame = self.latest_frame
        self.latest_frame = None
        self.process_frame(frame)

    def _trigger_action(self, finger_count: int, hand_cx: float, hand_cy: float):
        now = time.monotonic()
        self.last_trigger_time = now

        if finger_count == 0:
            msg = String()
            msg.data = 'cancel'
            self.pub_goto.publish(msg)

            evt = {
                'action': 'cancel',
                'fingers': 0,
                'hand_cx_norm': round(hand_cx, 4),
                'hand_cy_norm': round(hand_cy, 4),
                'timestamp': round(time.time(), 3),
            }
            evt_msg = String()
            evt_msg.data = json.dumps(evt)
            self.pub_event.publish(evt_msg)

            self.last_status_text = 'DA GUI LENH: DUNG / HUY HANH TRINH!'
            self.last_status_until = now + 3.0
            self.get_logger().info('[GESTURE] Nam tay (0 ngon) -> /goto_zone: cancel')
            return

        zone = self.zones_by_id.get(finger_count)
        if zone is None:
            self.last_status_text = f'Khong co khu vuc so {finger_count}'
            self.last_status_until = now + 2.0
            return

        msg = String()
        msg.data = zone['key']
        self.pub_goto.publish(msg)

        evt = {
            'action': 'goto_zone',
            'fingers': finger_count,
            'zone_id': zone['id'],
            'zone_key': zone['key'],
            'zone_name': zone['name'],
            'hand_cx_norm': round(hand_cx, 4),
            'hand_cy_norm': round(hand_cy, 4),
            'timestamp': round(time.time(), 3),
        }
        evt_msg = String()
        evt_msg.data = json.dumps(evt)
        self.pub_event.publish(evt_msg)

        self.last_status_text = f"DA CHON: [{zone['id']}] {zone['name']}"
        self.last_status_until = now + 4.0
        self.get_logger().info(
            f"[GESTURE] {finger_count} ngon -> /goto_zone: {zone['key']} ({zone['name']})"
        )

    def process_frame(self, frame: np.ndarray):
        now = time.monotonic()
        self._fps_n += 1
        if now - self._fps_t0 >= 1.0:
            self.fps = self._fps_n / (now - self._fps_t0)
            self._fps_t0 = now
            self._fps_n = 0

        # Upscale small preview frames (e.g. OAK-D 250x250/300x300) for cleaner visualization
        # while keeping aspect ratio; MediaPipe also benefits from >= 480px width for hands at ~1.5-2m.
        h0, w0 = frame.shape[:2]
        if w0 < 640:
            scale = 640.0 / float(w0)
            frame = cv2.resize(frame, (640, int(round(h0 * scale))), interpolation=cv2.INTER_LINEAR)

        if self.mirror:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        total_fingers = None
        hand_centers = []
        if res.multi_hand_landmarks:
            total_fingers = 0
            for hand_lms in res.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, hand_lms, self.mp_hands.HAND_CONNECTIONS
                )
                total_fingers += count_fingers_single_hand(hand_lms)
                # Track hand center (middle MCP landmark 9) in normalized [0..1] image coords
                hand_centers.append((hand_lms.landmark[9].x, hand_lms.landmark[9].y))

        # Clamp to valid mapped range (0 = cancel, 1..9 = zones)
        in_cooldown = (now - self.last_trigger_time) < self.cooldown_sec
        progress = 0.0
        target_label = ''

        if total_fingers is not None and not in_cooldown:
            is_valid = (total_fingers == 0) or (total_fingers in self.zones_by_id)
            if is_valid:
                req_hold = self.cancel_hold_sec if total_fingers == 0 else self.hold_sec
                if self.candidate_count == total_fingers:
                    elapsed = now - self.candidate_since
                    progress = min(1.0, elapsed / max(req_hold, 0.1))
                    if elapsed >= req_hold:
                        cx = sum(p[0] for p in hand_centers) / len(hand_centers)
                        cy = sum(p[1] for p in hand_centers) / len(hand_centers)
                        self._trigger_action(total_fingers, cx, cy)
                        self.candidate_count = None
                        progress = 1.0
                else:
                    self.candidate_count = total_fingers
                    self.candidate_since = now
                    progress = 0.0

                if total_fingers == 0:
                    target_label = '0 ngon -> DUNG / HUY (cancel)'
                else:
                    z = self.zones_by_id[total_fingers]
                    target_label = f"{total_fingers} ngon -> [{z['id']}] {z['name']}"
            else:
                self.candidate_count = None
                target_label = f'{total_fingers} ngon (chua gan khu vuc)'
        else:
            self.candidate_count = None

        # Draw HUD overlay
        self._draw_hud(frame, total_fingers, target_label, progress, in_cooldown, now)

        # Publish debug image to ROS 2
        stamp = self.latest_stamp if self.latest_stamp is not None else self.get_clock().now().to_msg()
        self.pub_debug.publish(bgr_to_image_msg(frame, stamp))

        if self.show_window:
            cv2.imshow('TurtleBot4 Gesture Zone Selector', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                rclpy.shutdown()
            elif key == ord('c'):
                self._trigger_action(0, 0.5, 0.5)
            elif key == ord('m'):
                self.mirror = not self.mirror

    def _draw_hud(self, frame, total_fingers, target_label, progress, in_cooldown, now):
        h, w = frame.shape[:2]

        # Top translucent status banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 86), (25, 28, 34), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        if in_cooldown:
            rem = max(0.0, self.cooldown_sec - (now - self.last_trigger_time))
            title = f'Da chot lenh! Cho {rem:.1f}s truoc cu chi tiep...'
            color = (0, 220, 120)
        elif total_fingers is not None:
            title = f'Phat hien: {target_label}'
            color = (0, 215, 255) if total_fingers > 0 else (60, 100, 255)
        else:
            title = 'Gio 1..9 ngon tay de chon khu vuc | Nam tay = Dung'
            color = (220, 220, 220)

        cv2.putText(frame, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f'FPS: {self.fps:.1f}', (w - 95, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 230, 180), 1, cv2.LINE_AA)

        # Progress bar for gesture confirmation
        bar_x1, bar_y1, bar_x2, bar_y2 = 12, 42, w - 12, 60
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (90, 90, 90), 1)
        if progress > 0.0:
            fill_x = bar_x1 + int((bar_x2 - bar_x1) * progress)
            bar_color = (0, 220, 100) if total_fingers != 0 else (50, 70, 255)
            cv2.rectangle(frame, (bar_x1 + 1, bar_y1 + 1), (fill_x, bar_y2 - 1), bar_color, -1)
            cv2.putText(frame, f'{int(progress * 100)}%', (bar_x1 + 6, bar_y2 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)

        # Last confirmed command banner
        if now < self.last_status_until:
            cv2.putText(frame, self.last_status_text, (12, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 140), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, '[q] Thoat  [c] Huy nhanh  [m] Lat guong', (12, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 170, 170), 1, cv2.LINE_AA)

        # Compact legend on bottom-left
        lines = ['0: DUNG/HUY'] + [f"{zid}: {self.zones_by_id[zid]['key']}" for zid in sorted(self.zones_by_id)]
        box_h = 18 * len(lines) + 10
        y0 = max(92, h - box_h - 6)
        ov2 = frame.copy()
        cv2.rectangle(ov2, (6, y0), (210, h - 6), (20, 22, 28), -1)
        cv2.addWeighted(ov2, 0.62, frame, 0.38, 0, frame)
        for idx, text in enumerate(lines):
            cv2.putText(frame, text, (12, y0 + 16 + idx * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        self.hands.close()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description='Hand gesture zone selector for TurtleBot 4.')
    parser.add_argument('--camera-topic', default=DEFAULT_CAMERA_TOPIC,
                        help='ROS 2 RGB camera topic (default: /oakd/rgb/preview/image_raw)')
    parser.add_argument('--zones-file', default=DEFAULT_ZONES_FILE,
                        help='Path to lab_zones.yaml')
    parser.add_argument('--webcam', type=int, default=-1,
                        help='Set >= 0 (e.g. --webcam 0) to test locally with laptop webcam instead of ROS topic')
    parser.add_argument('--hold-sec', type=float, default=1.5,
                        help='Seconds to hold gesture to confirm zone (default: 1.5)')
    parser.add_argument('--cancel-hold-sec', type=float, default=0.8,
                        help='Seconds to hold fist (0 fingers) to cancel/stop (default: 0.8)')
    parser.add_argument('--cooldown-sec', type=float, default=3.0,
                        help='Cooldown seconds after triggering a command (default: 3.0)')
    parser.add_argument('--min-det-conf', type=float, default=0.65,
                        help='MediaPipe hand detection confidence (default: 0.65)')
    parser.add_argument('--min-track-conf', type=float, default=0.60,
                        help='MediaPipe hand tracking confidence (default: 0.60)')
    parser.add_argument('--mirror', action='store_true',
                        help='Flip image horizontally (useful for selfie/webcam view)')
    parser.add_argument('--no-gui', action='store_true',
                        help='Run headless without OpenCV window (still publishes /gesture_zone/debug_image)')
    args, ros_args = parser.parse_known_args()

    if not os.path.exists(args.zones_file):
        print(f'[ERROR] Khong tim thay file khu vuc: {args.zones_file}', file=sys.stderr)
        sys.exit(1)

    rclpy.init(args=ros_args)
    node = GestureZoneSelector(args)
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
