#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Unified Rear-Camera Vision Node (Block 1 + Block 2A Combined) for TurtleBot 4.

Merges Hand Gesture Zone Selection (MediaPipe Hands, model_complexity=0) and
Person Detection + Appearance Re-ID (YOLOv8n + 2-region HSV histogram) into ONE
lightweight node using ONE single /oakd/rgb/preview/image_raw subscription.

Why unified:
  - Cuts Wi-Fi camera bandwidth in HALF (15 Mbps instead of 30 Mbps).
  - Eliminates CPU contention via smart frame scheduling:
      * Idle / Waiting : runs light MediaPipe Hands every frame, YOLO every 3 frames.
      * Guiding / Locked: runs fast YOLOv8n (imgsz=256) every frame for Re-ID,
                          runs MediaPipe Hands every 2 frames so fist-cancel / zone-switch
                          still works seamlessly mid-trip.
  - Zero-latency Target Lock on the exact same frame a hand gesture confirms a zone.
  - Zero wasted Wi-Fi debug traffic: only publishes /rear_camera/debug_image when subscribed.

Publishes (100% compatible with zone_navigator.py & fused_human_tracker.py):
  - /goto_zone               (std_msgs/String)       : zone key or 'cancel'
  - /gesture_zone/event      (std_msgs/String, JSON) : gesture confirmation event
  - /camera_reid/target      (std_msgs/String, JSON) : target bearing_base_rad, occluded, sim
  - /rear_camera/debug_image (sensor_msgs/Image)     : annotated preview (lazy-published)
"""

import argparse
import json
import math
import os
import sys
import time
import yaml

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String

# Reuse proven helpers from sibling modules
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from gesture_zone_selector import (
    DEFAULT_ZONES_FILE,
    DEFAULT_CAMERA_TOPIC,
    image_msg_to_bgr,
    bgr_to_image_msg,
    count_fingers_single_hand,
)
from camera_person_reid import (
    normalize_angle,
    resolve_yolo_path,
    extract_appearance_feature,
    compare_appearance,
    update_appearance_ema,
)


class RearCameraVisionNode(Node):
    def __init__(self, args):
        super().__init__('rear_camera_vision')
        self.args = args

        # Load zones from lab_zones.yaml
        self.zones_by_id = {}
        self.load_zones(args.zones_file)

        # Gesture params
        self.hold_sec = float(args.hold_sec)
        self.cancel_hold_sec = float(args.cancel_hold_sec)
        self.cooldown_sec = float(args.cooldown_sec)

        # Camera / Re-ID params
        self.hfov_rad = math.radians(float(args.hfov_deg))
        self.vfov_rad = math.radians(float(args.vfov_deg))
        self.flip_bearing = bool(args.flip_bearing)
        self.reid_threshold = float(args.reid_threshold)
        self.conf_threshold = float(args.conf)
        self.person_height_m = float(args.person_height_m)
        self.yolo_imgsz = int(args.imgsz)
        self.mirror = bool(args.mirror)
        self.show_window = not bool(args.no_gui)

        # 1. MediaPipe Hands (model_complexity=0 -> ~2x faster on CPU!)
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=float(args.min_det_conf),
            min_tracking_confidence=float(args.min_track_conf),
        )

        # 2. YOLOv8n Person detector
        model_path = resolve_yolo_path(args.model)
        self.get_logger().info(f'Dang tai YOLOv8 ({model_path}) + MediaPipe Hands (light)...')
        self.model = YOLO(model_path)
        self.get_logger().info('Unified Rear-Camera Vision san sang!')

        # Gesture debounce state
        self.candidate_count = None
        self.candidate_since = 0.0
        self.last_trigger_time = 0.0
        self.last_status_text = ''
        self.last_status_until = 0.0
        self.last_hands_res = None
        self.last_total_fingers = None
        self.last_hand_centers = []

        # Re-ID target state
        self.locked = False
        self.lock_seq = 0
        self.target_feat = None
        self.last_target_cx = 0.5
        self.last_target_cy = 0.5
        self.last_seen_time = 0.0
        self.occluded_streak = 0
        self.pending_lock_point = None
        self.pending_lock_center = False
        self.active_zone_name = ''
        self.last_detections = []

        # Frame & FPS tracking
        self.latest_frame = None
        self.latest_stamp = None
        self.last_frame_rx_mono = 0.0
        self.last_debug_pub_mono = 0.0
        self.frame_idx = 0
        self.last_display_size = (640, 480)
        self.fps = 0.0
        self._fps_t0 = time.monotonic()
        self._fps_n = 0

        # Publishers
        self.pub_goto = self.create_publisher(String, '/goto_zone', 10)
        self.pub_event = self.create_publisher(String, '/gesture_zone/event', 10)
        self.pub_target = self.create_publisher(String, '/camera_reid/target', 10)
        self.pub_debug = self.create_publisher(Image, '/rear_camera/debug_image', 2)
        # Remote control commands from Dashboard GUI (lock, unlock, mirror, cancel, lock_pt:x,y)
        self.sub_cmd = self.create_subscription(String, '/rear_camera/cmd', self._on_remote_cmd, 10)

        # Video source (single subscription OR laptop webcam)
        self.cap = None
        if args.webcam >= 0:
            self.cap = cv2.VideoCapture(args.webcam)
            if not self.cap.isOpened():
                raise RuntimeError(f'Khong mo duoc webcam index {args.webcam}')
            self.get_logger().info(f'Che do test WEBCAM index {args.webcam}.')
            self.timer = self.create_timer(1.0 / 25.0, self._on_webcam_timer)
        else:
            cam_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            )
            use_compressed = bool(args.compressed) or args.camera_topic.endswith('/compressed')
            if use_compressed:
                topic = args.camera_topic if args.camera_topic.endswith('/compressed') else (args.camera_topic.rstrip('/') + '/compressed')
                self.active_cam_topic = topic
                self.sub_img = self.create_subscription(
                    CompressedImage, topic, self._on_ros_compressed_image, cam_qos
                )
                self.get_logger().info(f'Dang nghe 1 luong camera NEN JPEG (sieu nhe): {topic}')
            else:
                self.active_cam_topic = args.camera_topic
                self.sub_img = self.create_subscription(
                    Image, args.camera_topic, self._on_ros_image, cam_qos
                )
                self.get_logger().info(f'Dang nghe 1 luong camera duy nhat: {args.camera_topic}')
            self.timer = self.create_timer(1.0 / 25.0, self._on_ros_timer)

        self.win_name = 'TurtleBot4 Rear Camera (Gesture + Re-ID)'
        if self.show_window:
            cv2.namedWindow(self.win_name)
            cv2.setMouseCallback(self.win_name, self._on_mouse_click)

        self._print_help()

    def load_zones(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        self.zones_by_id = {}
        for key, info in data.get('zones', {}).items():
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

    def _print_help(self):
        print('\n====== REAR CAMERA VISION (GESTURE + RE-ID) ======', flush=True)
        print('  [0 ngon - Nam tay] -> DUNG / HUY (cancel)', flush=True)
        for zid in sorted(self.zones_by_id):
            z = self.zones_by_id[zid]
            print(f"  [{zid} ngon]           -> {z['key']:<18s} ({z['name']})", flush=True)
        print('--------------------------------------------------', flush=True)
        print('  Khi chot cu chi tay -> Tu dong gui /goto_zone & KHOA dung nguoi gio tay!', flush=True)
        print('  Phim tat: [Click chuot / l] Khoa tay | [u] Mo khoa | [c] Huy | [m] Lat guong | [q] Thoat', flush=True)
        print('==================================================\n', flush=True)

    def _on_mouse_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            w, h = self.last_display_size
            if w > 0 and h > 0:
                self.pending_lock_point = (x / float(w), y / float(h))

    def _on_remote_cmd(self, msg: String):
        cmd = msg.data.strip()
        low = cmd.lower()
        if low == 'lock':
            self.pending_lock_center = True
        elif low == 'unlock':
            self.locked = False
            self.target_feat = None
            self.active_zone_name = ''
            self.get_logger().info('[RE-ID] Da mo khoa muc tieu (UNLOCKED via GUI).')
        elif low == 'mirror':
            self.mirror = not self.mirror
        elif low == 'cancel':
            self._trigger_gesture(0, 0.5, 0.5, None, time.monotonic())
        elif low.startswith('lock_pt:'):
            try:
                xs, ys = cmd.split(':', 1)[1].split(',', 1)
                self.pending_lock_point = (max(0.0, min(1.0, float(xs))), max(0.0, min(1.0, float(ys))))
            except Exception:
                pass

    def _on_ros_image(self, msg: Image):
        try:
            self.latest_frame = image_msg_to_bgr(msg)
            self.latest_stamp = msg.header.stamp
            self.last_frame_rx_mono = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f'Loi decode anh: {exc}', throttle_duration_sec=5.0)

    def _on_ros_compressed_image(self, msg: CompressedImage):
        try:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if frame is not None:
                self.latest_frame = frame
                self.latest_stamp = msg.header.stamp
                self.last_frame_rx_mono = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f'Loi decode anh JPEG: {exc}', throttle_duration_sec=5.0)

    def _on_webcam_timer(self):
        ok, frame = self.cap.read()
        if ok:
            self.process_frame(frame)

    def _on_ros_timer(self):
        if self.latest_frame is None:
            if self.show_window:
                # Only show waiting screen before first frame or if camera truly drops > 2.5s
                if self.last_frame_rx_mono == 0.0 or (time.monotonic() - self.last_frame_rx_mono) > 2.5:
                    blank = np.zeros((500, 500, 3), dtype=np.uint8)
                    cv2.putText(blank, f'Dang cho anh tu {getattr(self, "active_cam_topic", self.args.camera_topic)} ...',
                                (18, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
                    cv2.imshow(self.win_name, blank)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    rclpy.shutdown()
            return
        frame = self.latest_frame
        self.latest_frame = None
        self.process_frame(frame)

    def _run_yolo_people(self, frame: np.ndarray):
        img_h, img_w = frame.shape[:2]
        results = self.model.predict(
            frame, classes=[0], conf=self.conf_threshold, imgsz=self.yolo_imgsz, verbose=False
        )
        dets = []
        if results and results[0].boxes is not None:
            for b in results[0].boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                conf = float(b.conf[0].cpu().numpy())
                feat = extract_appearance_feature(frame, xyxy)
                if feat is None:
                    continue
                x1, y1, x2, y2 = xyxy
                dets.append({
                    'box': xyxy,
                    'conf': conf,
                    'feat': feat,
                    'cx': 0.5 * (x1 + x2) / img_w,
                    'cy': 0.5 * (y1 + y2) / img_h,
                    'area': (x2 - x1) * (y2 - y1),
                })
        return dets

    def _compute_bearing_and_dist(self, box, img_w: int, img_h: int):
        x1, y1, x2, y2 = box
        cx_norm = 0.5 * (x1 + x2) / max(img_w, 1)
        du = cx_norm - 0.5
        offset = -du * self.hfov_rad
        if self.flip_bearing:
            offset = -offset
        bearing_base = normalize_angle(math.pi + offset)

        bh_frac = max(0.08, (y2 - y1) / max(img_h, 1))
        focal_frac = 0.5 / math.tan(0.5 * self.vfov_rad)
        clipped = (y1 <= 4) or (y2 >= img_h - 4)
        eff_h = self.person_height_m * (0.65 if clipped else 1.0)
        coarse_dist = max(0.4, min(6.0, (eff_h * focal_frac) / bh_frac))
        return bearing_base, offset, coarse_dist

    @staticmethod
    def _iou(a, b) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    def _lock_person_at(self, px: float, py: float, detections, img_w: int, img_h: int, now: float) -> bool:
        if not detections:
            return False
        chosen = None
        best_score = 1e9
        for det in detections:
            x1, y1, x2, y2 = det['box']
            inside = (x1 / img_w <= px <= x2 / img_w) and (y1 / img_h <= py <= y2 / img_h)
            d_center = math.hypot(det['cx'] - px, det['cy'] - py)
            score = d_center - (1.0 if inside else 0.0)
            if score < best_score:
                best_score = score
                chosen = det
        if chosen is None:
            return False
        self.locked = True
        self.lock_seq += 1
        self.target_feat = chosen['feat']
        self.last_target_cx = chosen['cx']
        self.last_target_cy = chosen['cy']
        self.last_seen_time = now
        self.get_logger().info('[RE-ID] DA KHOA MUC TIEU THANH CONG (Appearance Locked)!')
        return True

    def _trigger_gesture(self, finger_count: int, hand_cx: float, hand_cy: float, frame, now: float):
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
            e = String()
            e.data = json.dumps(evt)
            self.pub_event.publish(e)

            self.active_zone_name = ''
            self.last_status_text = 'DA GUI LENH: DUNG / HUY HANH TRINH!'
            self.last_status_until = now + 3.0
            self.get_logger().info('[GESTURE] Nam tay (0 ngon) -> /goto_zone: cancel')
            return

        zone = self.zones_by_id.get(finger_count)
        if zone is None:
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
        e = String()
        e.data = json.dumps(evt)
        self.pub_event.publish(e)

        # Same-frame zero-latency target lock onto the exact person who raised their hand!
        self.active_zone_name = zone['name']
        self.pending_lock_point = (hand_cx, hand_cy)
        self.last_status_text = f"DA CHON: [{zone['id']}] {zone['name']} (KHOA MUC TIEU!)"
        self.last_status_until = now + 4.0
        self.get_logger().info(
            f"[GESTURE] {finger_count} ngon -> /goto_zone: {zone['key']} ({zone['name']})"
        )

    def process_frame(self, frame: np.ndarray):
        now = time.monotonic()
        self.frame_idx += 1
        self._fps_n += 1
        if now - self._fps_t0 >= 1.0:
            self.fps = self._fps_n / (now - self._fps_t0)
            self._fps_t0 = now
            self._fps_n = 0

        # Upscale small 250x250 preview modestly to 500px wide (faster than 640px, still clear for hands)
        h0, w0 = frame.shape[:2]
        target_w = 500
        if w0 < target_w:
            scale = target_w / float(w0)
            frame = cv2.resize(frame, (target_w, int(round(h0 * scale))), interpolation=cv2.INTER_LINEAR)

        if self.mirror:
            frame = cv2.flip(frame, 1)

        img_h, img_w = frame.shape[:2]
        self.last_display_size = (img_w, img_h)

        # ---- 1. Smart-scheduled MediaPipe Hands (every frame when unlocked, every 3 frames when locked) ----
        run_hands = (not self.locked) or (self.frame_idx % 3 == 0)
        if run_hands:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.hands.process(rgb)
            self.last_hands_res = res
            if res.multi_hand_landmarks:
                total = 0
                centers = []
                for hl in res.multi_hand_landmarks:
                    total += count_fingers_single_hand(hl)
                    centers.append((hl.landmark[9].x, hl.landmark[9].y))
                self.last_total_fingers = total
                self.last_hand_centers = centers
            else:
                self.last_total_fingers = None
                self.last_hand_centers = []

        # Evaluate gesture hold progress
        total_fingers = self.last_total_fingers
        in_cooldown = (now - self.last_trigger_time) < self.cooldown_sec
        progress = 0.0
        gesture_label = ''

        if total_fingers is not None and not in_cooldown:
            is_valid = (total_fingers == 0) or (total_fingers in self.zones_by_id)
            if is_valid:
                req_hold = self.cancel_hold_sec if total_fingers == 0 else self.hold_sec
                if self.candidate_count == total_fingers:
                    elapsed = now - self.candidate_since
                    progress = min(1.0, elapsed / max(req_hold, 0.1))
                    if elapsed >= req_hold and self.last_hand_centers:
                        cx = sum(p[0] for p in self.last_hand_centers) / len(self.last_hand_centers)
                        cy = sum(p[1] for p in self.last_hand_centers) / len(self.last_hand_centers)
                        self._trigger_gesture(total_fingers, cx, cy, frame, now)
                        self.candidate_count = None
                        progress = 1.0
                else:
                    self.candidate_count = total_fingers
                    self.candidate_since = now
                    progress = 0.0

                if total_fingers == 0:
                    gesture_label = '0 ngon -> DUNG / HUY (cancel)'
                else:
                    z = self.zones_by_id[total_fingers]
                    gesture_label = f"{total_fingers} ngon -> [{z['id']}] {z['name']}"
            else:
                self.candidate_count = None
        else:
            self.candidate_count = None

        # ---- 2. Smart-scheduled YOLOv8n Person Re-ID ----
        # Run every 2 frames when locked (keeps ~8-10 FPS on CPU even while recording rosbag!),
        # every frame on pending lock request, every 3 frames when unlocked.
        run_yolo = (
            (self.pending_lock_point is not None)
            or self.pending_lock_center
            or (self.locked and (self.frame_idx % 2 == 0 or not self.last_detections))
            or (not self.locked and self.frame_idx % 3 == 0)
        )
        if run_yolo:
            self.last_detections = self._run_yolo_people(frame)
        detections = self.last_detections

        # Handle lock requests (same-frame lock from gesture or manual click/'l')
        if self.pending_lock_point is not None and detections:
            px, py = self.pending_lock_point
            if self._lock_person_at(px, py, detections, img_w, img_h, now):
                self.pending_lock_point = None
        elif self.pending_lock_center and detections:
            chosen = min(detections, key=lambda d: abs(d['cx'] - 0.5) - 0.15 * (d['area'] / (img_w * img_h)))
            self.locked = True
            self.lock_seq += 1
            self.target_feat = chosen['feat']
            self.last_target_cx = chosen['cx']
            self.last_target_cy = chosen['cy']
            self.last_seen_time = now
            self.pending_lock_center = False
            self.get_logger().info('[RE-ID] Da khoa muc tieu vao nguoi giua khung hinh!')

        # Match locked target (handles close-range bottom-cropped person & far-range smoothly)
        matched_idx = None
        matched_sim = 0.0
        occluded = False

        if self.locked and self.target_feat is not None and detections:
            dt_missing = now - self.last_seen_time
            best_combined = -1.0
            best_i = None
            best_app = 0.0
            for i, det in enumerate(detections):
                # When only bottom is clipped (mid-close), pants are cropped off -> compare upper body only.
                # When BOTH top and bottom are clipped (<0.85m very close), compare full (top-edge jacket + pants)
                # so pants don't get compared alone against the jacket!
                top_clipped = det['box'][1] <= 10
                bottom_clipped = det['box'][3] >= (img_h - 12)
                use_upper_only = bottom_clipped and (not top_clipped)
                app_sim = compare_appearance(self.target_feat, det['feat'], upper_only=use_upper_only)
                if top_clipped and bottom_clipped:
                    # Also tolerate ultra-close frames where pants fill ~80% of the box
                    app_sim = max(app_sim, compare_appearance(self.target_feat, det['feat'], upper_only=True))

                dist_norm = math.hypot(det['cx'] - self.last_target_cx, det['cy'] - self.last_target_cy)
                spatial_sim = max(0.0, 1.0 - dist_norm / (0.55 if dt_missing < 1.5 else 1.20))
                combined = (0.72 * app_sim + 0.28 * spatial_sim) if dt_missing < 1.5 else (0.85 * app_sim + 0.15 * spatial_sim)
                if combined > best_combined:
                    best_combined = combined
                    best_i = i
                    best_app = app_sim

            # Two-tier Re-ID threshold:
            #   - >= 2 people in frame (crowd / stranger crossing): strict (0.48)
            #   - 1 person alone: slightly gentler (0.38) to survive backlit corridor AWB shifts
            #     (0.39-0.46) while still blocking different-clothed strangers (0.18-0.32)!
            eff_thresh = self.reid_threshold if len(detections) >= 2 else min(self.reid_threshold, 0.38)

            if best_i is not None and best_app >= eff_thresh:
                matched_idx = best_i
                matched_sim = best_app
                self.occluded_streak = 0
                chosen = detections[best_i]
                self.last_target_cx = chosen['cx']
                self.last_target_cy = chosen['cy']
                self.last_seen_time = now
                overlaps_other = any(
                    j != best_i and self._iou(chosen['box'], other['box']) > 0.15
                    for j, other in enumerate(detections)
                )
                chosen_top_clipped = chosen['box'][1] <= 10
                chosen_bottom_clipped = chosen['box'][3] >= (img_h - 12)
                # Gently adapt upper-body appearance EMA when alone & confident (>= 0.54) so walking
                # from dim lab -> bright sunlit corridor updates smoothly even when bottom edge clips pants.
                if run_yolo and len(detections) == 1 and best_app >= 0.54 and (not overlaps_other) and (not chosen_top_clipped):
                    self.target_feat = update_appearance_ema(
                        self.target_feat, chosen['feat'], alpha=0.05, update_lower=(not chosen_bottom_clipped)
                    )
            else:
                # Require 3 consecutive YOLO frames before declaring OCCLUDED (prevents 1-frame blur flickers)
                if run_yolo:
                    self.occluded_streak += 1
                occluded = (self.occluded_streak >= 3)
                matched_sim = best_app
        else:
            self.occluded_streak = 0

        # ---- 3. Publish /camera_reid/target for Block 2B fused_human_tracker.py ----
        visible = matched_idx is not None
        bearing_base, bearing_offset, coarse_dist = math.pi, 0.0, 0.0
        if visible:
            bearing_base, bearing_offset, coarse_dist = self._compute_bearing_and_dist(
                detections[matched_idx]['box'], img_w, img_h
            )

        payload = {
            'locked': self.locked,
            'lock_seq': self.lock_seq,
            'visible': visible,
            'occluded': occluded,
            'bearing_base_rad': round(bearing_base, 4),
            'bearing_offset_rear_rad': round(bearing_offset, 4),
            'coarse_dist_m': round(coarse_dist, 3),
            'appearance_sim': round(matched_sim, 3),
            'num_people': len(detections),
            'last_cx_norm': round(self.last_target_cx, 4),
            'timestamp': round(time.time(), 3),
        }
        out = String()
        out.data = json.dumps(payload)
        self.pub_target.publish(out)

        # ---- 4. Draw unified HUD only if GUI or debug_image subscriber is active ----
        need_draw = self.show_window or (self.pub_debug.get_subscription_count() > 0)
        if need_draw:
            self._draw_hud(frame, detections, matched_idx, payload, total_fingers, gesture_label, progress, in_cooldown, now)
            # Throttle /rear_camera/debug_image (~5 Hz @ 380px when embedded headless, <= 4 Hz @ 320px otherwise)
            dbg_period = 0.18 if not self.show_window else 0.25
            dbg_w = 380 if not self.show_window else 320
            if self.pub_debug.get_subscription_count() > 0 and (now - self.last_debug_pub_mono) >= dbg_period:
                self.last_debug_pub_mono = now
                stamp = self.latest_stamp if self.latest_stamp is not None else self.get_clock().now().to_msg()
                dbg = cv2.resize(frame, (dbg_w, int(round(dbg_w * frame.shape[0] / max(frame.shape[1], 1)))),
                                 interpolation=cv2.INTER_AREA)
                self.pub_debug.publish(bgr_to_image_msg(dbg, stamp))
            if self.show_window:
                cv2.imshow(self.win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    rclpy.shutdown()
                elif key == ord('l'):
                    self.pending_lock_center = True
                elif key == ord('u'):
                    self.locked = False
                    self.target_feat = None
                    self.active_zone_name = ''
                    self.get_logger().info('[RE-ID] Da mo khoa muc tieu (UNLOCKED).')
                elif key == ord('c'):
                    self._trigger_gesture(0, 0.5, 0.5, frame, now)
                elif key == ord('m'):
                    self.mirror = not self.mirror

    def _draw_hud(self, frame, detections, matched_idx, payload, total_fingers, gesture_label, progress, in_cooldown, now):
        h, w = frame.shape[:2]

        # Draw hand landmarks
        if self.last_hands_res and self.last_hands_res.multi_hand_landmarks:
            for hl in self.last_hands_res.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hl, self.mp_hands.HAND_CONNECTIONS)

        # Draw person boxes
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in det['box']]
            if i == matched_idx:
                color = (0, 235, 80)
                deg = math.degrees(payload['bearing_offset_rear_rad'])
                label = f"TARGET sim={payload['appearance_sim']:.2f} {deg:+.0f}deg"
                thick = 3
            else:
                color = (0, 175, 255) if self.locked else (190, 190, 190)
                use_up_hud = (det['box'][3] >= h - 12) and (det['box'][1] > 10)
                sim_p = compare_appearance(self.target_feat, det['feat'], upper_only=use_up_hud) if self.locked else 0.0
                label = f'PASSERBY ({sim_p:.2f})' if self.locked else f"Person ({det['conf']:.2f})"
                thick = 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            cv2.putText(frame, label, (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA)

        # Top translucent HUD bar
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (w, 82), (22, 26, 32), -1)
        cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)

        # Line 1: Re-ID status + FPS
        if not self.locked:
            r_txt = 'CHUA KHOA | Gio 1..9 ngon chon khu vuc & tu khoa'
            r_col = (220, 220, 220)
        elif payload['visible']:
            r_txt = f"TARGET LOCKED | {self.active_zone_name or 'Tracking'} | people={payload['num_people']}"
            r_col = (80, 255, 110)
        elif payload['occluded']:
            r_txt = 'BI CHAN (Nguoi la -> DUNG cho xac nhan lai!)'
            r_col = (0, 165, 255)
        else:
            r_txt = 'OUT OF CAM FOV -> LiDAR 360 giu track'
            r_col = (0, 230, 255)

        cv2.putText(frame, r_txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, r_col, 2, cv2.LINE_AA)
        cv2.putText(frame, f'{self.fps:.1f} FPS', (w - 78, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 235, 180), 1, cv2.LINE_AA)

        # Line 2: Gesture progress bar
        bx1, by1, bx2, by2 = 8, 32, w - 8, 50
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (90, 90, 90), 1)
        if progress > 0.0:
            fx = bx1 + int((bx2 - bx1) * progress)
            bcol = (0, 220, 100) if total_fingers != 0 else (50, 70, 255)
            cv2.rectangle(frame, (bx1 + 1, by1 + 1), (fx, by2 - 1), bcol, -1)
            cv2.putText(frame, f'{gesture_label} ({int(progress * 100)}%)', (bx1 + 6, by2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 1, cv2.LINE_AA)
        elif in_cooldown:
            rem = max(0.0, self.cooldown_sec - (now - self.last_trigger_time))
            cv2.putText(frame, f'Da chot lenh! Cooldown {rem:.1f}s', (bx1 + 6, by2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 140), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, 'Cu chi: 1..9 ngon = chon khu | Nam tay = Dung', (bx1 + 6, by2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 185, 185), 1, cv2.LINE_AA)

        # Line 3: Status / keys
        if now < self.last_status_until:
            cv2.putText(frame, self.last_status_text, (8, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 255, 140), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, '[Click/l] Khoa  [u] Mo khoa  [c] Huy  [m] Lat  [q] Thoat', (8, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.41, (175, 175, 175), 1, cv2.LINE_AA)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        self.hands.close()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description='Unified Rear-Camera Vision (Gesture + Person Re-ID).')
    parser.add_argument('--camera-topic', default=DEFAULT_CAMERA_TOPIC,
                        help='ROS 2 rear camera topic (default: /oakd/rgb/preview/image_raw)')
    parser.add_argument('--compressed', action='store_true',
                        help='Subscribe to JPEG CompressedImage (appends /compressed) to cut Wi-Fi bandwidth ~18x')
    parser.add_argument('--zones-file', default=DEFAULT_ZONES_FILE,
                        help='Path to lab_zones.yaml')
    parser.add_argument('--model', default='',
                        help='Path to YOLOv8 .pt weights (auto-detects yolov8n.pt)')
    parser.add_argument('--webcam', type=int, default=-1,
                        help='Set >= 0 (e.g. --webcam 0) for offline webcam testing')
    parser.add_argument('--hold-sec', type=float, default=1.5)
    parser.add_argument('--cancel-hold-sec', type=float, default=0.8)
    parser.add_argument('--cooldown-sec', type=float, default=3.0)
    parser.add_argument('--min-det-conf', type=float, default=0.60)
    parser.add_argument('--min-track-conf', type=float, default=0.55)
    parser.add_argument('--hfov-deg', type=float, default=69.0)
    parser.add_argument('--vfov-deg', type=float, default=54.0)
    parser.add_argument('--reid-threshold', type=float, default=0.48)
    parser.add_argument('--conf', type=float, default=0.32)
    parser.add_argument('--imgsz', type=int, default=256,
                        help='YOLO inference image size (default: 256 for smooth 8-10 FPS on CPU)')
    parser.add_argument('--person-height-m', type=float, default=1.70)
    parser.add_argument('--flip-bearing', action='store_true')
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--no-gui', action='store_true')
    args, ros_args = parser.parse_known_args()

    if not os.path.exists(args.zones_file):
        print(f'[ERROR] Khong tim thay file khu vuc: {args.zones_file}', file=sys.stderr)
        sys.exit(1)

    rclpy.init(args=ros_args)
    node = RearCameraVisionNode(args)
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
