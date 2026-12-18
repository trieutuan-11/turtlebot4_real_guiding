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
    compare_appearance_detailed,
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
        self.reacquire_threshold = float(args.reacquire_threshold)
        self.reacquire_min_emb = float(args.reacquire_min_emb)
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
        self.anchor_feat = None
        self.last_target_cx = 0.5
        self.last_target_cy = 0.5
        self.last_target_box = None
        self.last_seen_time = 0.0
        self.target_was_absent = False
        self.reacquire_streak = 0
        self.reacquire_cand_cx = 0.5
        self.occluded_streak = 0
        self.last_crowd_mono = 0.0
        self.crowd_cooldown_sec = float(args.crowd_cooldown_sec)
        self.distractor_ttl_sec = float(args.distractor_ttl_sec)
        self.distractor_margin = float(args.distractor_margin)
        self.distractor_gallery = []
        self.ignored_hand_until = 0.0
        self.pending_lock_point = None
        self.pending_lock_center = False
        self.active_zone_name = ''
        self.last_detections = []
        self.last_yolo_mono = 0.0
        self.yolo_min_period_sec = 0.16
        self.last_matched_idx = None
        self.last_matched_sim = 0.0
        self.last_occluded = False
        self.last_in_crowd_guard = False
        self.last_payload = None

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
            self._clear_lock_state()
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

    def _run_yolo_people(self, frame: np.ndarray, use_deep: bool = True):
        img_h, img_w = frame.shape[:2]
        results = self.model.predict(
            frame, classes=[0], conf=self.conf_threshold, imgsz=self.yolo_imgsz, verbose=False
        )
        dets = []
        if results and results[0].boxes is not None:
            for b in results[0].boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                conf = float(b.conf[0].cpu().numpy())
                feat = extract_appearance_feature(frame, xyxy, use_deep=use_deep)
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

    def _clear_lock_state(self):
        self.locked = False
        self.target_feat = None
        self.anchor_feat = None
        self.last_target_box = None
        self.target_was_absent = False
        self.reacquire_streak = 0
        self.occluded_streak = 0
        self.last_crowd_mono = 0.0
        self.distractor_gallery = []
        self.ignored_hand_until = 0.0
        self.active_zone_name = ''
        self.last_matched_idx = None
        self.last_matched_sim = 0.0
        self.last_occluded = False
        self.last_in_crowd_guard = False
        self.last_yolo_mono = 0.0

    @staticmethod
    def _appearance_sim_detailed(ref_feat, det, img_h: int):
        if ref_feat is None or det is None:
            return 0.0, 0.0, 0.0, -1.0
        y1, y2 = det['box'][1], det['box'][3]
        bh = max(1.0, y2 - y1)
        top_clipped = y1 <= 10
        bottom_clipped = y2 >= (img_h - 12)
        # Only ignore pants when a short head/shoulders box peeks over the bottom edge;
        # full standing boxes (bh >= 45% frame height) still show thighs/pants cleanly!
        use_upper_only = bottom_clipped and (not top_clipped) and (bh < 0.45 * max(img_h, 1))
        return compare_appearance_detailed(ref_feat, det['feat'], upper_only=use_upper_only)

    @classmethod
    def _appearance_sim_to(cls, ref_feat, det, img_h: int) -> float:
        tot, _su, _sl, _emb = cls._appearance_sim_detailed(ref_feat, det, img_h)
        return tot

    def _target_similarity_detailed(self, det, img_h: int):
        tot_ema, su_ema, sl_ema, emb_ema = self._appearance_sim_detailed(self.target_feat, det, img_h)
        if self.anchor_feat is None:
            return tot_ema, su_ema, sl_ema, emb_ema
        tot_anc, su_anc, sl_anc, emb_anc = self._appearance_sim_detailed(self.anchor_feat, det, img_h)
        tot = 0.50 * tot_ema + 0.50 * tot_anc
        su = 0.50 * su_ema + 0.50 * su_anc
        sl = 0.50 * sl_ema + 0.50 * sl_anc
        emb = (0.50 * emb_ema + 0.50 * emb_anc) if (emb_ema >= 0.0 and emb_anc >= 0.0) else max(emb_ema, emb_anc)
        return tot, su, sl, emb

    def _target_similarity(self, det, img_h: int) -> float:
        tot, _su, _sl, _emb = self._target_similarity_detailed(det, img_h)
        return tot

    def _max_distractor_similarity(self, det, img_h: int) -> float:
        if not self.distractor_gallery:
            return 0.0
        return max(self._appearance_sim_to(g['feat'], det, img_h) for g in self.distractor_gallery)

    def _prune_distractor_gallery(self, now: float):
        self.distractor_gallery = [
            g for g in self.distractor_gallery
            if (now - g['last_seen']) <= self.distractor_ttl_sec
        ]

    def _update_distractor_gallery(self, detections, target_idx, target_sim: float, img_h: int, now: float):
        if target_idx is None or not detections:
            return
        tbox = detections[target_idx]['box']
        for j, det in enumerate(detections):
            if j == target_idx:
                continue
            if det['area'] < 1500.0:
                continue
            # Do not store blended patches when stranger overlaps target heavily
            if self._iou(tbox, det['box']) > 0.20:
                continue
            # Do not add near-identical outfits into negative gallery (prevents self-rejection later)
            sim_to_target = self._target_similarity(det, img_h)
            if sim_to_target >= min(0.65, max(0.55, target_sim - 0.08)):
                continue

            # Merge into existing stranger slot if similar, else append new slot
            best_g = None
            best_gsim = 0.0
            for g in self.distractor_gallery:
                gsim = self._appearance_sim_to(g['feat'], det, img_h)
                if gsim > best_gsim:
                    best_gsim = gsim
                    best_g = g
            if best_g is not None and best_gsim >= 0.62:
                best_g['feat'] = update_appearance_ema(best_g['feat'], det['feat'], alpha=0.05)
                best_g['last_seen'] = now
                best_g['cx'] = det['cx']
            else:
                self.distractor_gallery.append({
                    'feat': det['feat'],
                    'last_seen': now,
                    'cx': det['cx'],
                })
        # Keep only the 6 most recently observed strangers across the guiding session
        if len(self.distractor_gallery) > 6:
            self.distractor_gallery.sort(key=lambda g: g['last_seen'], reverse=True)
            self.distractor_gallery = self.distractor_gallery[:6]

    def _memorize_rejected_stranger(self, det, target_sim: float, img_h: int, now: float):
        """Remember a clearly different stranger who walked in while target was out of frame."""
        if det is None or det['area'] < 2500.0 or target_sim >= 0.54:
            return
        best_g = None
        best_gsim = 0.0
        for g in self.distractor_gallery:
            gsim = self._appearance_sim_to(g['feat'], det, img_h)
            if gsim > best_gsim:
                best_gsim = gsim
                best_g = g
        if best_g is not None and best_gsim >= 0.65:
            best_g['feat'] = update_appearance_ema(best_g['feat'], det['feat'], alpha=0.12)
            best_g['last_seen'] = now
            best_g['cx'] = det['cx']
        else:
            self.distractor_gallery.append({
                'feat': det['feat'],
                'last_seen': now,
                'cx': det['cx'],
            })
            if len(self.distractor_gallery) > 6:
                self.distractor_gallery.sort(key=lambda g: g['last_seen'], reverse=True)
                self.distractor_gallery = self.distractor_gallery[:6]

    @staticmethod
    def _point_in_expanded_box(px_norm: float, py_norm: float, box, img_w: int, img_h: int) -> bool:
        if box is None or img_w <= 0 or img_h <= 0:
            return False
        x1, y1, x2, y2 = box
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        # Allow slight horizontal reach & raised hand above shoulder while excluding adjacent strangers
        ex1 = max(0.0, (x1 - 0.22 * bw) / img_w)
        ex2 = min(1.0, (x2 + 0.22 * bw) / img_w)
        ey1 = max(0.0, (y1 - 0.18 * bh) / img_h)
        ey2 = min(1.0, (y2 + 0.06 * bh) / img_h)
        return (ex1 <= px_norm <= ex2) and (ey1 <= py_norm <= ey2)

    def _activate_lock(self, chosen, chosen_idx: int, detections, img_h: int, now: float, log_msg: str):
        self.locked = True
        self.lock_seq += 1
        self.target_feat = chosen['feat']
        self.anchor_feat = chosen['feat']
        self.last_target_cx = chosen['cx']
        self.last_target_cy = chosen['cy']
        self.last_target_box = list(chosen['box'])
        self.last_seen_time = now
        self.target_was_absent = False
        self.reacquire_streak = 0
        self.occluded_streak = 0
        self.distractor_gallery = []
        self.last_crowd_mono = now if len(detections) >= 2 else 0.0
        # Immediately memorize any bystander standing next to the user at lock time
        self._update_distractor_gallery(detections, chosen_idx, 1.0, img_h, now)
        self.get_logger().info(log_msg)

    def _lock_person_at(self, px: float, py: float, detections, img_w: int, img_h: int, now: float) -> bool:
        if not detections:
            return False
        chosen = None
        chosen_idx = -1
        best_score = 1e9
        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det['box']
            inside = (x1 / img_w <= px <= x2 / img_w) and (y1 / img_h <= py <= y2 / img_h)
            d_center = math.hypot(det['cx'] - px, det['cy'] - py)
            score = d_center - (1.0 if inside else 0.0)
            if score < best_score:
                best_score = score
                chosen = det
                chosen_idx = idx
        if chosen is None:
            return False
        self._activate_lock(
            chosen, chosen_idx, detections, img_h, now,
            '[RE-ID] DA KHOA MUC TIEU THANH CONG (Appearance + Anchor Locked)!',
        )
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

        # ---- 1. Time-gated YOLOv8n Person Re-ID (runs 100% of frames at <=6 Hz, no stale reuse/publish!) ----
        pending_lock = (self.pending_lock_point is not None) or self.pending_lock_center
        yolo_period = self.yolo_min_period_sec if self.locked else 0.35
        run_yolo = pending_lock or ((now - self.last_yolo_mono) >= yolo_period)
        force_publish = False

        if run_yolo:
            self.last_yolo_mono = now
            self.last_detections = self._run_yolo_people(frame, use_deep=(self.locked or pending_lock))
        detections = self.last_detections

        # Handle manual / remote lock requests
        if self.pending_lock_point is not None and detections:
            px, py = self.pending_lock_point
            if self._lock_person_at(px, py, detections, img_w, img_h, now):
                self.pending_lock_point = None
                force_publish = True
        elif self.pending_lock_center and detections:
            chosen_idx = min(
                range(len(detections)),
                key=lambda k: abs(detections[k]['cx'] - 0.5) - 0.15 * (detections[k]['area'] / (img_w * img_h)),
            )
            self._activate_lock(
                detections[chosen_idx], chosen_idx, detections, img_h, now,
                '[RE-ID] Da khoa muc tieu vao nguoi giua khung hinh!',
            )
            self.pending_lock_center = False
            force_publish = True

        # Match locked target ONLY on fresh YOLO frames (never forge last_seen_time on stale detections!)
        matched_idx = self.last_matched_idx
        matched_sim = self.last_matched_sim
        occluded = self.last_occluded
        in_crowd_guard = self.last_in_crowd_guard

        if run_yolo:
            self._prune_distractor_gallery(now)
            matched_idx = None
            matched_sim = 0.0
            occluded = False
            if self.locked and len(detections) >= 2:
                self.last_crowd_mono = now
            in_crowd_guard = (
                (len(detections) >= 2)
                or ((now - self.last_crowd_mono) <= self.crowd_cooldown_sec)
                or (self.occluded_streak > 0)
            )

            if self.locked and self.target_feat is not None and detections:
                dt_missing = now - self.last_seen_time
                needs_reacquire = self.target_was_absent or (dt_missing >= 0.65)
                scored = []
                for i, det in enumerate(detections):
                    app_sim, sim_u, sim_l, emb_sim = self._target_similarity_detailed(det, img_h)
                    stranger_sim = self._max_distractor_similarity(det, img_h)
                    dist_norm = math.hypot(det['cx'] - self.last_target_cx, det['cy'] - self.last_target_cy)
                    spatial_sim = max(0.0, 1.0 - dist_norm / (0.55 if dt_missing < 1.5 else 1.20))
                    # Penalize detections that match a memorized nearby stranger better than our target
                    stranger_pen = max(0.0, stranger_sim - app_sim) * 0.65 if stranger_sim >= 0.50 else 0.0
                    # Keep spatial continuity strictly as a gentle tie-breaker (<= 15%), never overriding appearance!
                    combined = (
                        (0.85 * app_sim + 0.15 * spatial_sim)
                        if (dt_missing < 1.5 and not self.target_was_absent)
                        else (0.95 * app_sim + 0.05 * spatial_sim)
                    ) - stranger_pen
                    scored.append((i, app_sim, sim_u, sim_l, emb_sim, stranger_sim, dist_norm, spatial_sim, combined))

                scored.sort(key=lambda x: x[8], reverse=True)
                best_i, best_app, best_su, best_sl, best_emb, best_stranger, best_dnorm, _best_sp, _best_comb = scored[0]
                best_det = detections[best_i]
                _b_rad, _b_off, best_coarse_dist = self._compute_bearing_and_dist(best_det['box'], img_w, img_h)

                # Treat a sudden large jump across the frame as a fresh re-acquisition too!
                if (not needs_reacquire) and best_dnorm >= 0.32:
                    needs_reacquire = True

                # Contextual top-1 vs top-2 margin guard (ONLY when re-acquiring OR 2 boxes are close/overlapping)
                ambiguous_rejected = False
                if len(scored) >= 2:
                    sec_i, sec_app = scored[1][0], scored[1][1]
                    sec_det = detections[sec_i]
                    boxes_close = (
                        self._iou(best_det['box'], sec_det['box']) > 0.10
                        or abs(best_det['cx'] - sec_det['cx']) < 0.15
                    )
                    if (needs_reacquire or boxes_close) and sec_app >= 0.45 and (best_app - sec_app) < 0.05:
                        ambiguous_rejected = True

                # Three-tier Re-ID threshold:
                #   1) RE-ACQUISITION (target had left frame / occluded / jump): STRICT (0.58)
                #   2) Crowd / within 5s crowd cooldown / larger move: STRICT (reid_threshold = 0.52)
                #   3) Smooth continuous solo tracking (dt < 0.65s, same spot < 0.22): gentle 0.46 (preserves backlit!)
                if needs_reacquire:
                    eff_thresh = max(self.reid_threshold, self.reacquire_threshold)
                elif in_crowd_guard or best_dnorm >= 0.22:
                    eff_thresh = self.reid_threshold
                else:
                    eff_thresh = min(self.reid_threshold, 0.46)

                # Negative Distractor Margin Rejection
                rejected_as_stranger = False
                if best_stranger >= 0.52:
                    margin_req = 0.04 if (len(detections) == 1 and in_crowd_guard) else self.distractor_margin
                    if best_stranger > best_app + margin_req:
                        rejected_as_stranger = True

                # Extra strict checks during re-acquisition after target exited / occlusion:
                reacquire_rejected = False
                if needs_reacquire:
                    if best_coarse_dist > 3.6 or best_det['area'] < 2800.0:
                        reacquire_rejected = True
                    if best_emb >= 0.0 and best_emb < self.reacquire_min_emb:
                        reacquire_rejected = True
                    bh_best = best_det['box'][3] - best_det['box'][1]
                    if bh_best >= 0.45 * img_h and min(best_su, best_sl) < 0.40:
                        reacquire_rejected = True

                candidate_passes_raw = (
                    best_i is not None
                    and best_app >= eff_thresh
                    and (not rejected_as_stranger)
                    and (not reacquire_rejected)
                    and (not ambiguous_rejected)
                )

                # Separate reacquire confirmation pending from true occlusion failure!
                reacquire_pending = False
                if candidate_passes_raw and needs_reacquire:
                    if abs(best_det['cx'] - self.reacquire_cand_cx) <= 0.22:
                        self.reacquire_streak += 1
                    else:
                        self.reacquire_streak = 1
                    self.reacquire_cand_cx = best_det['cx']
                    if self.reacquire_streak < 2:
                        reacquire_pending = True
                elif not candidate_passes_raw:
                    self.reacquire_streak = 0

                if candidate_passes_raw and (not reacquire_pending):
                    matched_idx = best_i
                    matched_sim = best_app
                    self.occluded_streak = 0
                    self.target_was_absent = False
                    self.reacquire_streak = 0
                    chosen = detections[best_i]
                    self.last_target_cx = chosen['cx']
                    self.last_target_cy = chosen['cy']
                    self.last_target_box = list(chosen['box'])
                    self.last_seen_time = now
                    overlaps_other = any(
                        j != best_i and self._iou(chosen['box'], other['box']) > 0.15
                        for j, other in enumerate(detections)
                    )
                    chosen_top_clipped = chosen['box'][1] <= 10
                    chosen_bottom_clipped = chosen['box'][3] >= (img_h - 12)
                    tot_anc = self._appearance_sim_to(self.anchor_feat, chosen, img_h) if self.anchor_feat is not None else best_app
                    # Gently adapt appearance EMA ONLY when truly alone, anchored (>= 0.50), confident (>= 0.62)
                    if (
                        (not in_crowd_guard)
                        and (not needs_reacquire)
                        and len(detections) == 1
                        and best_app >= 0.62
                        and tot_anc >= 0.50
                        and (not overlaps_other)
                        and (not chosen_top_clipped)
                    ):
                        self.target_feat = update_appearance_ema(
                            self.target_feat, chosen['feat'], alpha=0.04, update_lower=(not chosen_bottom_clipped)
                        )
                    if len(detections) >= 2 and matched_sim >= 0.62:
                        self._update_distractor_gallery(detections, matched_idx, matched_sim, img_h, now)
                elif reacquire_pending:
                    # Frame #1 of valid re-acquisition: wait for frame #2 WITHOUT incrementing occluded_streak!
                    matched_idx = None
                    matched_sim = best_app
                    occluded = False
                else:
                    self.occluded_streak += 1
                    if self.occluded_streak >= 2:
                        # Target lost behind stranger/crowd -> require strict re-acquisition when returning!
                        self.target_was_absent = True
                    req_streak = 2 if (rejected_as_stranger or ambiguous_rejected or needs_reacquire) else 3
                    occluded = (self.occluded_streak >= req_streak)
                    if occluded:
                        self.last_crowd_mono = now
                    matched_sim = best_app
            else:
                self.occluded_streak = 0
                self.reacquire_streak = 0
                if self.locked and (not detections):
                    self.target_was_absent = True

            self.last_matched_idx = matched_idx
            self.last_matched_sim = matched_sim
            self.last_occluded = occluded
            self.last_in_crowd_guard = in_crowd_guard

        # ---- 2. Smart-scheduled MediaPipe Hands (TARGET-GATED when locked so strangers cannot cancel/hijack!) ----
        run_hands = (not self.locked) or (self.frame_idx % 3 == 0)
        if run_hands:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.hands.process(rgb)
            self.last_hands_res = res
            if res.multi_hand_landmarks:
                total = 0
                centers = []
                ignored_any = False
                # Determine allowed gesture box when locked: MUST belong to the visibly tracked TARGET
                target_box_active = None
                if self.locked:
                    if matched_idx is not None:
                        target_box_active = detections[matched_idx]['box']
                    elif self.last_target_box is not None and (now - self.last_seen_time) <= 1.0 and (not occluded):
                        target_box_active = self.last_target_box

                for hl in res.multi_hand_landmarks:
                    hx, hy = hl.landmark[9].x, hl.landmark[9].y
                    if self.locked:
                        if target_box_active is None or (not self._point_in_expanded_box(hx, hy, target_box_active, img_w, img_h)):
                            ignored_any = True
                            continue
                    total += count_fingers_single_hand(hl)
                    centers.append((hx, hy))

                if centers:
                    self.last_total_fingers = total
                    self.last_hand_centers = centers
                else:
                    self.last_total_fingers = None
                    self.last_hand_centers = []
                    if ignored_any:
                        self.ignored_hand_until = now + 1.5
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
                        # Same-frame lock when unlocked (or locked target selected a new zone)
                        if self.pending_lock_point is not None:
                            if (not run_yolo) or (not detections) or (detections[0]['feat'].get('emb') is None):
                                detections = self._run_yolo_people(frame, use_deep=True)
                                self.last_detections = detections
                                self.last_yolo_mono = now
                            if detections:
                                px, py = self.pending_lock_point
                                if self._lock_person_at(px, py, detections, img_w, img_h, now):
                                    self.pending_lock_point = None
                                    # Reflect newly locked person immediately on this frame
                                    matched_idx = min(
                                        range(len(detections)),
                                        key=lambda k: math.hypot(detections[k]['cx'] - self.last_target_cx, detections[k]['cy'] - self.last_target_cy),
                                    )
                                    matched_sim = 1.0
                                    occluded = False
                                    self.last_matched_idx = matched_idx
                                    self.last_matched_sim = matched_sim
                                    self.last_occluded = occluded
                                    force_publish = True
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

        # ---- 3. Publish /camera_reid/target ONLY on fresh YOLO frames (or lock change) ----
        if run_yolo or force_publish or self.last_payload is None:
            visible = matched_idx is not None
            bearing_base, bearing_offset, coarse_dist = math.pi, 0.0, 0.0
            if visible and detections and matched_idx < len(detections):
                bearing_base, bearing_offset, coarse_dist = self._compute_bearing_and_dist(
                    detections[matched_idx]['box'], img_w, img_h
                )

            distractors_payload = []
            if self.locked and detections:
                for j, det in enumerate(detections):
                    if j == matched_idx:
                        continue
                    d_bear, _d_off, d_dist = self._compute_bearing_and_dist(det['box'], img_w, img_h)
                    distractors_payload.append({
                        'bearing_base_rad': round(d_bear, 4),
                        'coarse_dist_m': round(d_dist, 3),
                    })

            payload = {
                'locked': self.locked,
                'lock_seq': self.lock_seq,
                'visible': visible,
                'occluded': occluded,
                'crowd_guard': bool(in_crowd_guard),
                'bearing_base_rad': round(bearing_base, 4),
                'bearing_offset_rear_rad': round(bearing_offset, 4),
                'coarse_dist_m': round(coarse_dist, 3),
                'appearance_sim': round(matched_sim, 3),
                'num_people': len(detections),
                'distractors': distractors_payload,
                'last_cx_norm': round(self.last_target_cx, 4),
                'timestamp': round(time.time(), 3),
            }
            self.last_payload = payload
            out = String()
            out.data = json.dumps(payload)
            self.pub_target.publish(out)
        else:
            payload = self.last_payload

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
                    self._clear_lock_state()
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
                sim_p = self._target_similarity(det, h) if self.locked else 0.0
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
        elif now < self.ignored_hand_until:
            cv2.putText(frame, 'Bo qua cu chi tu nguoi la (ngoai vung TARGET)', (bx1 + 6, by2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 180, 255), 1, cv2.LINE_AA)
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
    parser.add_argument('--reid-threshold', type=float, default=0.52)
    parser.add_argument('--reacquire-threshold', type=float, default=0.58,
                        help='Strict Re-ID threshold required when re-acquiring after target exited camera frame (default: 0.58)')
    parser.add_argument('--reacquire-min-emb', type=float, default=0.55,
                        help='Min MobileNetV3 deep embedding cosine similarity required to re-acquire after absence (default: 0.55)')
    parser.add_argument('--crowd-cooldown-sec', type=float, default=5.0,
                        help='Keep strict Re-ID threshold for N seconds after seeing >=2 people (default: 5.0)')
    parser.add_argument('--distractor-ttl-sec', type=float, default=25.0,
                        help='Seconds to remember a nearby stranger appearance for negative Re-ID rejection (default: 25.0)')
    parser.add_argument('--distractor-margin', type=float, default=0.05,
                        help='Reject match when memorized stranger similarity exceeds target similarity by this margin (default: 0.05)')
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
