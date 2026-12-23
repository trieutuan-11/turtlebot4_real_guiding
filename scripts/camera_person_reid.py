#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Block 2A — Rear Camera Person Detection & Appearance Re-ID Target Locker (TurtleBot 4).

Uses YOLOv8n (person class) + 2-region HSV Appearance Histogram (upper/lower clothing)
to lock onto the specific user being guided, distinguish them from passersby in a crowd,
survive short occlusions, and output the target's horizontal bearing in robot `base_link`
for Camera-Guided LiDAR Fusion (Block 2B).

Target locking triggers:
  1) Automatic: listens to /gesture_zone/event from Block 1 (locks onto the person
     whose bounding box contains/is closest to the hand that gave the gesture).
  2) Manual (for quick standalone testing):
     - Press 'l' to lock onto the center-most person
     - Left-click directly on any person in the OpenCV window to lock onto them
     - Press 'u' to unlock

Publishes:
  - /camera_reid/target      (std_msgs/String, JSON) : bearing_base_rad, coarse_dist_m,
                                                       locked, visible, occluded, similarity
  - /camera_reid/debug_image (sensor_msgs/Image)     : annotated BGR frame
"""

import argparse
import array
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


DEFAULT_CAMERA_TOPIC = '/oakd/rgb/preview/image_raw'
REPO_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DEFAULT_YOLO_CANDIDATES = [
    os.path.join(REPO_DIR, 'yolov8n.pt'),
    os.path.expanduser('~/workspaces/turtlebot4_ws/yolov8n.pt'),
    os.path.expanduser('~/Turtlebot4/yolov8n.pt'),
    'yolov8n.pt',
]

# Lazy-loaded lightweight MobileNetV3-Small deep visual embedding (7-12ms on CPU)
# Helps separate people wearing similar-colored jackets (e.g. two black jackets!)
_DEEP_REID_INITIALIZED = False
_DEEP_REID_NET = None
_DEEP_REID_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_DEEP_REID_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _get_deep_reid_net():
    global _DEEP_REID_INITIALIZED, _DEEP_REID_NET
    if _DEEP_REID_INITIALIZED:
        return _DEEP_REID_NET
    _DEEP_REID_INITIALIZED = True
    try:
        import torch
        import torchvision.models as tv_models
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT
        net = tv_models.mobilenet_v3_small(weights=weights)
        net.classifier = torch.nn.Identity()
        net.eval()
        _DEEP_REID_NET = (torch, net)
    except Exception:
        _DEEP_REID_NET = None
    return _DEEP_REID_NET


def extract_deep_embeddings_batch(frame_bgr: np.ndarray, boxes):
    """Extract L2-normalized 576-d MobileNetV3-Small embeddings for multiple boxes in ONE batched pass."""
    if not boxes:
        return []
    pair = _get_deep_reid_net()
    if pair is None:
        return [None] * len(boxes)
    torch_mod, net = pair
    h_img, w_img = frame_bgr.shape[:2]
    min_bw = max(10, int(round(0.032 * w_img)))
    min_bh = max(16, int(round(0.048 * h_img)))

    valid_idx = []
    tensors = []
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if (x2 - x1) < min_bw or (y2 - y1) < min_bh:
            continue
        crop = frame_bgr[y1:y2, x1:x2]
        rgb = cv2.cvtColor(cv2.resize(crop, (80, 160), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - _DEEP_REID_MEAN) / _DEEP_REID_STD
        valid_idx.append(idx)
        tensors.append(arr)

    out = [None] * len(boxes)
    if not tensors:
        return out

    batch = np.stack(tensors, axis=0)
    with torch_mod.no_grad():
        vecs = net(torch_mod.from_numpy(batch)).numpy().astype(np.float32)

    for k, orig_idx in enumerate(valid_idx):
        vec = vecs[k]
        norm = float(np.linalg.norm(vec))
        if norm >= 1e-8:
            out[orig_idx] = vec / norm
    return out


def extract_deep_embedding(frame_bgr: np.ndarray, box):
    """Extract L2-normalized 576-d MobileNetV3-Small embedding (~7ms CPU); returns None if unavailable."""
    res = extract_deep_embeddings_batch(frame_bgr, [box])
    return res[0] if res else None


def normalize_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def image_msg_to_bgr(msg: Image):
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


def bgr_to_image_msg(frame: np.ndarray, stamp, frame_id: str = 'oakd_rgb_camera_optical_frame') -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = frame.shape[1] * 3
    buf = array.array('B')
    buf.frombytes(np.ascontiguousarray(frame).tobytes())
    msg._data = buf
    return msg


def extract_appearance_feature(frame_bgr: np.ndarray, box, use_deep: bool = True, precomputed_emb=None):
    """
    Extract illumination- & outfit-discriminative 2-part appearance descriptor (torso + legs):
      - CIE Lab (a*, b*) chrominance histogram
      - CIE Lab L* lightness histogram + mean (separates black vs gray vs white clothing!)
      - HSV Saturation histogram
      - Upper-vs-lower lightness contrast (e.g. dark jacket + light jeans vs all-black outfit)
      - Optional lightweight MobileNetV3-Small visual embedding (~7ms CPU) for texture/identity
    Automatically adjusts vertical torso/pants crops for TurtleBot 4's low rear camera.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    bw, bh = x2 - x1, y2 - y1
    min_bw = max(10, int(round(0.032 * w_img)))
    min_bh = max(16, int(round(0.048 * h_img)))
    if bw < min_bw or bh < min_bh:
        return None

    # Inner core horizontally (20%..80%) avoids background walls on sides
    cx1 = x1 + int(0.20 * bw)
    cx2 = x1 + int(0.80 * bw)

    # Low-mounted TurtleBot 4 camera: head occupies top ~32% unless cropped off top edge.
    top_clipped = (y1 <= max(4, int(round(0.02 * h_img))))
    bottom_clipped = (y2 >= h_img - max(5, int(round(0.024 * h_img))))
    if top_clipped and bottom_clipped:
        uy1 = y1 + int(0.05 * bh)
        uy2 = y1 + int(0.42 * bh)
        ly1 = y1 + int(0.52 * bh)
        ly2 = y1 + int(0.94 * bh)
    elif top_clipped:
        uy1 = y1 + int(0.14 * bh)
        uy2 = y1 + int(0.54 * bh)
        ly1 = y1 + int(0.58 * bh)
        ly2 = y1 + int(0.95 * bh)
    else:
        uy1 = y1 + int(0.32 * bh)
        uy2 = y1 + int(0.68 * bh)
        ly1 = y1 + int(0.72 * bh)
        ly2 = y1 + int(0.96 * bh)

    upper = frame_bgr[uy1:uy2, cx1:cx2]
    lower = frame_bgr[ly1:ly2, cx1:cx2]
    if upper.size == 0 or lower.size == 0:
        return None

    def _desc(patch):
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
        h_ab = cv2.calcHist([lab], [1, 2], None, [20, 20], [70, 210, 70, 210])
        cv2.normalize(h_ab, h_ab, alpha=1.0, norm_type=cv2.NORM_L1)
        h_l = cv2.calcHist([lab], [0], None, [16], [0, 256])
        cv2.normalize(h_l, h_l, alpha=1.0, norm_type=cv2.NORM_L1)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_s = cv2.calcHist([hsv], [1], None, [12], [0, 256])
        cv2.normalize(h_s, h_s, alpha=1.0, norm_type=cv2.NORM_L1)
        l_mean = float(np.mean(lab[:, :, 0])) / 255.0
        return h_ab.astype(np.float32), h_s.astype(np.float32), h_l.astype(np.float32), l_mean

    u_ab, u_s, u_lh, u_l = _desc(upper)
    l_ab, l_s, l_lh, l_l = _desc(lower)
    if precomputed_emb is not None:
        emb = precomputed_emb
    else:
        emb = extract_deep_embedding(frame_bgr, (x1, y1, x2, y2)) if use_deep else None

    return {
        'upper': u_ab,
        'lower': l_ab,
        'u_sat': u_s,
        'l_sat': l_s,
        'u_lhist': u_lh,
        'l_lhist': l_lh,
        'u_val': u_l,
        'l_val': l_l,
        'emb': emb,
    }


def compare_appearance_detailed(feat_a, feat_b, upper_only: bool = False):
    """Return (total_sim, upper_sim, lower_sim, emb_sim) all in [0.0, 1.0]."""
    if feat_a is None or feat_b is None:
        return 0.0, 0.0, 0.0, 0.0

    def _part(ab_a, s_a, lh_a, l_a, ab_b, s_b, lh_b, l_b):
        sim_ab = 1.0 - float(cv2.compareHist(ab_a, ab_b, cv2.HISTCMP_BHATTACHARYYA))
        sim_s = 1.0 - float(cv2.compareHist(s_a, s_b, cv2.HISTCMP_BHATTACHARYYA))
        sim_l = 1.0 - abs(l_a - l_b)
        if lh_a is not None and lh_b is not None:
            sim_lh = 1.0 - float(cv2.compareHist(lh_a, lh_b, cv2.HISTCMP_BHATTACHARYYA))
            return max(0.0, min(1.0, 0.42 * sim_ab + 0.16 * sim_s + 0.28 * sim_lh + 0.14 * sim_l))
        return max(0.0, min(1.0, 0.65 * sim_ab + 0.25 * sim_s + 0.10 * sim_l))

    sim_u = _part(
        feat_a['upper'], feat_a['u_sat'], feat_a.get('u_lhist'), feat_a['u_val'],
        feat_b['upper'], feat_b['u_sat'], feat_b.get('u_lhist'), feat_b['u_val'],
    )
    sim_l = _part(
        feat_a['lower'], feat_a['l_sat'], feat_a.get('l_lhist'), feat_a['l_val'],
        feat_b['lower'], feat_b['l_sat'], feat_b.get('l_lhist'), feat_b['l_val'],
    )
    # Upper-vs-lower lightness contrast catches dark-top+light-pants vs all-dark outfits
    c_a = feat_a['l_val'] - feat_a['u_val']
    c_b = feat_b['l_val'] - feat_b['u_val']
    sim_contrast = max(0.0, 1.0 - abs(c_a - c_b) * 1.6)

    if upper_only:
        color_sim = sim_u
    else:
        # Part-mismatch sensitive: strongly penalizes if EITHER upper OR lower clearly differs
        color_sim = max(0.0, min(1.0, 0.40 * sim_u + 0.35 * sim_l + 0.15 * min(sim_u, sim_l) + 0.10 * sim_contrast))

    emb_a = feat_a.get('emb')
    emb_b = feat_b.get('emb')
    if emb_a is not None and emb_b is not None:
        emb_sim = max(0.0, min(1.0, float(np.dot(emb_a, emb_b))))
        total = max(0.0, min(1.0, 0.55 * color_sim + 0.45 * emb_sim))
    else:
        emb_sim = -1.0
        total = color_sim
    return total, sim_u, sim_l, emb_sim


def compare_appearance(feat_a, feat_b, upper_only: bool = False) -> float:
    """Return similarity in [0.0, 1.0] (1.0 = identical clothing appearance)."""
    total, _su, _sl, _emb = compare_appearance_detailed(feat_a, feat_b, upper_only=upper_only)
    return total


def update_appearance_ema(ref, cur, alpha: float = 0.06, update_lower: bool = True):
    if ref is None or cur is None:
        return ref
    u = (1.0 - alpha) * ref['upper'] + alpha * cur['upper']
    us = (1.0 - alpha) * ref['u_sat'] + alpha * cur['u_sat']
    cv2.normalize(u, u, alpha=1.0, norm_type=cv2.NORM_L1)
    cv2.normalize(us, us, alpha=1.0, norm_type=cv2.NORM_L1)

    ulh = ref.get('u_lhist')
    if ulh is not None and cur.get('u_lhist') is not None:
        ulh = (1.0 - alpha) * ulh + alpha * cur['u_lhist']
        cv2.normalize(ulh, ulh, alpha=1.0, norm_type=cv2.NORM_L1)
        ulh = ulh.astype(np.float32)

    if update_lower:
        l = (1.0 - alpha) * ref['lower'] + alpha * cur['lower']
        ls = (1.0 - alpha) * ref['l_sat'] + alpha * cur['l_sat']
        cv2.normalize(l, l, alpha=1.0, norm_type=cv2.NORM_L1)
        cv2.normalize(ls, ls, alpha=1.0, norm_type=cv2.NORM_L1)
        l_val = (1.0 - alpha) * ref['l_val'] + alpha * cur['l_val']
        llh = ref.get('l_lhist')
        if llh is not None and cur.get('l_lhist') is not None:
            llh = (1.0 - alpha) * llh + alpha * cur['l_lhist']
            cv2.normalize(llh, llh, alpha=1.0, norm_type=cv2.NORM_L1)
            llh = llh.astype(np.float32)
    else:
        l = ref['lower']
        ls = ref['l_sat']
        l_val = ref['l_val']
        llh = ref.get('l_lhist')

    emb = ref.get('emb')
    if emb is not None and cur.get('emb') is not None:
        emb_new = (1.0 - alpha) * emb + alpha * cur['emb']
        nrm = float(np.linalg.norm(emb_new))
        emb = (emb_new / nrm).astype(np.float32) if nrm > 1e-8 else emb

    return {
        'upper': u.astype(np.float32),
        'lower': l.astype(np.float32),
        'u_sat': us.astype(np.float32),
        'l_sat': ls.astype(np.float32),
        'u_lhist': ulh,
        'l_lhist': llh,
        'u_val': (1.0 - alpha) * ref['u_val'] + alpha * cur['u_val'],
        'l_val': l_val,
        'emb': emb,
    }


def resolve_yolo_path(requested: str) -> str:
    if requested and os.path.exists(requested):
        return requested
    for path in DEFAULT_YOLO_CANDIDATES:
        if os.path.exists(path):
            return path
    return requested or 'yolov8n.pt'


class CameraPersonReID(Node):
    def __init__(self, args):
        super().__init__('camera_person_reid')
        self.args = args
        self.hfov_rad = math.radians(float(args.hfov_deg))
        self.vfov_rad = math.radians(float(args.vfov_deg))
        self.flip_bearing = bool(args.flip_bearing)
        self.mirror = bool(args.mirror)
        self.show_window = not bool(args.no_gui)
        self.reid_threshold = float(args.reid_threshold)
        self.conf_threshold = float(args.conf)
        self.person_height_m = float(args.person_height_m)

        model_path = resolve_yolo_path(args.model)
        self.get_logger().info(f'Dang tai mo hinh YOLOv8: {model_path} ...')
        self.model = YOLO(model_path)
        self.get_logger().info('YOLOv8 san sang (chi phat hien nguoi - class 0).')

        # Target Re-ID state
        self.locked = False
        self.target_feat = None
        self.last_target_cx = 0.5       # normalized [0..1]
        self.last_target_cy = 0.5
        self.last_target_box = None
        self.last_seen_time = 0.0
        self.last_sim = 0.0
        self.pending_lock_point = None  # (norm_x, norm_y) from gesture event or mouse click
        self.pending_lock_center = False
        self.active_zone_name = ''

        # Latest frame & click state
        self.latest_frame = None
        self.latest_stamp = None
        self.last_frame_rx_mono = 0.0
        self.last_display_size = (640, 480)
        self.fps = 0.0
        self._fps_t0 = time.monotonic()
        self._fps_n = 0

        # Publishers
        self.pub_target = self.create_publisher(String, '/camera_reid/target', 10)
        self.pub_debug = self.create_publisher(Image, '/camera_reid/debug_image', 5)

        # Subscribe to Block 1 gesture event for automatic Target Locking
        self.sub_gesture = self.create_subscription(
            String, '/gesture_zone/event', self._on_gesture_event, 10
        )

        # Video source (OAK-D ROS topic OR local webcam)
        self.cap = None
        if args.webcam >= 0:
            self.cap = cv2.VideoCapture(args.webcam)
            if not self.cap.isOpened():
                raise RuntimeError(f'Khong mo duoc webcam index {args.webcam}')
            self.get_logger().info(f'Dang test Re-ID bang WEBCAM index {args.webcam}.')
            self.timer = self.create_timer(1.0 / 20.0, self._on_webcam_timer)
        else:
            cam_qos = QoSProfile(
                depth=5,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            )
            self.sub_img = self.create_subscription(
                Image, args.camera_topic, self._on_ros_image, cam_qos
            )
            self.get_logger().info(f'Dang nghe camera sau tai topic: {args.camera_topic}')
            self.timer = self.create_timer(1.0 / 20.0, self._on_ros_timer)

        if self.show_window:
            cv2.namedWindow('TurtleBot4 Camera Re-ID (Block 2A)')
            cv2.setMouseCallback('TurtleBot4 Camera Re-ID (Block 2A)', self._on_mouse_click)

        print('\n========== BLOCK 2A: CAMERA PERSON RE-ID ==========', flush=True)
        print('  Tu dong khoa muc tieu khi Khoi 1 chot cu chi tay (/gesture_zone/event).', flush=True)
        print('  Dieu khien thu cong tren cua so anh:', flush=True)
        print('    [Click chuot trai vao nguoi] : Khoa muc tieu vao dung nguoi do', flush=True)
        print('    [l] Khoa nguoi giua khung    | [u] Mo khoa (unlock)', flush=True)
        print('    [m] Lat guong                | [q] Thoat', flush=True)
        print('===================================================\n', flush=True)

    def _on_mouse_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            w, h = self.last_display_size
            if w > 0 and h > 0:
                self.pending_lock_point = (x / float(w), y / float(h))
                self.get_logger().info(f'[MANUAL] Yeu cau khoa nguoi tai diem ({x}, {y})')

    def _on_gesture_event(self, msg: String):
        try:
            evt = json.loads(msg.data)
        except Exception:
            return
        action = evt.get('action', '')
        if action == 'goto_zone':
            hx = float(evt.get('hand_cx_norm', 0.5))
            hy = float(evt.get('hand_cy_norm', 0.5))
            self.active_zone_name = str(evt.get('zone_name', evt.get('zone_key', '')))
            self.pending_lock_point = (hx, hy)
            self.get_logger().info(
                f"[RE-ID] Nhan cu chi chon '{self.active_zone_name}' -> Tu dong khoa nguoi tai tay ({hx:.2f}, {hy:.2f})"
            )
        elif action == 'cancel':
            self.active_zone_name = ''
            self.get_logger().info('[RE-ID] Nhan lenh cancel tu Khoi 1 (giu khoa Re-ID; nhan u neu muon mo khoa).')

    def _on_ros_image(self, msg: Image):
        try:
            self.latest_frame = image_msg_to_bgr(msg)
            self.latest_stamp = msg.header.stamp
            self.last_frame_rx_mono = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f'Loi decode anh camera: {exc}', throttle_duration_sec=5.0)

    def _on_webcam_timer(self):
        ok, frame = self.cap.read()
        if ok:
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
                    cv2.imshow('TurtleBot4 Camera Re-ID (Block 2A)', blank)
                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    rclpy.shutdown()
            return
        frame = self.latest_frame
        self.latest_frame = None
        self.process_frame(frame)

    def _compute_bearing_and_dist(self, box, img_w: int, img_h: int):
        """
        Convert person bounding box in REAR-FACING camera image to:
          - bearing_base_rad: angle in robot base_link frame (pi = directly behind)
          - bearing_offset_rear_rad: signed offset from straight-behind (-right, +left in image)
          - coarse_dist_m: rough pinhole distance estimate (soft cue for LiDAR tie-breaking)
        Right-hand rule verification for rear-facing camera on TurtleBot 4:
          - Camera faces -X (base_link yaw = pi).
          - Right side of rear camera image (u > 0.5) is robot's LEFT (+Y, base_link angle < +pi).
          - Left side of rear camera image (u < 0.5) is robot's RIGHT (-Y, base_link angle > -pi).
          => bearing_base_rad = normalize_angle(pi - (u - 0.5) * hfov_rad)
        """
        x1, y1, x2, y2 = box
        cx_norm = 0.5 * (x1 + x2) / max(img_w, 1)
        du = cx_norm - 0.5
        offset = -du * self.hfov_rad
        if self.flip_bearing:
            offset = -offset
        bearing_base = normalize_angle(math.pi + offset)

        # Rough distance estimate from visible bbox height (clamped to sensible range)
        bh_frac = max(0.08, (y2 - y1) / max(img_h, 1))
        focal_frac = 0.5 / math.tan(0.5 * self.vfov_rad)
        # If person is close and clipped at top/bottom, bbox height underestimates true height
        clipped = (y1 <= 4) or (y2 >= img_h - 4)
        eff_h = self.person_height_m * (0.65 if clipped else 1.0)
        coarse_dist = max(0.4, min(6.0, (eff_h * focal_frac) / bh_frac))
        return bearing_base, offset, coarse_dist

    def process_frame(self, frame: np.ndarray):
        now = time.monotonic()
        self._fps_n += 1
        if now - self._fps_t0 >= 1.0:
            self.fps = self._fps_n / (now - self._fps_t0)
            self._fps_t0 = now
            self._fps_n = 0

        h0, w0 = frame.shape[:2]
        if w0 < 640:
            scale = 640.0 / float(w0)
            frame = cv2.resize(frame, (640, int(round(h0 * scale))), interpolation=cv2.INTER_LINEAR)

        if self.mirror:
            frame = cv2.flip(frame, 1)

        img_h, img_w = frame.shape[:2]
        self.last_display_size = (img_w, img_h)

        # 1. Run YOLOv8 person detection (class 0 only)
        results = self.model.predict(
            frame, classes=[0], conf=self.conf_threshold, imgsz=320, verbose=False
        )
        detections = []
        if results and results[0].boxes is not None:
            for b in results[0].boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                conf = float(b.conf[0].cpu().numpy())
                feat = extract_appearance_feature(frame, xyxy)
                if feat is None:
                    continue
                x1, y1, x2, y2 = xyxy
                cx = 0.5 * (x1 + x2) / img_w
                cy = 0.5 * (y1 + y2) / img_h
                detections.append({
                    'box': xyxy,
                    'conf': conf,
                    'feat': feat,
                    'cx': cx,
                    'cy': cy,
                    'area': (x2 - x1) * (y2 - y1),
                })

        # 2. Handle pending lock requests (from Block 1 hand gesture or manual click / 'l' key)
        if self.pending_lock_point is not None and detections:
            px, py = self.pending_lock_point
            # Prefer a person box that contains (px, py); else nearest box center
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
            if chosen is not None:
                self.locked = True
                self.target_feat = chosen['feat']
                self.last_target_cx = chosen['cx']
                self.last_target_cy = chosen['cy']
                self.last_target_box = chosen['box']
                self.last_seen_time = now
                self.last_sim = 1.0
                self.pending_lock_point = None
                self.get_logger().info('[RE-ID] DA KHOA MUC TIEU THANH CONG (Appearance Locked)!')

        elif self.pending_lock_center and detections:
            # Lock onto person closest to image horizontal center & largest
            chosen = min(detections, key=lambda d: abs(d['cx'] - 0.5) - 0.15 * (d['area'] / (img_w * img_h)))
            self.locked = True
            self.target_feat = chosen['feat']
            self.last_target_cx = chosen['cx']
            self.last_target_cy = chosen['cy']
            self.last_target_box = chosen['box']
            self.last_seen_time = now
            self.last_sim = 1.0
            self.pending_lock_center = False
            self.get_logger().info('[RE-ID] Da khoa muc tieu vao nguoi o giua khung hinh!')

        # 3. Match locked target among detected people using Appearance + Spatial Continuity
        matched_idx = None
        matched_sim = 0.0
        occluded = False

        if self.locked and self.target_feat is not None and detections:
            dt_missing = now - self.last_seen_time
            best_combined = -1.0
            best_i = None
            best_app = 0.0

            for i, det in enumerate(detections):
                app_sim = compare_appearance(self.target_feat, det['feat'])
                dist_norm = math.hypot(det['cx'] - self.last_target_cx, det['cy'] - self.last_target_cy)
                # Spatial continuity matters when target was seen recently; relax if re-entering after occlusion
                spatial_sim = max(0.0, 1.0 - dist_norm / (0.45 if dt_missing < 1.0 else 1.20))
                combined = 0.70 * app_sim + 0.30 * spatial_sim if dt_missing < 1.0 else 0.85 * app_sim + 0.15 * spatial_sim
                if combined > best_combined:
                    best_combined = combined
                    best_i = i
                    best_app = app_sim

            # Accept ONLY if appearance similarity passes threshold (prevents jumping onto a crossing passerby!)
            if best_i is not None and best_app >= self.reid_threshold:
                matched_idx = best_i
                matched_sim = best_app
                chosen = detections[best_i]
                self.last_target_cx = chosen['cx']
                self.last_target_cy = chosen['cy']
                self.last_target_box = chosen['box']
                self.last_seen_time = now
                self.last_sim = best_app

                # Only adapt reference appearance slowly if match is strong AND no other person overlaps heavily
                overlaps_other = False
                for j, other in enumerate(detections):
                    if j == best_i:
                        continue
                    if self._iou(chosen['box'], other['box']) > 0.15:
                        overlaps_other = True
                        break
                if best_app >= 0.72 and not overlaps_other:
                    self.target_feat = update_appearance_ema(self.target_feat, chosen['feat'], alpha=0.06)
            else:
                # People are in frame, but none match target clothing -> passerby blocking / occlusion!
                occluded = True
                matched_sim = best_app
        elif self.locked and not detections:
            # No people visible at all (e.g. robot turning 90 deg corner or person lagged behind)
            occluded = False

        # 4. Build & publish /camera_reid/target payload
        visible = matched_idx is not None
        bearing_base = math.pi
        bearing_offset = 0.0
        coarse_dist = 0.0
        if visible:
            bearing_base, bearing_offset, coarse_dist = self._compute_bearing_and_dist(
                detections[matched_idx]['box'], img_w, img_h
            )

        payload = {
            'locked': self.locked,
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

        # 5. Draw visualization
        self._draw_overlay(frame, detections, matched_idx, payload)
        stamp = self.latest_stamp if self.latest_stamp is not None else self.get_clock().now().to_msg()
        self.pub_debug.publish(bgr_to_image_msg(frame, stamp))

        if self.show_window:
            cv2.imshow('TurtleBot4 Camera Re-ID (Block 2A)', frame)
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
            elif key == ord('m'):
                self.mirror = not self.mirror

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

    def _draw_overlay(self, frame, detections, matched_idx, payload):
        h, w = frame.shape[:2]
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in det['box']]
            if i == matched_idx:
                color = (0, 235, 80)
                deg = math.degrees(payload['bearing_offset_rear_rad'])
                label = f"TARGET | sim={payload['appearance_sim']:.2f} | {deg:+.1f}deg | ~{payload['coarse_dist_m']:.1f}m"
                thick = 3
            else:
                color = (0, 175, 255) if self.locked else (200, 200, 200)
                sim_p = compare_appearance(self.target_feat, det['feat']) if self.locked else 0.0
                label = f'PASSERBY (sim={sim_p:.2f})' if self.locked else f"Person ({det['conf']:.2f})"
                thick = 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            cv2.putText(frame, label, (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA)

        # Top HUD banner
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (w, 64), (22, 26, 32), -1)
        cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)

        if not self.locked:
            status = 'UNLOCKED: Nhan [l], click vao nguoi, hoac gio tay (Khoi 1) de khoa'
            s_col = (210, 210, 210)
        elif payload['visible']:
            deg_b = math.degrees(payload['bearing_base_rad'])
            status = f"TARGET LOCKED (VISIBLE) | base_angle={deg_b:+.1f} deg | people={payload['num_people']}"
            s_col = (80, 255, 110)
        elif payload['occluded']:
            status = 'TARGET OCCLUDED (Nguoi la cat ngang - KHONG nhay track!)'
            s_col = (0, 165, 255)
        else:
            status = 'TARGET OUT OF CAMERA FOV (Chuyen giao LiDAR 360 giu track)'
            s_col = (0, 230, 255)

        cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, s_col, 2, cv2.LINE_AA)
        cv2.putText(frame, f'FPS: {self.fps:.1f}', (w - 90, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 230, 180), 1, cv2.LINE_AA)
        sub = f"[Click/l] Khoa  [u] Mo khoa  [m] Lat guong  [q] Thoat"
        if self.active_zone_name:
            sub = f"Dich: {self.active_zone_name} | " + sub
        cv2.putText(frame, sub, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main():
    parser = argparse.ArgumentParser(description='Block 2A: Rear Camera Person Re-ID Target Locker.')
    parser.add_argument('--camera-topic', default=DEFAULT_CAMERA_TOPIC,
                        help='ROS 2 rear camera topic (default: /oakd/rgb/preview/image_raw)')
    parser.add_argument('--model', default='',
                        help='Path to YOLOv8 .pt weights (auto-detects yolov8n.pt)')
    parser.add_argument('--webcam', type=int, default=-1,
                        help='Set >= 0 (e.g. --webcam 0) to test offline with laptop webcam')
    parser.add_argument('--hfov-deg', type=float, default=69.0,
                        help='Camera horizontal FOV in degrees (OAK-D RGB ~69 deg)')
    parser.add_argument('--vfov-deg', type=float, default=54.0,
                        help='Camera vertical FOV in degrees (OAK-D RGB ~54 deg)')
    parser.add_argument('--reid-threshold', type=float, default=0.52,
                        help='Min HSV appearance similarity [0..1] to match target (default: 0.52)')
    parser.add_argument('--conf', type=float, default=0.45,
                        help='YOLOv8 person detection confidence (default: 0.45)')
    parser.add_argument('--person-height-m', type=float, default=1.70,
                        help='Assumed average person height in meters for coarse distance cue')
    parser.add_argument('--flip-bearing', action='store_true',
                        help='Flip left/right bearing sign if camera image orientation differs')
    parser.add_argument('--mirror', action='store_true',
                        help='Flip image horizontally (use with --webcam 0)')
    parser.add_argument('--no-gui', action='store_true',
                        help='Run headless without OpenCV window')
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = CameraPersonReID(args)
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
