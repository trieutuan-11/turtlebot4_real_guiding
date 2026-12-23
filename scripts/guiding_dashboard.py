#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
TurtleBot 4 Adaptive-Speed Human-Guiding Control Center (PyQt5 Desktop GUI).

Replaces manually opening & managing 8 separate terminals with one unified dashboard:
  - 1-Click Step 1 (AMCL + RViz2) & Step 2 (Nav2 + Zone Nav + Vision + Tracker + Supervisor)
  - Individual start/stop toggles & live process status for all 7 modules + Rosbag Recorder
  - Live embedded Rear Camera feed (click directly on a person to lock Re-ID!)
  - Real-time HRI telemetry cards & 30s rolling Distance/Speed charts
  - Live hot-switching between MPC / FF-P / Fuzzy / SFM controllers
  - 1-Click navigation buttons loaded dynamically from lab_zones.yaml + Emergency Stop
  - Quick TurtleBot 4 Pi maintenance shortcuts (JPEG Relay, Restart Service, Reboot, Shutdown)
"""

import collections
import datetime
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import yaml

import numpy as np

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal, QRectF
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QBrush
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from builtin_interfaces.msg import Duration as RosDuration
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import BatteryState, Image, LaserScan
    from std_msgs.msg import String
    HAS_ROS = True
except Exception:
    HAS_ROS = False

try:
    from irobot_create_msgs.msg import AudioNote, AudioNoteVector
    HAS_CREATE_AUDIO = True
except Exception:
    HAS_CREATE_AUDIO = False


SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
WORKSPACE = os.path.dirname(SCRIPTS_DIR)
LAUNCH_DIR = os.path.join(WORKSPACE, 'launch')
ZONES_FILE = os.path.join(WORKSPACE, 'config', 'lab_zones.yaml')
RVIZ_CONFIG = os.path.join(WORKSPACE, 'rviz', 'navigation.rviz')
LOGS_DIR = os.path.join(WORKSPACE, 'logs')

DEFAULT_ROBOT_IP = os.environ.get('ROS_DISCOVERY_SERVER', '10.11.97.121:11811').split(':')[0] or '10.11.97.121'
DEFAULT_DOMAIN_ID = os.environ.get('ROS_DOMAIN_ID', '0')

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: "Ubuntu", "Segoe UI", "DejaVu Sans", sans-serif;
    font-size: 12px;
}
QGroupBox {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 10px;
    padding: 8px;
    font-weight: bold;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QPushButton {
    background-color: #334155;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #475569;
}
QPushButton:pressed {
    background-color: #1e293b;
}
QPushButton:disabled {
    background-color: #1e293b;
    color: #64748b;
    border-color: #334155;
}
QLineEdit, QComboBox {
    background-color: #0f172a;
    color: #f8fafc;
    border: 1px solid #475569;
    border-radius: 5px;
    padding: 4px 8px;
}
QPlainTextEdit {
    background-color: #020617;
    color: #cbd5e1;
    border: 1px solid #334155;
    border-radius: 6px;
    font-family: "Ubuntu Mono", "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
QCheckBox {
    spacing: 6px;
    color: #cbd5e1;
}
QProgressBar {
    border: 1px solid #475569;
    border-radius: 5px;
    background-color: #0f172a;
    text-align: center;
    color: #f8fafc;
    font-weight: bold;
}
QProgressBar::chunk {
    border-radius: 4px;
    background-color: #22c55e;
}
"""

FSM_COLORS = {
    'GUIDING': ('#16a34a', '#ffffff'),
    'CLOSE_PULL_AWAY': ('#d97706', '#ffffff'),
    'ALIGN_CAMERA': ('#0284c7', '#ffffff'),
    'SEARCH_HUMAN': ('#0ea5e9', '#ffffff'),
    'WAIT_HUMAN_STOPPED': ('#ca8a04', '#ffffff'),
    'WAIT_RECONFIRM': ('#ea580c', '#ffffff'),
    'WAIT_HUMAN_LOST': ('#dc2626', '#ffffff'),
    'FRONT_YIELD': ('#b91c1c', '#ffffff'),
    'OCCLUDED_YIELD': ('#ea580c', '#ffffff'),
    'IDLE_WAIT_LOCK': ('#475569', '#e2e8f0'),
    'FREE_NAV2': ('#0d9488', '#ffffff'),
}


def build_ros_shell_cmd(inner_cmd: str, robot_ip: str, domain_id: str, super_client: bool = False) -> str:
    sc_line = 'export ROS_SUPER_CLIENT=True' if super_client else 'unset ROS_SUPER_CLIENT'
    return (
        'source /opt/ros/humble/setup.bash && '
        'export RMW_IMPLEMENTATION=rmw_fastrtps_cpp && '
        f'export ROS_DOMAIN_ID={domain_id} && '
        f'export ROS_DISCOVERY_SERVER="{robot_ip}:11811" && '
        f'{sc_line} && '
        f'exec {inner_cmd}'
    )


class ManagedProcess:
    def __init__(self, key: str, title: str, on_log, on_state):
        self.key = key
        self.title = title
        self.on_log = on_log
        self.on_state = on_state
        self.proc = None
        self._stop_lock = threading.Lock()
        self.started_mono = 0.0
        self._expected_stop = False
        self.crashed = False

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, bash_cmd: str):
        with self._stop_lock:
            if self.is_running():
                return
            self._expected_stop = False
            self.crashed = False
            self.on_log(self.key, f'>>> Khoi chay {self.title} ...')
            self.proc = subprocess.Popen(
                ['bash', '-c', bash_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self.started_mono = time.monotonic()
            self.on_state(self.key, True)
            t = threading.Thread(target=self._reader_loop, args=(self.proc,), daemon=True)
            t.start()

    def _reader_loop(self, proc):
        try:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ''):
                    if not line:
                        break
                    self.on_log(self.key, line.rstrip('\n'))
        except Exception:
            pass
        finally:
            rc = proc.wait()
            with self._stop_lock:
                expected = self._expected_stop
                if self.proc is proc:
                    self.proc = None
                self.crashed = (not expected)
            if not expected:
                self.on_log(self.key, f'!!! CANH BAO: {self.title} TU THOAT DOT NGOT (exit={rc}) !!!')
            else:
                self.on_log(self.key, f'--- {self.title} da dung (exit={rc}) ---')
            self.on_state(self.key, False)

    def stop(self, use_sigint: bool = False):
        with self._stop_lock:
            self._expected_stop = True
            proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        sig = signal.SIGINT if use_sigint else signal.SIGTERM
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, sig)
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass

        def _ensure_dead():
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

        threading.Thread(target=_ensure_dead, daemon=True).start()


class PingWorker(QThread):
    ping_result = pyqtSignal(bool, float)

    def __init__(self, get_ip_fn):
        super().__init__()
        self.get_ip_fn = get_ip_fn
        self._running = True

    def run(self):
        while self._running:
            ip = self.get_ip_fn().strip()
            ok, rtt = False, -1.0
            if ip:
                try:
                    res = subprocess.run(
                        ['ping', '-c', '1', '-W', '1', ip],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        timeout=2.0,
                    )
                    if res.returncode == 0:
                        ok = True
                        m = re.search(r'time[=<]([0-9.]+)\s*ms', res.stdout)
                        if m:
                            rtt = float(m.group(1))
                except Exception:
                    pass
            self.ping_result.emit(ok, rtt)
            for _ in range(30):
                if not self._running:
                    break
                time.sleep(0.1)

    def stop(self):
        self._running = False
        self.wait(1500)


class RosTelemetryThread(QThread):
    supervisor_updated = pyqtSignal(dict)
    tracker_updated = pyqtSignal(dict)
    camera_meta_updated = pyqtSignal(dict)
    camera_image_updated = pyqtSignal(QImage)
    battery_updated = pyqtSignal(float, float)
    lidar_rate_updated = pyqtSignal(float, int)

    def __init__(self):
        super().__init__()
        self._running = True
        self._node = None
        self._pub_goto = None
        self._pub_ctrl = None
        self._pub_cam_cmd = None
        self._pub_audio = None
        self._pub_align = None
        self._scan_times = collections.deque(maxlen=40)
        self._last_scan_emit = 0.0

    def run(self):
        if not HAS_ROS:
            return
        try:
            if not rclpy.ok():
                rclpy.init()
            node = Node('guiding_dashboard_gui')
            self._node = node

            qos_be = QoSProfile(
                depth=5,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            )
            qos_img = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
            )

            node.create_subscription(String, '/adaptive_guiding/status', self._on_sup, 10)
            node.create_subscription(String, '/fused_tracker/status', self._on_trk, 10)
            node.create_subscription(String, '/camera_reid/target', self._on_cam_meta, 10)
            node.create_subscription(Image, '/rear_camera/debug_image', self._on_debug_img, qos_img)
            node.create_subscription(BatteryState, '/battery_state', self._on_battery, qos_be)
            node.create_subscription(LaserScan, '/scan', self._on_scan, qos_be)

            self._pub_goto = node.create_publisher(String, '/goto_zone', 10)
            self._pub_ctrl = node.create_publisher(String, '/adaptive_guiding/set_controller', 10)
            self._pub_cam_cmd = node.create_publisher(String, '/rear_camera/cmd', 10)
            self._pub_align = node.create_publisher(Twist, '/cmd_vel_align', 10)
            if HAS_CREATE_AUDIO:
                self._pub_audio = node.create_publisher(AudioNoteVector, '/cmd_audio', 10)

            while self._running and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.02)
                now = time.monotonic()
                if now - self._last_scan_emit >= 1.0:
                    self._last_scan_emit = now
                    pubs = node.count_publishers('/scan')
                    # Compute scan rate over last 3s
                    while self._scan_times and (now - self._scan_times[0]) > 3.0:
                        self._scan_times.popleft()
                    hz = 0.0
                    if len(self._scan_times) >= 2:
                        span = self._scan_times[-1] - self._scan_times[0]
                        if span > 0.1:
                            hz = (len(self._scan_times) - 1) / span
                    self.lidar_rate_updated.emit(hz, pubs)
        except Exception:
            pass
        finally:
            try:
                if self._node is not None:
                    self._node.destroy_node()
            except Exception:
                pass

    def _on_sup(self, msg: String):
        try:
            self.supervisor_updated.emit(json.loads(msg.data))
        except Exception:
            pass

    def _on_trk(self, msg: String):
        try:
            self.tracker_updated.emit(json.loads(msg.data))
        except Exception:
            pass

    def _on_cam_meta(self, msg: String):
        try:
            self.camera_meta_updated.emit(json.loads(msg.data))
        except Exception:
            pass

    def _on_debug_img(self, msg: Image):
        try:
            h, w = msg.height, msg.width
            if h <= 0 or w <= 0:
                return
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 3))
            if msg.encoding.lower() == 'bgr8':
                rgb = np.ascontiguousarray(arr[:, :, ::-1])
            else:
                rgb = np.ascontiguousarray(arr)
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888).copy()
            self.camera_image_updated.emit(qimg)
        except Exception:
            pass

    def _on_battery(self, msg: BatteryState):
        self.battery_updated.emit(float(msg.percentage) * 100.0, float(msg.voltage))

    def _on_scan(self, _msg: LaserScan):
        self._scan_times.append(time.monotonic())

    def publish_goto_zone(self, key: str):
        if self._pub_goto is not None:
            m = String()
            m.data = key
            self._pub_goto.publish(m)

    def publish_controller(self, ctrl: str):
        if self._pub_ctrl is not None:
            m = String()
            m.data = ctrl
            self._pub_ctrl.publish(m)

    def publish_camera_cmd(self, cmd: str):
        if self._pub_cam_cmd is not None:
            m = String()
            m.data = cmd
            self._pub_cam_cmd.publish(m)

    def publish_beep(self):
        if self._pub_audio is not None and self._node is not None:
            msg = AudioNoteVector()
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.append = False
            msg.notes = [
                AudioNote(frequency=880, max_runtime=RosDuration(sec=0, nanosec=180_000_000)),
                AudioNote(frequency=1175, max_runtime=RosDuration(sec=0, nanosec=220_000_000)),
            ]
            self._pub_audio.publish(msg)

    def publish_emergency_stop(self):
        self.publish_goto_zone('cancel')
        if self._pub_align is not None:
            tw = Twist()
            for _ in range(3):
                self._pub_align.publish(tw)

    def stop(self):
        self._running = False
        self.wait(1500)
        try:
            if HAS_ROS and rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


class ClickableCameraLabel(QLabel):
    clicked_norm = pyqtSignal(float, float)

    def __init__(self):
        super().__init__('Chua co hinh anh camera sau\n(Bat Module 5: Camera Sau de xem truc tiep)')
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(
            'background-color: #020617; border: 1px solid #334155; '
            'border-radius: 8px; color: #64748b; font-size: 12px;'
        )
        self._last_pixmap = None
        self._draw_rect = QRectF()

    def set_frame(self, qimg: QImage):
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._update_scaled()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled()

    def _update_scaled(self):
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.FastTransformation)
        self.setPixmap(scaled)
        x0 = (self.width() - scaled.width()) / 2.0
        y0 = (self.height() - scaled.height()) / 2.0
        self._draw_rect = QRectF(x0, y0, scaled.width(), scaled.height())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._draw_rect.width() > 10 and self._draw_rect.height() > 10:
            x = (event.x() - self._draw_rect.x()) / self._draw_rect.width()
            y = (event.y() - self._draw_rect.y()) / self._draw_rect.height()
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                self.clicked_norm.emit(x, y)
        super().mousePressEvent(event)


class RollingPlotWidget(QWidget):
    """Lightweight 60 FPS QPainter dual rolling plot (Distance + Velocities over last 30s)."""

    def __init__(self, window_sec: float = 30.0):
        super().__init__()
        self.window_sec = window_sec
        self.data = collections.deque(maxlen=350)  # (t, d, vis, vh, vcmd, vr)
        self.setMinimumHeight(175)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def push(self, t: float, d: float, vis: bool, vh: float, vcmd: float, vr: float):
        self.data.append((t, d, vis, vh, vcmd, vr))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor('#020617'))
        p.setPen(QPen(QColor('#334155'), 1))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 6, 6)

        pad_l, pad_r, pad_t, pad_b = 40, 10, 16, 10
        gap = 18
        ph = (h - pad_t - pad_b - gap) / 2.0
        pw = max(10, w - pad_l - pad_r)

        r1 = QRectF(pad_l, pad_t, pw, ph)
        r2 = QRectF(pad_l, pad_t + ph + gap, pw, ph)

        # Panel 1: Distance [0 .. 3.5m]
        p.fillRect(r1, QColor('#0f172a'))
        # Comfort band [1.15 .. 2.2m]
        y_22 = r1.bottom() - (2.2 / 3.5) * r1.height()
        y_115 = r1.bottom() - (1.15 / 3.5) * r1.height()
        p.fillRect(QRectF(r1.left(), y_22, r1.width(), y_115 - y_22), QColor(34, 197, 94, 35))
        # d* = 1.5m dashed line
        y_15 = r1.bottom() - (1.5 / 3.5) * r1.height()
        p.setPen(QPen(QColor('#22c55e'), 1, Qt.DashLine))
        p.drawLine(int(r1.left()), int(y_15), int(r1.right()), int(y_15))

        # Panel 2: Speeds [0 .. 0.6 m/s]
        p.fillRect(r2, QColor('#0f172a'))
        y_03 = r2.bottom() - (0.30 / 0.60) * r2.height()
        p.setPen(QPen(QColor('#475569'), 1, Qt.DotLine))
        p.drawLine(int(r2.left()), int(y_03), int(r2.right()), int(y_03))

        # Axis labels
        p.setFont(QFont('Ubuntu Mono', 8))
        p.setPen(QColor('#94a3b8'))
        p.drawText(4, int(r1.top() + 8), '3.5m')
        p.drawText(4, int(y_15 + 4), '1.5m')
        p.drawText(4, int(r1.bottom()), '0.0m')
        p.drawText(int(r1.left() + 4), int(r1.top() - 3), 'Khoang cach d(t)  [d* = 1.5m]')

        p.drawText(4, int(r2.top() + 8), '0.60')
        p.drawText(4, int(y_03 + 4), '0.30')
        p.drawText(4, int(r2.bottom()), '0.00')
        p.drawText(int(r2.left() + 4), int(r2.top() - 3), 'Van toc (m/s):  v_h (Cam)  |  v_cmd (Tim)  |  v_r (Xanh)')

        if len(self.data) >= 2:
            t_max = self.data[-1][0]
            t_min = t_max - self.window_sec

            def map_x(t):
                return r1.left() + ((t - t_min) / self.window_sec) * r1.width()

            # Plot d(t)
            p.setPen(QPen(QColor('#38bdf8'), 2))
            prev = None
            for t, d, vis, vh, vcmd, vr in self.data:
                if t < t_min or not vis:
                    prev = None
                    continue
                x = map_x(t)
                y = r1.bottom() - (max(0.0, min(3.5, d)) / 3.5) * r1.height()
                if prev is not None:
                    p.drawLine(int(prev[0]), int(prev[1]), int(x), int(y))
                prev = (x, y)

            # Plot speeds
            for idx, col, width in [(3, '#f97316', 1.5), (4, '#a855f7', 2.0), (5, '#22c55e', 1.8)]:
                p.setPen(QPen(QColor(col), width))
                prev = None
                for row in self.data:
                    t = row[0]
                    if t < t_min:
                        continue
                    x = map_x(t)
                    val = max(0.0, min(0.60, row[idx]))
                    y = r2.bottom() - (val / 0.60) * r2.height()
                    if prev is not None:
                        p.drawLine(int(prev[0]), int(prev[1]), int(x), int(y))
                    prev = (x, y)

        p.end()


class GuidingDashboard(QMainWindow):
    log_signal = pyqtSignal(str, str)
    proc_state_signal = pyqtSignal(str, bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle('TurtleBot 4 — Trung tam Dieu khien Dan duong Thich nghi')
        self.resize(1380, 840)
        self.setStyleSheet(DARK_STYLESHEET)

        self.selected_controller = 'mpc'
        self.zones = self._load_zones()
        self.log_history = collections.deque(maxlen=1200)
        self.bag_start_mono = None
        self.last_sup_mono = 0.0
        self.log_file = None
        self.log_file_path = None
        try:
            os.makedirs(LOGS_DIR, exist_ok=True)
            ts_tag = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            self.log_file_path = os.path.join(LOGS_DIR, f'dashboard_{ts_tag}.log')
            self.log_file = open(self.log_file_path, 'a', encoding='utf-8', buffering=1)
        except Exception:
            self.log_file = None

        self.log_signal.connect(self._append_log)
        self.proc_state_signal.connect(self._on_proc_state_changed)

        # Managed ROS 2 processes (replaces Terminals 1..8)
        self.module_defs = [
            ('amcl', '1. Dinh vi (AMCL)'),
            ('rviz', '2. Ban do (RViz2)'),
            ('nav2', '3. Dieu huong (Nav2 + Mux)'),
            ('zones', '4. Dieu huong Khu vuc'),
            ('vision', '5. Camera Sau (Cu chi + Re-ID)'),
            ('tracker', '6. Tracker (LiDAR + KF)'),
            ('supervisor', '7. Dieu khien Thich nghi'),
        ]
        self.procs = {}
        for key, title in self.module_defs:
            self.procs[key] = ManagedProcess(
                key, title,
                on_log=lambda k, msg: self.log_signal.emit(k, msg),
                on_state=lambda k, run: self.proc_state_signal.emit(k, run),
            )
        self.procs['rosbag'] = ManagedProcess(
            'rosbag', '8. Ghi Rosbag',
            on_log=lambda k, msg: self.log_signal.emit(k, msg),
            on_state=lambda k, run: self.proc_state_signal.emit(k, run),
        )

        self._build_ui()

        # Background Ping & Embedded ROS 2 Telemetry
        self.ping_worker = PingWorker(lambda: self.ed_ip.text())
        self.ping_worker.ping_result.connect(self._on_ping)
        self.ping_worker.start()

        self.ros_thread = RosTelemetryThread()
        self.ros_thread.supervisor_updated.connect(self._on_supervisor_status)
        self.ros_thread.tracker_updated.connect(self._on_tracker_status)
        self.ros_thread.camera_meta_updated.connect(self._on_camera_meta)
        self.ros_thread.camera_image_updated.connect(self.cam_label.set_frame)
        self.ros_thread.battery_updated.connect(self._on_battery)
        self.ros_thread.lidar_rate_updated.connect(self._on_lidar_rate)
        self.ros_thread.start()

        # 1-second UI housekeeping timer (rosbag stopwatch + stale telemetry indicator)
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._on_ui_tick)
        self.ui_timer.start(500)

        self._append_log('system', 'San sang! Bam "BUOC 1: Bat Dinh vi + RViz2", dat 2D Pose Estimate khop tuong, roi bam "BUOC 2".')

    def _load_zones(self):
        try:
            with open(ZONES_FILE, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f) or {}
            items = []
            for key, info in data.get('zones', {}).items():
                items.append((int(info.get('id', 99)), key, str(info.get('name', key))))
            items.sort(key=lambda x: x[0])
            return items
        except Exception:
            return []

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_v = QVBoxLayout(root)
        main_v.setContentsMargins(8, 8, 8, 8)
        main_v.setSpacing(6)

        # ==================== TOP HEADER BAR ====================
        header = QFrame()
        header.setStyleSheet('background-color: #1e293b; border: 1px solid #334155; border-radius: 8px;')
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(10, 6, 10, 6)
        h_lay.setSpacing(6)

        title_lbl = QLabel('TB4 GUIDING')
        title_lbl.setStyleSheet('font-size: 14px; font-weight: 800; color: #38bdf8; border: none;')
        h_lay.addWidget(title_lbl)

        h_lay.addSpacing(4)
        h_lay.addWidget(QLabel('IP:'))
        self.ed_ip = QLineEdit(DEFAULT_ROBOT_IP)
        self.ed_ip.setFixedWidth(104)
        h_lay.addWidget(self.ed_ip)

        h_lay.addWidget(QLabel('ID:'))
        self.ed_domain = QLineEdit(DEFAULT_DOMAIN_ID)
        self.ed_domain.setFixedWidth(40)
        h_lay.addWidget(self.ed_domain)

        self.chk_compressed = QCheckBox('Nen JPEG')
        self.chk_compressed.setChecked(True)
        self.chk_compressed.setToolTip('Doc anh nen /oakd/rgb/preview/image_raw/compressed (~14 KB/frame, giam 13x bang thong Wi-Fi - OAK-D phat san)')
        h_lay.addWidget(self.chk_compressed)

        self.chk_embed_cam = QCheckBox('Nhung Camera')
        self.chk_embed_cam.setChecked(True)
        self.chk_embed_cam.setToolTip('Hien thi camera sau truc tiep trong giao dien nay thay vi cua so OpenCV roi')
        h_lay.addWidget(self.chk_embed_cam)

        h_lay.addStretch(1)

        # Live health badges
        self.lbl_ping = self._make_pill('Wi-Fi: --', '#475569')
        self.lbl_bat = self._make_pill('Pin: --%', '#475569')
        self.lbl_lidar = self._make_pill('LiDAR: -- Hz', '#475569')
        h_lay.addWidget(self.lbl_ping)
        h_lay.addWidget(self.lbl_bat)
        h_lay.addWidget(self.lbl_lidar)

        btn_undock = QPushButton('Roi Dock')
        btn_undock.setStyleSheet('background-color: #0369a1;')
        btn_undock.clicked.connect(self._action_undock)
        h_lay.addWidget(btn_undock)

        btn_beep = QPushButton('Test Coi')
        btn_beep.setStyleSheet('background-color: #6d28d9;')
        btn_beep.clicked.connect(lambda: (self.ros_thread.publish_beep(), self._append_log('system', 'Da phat coi test (/cmd_audio).')))
        h_lay.addWidget(btn_beep)

        btn_estop = QPushButton('DUNG KHAN CAP')
        btn_estop.setStyleSheet('background-color: #dc2626; color: white; font-weight: 800; padding: 6px 14px;')
        btn_estop.clicked.connect(self._action_estop)
        h_lay.addWidget(btn_estop)

        main_v.addWidget(header)

        # ==================== CENTER 3-COLUMN WORKSPACE + BOTTOM LOG ====================
        v_split = QSplitter(Qt.Vertical)
        top_body = QWidget()
        cols = QHBoxLayout(top_body)
        cols.setContentsMargins(0, 0, 0, 0)
        cols.setSpacing(8)

        # ---------- LEFT COLUMN: SYSTEM LAUNCHER & ROSBAG ----------
        left_w = QWidget()
        left_w.setFixedWidth(335)
        left_v = QVBoxLayout(left_w)
        left_v.setContentsMargins(0, 0, 0, 0)
        left_v.setSpacing(6)

        grp_quick = QGroupBox('Khoi chay Nhanh (Thay 8 Terminal)')
        q_lay = QVBoxLayout(grp_quick)
        q_lay.setSpacing(6)

        self.btn_step1 = QPushButton('▶  BUOC 1: Bat Dinh vi (AMCL) + RViz2')
        self.btn_step1.setStyleSheet('background-color: #0284c7; padding: 9px; font-size: 12px;')
        self.btn_step1.clicked.connect(self._run_step1)
        q_lay.addWidget(self.btn_step1)

        self.btn_step2 = QPushButton('▶  BUOC 2: Bat Dan duong (Nav2 + Khoi 1-2-3)')
        self.btn_step2.setStyleSheet('background-color: #16a34a; padding: 9px; font-size: 12px;')
        self.btn_step2.clicked.connect(self._run_step2)
        q_lay.addWidget(self.btn_step2)

        self.btn_stop_all = QPushButton('■  TAT TAT CA CAC NODE')
        self.btn_stop_all.setStyleSheet('background-color: #991b1b; padding: 7px;')
        self.btn_stop_all.clicked.connect(self._stop_all_modules)
        q_lay.addWidget(self.btn_stop_all)
        left_v.addWidget(grp_quick)

        grp_mods = QGroupBox('Quan ly Rieng tung Module')
        m_lay = QGridLayout(grp_mods)
        m_lay.setVerticalSpacing(5)
        m_lay.setHorizontalSpacing(6)
        m_lay.setColumnStretch(1, 1)
        self.mod_dots = {}
        self.mod_btns = {}
        for row, (key, title) in enumerate(self.module_defs):
            dot = QLabel('●')
            dot.setFixedWidth(16)
            dot.setAlignment(Qt.AlignCenter)
            dot.setStyleSheet('color: #475569; font-size: 14px; border: none; background: transparent;')
            lbl = QLabel(title)
            lbl.setStyleSheet('border: none; background: transparent;')
            btn = QPushButton('Bat')
            btn.setFixedWidth(56)
            btn.clicked.connect(lambda _chk, k=key: self._toggle_module(k))
            m_lay.addWidget(dot, row, 0)
            m_lay.addWidget(lbl, row, 1)
            m_lay.addWidget(btn, row, 2)
            self.mod_dots[key] = dot
            self.mod_btns[key] = btn
        left_v.addWidget(grp_mods)

        grp_bag = QGroupBox('Ghi Rosbag Thuc nghiem (Terminal 8)')
        b_lay = QVBoxLayout(grp_bag)
        b_row1 = QHBoxLayout()
        b_row1.addWidget(QLabel('Nhan:'))
        self.ed_bag_label = QLineEdit('test_hri_mpc')
        b_row1.addWidget(self.ed_bag_label)
        b_lay.addLayout(b_row1)

        b_row2 = QHBoxLayout()
        self.btn_bag = QPushButton('●  Bat dau Ghi Rosbag')
        self.btn_bag.setStyleSheet('background-color: #be123c; padding: 7px;')
        self.btn_bag.clicked.connect(self._toggle_rosbag)
        self.lbl_bag_time = QLabel('00:00')
        self.lbl_bag_time.setStyleSheet('font-family: monospace; font-size: 14px; font-weight: bold; color: #94a3b8; border: none;')
        b_row2.addWidget(self.btn_bag, 1)
        b_row2.addWidget(self.lbl_bag_time)
        b_lay.addLayout(b_row2)
        left_v.addWidget(grp_bag)
        left_v.addStretch(1)

        cols.addWidget(left_w)

        # ---------- CENTER COLUMN: CAMERA + TELEMETRY + LIVE PLOT ----------
        mid_w = QWidget()
        mid_v = QVBoxLayout(mid_w)
        mid_v.setContentsMargins(0, 0, 0, 0)
        mid_v.setSpacing(6)

        grp_cam = QGroupBox('Camera Sau Truc tiep (Click len nguoi de khoa Re-ID)')
        c_lay = QVBoxLayout(grp_cam)
        c_lay.setSpacing(5)
        self.cam_label = ClickableCameraLabel()
        self.cam_label.clicked_norm.connect(self._on_cam_click)
        c_lay.addWidget(self.cam_label, 1)

        cam_bar = QHBoxLayout()
        b_lock = QPushButton('Khoa giua khung')
        b_lock.setStyleSheet('background-color: #15803d;')
        b_lock.clicked.connect(lambda: self.ros_thread.publish_camera_cmd('lock'))
        b_unlock = QPushButton('Mo khoa')
        b_unlock.clicked.connect(lambda: self.ros_thread.publish_camera_cmd('unlock'))
        b_mirror = QPushButton('Lat guong')
        b_mirror.clicked.connect(lambda: self.ros_thread.publish_camera_cmd('mirror'))
        self.lbl_cam_info = QLabel('Re-ID: --')
        self.lbl_cam_info.setStyleSheet('color: #94a3b8; border: none;')
        cam_bar.addWidget(b_lock)
        cam_bar.addWidget(b_unlock)
        cam_bar.addWidget(b_mirror)
        cam_bar.addStretch(1)
        cam_bar.addWidget(self.lbl_cam_info)
        c_lay.addLayout(cam_bar)
        mid_v.addWidget(grp_cam, 3)

        # Live HRI Telemetry Cards
        grp_tel = QGroupBox('Giam sat Dan duong Thoi gian thuc (HRI Telemetry)')
        t_v = QVBoxLayout(grp_tel)
        t_v.setSpacing(6)

        t_row1 = QHBoxLayout()
        self.lbl_fsm = QLabel('CHUA KET NOI')
        self.lbl_fsm.setAlignment(Qt.AlignCenter)
        self.lbl_fsm.setStyleSheet('background-color: #334155; color: #e2e8f0; font-size: 13px; font-weight: 800; padding: 6px 12px; border-radius: 6px;')
        self.lbl_trk = QLabel('Tracker: --')
        self.lbl_trk.setStyleSheet('color: #93c5fd; font-weight: bold; border: none;')
        self.lbl_ctrl_live = QLabel('Bo dieu khien: MPC')
        self.lbl_ctrl_live.setStyleSheet('color: #c084fc; font-weight: bold; border: none;')
        t_row1.addWidget(self.lbl_fsm)
        t_row1.addSpacing(8)
        t_row1.addWidget(self.lbl_trk)
        t_row1.addStretch(1)
        t_row1.addWidget(self.lbl_ctrl_live)
        t_v.addLayout(t_row1)

        # Numeric cards + distance bar
        t_row2 = QHBoxLayout()
        self.card_dist = self._make_metric_card('Khoang cach d', '-- m', '#38bdf8')
        self.card_vh = self._make_metric_card('Toc do nguoi v_h', '-- m/s', '#fb923c')
        self.card_vcmd = self._make_metric_card('Lenh /speed_limit', '-- m/s', '#c084fc')
        self.card_vr = self._make_metric_card('Toc do robot v_r', '-- m/s', '#4ade80')
        self.card_sim = self._make_metric_card('Re-ID sim', '--', '#facc15')
        for c in (self.card_dist, self.card_vh, self.card_vcmd, self.card_vr, self.card_sim):
            t_row2.addWidget(c)
        t_v.addLayout(t_row2)

        self.bar_dist = QProgressBar()
        self.bar_dist.setRange(0, 350)
        self.bar_dist.setValue(0)
        self.bar_dist.setFormat('d = -- m  (muc tieu d* = 1.50 m)')
        self.bar_dist.setFixedHeight(20)
        t_v.addWidget(self.bar_dist)

        self.plot = RollingPlotWidget(window_sec=30.0)
        t_v.addWidget(self.plot)
        mid_v.addWidget(grp_tel, 2)

        cols.addWidget(mid_w, 1)

        # ---------- RIGHT COLUMN: CONTROLLERS, 9 ZONES, PI MAINTENANCE ----------
        right_w = QWidget()
        right_w.setFixedWidth(332)
        right_v = QVBoxLayout(right_w)
        right_v.setContentsMargins(0, 0, 0, 0)
        right_v.setSpacing(6)

        grp_ctrl = QGroupBox('Thuat toan Thich nghi (Doi nong)')
        ctrl_grid = QGridLayout(grp_ctrl)
        self.ctrl_btns = {}
        ctrl_defs = [
            ('mpc', 'MPC (Chinh)', 0, 0),
            ('ffp', 'FF-P (Co ban)', 0, 1),
            ('fuzzy', 'Fuzzy (20 luat)', 1, 0),
            ('sfm', 'SFM (Luc XH)', 1, 1),
        ]
        for key, label, r, c in ctrl_defs:
            b = QPushButton(label)
            b.clicked.connect(lambda _chk, k=key: self._select_controller(k))
            ctrl_grid.addWidget(b, r, c)
            self.ctrl_btns[key] = b
        self._refresh_controller_buttons()
        right_v.addWidget(grp_ctrl)

        grp_zones = QGroupBox('Chon Khu vuc Dich (lab_zones.yaml)')
        z_v = QVBoxLayout(grp_zones)
        z_grid = QGridLayout()
        z_grid.setSpacing(5)
        for idx, (zid, zkey, zname) in enumerate(self.zones):
            pretty = zkey.replace('_', ' ').title()
            pretty = pretty.replace('Hanh Lang ', 'HL ')
            b = QPushButton(f'[{zid}] {pretty}')
            b.setToolTip(f'{zkey}: {zname}')
            b.setStyleSheet('text-align: left; padding: 6px 8px; font-size: 11px;')
            b.clicked.connect(lambda _chk, k=zkey, nm=zname: self._send_zone(k, nm))
            z_grid.addWidget(b, idx // 2, idx % 2)
        z_v.addLayout(z_grid)

        btn_cancel_zone = QPushButton('⏹  HUY HANH TRINH (Cancel)')
        btn_cancel_zone.setStyleSheet('background-color: #b91c1c; padding: 8px; margin-top: 4px;')
        btn_cancel_zone.clicked.connect(lambda: self._send_zone('cancel', 'HUY HANH TRINH'))
        z_v.addWidget(btn_cancel_zone)
        right_v.addWidget(grp_zones)

        grp_pi = QGroupBox('Bao tri Nhanh Raspberry Pi (SSH)')
        p_grid = QGridLayout(grp_pi)
        pi_actions = [
            ('Bat Nen JPEG (Pi)', "bash -lc 'python3 ~/cam_jpeg_relay.py'", 0, 0),
            ('Restart turtlebot4', 'sudo systemctl restart turtlebot4.service', 0, 1),
            ('Reboot Pi', 'sudo reboot', 1, 0),
            ('Tat Pi (Sac nhanh)', 'sudo shutdown -h now', 1, 1),
        ]
        for label, remote_cmd, r, c in pi_actions:
            b = QPushButton(label)
            if 'Tat' in label or 'Reboot' in label:
                b.setStyleSheet('background-color: #7c2d12;')
            b.clicked.connect(lambda _chk, lb=label, rc=remote_cmd: self._run_pi_ssh(lb, rc))
            p_grid.addWidget(b, r, c)
        right_v.addWidget(grp_pi)
        right_v.addStretch(1)

        cols.addWidget(right_w)

        v_split.addWidget(top_body)

        # ==================== BOTTOM LOG CONSOLE ====================
        log_box = QWidget()
        log_v = QVBoxLayout(log_box)
        log_v.setContentsMargins(0, 0, 0, 0)
        log_v.setSpacing(4)

        l_bar = QHBoxLayout()
        l_bar.addWidget(QLabel('Nhat ky he thong (Log):'))
        self.cmb_log_filter = QComboBox()
        self.cmb_log_filter.addItem('Tat ca module', 'all')
        self.cmb_log_filter.addItem('He thong (GUI)', 'system')
        for key, title in self.module_defs:
            self.cmb_log_filter.addItem(title, key)
        self.cmb_log_filter.addItem('8. Ghi Rosbag', 'rosbag')
        self.cmb_log_filter.currentIndexChanged.connect(self._refresh_log_view)
        l_bar.addWidget(self.cmb_log_filter)
        l_bar.addStretch(1)
        btn_clr = QPushButton('Xoa log')
        btn_clr.setFixedWidth(70)
        btn_clr.clicked.connect(self._clear_logs)
        l_bar.addWidget(btn_clr)
        log_v.addLayout(l_bar)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(600)
        log_v.addWidget(self.txt_log)

        v_split.addWidget(log_box)
        v_split.setSizes([660, 155])
        main_v.addWidget(v_split, 1)

    def _make_pill(self, text: str, bg: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            f'background-color: {bg}; color: #f8fafc; font-weight: bold; '
            'padding: 4px 9px; border-radius: 10px; border: none;'
        )
        return lbl

    def _make_metric_card(self, title: str, value: str, color: str) -> QFrame:
        f = QFrame()
        f.setStyleSheet('background-color: #0f172a; border: 1px solid #334155; border-radius: 6px;')
        v = QVBoxLayout(f)
        v.setContentsMargins(6, 4, 6, 4)
        v.setSpacing(1)
        lt = QLabel(title)
        lt.setStyleSheet('font-size: 10px; color: #94a3b8; border: none;')
        lt.setAlignment(Qt.AlignCenter)
        lv = QLabel(value)
        lv.setStyleSheet(f'font-size: 15px; font-weight: 800; color: {color}; border: none;')
        lv.setAlignment(Qt.AlignCenter)
        v.addWidget(lt)
        v.addWidget(lv)
        f.val_label = lv
        return f

    # -------------------- MODULE COMMAND BUILDER --------------------
    def _module_command(self, key: str) -> str:
        ip = self.ed_ip.text().strip() or '10.11.97.121'
        dom = self.ed_domain.text().strip() or '0'

        if key == 'amcl':
            inner = f'ros2 launch {LAUNCH_DIR}/real_localization.launch.py'
        elif key == 'rviz':
            inner = f'rviz2 -d {RVIZ_CONFIG}'
        elif key == 'nav2':
            inner = f'ros2 launch {LAUNCH_DIR}/real_nav2.launch.py'
        elif key == 'zones':
            inner = f'python3 {SCRIPTS_DIR}/zone_navigator.py --no-interactive'
        elif key == 'vision':
            flags = []
            if self.chk_compressed.isChecked():
                flags.append('--compressed')
            if self.chk_embed_cam.isChecked():
                flags.append('--no-gui')
            inner = f'python3 {SCRIPTS_DIR}/rear_camera_vision.py {" ".join(flags)}'.strip()
        elif key == 'tracker':
            inner = f'python3 {SCRIPTS_DIR}/fused_human_tracker.py'
        elif key == 'supervisor':
            inner = f'python3 {SCRIPTS_DIR}/adaptive_speed_supervisor.py --controller {self.selected_controller}'
        elif key == 'rosbag':
            label = re.sub(r'[^a-zA-Z0-9_-]', '_', self.ed_bag_label.text().strip() or 'trial')
            return f'ROS_DISCOVERY_SERVER="{ip}:11811" exec {SCRIPTS_DIR}/record_guiding_bag.sh {label}'
        else:
            return ''
        return build_ros_shell_cmd(inner, ip, dom, super_client=False)

    # -------------------- ACTIONS --------------------
    def _toggle_module(self, key: str):
        mp = self.procs[key]
        if mp.is_running():
            mp.stop(use_sigint=(key == 'rosbag'))
        else:
            mp.start(self._module_command(key))

    def _run_step1(self):
        self._append_log('system', '=== BUOC 1: Khoi chay Dinh vi AMCL + RViz2 ===')
        if not self.procs['amcl'].is_running():
            self.procs['amcl'].start(self._module_command('amcl'))
        QTimer.singleShot(2500, lambda: (
            self.procs['rviz'].start(self._module_command('rviz'))
            if not self.procs['rviz'].is_running() else None
        ))
        self._append_log('system', 'Sau khi RViz2 mo: dat 2D Pose Estimate khop tuong, roi bam BUOC 2!')

    def _run_step2(self):
        self._append_log('system', f'=== BUOC 2: Khoi chay Nav2 + Khoi 1-2-3 (thuat toan {self.selected_controller.upper()}) ===')
        seq = [
            (0, 'nav2'),
            (1800, 'zones'),
            (2400, 'vision'),
            (3000, 'tracker'),
            (3600, 'supervisor'),
        ]
        for delay_ms, k in seq:
            QTimer.singleShot(delay_ms, lambda key=k: (
                self.procs[key].start(self._module_command(key))
                if not self.procs[key].is_running() else None
            ))

    def _stop_all_modules(self):
        self._append_log('system', '=== Dang tat toan bo cac node & luu rosbag (neu dang ghi)... ===')
        if self.procs['rosbag'].is_running():
            self.procs['rosbag'].stop(use_sigint=True)
        for key, _ in reversed(self.module_defs):
            if self.procs[key].is_running():
                self.procs[key].stop(use_sigint=False)

    def _toggle_rosbag(self):
        mp = self.procs['rosbag']
        if mp.is_running():
            mp.stop(use_sigint=True)
        else:
            mp.start(self._module_command('rosbag'))

    def _select_controller(self, ctrl: str):
        self.selected_controller = ctrl
        self._refresh_controller_buttons()
        if self.procs['supervisor'].is_running():
            self.ros_thread.publish_controller(ctrl)
            self._append_log('system', f'>>> Da doi nong bo dieu khien sang: {ctrl.upper()}')
        else:
            self._append_log('system', f'Da chon mac dinh: {ctrl.upper()} (se dung khi bat Module 7).')

    def _refresh_controller_buttons(self):
        for k, b in self.ctrl_btns.items():
            if k == self.selected_controller:
                b.setStyleSheet('background-color: #7c3aed; border: 2px solid #c4b5fd; color: white;')
            else:
                b.setStyleSheet('')

    def _send_zone(self, key: str, name: str):
        self.ros_thread.publish_goto_zone(key)
        self._append_log('system', f'>>> Gui /goto_zone: {key} ({name})')

    def _on_cam_click(self, x_norm: float, y_norm: float):
        self.ros_thread.publish_camera_cmd(f'lock_pt:{x_norm:.4f},{y_norm:.4f}')
        self._append_log('system', f'Click khoa nguoi tai toa do ({x_norm:.2f}, {y_norm:.2f})')

    def _action_undock(self):
        ip = self.ed_ip.text().strip() or '10.11.97.121'
        dom = self.ed_domain.text().strip() or '0'
        cmd = build_ros_shell_cmd(
            'ros2 action send_goal /undock irobot_create_msgs/action/Undock "{}"',
            ip, dom, super_client=False,
        )
        self._append_log('system', '>>> Dang gui lenh roi dock (/undock)...')
        threading.Thread(
            target=lambda: subprocess.run(['bash', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
            daemon=True,
        ).start()

    def _action_estop(self):
        self.ros_thread.publish_emergency_stop()
        self._append_log('system', '!!! DUNG KHAN CAP: Da gui lenh CANCEL + DUNG BANH XE !!!')

    def _run_pi_ssh(self, label: str, remote_cmd: str):
        ip = self.ed_ip.text().strip() or '10.11.97.121'
        if 'Reboot' in label or 'Tat' in label:
            ans = QMessageBox.question(
                self, 'Xac nhan thao tac Pi',
                f'Ban co chac muon thuc hien "{label}" tren robot ({ip}) khong?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
        ssh_cmd = f'ssh -t ubuntu@{ip} "{remote_cmd}"; echo ""; read -p "Nhan Enter de dong cua so..."'
        self._append_log('system', f'Mo cua so SSH cho "{label}" tren ubuntu@{ip} ...')
        try:
            subprocess.Popen(['gnome-terminal', '--', 'bash', '-c', ssh_cmd])
        except FileNotFoundError:
            subprocess.Popen(['x-terminal-emulator', '-e', f'bash -c \'{ssh_cmd}\''])

    # -------------------- LIVE SIGNAL HANDLERS --------------------
    def _on_proc_state_changed(self, key: str, running: bool):
        if key == 'rosbag':
            if running:
                self.bag_start_mono = time.monotonic()
                self.btn_bag.setText('■  Dung & Luu Rosbag')
                self.btn_bag.setStyleSheet('background-color: #ea580c; padding: 7px;')
                self.lbl_bag_time.setStyleSheet('font-family: monospace; font-size: 14px; font-weight: bold; color: #f87171; border: none;')
            else:
                self.bag_start_mono = None
                self.btn_bag.setText('●  Bat dau Ghi Rosbag')
                self.btn_bag.setStyleSheet('background-color: #be123c; padding: 7px;')
                self.lbl_bag_time.setText('00:00')
                self.lbl_bag_time.setStyleSheet('font-family: monospace; font-size: 14px; font-weight: bold; color: #94a3b8; border: none;')
            return

        if key in self.mod_dots:
            crashed = (not running) and bool(self.procs[key].crashed)
            dot_col = '#22c55e' if running else ('#ef4444' if crashed else '#475569')
            self.mod_dots[key].setStyleSheet(
                f'color: {dot_col}; font-size: 14px; border: none; background: transparent;'
            )
            self.mod_btns[key].setText('Tat' if running else ('Loi! Bat' if crashed else 'Bat'))
            self.mod_btns[key].setStyleSheet(
                'background-color: #991b1b;' if running else ('background-color: #dc2626;' if crashed else '')
            )

    def _on_ping(self, ok: bool, rtt: float):
        if not ok:
            self.lbl_ping.setText('Wi-Fi: OFFLINE')
            self.lbl_ping.setStyleSheet('background-color: #dc2626; color: white; font-weight: bold; padding: 4px 9px; border-radius: 10px;')
        elif rtt <= 50.0:
            self.lbl_ping.setText(f'Wi-Fi: {rtt:.0f} ms')
            self.lbl_ping.setStyleSheet('background-color: #15803d; color: white; font-weight: bold; padding: 4px 9px; border-radius: 10px;')
        else:
            self.lbl_ping.setText(f'Wi-Fi: {rtt:.0f} ms')
            self.lbl_ping.setStyleSheet('background-color: #ca8a04; color: white; font-weight: bold; padding: 4px 9px; border-radius: 10px;')

    def _on_battery(self, pct: float, volt: float):
        bg = '#15803d' if pct >= 35 else ('#ca8a04' if pct >= 20 else '#dc2626')
        self.lbl_bat.setText(f'Pin: {pct:.0f}% ({volt:.1f}V)')
        self.lbl_bat.setStyleSheet(f'background-color: {bg}; color: white; font-weight: bold; padding: 4px 9px; border-radius: 10px;')

    def _on_lidar_rate(self, hz: float, pubs: int):
        if hz < 0.5:
            txt, bg = 'LiDAR: -- Hz', '#475569'
        elif pubs > 1 or hz > 10.5:
            txt, bg = f'LiDAR: {hz:.1f} Hz (TRUNG {pubs} PUB!)', '#dc2626'
        elif hz < 4.5:
            txt, bg = f'LiDAR: {hz:.1f} Hz (CHAM)', '#ca8a04'
        else:
            txt, bg = f'LiDAR: {hz:.1f} Hz', '#15803d'
        self.lbl_lidar.setText(txt)
        self.lbl_lidar.setStyleSheet(f'background-color: {bg}; color: white; font-weight: bold; padding: 4px 9px; border-radius: 10px;')

    def _on_supervisor_status(self, d: dict):
        self.last_sup_mono = time.monotonic()
        fsm = str(d.get('fsm_state', '--'))
        trk = str(d.get('tracker_mode', '--'))
        ctrl = str(d.get('controller', '--')).upper()
        dist = float(d.get('dist_m', 0.0))
        vh = float(d.get('human_v_mps', 0.0))
        vcmd = float(d.get('v_cmd_mps', 0.0))
        vr = float(d.get('robot_v_mps', 0.0))
        vis = bool(d.get('is_visible', False))
        alert = bool(d.get('audio_alert', False))

        bg, fg = FSM_COLORS.get(fsm, ('#334155', '#e2e8f0'))
        self.lbl_fsm.setText(f'{fsm}{"  [COI!]" if alert else ""}')
        self.lbl_fsm.setStyleSheet(f'background-color: {bg}; color: {fg}; font-size: 13px; font-weight: 800; padding: 6px 12px; border-radius: 6px;')
        self.lbl_trk.setText(f'Tracker: {trk}')
        if trk == 'TRACKER_OFFLINE':
            self.lbl_trk.setStyleSheet('color: #ef4444; font-weight: bold;')
        else:
            self.lbl_trk.setStyleSheet('')
        self.lbl_ctrl_live.setText(f'Dang chay: {ctrl}')

        self.card_dist.val_label.setText(f'{dist:.2f} m' if vis else 'MAT DAU')
        self.card_vh.val_label.setText(f'{vh:.2f} m/s')
        self.card_vcmd.val_label.setText(f'{vcmd:.2f} m/s')
        self.card_vr.val_label.setText(f'{vr:.2f} m/s')

        val_cm = int(max(0, min(350, round(dist * 100)))) if vis else 0
        self.bar_dist.setValue(val_cm)
        self.bar_dist.setFormat(f'd = {dist:.2f} m  (muc tieu d* = 1.50 m)' if vis else 'Chua thay nguoi / Dang cho xac nhan')
        if not vis:
            chunk = '#dc2626'
        elif 1.15 <= dist <= 2.20:
            chunk = '#22c55e'
        elif dist < 1.15:
            chunk = '#f59e0b'
        else:
            chunk = '#ef4444'
        self.bar_dist.setStyleSheet(
            f'QProgressBar {{ border: 1px solid #475569; border-radius: 5px; background-color: #0f172a; text-align: center; color: #f8fafc; font-weight: bold; }}'
            f'QProgressBar::chunk {{ border-radius: 4px; background-color: {chunk}; }}'
        )

        self.plot.push(time.monotonic(), dist, vis, vh, vcmd, vr)

    def _on_tracker_status(self, d: dict):
        if (time.monotonic() - self.last_sup_mono) > 1.5:
            self.lbl_trk.setText(f"Tracker: {d.get('mode', '--')}")
            if d.get('visible', False):
                self.card_dist.val_label.setText(f"{float(d.get('dist_m', 0.0)):.2f} m")
                self.card_vh.val_label.setText(f"{float(d.get('human_v_mps', 0.0)):.2f} m/s")

    def _on_camera_meta(self, d: dict):
        sim = float(d.get('appearance_sim', 0.0))
        locked = bool(d.get('locked', False))
        vis = bool(d.get('visible', False))
        occ = bool(d.get('occluded', False))
        n = int(d.get('num_people', 0))
        self.card_sim.val_label.setText(f'{sim:.2f}' if locked else '--')
        st = 'LOCKED' if (locked and vis) else ('BI CHAN' if occ else ('MAT KHUNG' if locked else 'CHUA KHOA'))
        self.lbl_cam_info.setText(f'Re-ID: {st} | people={n} | sim={sim:.2f}')

    def _on_ui_tick(self):
        if self.bag_start_mono is not None:
            el = int(time.monotonic() - self.bag_start_mono)
            self.lbl_bag_time.setText(f'{el // 60:02d}:{el % 60:02d}')

    # -------------------- LOG CONSOLE --------------------
    def _append_log(self, source: str, text: str):
        ts = datetime.datetime.now().strftime('%H:%M:%S')
        entry = (source, f'[{ts}] [{source.upper():10s}] {text}')
        self.log_history.append(entry)
        if self.log_file is not None:
            try:
                self.log_file.write(entry[1] + '\n')
            except Exception:
                pass
        flt = self.cmb_log_filter.currentData()
        if flt == 'all' or flt == source:
            self.txt_log.appendPlainText(entry[1])

    def _refresh_log_view(self):
        flt = self.cmb_log_filter.currentData()
        lines = [line for src, line in self.log_history if flt == 'all' or flt == src]
        self.txt_log.setPlainText('\n'.join(lines))
        sb = self.txt_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _clear_logs(self):
        self.log_history.clear()
        self.txt_log.clear()

    def closeEvent(self, event):
        self._stop_all_modules()
        self.ping_worker.stop()
        self.ros_thread.stop()
        if self.log_file is not None:
            try:
                self.log_file.flush()
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None
        event.accept()


def main():
    app = QApplication(sys.argv)
    win = GuidingDashboard()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
