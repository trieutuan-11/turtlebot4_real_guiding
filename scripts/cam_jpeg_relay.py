#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Lightweight JPEG Compressor Relay (run directly on TurtleBot 4 Raspberry Pi).

Compresses local /oakd/rgb/preview/image_raw (~187 KB/frame, ~128 UDP packets)
into /oakd/rgb/preview/image_raw/compressed (~9 KB/frame, ~7 UDP packets),
cutting Wi-Fi bandwidth by ~20x so rear_camera_vision.py stays at 8-10 FPS
even on congested campus Wi-Fi or far down corridors.
"""

import argparse
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image


class CamJpegRelay(Node):
    def __init__(self, in_topic: str, out_topic: str, quality: int):
        super().__init__('cam_jpeg_relay')
        self.quality = int(max(30, min(95, quality)))
        qos_in = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        qos_out = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(CompressedImage, out_topic, qos_out)
        self.sub = self.create_subscription(Image, in_topic, self._on_img, qos_in)
        self.get_logger().info(f'JPEG relay: {in_topic} -> {out_topic} (quality={self.quality})')

    def _on_img(self, msg: Image):
        if self.pub.get_subscription_count() == 0:
            return
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            if msg.encoding.lower() == 'rgb8':
                arr = arr[:, :, ::-1]
            ok, enc = cv2.imencode('.jpg', arr, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
            if not ok:
                return
            out = CompressedImage()
            out.header = msg.header
            out.format = 'jpeg'
            out.data = enc.tobytes()
            self.pub.publish(out)
        except Exception as exc:
            self.get_logger().warn(f'Encode error: {exc}', throttle_duration_sec=5.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in-topic', default='/oakd/rgb/preview/image_raw')
    p.add_argument('--out-topic', default='/oakd/rgb/preview/image_raw/compressed')
    p.add_argument('--quality', type=int, default=70)
    args, ros_args = p.parse_known_args()
    rclpy.init(args=ros_args)
    node = CamJpegRelay(args.in_topic, args.out_topic, args.quality)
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
