#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Record a complete diagnostic rosbag for TurtleBot 4 Adaptive Guiding trials.
# Usage:
#   ./record_guiding_bag.sh [run_label] [--with-raw-cam]
#
# Records all control, tracking, LiDAR, odom, TF, Nav2 speed_limit, and local
# debug image topics WITHOUT pulling an extra camera stream over Wi-Fi from Pi.

set -e

LABEL="${1:-trial}"
WITH_RAW_CAM=false
for arg in "$@"; do
  if [ "$arg" = "--with-raw-cam" ]; then
    WITH_RAW_CAM=true
  fi
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=0
export ROS_DISCOVERY_SERVER="${ROS_DISCOVERY_SERVER:-10.11.97.121:11811}"
# ros2 bag record needs ROS_SUPER_CLIENT=True to discover topic types via Discovery Server
export ROS_SUPER_CLIENT=True

BAG_ROOT="${REPO_DIR}/bags"
mkdir -p "$BAG_ROOT"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${BAG_ROOT}/${LABEL}_${STAMP}"

TOPICS=(
  /scan
  /odom
  /tf
  /tf_static
  /amcl_pose
  /cmd_vel
  /cmd_vel_nav
  /cmd_vel_nav_out
  /cmd_vel_align
  /cmd_audio
  /speed_limit
  /goto_zone
  /gesture_zone/event
  /camera_reid/target
  /human/relative_state
  /fused_tracker/status
  /adaptive_guiding/status
  /rear_camera/debug_image
)

if [ "$WITH_RAW_CAM" = true ]; then
  TOPICS+=(/oakd/rgb/preview/image_raw)
fi

echo "============================================================"
echo "  Ghi rosbag thuc nghiem dan duong thich nghi"
echo "  Thu muc luu : ${OUT_DIR}"
echo "  Robot IP    : ${ROS_DISCOVERY_SERVER}"
echo "  Nhan Ctrl+C sau khi ket thuc luot chay thu de luu bag!"
echo "============================================================"

ros2 bag record -o "$OUT_DIR" --include-unpublished-topics "${TOPICS[@]}"
