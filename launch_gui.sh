#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# 1-Click Launcher for TurtleBot 4 Real-Robot Adaptive Guiding Control Center GUI.

set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export ROS_DISCOVERY_SERVER="${ROS_DISCOVERY_SERVER:-10.11.97.121:11811}"
unset ROS_SUPER_CLIENT

exec python3 "${REPO_DIR}/scripts/guiding_dashboard.py" "$@"
