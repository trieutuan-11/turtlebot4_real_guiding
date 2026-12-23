#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Composed, Wi-Fi-Resilient Real-Robot Nav2 Launch for TurtleBot 4.

Runs all 7 Nav2 servers + lifecycle_manager_navigation inside ONE single
`component_container_isolated` process:
  - Cuts FastDDS Discovery Server participants over Wi-Fi from 8+ down to 1,
    completely eliminating the `follow_path action server not available` error.
  - Sets `bond_timeout: 0.0` so Wi-Fi jitter never resets Navigation to inactive.
  - Uses robot_navigation/config/nav2_real.yaml with use_sim_time: False.
"""

from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode
from nav2_common.launch import RewrittenYaml


REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PARAMS = str(REPO_DIR / 'config' / 'nav2_real.yaml')
DEFAULT_BT_XML = str(REPO_DIR / 'config' / 'guiding_nav_to_pose.xml')
CMD_VEL_MUX_SCRIPT = str(REPO_DIR / 'scripts' / 'cmd_vel_mux.py')


def generate_launch_description():
    params_file = LaunchConfiguration('params_file')

    configured_params = RewrittenYaml(
        source_file=params_file,
        root_key='',
        param_rewrites={
            'use_sim_time': 'False',
            'default_nav_to_pose_bt_xml': DEFAULT_BT_XML,
        },
        convert_types=True,
    )

    tf_remaps = [
        ('/tf', 'tf'),
        ('/tf_static', 'tf_static'),
        ('/global_costmap/scan', '/scan'),
        ('/local_costmap/scan', '/scan'),
    ]

    lifecycle_nodes = [
        'controller_server',
        'smoother_server',
        'planner_server',
        'behavior_server',
        'bt_navigator',
        'waypoint_follower',
        'velocity_smoother',
    ]

    nav2_container = ComposableNodeContainer(
        name='nav2_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_isolated',
        output='screen',
        parameters=[configured_params],
        remappings=tf_remaps,
        composable_node_descriptions=[
            ComposableNode(
                package='nav2_controller',
                plugin='nav2_controller::ControllerServer',
                name='controller_server',
                parameters=[configured_params],
                remappings=tf_remaps + [('cmd_vel', 'cmd_vel_nav')],
            ),
            ComposableNode(
                package='nav2_smoother',
                plugin='nav2_smoother::SmootherServer',
                name='smoother_server',
                parameters=[configured_params],
                remappings=tf_remaps,
            ),
            ComposableNode(
                package='nav2_planner',
                plugin='nav2_planner::PlannerServer',
                name='planner_server',
                parameters=[configured_params],
                remappings=tf_remaps,
            ),
            ComposableNode(
                package='nav2_behaviors',
                plugin='behavior_server::BehaviorServer',
                name='behavior_server',
                parameters=[configured_params],
                remappings=tf_remaps + [('cmd_vel', '/cmd_vel_nav_out')],
            ),
            ComposableNode(
                package='nav2_bt_navigator',
                plugin='nav2_bt_navigator::BtNavigator',
                name='bt_navigator',
                parameters=[configured_params],
                remappings=tf_remaps,
            ),
            ComposableNode(
                package='nav2_waypoint_follower',
                plugin='nav2_waypoint_follower::WaypointFollower',
                name='waypoint_follower',
                parameters=[configured_params],
                remappings=tf_remaps,
            ),
            ComposableNode(
                package='nav2_velocity_smoother',
                plugin='nav2_velocity_smoother::VelocitySmoother',
                name='velocity_smoother',
                parameters=[configured_params],
                remappings=tf_remaps + [
                    ('cmd_vel', 'cmd_vel_nav'),
                    ('cmd_vel_smoothed', '/cmd_vel_nav_out'),
                ],
            ),
            ComposableNode(
                package='nav2_lifecycle_manager',
                plugin='nav2_lifecycle_manager::LifecycleManager',
                name='lifecycle_manager_navigation',
                parameters=[{
                    'use_sim_time': False,
                    'autostart': True,
                    'node_names': lifecycle_nodes,
                    'bond_timeout': 0.0,
                }],
            ),
        ],
    )

    cmd_vel_mux = ExecuteProcess(
        cmd=['python3', CMD_VEL_MUX_SCRIPT],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=DEFAULT_PARAMS,
            description='Full path to Nav2 real-robot yaml',
        ),
        nav2_container,
        cmd_vel_mux,
    ])
