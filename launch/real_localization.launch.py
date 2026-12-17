#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Wi-Fi-Resilient Real-Robot Localization Launch (AMCL + Map Server) for TurtleBot 4.

Disables Nav2's hair-trigger 4s bond_timeout (sets bond_timeout: 0.0) so Wi-Fi
jitter over FastDDS Discovery Server never resets AMCL/MapServer to inactive.
"""

from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml


REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MAP = str(REPO_DIR / 'maps' / 'lab_clean.yaml')
DEFAULT_PARAMS = '/opt/ros/humble/share/turtlebot4_navigation/config/localization.yaml'


def generate_launch_description():
    map_yaml = LaunchConfiguration('map')
    params_file = LaunchConfiguration('params_file')

    configured_params = RewrittenYaml(
        source_file=params_file,
        root_key='',
        param_rewrites={
            'use_sim_time': 'False',
            'yaml_filename': map_yaml,
            'transform_tolerance': '3.0',
        },
        convert_types=True,
    )

    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
    lifecycle_nodes = ['map_server', 'amcl']

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=DEFAULT_MAP,
                              description='Full path to map yaml file'),
        DeclareLaunchArgument('params_file', default_value=DEFAULT_PARAMS,
                              description='Full path to localization params yaml'),

        Node(
            package='nav2_map_server',
            executable='map_server',
            name='map_server',
            output='screen',
            parameters=[configured_params],
            remappings=remappings,
        ),
        Node(
            package='nav2_amcl',
            executable='amcl',
            name='amcl',
            output='screen',
            parameters=[configured_params],
            remappings=remappings,
        ),
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_localization',
            output='screen',
            parameters=[{
                'use_sim_time': False,
                'autostart': True,
                'node_names': lifecycle_nodes,
                'bond_timeout': 0.0,
            }],
        ),
    ])
