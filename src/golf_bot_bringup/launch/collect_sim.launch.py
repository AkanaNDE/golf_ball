"""Collection mission on a simulated field: no robot, camera or map needed.

  ros2 launch golf_bot_bringup collect_sim.launch.py
  ros2 launch golf_bot_bringup collect_sim.launch.py balls:=500 speedup:=5.0 rviz:=true

Fence: fence_50yd.yaml (50 x 50 yd = 45.72 m) unless fence_file:=... is given.
RViz opens with config/collect.rviz (top view of the field, /collect/markers).
Headless with a plot instead: ros2 run golf_bot_collect collect_sim --help
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory('golf_bot_bringup'), 'config')
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('fence_file', default_value=os.path.join(config, 'fence_50yd.yaml')),
        DeclareLaunchArgument('balls', default_value='1000'),
        DeclareLaunchArgument('speedup', default_value='1.0'),
        DeclareLaunchArgument('rviz', default_value='false'),
        Node(package='golf_bot_collect', executable='collect_mission', name='collect_mission',
             parameters=[os.path.join(config, 'collect.yaml'), {
                 'simulate': True,
                 'fence_file': arg('fence_file'),
                 'sim_balls': ParameterValue(arg('balls'), value_type=int),
                 'sim_speedup': ParameterValue(arg('speedup'), value_type=float),
                 'save_map': '',
             }], output='screen'),
        Node(package='rviz2', executable='rviz2', name='rviz2', condition=IfCondition(arg('rviz')),
             arguments=['-d', os.path.join(config, 'collect.rviz')]),
    ])
