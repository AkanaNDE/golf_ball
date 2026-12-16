"""Golf ball collection on the robot: localization, ball detection, mission, safety chain.

  ros2 launch golf_bot_bringup collect.launch.py
  ros2 launch golf_bot_bringup collect.launch.py fence_file:=~/golf_ws/maps/fence.yaml

Needs a saved RTAB-Map map (rtabmap_d435i.launch.py on_robot:=true, mapping) and a fence
(fence_survey). Hold LB / press Y on the joystick as usual: AUTO (Y) starts the mission.

Command chain:
  collect_mission -> /cmd_vel_auto -> xbox_teleop (AUTO / manual) -> /cmd_vel_raw
    -> geofence_guard -> /cmd_vel_fenced -> obstacle_guard -> /cmd_vel_clear
    -> trailer_guard -> /cmd_vel -> ESP32
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('golf_bot_bringup'), 'config')
    robot = os.path.join(config, 'golf_bot.yaml')
    collect = os.path.join(config, 'collect.yaml')
    arg = LaunchConfiguration
    fence = {'fence_file': arg('fence_file')}

    return LaunchDescription([
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('use_agent', default_value='true'),
        DeclareLaunchArgument('fence_file', default_value=os.path.expanduser('~/golf_ws/maps/fence.yaml')),
        DeclareLaunchArgument('database', default_value='~/golf_ws/maps/rtabmap.db'),
        DeclareLaunchArgument('cam_x', default_value='0.25', description='TODO measure'),
        DeclareLaunchArgument('cam_z', default_value='0.45', description='TODO measure'),
        DeclareLaunchArgument('cam_pitch', default_value='0.2', description='TODO measure (rad, + down)'),

        # localization on the saved map (also starts the D435i)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('golf_bot_bringup'), 'launch', 'rtabmap_d435i.launch.py')),
            launch_arguments={'mode': 'localization', 'on_robot': 'true', 'viz': 'false',
                              'database': arg('database'), 'cam_x': arg('cam_x'),
                              'cam_z': arg('cam_z'), 'cam_pitch': arg('cam_pitch')}.items()),

        Node(package='joy', executable='joy_node', name='joy_node', parameters=[robot]),
        Node(package='golf_bot_control', executable='xbox_teleop', name='xbox_teleop',
             parameters=[robot],
             remappings=[('cmd_vel', 'cmd_vel_raw'), ('cmd_vel_sent', 'cmd_vel')], output='screen'),
        Node(package='golf_bot_collect', executable='geofence_guard', name='geofence_guard',
             parameters=[collect, fence], output='screen'),
        Node(package='golf_bot_collect', executable='obstacle_guard', name='obstacle_guard',
             parameters=[collect], output='screen'),
        Node(package='golf_bot_control', executable='trailer_guard', name='trailer_guard',
             parameters=[robot], remappings=[('cmd_vel_raw', 'cmd_vel_clear')], output='screen'),
        # visual odometry owns odom -> base_link here
        Node(package='golf_bot_control', executable='wheel_odometry', name='wheel_odometry',
             parameters=[robot, {'publish_tf': False}], remappings=[('odom', 'wheel_odom')]),
        Node(package='micro_ros_agent', executable='micro_ros_agent', name='micro_ros_agent',
             arguments=['serial', '--dev', arg('serial_port'), '-b', '115200'],
             respawn=True, respawn_delay=2.0, condition=IfCondition(arg('use_agent')), output='screen'),

        Node(package='golf_bot_collect', executable='ball_detector_3d', name='ball_detector_3d',
             parameters=[collect], output='screen'),
        Node(package='golf_bot_collect', executable='collect_mission', name='collect_mission',
             parameters=[collect, fence], output='screen'),
    ])
