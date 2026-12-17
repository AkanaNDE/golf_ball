"""Golf ball collection on the robot: localization, ball detection, mission, safety chain.

  ros2 launch golf_bot_bringup collect.launch.py fence_file:=~/golf_ws/maps/fence.yaml

Hold LB / press Y on the joystick as usual: AUTO (Y) starts the mission.

odom_source (how the robot knows where it is):
  wheels (default)  encoders (speed) + BNO055 (heading), wheel_odometry publishes
                    odom -> base_link and map -> odom is fixed: the map frame is where the
                    robot stands at launch (x forward, y left). No camera needed for the pose,
                    so grass, blur or a USB hiccup cannot lose it. Drifts slowly with distance.
  rtabmap           RTAB-Map visual odometry / localization with the D435i
                    (rtabmap_mode:=localization on a saved map, or mapping = new map at the
                    robot). On grass it lost track and under-counted the distance (2026-12-17).

Quick test area in start coordinates (8 x 6 m in front of the robot):
  ros2 launch golf_bot_bringup collect.launch.py \
      fence_file:=$HOME/golf_ws/src/golf_bot_bringup/config/fence_start_area.yaml

Command chain:
  collect_mission -> /cmd_vel_auto -> xbox_teleop (AUTO / manual) -> /cmd_vel_raw
    -> geofence_guard -> /cmd_vel_fenced -> obstacle_guard -> /cmd_vel_clear
    -> trailer_guard -> /cmd_vel -> ESP32
  obstacles:=false (default for now): obstacle_guard is left out, trailer_guard takes
  /cmd_vel_fenced. The joystick B emergency stop and the geofence still work.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    config = os.path.join(get_package_share_directory('golf_bot_bringup'), 'config')
    robot = os.path.join(config, 'golf_bot.yaml')
    collect = os.path.join(config, 'collect.yaml')
    a = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    fence = {'fence_file': os.path.expanduser(a('fence_file'))}
    wheels = a('odom_source') == 'wheels'
    avoid = a('obstacles').lower() in ('1', 'true')
    nodes = []

    if wheels:
        nodes += [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
                launch_arguments={'camera_namespace': '', 'camera_name': 'camera',
                                  'align_depth.enable': 'true', 'enable_sync': 'true',
                                  'initial_reset': 'true',
                                  'rgb_camera.color_profile': '640x480x15',
                                  'depth_module.depth_profile': '640x480x30'}.items()),
            Node(package='tf2_ros', executable='static_transform_publisher', name='camera_mount_tf',
                 arguments=['--x', a('cam_x'), '--y', '0', '--z', a('cam_z'), '--yaw', '0',
                            '--pitch', a('cam_pitch'), '--roll', '0',
                            '--frame-id', 'base_link', '--child-frame-id', 'camera_link']),
            # the map is where the robot starts: map == odom
            Node(package='tf2_ros', executable='static_transform_publisher', name='map_odom_tf',
                 arguments=['--frame-id', 'map', '--child-frame-id', 'odom']),
            Node(package='golf_bot_control', executable='wheel_odometry', name='wheel_odometry',
                 parameters=[robot, {'publish_tf': True}], output='screen'),
        ]
    else:
        nodes += [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('golf_bot_bringup'), 'launch', 'rtabmap_d435i.launch.py')),
                # use_imu false: with the uncalibrated D435i IMU the map started rotated
                launch_arguments={'mode': a('rtabmap_mode'), 'on_robot': 'true', 'viz': 'false',
                                  'use_imu': 'false', 'database': a('database'),
                                  'cam_x': a('cam_x'), 'cam_z': a('cam_z'),
                                  'cam_pitch': a('cam_pitch')}.items()),
            # visual odometry owns odom -> base_link here
            Node(package='golf_bot_control', executable='wheel_odometry', name='wheel_odometry',
                 parameters=[robot, {'publish_tf': False}], remappings=[('odom', 'wheel_odom')]),
        ]

    nodes += [
        Node(package='joy', executable='joy_node', name='joy_node', parameters=[robot]),
        Node(package='golf_bot_control', executable='xbox_teleop', name='xbox_teleop',
             parameters=[robot],
             remappings=[('cmd_vel', 'cmd_vel_raw'), ('cmd_vel_sent', 'cmd_vel')], output='screen'),
        Node(package='golf_bot_collect', executable='geofence_guard', name='geofence_guard',
             parameters=[collect, fence], output='screen'),
        # obstacles:=false: no obstacle_guard (nothing publishes /obstacles/points either, so the
        # mission plans without obstacles) and trailer_guard takes the fenced command directly
        Node(package='golf_bot_control', executable='trailer_guard', name='trailer_guard',
             parameters=[robot],
             remappings=[('cmd_vel_raw', 'cmd_vel_clear' if avoid else 'cmd_vel_fenced')],
             output='screen'),
        Node(package='micro_ros_agent', executable='micro_ros_agent', name='micro_ros_agent',
             arguments=['serial', '--dev', a('serial_port'), '-b', '115200'],
             respawn=True, respawn_delay=2.0, output='screen'),
        Node(package='golf_bot_collect', executable='ball_detector_3d', name='ball_detector_3d',
             parameters=[collect], output='screen'),
        Node(package='golf_bot_collect', executable='collect_mission', name='collect_mission',
             parameters=[collect, fence], output='screen'),
    ]
    if avoid:
        nodes.append(Node(package='golf_bot_collect', executable='obstacle_guard', name='obstacle_guard',
                          parameters=[collect], output='screen'))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('serial_port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('fence_file', default_value='~/golf_ws/maps/fence.yaml'),
        DeclareLaunchArgument('odom_source', default_value='wheels', description='wheels | rtabmap'),
        DeclareLaunchArgument('obstacles', default_value='false',
                              description='obstacle avoidance (D435i depth); off: too many false stops on grass'),
        DeclareLaunchArgument('database', default_value='~/golf_ws/maps/rtabmap.db'),
        DeclareLaunchArgument('rtabmap_mode', default_value='localization',
                              description='odom_source rtabmap: localization (saved map) | mapping'),
        DeclareLaunchArgument('cam_x', default_value='0.25', description='TODO measure'),
        DeclareLaunchArgument('cam_z', default_value='0.365', description='ground fit 2026-12-17'),
        DeclareLaunchArgument('cam_pitch', default_value='0.24', description='ground fit 2026-12-17 (rad)'),
        OpaqueFunction(function=setup),
    ])
