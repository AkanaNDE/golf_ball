"""Live golf ball detection with the D435i: window with boxes and distances.

  ros2 launch golf_bot_bringup ball_detect.launch.py
  ros2 launch golf_bot_bringup ball_detect.launch.py confidence:=0.25 window:=false   # rqt_image_view /balls/image

Distances are camera -> ball center (straight line). Every second the terminal prints
the balls found, nearest first. Green box = ball, red box = YOLO box rejected (no depth,
too far, or the size does not fit a 42.7 mm ball at that distance).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(get_package_share_directory('golf_bot_bringup'), 'config')
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument('confidence', default_value='0.35'),
        DeclareLaunchArgument('window', default_value='true', description='OpenCV window'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
            launch_arguments={'camera_namespace': '', 'camera_name': 'camera',
                              'align_depth.enable': 'true', 'enable_sync': 'true',
                              'rgb_camera.color_profile': '640x480x30',
                              'depth_module.depth_profile': '640x480x30'}.items()),
        Node(package='golf_bot_collect', executable='ball_detector_3d', name='ball_detector_3d',
             parameters=[os.path.join(config, 'collect.yaml'), {
                 'confidence': ParameterValue(arg('confidence'), value_type=float),
                 'show_window': ParameterValue(arg('window'), value_type=bool)}],
             output='screen'),
    ])
