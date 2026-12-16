"""Collection mission on a simulated field: no robot, camera or map needed.

  ros2 launch golf_bot_bringup collect_sim.launch.py
  ros2 launch golf_bot_bringup collect_sim.launch.py speedup:=5.0 balls:=500 obstacles:=15
  ros2 launch golf_bot_bringup collect_sim.launch.py mode:=internal      # old all-in-one sim

mode:=topics (default): sim_robot stands in for the robot, RTAB-Map and the D435i and talks
over real topics (/cmd_vel, TF, /balls/detections, depth image, /clock). The real
collect_mission, geofence_guard, obstacle_guard and trailer_guard run in the chain:
  collect_mission -> /cmd_vel_raw -> geofence_guard -> /cmd_vel_fenced -> obstacle_guard
    -> /cmd_vel_clear -> trailer_guard -> /cmd_vel -> sim_robot
Not simulated: YOLO (detections come with noise / misses / false hits), RTAB-Map errors.

mode:=internal: collect_mission simulates everything inside itself (faster, no guards).

Fence: fence_50yd.yaml (50 x 50 yd = 45.72 m) unless fence_file:=... is given.
RViz (rviz:=true, default) opens config/collect.rviz.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    config = os.path.join(get_package_share_directory('golf_bot_bringup'), 'config')
    collect = os.path.join(config, 'collect.yaml')
    robot = os.path.join(config, 'golf_bot.yaml')
    a = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    fence = a('fence_file')
    balls, obstacles, speedup = int(a('balls')), int(a('obstacles')), float(a('speedup'))
    nodes = []
    if a('mode') == 'internal':
        nodes.append(Node(package='golf_bot_collect', executable='collect_mission', name='collect_mission',
                          parameters=[collect, {'simulate': True, 'fence_file': fence, 'sim_balls': balls,
                                                'sim_obstacles': obstacles, 'sim_speedup': speedup,
                                                'save_map': ''}], output='screen'))
    else:
        sim = {'use_sim_time': True}
        nodes += [
            Node(package='golf_bot_collect', executable='sim_robot', name='sim_robot',
                 parameters=[{'fence_file': fence, 'balls': balls, 'obstacles': obstacles,
                              'speedup': speedup}], output='screen'),
            Node(package='golf_bot_collect', executable='collect_mission', name='collect_mission',
                 parameters=[collect, sim, {'fence_file': fence, 'simulate': False, 'require_auto': False,
                                            'autostart': True, 'save_map': ''}],
                 remappings=[('cmd_vel_auto', 'cmd_vel_raw')], output='screen'),
            Node(package='golf_bot_collect', executable='geofence_guard', name='geofence_guard',
                 parameters=[collect, sim, {'fence_file': fence}], output='screen'),
            Node(package='golf_bot_collect', executable='obstacle_guard', name='obstacle_guard',
                 parameters=[collect, sim, {'stride': 1}], output='screen'),   # small sim image
            Node(package='golf_bot_control', executable='trailer_guard', name='trailer_guard',
                 parameters=[robot, sim], remappings=[('cmd_vel_raw', 'cmd_vel_clear')], output='screen'),
        ]
    if a('rviz').lower() in ('1', 'true'):
        nodes.append(Node(package='rviz2', executable='rviz2', name='rviz2',
                          arguments=['-d', os.path.join(config, 'collect.rviz')],
                          parameters=[{'use_sim_time': a('mode') != 'internal'}]))
    return nodes


def generate_launch_description():
    config = os.path.join(get_package_share_directory('golf_bot_bringup'), 'config')
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='topics', description='topics | internal'),
        DeclareLaunchArgument('fence_file', default_value=os.path.join(config, 'fence_50yd.yaml')),
        DeclareLaunchArgument('balls', default_value='1000'),
        DeclareLaunchArgument('obstacles', default_value='10'),
        DeclareLaunchArgument('speedup', default_value='1.0'),
        DeclareLaunchArgument('rviz', default_value='true'),
        OpaqueFunction(function=setup),
    ])
