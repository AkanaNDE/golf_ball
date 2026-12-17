"""RTAB-Map visual SLAM / localization with the RealSense D435i (colour + aligned depth + IMU).

Mapping (new map, deletes the old database):
  ros2 launch golf_bot_bringup rtabmap_d435i.launch.py
Continue the same map:
  ros2 launch golf_bot_bringup rtabmap_d435i.launch.py new_map:=false
Localization only on a saved map:
  ros2 launch golf_bot_bringup rtabmap_d435i.launch.py mode:=localization
On the robot (camera fixed to the chassis, planar motion):
  ros2 launch golf_bot_bringup rtabmap_d435i.launch.py on_robot:=true cam_x:=0.25 cam_z:=0.45 cam_pitch:=0.2

handheld (on_robot:=false): the camera itself is tracked, frame camera_link.
on_robot:=true: base_link is tracked, a static TF base_link -> camera_link comes from cam_*
and the pose is kept in the ground plane (Reg/Force3DoF).
  Do not run wheel_odometry with publish_tf: true at the same time: both would publish
  odom -> base_link.

Topics: /vo (visual odometry), /rtabmap/... (map, localization pose), /camera/imu/data
(D435i IMU with orientation from the Madgwick filter; the BNO055 stays on /imu).
Map database: database:=... (default ~/golf_ws/maps/rtabmap.db).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def truthy(value):
    return value.lower() in ('1', 'true', 'yes')


def setup(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    mode = arg('mode')
    if mode not in ('mapping', 'localization'):
        raise RuntimeError(f"mode must be 'mapping' or 'localization', not '{mode}'")
    on_robot = truthy(arg('on_robot'))
    use_imu = truthy(arg('use_imu'))
    database = os.path.expanduser(arg('database'))
    os.makedirs(os.path.dirname(database), exist_ok=True)
    frame_id = 'base_link' if on_robot else 'camera_link'
    infra = arg('vo_source') == 'infra'

    rtab = {
        'frame_id': frame_id,
        'odom_frame_id': 'odom',
        'subscribe_depth': True,
        'subscribe_odom_info': True,
        'approx_sync': False,           # colour and depth come synchronised (enable_sync)
        'wait_imu_to_init': use_imu,
        'database_path': database,
        # RTAB-Map parameters are strings
        'Vis/MaxDepth': arg('max_depth'),        # D435i depth is poor beyond ~4 m
        'Grid/RangeMax': arg('max_depth'),
        'Rtabmap/DetectionRate': '2',            # Hz of map updates / loop closure checks
        'RGBD/LinearUpdate': '0.1',              # m, add a map node after this much motion
        'RGBD/AngularUpdate': '0.1',             # rad
        'Odom/Strategy': '0',                    # frame-to-map
        'Vis/MinInliers': '15',
        'Reg/Force3DoF': 'true' if on_robot else 'false',
        'Optimizer/GravitySigma': '0.3' if use_imu else '0',
        'Vis/MaxFeatures': '1000',
    }
    if mode == 'localization':
        rtab.update({'Mem/IncrementalMemory': 'false', 'Mem/InitWMWithAllNodes': 'true'})

    if infra:
        # Left IR camera: global shutter, so no motion blur while driving (the colour camera is
        # rolling shutter; on grass its odometry got lost while driving straight). Depth is
        # already in the infra1 frame. The IR dot projector is switched off, it would add
        # fake features that move with the robot.
        images = [('rgb/image', '/camera/infra1/image_rect_raw'),
                  ('rgb/camera_info', '/camera/infra1/camera_info'),
                  ('depth/image', '/camera/depth/image_rect_raw')]
    else:
        images = [('rgb/image', '/camera/color/image_raw'),
                  ('rgb/camera_info', '/camera/color/camera_info'),
                  ('depth/image', '/camera/aligned_depth_to_color/image_raw')]
    remap = images + [
        ('odom', '/vo'),
        ('odom_info', '/odom_info'),   # odometry is not in the rtabmap namespace
    ]
    if use_imu:
        remap.append(('imu', '/camera/imu/data'))

    # mapping + new_map: start from an empty database
    slam_args = ['--delete_db_on_start'] if mode == 'mapping' and truthy(arg('new_map')) else []

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
            launch_arguments={
                'camera_namespace': '',
                'camera_name': 'camera',
                'enable_gyro': 'true' if use_imu else 'false',
                'enable_accel': 'true' if use_imu else 'false',
                'unite_imu_method': '2',
                'align_depth.enable': 'true',
                'enable_sync': 'true',
                'depth_module.emitter_enabled': '0' if infra else '1',
                'enable_infra1': 'true' if infra else 'false',
                'depth_module.infra_profile': arg('profile'),
                'rgb_camera.color_profile': arg('color_profile'),
                # reset the camera at start: clears a stream left half-dead by a USB hiccup
                'initial_reset': 'true',
                'depth_module.depth_profile': arg('profile'),
            }.items()),

        Node(package='rtabmap_odom', executable='rgbd_odometry', name='rgbd_odometry',
             parameters=[rtab], remappings=remap, output='screen'),

        Node(package='rtabmap_slam', executable='rtabmap', name='rtabmap', namespace='rtabmap',
             parameters=[rtab], remappings=remap, arguments=slam_args, output='screen'),
    ]

    if use_imu:
        # The D435i IMU gives raw accel + gyro only: compute its orientation
        actions.append(Node(
            package='imu_filter_madgwick', executable='imu_filter_madgwick_node',
            name='d435i_imu_filter',
            parameters=[{'use_mag': False, 'world_frame': 'enu', 'publish_tf': False}],
            remappings=[('imu/data_raw', '/camera/imu'), ('imu/data', '/camera/imu/data')],
            output='screen'))

    if on_robot:
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher', name='camera_mount_tf',
            arguments=['--x', arg('cam_x'), '--y', arg('cam_y'), '--z', arg('cam_z'),
                       '--yaw', '0', '--pitch', arg('cam_pitch'), '--roll', '0',
                       '--frame-id', 'base_link', '--child-frame-id', 'camera_link']))

    if truthy(arg('viz')):
        actions.append(Node(
            package='rtabmap_viz', executable='rtabmap_viz', name='rtabmap_viz',
            namespace='rtabmap', parameters=[rtab], remappings=remap, output='screen'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='mapping', description='mapping | localization'),
        DeclareLaunchArgument('new_map', default_value='true',
                              description='mapping: delete the database first (false = extend it)'),
        DeclareLaunchArgument('database', default_value='~/golf_ws/maps/rtabmap.db'),
        DeclareLaunchArgument('on_robot', default_value='false',
                              description='false = handheld camera, true = mounted on the robot'),
        DeclareLaunchArgument('cam_x', default_value='0.25', description='m, camera ahead of base_link'),
        DeclareLaunchArgument('cam_y', default_value='0.0'),
        DeclareLaunchArgument('cam_z', default_value='0.45', description='m, camera height'),
        DeclareLaunchArgument('cam_pitch', default_value='0.0',
                              description='rad, + = camera tilted down'),
        DeclareLaunchArgument('use_imu', default_value='true'),
        DeclareLaunchArgument('color_profile', default_value='640x480x15',
                              description='colour is only for the ball detector (10 Hz): 15 fps saves USB bandwidth'),
        DeclareLaunchArgument('vo_source', default_value='infra',
                              description='infra (IR, global shutter, default) | color'),
        DeclareLaunchArgument('max_depth', default_value='4.0', description='m'),
        DeclareLaunchArgument('profile', default_value='640x480x30'),
        DeclareLaunchArgument('viz', default_value='true', description='rtabmap_viz window'),
        OpaqueFunction(function=setup),
    ])
