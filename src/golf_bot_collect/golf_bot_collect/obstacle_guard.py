"""Obstacle detection from the D435i depth image + safety stop for every drive command.

  ... -> /cmd_vel_fenced -> obstacle_guard -> /cmd_vel_clear -> trailer_guard -> /cmd_vel

Depth pixels are turned into 3D points in base_link. Points between z_min and z_max above
the ground and closer than max_range are obstacles (grass and golf balls are lower than
z_min). They are binned into voxel x voxel columns; a column needs min_points points, so
single noisy pixels do not stop the robot.

Each command is checked along the arc it would drive (robot half_width wide): an obstacle
closer than stop_dist stops it, between stop_dist and slow_dist it is slowed down (same
curvature). Reversing passes (the camera looks forward). Without fresh depth images forward
motion is stopped (stop_without_depth).

Topics
  in   /camera/depth/image_rect_raw, /camera/depth/camera_info
  in   /cmd_vel_fenced          out  /cmd_vel_clear
  out  /obstacles/points        geometry_msgs/PoseArray in base_link (collect_mission maps them)
  out  /obstacles/distance      std_msgs/Float32, m along the commanded path to the nearest one
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32

from golf_bot_collect import tfutil
from golf_bot_collect.obstacles import path_distance, speed_limit


def quat_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def depth_to_obstacles(depth_mm, k, rot, trans, stride, max_range, z_min, z_max, voxel, min_points):
    """Obstacle column centres [(x, y), ...] in the base frame from a 16UC1 depth image."""
    fx, fy, cx, cy = k
    d = depth_mm[::stride, ::stride].astype(np.float32) * 0.001
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * stride
    v = v * stride
    ok = (d > 0.1) & (d < max_range)
    z = d[ok]
    pts = np.stack([(u[ok] - cx) * z / fx, (v[ok] - cy) * z / fy, z], axis=1)
    pts = pts @ rot.T + trans
    keep = (pts[:, 2] > z_min) & (pts[:, 2] < z_max) & (pts[:, 0] > 0.0)
    pts = pts[keep]
    if len(pts) == 0:
        return []
    cells = np.floor(pts[:, :2] / voxel).astype(np.int64)
    uniq, counts = np.unique(cells, axis=0, return_counts=True)
    uniq = uniq[counts >= min_points]
    return [((i + 0.5) * voxel, (j + 0.5) * voxel) for i, j in uniq]


class ObstacleGuard(Node):

    def __init__(self):
        super().__init__('obstacle_guard')
        self.declare_parameters('', [
            ('depth_topic', '/camera/depth/image_rect_raw'),
            ('info_topic', '/camera/depth/camera_info'),
            ('base_frame', 'base_link'),
            ('stride', 4),                # use every 4th pixel
            ('max_range', 3.0),           # m
            ('z_min', 0.15),              # m above the ground: lower is grass / balls
            ('z_max', 1.6),               # m: higher than the robot does not matter
            ('voxel', 0.1),               # m
            ('min_points', 4),            # points per voxel column to count
            ('half_width', 0.30),         # m, robot half width (0.235) + margin
            ('stop_dist', 0.6),           # m along the path: stop
            ('slow_dist', 1.5),           # m: start slowing down
            ('depth_timeout', 0.5),       # s
            ('stop_without_depth', True),
            ('creep_speed', 0.25),        # trailer_guard turn_creep: a turn-only command drives
            ('creep_radius', 1.16),       # forward this fast on this radius (R_min)
        ])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base = g('base_frame')
        self.cfg = dict(stride=g('stride'), max_range=g('max_range'), z_min=g('z_min'), z_max=g('z_max'),
                        voxel=g('voxel'), min_points=g('min_points'))
        self.half_width, self.stop_dist, self.slow_dist = g('half_width'), g('stop_dist'), g('slow_dist')
        self.depth_timeout, self.stop_without_depth = g('depth_timeout'), g('stop_without_depth')
        self.creep, self.creep_radius = g('creep_speed'), g('creep_radius')
        self.k = None
        self.points = []
        self.points_time = None
        self.blocked = False

        from tf2_ros import Buffer, TransformListener
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.create_subscription(CameraInfo, g('info_topic'), self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, g('depth_topic'), self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Twist, 'cmd_vel_fenced', self.on_cmd, 10)
        self.pub = self.create_publisher(Twist, 'cmd_vel_clear', 10)
        self.pts_pub = self.create_publisher(PoseArray, 'obstacles/points', 5)
        self.dist_pub = self.create_publisher(Float32, 'obstacles/distance', 10)
        self.get_logger().info(f'Obstacle guard: stop {self.stop_dist} m, slow {self.slow_dist} m, '
                               f'height {self.cfg["z_min"]}-{self.cfg["z_max"]} m')

    def on_info(self, msg):
        self.k = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_depth(self, msg):
        if self.k is None or msg.encoding not in ('16UC1', 'mono16'):
            return
        tf = tfutil.lookup(self.tf, self.base, msg.header.frame_id)
        if tf is None:
            self.get_logger().warn(f'no TF {self.base} <- {msg.header.frame_id}', throttle_duration_sec=5.0)
            return
        r, t = tf.transform.rotation, tf.transform.translation
        depth = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width)
        self.points = depth_to_obstacles(depth, self.k, quat_matrix((r.x, r.y, r.z, r.w)),
                                         np.array([t.x, t.y, t.z]), **self.cfg)
        self.points_time = self.get_clock().now()
        out = PoseArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.base
        for x, y in self.points:
            p = Pose()
            p.position.x, p.position.y = float(x), float(y)
            p.orientation.w = 1.0
            out.poses.append(p)
        self.pts_pub.publish(out)

    def on_cmd(self, msg):
        v, w = msg.linear.x, msg.angular.z
        cv, cw = v, w
        if v == 0.0 and w != 0.0:          # trailer_guard turns this into a slow forward arc
            cv, cw = self.creep, math.copysign(self.creep / self.creep_radius, w)
        if cv <= 0.0:                      # stop or reverse: nothing to check ahead
            self.pub.publish(msg)
            return
        fresh = self.points_time is not None and \
            (self.get_clock().now() - self.points_time).nanoseconds * 1e-9 < self.depth_timeout
        if not fresh:
            if self.stop_without_depth:
                self.get_logger().warn('no depth image: stopping', throttle_duration_sec=2.0)
                self.pub.publish(Twist())
            else:
                self.pub.publish(msg)
            return
        d = path_distance(self.points, cv, cw, self.half_width, self.slow_dist + 1.0)
        self.dist_pub.publish(Float32(data=float(d)))
        f = speed_limit(d, self.stop_dist, self.slow_dist)
        if f == 0.0:
            if not self.blocked:
                self.get_logger().warn(f'obstacle {d:.2f} m ahead: STOP')
            self.blocked = True
            self.pub.publish(Twist())
            return
        if self.blocked:
            self.get_logger().info('path clear')
        self.blocked = False
        out = Twist()
        out.linear.x, out.angular.z = v * f, w * f
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleGuard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
