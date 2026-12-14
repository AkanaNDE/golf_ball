"""Keeps the robot inside the collection fence, whatever sends the drive commands.

  xbox_teleop -> /cmd_vel_raw -> geofence_guard -> /cmd_vel_fenced -> trailer_guard -> /cmd_vel

Every command is simulated stop_horizon seconds ahead (plus the braking distance). If the
robot center would end up closer than body_margin to the fence AND closer than it is now,
the command is replaced by a stop. Commands that move away from the fence always pass, so
the robot can be driven back in by hand.

Without a fresh pose (localization lost) only stop commands pass, unless
allow_without_pose is true (e.g. driving around before the map is ready).

Topics: in /cmd_vel_raw, out /cmd_vel_fenced, /geofence/status (String),
/geofence/distance (Float32, m to the fence, + inside).
"""

import math
import os

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32, String

from golf_bot_collect import tfutil
from golf_bot_collect.geometry import load_fence, signed_distance


def command_allowed(fence, pose, v, w, body_margin, horizon, decel):
    """True if (v, w) keeps the robot center at least body_margin inside, or moves it inward."""
    now = signed_distance(fence, pose[:2])
    x, y, th = pose
    T = horizon + abs(v) / max(decel, 1e-3)          # + time to brake
    dt = 0.05
    worst = now
    for _ in range(int(T / dt)):
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += w * dt
        worst = min(worst, signed_distance(fence, (x, y)))
    return not (worst < body_margin and worst < now - 1e-3)


class GeofenceGuard(Node):

    def __init__(self):
        super().__init__('geofence_guard')
        self.declare_parameters('', [
            ('fence_file', ''),
            ('fence_points', [0.0]),
            ('map_frame', 'map'),
            ('base_frame', 'base_link'),
            ('body_margin', 0.35),         # m, robot center to the fence (half the robot width + margin)
            ('stop_horizon', 0.6),         # s looked ahead
            ('decel', 1.0),                # m/s^2 assumed braking
            ('pose_timeout', 0.5),         # s
            ('allow_without_pose', False),
        ])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        flat = list(g('fence_points'))
        self.fence = load_fence(os.path.expanduser(g('fence_file')) if g('fence_file') else None,
                                flat if len(flat) >= 6 else None)
        if self.fence is None:
            raise RuntimeError('No fence: set fence_file or fence_points')
        self.map_f, self.base_f = g('map_frame'), g('base_frame')
        self.margin, self.horizon, self.decel = g('body_margin'), g('stop_horizon'), g('decel')
        self.pose_timeout, self.allow_without_pose = g('pose_timeout'), g('allow_without_pose')

        from tf2_ros import Buffer, TransformListener
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Twist, 'cmd_vel_fenced', 10)
        self.status_pub = self.create_publisher(String, 'geofence/status', 10)
        self.dist_pub = self.create_publisher(Float32, 'geofence/distance', 10)
        self.create_subscription(Twist, 'cmd_vel_raw', self.on_cmd, 10)
        self.blocked = False
        self.get_logger().info(f'Geofence: {len(self.fence)} corners, body margin {self.margin:.2f} m')

    def on_cmd(self, msg):
        v, w = msg.linear.x, msg.angular.z
        if v == 0.0 and w == 0.0:
            self.pub.publish(msg)
            return
        tf = tfutil.lookup(self.tf, self.map_f, self.base_f)
        if tf is None or tfutil.age(self, tf) > self.pose_timeout:
            if self.allow_without_pose:
                self.pub.publish(msg)
            else:
                self.pub.publish(Twist())
                self.status_pub.publish(String(data='NO_POSE'))
                self.get_logger().warn('no pose: stopping', throttle_duration_sec=2.0)
            return
        pose = tfutil.pose2d(tf)
        self.dist_pub.publish(Float32(data=float(signed_distance(self.fence, pose[:2]))))
        if command_allowed(self.fence, pose, v, w, self.margin, self.horizon, self.decel):
            if self.blocked:
                self.get_logger().info('fence clear')
            self.blocked = False
            self.pub.publish(msg)
            self.status_pub.publish(String(data='OK'))
        else:
            if not self.blocked:
                self.get_logger().warn('command would leave the fence: STOP')
            self.blocked = True
            self.pub.publish(Twist())
            self.status_pub.publish(String(data='BLOCKED'))


def main(args=None):
    rclpy.init(args=args)
    node = GeofenceGuard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
