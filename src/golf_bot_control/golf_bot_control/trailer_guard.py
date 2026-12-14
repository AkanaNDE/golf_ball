"""Shapes every drive command for the robot towing the collector (passive yaw hitch).

Sits between all drive command sources and the ESP32:

  xbox_teleop / tag_mission  ->  /cmd_vel_raw  ->  trailer_guard  ->  /cmd_vel  ->  ESP32

With the trailer attached (trailer_attached: true) it
  - turns a turn-in-place request into a slow forward arc of minimum radius (turn_creep)
  - limits every arc to radius >= R_min = (L + d cos(beta_operating)) / sin(beta_operating)
  - keeps the inner wheels from going backward
  - limits reversing to max_reverse
  - estimates the hitch angle beta from the motion (no hitch sensor yet) and stops a turn
    from folding the trailer further once beta nears beta_safe (it unfolds by driving on)
With trailer_attached: false commands pass through unchanged (robot without trailer).

A zero command (stop, emergency stop) always passes immediately. If the input goes silent
for input_timeout s the guard sends one zero and goes quiet, so the ESP32 watchdog still works.

Topics:
  in   /cmd_vel_raw        geometry_msgs/Twist
  in   /imu                sensor_msgs/Imu (only with use_imu_yaw_rate)
  in   /trailer/reset      std_msgs/Empty   trailer is straight now: beta estimate = 0
  out  /cmd_vel            geometry_msgs/Twist
  out  /trailer/beta_deg   std_msgs/Float32 estimated hitch angle (+ = robot turned left)
"""

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu
from std_msgs.msg import Empty, Float32

from golf_bot_control.trailer_kinematics import (BetaEstimator, TrailerLimiter, TrailerParams,
                                                  off_tracking)


class TrailerGuard(Node):

    def __init__(self):
        super().__init__('trailer_guard')
        defaults = TrailerParams()
        self.declare_parameters('', [
            ('trailer_attached', True),
            ('hitch_d', defaults.d),
            ('trailer_L', defaults.L),
            ('track_width', defaults.track_width),
            ('beta_limit_deg', defaults.beta_limit_deg),
            ('beta_operating_deg', defaults.beta_operating_deg),
            ('beta_safe_deg', defaults.beta_safe_deg),
            ('beta_gain', defaults.beta_gain),
            ('max_reverse', defaults.max_reverse),
            ('turn_creep', defaults.turn_creep),
            ('turn_creep_full', defaults.turn_creep_full),
            ('yaw_gain', defaults.yaw_gain),
            ('min_inner_ratio', defaults.min_inner_ratio),
            ('use_imu_yaw_rate', False),   # beta estimate from the gyro instead of the command
            ('imu_timeout', 0.3),
            ('input_timeout', 0.3),
            ('rate', 50.0),
        ])
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.attached = g('trailer_attached')
        self.params = TrailerParams(
            d=g('hitch_d'), L=g('trailer_L'), track_width=g('track_width'),
            beta_limit_deg=g('beta_limit_deg'), beta_operating_deg=g('beta_operating_deg'),
            beta_safe_deg=g('beta_safe_deg'), beta_gain=g('beta_gain'),
            max_reverse=g('max_reverse'), turn_creep=g('turn_creep'),
            turn_creep_full=g('turn_creep_full'), yaw_gain=g('yaw_gain'),
            min_inner_ratio=g('min_inner_ratio'))
        self.limiter = TrailerLimiter(self.params)
        self.estimator = BetaEstimator(self.params)
        self.use_imu = g('use_imu_yaw_rate')
        self.imu_timeout = g('imu_timeout')
        self.input_timeout = g('input_timeout')
        self.dt = 1.0 / g('rate')

        self.cmd_in = (0.0, 0.0)
        self.cmd_time = None
        self.cmd_out = (0.0, 0.0)
        self.sending = False
        self.imu_rate = None
        self.imu_time = None

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.beta_pub = self.create_publisher(Float32, 'trailer/beta_deg', 10)
        self.create_subscription(Twist, 'cmd_vel_raw', self.on_cmd, 10)
        self.create_subscription(Empty, 'trailer/reset', self.on_reset, 10)
        if self.use_imu:
            self.create_subscription(Imu, 'imu', self.on_imu, qos_profile_sensor_data)
        self.create_timer(self.dt, self.on_timer)

        p = self.params
        if self.attached:
            r = p.r_min()
            e = off_tracking(r, p.d, p.L)
            self.get_logger().info(
                f'Trailer attached: d={p.d:.2f} m, L={p.L:.2f} m, R_min={r:.2f} m '
                f'(beta {p.beta_operating_deg:.0f} deg, stop {p.beta_limit_deg:.0f} deg), '
                f'roller cuts in {0.0 if e is None else e * 1000:.0f} mm, '
                f'reverse <= {p.max_reverse:.2f} m/s, no turning in place, '
                f'yaw_gain {p.yaw_gain:.1f}, inner wheels >= {p.min_inner_ratio:.2f} x outer')
        else:
            self.get_logger().info('No trailer: /cmd_vel_raw passes through unchanged')

    def on_cmd(self, msg):
        v, w = msg.linear.x, msg.angular.z
        self.cmd_in = (v, w)
        self.cmd_time = self.get_clock().now()
        if v == 0.0 and w == 0.0:
            self.publish(0.0, 0.0)   # stops are never delayed by the timer

    def on_imu(self, msg):
        self.imu_rate = msg.angular_velocity.z
        self.imu_time = self.get_clock().now()

    def on_reset(self, _msg):
        self.estimator.reset(0.0)
        self.get_logger().info('Hitch angle estimate reset to 0 (trailer straight)')

    def _age(self, stamp):
        if stamp is None:
            return math.inf
        return (self.get_clock().now() - stamp).nanoseconds * 1e-9

    def publish(self, v, w):
        t = Twist()
        t.linear.x = v
        t.angular.z = w
        self.cmd_pub.publish(t)
        self.cmd_out = (v, w)

    def on_timer(self):
        # hitch angle from the motion sent during the last period (stopped: unchanged)
        v_out, w_out = self.cmd_out
        w_out = self.limiter.real_yaw_rate(w_out)
        if self.use_imu and self._age(self.imu_time) < self.imu_timeout:
            w_out = self.imu_rate
        if self.sending:
            self.estimator.update(v_out, w_out, self.dt)
        self.beta_pub.publish(Float32(data=math.degrees(self.estimator.beta)))

        if self._age(self.cmd_time) > self.input_timeout:
            if self.sending:
                self.publish(0.0, 0.0)   # source went silent: one stop, then quiet
                self.sending = False
            self.cmd_out = (0.0, 0.0)
            return

        v, w = self.cmd_in
        if self.attached:
            v, w = self.limiter.limit(v, w, self.estimator.beta)
        self.publish(v, w)
        self.sending = v != 0.0 or w != 0.0


def main(args=None):
    rclpy.init(args=args)
    node = TrailerGuard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.publish(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
