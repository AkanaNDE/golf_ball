"""Xbox controller teleop for the golf ball collector robot (drive only).

Subscribes to /joy and publishes:
  /cmd_vel  geometry_msgs/Twist  drive command (only while the deadman button is held)

Default mapping (joy_node, Xbox controller over USB / xpad driver):
  LB (hold)        deadman: the robot only moves while this is held
  RB (hold)        turbo speed
  Left stick Y     forward / backward
  Right stick X    turn left / right
  Y                toggle AUTO mode: drive with /cmd_vel_auto (ball_chaser)
                   holding LB in AUTO takes over manually; joystick lost -> stop
  B                emergency stop (latched, stops immediately, also leaves AUTO)
  Start            release emergency stop
  D-pad left/right (with LB held) macro: forward arc turn of macro_angle_deg (90) to that side.
                   Ends when the IMU (or, without a usable IMU, the /cmd_vel actually sent)
                   shows the turn; releasing LB, moving a stick or B aborts it.

Speed changes are ramped (accel_* / decel_* parameters), so the robot speeds up
and slows down smoothly. Releasing LB or losing the joystick ramps down to zero.

Button/axis indices are parameters, so a different mapping only needs a YAML change.
"""

import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, Joy
from std_msgs.msg import Bool


class XboxTeleop(Node):

    def __init__(self):
        super().__init__('xbox_teleop')

        self.declare_parameters('', [
            ('axis_linear', 1),
            ('axis_angular', 3),
            ('scale_linear', 0.4),
            ('scale_linear_turbo', 0.8),
            ('scale_angular', 1.2),
            ('scale_angular_turbo', 2.0),
            ('button_deadman', 4),
            ('button_turbo', 5),
            ('button_estop', 1),
            ('button_estop_release', 7),
            ('button_auto', 3),
            ('auto_timeout', 0.5),
            ('accel_linear', 0.5),
            ('decel_linear', 1.0),
            ('accel_angular', 2.0),
            ('decel_angular', 4.0),
            ('joy_timeout', 0.5),
            ('publish_rate', 20.0),
            # macro turn (D-pad): forward arc, the trailer_guard keeps it >= its R_min
            ('axis_macro_turn', 6),      # D-pad X: +1 = left, -1 = right
            ('macro_angle_deg', 90.0),
            ('macro_speed', 0.3),        # m/s forward during the arc
            ('macro_radius', 1.2),       # m, requested arc radius (robot center)
            ('macro_use_imu', True),     # measure the turn with /imu (else from /cmd_vel sent)
            ('macro_timeout_factor', 2.5),  # abort after this x the ideal arc time
        ])
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.axis_linear = p('axis_linear')
        self.axis_angular = p('axis_angular')
        self.scale_linear = p('scale_linear')
        self.scale_linear_turbo = p('scale_linear_turbo')
        self.scale_angular = p('scale_angular')
        self.scale_angular_turbo = p('scale_angular_turbo')
        self.btn_deadman = p('button_deadman')
        self.btn_turbo = p('button_turbo')
        self.btn_estop = p('button_estop')
        self.btn_estop_release = p('button_estop_release')
        self.btn_auto = p('button_auto')
        self.auto_timeout = p('auto_timeout')
        self.joy_timeout = p('joy_timeout')
        self.accel_linear = p('accel_linear')
        self.decel_linear = p('decel_linear')
        self.accel_angular = p('accel_angular')
        self.decel_angular = p('decel_angular')
        self.dt = 1.0 / p('publish_rate')
        self.cur_linear = 0.0
        self.cur_angular = 0.0
        self.axis_macro = p('axis_macro_turn')
        self.macro_angle = math.radians(p('macro_angle_deg'))
        self.macro_speed = p('macro_speed')
        self.macro_radius = p('macro_radius')
        self.macro_use_imu = p('macro_use_imu')
        self.macro_timeout_factor = p('macro_timeout_factor')
        self.macro = None          # running macro turn (dict), None when idle
        self.prev_macro_axis = 0.0
        self.macro_request = 0     # D-pad press seen in on_joy: +1 left, -1 right
        self.imu_yaw = None        # unwrapped yaw from /imu
        self.imu_time = None

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.auto_pub = self.create_publisher(Bool, 'auto_mode', 10)
        self.create_subscription(Joy, 'joy', self.on_joy, 10)
        self.create_subscription(Twist, 'cmd_vel_auto', self.on_cmd_auto, 10)
        # what actually went to the ESP32 (after trailer_guard): turn estimate without IMU
        self.create_subscription(Twist, 'cmd_vel_sent', self.on_cmd_sent, 10)
        self.create_subscription(Imu, 'imu', self.on_imu, qos_profile_sensor_data)
        self.create_timer(1.0 / p('publish_rate'), self.on_timer)

        self.last_joy = None
        self.last_joy_time = None
        self.prev_buttons = []
        self.estop = False
        self.auto = False
        self.auto_cmd = Twist()
        self.auto_cmd_time = None
        self.was_driving = False
        self.joy_lost_reported = False

        self.get_logger().info(
            'Xbox teleop ready: hold LB to drive, RB turbo, Y auto, B e-stop, Start release, '
            f'LB + D-pad left/right = {p("macro_angle_deg"):.0f} deg turn')

    # --- helpers -----------------------------------------------------------
    @staticmethod
    def _get(values, index, default=0):
        return values[index] if 0 <= index < len(values) else default

    def _pressed(self, joy, index):
        """Rising edge: button went from released to pressed."""
        return self._get(joy.buttons, index) == 1 and self._get(self.prev_buttons, index) == 0

    def _joy_alive(self):
        if self.last_joy_time is None:
            return False
        age = (self.get_clock().now() - self.last_joy_time).nanoseconds * 1e-9
        return age < self.joy_timeout

    # --- callbacks ---------------------------------------------------------
    def on_joy(self, joy):
        if self._pressed(joy, self.btn_estop):
            self.estop = True
            self.auto = False
            self.get_logger().warn('EMERGENCY STOP (press Start to release)')
        if self._pressed(joy, self.btn_estop_release) and self.estop:
            self.estop = False
            self.get_logger().info('Emergency stop released')
        if self._pressed(joy, self.btn_auto) and not self.estop:
            self.auto = not self.auto
            self.get_logger().info(f'AUTO mode {"ON" if self.auto else "OFF"}')

        axis = float(self._get(joy.axes, self.axis_macro, 0.0))
        if abs(axis) > 0.5 and abs(self.prev_macro_axis) <= 0.5 \
                and self._get(joy.buttons, self.btn_deadman) == 1 and not self.estop:
            self.macro_request = 1 if axis > 0 else -1
        self.prev_macro_axis = axis

        self.prev_buttons = list(joy.buttons)
        self.last_joy = joy
        self.last_joy_time = self.get_clock().now()
        self.joy_lost_reported = False

    def on_imu(self, msg):
        q = msg.orientation
        yaw = 2.0 * math.atan2(q.z, q.w)
        if self.imu_yaw is None:
            self.imu_yaw = yaw
        else:
            self.imu_yaw += math.remainder(yaw - self.imu_yaw, 2.0 * math.pi)
        self.imu_time = self.get_clock().now()

    def on_cmd_sent(self, msg):
        if self.macro is not None:
            now = self.get_clock().now()
            dt = (now - self.macro['sent_time']).nanoseconds * 1e-9
            self.macro['sent_time'] = now
            self.macro['cmd_turn'] += msg.angular.z * min(dt, 0.2)

    def _imu_fresh(self):
        return self.imu_time is not None and \
            (self.get_clock().now() - self.imu_time).nanoseconds * 1e-9 < 0.3

    # --- macro turn --------------------------------------------------------
    def _macro_start(self, direction):
        now = self.get_clock().now()
        use_imu = self.macro_use_imu and self._imu_fresh()
        ideal = self.macro_angle * self.macro_radius / self.macro_speed
        self.macro = dict(dir=direction, start=now, sent_time=now, cmd_turn=0.0,
                          imu=use_imu, imu_start=self.imu_yaw if use_imu else None,
                          timeout=self.macro_timeout_factor * ideal + 2.0)
        self.get_logger().info(
            f'Macro: turn {"LEFT" if direction > 0 else "RIGHT"} '
            f'{math.degrees(self.macro_angle):.0f} deg (R {self.macro_radius:.2f} m, '
            f'{self.macro_speed:.2f} m/s, measured by {"IMU" if use_imu else "/cmd_vel sent"})')

    def _macro_stop(self, why):
        self.get_logger().info(f'Macro: {why}')
        self.macro = None

    def _macro_turned(self):
        """Angle turned so far toward the macro side (rad)."""
        m = self.macro
        cmd = m['cmd_turn'] * m['dir']
        if m['imu']:
            if not self._imu_fresh():
                self.get_logger().warn('Macro: IMU went silent, using /cmd_vel sent')
                m['imu'] = False
                return cmd
            imu = (self.imu_yaw - m['imu_start']) * m['dir']
            if imu < -math.radians(15.0) and cmd > math.radians(15.0):
                # IMU turns the other way than commanded: wrong yaw sign, do not trust it
                self.get_logger().warn('Macro: IMU yaw opposite to the command (sign?), '
                                       'using /cmd_vel sent')
                m['imu'] = False
                return cmd
            return imu
        return cmd

    def _macro_target(self, joy):
        """Run the macro state machine; return (v, w) while it runs, else None."""
        pressed, self.macro_request = self.macro_request, 0
        if pressed and self.macro is None:
            self._macro_start(pressed)
        if self.macro is None:
            return None
        sticks = max(abs(float(self._get(joy.axes, self.axis_linear, 0.0))),
                     abs(float(self._get(joy.axes, self.axis_angular, 0.0))))
        if sticks > 0.2:
            self._macro_stop('aborted (stick moved)')
            return None
        turned = self._macro_turned()
        if turned >= self.macro_angle:
            self._macro_stop(f'done, turned {math.degrees(turned):.0f} deg')
            return None
        age = (self.get_clock().now() - self.macro['start']).nanoseconds * 1e-9
        if age > self.macro['timeout']:
            self._macro_stop(f'TIMEOUT after {age:.0f} s, '
                             f'turned only {math.degrees(turned):.0f} deg')
            return None
        return self.macro_speed, self.macro['dir'] * self.macro_speed / self.macro_radius

    def on_cmd_auto(self, msg):
        self.auto_cmd = msg
        self.auto_cmd_time = self.get_clock().now()

    def _auto_cmd_fresh(self):
        if self.auto_cmd_time is None:
            return False
        age = (self.get_clock().now() - self.auto_cmd_time).nanoseconds * 1e-9
        return age < self.auto_timeout

    def on_timer(self):
        alive = self._joy_alive()
        if not alive and self.last_joy is not None and not self.joy_lost_reported:
            self.get_logger().warn('Joystick lost: stopping robot (AUTO off)')
            self.joy_lost_reported = True
            self.auto = False
        self.auto_pub.publish(Bool(data=self.auto))

        joy = self.last_joy
        deadman = alive and joy is not None and self._get(joy.buttons, self.btn_deadman) == 1

        if self.macro is not None and (self.estop or not deadman):
            self._macro_stop('aborted (emergency stop)' if self.estop else 'aborted (LB released)')

        if self.estop:
            # Emergency stop: no ramp, stop immediately
            self.cur_linear = 0.0
            self.cur_angular = 0.0
            if self.was_driving:
                self.cmd_pub.publish(Twist())
                self.was_driving = False
            return

        # Target from the sticks (zero when LB released or joystick lost -> smooth stop)
        target_linear = 0.0
        target_angular = 0.0
        macro = self._macro_target(joy) if deadman else None
        if macro is not None:
            target_linear, target_angular = macro
        elif deadman:
            turbo = self._get(joy.buttons, self.btn_turbo) == 1
            lin = self.scale_linear_turbo if turbo else self.scale_linear
            ang = self.scale_angular_turbo if turbo else self.scale_angular
            target_linear = lin * float(self._get(joy.axes, self.axis_linear, 0.0))
            target_angular = ang * float(self._get(joy.axes, self.axis_angular, 0.0))
        elif self.auto and alive and self._auto_cmd_fresh():
            # AUTO: follow ball_chaser (still ramped). The joystick must stay connected.
            target_linear = self.auto_cmd.linear.x
            target_angular = self.auto_cmd.angular.z

        self.cur_linear = self._ramp(self.cur_linear, target_linear,
                                     self.accel_linear, self.decel_linear)
        self.cur_angular = self._ramp(self.cur_angular, target_angular,
                                      self.accel_angular, self.decel_angular)

        if self.cur_linear != 0.0 or self.cur_angular != 0.0 or deadman or self.auto:
            twist = Twist()
            twist.linear.x = self.cur_linear
            twist.angular.z = self.cur_angular
            self.cmd_pub.publish(twist)
            self.was_driving = True
        elif self.was_driving:
            # Ramp finished at zero: send one last zero, then go quiet so other
            # cmd_vel sources (e.g. Nav2) are not blocked
            self.cmd_pub.publish(Twist())
            self.was_driving = False

    def _ramp(self, current, target, accel, decel):
        """Move current toward target, limited by accel (speeding up) or decel (slowing down)."""
        # Slowing down = moving toward zero, or crossing zero (reversing direction)
        slowing = abs(target) < abs(current) or current * target < 0.0
        step = (decel if slowing else accel) * self.dt
        if target > current:
            current = min(current + step, target)
        else:
            current = max(current - step, target)
        return current


def main(args=None):
    rclpy.init(args=args)
    node = XboxTeleop()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Best effort stop on exit
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
