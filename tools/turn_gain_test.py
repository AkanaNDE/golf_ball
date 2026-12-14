"""Measure how much of a commanded turn the robot really makes (skid slip + trailer drag).

Drives /cmd_vel directly (no trailer_guard), robot ON THE GROUND with ~3 m free space:
  straight 2 s -> left arc (R = cmd radius) -> stop -> right arc -> stop
and compares the IMU yaw rate with the commanded one:
  ratio = measured / commanded,  yaw_gain for trailer_guard = 1 / ratio

  python3 turn_gain_test.py [--v 0.25] [--radius 1.16] [--arc_time 5]
Ctrl+C stops the robot.
"""
import argparse
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

ap = argparse.ArgumentParser()
ap.add_argument('--v', type=float, default=0.25)
ap.add_argument('--radius', type=float, default=1.16)
ap.add_argument('--arc_time', type=float, default=5.0)
a = ap.parse_args()
w_cmd = a.v / a.radius

rclpy.init()
n = rclpy.create_node('turn_gain_test')
pub = n.create_publisher(Twist, 'cmd_vel', 10)
imu = []
n.create_subscription(Imu, 'imu', lambda m: imu.append((time.time(), m.angular_velocity.z,
                                                       2 * math.atan2(m.orientation.z, m.orientation.w))),
                      qos_profile_sensor_data)


def drive(v, w, dur):
    t0 = time.time()
    while time.time() - t0 < dur:
        t = Twist()
        t.linear.x, t.angular.z = v, w
        pub.publish(t)
        rclpy.spin_once(n, timeout_sec=0.05)
    return t0, time.time()


def stop(dur):
    return drive(0.0, 0.0, dur)


def turned(t0, t1):
    ys = [y for t, _, y in imu if t0 <= t <= t1]
    tot = sum(math.remainder(b - c, 2 * math.pi) for b, c in zip(ys[1:], ys[:-1]))
    rates = [r for t, r, _ in imu if t0 + 1.0 <= t <= t1]     # skip the ramp-up second
    return math.degrees(tot), (sum(rates) / len(rates) if rates else float('nan'))


try:
    stop(1.5)
    if len(imu) < 10:
        raise SystemExit('No /imu data: not driving. Replug the ESP32 (BNO055 not found).')
    print(f'command: v {a.v:.2f} m/s, R {a.radius:.2f} m -> w {w_cmd:.3f} rad/s')
    drive(a.v, 0.0, 2.0)
    res = {}
    for name, sgn in (('LEFT', 1), ('RIGHT', -1)):
        t0, t1 = drive(a.v, sgn * w_cmd, a.arc_time)
        stop(1.5)
        deg, rate = turned(t0, t1 + 1.0)
        res[name] = rate * sgn / w_cmd
        print(f'{name:5s}: turned {deg:+6.1f} deg (commanded {math.degrees(sgn * w_cmd * a.arc_time):+6.1f}),'
              f' gyro {rate:+.3f} rad/s -> ratio {res[name]:.2f}')
    r = sum(res.values()) / 2
    print(f'\nIMU yaw sign: {"OK (left = +)" if res["LEFT"] > 0 else "INVERTED (left = -)"}')
    print(f'robot turns {abs(r) * 100:.0f}% of the command -> yaw_gain ~ {1 / abs(r):.2f}'
          if abs(r) > 0.05 else 'robot hardly turns at this command')
finally:
    stop(0.5)
    n.destroy_node()
    rclpy.try_shutdown()
