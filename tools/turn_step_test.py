"""Stepped turn test: how much wheel speed difference the towing robot needs to turn.

Robot ON THE GROUND, ~4 m free ahead and 1-2 m to the left. Drives /cmd_vel directly.
For each commanded radius: left arc for --arc_time s (stopped early once the IMU shows
--max_turn deg), then straight --straight_time s so the trailer lines up again.

  python3 turn_step_test.py [--v 0.2] [--radii 1.16,0.8,0.5,0.305,0.15]
Radius < track/2 turns the inner wheels backward (0.15 m: inner -34% of outer).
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
ap.add_argument('--v', type=float, default=0.2)
ap.add_argument('--radii', default='1.16,0.8,0.5,0.305,0.15')
ap.add_argument('--arc_time', type=float, default=3.0)
ap.add_argument('--straight_time', type=float, default=1.5)
ap.add_argument('--max_turn', type=float, default=30.0)
ap.add_argument('--track', type=float, default=0.61)
a = ap.parse_args()

rclpy.init()
n = rclpy.create_node('turn_step_test')
pub = n.create_publisher(Twist, 'cmd_vel', 10)
state = {'yaw': None, 'time': 0.0}


def on_imu(m):
    y = 2 * math.atan2(m.orientation.z, m.orientation.w)
    if state['yaw'] is None:
        state['yaw'] = y
    else:
        state['yaw'] += math.remainder(y - state['yaw'], 2 * math.pi)
    state['time'] = time.time()


n.create_subscription(Imu, 'imu', on_imu, qos_profile_sensor_data)


def drive(v, w, dur, stop_turn=None):
    t0, y0 = time.time(), state['yaw']
    while time.time() - t0 < dur:
        if state['yaw'] is not None and time.time() - state['time'] > 0.5:
            raise SystemExit('IMU silent: stopping')
        if stop_turn is not None and abs(state['yaw'] - y0) > math.radians(stop_turn):
            break
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        pub.publish(t)
        rclpy.spin_once(n, timeout_sec=0.05)
    return time.time() - t0, math.degrees(state['yaw'] - y0)


try:
    t_wait = time.time()
    while time.time() - t_wait < 1.5:          # stand still, collect IMU
        pub.publish(Twist())
        rclpy.spin_once(n, timeout_sec=0.05)
    if state['yaw'] is None:
        raise SystemExit('No /imu data: not driving.')
    rows = []
    for R in (float(r) for r in a.radii.split(',')):
        w = a.v / R
        inner, outer = a.v - w * a.track / 2, a.v + w * a.track / 2
        dt, deg = drive(a.v, w, a.arc_time, a.max_turn)
        drive(0.0, 0.0, 0.5)
        rate = math.radians(deg) / dt
        rows.append((R, inner / outer, w, deg, dt, rate / w))
        print(f'R {R:.3f} m  inner:outer {inner / outer * 100:3.0f}:100  w_cmd {w:.2f} rad/s  '
              f'turned {deg:+6.1f} deg in {dt:.1f} s -> {rate / w * 100:4.0f}% of command'
              + ('  (stopped at max_turn)' if abs(deg) >= a.max_turn else ''), flush=True)
        drive(a.v, 0.0, a.straight_time)
        drive(0.0, 0.0, 0.5)
finally:
    drive_stop = Twist()
    for _ in range(10):
        pub.publish(drive_stop)
        time.sleep(0.05)
    n.destroy_node()
    rclpy.try_shutdown()
