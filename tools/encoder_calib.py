"""Encoder calibration by driving: how many encoder ticks per wheel revolution.

Run while bringup.launch.py (or just the micro-ROS agent) is running:
  python3 ~/golf_ws/tools/encoder_calib.py

1. Mark where the robot center is, press Enter.
2. Drive STRAIGHT with the joystick (slowly, 3-5 m), stop.
3. Press Enter, type the distance you measured with the tape (m).
It prints ENCODER_TICKS_PER_REV for firmware/include/config.h.

/wheel_vel is wheel speed in rad/s computed with the current (guessed) ticks per rev, so the
distance it integrates is off by the same factor as the guess.
"""

import math
import threading
import time

import rclpy
from geometry_msgs.msg import Vector3
from rclpy.qos import qos_profile_sensor_data

TICKS_IN_FIRMWARE = 538.0     # ENCODER_PPR 7 * 4 * GEAR_RATIO 19.2 (the guess flashed now)
WHEEL_RADIUS = 0.100

rclpy.init()
node = rclpy.create_node('encoder_calib')
state = {'on': False, 'rad': [0.0, 0.0], 'last': None, 'n': 0}


def on_vel(m):
    now = time.time()
    if state['on'] and state['last'] is not None:
        dt = min(now - state['last'], 0.2)
        state['rad'][0] += m.x * dt
        state['rad'][1] += m.y * dt
        state['n'] += 1
    state['last'] = now


node.create_subscription(Vector3, 'wheel_vel', on_vel, qos_profile_sensor_data)
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
time.sleep(1.0)
if state['last'] is None:
    raise SystemExit('No /wheel_vel: start bringup.launch.py (micro-ROS agent) first.')

input('Mark the start, then press Enter and drive straight with the joystick ... ')
state['on'] = True
input('Stopped? Press Enter ... ')
state['on'] = False
d_real = float(input('Distance driven, measured with the tape (m): '))
left, right = (abs(r) * WHEEL_RADIUS for r in state['rad'])
d_enc = (left + right) / 2
print(f'\nencoder distance with the old guess: left {left:.2f} m, right {right:.2f} m '
      f'(sides differ {abs(left - right) / max(d_enc, 1e-6) * 100:.0f}%)')
if d_enc < 0.05:
    raise SystemExit('Wheels did not turn (or /wheel_vel shows the commanded speed: USE_ENCODERS 0?).')
ticks = TICKS_IN_FIRMWARE * d_enc / d_real
print(f'measured {d_real:.2f} m -> ENCODER_TICKS_PER_REV = {ticks:.0f}  '
      f'(GEAR_RATIO {ticks / 28:.1f} with 7 PPR)')
rclpy.shutdown()
