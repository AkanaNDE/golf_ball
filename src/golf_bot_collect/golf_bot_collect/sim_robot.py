"""Simulated robot and sensors as real ROS topics: the robot and the D435i are replaced,
everything else (collect_mission, geofence_guard, obstacle_guard, trailer_guard) runs as on
the robot.

  in   /cmd_vel                        geometry_msgs/Twist (what the ESP32 would get)
  out  /clock                          simulated time (speedup x wall time); run the other
                                       nodes with use_sim_time:=true
  out  TF map -> odom -> base_link     (stands in for RTAB-Map localization)
       base_link -> camera_link -> camera_color_optical_frame / camera_depth_optical_frame
  out  /balls/detections               geometry_msgs/PoseArray in camera_color_optical_frame
                                       (stands in for ball_detector_3d; YOLO is not simulated)
  out  /camera/depth/image_rect_raw    sensor_msgs/Image 16UC1, ray cast of the ground and the
       /camera/depth/camera_info       obstacles (feeds the real obstacle_guard)
  out  /sim/markers                    true balls, obstacles, roller (RViz)
  out  /sim/stats                      std_msgs/String with the running totals

Like the ESP32, the robot stops when /cmd_vel is older than cmd_timeout.
"""

import json
import math
import os

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Point, Pose, PoseArray, TransformStamped, Twist
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock as ClockMsg
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from golf_bot_collect.geometry import inset, load_fence
from golf_bot_collect.sim import SimParams, SimWorld

# camera_link (x forward, y left, z up) -> optical (z forward, x right, y down)
OPTICAL_Q = (-0.5, 0.5, -0.5, 0.5)
OPTICAL_R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def _stamp(t):
    sec = int(t)
    return TimeMsg(sec=sec, nanosec=int((t - sec) * 1e9))


def _tf(stamp, parent, child, xyz, q):
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, parent, child
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = xyz
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = q
    return m


class SimRobot(Node):

    def __init__(self):
        super().__init__('sim_robot')
        self.declare_parameters('', [
            ('fence_file', ''),
            ('balls', 1000),
            ('patches', 6),
            ('obstacles', 10),
            ('seed', 1),
            ('speedup', 1.0),
            ('step_hz', 50.0),            # wall-clock physics steps per second
            ('camera_hz', 10.0),          # simulated Hz of detections and depth images
            ('cam_x', 0.25),              # m, camera ahead of base_link
            ('cam_z', 0.45),              # m, camera height
            ('cam_pitch', 0.2),           # rad, tilted down
            ('depth_width', 160),         # synthetic depth image (small: ray casting in numpy)
            ('depth_height', 120),
            ('depth_hfov_deg', 87.0),     # D435i depth field of view
            ('depth_max', 6.0),           # m
            ('obstacle_height', 1.0),     # m, simulated obstacles are cylinders this tall
            ('yaw_efficiency', 0.2),      # real / commanded yaw (ground test); trailer_guard yaw_gain 5
            ('cmd_timeout', 0.5),         # s (simulated), like CMD_VEL_TIMEOUT_MS on the ESP32
        ])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        fence = load_fence(os.path.expanduser(g('fence_file')))
        sp = SimParams(n_balls=g('balls'), empty_patches=g('patches'), n_obstacles=g('obstacles'),
                       seed=g('seed'), cam_x=g('cam_x'), use_limiter=False,
                       yaw_efficiency=g('yaw_efficiency'))
        self.world = SimWorld(fence, sp)
        drive = inset(fence, 0.6)
        cx = sum(p[0] for p in drive) / len(drive)
        cy = sum(p[1] for p in drive) / len(drive)
        x0, y0 = drive[0][0] * 0.8 + cx * 0.2, drive[0][1] * 0.8 + cy * 0.2
        self.world.reset((x0, y0, math.atan2(cy - y0, cx - x0)))
        self.fence = fence
        self.speedup = g('speedup')
        self.wall_dt = 1.0 / g('step_hz')
        self.cam_period = 1.0 / g('camera_hz')
        self.cam = (g('cam_x'), g('cam_z'), g('cam_pitch'))
        self.dw, self.dh = g('depth_width'), g('depth_height')
        self.fx = (self.dw / 2) / math.tan(math.radians(g('depth_hfov_deg')) / 2)
        self.depth_max = g('depth_max')
        self.obstacle_height = g('obstacle_height')
        self.cmd_timeout = g('cmd_timeout')
        self.t = 0.0
        self.next_cam = 0.0
        self.cmd = (0.0, 0.0)
        self.cmd_t = -1e9

        self.clock_pub = self.create_publisher(ClockMsg, '/clock', 10)
        self.det_pub = self.create_publisher(PoseArray, 'balls/detections', 10)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_rect_raw', 5)
        self.info_pub = self.create_publisher(CameraInfo, '/camera/depth/camera_info', 5)
        self.marker_pub = self.create_publisher(MarkerArray, 'sim/markers', 2)
        self.stats_pub = self.create_publisher(String, 'sim/stats', 2)
        self.tf_pub = TransformBroadcaster(self)
        self.static_pub = StaticTransformBroadcaster(self)
        self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)
        wall = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(self.wall_dt, self.on_step, clock=wall)
        self.create_timer(1.0, self.on_markers, clock=wall)
        self.publish_static()
        self.get_logger().info(f'sim robot: {sp.n_balls} balls, {sp.n_obstacles} obstacles, '
                               f'speed x{self.speedup}, yaw efficiency {sp.yaw_efficiency}')

    # --- frames ------------------------------------------------------------------------
    def cam_q(self):
        p = self.cam[2]
        return (0.0, math.sin(p / 2), 0.0, math.cos(p / 2))

    def publish_static(self):
        st = _stamp(0.0)
        cx, cz, _ = self.cam
        self.static_pub.sendTransform([
            _tf(st, 'map', 'odom', (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            _tf(st, 'base_link', 'camera_link', (cx, 0.0, cz), self.cam_q()),
            _tf(st, 'camera_link', 'camera_color_optical_frame', (0.0, 0.0, 0.0), OPTICAL_Q),
            _tf(st, 'camera_link', 'camera_depth_optical_frame', (0.0, 0.0, 0.0), OPTICAL_Q),
        ])

    def camera_pose(self):
        """Camera position and map <- optical rotation (3x3)."""
        x, y, th = self.world.pose
        cx, cz, pitch = self.cam
        c, s = math.cos(th), math.sin(th)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        cp, sp = math.cos(pitch), math.sin(pitch)
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        R = Rz @ Ry @ OPTICAL_R
        o = np.array([x + cx * c, y + cx * s, cz])
        return o, R

    # --- loop --------------------------------------------------------------------------
    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)
        self.cmd_t = self.t

    def on_step(self):
        dt = self.wall_dt * self.speedup
        v, w = self.cmd if self.t - self.cmd_t < self.cmd_timeout else (0.0, 0.0)
        self.world.step(v, w, dt)
        self.t += dt
        st = _stamp(self.t)
        self.clock_pub.publish(ClockMsg(clock=st))
        x, y, th = self.world.pose
        self.tf_pub.sendTransform(_tf(st, 'odom', 'base_link', (x, y, 0.0),
                                      (0.0, 0.0, math.sin(th / 2), math.cos(th / 2))))
        if self.t >= self.next_cam:
            self.next_cam = self.t + self.cam_period
            self.publish_camera(st)

    def publish_camera(self, st):
        fov, dets = self.world.camera()
        o, R = self.camera_pose()
        msg = PoseArray()
        msg.header.stamp, msg.header.frame_id = st, 'camera_color_optical_frame'
        for bx, by in dets:
            p_opt = R.T @ (np.array([bx, by, 0.021]) - o)      # ball center, map -> optical
            if p_opt[2] <= 0.1:
                continue
            p = Pose()
            p.position.x, p.position.y, p.position.z = map(float, p_opt)
            p.orientation.w = 1.0
            msg.poses.append(p)
        self.det_pub.publish(msg)
        self.publish_depth(st, o, R)

    def publish_depth(self, st, o, R):
        w, h, f = self.dw, self.dh, self.fx
        cx, cy = w / 2.0, h / 2.0
        v, u = np.mgrid[0:h, 0:w]
        d_opt = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u, dtype=float)], axis=-1)
        d = d_opt @ R.T                                         # rays in the map frame
        depth = np.full((h, w), np.inf)
        down = d[..., 2] < -1e-6
        t_ground = np.where(down, -o[2] / np.where(down, d[..., 2], -1.0), np.inf)
        depth = np.minimum(depth, t_ground)
        for ox, oy, r in self.world.obstacles:
            px, py = o[0] - ox, o[1] - oy
            a = d[..., 0] ** 2 + d[..., 1] ** 2
            b = 2 * (px * d[..., 0] + py * d[..., 1])
            c = px * px + py * py - r * r
            disc = b * b - 4 * a * c
            ok = (disc >= 0) & (a > 1e-9)
            t1 = np.where(ok, (-b - np.sqrt(np.where(ok, disc, 0))) / (2 * np.where(ok, a, 1)), np.inf)
            z = o[2] + t1 * d[..., 2]
            hit = ok & (t1 > 0) & (z >= 0) & (z <= self.obstacle_height)
            depth = np.where(hit, np.minimum(depth, t1), depth)
        depth = np.where(depth <= self.depth_max, depth, 0.0)    # t is the optical z (ray z = 1)
        noise = np.random.normal(0, 0.002, depth.shape) * depth ** 2
        mm = np.clip((depth + noise) * 1000.0, 0, 65535).astype(np.uint16)
        mm[depth == 0] = 0
        img = Image()
        img.header.stamp, img.header.frame_id = st, 'camera_depth_optical_frame'
        img.height, img.width, img.encoding, img.step = h, w, '16UC1', w * 2
        img.data = mm.tobytes()
        info = CameraInfo()
        info.header = img.header
        info.height, info.width = h, w
        info.k = [f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0]
        self.depth_pub.publish(img)
        self.info_pub.publish(info)

    # --- ground truth for RViz -----------------------------------------------------------
    def on_markers(self):
        st = _stamp(self.t)
        ma = MarkerArray()

        def marker(ns, mid, mtype, scale, color):
            m = Marker()
            m.header.frame_id, m.header.stamp = 'map', st
            m.ns, m.id, m.type = ns, mid, mtype
            m.scale.x = m.scale.y = m.scale.z = scale
            m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
            m.pose.orientation.w = 1.0
            return m

        m = marker('sim_balls', 0, Marker.SPHERE_LIST, 0.05, (0.6, 0.3, 0.9, 0.6))
        m.points = [Point(x=b[0], y=b[1], z=0.01) for b in self.world.balls]
        ma.markers.append(m)
        for k, (ox, oy, r) in enumerate(self.world.obstacles):
            c = marker('sim_obstacles', k, Marker.CYLINDER, 2 * r, (0.3, 0.3, 0.3, 0.5))
            c.scale.z = self.obstacle_height
            c.pose.position.x, c.pose.position.y, c.pose.position.z = ox, oy, self.obstacle_height / 2
            ma.markers.append(c)
        rx, ry = self.world.roller()
        roller = marker('sim_roller', 0, Marker.CYLINDER, 0.44, (0.2, 0.9, 0.9, 0.6))
        roller.scale.z = 0.03
        roller.pose.position.x, roller.pose.position.y = rx, ry
        ma.markers.append(roller)
        self.marker_pub.publish(ma)
        w = self.world
        stats = {'sim_time_min': round(self.t / 60, 1), 'collected': len(w.collected),
                 'balls': len(w.initial), 'min_fence_m': round(w.min_fence, 2),
                 'min_obstacle_m': round(w.min_obstacle, 2) if w.obstacles else None}
        self.stats_pub.publish(String(data=json.dumps(stats)))


def main(args=None):
    rclpy.init(args=args)
    node = SimRobot()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        w = node.world
        node.get_logger().info(f'collected {len(w.collected)}/{len(w.initial)}, closest to the fence '
                               f'{w.min_fence:.2f} m, to an obstacle {w.min_obstacle:.2f} m')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
