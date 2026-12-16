"""Golf ball collection mission: map the balls, pick the next area, drive the planned path.

  ros2 launch golf_bot_bringup collect.launch.py            # on the robot
  ros2 launch golf_bot_bringup collect_sim.launch.py        # simulated field, RViz markers

Inputs
  TF map -> base_link            robot pose (RTAB-Map localization)
  TF map -> camera optical frame for the ball detections
  /balls/detections              geometry_msgs/PoseArray (ball_detector_3d)
  /obstacles/points              geometry_msgs/PoseArray in base_link (obstacle_guard)
  /auto_mode                     std_msgs/Bool from xbox_teleop (Y): runs only while AUTO is on
  /collect/start, /collect/stop  std_msgs/Empty (start without joystick: require_auto false)
  /collect/resume                std_msgs/Empty: basket emptied, continue
Outputs
  /cmd_vel_auto                  geometry_msgs/Twist (xbox_teleop forwards it in AUTO)
  /collect/state                 std_msgs/String
  /collect/markers               visualization_msgs/MarkerArray (fence, balls, plan, robot)

Every parameter of PlanParams (plan.*), CoreParams (core.*) and BallMap (map.*) can be set
in collect.yaml; see planner.py / core.py / ball_map.py for their meaning.
"""

import dataclasses
import math
import os

import rclpy
import yaml
from geometry_msgs.msg import Point, PoseArray, Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, ColorRGBA, Empty, String
from visualization_msgs.msg import Marker, MarkerArray

from golf_bot_collect import tfutil
from golf_bot_collect.ball_map import FieldOfView
from golf_bot_collect.core import CollectCore, CoreParams
from golf_bot_collect.geometry import inset, load_fence
from golf_bot_collect.planner import PlanParams

MAP_FIELDS = {'assoc_radius': 0.15, 'assoc_per_m': 0.04, 'confirm_hits': 3, 'miss_to_remove': 6,
              'cell': 1.0, 'max_retries': 2}


def _declare_dataclass(node, prefix, cls):
    """Declare prefix.field for every dataclass field; None defaults become NaN / []."""
    out = {}
    for f in dataclasses.fields(cls):
        default = f.default
        if default is None:
            default = [] if f.name.endswith('pose') else float('nan')
        out[f.name] = node.declare_parameter(f'{prefix}.{f.name}', default).value
    for k, v in out.items():
        if isinstance(v, float) and math.isnan(v):
            out[k] = None
        elif isinstance(v, (list, tuple)) and len(v) == 0 and k.endswith('pose'):
            out[k] = None
        elif isinstance(v, (list, tuple)):
            out[k] = tuple(v)
    return cls(**out)


class CollectMission(Node):

    def __init__(self):
        super().__init__('collect_mission')
        self.declare_parameters('', [
            ('fence_file', ''),               # YAML {'fence': [[x, y], ...]} (fence_survey writes it)
            ('fence_points', [0.0]),          # or flat [x1, y1, x2, y2, ...] in the map frame
            ('map_frame', 'map'),
            ('base_frame', 'base_link'),
            ('camera_frame', 'camera_link'),  # x forward: for the camera field of view
            ('require_auto', True),           # run only while xbox_teleop AUTO (Y) is on
            ('autostart', False),             # start by itself once the robot pose is known
            ('rate', 20.0),
            ('pose_timeout', 0.5),            # s, TF older than this: stop
            ('cam_min_range', 0.4),           # m, field of view used for "looked at" / misses
            ('cam_max_range', 4.0),
            ('cam_half_angle_deg', 32.0),     # D435i colour HFOV 69 deg / 2, minus a margin
            ('ground_check', False),          # drop detections not at ball height in the map frame
            ('ground_z', 0.021),              # m, ball center height in the map frame
            ('ground_tolerance', 0.15),
            ('save_map', ''),                 # YAML file: ball map saved on exit
            ('simulate', False),              # simulated field and robot, no camera / TF
            ('sim_balls', 300),
            ('sim_patches', 3),
            ('sim_seed', 1),
            ('sim_obstacles', 10),            # round obstacles in the simulated field
            ('sim_speedup', 1.0),             # simulated seconds per real second
        ])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.plan_params = _declare_dataclass(self, 'plan', PlanParams)
        self.core_params = _declare_dataclass(self, 'core', CoreParams)
        map_kwargs = {k: self.declare_parameter(f'map.{k}', v).value for k, v in MAP_FIELDS.items()}

        flat = list(g('fence_points'))
        fence = load_fence(os.path.expanduser(g('fence_file')) if g('fence_file') else None,
                           flat if len(flat) >= 6 else None)
        if fence is None:
            raise RuntimeError('No fence: set fence_file (from fence_survey) or fence_points')
        self.fence = fence
        self.core = CollectCore(fence, self.plan_params, self.core_params, map_kwargs,
                                log=lambda m: self.get_logger().info(m))
        self.frames = (g('map_frame'), g('base_frame'), g('camera_frame'))
        self.require_auto = g('require_auto')
        self.pose_timeout = g('pose_timeout')
        self.fov_cfg = (g('cam_min_range'), g('cam_max_range'), math.radians(g('cam_half_angle_deg')))
        self.ground = (g('ground_check'), g('ground_z'), g('ground_tolerance'))
        self.save_map = os.path.expanduser(g('save_map')) if g('save_map') else ''
        self.dt = 1.0 / g('rate')
        self.auto = False
        self.last_state = None
        self.autostart = g('autostart')

        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel_auto', 10)
        self.state_pub = self.create_publisher(String, 'collect/state', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'collect/markers', 2)
        self.create_subscription(Bool, 'auto_mode', self.on_auto, 10)
        self.create_subscription(Empty, 'collect/start', lambda _m: self.start('topic'), 10)
        self.create_subscription(Empty, 'collect/stop', lambda _m: self.stop('topic'), 10)
        self.create_subscription(Empty, 'collect/resume', lambda _m: self.core.resume(), 10)

        self.sim = None
        if g('simulate'):
            from golf_bot_collect.sim import SimParams, SimWorld
            self.sim = SimWorld(fence, SimParams(n_balls=g('sim_balls'), empty_patches=g('sim_patches'),
                                                 n_obstacles=g('sim_obstacles'), seed=g('sim_seed')))
            drive = inset(fence, self.plan_params.drive_margin)
            cx = sum(p[0] for p in drive) / len(drive)
            cy = sum(p[1] for p in drive) / len(drive)
            x0, y0 = drive[0][0] * 0.8 + cx * 0.2, drive[0][1] * 0.8 + cy * 0.2
            self.sim.reset((x0, y0, math.atan2(cy - y0, cx - x0)))
            self.sim_t = 0.0
            self.sim_speedup = g('sim_speedup')
            self.require_auto = False
            from tf2_ros import TransformBroadcaster
            self.tf_pub = TransformBroadcaster(self)      # map -> base_link for RViz
            self.core.start()
            self.create_timer(0.1 / self.sim_speedup, self.on_sim_camera)
            self.get_logger().info(f'SIMULATION: {g("sim_balls")} balls, speed x{self.sim_speedup}')
        else:
            from tf2_ros import Buffer, TransformListener
            self.tf = Buffer()
            self.tf_listener = TransformListener(self.tf, self)
            self.create_subscription(PoseArray, 'balls/detections', self.on_detections, 10)
            self.create_subscription(PoseArray, 'obstacles/points', self.on_obstacles, 5)
            if not self.require_auto:
                self.get_logger().info('require_auto false: publish /collect/start to begin')
        self.create_timer(self.dt / (self.sim_speedup if self.sim else 1.0), self.on_timer)
        self.create_timer(0.5, self.publish_markers)
        self.get_logger().info(
            f'fence {len(fence)} corners, area {abs(_area(fence)):.0f} m2, lanes '
            f'{self.plan_params.collector_width * (1 - self.plan_params.lane_overlap):.2f} m apart, '
            f'turn radius {self.plan_params.turn_radius:.2f} m')

    # --- start / stop ------------------------------------------------------------------
    def on_auto(self, msg):
        if not self.require_auto:
            return
        if msg.data and not self.auto:
            self.start('AUTO on')
        elif not msg.data and self.auto:
            self.stop('AUTO off')
        self.auto = msg.data

    def start(self, why):
        self.get_logger().info(f'START ({why})')
        self.core.start()

    def stop(self, why):
        self.get_logger().info(f'STOP ({why})')
        self.core.stop()
        self.cmd_pub.publish(Twist())

    # --- inputs ------------------------------------------------------------------------
    def now_s(self):
        return self.sim_t if self.sim else self.get_clock().now().nanoseconds * 1e-9

    def on_detections(self, msg):
        map_f, _, cam_f = self.frames
        tf_opt = tfutil.lookup(self.tf, map_f, msg.header.frame_id, msg.header.stamp)
        tf_cam = tfutil.lookup(self.tf, map_f, cam_f, msg.header.stamp)
        if tf_opt is None or tf_cam is None:
            return
        pts = []
        for p in msg.poses:
            x, y, z = tfutil.apply(tf_opt, (p.position.x, p.position.y, p.position.z))
            if self.ground[0] and abs(z - self.ground[1]) > self.ground[2]:
                continue
            pts.append((x, y))
        cx, cy, cyaw = tfutil.pose2d(tf_cam)
        fov = FieldOfView(cx, cy, cyaw, *self.fov_cfg)
        self.core.observe(pts, fov, self.now_s())

    def on_obstacles(self, msg):
        map_f, _, cam_f = self.frames
        tf = tfutil.lookup(self.tf, map_f, msg.header.frame_id, msg.header.stamp)
        tf_cam = tfutil.lookup(self.tf, map_f, cam_f, msg.header.stamp)
        if tf is None or tf_cam is None:
            return
        pts = [tfutil.apply(tf, (p.position.x, p.position.y, 0.0))[:2] for p in msg.poses]
        cx, cy, cyaw = tfutil.pose2d(tf_cam)
        self.core.observe_obstacles(pts, FieldOfView(cx, cy, cyaw, *self.fov_cfg))

    def on_sim_camera(self):
        fov, dets = self.sim.camera()
        self.core.observe(dets, fov, self.sim_t)
        if self.sim.obstacles:
            self.core.observe_obstacles(self.sim.depth_obstacles(fov), fov)

    def robot_pose(self):
        if self.sim:
            return tuple(self.sim.pose)
        tf = tfutil.lookup(self.tf, self.frames[0], self.frames[1])
        if tf is None or tfutil.age(self, tf) > self.pose_timeout:
            return None
        return tfutil.pose2d(tf)

    # --- control -----------------------------------------------------------------------
    def on_timer(self):
        pose = self.robot_pose()
        if self.autostart and pose is not None:
            self.autostart = False
            self.start('autostart')
        if pose is None:
            if self.core.state not in ('IDLE', 'DONE'):
                self.get_logger().warn('no robot pose (localization lost?): holding',
                                       throttle_duration_sec=2.0)
                self.cmd_pub.publish(Twist())
            return
        v, w = self.core.step(pose, self.now_s())
        if self.sim:
            self.sim.step(v, w, self.dt)
            self.sim_t += self.dt
            self.publish_sim_tf()
        elif self.core.state not in ('IDLE',) or self.last_state not in ('IDLE', None):
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = float(v), float(w)
            self.cmd_pub.publish(cmd)
        if self.core.state != self.last_state:
            self.get_logger().info(f'state {self.core.state}')
            self.last_state = self.core.state
        self.state_pub.publish(String(data=self.core.state))

    def publish_sim_tf(self):
        from geometry_msgs.msg import TransformStamped
        x, y, th = self.sim.pose
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = self.frames[0], self.frames[1]
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(th / 2), math.cos(th / 2)
        self.tf_pub.sendTransform(t)

    # --- RViz --------------------------------------------------------------------------
    def publish_markers(self):
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        frame = self.frames[0]

        def marker(ns, mid, mtype, scale, color):
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
            m.scale.x = m.scale.y = m.scale.z = scale
            m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3] if len(color) > 3 else 1.0)
            m.pose.orientation.w = 1.0
            return m

        def strip(ns, mid, pts, scale, color, closed=False):
            m = marker(ns, mid, Marker.LINE_STRIP, scale, color)
            pts = list(pts) + (list(pts[:1]) if closed else [])
            m.points = [Point(x=float(p[0]), y=float(p[1]), z=0.02) for p in pts]
            return m

        ma.markers.append(strip('fence', 0, self.fence, 0.08, (1.0, 0.2, 0.2), closed=True))
        ma.markers.append(strip('fence', 1, self.core.planner.drive, 0.03, (1.0, 0.6, 0.2), closed=True))
        groups = {'active': [], 'collected': [], 'blocked': [], 'candidate': []}
        for b in self.core.map.balls.values():
            if b.collected:
                groups['collected'].append(b)
            elif b.id in self.core.map.blocked or b.retries > self.core.map.max_retries:
                groups['blocked'].append(b)
            elif b.hits >= self.core.map.confirm_hits:
                groups['active'].append(b)
            else:
                groups['candidate'].append(b)
        colors = {'active': (1.0, 1.0, 1.0), 'collected': (0.2, 0.8, 0.4), 'blocked': (0.9, 0.1, 0.1),
                  'candidate': (0.5, 0.5, 0.5, 0.5)}
        for k, (name, balls) in enumerate(groups.items()):
            m = marker('balls', k, Marker.SPHERE_LIST, 0.08, colors[name])
            m.points = [Point(x=b.x, y=b.y, z=0.04) for b in balls]
            ma.markers.append(m)
        if self.core.path:
            ma.markers.append(strip('plan', 0, [p[:2] for p in self.core.path[self.core.idx:]],
                                    0.04, (0.2, 0.6, 1.0)))
        else:
            d = marker('plan', 0, Marker.LINE_STRIP, 0.04, (0.2, 0.6, 1.0))
            d.action = Marker.DELETE
            ma.markers.append(d)
        pose = self.robot_pose()
        if pose is not None:
            arrow = marker('robot', 0, Marker.ARROW, 0.1, (1.0, 0.9, 0.1))
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.6, 0.12, 0.12
            arrow.pose.position.x, arrow.pose.position.y = pose[0], pose[1]
            arrow.pose.orientation.z, arrow.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
            ma.markers.append(arrow)
            r = self.core.roller_position(pose)
            roller = marker('robot', 1, Marker.CYLINDER, self.core_params.collector_width, (1.0, 0.5, 0.1, 0.7))
            roller.scale.z = 0.05
            roller.pose.position.x, roller.pose.position.y = r
            ma.markers.append(roller)
        occ = self.core.obstacles.occupied()
        m = marker('obstacles', 0, Marker.CUBE_LIST, self.core.obstacles.cell, (0.95, 0.3, 0.1, 0.9))
        m.scale.z = 0.4
        m.points = [Point(x=p[0], y=p[1], z=0.2) for p in occ]
        ma.markers.append(m)
        if self.sim:
            for k, (ox, oy, r) in enumerate(self.sim.obstacles):
                c = marker('sim_obstacles', k, Marker.CYLINDER, 2 * r, (0.3, 0.3, 0.3, 0.5))
                c.scale.z = 1.0
                c.pose.position.x, c.pose.position.y, c.pose.position.z = ox, oy, 0.5
                ma.markers.append(c)
            m = marker('sim', 0, Marker.SPHERE_LIST, 0.05, (0.6, 0.3, 0.9, 0.6))
            m.points = [Point(x=b[0], y=b[1], z=0.01) for b in self.sim.balls]
            ma.markers.append(m)
        self.marker_pub.publish(ma)

    def save(self):
        if not self.save_map:
            return
        data = {'fence': [list(p) for p in self.fence],
                'balls': [{'id': b.id, 'x': round(b.x, 3), 'y': round(b.y, 3), 'hits': b.hits,
                           'collected': b.collected, 'retries': b.retries}
                          for b in self.core.map.balls.values()]}
        with open(self.save_map, 'w') as f:
            yaml.safe_dump(data, f, sort_keys=False)
        self.get_logger().info(f'ball map saved: {self.save_map}')


def _area(poly):
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1])) / 2.0


def main(args=None):
    rclpy.init(args=args)
    node = CollectMission()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        try:
            node.cmd_pub.publish(Twist())
        except Exception:
            pass                       # context already shut down by Ctrl+C
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
