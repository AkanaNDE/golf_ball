"""Measure the fence corners: AprilTags on the boundary signs, seen by the D435i.

Run it with the robot localized (RTAB-Map), drive or carry the camera past every sign, then
stop with Ctrl+C (or publish /fence_survey/save): the averaged tag positions are written as
the fence polygon for collect_mission and geofence_guard.

  ros2 run golf_bot_collect fence_survey --ros-args -p tag_ids:="[0, 1, 2, 3]" \\
      -p output:=~/golf_ws/maps/fence.yaml

tag_ids gives the corner order around the area. Empty = every tag seen, ordered by angle
around their center. A sign counts once seen min_sightings times.
"""

import math
import os

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import ColorRGBA, Empty
from visualization_msgs.msg import Marker, MarkerArray

from golf_bot_collect import tfutil
from golf_bot_collect.geometry import save_fence

FAMILIES = {'36h11': cv2.aruco.DICT_APRILTAG_36h11, '25h9': cv2.aruco.DICT_APRILTAG_25h9,
            '16h5': cv2.aruco.DICT_APRILTAG_16h5}


class FenceSurvey(Node):

    def __init__(self):
        super().__init__('fence_survey')
        self.declare_parameters('', [
            ('tag_family', '36h11'),
            ('tag_ids', [-1]),               # corner order; [-1] = all, ordered by angle
            ('max_range', 6.0),              # m, ignore tags further away (depth too noisy)
            ('min_sightings', 5),
            ('map_frame', 'map'),
            ('output', '~/golf_ws/maps/fence.yaml'),
        ])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.ids = [i for i in g('tag_ids') if i >= 0]
        self.max_range = g('max_range')
        self.min_sightings = g('min_sightings')
        self.map_f = g('map_frame')
        self.output = os.path.expanduser(g('output'))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(FAMILIES[g('tag_family')]), p)
        self.sum = {}                        # id -> [sx, sy, n]

        from tf2_ros import Buffer, TransformListener
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        subs = [Subscriber(self, Image, '/camera/color/image_raw', qos_profile=qos_profile_sensor_data),
                Subscriber(self, Image, '/camera/aligned_depth_to_color/image_raw',
                           qos_profile=qos_profile_sensor_data),
                Subscriber(self, CameraInfo, '/camera/color/camera_info', qos_profile=qos_profile_sensor_data)]
        self.sync = ApproximateTimeSynchronizer(subs, 5, 0.05)
        self.sync.registerCallback(self.on_frame)
        self.marker_pub = self.create_publisher(MarkerArray, 'fence_survey/markers', 2)
        self.create_subscription(Empty, 'fence_survey/save', lambda _m: self.save(), 10)
        self.create_timer(1.0, self.report)
        self.get_logger().info(f'Looking for tags {self.ids or "(all)"}; Ctrl+C saves {self.output}')

    def on_frame(self, color, depth, info):
        img = np.frombuffer(color.data, np.uint8).reshape(color.height, color.width, -1)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if color.encoding == 'rgb8' else cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return
        tf = tfutil.lookup(self.tf, self.map_f, color.header.frame_id, color.header.stamp)
        if tf is None:
            return
        dep = np.frombuffer(depth.data, np.uint16).reshape(depth.height, depth.width)
        fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
        for c, i in zip(corners, ids.flatten()):
            i = int(i)
            if self.ids and i not in self.ids:
                continue
            quad = c.reshape(4, 2).astype(np.int32)
            mask = np.zeros(dep.shape, np.uint8)
            cv2.fillConvexPoly(mask, quad, 1)
            d = dep[(mask > 0) & (dep > 0)]
            if d.size < 10:
                continue
            z = float(np.median(d)) * 0.001
            if z > self.max_range:
                continue
            u, v = c.reshape(4, 2).mean(axis=0)
            x, y, _ = tfutil.apply(tf, ((u - cx) * z / fx, (v - cy) * z / fy, z))
            s = self.sum.setdefault(i, [0.0, 0.0, 0])
            s[0] += x
            s[1] += y
            s[2] += 1

    def corners(self):
        pts = {i: (s[0] / s[2], s[1] / s[2]) for i, s in self.sum.items() if s[2] >= self.min_sightings}
        if self.ids:
            return [(i, pts[i]) for i in self.ids if i in pts]
        if not pts:
            return []
        mx = sum(p[0] for p in pts.values()) / len(pts)
        my = sum(p[1] for p in pts.values()) / len(pts)
        return sorted(pts.items(), key=lambda kv: math.atan2(kv[1][1] - my, kv[1][0] - mx))

    def report(self):
        found = self.corners()
        want = len(self.ids) if self.ids else '?'
        self.get_logger().info(f'corners {len(found)}/{want}: ' +
                               ', '.join(f'{i}=({p[0]:.2f},{p[1]:.2f}) n={self.sum[i][2]}' for i, p in found))
        ma = MarkerArray()
        m = Marker()
        m.header.frame_id = self.map_f
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type = 'fence_survey', 0, Marker.LINE_STRIP
        m.scale.x = 0.08
        m.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=1.0)
        m.pose.orientation.w = 1.0
        pts = [p for _, p in found]
        m.points = [Point(x=p[0], y=p[1], z=0.05) for p in pts + pts[:1]]
        ma.markers.append(m)
        self.marker_pub.publish(ma)

    def save(self):
        found = self.corners()
        if len(found) < 3:
            self.get_logger().warn(f'only {len(found)} corners measured: fence not saved')
            return
        os.makedirs(os.path.dirname(self.output), exist_ok=True)
        save_fence(self.output, [p for _, p in found], {'tag_ids': [i for i, _ in found]})
        self.get_logger().info(f'fence saved: {self.output}')


def main(args=None):
    rclpy.init(args=args)
    node = FenceSurvey()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
