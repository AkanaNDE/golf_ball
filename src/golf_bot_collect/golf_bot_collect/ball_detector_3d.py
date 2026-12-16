"""Golf balls in 3D from the RealSense D435i: YOLO on the colour image + aligned depth.

For every processed frame (also frames with no ball, the mission needs them to know what
the camera looked at) it publishes the balls as points in the colour optical frame:

  in   /camera/color/image_raw                       sensor_msgs/Image
  in   /camera/aligned_depth_to_color/image_raw      sensor_msgs/Image (16UC1, mm)
  in   /camera/color/camera_info                     sensor_msgs/CameraInfo
  out  /balls/detections   geometry_msgs/PoseArray   frame = colour optical frame, stamp = image
  out  /balls/image        sensor_msgs/Image         annotated (publish_image)

A box counts as a ball only if its depth is valid and its size in pixels matches a 42.7 mm
ball at that depth (rejects white flowers, paper, reflections far away).
"""

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


class BallDetector3D(Node):

    def __init__(self):
        super().__init__('ball_detector_3d')
        self.declare_parameters('', [
            ('model', 'auto'),               # auto = golf_bot_vision's golf_ball_yolo11n
            ('imgsz', 640),
            ('confidence', 0.35),
            ('max_rate', 10.0),              # Hz of YOLO runs
            ('min_range', 0.3),              # m, D435i minimum depth
            ('max_range', 5.0),              # m, depth beyond this is too noisy
            ('ball_diameter', 0.0427),       # m
            ('size_tolerance', 0.6),         # accept box size within (1 -/+ this) x expected
            ('depth_patch', 0.5),            # fraction of the box (center) used for the depth median
            ('publish_image', True),
            ('show_window', False),          # OpenCV window with boxes and distances (needs a display)
            ('print_period', 1.0),           # s between distance printouts in the terminal (0 = off)
        ])
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.conf, self.imgsz = g('confidence'), g('imgsz')
        self.min_r, self.max_r = g('min_range'), g('max_range')
        self.ball_d, self.tol, self.patch = g('ball_diameter'), g('size_tolerance'), g('depth_patch')
        self.publish_image = g('publish_image')
        self.show_window = g('show_window')
        self.print_period = g('print_period')
        self.last_print = 0.0
        self.t_prev = None
        self.fps = 0.0

        from ultralytics import YOLO
        model = g('model')
        if model == 'auto':
            from golf_bot_vision.golf_ball_detector import GolfBallDetector
            model = GolfBallDetector.resolve_model('auto')
        self.get_logger().info(f'Loading YOLO model {model}')
        self.model = YOLO(model, task='detect')

        subs = [Subscriber(self, Image, '/camera/color/image_raw', qos_profile=qos_profile_sensor_data),
                Subscriber(self, Image, '/camera/aligned_depth_to_color/image_raw',
                           qos_profile=qos_profile_sensor_data),
                Subscriber(self, CameraInfo, '/camera/color/camera_info', qos_profile=qos_profile_sensor_data)]
        self.sync = ApproximateTimeSynchronizer(subs, 5, 0.05)
        self.sync.registerCallback(self.on_frame)
        self.latest = None
        self.det_pub = self.create_publisher(PoseArray, 'balls/detections', 10)
        self.img_pub = self.create_publisher(Image, 'balls/image', 2)
        self.create_timer(1.0 / g('max_rate'), self.on_timer)

    def on_frame(self, color, depth, info):
        self.latest = (color, depth, info)     # YOLO is slower than the camera: keep the newest

    def on_timer(self):
        if self.latest is None:
            return
        color, depth, info = self.latest
        self.latest = None
        img = np.frombuffer(color.data, np.uint8).reshape(color.height, color.width, -1)
        if color.encoding == 'rgb8':
            img = img[:, :, ::-1]                 # YOLO (ultralytics) expects BGR like OpenCV
        dep = np.frombuffer(depth.data, np.uint16).reshape(depth.height, depth.width)
        fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]

        res = self.model.predict(np.ascontiguousarray(img), imgsz=self.imgsz, conf=self.conf,
                                 verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
        out = PoseArray()
        out.header = color.header
        kept = []
        for x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            px0 = int(x1 + w * (1 - self.patch) / 2)
            px1 = int(x2 - w * (1 - self.patch) / 2) + 1
            py0 = int(y1 + h * (1 - self.patch) / 2)
            py1 = int(y2 - h * (1 - self.patch) / 2) + 1
            d = dep[max(py0, 0):py1, max(px0, 0):px1]
            d = d[d > 0]
            if d.size == 0:
                continue
            z = float(np.median(d)) * 0.001 + self.ball_d / 2     # surface -> ball center
            if not self.min_r <= z <= self.max_r:
                continue
            expected = fx * self.ball_d / z
            size = (w + h) / 2.0
            if not (1 - self.tol) * expected <= size <= (1 + self.tol) * expected:
                continue
            u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            p = Pose()
            p.position.x = (u - cx) * z / fx
            p.position.y = (v - cy) * z / fy
            p.position.z = z
            p.orientation.w = 1.0
            out.poses.append(p)
            dist = float(np.sqrt(p.position.x ** 2 + p.position.y ** 2 + z * z))
            kept.append((x1, y1, x2, y2, z, dist, p.position.x))
        self.det_pub.publish(out)

        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t_prev is not None and now > self.t_prev:
            self.fps = 0.8 * self.fps + 0.2 / (now - self.t_prev)
        self.t_prev = now
        if self.print_period > 0 and now - self.last_print >= self.print_period:
            self.last_print = now
            txt = ', '.join(f'{d:.2f} m ({"right" if x > 0 else "left"} {abs(x):.2f} m)'
                            for *_, d, x in sorted(kept, key=lambda k: k[5]))
            self.get_logger().info(f'{len(kept)} balls: {txt}' if kept else 'no ball')

        want_pub = self.publish_image and self.img_pub.get_subscription_count()
        if want_pub or self.show_window:
            import cv2
            vis = img.copy()
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
            for x1, y1, x2, y2, z, dist, _ in kept:
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                label = f'{dist:.2f} m'
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                ty = int(y1) - 6 if y1 > th + 10 else int(y2) + th + 6
                cv2.rectangle(vis, (int(x1), ty - th - 4), (int(x1) + tw + 4, ty + 4), (0, 0, 0), -1)
                cv2.putText(vis, label, (int(x1) + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(vis, f'{len(kept)} balls  {self.fps:.1f} Hz  (green = ball, red = rejected)',
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            if self.show_window:
                cv2.imshow('golf balls (D435i)', vis)
                cv2.waitKey(1)
        if want_pub:
            m = Image()
            m.header = color.header
            m.height, m.width = vis.shape[:2]
            m.encoding = 'bgr8'
            m.step = m.width * 3
            m.data = vis.tobytes()
            self.img_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = BallDetector3D()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
