"""Small TF helpers (no tf2_geometry_msgs needed)."""

import math

from rclpy.duration import Duration
from rclpy.time import Time


def lookup(buffer, target, source, stamp=None, timeout=0.0):
    """TransformStamped target <- source at stamp (latest if None); None if unavailable.

    Never waits by default: in a single-threaded node a waiting lookup blocks the very
    callbacks that would deliver the transform (and /clock in simulation).
    """
    try:
        t = Time() if stamp is None else Time.from_msg(stamp)
        return buffer.lookup_transform(target, source, t, timeout=Duration(seconds=timeout))
    except Exception:
        if stamp is None:
            return None
        try:                       # not buffered yet at that stamp: newest one instead
            return buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=0.0))
        except Exception:
            return None


def rotate(q, v):
    """Rotate vector v by quaternion q (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # v' = v + 2 w (q x v) + 2 q x (q x v)
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    cx2, cy2, cz2 = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (vx + 2 * (w * cx + cx2), vy + 2 * (w * cy + cy2), vz + 2 * (w * cz + cz2))


def apply(tf, p):
    """Point p (x, y, z) from the source frame into the target frame of tf."""
    r = tf.transform.rotation
    t = tf.transform.translation
    x, y, z = rotate((r.x, r.y, r.z, r.w), p)
    return (x + t.x, y + t.y, z + t.z)


def yaw(tf):
    r = tf.transform.rotation
    return math.atan2(2.0 * (r.w * r.z + r.x * r.y), 1.0 - 2.0 * (r.y * r.y + r.z * r.z))


def pose2d(tf):
    return (tf.transform.translation.x, tf.transform.translation.y, yaw(tf))


def age(node, tf):
    return (node.get_clock().now() - Time.from_msg(tf.header.stamp)).nanoseconds * 1e-9
