"""2D polygon helpers for the collection fence (no ROS, no shapely).

A fence is a list of (x, y) corners in the map frame, in order around the area (either
direction). It must be simple (edges do not cross); convex is safest for inset().
"""

import math

import yaml


def signed_area(poly):
    a = 0.0
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        a += x1 * y2 - x2 * y1
    return a / 2.0


def ccw(poly):
    """Same polygon, counter-clockwise."""
    poly = [tuple(map(float, p)) for p in poly]
    return poly if signed_area(poly) > 0 else poly[::-1]


def contains(poly, p):
    """Point in polygon (ray casting)."""
    x, y = p
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xc > x:
                inside = not inside
    return inside


def dist_to_segment(p, a, b):
    px, py = p
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def signed_distance(poly, p):
    """Distance to the boundary: + inside, - outside (m)."""
    d = min(dist_to_segment(p, a, b) for a, b in zip(poly, poly[1:] + poly[:1]))
    return d if contains(poly, p) else -d


def _line_intersection(p1, d1, p2, d2):
    """Intersection of lines p1 + t d1 and p2 + s d2 (None if parallel)."""
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def inset(poly, d):
    """Polygon shrunk by d metres (every edge moved inward). None if it vanishes.

    Exact for convex polygons; for concave ones it is the usual mitred offset and is
    rejected when it turns inside out.
    """
    poly = ccw(poly)
    n = len(poly)
    if d == 0:
        return poly
    lines = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ex, ey = b[0] - a[0], b[1] - a[1]
        L = math.hypot(ex, ey)
        nx, ny = -ey / L, ex / L                      # left normal = inward for CCW
        lines.append(((a[0] + nx * d, a[1] + ny * d), (ex, ey)))
    out = []
    for i in range(n):
        p = _line_intersection(*lines[i - 1], *lines[i])
        if p is None:                                  # collinear edges: keep the offset vertex
            p = lines[i][0]
        out.append(p)
    if signed_area(out) <= 0:
        return None
    # every vertex must be at least ~d inside the original
    if any(signed_distance(poly, p) < d * 0.5 for p in out):
        return None
    return out


def clip_line(poly, p, u):
    """Intervals of t where p + t u (u unit) is inside poly, sorted [(t0, t1), ...]."""
    ts = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        e = (b[0] - a[0], b[1] - a[1])
        den = u[0] * e[1] - u[1] * e[0]
        if abs(den) < 1e-12:
            continue
        w = (a[0] - p[0], a[1] - p[1])
        t = (w[0] * e[1] - w[1] * e[0]) / den
        s = (w[0] * u[1] - w[1] * u[0]) / den
        if 0.0 <= s < 1.0:
            ts.append(t)
    ts.sort()
    out = []
    for t0, t1 in zip(ts[::2], ts[1::2]):
        if t1 - t0 > 1e-9:
            out.append((t0, t1))
    return out


def bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def load_fence(path=None, flat=None):
    """Fence corners from a YAML file ({'fence': [[x, y], ...]}) or a flat [x1, y1, x2, ...]."""
    if path:
        with open(path) as f:
            data = yaml.safe_load(f)
        pts = data['fence'] if isinstance(data, dict) else data
        return ccw([tuple(p) for p in pts])
    if flat and len(flat) >= 6:
        return ccw(list(zip(flat[0::2], flat[1::2])))
    return None


def save_fence(path, poly, extra=None):
    data = {'fence': [[round(x, 3), round(y, 3)] for x, y in poly]}
    if extra:
        data.update(extra)
    with open(path, 'w') as f:
        yaml.safe_dump(data, f, sort_keys=False)
