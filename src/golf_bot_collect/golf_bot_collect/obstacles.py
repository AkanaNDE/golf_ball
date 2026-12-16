"""Obstacles in front of the robot: a memory grid for planning and the distance along the
path the robot is about to drive (for the safety stop). No ROS here.

Obstacle points come from the D435i depth image (obstacle_guard), already reduced to points
between z_min and z_max above the ground, so grass and golf balls are not obstacles.

ObstacleMap (map frame) remembers occupied 0.2 m cells. A cell counts after hits_to_confirm
sightings and is forgotten after it was in view misses_to_clear times without a point in
it (a person who walked away). The planner keeps every path clearance away from it.
"""

import math
from dataclasses import dataclass, field


def path_distance(points, v, w, half_width, max_dist):
    """Distance along the arc the robot drives with (v, w) to the first obstacle point.

    points: [(x, y), ...] in the robot frame (x forward). A point blocks the path if it is
    within half_width of the arc and ahead of the robot. Returns max_dist if nothing blocks.
    """
    best = max_dist
    if v < 0:
        return best                      # reversing: the camera looks forward only
    k = w / v if abs(v) > 1e-3 else 0.0
    if abs(k) < 1e-3:
        for x, y in points:
            if 0.0 <= x < best and abs(y) <= half_width:
                best = x
        return best
    R = 1.0 / k                          # + = centre on the left
    for x, y in points:
        r = math.hypot(x, y - R)
        if abs(r - abs(R)) > half_width:
            continue
        cross, dot = R * x, -R * (y - R)
        th = math.atan2(cross, dot)
        if R < 0:
            th = -th
        th %= 2.0 * math.pi
        along = abs(R) * th
        if th < math.pi and along < best:
            best = along
    return best


def speed_limit(dist, stop_dist, slow_dist):
    """Fraction of the commanded forward speed allowed with an obstacle dist ahead."""
    if dist <= stop_dist:
        return 0.0
    if dist >= slow_dist:
        return 1.0
    return (dist - stop_dist) / (slow_dist - stop_dist)


@dataclass
class ObstacleMap:
    cell: float = 0.2
    hits_to_confirm: int = 2
    misses_to_clear: int = 15
    cells: dict = field(default_factory=dict)    # (i, j) -> [hits, misses]

    def key(self, p):
        return (int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell)))

    def update(self, points, fov=None):
        """points in the map frame from one depth frame; fov: FieldOfView it covered."""
        seen = set()
        for p in points:
            k = self.key(p)
            if k in seen:
                continue
            seen.add(k)
            c = self.cells.setdefault(k, [0, 0])
            c[0] += 1
            c[1] = 0
        if fov is None:
            return
        for k, c in list(self.cells.items()):
            if k in seen:
                continue
            centre = ((k[0] + 0.5) * self.cell, (k[1] + 0.5) * self.cell)
            if fov.sees(centre, margin=0.1):
                c[1] += 1
                if c[1] >= self.misses_to_clear:
                    del self.cells[k]

    def occupied(self):
        return [((k[0] + 0.5) * self.cell, (k[1] + 0.5) * self.cell)
                for k, c in self.cells.items() if c[0] >= self.hits_to_confirm]

    def blocked(self, p, clearance):
        """True if an occupied cell is within clearance of p."""
        n = int(math.ceil(clearance / self.cell)) + 1
        i0, j0 = self.key(p)
        for i in range(i0 - n, i0 + n + 1):
            for j in range(j0 - n, j0 + n + 1):
                c = self.cells.get((i, j))
                if c is None or c[0] < self.hits_to_confirm:
                    continue
                cx, cy = (i + 0.5) * self.cell, (j + 0.5) * self.cell
                if math.hypot(cx - p[0], cy - p[1]) <= clearance + self.cell * 0.71:
                    return True
        return False

    def inflated(self, clearance):
        """Set of cell keys within clearance of an occupied cell (fast path checks)."""
        n = int(math.ceil(clearance / self.cell))
        r2 = (clearance / self.cell + 0.71) ** 2
        offs = [(di, dj) for di in range(-n, n + 1) for dj in range(-n, n + 1) if di * di + dj * dj <= r2]
        out = set()
        for k, c in self.cells.items():
            if c[0] >= self.hits_to_confirm:
                out.update((k[0] + di, k[1] + dj) for di, dj in offs)
        return out

    def first_blocked(self, pts, clearance):
        """Index of the first path point within clearance of an obstacle, or None."""
        if not self.cells:
            return None
        for k, p in enumerate(pts):
            if self.blocked(p, clearance):
                return k
        return None
