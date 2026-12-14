"""Map of golf balls seen inside the fence, plus which parts of the area were looked at.

Each detection (x, y in the map frame) is matched to the nearest known ball within
assoc_radius, else it starts a new candidate. A ball counts (confirmed) after confirm_hits
sightings, so single false detections never drive the robot. A ball that should have been
visible but was not seen miss_to_remove times is dropped (taken by someone, or a false hit).

Collection: when the roller passes over a ball it is marked collected and leaves the plan.
If the camera sees it again later at the same place, the pass missed it: it becomes active
again (retries counts how often).

The grid records which cells the camera has looked at, so "seen, no balls" (skip it) is
different from "never looked" (worth exploring).
"""

import math
from dataclasses import dataclass, field

from golf_bot_collect.geometry import contains


@dataclass
class Ball:
    id: int
    x: float
    y: float
    hits: int = 1
    misses: int = 0
    last_seen: float = 0.0
    collected: bool = False
    collected_at: float = -1.0
    retries: int = 0
    w: float = 1.0                      # weight of the averaged position

    @property
    def xy(self):
        return (self.x, self.y)


@dataclass
class FieldOfView:
    """Ground area the camera sees: a wedge in front of the camera."""
    x: float
    y: float
    yaw: float
    min_range: float = 0.4
    max_range: float = 4.0
    half_angle: float = math.radians(30.0)

    def sees(self, p, margin=0.0):
        dx, dy = p[0] - self.x, p[1] - self.y
        r = math.hypot(dx, dy)
        if not (self.min_range + margin <= r <= self.max_range - margin):
            return False
        bearing = math.atan2(dy, dx) - self.yaw
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        return abs(bearing) <= self.half_angle - (margin / max(r, 1e-6))


@dataclass
class BallMap:
    fence: list = None                  # polygon; balls outside are ignored
    assoc_radius: float = 0.15          # m, same ball if closer than this (at the camera)
    assoc_per_m: float = 0.04           # m added per m of range (depth noise grows with range)
    confirm_hits: int = 3               # sightings before a ball is trusted
    miss_to_remove: int = 6             # expected-but-not-seen frames before a ball is dropped
    cell: float = 1.0                   # m, grid for "looked at" bookkeeping
    max_retries: int = 2                # missed pick-ups before a ball is given up
    balls: dict = field(default_factory=dict)
    seen_cells: set = field(default_factory=set)
    blocked: set = field(default_factory=set)   # ids skipped for now (robot could not reach them)
    _next_id: int = 0
    collected_count: int = 0

    # --- updates ---------------------------------------------------------------------
    def update(self, detections, fov, t):
        """detections: [(x, y), ...] in the map frame from one camera frame taken from fov."""
        self.mark_seen(fov)
        self._frames = getattr(self, '_frames', 0) + 1
        if self._frames % 20 == 0:
            self._merge_close()
        matched = set()
        for p in detections:
            if self.fence is not None and not contains(self.fence, p):
                continue
            gate = self.assoc_radius + self.assoc_per_m * math.hypot(p[0] - fov.x, p[1] - fov.y)
            b = self._nearest(p, exclude=matched, radius=gate)
            if b is None:
                b = Ball(self._next_id, p[0], p[1], last_seen=t)
                self.balls[b.id] = b
                self._next_id += 1
            else:
                w = min(b.w, 10.0)            # running mean, keeps following slow drift
                b.x = (b.x * w + p[0]) / (w + 1)
                b.y = (b.y * w + p[1]) / (w + 1)
                b.w += 1
                b.hits += 1
                b.misses = 0
                b.last_seen = t
                if b.collected:
                    # still lying there: the pass missed it
                    b.collected = False
                    b.retries += 1
                    self.collected_count -= 1
            matched.add(b.id)
        # balls in view that were not detected
        for b in list(self.balls.values()):
            if b.id in matched or not fov.sees(b.xy, margin=0.2):
                continue
            b.misses += 1
            if b.misses >= self.miss_to_remove:
                if not b.collected:
                    del self.balls[b.id]       # gone or a false hit
                # collected and confirmed gone: keep it as collected
                b.misses = self.miss_to_remove

    def mark_seen(self, fov):
        c = self.cell
        r = fov.max_range
        for i in range(int(math.floor((fov.x - r) / c)), int(math.floor((fov.x + r) / c)) + 1):
            for j in range(int(math.floor((fov.y - r) / c)), int(math.floor((fov.y + r) / c)) + 1):
                if (i, j) not in self.seen_cells and fov.sees(((i + 0.5) * c, (j + 0.5) * c)):
                    self.seen_cells.add((i, j))

    def collect_along(self, roller_xy, width, t):
        """Roller center at roller_xy, collector `width` wide: balls under it are collected."""
        n = 0
        for b in self.balls.values():
            if not b.collected and math.hypot(b.x - roller_xy[0], b.y - roller_xy[1]) <= width / 2:
                b.collected = True
                b.collected_at = t
                b.misses = 0
                self.collected_count += 1
                n += 1
        return n

    # --- queries ---------------------------------------------------------------------
    def active(self):
        """Confirmed balls still to collect."""
        return [b for b in self.balls.values()
                if not b.collected and b.hits >= self.confirm_hits and b.retries <= self.max_retries
                and b.id not in self.blocked]

    def cell_of(self, p):
        return (int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell)))

    def unseen_cells(self):
        """Grid cells inside the fence the camera has never looked at."""
        if self.fence is None:
            return []
        xs = [p[0] for p in self.fence]
        ys = [p[1] for p in self.fence]
        c = self.cell
        out = []
        for i in range(int(math.floor(min(xs) / c)), int(math.floor(max(xs) / c)) + 1):
            for j in range(int(math.floor(min(ys) / c)), int(math.floor(max(ys) / c)) + 1):
                if (i, j) not in self.seen_cells and contains(self.fence, ((i + 0.5) * c, (j + 0.5) * c)):
                    out.append((i, j))
        return out

    def _merge_close(self):
        """Duplicates of one ball (noisy far sightings): merge entries closer than assoc_radius."""
        items = sorted(self.balls.values(), key=lambda b: (b.x, b.y))
        r = self.assoc_radius
        for i, a in enumerate(items):
            if a.id not in self.balls:
                continue
            for b in items[i + 1:]:
                if b.x - a.x > r:
                    break
                if b.id in self.balls and math.hypot(a.x - b.x, a.y - b.y) < r \
                        and a.collected == b.collected:
                    w = a.w + b.w
                    a.x, a.y = (a.x * a.w + b.x * b.w) / w, (a.y * a.w + b.y * b.w) / w
                    a.w, a.hits = w, a.hits + b.hits
                    if b.collected:
                        self.collected_count -= 1
                    del self.balls[b.id]

    def _nearest(self, p, exclude=(), radius=None):
        best, bd = None, self.assoc_radius if radius is None else radius
        for b in self.balls.values():
            if b.id in exclude:
                continue
            d = math.hypot(b.x - p[0], b.y - p[1])
            if d <= bd:
                best, bd = b, d
        return best
