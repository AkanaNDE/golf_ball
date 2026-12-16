"""Simulated field for testing the collection logic without the robot.

Balls are spread over the fenced area with a few empty patches. The robot is a unicycle
towing the collector (hitch d behind the robot center, roller L behind the hitch; same
model as golf_bot_control.trailer_kinematics). Commands go through the same TrailerLimiter
as on the robot. The camera sees a wedge in front with range-dependent misses, position
noise and occasional false detections. A ball is collected when the roller passes over it.
"""

import math
import random
from dataclasses import dataclass, field

from golf_bot_collect.ball_map import FieldOfView
from golf_bot_collect.geometry import bbox, contains, signed_distance

try:
    from golf_bot_control.trailer_kinematics import TrailerLimiter, TrailerParams, beta_dot
except ImportError:          # golf_bot_control not on the path: same equations, no limiter
    TrailerLimiter = None

    def beta_dot(beta, v, w, d, L):
        return w * (1.0 + d / L * math.cos(beta)) - v / L * math.sin(beta)


@dataclass
class SimParams:
    n_balls: int = 300
    empty_patches: int = 3           # round areas without balls
    patch_radius: float = 3.0        # m
    hitch_d: float = 0.29            # m, robot center -> yaw joint
    trailer_L: float = 0.70          # m, yaw joint -> roller
    collector_width: float = 0.44
    cam_x: float = 0.25              # m, camera ahead of the robot center
    cam_min_range: float = 0.4
    cam_max_range: float = 4.0
    cam_half_angle: float = math.radians(32.0)
    detect_prob_near: float = 0.95   # within 2.5 m
    detect_prob_far: float = 0.6     # at max range
    noise: float = 0.03              # m at 1 m, grows with range
    false_rate: float = 0.03         # false detections per frame
    yaw_noise: float = 0.02          # rad/s
    n_obstacles: int = 0             # round obstacles (poles, bins, a person standing)
    obstacle_radius: tuple = (0.15, 0.8)   # m, random between
    half_width: float = 0.235        # m, robot half width (collision check)
    use_limiter: bool = True         # False when the real trailer_guard is in the command chain
    yaw_efficiency: float = 1.0      # real / commanded yaw rate (skid slip; ground test ~0.2)
    seed: int = 1


@dataclass
class SimWorld:
    fence: list
    p: SimParams = field(default_factory=SimParams)

    def __post_init__(self):
        self.rng = random.Random(self.p.seed)
        x0, y0, x1, y1 = bbox(self.fence)
        patches = []
        for _ in range(self.p.empty_patches):
            while True:
                c = (self.rng.uniform(x0, x1), self.rng.uniform(y0, y1))
                if contains(self.fence, c):
                    patches.append(c)
                    break
        self.patches = patches
        self.obstacles = []
        while len(self.obstacles) < self.p.n_obstacles:
            c = (self.rng.uniform(x0, x1), self.rng.uniform(y0, y1))
            r = self.rng.uniform(*self.p.obstacle_radius)
            if signed_distance(self.fence, c) > r + 1.0:
                self.obstacles.append((c[0], c[1], r))
        self.balls = []
        while len(self.balls) < self.p.n_balls:
            b = (self.rng.uniform(x0, x1), self.rng.uniform(y0, y1))
            if contains(self.fence, b) and all(math.hypot(b[0] - c[0], b[1] - c[1]) > self.p.patch_radius
                                               for c in patches) \
                    and all(math.hypot(b[0] - o[0], b[1] - o[1]) > o[2] + 0.05 for o in self.obstacles):
                self.balls.append(b)
        self.min_obstacle = float('inf')     # closest robot center to an obstacle surface
        self.initial = list(self.balls)
        self.collected = []
        self.pose = None
        self.beta = 0.0
        self.min_fence = float('inf')
        self.min_fence_roller = float('inf')
        self.limiter = TrailerLimiter(TrailerParams(d=self.p.hitch_d, L=self.p.trailer_L)) \
            if TrailerLimiter else None
        self.path = []
        self.roller_path = []
        self.collect_times = []
        self.t = 0.0

    def reset(self, pose):
        self.pose = list(pose)
        self.beta = 0.0

    def roller(self):
        x, y, th = self.pose
        hx, hy = x - self.p.hitch_d * math.cos(th), y - self.p.hitch_d * math.sin(th)
        tt = th - self.beta
        return hx - self.p.trailer_L * math.cos(tt), hy - self.p.trailer_L * math.sin(tt)

    def step(self, v, w, dt):
        if self.limiter and self.p.use_limiter:
            v, w = self.limiter.limit(v, w, self.beta)
        w_real = w * self.p.yaw_efficiency + self.rng.gauss(0, self.p.yaw_noise)
        self.t += dt
        x, y, th = self.pose
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += w_real * dt
        self.beta += beta_dot(self.beta, v, w_real, self.p.hitch_d, self.p.trailer_L) * dt
        self.pose = [x, y, math.atan2(math.sin(th), math.cos(th))]
        r = self.roller()
        keep = []
        for b in self.balls:
            if math.hypot(b[0] - r[0], b[1] - r[1]) <= self.p.collector_width / 2:
                self.collected.append(b)
                self.collect_times.append(self.t)
            else:
                keep.append(b)
        self.balls = keep
        self.min_fence = min(self.min_fence, signed_distance(self.fence, (x, y)))
        for ox, oy, rad in self.obstacles:
            self.min_obstacle = min(self.min_obstacle, math.hypot(x - ox, y - oy) - rad)
        self.min_fence_roller = min(self.min_fence_roller, signed_distance(self.fence, r))
        if not self.path or math.hypot(x - self.path[-1][0], y - self.path[-1][1]) > 0.05:
            self.path.append((x, y))
            self.roller_path.append(r)
        return v, w

    def camera(self):
        """FieldOfView of the camera and the (noisy) detections in the map frame."""
        x, y, th = self.pose
        cx, cy = x + self.p.cam_x * math.cos(th), y + self.p.cam_x * math.sin(th)
        fov = FieldOfView(cx, cy, th, self.p.cam_min_range, self.p.cam_max_range, self.p.cam_half_angle)
        dets = []
        for b in self.balls:
            if not fov.sees(b):
                continue
            r = math.hypot(b[0] - cx, b[1] - cy)
            pd = self.p.detect_prob_near if r < 2.5 else self.p.detect_prob_far
            if self.rng.random() < pd:
                s = self.p.noise * max(1.0, r)
                dets.append((b[0] + self.rng.gauss(0, s), b[1] + self.rng.gauss(0, s)))
        if self.rng.random() < self.p.false_rate:
            r = self.rng.uniform(fov.min_range, fov.max_range)
            a = th + self.rng.uniform(-fov.half_angle, fov.half_angle)
            dets.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return fov, dets

    def depth_obstacles(self, fov, step=0.1):
        """Obstacle surface points the depth camera sees (map frame), front side only."""
        pts = []
        for ox, oy, r in self.obstacles:
            d = math.hypot(ox - fov.x, oy - fov.y)
            if d - r > fov.max_range or d < 1e-6:
                continue
            facing = math.atan2(fov.y - oy, fov.x - ox)
            n = max(3, int(math.pi * r / step))
            for k in range(n + 1):
                a = facing - math.pi / 2 + math.pi * k / n
                p = (ox + r * math.cos(a), oy + r * math.sin(a))
                if fov.sees(p):
                    pts.append(p)
        return pts
