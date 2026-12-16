"""Collection mission logic without ROS: ball map + planner + path following + safety.

    core = CollectCore(fence)
    core.start()
    every camera frame:  core.observe([(x, y), ...], FieldOfView(...), t)
    every control step:  v, w = core.step((x, y, yaw), t)

States
  IDLE     waiting for start()
  PLAN     (re)plan from the current pose and ball map
  FOLLOW   pure pursuit along the plan; replans after a collection lane when the map changed
           or replan_period passed, and whenever the robot drifts off the path
  UNLOAD   basket full: drive to dump_pose, stop and wait for resume()
  DONE     no balls left to collect and nothing left to explore
  HOLD     the next motion would take the robot too close to the fence: stopped, replans
  BACKUP   no path from here (cornered): reverse slowly and straight, then replan
  WAIT     obstacle on the path close ahead: stopped; replans around it after obstacle_wait
           (a person usually walks away before that)
"""

import math
from dataclasses import dataclass

from golf_bot_collect.ball_map import BallMap
from golf_bot_collect.geometry import signed_distance
from golf_bot_collect.obstacles import ObstacleMap, path_distance, speed_limit
from golf_bot_collect.planner import Planner, PlanParams


@dataclass
class CoreParams:
    lookahead: float = 0.5           # m, pure pursuit
    goal_tolerance: float = 0.3      # m
    max_cross_track: float = 0.8     # m off the path -> replan
    replan_period: float = 20.0      # s, replan at most this often after a lane (map changed)
    min_speed: float = 0.08          # m/s
    decel: float = 0.4               # m/s^2, slowing down toward the end of the plan
    max_curvature: float = 1.0 / 1.2  # 1/m, command limit (trailer_guard limits again)
    body_margin: float = 0.35        # m, robot center never closer than this to the fence
    stop_horizon: float = 0.8        # s, look this far ahead for the fence check
    capacity: int = 300              # balls the basket holds
    dump_pose: tuple = None          # (x, y, yaw) to unload; None = stop where it is
    explore_first: bool = False      # True: sweep never-seen parts before collecting anything;
    #                                  False: collect known balls, explore when none are left
    explore_until: float = 0.05      # stop exploring when this fraction of cells is unseen
    hitch_d: float = 0.29            # m, robot center -> yaw joint
    trailer_L: float = 0.70          # m, yaw joint -> roller
    collector_width: float = 0.44    # m
    collect_fraction: float = 0.8    # count a ball collected within this x width/2 of the roller
    stall_time: float = 15.0         # s without progress along the path -> skip those balls
    block_time: float = 120.0        # s a skipped ball is left alone
    backup_distance: float = 1.0     # m reversed straight when cornered
    backup_speed: float = 0.08       # m/s (trailer_guard allows max_reverse 0.10)
    max_backups: int = 3             # in a row, then give up (DONE)
    obstacle_stop: float = 0.8       # m along the path: stop for an obstacle closer than this
    obstacle_slow: float = 2.0       # m: slow down linearly from here to obstacle_stop
    obstacle_check: float = 4.0      # m of the planned path checked against the obstacle map
    obstacle_wait: float = 5.0       # s stopped before replanning around the obstacle
    half_width: float = 0.30         # m, robot half width + margin for the path corridor


class CollectCore:

    def __init__(self, fence, plan_params=None, params=None, map_kwargs=None, log=print):
        self.p = params or CoreParams()
        self.plan_params = plan_params or PlanParams()
        self.planner = Planner(fence, self.plan_params)
        self.obstacles = ObstacleMap()
        self.planner.obstacles = self.obstacles
        self.wait_since = None
        self.last_obstacle_plan = -1e9
        self.fence = self.planner.fence
        self.map = BallMap(fence=fence, **(map_kwargs or {}))
        self.log = log
        self.state = 'IDLE'
        self.plan = None
        self.path = []                # [(x, y, h, speed, kind, seg_index)]
        self.s = []                   # cumulative arc length of path
        self.idx = 0
        self.last_plan_t = -1e9
        self.balls_at_plan = 0
        self.explore_done = False
        self.progress = (0, 0.0)      # (path index, time it was reached)
        self.backup_from = None
        self.backups = 0
        self.blocked_until = {}
        self.beta = 0.0               # estimated hitch angle (trailer follows the robot)
        self.last_pose = None
        self.unloaded = 0
        self.total_unseen = None
        self.events = []

    # --- external control ------------------------------------------------------------
    def start(self):
        if self.state in ('IDLE', 'DONE'):
            self._set('PLAN')

    def stop(self):
        self._set('IDLE')

    def resume(self):
        """Basket emptied."""
        if self.state == 'UNLOAD':
            self.unloaded = self.map.collected_count
            self._set('PLAN')

    # --- inputs ----------------------------------------------------------------------
    def observe(self, detections, fov, t):
        self.map.update(detections, fov, t)

    def observe_obstacles(self, points, fov):
        """Obstacle points (map frame) from one depth frame covering fov."""
        self.obstacles.update(points, fov)

    def obstacle_ahead(self, pose, v, w):
        """Distance along the commanded arc to the nearest remembered obstacle."""
        x, y, th = pose
        c, s = math.cos(th), math.sin(th)
        rng = self.p.obstacle_slow + 1.0
        pts = []
        for ox, oy in self.obstacles.occupied():
            dx, dy = ox - x, oy - y
            if abs(dx) < rng and abs(dy) < rng:
                pts.append((dx * c + dy * s, -dx * s + dy * c))
        if not pts:
            return float('inf')
        return path_distance(pts, v, w, self.p.half_width + self.obstacles.cell / 2, rng)

    def _path_blocked(self):
        """Metres along the plan to the first point too close to an obstacle (None if clear)."""
        if not self.path or not self.obstacles.cells:
            return None
        end = self.idx
        while end < len(self.path) - 1 and self.s[end] - self.s[self.idx] < self.p.obstacle_check:
            end += 1
        k = self.obstacles.first_blocked([p[:2] for p in self.path[self.idx:end + 1]],
                                         self.plan_params.obstacle_clearance * 0.8)
        return None if k is None else self.s[self.idx + k] - self.s[self.idx]

    def roller_position(self, pose):
        """Roller center from the robot pose and the estimated hitch angle."""
        x, y, th = pose
        hx, hy = x - self.p.hitch_d * math.cos(th), y - self.p.hitch_d * math.sin(th)
        tt = th - self.beta
        return hx - self.p.trailer_L * math.cos(tt), hy - self.p.trailer_L * math.sin(tt)

    def _track_trailer(self, pose):
        if self.last_pose is not None:
            x0, y0, th0 = self.last_pose
            dth = math.remainder(pose[2] - th0, 2 * math.pi)
            ds = math.hypot(pose[0] - x0, pose[1] - y0)
            if math.cos(math.atan2(pose[1] - y0, pose[0] - x0) - th0) < 0:
                ds = -ds
            d, L = self.p.hitch_d, self.p.trailer_L
            # beta_dot = w (1 + d/L cos b) - v/L sin b, integrated over this pose change
            self.beta += dth * (1 + d / L * math.cos(self.beta)) - ds / L * math.sin(self.beta)
            self.beta = max(-1.2, min(1.2, self.beta))
        self.last_pose = pose

    # --- control step ----------------------------------------------------------------
    def step(self, pose, t):
        self._track_trailer(pose)
        roller = self.roller_position(pose)
        n = self.map.collect_along(roller, self.p.collector_width * self.p.collect_fraction, t)
        if n:
            self.events.append((t, 'collected', n))

        if self.state in ('IDLE', 'DONE'):
            return 0.0, 0.0
        if self.state == 'UNLOAD' and not self.path:
            return 0.0, 0.0
        if self.state == 'BACKUP':
            if math.hypot(pose[0] - self.backup_from[0], pose[1] - self.backup_from[1]) \
                    >= self.p.backup_distance:
                self._set('PLAN')
                return 0.0, 0.0
            r = self.roller_position(pose)
            if signed_distance(self.fence, r) < self.plan_params.min_clearance:
                self.log('backing up: roller near the fence, stopping')
                self._set('PLAN')
                return 0.0, 0.0
            return -self.p.backup_speed, 0.0
        if self.state == 'WAIT':
            blocked = self._path_blocked()
            if blocked is None or blocked > self.p.obstacle_stop:
                self.log('obstacle gone: continuing')
                self._set('FOLLOW')
            elif t - self.wait_since > self.p.obstacle_wait:
                self.log('obstacle still there: planning around it')
                self.last_obstacle_plan = t
                self._set('PLAN')
            else:
                return 0.0, 0.0
        if self.state in ('PLAN', 'HOLD'):
            self._make_plan(pose, t)
            if self.state not in ('FOLLOW', 'UNLOAD'):
                return 0.0, 0.0

        v, w, finished, xtrack, seg_done = self._pursue(pose)
        if self.idx > self.progress[0]:
            self.progress = (self.idx, t)
        elif t - self.progress[1] > self.p.stall_time and self.state == 'FOLLOW' and self.plan:
            k = self.path[self.idx][5]
            nxt = [s for s in self.plan.segments[k:] if s.ball_ids][:1]
            ids = nxt[0].ball_ids if nxt else []
            for i in ids:
                self.map.blocked.add(i)
                self.blocked_until[i] = t + self.p.block_time
            self.log(f'no progress for {self.p.stall_time:.0f} s: skipping {len(ids)} balls for now')
            self._set('PLAN')
            return 0.0, 0.0
        if finished:
            if self.state == 'UNLOAD':
                self.path = []
                self.log('UNLOAD: at the dump point, waiting for resume (basket emptied)')
                return 0.0, 0.0
            self._set('PLAN')
            return 0.0, 0.0
        if xtrack > self.p.max_cross_track:
            self.log(f'off the path by {xtrack:.2f} m: replanning')
            self._set('PLAN')
            return 0.0, 0.0
        if seg_done and self.state == 'FOLLOW':
            changed = len(self.map.active()) != self.balls_at_plan
            if changed and t - self.last_plan_t > self.p.replan_period:
                self._set('PLAN')
            if self.map.collected_count - self.unloaded >= self.p.capacity:
                self._start_unload(pose, t)
        if not self.fence_ok(pose, v, w):
            self.log('fence ahead: HOLD and replan')
            self._set('HOLD')
            return 0.0, 0.0
        # obstacles: on the planned path, and along the arc actually commanded
        blocked = self._path_blocked() if self.state == 'FOLLOW' else None
        ahead = min(self.obstacle_ahead(pose, v, w), blocked if blocked is not None else float('inf'))
        if ahead <= self.p.obstacle_stop:
            self.log(f'obstacle {ahead:.2f} m ahead: waiting')
            self.wait_since = t
            self._set('WAIT')
            return 0.0, 0.0
        if blocked is not None and t - self.last_obstacle_plan > 2.0:
            self.log(f'obstacle on the path {blocked:.1f} m ahead: replanning around it')
            self.last_obstacle_plan = t
            self._set('PLAN')
            return 0.0, 0.0
        f = speed_limit(ahead, self.p.obstacle_stop, self.p.obstacle_slow)
        if f < 1.0 and v > 0.0:                    # slow down, same curvature
            k = w / v
            v = max(self.p.min_speed, v * f)
            w = k * v
        return v, w

    def fence_ok(self, pose, v, w):
        """False if this command would bring the robot center within body_margin of the fence
        and further toward it than it is now."""
        now = signed_distance(self.fence, pose[:2])
        x, y, th = pose
        dt = 0.1
        for _ in range(int(self.p.stop_horizon / dt)):
            x += v * math.cos(th) * dt
            y += v * math.sin(th) * dt
            th += w * dt
        ahead = signed_distance(self.fence, (x, y))
        return not (ahead < self.p.body_margin and ahead < now)

    # --- planning --------------------------------------------------------------------
    def _make_plan(self, pose, t):
        for i, until in list(self.blocked_until.items()):
            if t > until:
                self.map.blocked.discard(i)
                del self.blocked_until[i]
        active = {b.id: b.xy for b in self.map.active()}
        explore = None
        if not self.explore_done and (self.p.explore_first or not active):
            unseen = self.map.unseen_cells()
            if self.total_unseen is None:
                self.total_unseen = max(1, len(unseen))
            if len(unseen) > self.p.explore_until * self.total_unseen:
                explore = unseen
            else:
                self.explore_done = True
                self.log('exploration done')
        if explore:
            plan = self.planner.plan(pose, {}, explore_cells=explore, cell=self.map.cell)
            if not plan.segments:
                self.explore_done = True
                self.log('nothing left to explore that can be reached')
                plan = self.planner.plan(pose, active)
        else:
            plan = self.planner.plan(pose, active)
        self.plan = plan
        self.last_plan_t = t
        self.balls_at_plan = len(active)
        if not plan.segments:
            self.path = []
            if active and self.backups < self.p.max_backups:
                self.backups += 1
                self.backup_from = pose[:2]
                self.log(f'{len(active)} balls left, no path from here: backing up '
                         f'{self.p.backup_distance:.1f} m (try {self.backups})')
                self._set('BACKUP')
                return
            if active:
                self.log(f'{len(active)} balls left but none reachable inside the fence')
            self._set('DONE')
            return
        self.backups = 0
        self._load(plan)
        kind = 'explore' if explore else 'collect'
        self.log(f'plan ({kind}): {len(active)} balls, {len(plan.regions)} regions, '
                 f'{sum(1 for s in plan.segments if s.kind != "connect")} lanes, '
                 f'{plan.time:.0f} s, unreachable {len(plan.unreachable)}, skipped lanes {plan.skipped_lanes}')
        self._set('FOLLOW')

    def _start_unload(self, pose, t):
        self.log(f'basket full ({self.map.collected_count - self.unloaded} balls): unloading')
        self.state = 'UNLOAD'
        if self.p.dump_pose is None:
            self.path = []
            return
        pts = self.planner._connect(tuple(pose), tuple(self.p.dump_pose))
        if pts is None:
            self.log('no path to dump_pose inside the fence: stopping here')
            self.path = []
            return
        self._load_points([(p[0], p[1], p[2], self.plan_params.travel_speed, 'connect', 0) for p in pts])

    def _load(self, plan):
        pts = []
        for k, seg in enumerate(plan.segments):
            for p in (seg.points if not pts else seg.points[1:]):
                pts.append((p[0], p[1], p[2], seg.speed, seg.kind, k))
        self._load_points(pts)

    def _load_points(self, pts):
        self.path = pts
        self.s = [0.0]
        for a, b in zip(pts, pts[1:]):
            self.s.append(self.s[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.idx = 0
        self.progress = (0, self.last_plan_t)

    # --- pure pursuit ----------------------------------------------------------------
    def _pursue(self, pose):
        x, y, yaw = pose
        path, s = self.path, self.s
        if not path:
            return 0.0, 0.0, True, 0.0, False
        # nearest point, searching forward from the last one (path may cross itself)
        best, bd = self.idx, float('inf')
        for i in range(self.idx, min(len(path), self.idx + 60)):
            d = math.hypot(path[i][0] - x, path[i][1] - y)
            if d < bd:
                best, bd = i, d
        seg_before = path[self.idx][5]
        self.idx = best
        seg_done = path[best][5] != seg_before and path[best - 1][4] in ('collect', 'explore') \
            if best > 0 else False
        remaining = s[-1] - s[best]
        if remaining < self.p.goal_tolerance:
            return 0.0, 0.0, True, bd, seg_done
        target_s = s[best] + self.p.lookahead
        j = best
        while j < len(path) - 1 and s[j] < target_s:
            j += 1
        tx, ty = path[j][0], path[j][1]
        alpha = math.atan2(ty - y, tx - x) - yaw
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        Ld = max(math.hypot(tx - x, ty - y), 1e-3)
        curv = 2.0 * math.sin(alpha) / Ld
        curv = max(-self.p.max_curvature, min(self.p.max_curvature, curv))
        v = path[best][3]
        v = min(v, math.sqrt(2.0 * self.p.decel * remaining) + self.p.min_speed)
        if abs(alpha) > math.radians(60):        # facing away: crawl, the arc turns it around
            v = self.p.min_speed * 2
        v = max(self.p.min_speed, v)
        return v, v * curv, False, bd, seg_done

    def _set(self, state):
        if state != self.state:
            self.events.append((None, 'state', state))
            self.state = state
