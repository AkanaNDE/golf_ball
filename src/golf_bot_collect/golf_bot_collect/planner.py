"""Decide where to collect next and plan a path the towing robot can actually drive.

1. Regions: balls are binned into region_cell x region_cell cells; touching cells with
   balls form one region. Cells without balls are never visited.
2. Region order:
     tour  shortest total time over all regions (Held-Karp up to exact_limit regions,
           nearest-neighbour above)
     rate  greedy: next region = most balls per second (travel + sweep time)
3. Inside a region: straight collection lanes along lane_heading (default: the longest
   fence edge, i.e. rows along the field), one lane per collector width, only where there
   are balls. The robot center drives over each ball and on for roller_offset + pass_margin
   so the roller (towed behind) passes it too.
   Or straight passes: the next pass is the straight line (any direction) that picks up the
   most balls per second, counting the drive to it; several balls inside the collector width
   are taken in one pass.
   Or, for sparse regions, a ball-by-ball tour: Dubins arc to each ball, straight on over it
   for roller_offset so the roller (which cuts corners in turns) passes it too.
   sweep_mode auto plans both per region and keeps the faster one.
   Balls the main lanes cannot reach (too close to a fence edge to turn there) get headland
   lanes along that fence edge, like the headland of a field.
4. Lanes are joined by Dubins paths (forward arcs of radius >= turn_radius, no turning in
   place). Lane order is greedy by connection length, which by itself skips over
   neighbouring lanes when a U-turn into the next lane would be too tight. Every path point
   must stay inside the drive fence (the fence shrunk by drive_margin).

Exploration: cells inside the fence the camera has never looked at can be swept first
with wide lanes (explore_spacing apart) so the ball map fills before collecting.

No ROS here: plan() returns a list of Segment, CollectCore (core.py) follows them.
"""

import itertools
import math
from dataclasses import dataclass, field

from golf_bot_collect import dubins
from golf_bot_collect.geometry import clip_line, inset, signed_distance


@dataclass
class PlanParams:
    collector_width: float = 0.44    # m, disc roller width
    lane_overlap: float = 0.10       # fraction of the width two lanes overlap
    turn_radius: float = 1.4         # m, planned arcs (>= trailer R_min 1.16 m + margin)
    drive_margin: float = 0.6        # m, robot center stays this far inside the fence
    lead_in: float = 0.6             # m of straight lane before the first ball
    roller_offset: float = 0.99      # m, robot center -> roller (d + L)
    pass_margin: float = 0.3         # m, drive on after the roller reached the last ball
    lane_heading: float = None       # rad in the map frame, None = along the longest fence edge
    lane_split_gap: float = 10.0     # m, a gap this long without balls splits a lane
    sweep_mode: str = 'auto'         # rows | balls | passes | auto (rows or passes, whichever is faster)
    pass_max: float = 8.0            # m, longest straight pass looked at
    pass_gap: float = 3.0            # m, a pass ends at a gap this long without balls
    pass_width: float = 0.8          # fraction of the collector width a ball must be within
    pass_anchors: int = 12           # nearest balls tried as the start of the next pass
    region_cell: float = 2.0         # m
    region_order: str = 'rate'       # rate | tour
    exact_limit: int = 8             # regions for the exact tour order
    travel_speed: float = 0.5        # m/s between lanes
    collect_speed: float = 0.3       # m/s along collection lanes
    explore_spacing: float = 5.0     # m between exploration lanes (~2 x camera half-swath)
    turn_clearance: float = None     # m kept free between a lane end and the fence for turning
    #                                  (None = turn_radius). Balls closer to the fence than this
    #                                  along the lane are picked up by lanes along that fence edge.
    sample_step: float = 0.15        # m, fence check resolution along paths
    obstacle_clearance: float = 0.55  # m, robot center to any obstacle (half width 0.235 + margin)
    min_clearance: float = 0.35      # m, robot center to the real fence, hard limit (a path that
    #                                  leaves the drive fence is still allowed to get out of a corner)


@dataclass
class Segment:
    kind: str                         # connect | collect | explore
    points: list                      # [(x, y, heading), ...]
    speed: float
    ball_ids: list = field(default_factory=list)

    @property
    def length(self):
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.points, self.points[1:]))


@dataclass
class Lane:
    start: tuple                      # (x, y, heading)
    end: tuple
    ball_ids: list
    kind: str = 'collect'

    @property
    def length(self):
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])


@dataclass
class Plan:
    segments: list
    regions: list                     # [[ball ids], ...] in visiting order
    unreachable: list                 # ball ids no lane can reach
    skipped_lanes: int = 0

    @property
    def time(self):
        return sum(s.length / s.speed for s in self.segments)

    def points(self):
        pts = []
        for s in self.segments:
            for p in (s.points if not pts else s.points[1:]):
                pts.append((p[0], p[1], p[2], s.speed, s.kind))
        return pts


class Planner:

    def __init__(self, fence, params=None):
        self.p = params or PlanParams()
        self.fence = fence
        self.drive = inset(fence, self.p.drive_margin) if fence else None
        if fence and self.drive is None:
            raise ValueError('fence too small for drive_margin')
        self.heading = self.p.lane_heading if self.p.lane_heading is not None else _longest_edge(fence)
        self.obstacles = None          # ObstacleMap, set by CollectCore
        self._blocked = set()

    # --- public ----------------------------------------------------------------------
    def plan(self, pose, balls, explore_cells=None, cell=1.0):
        """pose (x, y, yaw); balls {id: (x, y)}; explore_cells [(i, j)] of size cell -> Plan."""
        self._blocked = self.obstacles.inflated(self.p.obstacle_clearance) if self.obstacles else set()
        # balls next to an obstacle cannot be reached without touching it
        if self._blocked:
            balls = {i: b for i, b in balls.items() if not self.near_obstacle(b)}
        if explore_cells:
            targets = {('e', c): ((c[0] + 0.5) * cell, (c[1] + 0.5) * cell) for c in explore_cells}
            lanes, _ = self._lanes(targets, self.p.explore_spacing, 'explore', self.heading,
                                   centered=True)
            segs, skipped, _ = self._chain(pose, lanes)
            return Plan(segs, [], [], skipped)

        regions = self._regions(balls)
        if self.p.sweep_mode in ('balls', 'passes', 'auto'):
            return self._plan_mixed(pose, balls, regions)
        lanes_of, unreachable = [], []
        for r in regions:
            lanes, left = self._lanes({i: balls[i] for i in r}, self._spacing(), 'collect', self.heading)
            # headland: lanes along the nearest fence edge for what the main lanes cannot reach
            by_edge = {}
            for i in left:
                by_edge.setdefault(self._nearest_edge(balls[i]), []).append(i)
            for h, ids in by_edge.items():
                more, unr = self._lanes({i: balls[i] for i in ids}, self._spacing(), 'collect', h)
                lanes += more
                unreachable += unr
            lanes_of.append(lanes)
        order = self._order(pose, regions, lanes_of)
        segs, skipped, cur = [], 0, pose
        for k in order:
            s, sk, cur = self._chain(cur, lanes_of[k])
            segs += s
            skipped += sk
        return Plan(segs, [regions[k] for k in order], unreachable, skipped)

    def _row_lanes(self, balls, ids):
        lanes, left = self._lanes({i: balls[i] for i in ids}, self._spacing(), 'collect', self.heading)
        unreachable = []
        by_edge = {}
        for i in left:
            by_edge.setdefault(self._nearest_edge(balls[i]), []).append(i)
        for h, more_ids in by_edge.items():
            more, unr = self._lanes({i: balls[i] for i in more_ids}, self._spacing(), 'collect', h)
            lanes += more
            unreachable += unr
        return lanes, unreachable

    def _plan_mixed(self, pose, balls, regions):
        """Regions in order; each swept by rows or by a ball tour, whichever is faster."""
        lanes_of = [self._row_lanes(balls, r)[0] for r in regions]
        order = self._order(pose, regions, lanes_of)
        # regions without any row lane still get a ball tour
        order += [k for k in range(len(regions)) if k not in order]
        segs, skipped, unreachable, cur = [], 0, [], tuple(pose)
        for k in order:
            options = []
            if self.p.sweep_mode == 'auto' and lanes_of[k]:
                s_rows, sk_rows, end_rows = self._chain(cur, lanes_of[k])
                covered = {i for sg in s_rows for i in sg.ball_ids}
                options.append((_time(s_rows), s_rows, sk_rows, end_rows, covered))
            tour = self._ball_tour if self.p.sweep_mode == 'balls' else self._pass_tour
            s_b, sk_b, end_b, covered_b = tour(cur, regions[k], balls)
            options.append((_time(s_b), s_b, sk_b, end_b, covered_b))
            # most balls first, then fastest
            t, s, sk, end, covered = max(options, key=lambda o: (len(o[4]), -o[0]))
            segs += s
            skipped += sk
            unreachable += [i for i in regions[k] if i not in covered]
            cur = end
        return Plan(segs, [regions[k] for k in order], unreachable, skipped)

    def _reach_estimate(self, cur, q):
        """Quick length estimate of a forward path cur -> q (no fence check)."""
        R = self.p.turn_radius
        d = math.hypot(q[0] - cur[0], q[1] - cur[1])
        b = math.atan2(q[1] - cur[1], q[0] - cur[0])
        t1 = abs(math.remainder(b - cur[2], 2 * math.pi))
        t2 = abs(math.remainder(q[2] - b, 2 * math.pi))
        loop = 2 * math.pi * R if d < 2 * R and (t1 > math.pi / 2 or t2 > math.pi / 2) else 0.0
        return d + R * (t1 + t2) + loop

    def _pass_tour(self, pose, ids, balls):
        """Greedy straight passes that each pick up as many balls per second as possible.

        Returns (segments, skipped, end pose, covered ids).
        """
        p = self.p
        half = p.collector_width / 2 * p.pass_width
        run_out = p.roller_offset + p.pass_margin
        segs, cur, left, covered, skipped = [], tuple(pose), set(ids), set(), 0
        while left:
            cx, cy = cur[0], cur[1]
            anchors = sorted(left, key=lambda i: self._reach_estimate(
                cur, (balls[i][0], balls[i][1], math.atan2(balls[i][1] - cy, balls[i][0] - cx))))
            anchors = anchors[:p.pass_anchors]
            cands = []
            for a in anchors:
                ax, ay = balls[a]
                nearby = [j for j in left if j != a and
                          math.hypot(balls[j][0] - ax, balls[j][1] - ay) <= p.pass_max]
                nearby.sort(key=lambda j: math.hypot(balls[j][0] - ax, balls[j][1] - ay))
                he = self._nearest_edge((ax, ay))      # along the fence: works near the edges
                headings = [math.atan2(ay - cy, ax - cx), he, he + math.pi]
                headings += [math.atan2(balls[j][1] - ay, balls[j][0] - ax) for j in nearby[:8]]
                for h in headings:
                    u = (math.cos(h), math.sin(h))
                    on = [(0.0, a)]
                    for j in nearby:
                        dx, dy = balls[j][0] - ax, balls[j][1] - ay
                        along = dx * u[0] + dy * u[1]
                        if -0.05 <= along <= p.pass_max and abs(dx * u[1] - dy * u[0]) <= half:
                            on.append((along, j))
                    on.sort()
                    taken = [on[0]]
                    for k in on[1:]:
                        if k[0] - taken[-1][0] > p.pass_gap:
                            break
                        taken.append(k)
                    s_end = taken[-1][0]
                    q_pre = (ax - p.lead_in * u[0], ay - p.lead_in * u[1], h)
                    q_end = (ax + (s_end + run_out) * u[0], ay + (s_end + run_out) * u[1], h)
                    t = (self._reach_estimate(cur, q_pre) / p.travel_speed
                         + (p.lead_in + s_end + run_out) / p.collect_speed)
                    cands.append((len(taken) / t, q_pre, q_end, [j for _, j in taken]))
            cands.sort(key=lambda c: -c[0])
            best = None
            for score, q_pre, q_end, ids_on in cands[:60]:
                if best and score <= best[0]:
                    break                      # estimates only shrink: nothing better left
                line = _straight(q_pre, q_end, p.sample_step)
                if not (self.inside(line) and self.can_turn_around(q_end)):
                    continue
                conn = self._connect(cur, q_pre)
                if conn is None:
                    continue
                L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(conn, conn[1:]))
                t = L / p.travel_speed + _length(line) / p.collect_speed
                exact = len(ids_on) / max(t, 1e-6)
                if best is None or exact > best[0]:
                    best = (exact, conn, line, ids_on, q_end)
            if best is None:
                skipped += len(left)
                break
            _, conn, line, ids_on, q_end = best
            if len(conn) > 1:
                segs.append(Segment('connect', conn, p.travel_speed))
            segs.append(Segment('collect', line, p.collect_speed, ids_on))
            for j in ids_on:
                left.discard(j)
                covered.add(j)
            cur = q_end
        return segs, skipped, cur, covered

    def _ball_tour(self, pose, ids, balls):
        """Greedy Dubins tour over single balls. Returns (segments, skipped, end pose, covered)."""
        R = self.p.turn_radius
        run_out = self.p.roller_offset + self.p.pass_margin
        segs, cur, left, covered, skipped = [], tuple(pose), set(ids), set(), 0
        while left:
            def est(i):
                bx, by = balls[i]
                d = math.hypot(bx - cur[0], by - cur[1])
                turn = abs(math.remainder(math.atan2(by - cur[1], bx - cur[0]) - cur[2], 2 * math.pi))
                return d + turn * R + (2 * math.pi * R if d < 2 * R and turn > math.pi / 2 else 0.0)
            done = False
            for i in sorted(left, key=est)[:10]:
                bx, by = balls[i]
                h0 = math.atan2(by - cur[1], bx - cur[0])
                if math.hypot(bx - cur[0], by - cur[1]) < 0.3:
                    h0 = cur[2]
                he = self._nearest_edge((bx, by))       # near the fence: drive along it
                pts = None
                for h in (h0, he, he + math.pi):
                    lead = self.p.lead_in
                    q_pre = (bx - lead * math.cos(h), by - lead * math.sin(h), h)
                    q_out = (bx + run_out * math.cos(h), by + run_out * math.sin(h), h)
                    if not (self.inside([q_pre, q_out]) and self.can_turn_around(q_out)):
                        continue
                    # arrive straight: Dubins to lead_in before the ball, then straight over it
                    pts = self._connect(cur, q_pre)
                    if pts is not None:
                        pts = pts + _straight(q_pre, q_out, self.p.sample_step)[1:]
                        break
                if pts is None:
                    continue
                # every ball this piece drives over is collected on the way
                hit = [j for j in left if _near_path(balls[j], pts, self.p.collector_width / 2)]
                segs.append(Segment('collect', pts, self.p.collect_speed, hit))
                for j in hit:
                    left.discard(j)
                    covered.add(j)
                left.discard(i)
                covered.add(i)
                cur = q_out
                done = True
                break
            if not done:
                skipped += len(left)
                break
        return segs, skipped, cur, covered

    def can_turn_around(self, q):
        """A full circle of turn_radius to the left or right of q fits inside the fence."""
        R = self.p.turn_radius
        for side in (1, -1):
            c = (q[0] - side * R * math.sin(q[2]), q[1] + side * R * math.cos(q[2]))
            if signed_distance(self.fence, c) >= R + self.p.min_clearance:
                return True
        return False

    def near_obstacle(self, p):
        if not self._blocked:
            return False
        c = self.obstacles.cell
        return (int(math.floor(p[0] / c)), int(math.floor(p[1] / c))) in self._blocked

    def clear(self, pts):
        """No path point within obstacle_clearance of a remembered obstacle."""
        return not self._blocked or not any(self.near_obstacle(p) for p in pts)

    def inside(self, pts, margin=0.0):
        return all(signed_distance(self.drive, p[:2]) >= -margin for p in pts) and self.clear(pts)

    # --- regions ---------------------------------------------------------------------
    def _regions(self, balls):
        c = self.p.region_cell
        cells = {}
        for i, (x, y) in balls.items():
            cells.setdefault((math.floor(x / c), math.floor(y / c)), []).append(i)
        seen, regions = set(), []
        for start in cells:
            if start in seen:
                continue
            stack, ids = [start], []
            seen.add(start)
            while stack:
                a = stack.pop()
                ids += cells[a]
                for di, dj in itertools.product((-1, 0, 1), repeat=2):
                    b = (a[0] + di, a[1] + dj)
                    if b in cells and b not in seen:
                        seen.add(b)
                        stack.append(b)
            regions.append(ids)
        return regions

    def _order(self, pose, regions, lanes_of):
        n = len(regions)
        if n == 0:
            return []
        sweep = [sum(L.length for L in lanes) / self.p.collect_speed + 0.5 * len(lanes) * math.pi
                 * self.p.turn_radius / self.p.travel_speed for lanes in lanes_of]
        cent = [_centroid([L.start[:2] for L in lanes] + [L.end[:2] for L in lanes]) if lanes
                else None for lanes in lanes_of]
        valid = [k for k in range(n) if cent[k] is not None]

        def travel(a, b):
            return math.hypot(b[0] - a[0], b[1] - a[1]) / self.p.travel_speed

        if self.p.region_order == 'rate':
            order, cur, left = [], pose[:2], set(valid)
            while left:
                k = max(left, key=lambda k: len(regions[k]) / (travel(cur, cent[k]) + sweep[k] + 1e-6))
                order.append(k)
                left.remove(k)
                cur = cent[k]
            return order
        if not valid:
            return []
        if len(valid) <= self.p.exact_limit:
            return _held_karp(pose[:2], [cent[k] for k in valid], travel, valid)
        order, cur, left = [], pose[:2], set(valid)
        while left:
            k = min(left, key=lambda k: travel(cur, cent[k]))
            order.append(k)
            left.remove(k)
            cur = cent[k]
        return order

    # --- lanes -----------------------------------------------------------------------
    def _spacing(self):
        return self.p.collector_width * (1.0 - self.p.lane_overlap)

    def _lanes(self, targets, spacing, kind, h, centered=False):
        """Straight lanes along heading h through the targets {key: (x, y)}.

        Returns (lanes, keys not covered). centered: rows start spacing/2 inside the drive
        fence (exploration), otherwise rows sit on a fixed grid (collection).
        """
        u = (math.cos(h), math.sin(h))
        nv = (-math.sin(h), math.cos(h))
        across = [p[0] * nv[0] + p[1] * nv[1] for p in self.drive]
        c0, kmax = 0.0, None
        if centered:                        # rows spread evenly over the drive area
            width = max(across) - min(across)
            n = max(1, math.ceil(width / spacing))
            spacing = width / n
            c0 = min(across) + spacing / 2.0
            kmax = n - 1
        rows = {}
        for key, (x, y) in targets.items():
            k = round((x * nv[0] + y * nv[1] - c0) / spacing)
            if kmax is not None:
                k = min(max(k, 0), kmax)
            rows.setdefault(k, []).append((x * u[0] + y * u[1], key))
        lanes, unreachable = [], []
        post = self.p.roller_offset + self.p.pass_margin if kind == 'collect' else 0.0
        pre = self.p.lead_in if kind == 'collect' else 0.0
        for k, items in rows.items():
            items.sort()
            c = c0 + k * spacing
            origin = (c * nv[0], c * nv[1])
            clear = self.p.turn_clearance if self.p.turn_clearance is not None else self.p.turn_radius
            intervals = [(a + clear, b - clear) for a, b in clip_line(self.drive, origin, u)
                         if b - a > 2 * clear]
            # split the row where balls are far apart
            groups, cur = [], [items[0]]
            for a, b in zip(items, items[1:]):
                if b[0] - a[0] > self.p.lane_split_gap:
                    groups.append(cur)
                    cur = []
                cur.append(b)
            groups.append(cur)
            for g in groups:
                lane, unr = self._fit_lane(origin, u, g, intervals, pre, post, kind)
                unreachable += unr
                if lane:
                    lanes.append(lane)
        return lanes, unreachable

    def _fit_lane(self, origin, u, group, intervals, pre, post, kind):
        a_min, a_max = group[0][0], group[-1][0]
        iv = next((iv for iv in intervals if iv[0] <= a_max and iv[1] >= a_min), None)
        if iv is None:
            return None, [key for _, key in group]
        reach = [(a, key) for a, key in group if iv[0] <= a <= iv[1]]
        unreachable = [key for a, key in group if not iv[0] <= a <= iv[1]]
        if not reach:
            return None, unreachable
        a_min, a_max = reach[0][0], reach[-1][0]
        h = math.atan2(u[1], u[0])
        options = []
        for sign in (1, -1):          # drive along +u or -u, whichever covers more
            if sign > 0:
                s0, s1 = max(iv[0], a_min - pre), min(iv[1], a_max + post)
                covered = [key for a, key in reach if a <= s1 - (post - self.p.pass_margin if post else 0)]
            else:
                s0, s1 = min(iv[1], a_max + pre), max(iv[0], a_min - post)
                covered = [key for a, key in reach if a >= s1 + (post - self.p.pass_margin if post else 0)]
            options.append((len(covered), sign, s0, s1, covered))
        best = max(o[0] for o in options)
        lanes = []
        for n_cov, sign, s0, s1, covered in options:
            if n_cov == best:
                hh = h if sign > 0 else h + math.pi
                hh = math.atan2(math.sin(hh), math.cos(hh))
                p0 = (origin[0] + s0 * u[0], origin[1] + s0 * u[1], hh)
                p1 = (origin[0] + s1 * u[0], origin[1] + s1 * u[1], hh)
                while not self.can_turn_around(p1) and abs(s1 - s0) > 0.5:
                    s1 -= sign * 0.25
                    p1 = (origin[0] + s1 * u[0], origin[1] + s1 * u[1], hh)
                post_r = (post - self.p.pass_margin) if post else 0.0
                covered = [key for key in covered
                           if (sign > 0 and dict((k2, a) for a, k2 in reach)[key] <= s1 - post_r)
                           or (sign < 0 and dict((k2, a) for a, k2 in reach)[key] >= s1 + post_r)]
                lanes.append(Lane(p0, p1, covered, kind))
        uncovered = [key for _, key in reach if key not in lanes[0].ball_ids]
        lane = lanes[0]
        lane.alternative = lanes[1] if len(lanes) > 1 else None
        return lane, unreachable + uncovered

    def _nearest_edge(self, p):
        """Heading of the fence edge closest to p (lanes along it)."""
        from golf_bot_collect.geometry import dist_to_segment
        a, b = min(zip(self.fence, self.fence[1:] + self.fence[:1]),
                   key=lambda e: dist_to_segment(p, e[0], e[1]))
        return round(_edge_heading(a, b), 6)

    # --- chaining lanes with Dubins connections ----------------------------------------
    def _connect(self, q0, q1):
        """Shortest Dubins path q0 -> q1 that stays inside the drive fence (None if none)."""
        if math.hypot(q1[0] - q0[0], q1[1] - q0[1]) < 1e-3 and \
                abs(math.remainder(q1[2] - q0[2], 2 * math.pi)) < 1e-3:
            return [q0]
        for path in dubins.shortest(q0, q1, self.p.turn_radius, all_paths=True):
            pts = path.sample(self.p.sample_step)
            # the first 0.5 m may still be in the margin band (robot pushed there by drift)
            if self.inside(pts[int(0.5 / self.p.sample_step):]):
                return pts
        # stuck near the fence: accept any path that keeps min_clearance from the real fence
        for path in dubins.shortest(q0, q1, self.p.turn_radius, all_paths=True):
            pts = path.sample(self.p.sample_step)
            if all(signed_distance(self.fence, q[:2]) >= self.p.min_clearance for q in pts[1:]) \
                    and self.clear(pts[int(0.5 / self.p.sample_step):]):
                return pts
        return None

    def _chain(self, pose, lanes):
        """Greedy: next lane = shortest feasible connection. Returns (segments, skipped, end pose)."""
        segs, cur, left, skipped = [], tuple(pose), list(lanes), 0
        speed = self.p.collect_speed
        while left:
            cands = []
            for L in left:
                for opt in (L, getattr(L, 'alternative', None)):
                    if opt is None:
                        continue
                    d = math.hypot(opt.start[0] - cur[0], opt.start[1] - cur[1])
                    turn = abs(math.remainder(opt.start[2] - cur[2], 2 * math.pi))
                    cands.append((d + turn * self.p.turn_radius, L, opt))
            cands.sort(key=lambda c: c[0])
            done = False
            for _, L, opt in cands[:12]:      # cheap estimate first, exact Dubins for the best few
                if not self.clear(_straight(opt.start, opt.end, self.p.sample_step)):
                    continue
                pts = self._connect(cur, opt.start)
                if pts is None:
                    continue
                if len(pts) > 1:
                    segs.append(Segment('connect', pts, self.p.travel_speed))
                lane_speed = speed if opt.kind == 'collect' else self.p.travel_speed
                segs.append(Segment(opt.kind, _straight(opt.start, opt.end, self.p.sample_step),
                                    lane_speed, list(opt.ball_ids)))
                cur = opt.end
                left.remove(L)
                done = True
                break
            if not done:
                skipped += len(left)          # nothing reachable from here inside the fence
                break
        return segs, skipped, cur


def _straight(p0, p1, step):
    n = max(1, int(math.ceil(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / step)))
    return [(p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n, p0[2]) for i in range(n + 1)]


def _centroid(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _longest_edge(fence):
    if not fence:
        return 0.0
    a, b = max(zip(fence, fence[1:] + fence[:1]),
               key=lambda e: math.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1]))
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _held_karp(start, pts, travel, ids):
    """Open tour from start over pts minimising travel time; returns ids in visiting order."""
    n = len(pts)
    INF = float('inf')
    dp = {}
    for i in range(n):
        dp[(1 << i, i)] = (travel(start, pts[i]), None)
    for size in range(2, n + 1):
        for subset in itertools.combinations(range(n), size):
            mask = sum(1 << i for i in subset)
            for j in subset:
                prev = mask & ~(1 << j)
                best = (INF, None)
                for i in subset:
                    if i != j and (prev, i) in dp:
                        c = dp[(prev, i)][0] + travel(pts[i], pts[j])
                        if c < best[0]:
                            best = (c, i)
                dp[(mask, j)] = best
    full = (1 << n) - 1
    j = min(range(n), key=lambda j: dp[(full, j)][0])
    order, mask = [], full
    while j is not None:
        order.append(j)
        mask, j = mask & ~(1 << j), dp[(mask, j)][1]
    return [ids[k] for k in reversed(order)]


def _edge_heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _time(segs):
    return sum(s.length / s.speed for s in segs)


def _near_path(p, pts, r):
    """Point p within r of the straight end part of pts (the robot center drives over it)."""
    return any(math.hypot(p[0] - q[0], p[1] - q[1]) <= r for q in pts[-int(len(pts) * 0.5) - 1:])


def _length(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
