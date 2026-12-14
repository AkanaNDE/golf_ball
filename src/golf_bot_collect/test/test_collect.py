import math
import random

import pytest

from golf_bot_collect import dubins
from golf_bot_collect.ball_map import BallMap, FieldOfView
from golf_bot_collect.geofence_guard import command_allowed
from golf_bot_collect.geometry import clip_line, contains, inset, signed_distance
from golf_bot_collect.planner import Planner, PlanParams
from golf_bot_collect.sim import SimParams
from golf_bot_collect.sim_run import run, summary

FENCE = [(0.0, 0.0), (30.0, 0.0), (30.0, 20.0), (0.0, 20.0)]


def test_polygon_helpers():
    assert contains(FENCE, (1, 1)) and not contains(FENCE, (-1, 1))
    assert signed_distance(FENCE, (1, 5)) == pytest.approx(1.0)
    assert signed_distance(FENCE, (-2, 5)) == pytest.approx(-2.0)
    small = inset(FENCE, 1.0)
    assert small and min(p[0] for p in small) == pytest.approx(1.0)
    assert inset(FENCE, 11.0) is None
    assert clip_line(FENCE, (-5, 5), (1, 0)) == [pytest.approx((5.0, 35.0))]


def test_dubins_reaches_the_goal():
    rng = random.Random(3)
    for _ in range(300):
        q0 = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-3, 3))
        q1 = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-3, 3))
        p = dubins.shortest(q0, q1, 1.2)
        end = p.at(p.length)
        assert math.hypot(end[0] - q1[0], end[1] - q1[1]) < 1e-6
        assert abs(math.remainder(end[2] - q1[2], 2 * math.pi)) < 1e-6


def test_ball_map_confirms_merges_and_drops():
    m = BallMap(fence=FENCE, confirm_hits=3, miss_to_remove=3)
    fov = FieldOfView(5, 5, 0.0)
    for k in range(3):
        m.update([(7.0 + 0.02 * k, 5.0), (8.0, 6.0)], fov, k)
    assert len(m.active()) == 2
    for k in range(3):                       # second ball no longer seen while in view
        m.update([(7.0, 5.0)], fov, 10 + k)
    assert len(m.balls) == 1
    m.update([(40.0, 5.0)], fov, 20)          # outside the fence: ignored
    assert len(m.balls) == 1
    assert m.collect_along((7.0, 5.1), 0.44, 30) == 1 and not m.active()
    m.update([(7.0, 5.0)], fov, 31)           # seen again: the pick-up missed it
    assert m.balls[0].retries == 1 and not m.balls[0].collected


def test_plan_stays_inside_and_covers_balls():
    rng = random.Random(5)
    balls = {i: (rng.uniform(2, 28), rng.uniform(2, 18)) for i in range(60)}
    pl = Planner(FENCE, PlanParams())
    plan = pl.plan((3.0, 3.0, 0.5), balls)
    pts = [p for s in plan.segments for p in s.points]
    assert pts and all(signed_distance(FENCE, p[:2]) >= pl.p.min_clearance - 1e-6 for p in pts)
    covered = {i for s in plan.segments for i in s.ball_ids}
    assert len(covered) + len(plan.unreachable) >= 55


@pytest.mark.parametrize('order', ['rate', 'tour'])
def test_lane_end_has_room_to_turn(order):
    pl = Planner(FENCE, PlanParams(region_order=order, sweep_mode='rows'))
    balls = {i: (1.0 + 0.5 * i, 10.0) for i in range(56)}
    plan = pl.plan((5.0, 5.0, 0.0), balls)
    for s in plan.segments:
        if s.kind == 'collect':
            assert pl.can_turn_around(s.points[-1])


def test_geofence_guard_blocks_outward_allows_inward():
    pose = (0.5, 10.0, math.pi)              # 0.5 m from the west fence, facing it
    assert not command_allowed(FENCE, pose, 0.3, 0.0, 0.35, 0.6, 1.0)
    assert command_allowed(FENCE, (0.5, 10.0, 0.0), 0.3, 0.0, 0.35, 0.6, 1.0)
    assert command_allowed(FENCE, (10.0, 10.0, math.pi), 0.5, 0.0, 0.35, 0.6, 1.0)


def test_simulated_mission_collects_and_never_leaves_the_fence():
    fence = [(0.0, 0.0), (15.0, 0.0), (15.0, 10.0), (0.0, 10.0)]
    world, core, t, _ = run(fence, SimParams(n_balls=60, empty_patches=1, seed=2),
                            duration=1800.0, quiet=True)
    s = summary(world, core, t)
    reachable = sum(1 for b in world.initial if signed_distance(fence, b) > 0.6 + 0.22)
    assert s['collected'] >= 0.85 * reachable
    assert s['min_fence_robot_m'] >= 0.3


def test_tour_order_with_regions_without_row_lanes():
    # single balls too close to the fence for rows: ball tours only, no crash
    pl = Planner(FENCE, PlanParams(region_order='tour'))
    plan = pl.plan((10.0, 10.0, 0.0), {0: (1.0, 1.0), 1: (29.0, 19.0)})
    assert plan is not None
