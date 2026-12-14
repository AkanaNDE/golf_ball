import math
import random

import pytest

from golf_bot_control.trailer_kinematics import (BetaEstimator, TrailerLimiter, TrailerParams,
                                                  beta_dot, off_tracking, steady_beta)

P = TrailerParams()          # d 0.29, L 0.70, B 0.51


@pytest.mark.parametrize('beta_deg, r', [(45, 1.280), (50, 1.157), (60, 0.976), (90, 0.700)])
def test_r_min_matches_handoff_table(beta_deg, r):
    assert P.r_min(beta_deg) == pytest.approx(r, abs=1e-3)


@pytest.mark.parametrize('R, e_mm', [(1.0, 229.2), (1.5, 142.0), (3.0, 68.4)])
def test_off_tracking(R, e_mm):
    assert off_tracking(R, P.d, P.L) * 1000 == pytest.approx(e_mm, abs=0.2)


def test_steady_beta_is_inverse_of_r_min():
    for deg in (30, 45, 50, 60):
        assert math.degrees(steady_beta(P.r_min(deg), P.d, P.L)) == pytest.approx(deg, abs=1e-6)
        R = P.r_min(deg)
        assert beta_dot(math.radians(deg), 0.3, 0.3 / R, P.d, P.L) == pytest.approx(0, abs=1e-9)


def test_straight_driving_self_aligns_like_closed_form():
    est = BetaEstimator(P, math.radians(40))
    v, s = 0.2, 1.5
    for _ in range(int(s / v / 0.02)):
        est.update(v, 0.0, 0.02)
    expect = 2 * math.atan(math.tan(math.radians(20)) * math.exp(-s / P.L))
    assert est.beta == pytest.approx(expect, abs=2e-3)


def test_turn_in_place_becomes_forward_arc():
    lim = TrailerLimiter(P)
    v, w = lim.limit(0.0, 1.0)
    assert v == pytest.approx(P.turn_creep)
    assert w == pytest.approx(v / P.r_min())
    left, right = lim.wheel_speeds(v, w)
    assert left > 0 and right > 0
    assert lim.limit(0.0, 0.0) == (0.0, 0.0)


def test_tight_arc_is_widened_and_reverse_is_slow():
    lim = TrailerLimiter(P)
    v, w = lim.limit(0.5, 3.0)
    assert v == 0.5 and v / w == pytest.approx(P.r_min())
    v, w = lim.limit(-1.0, 0.0)
    assert v == -P.max_reverse


def test_folded_trailer_blocks_further_folding():
    lim = TrailerLimiter(P)
    beta = math.radians(P.beta_safe_deg)
    v, w = lim.limit(0.3, 2.0, beta)          # asks to turn left even more
    assert beta_dot(beta, v, w, P.d, P.L) <= 1e-9


def test_random_driving_never_reaches_the_stop():
    """Joystick noise through the limiter, trailer simulated with the same model."""
    rng = random.Random(1)
    lim, est = TrailerLimiter(P), BetaEstimator(P)
    beta_true, worst, dt = 0.0, 0.0, 0.02
    for step in range(30000):
        if step % 50 == 0:
            v_req = rng.choice([0.0, 0.3, 1.0, 2.0, -0.5])
            w_req = rng.uniform(-7.8, 7.8)
        v, w = lim.limit(v_req, w_req, est.beta)
        est.update(v, w, dt)
        beta_true += beta_dot(beta_true, v, w, P.d, P.L) * dt
        worst = max(worst, abs(beta_true))
    assert math.degrees(worst) < P.beta_limit_deg - 2


def test_yaw_gain_boosts_turn_until_inner_wheels_stop():
    p = TrailerParams(yaw_gain=5.0)
    lim = TrailerLimiter(p)
    v, w = lim.limit(0.3, 0.1)                 # real 0.1 rad/s wanted -> 0.5 commanded
    assert w == pytest.approx(0.5)
    v, w = lim.limit(0.3, 3.0)                 # saturates where the inner wheels stop
    left, right = lim.wheel_speeds(v, w)
    assert left == pytest.approx(0.0, abs=1e-9) and right > 0
    assert lim.real_yaw_rate(w) == pytest.approx(w / 5.0)


def test_min_inner_ratio_allows_slight_reverse():
    lim = TrailerLimiter(TrailerParams(yaw_gain=10.0, min_inner_ratio=-0.3))
    left, right = lim.wheel_speeds(*lim.limit(0.3, 3.0))
    assert left / right == pytest.approx(-0.3)
