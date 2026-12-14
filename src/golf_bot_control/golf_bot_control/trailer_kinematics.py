"""Kinematics of the robot towing the collector on a passive yaw hitch (no ROS).

Geometry (top view), robot driving forward along +x:

    robot center ---- d ----> yaw joint ------- L -------> roller axle center
                    (behind the robot center)    (trailer)

  beta = robot heading - trailer heading (0 = straight, + = robot turned left of the trailer)
  v, w = forward speed (m/s) and yaw rate (rad/s, + = left) of the robot center

Assumes no sideways slip at the robot center or at the roller (off-axle hitch model):

  beta_dot = w * (1 + d/L * cos(beta)) - v/L * sin(beta)

Driving forward straight (w = 0) the trailer lines up by itself: beta decays with the
distance driven, beta(s) = 2 atan(tan(beta0/2) exp(-s/L)). Turning on a circle of radius
R = v/|w| holds beta where beta_dot = 0, so the hitch limit beta_max gives the tightest circle

  R_min = (L + d cos(beta_max)) / sin(beta_max)

TrailerLimiter turns any (v, w) request into one that keeps beta away from the mechanical
stop: forward arcs no tighter than R_min, no turning in place, slow reverse only, and a
bound on beta_dot from the estimated beta (BetaEstimator) so a turn is not tightened
further once the trailer is already folded.
"""

import math
from dataclasses import dataclass


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


@dataclass
class TrailerParams:
    d: float = 0.29                    # m, robot center -> yaw joint
    L: float = 0.70                    # m, yaw joint -> roller axle center
    track_width: float = 0.51          # m, must match TRACK_WIDTH in the firmware
    beta_limit_deg: float = 60.0       # mechanical stop of the yaw joint
    beta_operating_deg: float = 50.0   # steady turns stay at or below this (sets R_min)
    beta_safe_deg: float = 55.0        # beta_dot is bounded so the estimate stays inside this
    beta_gain: float = 1.5             # 1/s, how fast beta may approach beta_safe
    max_reverse: float = 0.10          # m/s, reversing a passive trailer is unstable: keep slow
    turn_creep: float = 0.15           # m/s, a turn-only request drives a min-radius arc this fast
    #                                    (0 = a turn-only request does nothing)
    turn_creep_full: float = 1.0       # rad/s of requested turn that gives the full turn_creep
    yaw_gain: float = 1.0              # commanded / real yaw rate: skid slip and trailer drag make
    #                                    the robot turn less than the wheel speeds say
    min_inner_ratio: float = 0.0       # inner / outer wheel speed floor (0 = inner wheels may stop,
    #                                    < 0 lets them turn backward a little)

    def r_min(self, beta_deg=None):
        b = math.radians(self.beta_operating_deg if beta_deg is None else beta_deg)
        return (self.L + self.d * math.cos(b)) / math.sin(b)


def beta_dot(beta, v, w, d, L):
    return w * (1.0 + d / L * math.cos(beta)) - v / L * math.sin(beta)


def steady_beta(R, d, L):
    """Hitch angle while circling with radius R (> 0, left turn); None if no steady state."""
    # beta_dot = 0 with w = v/R:  R sin(beta) - d cos(beta) = L
    #   -> sqrt(R^2 + d^2) sin(beta - atan2(d, R)) = L
    h = math.hypot(R, d)
    if L > h:
        return None
    return math.asin(L / h) + math.atan2(d, R)


def off_tracking(R, d, L):
    """How far the roller center cuts inside the robot center's circle (m), steady turn."""
    rt2 = R * R + d * d - L * L
    if rt2 < 0.0:
        return None
    return R - math.sqrt(rt2)


class BetaEstimator:
    """Integrates beta_dot from the motion actually commanded (or measured).

    There is no hitch angle sensor yet, so this is dead reckoning: wheel slip and a wrong
    d or L make it drift. Driving forward pulls both the real and the estimated beta toward
    0 with the same equation, so the error also shrinks with every metre driven straight.
    """

    def __init__(self, params, beta0=0.0):
        self.p = params
        self.beta = beta0

    def reset(self, beta=0.0):
        self.beta = beta

    def update(self, v, w, dt):
        if dt <= 0.0:
            return self.beta
        # a few sub-steps keep the integration stable at low rates / high speed
        n = max(1, int(math.ceil(dt / 0.02)))
        h = dt / n
        lim = math.radians(self.p.beta_limit_deg)
        for _ in range(n):
            self.beta += beta_dot(self.beta, v, w, self.p.d, self.p.L) * h
            self.beta = clamp(self.beta, -lim, lim)   # the stop holds it there
        return self.beta


class TrailerLimiter:
    """Shapes (v, w) requests for the towing robot. All in m/s and rad/s."""

    def __init__(self, params):
        self.p = params

    def limit(self, v, w, beta=0.0):
        """Return (v, w) to send, given the request and the current hitch angle (rad).

        The limits work on the real yaw rate; the w returned is the command (x yaw_gain).
        """
        p = self.p
        if not (math.isfinite(v) and math.isfinite(w)):
            return 0.0, 0.0
        if v == 0.0 and w == 0.0:
            return 0.0, 0.0

        r_min = max(p.r_min(), p.track_width / 2.0)   # >= B/2: the inner wheels never reverse

        if v < 0.0:
            v = max(v, -p.max_reverse)
        if abs(v) < 1e-3:
            # Turning in place drags the hitch sideways and scrubs the discs: drive a slow
            # minimum-radius arc forward instead (or nothing if turn_creep = 0)
            frac = clamp(abs(w) / max(p.turn_creep_full, 1e-6), 0.0, 1.0)
            v = p.turn_creep * frac
            if v <= 0.0:
                return 0.0, 0.0
            w = math.copysign(v / r_min, w)

        # 1. steady-state curvature limit: arcs no tighter than R_min
        w_curv = abs(v) / r_min
        w = clamp(w, -w_curv, w_curv)

        # 2. hitch angle bound from the estimate:
        #    -k (beta_safe + beta) <= beta_dot <= k (beta_safe - beta)
        k = p.beta_gain
        bs = math.radians(p.beta_safe_deg)
        a = 1.0 + p.d / p.L * math.cos(beta)
        b = v / p.L * math.sin(beta)
        if a > 1e-6:
            w_low = (b - k * (bs + beta)) / a
            w_high = (b + k * (bs - beta)) / a
            w = clamp(w, w_low, w_high)   # wins over the curvature limit: it unfolds the trailer
        # command = real yaw rate x yaw_gain, with the inner wheels no slower than
        # min_inner_ratio x the outer ones (0: they may stop, never a point turn)
        q = clamp(p.min_inner_ratio, -0.9, 1.0)
        w_wheel = 2.0 * abs(v) * (1.0 - q) / (p.track_width * (1.0 + q))
        return v, clamp(w * p.yaw_gain, -w_wheel, w_wheel)

    def real_yaw_rate(self, w_cmd):
        """Expected real yaw rate for a command (for the beta estimate without a gyro)."""
        return w_cmd / self.p.yaw_gain if self.p.yaw_gain > 0 else w_cmd

    def wheel_speeds(self, v, w):
        """Left / right wheel ground speeds (m/s) for a command (what the firmware does)."""
        half = self.p.track_width / 2.0
        return v - w * half, v + w * half
