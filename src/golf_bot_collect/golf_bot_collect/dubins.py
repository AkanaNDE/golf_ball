"""Shortest forward-only path between two poses with a minimum turning radius (Dubins).

The towing robot cannot turn in place or reverse, so connections between collection
lanes are Dubins paths: arcs of radius rho and straight lines (LSL, RSR, LSR, RSL, RLR, LRL).
Formulas after A. Walker's dubins library (Shkel & Lumelsky 2001).
"""

import math

TWO_PI = 2.0 * math.pi


def _mod2pi(a):
    return a % TWO_PI


def _candidates(alpha, beta, d):
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cab = math.cos(alpha - beta)
    out = []
    # LSL
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        out.append(('LSL', _mod2pi(-alpha + tmp), math.sqrt(p2), _mod2pi(beta - tmp)))
    # RSR
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        out.append(('RSR', _mod2pi(alpha - tmp), math.sqrt(p2), _mod2pi(-beta + tmp)))
    # LSR
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        out.append(('LSR', _mod2pi(-alpha + tmp), p, _mod2pi(-_mod2pi(beta) + tmp)))
    # RSL
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        out.append(('RSL', _mod2pi(alpha - tmp), p, _mod2pi(beta - tmp)))
    # RLR
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8.0
    if abs(tmp) <= 1:
        p = _mod2pi(TWO_PI - math.acos(tmp))
        t = _mod2pi(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
        out.append(('RLR', t, p, _mod2pi(alpha - beta - t + p)))
    # LRL
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (-sa + sb)) / 8.0
    if abs(tmp) <= 1:
        p = _mod2pi(TWO_PI - math.acos(tmp))
        t = _mod2pi(-alpha - math.atan2(ca - cb, d + sa - sb) + p / 2.0)
        out.append(('LRL', t, p, _mod2pi(_mod2pi(beta) - alpha - t + p)))
    return out


class DubinsPath:
    def __init__(self, q0, rho, kind, t, p, q):
        self.q0, self.rho, self.kind = q0, rho, kind
        self.params = (t, p, q)
        self.length = (t + p + q) * rho

    def sample(self, step):
        """[(x, y, heading), ...] every `step` m, both ends included."""
        n = max(1, int(math.ceil(self.length / step)))
        return [self.at(self.length * i / n) for i in range(n + 1)]

    def at(self, s):
        x, y, th = self.q0
        rho = self.rho
        remaining = s
        for seg, length in zip(self.kind, self.params):
            seg_len = length * rho
            ds = min(remaining, seg_len)
            if seg == 'S':
                x += ds * math.cos(th)
                y += ds * math.sin(th)
            else:
                sign = 1.0 if seg == 'L' else -1.0
                dth = sign * ds / rho
                x += sign * rho * (math.sin(th + dth) - math.sin(th))
                y += sign * rho * (-math.cos(th + dth) + math.cos(th))
                th += dth
            remaining -= ds
            if remaining <= 1e-12:
                break
        return x, y, math.atan2(math.sin(th), math.cos(th))


def shortest(q0, q1, rho, all_paths=False):
    """Shortest Dubins path q0 -> q1 (x, y, heading), radius rho. all_paths: sorted list."""
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    d = math.hypot(dx, dy) / rho
    theta = _mod2pi(math.atan2(dy, dx))
    alpha = _mod2pi(q0[2] - theta)
    beta = _mod2pi(q1[2] - theta)
    paths = [DubinsPath(q0, rho, k, t, p, q) for k, t, p, q in _candidates(alpha, beta, d)]
    paths.sort(key=lambda P: P.length)
    return paths if all_paths else paths[0]
